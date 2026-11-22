#!/usr/bin/env python3
"""
Nodus - VRAM-optimised GNN training (src/gnn/train.py).

Trains NodusGNN for node-level design-smell detection under an 8 GB VRAM budget and
reports *held-out* results.

Protocol (no information from test data reaches any decision)
  * model selection (early stopping / best checkpoint) ........ validation split
  * decision threshold (best F1) ................................ validation split
  * reported generalisation ..................................... test split, at that threshold
  * independent expert check .................................... SmellyCodeDataset expert split
                                                                  (human labels, never trained on)
The splits come from label_mapper.py (graph- or repo-level by default, so no node of a
test file is ever seen during training).

Memory strategy
  * Lean tensors only (x / edge_index / edge_attr / y / y_smell / masks reach the GPU).
  * Node-budget batching (block-diagonal sparse batches, never a dense N x N adjacency).
  * Exact node-weighted gradient accumulation over --accum-steps micro-batches:
        L_W = (1 / sum_b |M_b|) * sum_b sum_{i in M_b} l_i
    each micro-batch back-propagates its *sum*; gradients are divided by sum_b |M_b|
    before the optimizer step (exact regardless of micro-batch sizes).
  * bf16 autocast on Ampere+ (fp16 + GradScaler fallback), fp32 losses.
  * Optional gradient checkpointing, per-process VRAM cap, OOM recovery that skips the
    batch and halves the node budget.

Multi-task loss
    l_i = BCE_w(z_i, y_i)                                  binary, w_pos = N_neg / N_pos
        + lambda * y_i * mean_k BCE_wk(t_ik, y_ik)          smell types, positive nodes only
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse  # noqa: E402
import copy  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from contextlib import nullcontext  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Dict, Iterator, List, Optional  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,  # noqa: E402
                             precision_score, recall_score, roc_auc_score)
from torch.utils.data import Dataset, Sampler  # noqa: E402
from torch_geometric.data import Data  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.entities import aggregate, entity_ids  # noqa: E402
from src.common.io_utils import file_sha256  # noqa: E402
from src.common.smells import DESIGN_SMELL_TYPES  # noqa: E402
from src.gnn.gnn_model import NUM_EDGE_TYPES, NodusGNN  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("nodus.train")

GIB = 1024 ** 3
MASKS = ("train_mask", "val_mask", "test_mask", "expert_mask")


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def to_lean(data) -> Data:
    """Keep only the tensors needed for training (drops python lists / metadata)."""
    n = int(data.num_nodes)
    edge_attr = getattr(data, "edge_attr", None)
    if edge_attr is None:
        edge_attr = torch.zeros(data.edge_index.size(1), dtype=torch.long)
    edge_attr = edge_attr.view(-1).long().clamp(0, NUM_EDGE_TYPES - 1)
    y = data.y.view(-1).float()
    if y.numel() != n:
        raise ValueError(f"y has {y.numel()} entries for {n} nodes - run label_mapper.py first.")
    y_smell = getattr(data, "y_smell", None)
    y_smell = (y_smell.float() if y_smell is not None and y_smell.size(0) == n
               else torch.zeros((n, 0), dtype=torch.float32))
    masks = {}
    for m in MASKS:
        t = getattr(data, m, None)
        masks[m] = t.view(-1).bool() if t is not None else torch.zeros(n, dtype=torch.bool)
    # graph-local entity id per node (src/common/entities.py); named so PyG does not offset it
    # when batching (attributes containing "index" are shifted by num_nodes)
    ent = torch.full((n,), -1, dtype=torch.int32)
    types, starts = getattr(data, "node_types", None), getattr(data, "line_numbers", None)
    if types is not None and starts is not None and len(types) == n:
        ends = getattr(data, "end_lines", None)
        ends = starts if ends is None else ends
        ent = torch.from_numpy(entity_ids(types, getattr(data, "node_names", None),
                                          torch.as_tensor(starts).view(-1).numpy(),
                                          torch.as_tensor(ends).view(-1).numpy()).astype(np.int32))
    return Data(x=data.x.float().contiguous(), edge_index=data.edge_index.long().contiguous(),
                edge_attr=edge_attr.contiguous(), y=y, y_smell=y_smell, num_nodes=n,
                entity_local=ent, **masks)


def compact(d: Data) -> Data:
    """RAM-compact copy for the preload cache: fp16 features, bool smell targets, int32 edges,
    uint8 edge types (~3x smaller than the float32/int64 training layout)."""
    out = copy.copy(d)
    out.x = d.x.half()
    out.y_smell = d.y_smell.bool()
    out.edge_index = d.edge_index.int()
    out.edge_attr = d.edge_attr.to(torch.uint8)
    return out


def expand(d: Data) -> Data:
    """Inverse of :func:`compact` (training layout)."""
    if d.x.dtype == torch.float32:
        return d
    out = copy.copy(d)
    out.x = d.x.float()
    out.y_smell = d.y_smell.float()
    out.edge_index = d.edge_index.long()
    out.edge_attr = d.edge_attr.long()
    return out


class LeanGraphDataset(Dataset):
    """Loads embedded .pt graphs; preloads compact lean copies into RAM or reads lazily."""

    def __init__(self, root: Path, preload: bool = True):
        self.files = sorted(root.glob("*.pt"))
        if not self.files:
            raise FileNotFoundError(f"No .pt graphs in {root}. Run embedder.py first.")
        self.preload = preload
        self.cache: List[Data] = []
        self.num_nodes: List[int] = []
        self.mask_counts: List[Dict[str, int]] = []
        self.backend = "unknown"
        self.feature_schema = 1
        good: List[Path] = []
        for i, f in enumerate(self.files):
            try:
                raw = torch.load(f, map_location="cpu", weights_only=False)
                if i == 0:
                    self.backend = str(getattr(raw, "backend", "unknown"))
                    self.feature_schema = int(getattr(raw, "feature_schema", 1))
                d = to_lean(raw)
                del raw
            except Exception as e:  # noqa: BLE001
                logger.error(f"Skipping {f.name}: {e}")
                continue
            good.append(f)
            self.num_nodes.append(int(d.num_nodes))
            self.mask_counts.append({m: int(getattr(d, m).sum()) for m in MASKS})
            if preload:
                self.cache.append(compact(d))
            if (i + 1) % 1000 == 0:
                logger.info(f"  loaded {i + 1}/{len(self.files)} graphs")
        self.files = good
        gc.collect()

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Data:
        if self.preload:
            return expand(self.cache[idx])
        return to_lean(torch.load(self.files[idx], map_location="cpu", weights_only=False))

    def indices_with(self, mask: str) -> List[int]:
        return [i for i, c in enumerate(self.mask_counts) if c[mask] > 0]


class NodeBudgetBatchSampler(Sampler[List[int]]):
    """Greedy packing of graphs into batches bounded by `max_graphs` and `max_nodes`."""

    def __init__(self, num_nodes: List[int], indices: List[int], max_nodes: int,
                 max_graphs: int, shuffle: bool, seed: int = 42):
        self.num_nodes = num_nodes
        self.indices = list(indices)
        self.max_nodes = max_nodes
        self.max_graphs = max_graphs
        self.shuffle = shuffle
        self.epoch = 0
        self.seed = seed

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _batches(self) -> List[List[int]]:
        order = list(self.indices)
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(order)
        batches, cur, cur_nodes = [], [], 0
        for i in order:
            n = self.num_nodes[i]
            if cur and (cur_nodes + n > self.max_nodes or len(cur) >= self.max_graphs):
                batches.append(cur)
                cur, cur_nodes = [], 0
            cur.append(i)
            cur_nodes += n
        if cur:
            batches.append(cur)
        return batches

    def __iter__(self) -> Iterator[List[int]]:
        yield from self._batches()

    def __len__(self) -> int:
        return len(self._batches())


# ----------------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------------
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Note: PyG scatter-add on CUDA is not bit-deterministic; report mean +/- std over seeds.


def select_device(force_cpu: bool, vram_fraction: float) -> torch.device:
    if force_cpu or not torch.cuda.is_available():
        logger.warning("CUDA unavailable or disabled - training on CPU.")
        return torch.device("cpu")
    dev = torch.device("cuda:0")
    try:
        a = torch.randn(64, 64, device=dev)
        (a @ a).sum().item()
        del a
        props = torch.cuda.get_device_properties(dev)
        total = props.total_memory / GIB
        torch.cuda.set_per_process_memory_fraction(vram_fraction, dev)
        logger.info(f"GPU: {props.name} | sm_{props.major}{props.minor} | {total:.2f} GiB total | "
                    f"cap {vram_fraction:.0%} = {total * vram_fraction:.2f} GiB")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.empty_cache()
        return dev
    except Exception as e:  # noqa: BLE001
        logger.error(f"CUDA initialisation failed ({e}); falling back to CPU.")
        return torch.device("cpu")


def cuda_mem(device: torch.device) -> str:
    if device.type != "cuda":
        return "cpu"
    return (f"alloc {torch.cuda.memory_allocated(device) / GIB:.2f} GiB | "
            f"peak {torch.cuda.max_memory_allocated(device) / GIB:.2f} GiB")


def free_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def compute_metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    m: Dict[str, float] = {"n": float(y_true.size), "pos": float(y_true.sum()), "threshold": float(threshold)}
    has_both = 0 < y_true.sum() < y_true.size
    pred = (prob >= threshold).astype(np.int64)
    m["precision"] = float(precision_score(y_true, pred, zero_division=0))
    m["recall"] = float(recall_score(y_true, pred, zero_division=0))
    m["f1"] = float(f1_score(y_true, pred, zero_division=0))
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    m.update(tp=tp, fp=fp, fn=fn, tn=int(y_true.size - tp - fp - fn))
    if has_both:
        m["roc_auc"] = float(roc_auc_score(y_true, prob))
        m["ap"] = float(average_precision_score(y_true, prob))
        prec, rec, thr = precision_recall_curve(y_true, prob)
        f1s = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
        best = int(np.argmax(f1s))
        m["best_f1"], m["best_threshold"] = float(f1s[best]), float(thr[best])
    else:
        m["roc_auc"] = m["ap"] = m["best_f1"] = float("nan")
        m["best_threshold"] = threshold
    return m


def type_metrics(y_types: np.ndarray, p_types: np.ndarray) -> Dict[str, object]:
    """Per-type AP on positive (smelly) nodes; macro over types with both classes present."""
    per = {}
    for k, name in enumerate(DESIGN_SMELL_TYPES[: y_types.shape[1]]):
        col = y_types[:, k]
        if 0 < col.sum() < col.size:
            per[name] = {"ap": float(average_precision_score(col, p_types[:, k])), "support": int(col.sum())}
    macro = float(np.mean([v["ap"] for v in per.values()])) if per else float("nan")
    return {"macro_ap": macro, "per_type": per}


def entity_metrics(keys: np.ndarray, y: np.ndarray, p: np.ndarray, learn: Optional[np.ndarray],
                   threshold: float = 0.5) -> Dict[str, object]:
    """Function / class level metrics (src/common/entities.py): an entity is positive if any of
    its nodes is, its score is the max node probability.

    ``entity_learnable`` drops entities that are positive *only* through smell types with too
    little training support to be learnable (e.g. Shotgun Surgery, Divergent Change); entities
    without any label stay as negatives."""
    extra = {"learn": learn} if learn is not None else None
    g = aggregate(keys, y, p, extra)
    out: Dict[str, object] = {}
    if g["y"].size == 0:
        return out
    out["entity"] = compute_metrics(g["y"], g["p"], threshold)
    if learn is not None:
        keep = (g["y"] == 0) | g["learn"]
        out["entity_learnable"] = compute_metrics(g["y"][keep], g["p"][keep], threshold)
        out["entity_learnable"]["excluded_unlearnable_positives"] = int((~keep).sum())
    return out


# ----------------------------------------------------------------------------
# Train / eval
# ----------------------------------------------------------------------------
class Trainer:
    def __init__(self, args, model: NodusGNN, device: torch.device, pos_weight: float,
                 type_pos_weight: Optional[torch.Tensor]):
        self.args = args
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="max", factor=0.5, patience=args.lr_patience, min_lr=1e-5)
        pw = torch.tensor([pos_weight], dtype=torch.float32, device=device)
        self.crit_sum = nn.BCEWithLogitsLoss(pos_weight=pw, reduction="sum")
        self.type_crit = (nn.BCEWithLogitsLoss(pos_weight=type_pos_weight.to(device), reduction="none")
                          if type_pos_weight is not None else None)

        use_amp = device.type == "cuda" and not args.no_amp
        if use_amp and torch.cuda.is_bf16_supported():
            self.amp_dtype = torch.bfloat16
        elif use_amp:
            self.amp_dtype = torch.float16
        else:
            self.amp_dtype = None
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_dtype == torch.float16)
        self.oom_events = 0
        self.opt_steps = 0
        logger.info(f"AMP: {self.amp_dtype or 'disabled'} | pos_weight={pos_weight:.3f} | "
                    f"type head: {'on' if self.type_crit is not None else 'off'}")

    def autocast(self):
        if self.amp_dtype is None:
            return nullcontext()
        return torch.autocast(device_type="cuda", dtype=self.amp_dtype)

    def _loss_sum(self, logits, type_logits, batch, mask) -> torch.Tensor:
        loss = self.crit_sum(logits[mask].float(), batch.y[mask])
        if self.type_crit is not None and type_logits is not None and batch.y_smell.size(1) > 0:
            pos = mask & (batch.y > 0.5)
            if pos.any():
                t = self.type_crit(type_logits[pos].float(), batch.y_smell[pos])
                loss = loss + self.args.type_loss_weight * t.mean(dim=1).sum()
        return loss

    def _optimizer_step(self, window_nodes: int) -> None:
        if self.scaler.is_enabled():
            self.scaler.unscale_(self.optimizer)
        inv = 1.0 / float(window_nodes)
        for p in self.model.parameters():
            if p.grad is not None:
                p.grad.mul_(inv)
        if self.args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)
        if self.scaler.is_enabled():
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.opt_steps += 1
        if self.device.type == "cuda" and self.opt_steps % self.args.empty_cache_every == 0:
            torch.cuda.empty_cache()

    def _handle_oom(self, sampler: NodeBudgetBatchSampler, where: str) -> None:
        self.oom_events += 1
        self.optimizer.zero_grad(set_to_none=True)
        free_cuda(self.device)
        old = sampler.max_nodes
        sampler.max_nodes = max(self.args.min_nodes, old // 2)
        logger.warning(f"CUDA OOM during {where} (#{self.oom_events}); node budget {old} -> {sampler.max_nodes}.")
        if self.oom_events > self.args.max_oom:
            raise RuntimeError(f"Exceeded --max-oom={self.args.max_oom} OOM events.")

    def train_epoch(self, loader: DataLoader, sampler: NodeBudgetBatchSampler) -> float:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        accum = self.args.accum_steps
        total_loss, total_nodes = 0.0, 0
        window_nodes, window_batches = 0, 0
        num_batches = len(sampler)
        for b_idx, batch in enumerate(loader):
            is_last = b_idx == num_batches - 1
            try:
                batch = batch.to(self.device, non_blocking=True)
                mask = batch.train_mask
                n_mask = int(mask.sum().item())
                if n_mask > 0:
                    with self.autocast():
                        logits, type_logits = self.model.forward_all(batch.x, batch.edge_index, batch.edge_attr)
                    loss_sum = self._loss_sum(logits, type_logits, batch, mask)
                    if not torch.isfinite(loss_sum):
                        logger.warning(f"Non-finite loss in batch {b_idx}; skipped.")
                        self.optimizer.zero_grad(set_to_none=True)
                        window_nodes = window_batches = 0
                        continue
                    self.scaler.scale(loss_sum).backward()
                    total_loss += float(loss_sum.detach())
                    total_nodes += n_mask
                    window_nodes += n_mask
                    window_batches += 1
                    del logits, type_logits, loss_sum
                del batch
            except torch.cuda.OutOfMemoryError:
                batch = None  # noqa: F841 - drop the reference so its GPU memory can be freed
                self._handle_oom(sampler, f"train batch {b_idx}")
                window_nodes = window_batches = 0
                continue
            if window_batches > 0 and (window_batches >= accum or is_last):
                try:
                    self._optimizer_step(window_nodes)
                except torch.cuda.OutOfMemoryError:
                    self._handle_oom(sampler, "optimizer step")
                window_nodes = window_batches = 0
        return total_loss / max(1, total_nodes)

    @torch.no_grad()
    def predict(self, loader: DataLoader, sampler: NodeBudgetBatchSampler, mask_name: str):
        """Returns (y, prob, y_types, p_types, mean binary loss, entity keys, learnable flags) over
        nodes of ``mask_name``. Entity keys are unique across the whole pass (-1 = no entity)."""
        self.model.eval()
        probs, ys, yts, pts, keys, learns = [], [], [], [], [], []
        loss_total, n_total = 0.0, 0
        learn_cols = getattr(self, "learnable_types", None)
        for b_idx, batch in enumerate(loader):
            try:
                batch = batch.to(self.device, non_blocking=True)
                mask = getattr(batch, mask_name)
                if int(mask.sum()) == 0:
                    continue
                with self.autocast():
                    logits, type_logits = self.model.forward_all(batch.x, batch.edge_index, batch.edge_attr)
                lg = logits[mask].float()
                yt = batch.y[mask]
                loss_total += float(self.crit_sum(lg, yt))
                n_total += int(yt.numel())
                probs.append(torch.sigmoid(lg).cpu())
                ys.append(yt.cpu())
                ent = batch.entity_local[mask].long() if hasattr(batch, "entity_local") \
                    else torch.full_like(yt, -1, dtype=torch.long)
                g = batch.batch[mask].long() if getattr(batch, "batch", None) is not None \
                    else torch.zeros_like(ent)
                # (batch, graph-in-batch, local entity) -> one int64 key; graphs < 2^20 nodes
                keys.append(torch.where(ent >= 0, (b_idx << 40) | (g << 20) | ent.clamp_min(0),
                                        torch.full_like(ent, -1)).cpu())
                if learn_cols is not None and batch.y_smell.size(1) == learn_cols.numel():
                    learns.append((batch.y_smell[mask][:, learn_cols.to(batch.y_smell.device)] > 0.5)
                                  .any(1).cpu())
                if type_logits is not None and batch.y_smell.size(1) > 0:
                    pos = mask & (batch.y > 0.5)
                    if pos.any():
                        yts.append(batch.y_smell[pos].cpu())
                        pts.append(torch.sigmoid(type_logits[pos].float()).cpu())
                del batch, logits, type_logits
            except torch.cuda.OutOfMemoryError:
                batch = None  # noqa: F841 - drop the reference so its GPU memory can be freed
                self._handle_oom(sampler, f"eval batch {b_idx}")
        free_cuda(self.device)
        if not probs:
            return None
        y = torch.cat(ys).numpy().astype(np.int64)
        p = torch.cat(probs).numpy().astype(np.float64)
        y_t = torch.cat(yts).numpy() if yts else None
        p_t = torch.cat(pts).numpy() if pts else None
        k = torch.cat(keys).numpy()
        lr = torch.cat(learns).numpy() if len(learns) == len(ys) and learns else None
        return y, p, y_t, p_t, loss_total / max(1, n_total), k, lr

    def evaluate(self, loader, sampler, mask_name: str, threshold: float = 0.5,
                 entity_threshold: float = 0.5) -> Dict[str, object]:
        out = self.predict(loader, sampler, mask_name)
        if out is None:
            return {"loss": float("nan")}
        y, p, y_t, p_t, loss, keys, learn = out
        m: Dict[str, object] = compute_metrics(y, p, threshold)
        m["loss"] = loss
        if y_t is not None:
            m["types"] = type_metrics(y_t, p_t)
        m.update(entity_metrics(keys, y, p, learn, entity_threshold))
        return m


def select_score(metrics: Dict[str, object], key: str) -> float:
    v = metrics.get(key, float("nan"))
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return -float(metrics.get("loss", float("inf")))
    return float(v)


def save_checkpoint(path: Path, model: NodusGNN, epoch: int, metrics: Dict, args, feature_dim: int,
                    provenance: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "model_config": model.config,
        "feature_dim": feature_dim,
        "epoch": epoch,
        "val_metrics": metrics,
        "threshold": float(metrics.get("best_threshold", 0.5)),
        "train_args": vars(args),
        **provenance,
    }, tmp)
    os.replace(tmp, path)


def _loader(dataset, idx, args, shuffle, pin):
    sampler = NodeBudgetBatchSampler(dataset.num_nodes, idx, args.max_nodes, args.batch_size,
                                     shuffle=shuffle, seed=args.seed)
    return DataLoader(dataset, batch_sampler=sampler, num_workers=0, pin_memory=pin), sampler


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Nodus - VRAM-optimised GNN training")
    p.add_argument("--data-dir", default="data/embedded")
    p.add_argument("--labeled-manifest", default="data/labeled/manifest.json")
    p.add_argument("--embedder-path", default="src/gnn/weights/embedder.joblib")
    p.add_argument("--weights", default="src/gnn/weights/best_model.pth")
    p.add_argument("--results", default=None, help="JSON with held-out results (default: next to weights)")
    p.add_argument("--arch", default="gatv2", choices=["gatv2", "gin"])
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--layers", type=int, default=3, choices=[2, 3])
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--type-loss-weight", type=float, default=0.5, help="0 disables the smell-type head")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--batch-size", type=int, default=4, help="max graphs per micro-batch")
    p.add_argument("--max-nodes", type=int, default=20000, help="max nodes per micro-batch")
    p.add_argument("--min-nodes", type=int, default=1000)
    p.add_argument("--accum-steps", type=int, default=4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--vram-fraction", type=float, default=0.85)
    p.add_argument("--empty-cache-every", type=int, default=5)
    p.add_argument("--max-oom", type=int, default=20)
    p.add_argument("--patience", type=int, default=20, help="early-stopping epochs without val improvement")
    p.add_argument("--lr-patience", type=int, default=6)
    p.add_argument("--select-metric", default="ap", choices=["ap", "best_f1", "roc_auc", "f1"])
    p.add_argument("--no-preload", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-only", action="store_true",
                   help="skip training; re-score --weights on val/test/expert (e.g. after relabelling)")
    p.add_argument("--learnable-min-support", type=int, default=200,
                   help="smell types with fewer positive training nodes count as unlearnable "
                        "in the entity_learnable metric")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = select_device(args.cpu, args.vram_fraction)

    dataset = LeanGraphDataset(Path(args.data_dir), preload=not args.no_preload)
    feature_dim = int(dataset[0].x.size(1))
    num_types = int(dataset[0].y_smell.size(1)) if args.type_loss_weight > 0 else 0

    train_idx, val_idx = dataset.indices_with("train_mask"), dataset.indices_with("val_mask")
    test_idx, expert_idx = dataset.indices_with("test_mask"), dataset.indices_with("expert_mask")
    if not train_idx or not val_idx:
        logger.error("Need train and validation graphs. Re-run label_mapper.py.")
        sys.exit(1)
    overlap = set(train_idx) & set(test_idx)
    if overlap:
        logger.warning(f"{len(overlap)} graphs contain both train and test nodes (node split -> leakage).")

    # class balance over training nodes
    n_pos = n_train = 0
    type_pos = torch.zeros(num_types)
    for i in train_idx:
        d = dataset[i]
        m = d.train_mask
        n_train += int(m.sum())
        pos = m & (d.y > 0.5)
        n_pos += int(pos.sum())
        if num_types:
            type_pos += d.y_smell[pos].sum(0)
    if n_pos == 0:
        logger.error("No positive training nodes. Check label_mapper.py output.")
        sys.exit(1)
    pos_weight = (n_train - n_pos) / n_pos
    type_pw = None
    if num_types:
        type_pw = ((n_pos - type_pos) / type_pos.clamp_min(1)).clamp(1.0, 50.0)
    logger.info(f"Graphs train/val/test/expert: {len(train_idx)}/{len(val_idx)}/{len(test_idx)}/"
                f"{len(expert_idx)} | feature dim {feature_dim} | train nodes {n_train} "
                f"({n_pos / n_train:.2%} smelly) | smell types {num_types}")

    pin = device.type == "cuda"
    train_loader, train_sampler = _loader(dataset, train_idx, args, True, pin)
    val_loader, val_sampler = _loader(dataset, val_idx, args, False, pin)

    model = NodusGNN(in_dim=feature_dim, hidden_dim=args.hidden_dim, num_layers=args.layers, arch=args.arch,
                     heads=args.heads, dropout=args.dropout, gradient_checkpointing=args.grad_checkpointing,
                     num_smell_types=num_types)
    model.set_output_bias(n_pos / n_train)
    logger.info(f"Model: {args.arch.upper()} x{args.layers}, hidden {args.hidden_dim}, "
                f"{model.num_parameters():,} params")

    split_info = {}
    mp = Path(args.labeled_manifest)
    if mp.exists():
        try:
            man = json.loads(mp.read_text(encoding="utf-8"))
            split_info = {k: man.get(k) for k in ("split_mode", "val_ratio", "test_ratio", "test_repos",
                                                  "val_repos", "seed", "splits")}
        except (json.JSONDecodeError, OSError):
            pass
    provenance = {"graph_backend": dataset.backend, "feature_schema": dataset.feature_schema,
                  "smell_types": DESIGN_SMELL_TYPES[:num_types],
                  "smell_type_support": [int(v) for v in type_pos.tolist()] if num_types else [],
                  "embedder_path": args.embedder_path,
                  "embedder_sha256": file_sha256(Path(args.embedder_path)),
                  "split_info": split_info}

    trainer = Trainer(args, model, device, pos_weight, type_pw)
    if num_types:
        # smell types with enough training positives to be learnable at all; the expert split
        # also contains design smells no static oracle produces (Shotgun Surgery, ...)
        trainer.learnable_types = type_pos >= args.learnable_min_support
        provenance["learnable_types"] = [t for t, ok in zip(DESIGN_SMELL_TYPES, trainer.learnable_types.tolist()) if ok]
    weights_path = Path(args.weights)
    best_score, best_epoch, stale = -float("inf"), -1, 0
    history = []
    t_start = time.time()
    peak_vram = 0.0
    results_path = Path(args.results) if args.results else weights_path.with_name(f"eval_results_seed{args.seed}.json")
    previous: Dict[str, object] = {}
    if args.eval_only:
        if not weights_path.exists():
            logger.error(f"--eval-only: {weights_path} does not exist.")
            sys.exit(1)
        if results_path.exists():
            previous = json.loads(results_path.read_text(encoding="utf-8"))
        logger.info(f"--eval-only: re-scoring {weights_path} (training fields kept from {results_path.name})")
    try:
        for epoch in range(1, 0 if args.eval_only else args.epochs + 1):
            t0 = time.time()
            train_sampler.set_epoch(epoch)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            train_loss = trainer.train_epoch(train_loader, train_sampler)
            val = trainer.evaluate(val_loader, val_sampler, "val_mask")
            score = select_score(val, args.select_metric)
            trainer.scheduler.step(score)
            lr = trainer.optimizer.param_groups[0]["lr"]
            if device.type == "cuda":
                peak_vram = max(peak_vram, torch.cuda.max_memory_allocated(device) / GIB)
            improved = score > best_score + 1e-4
            if improved:
                best_score, best_epoch, stale = score, epoch, 0
                save_checkpoint(weights_path, model, epoch, val, args, feature_dim, provenance)
            else:
                stale += 1
            row = {"epoch": epoch, "train_loss": train_loss, "lr": lr, "epoch_seconds": time.time() - t0}
            row.update({f"val_{k}": v for k, v in val.items() if not isinstance(v, dict)})
            if "types" in val:
                row["val_type_macro_ap"] = val["types"]["macro_ap"]
            if "entity" in val:
                row["val_entity_ap"] = val["entity"].get("ap")
                row["val_entity_roc_auc"] = val["entity"].get("roc_auc")
            history.append(row)
            logger.info(f"Epoch {epoch:03d} | train {train_loss:.4f} | val loss {val.get('loss', float('nan')):.4f} "
                        f"AP {val.get('ap', float('nan')):.4f} AUC {val.get('roc_auc', float('nan')):.4f} "
                        f"bestF1 {val.get('best_f1', float('nan')):.4f} "
                        f"entAP {val.get('entity', {}).get('ap', float('nan')):.4f} | lr {lr:.1e} | "
                        f"{time.time() - t0:.1f}s | {cuda_mem(device)}" + ("  * saved" if improved else ""))
            free_cuda(device)
            if stale >= args.patience:
                logger.info(f"Early stopping at epoch {epoch} (no val improvement for {args.patience} epochs).")
                break
    except KeyboardInterrupt:
        logger.warning("Training interrupted; evaluating the best checkpoint so far.")
    finally:
        if not args.eval_only:
            hist_path = weights_path.parent / "train_history.json"
            hist_path.parent.mkdir(parents=True, exist_ok=True)
            with open(hist_path, "w", encoding="utf-8") as fh:
                json.dump(history, fh, indent=2, default=float)

    # ---------------- held-out evaluation of the selected checkpoint ----------------
    if not weights_path.exists():
        logger.error("No checkpoint was saved.")
        sys.exit(1)
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    val_best = trainer.evaluate(val_loader, val_sampler, "val_mask")
    # both decision thresholds (node level and function/class level) come from validation only
    threshold = float(val_best.get("best_threshold", 0.5))
    ent_threshold = float(val_best.get("entity", {}).get("best_threshold", 0.5))
    val_at_t = trainer.evaluate(val_loader, val_sampler, "val_mask", threshold, ent_threshold)
    if args.eval_only:
        train_fields = {k: previous.get(k) for k in ("best_epoch", "epochs_run", "train_minutes",
                                                     "peak_vram_gib", "oom_events")}
        best_epoch = int(previous.get("best_epoch") or ckpt.get("epoch", -1))
    else:
        train_fields = {"best_epoch": best_epoch, "epochs_run": len(history),
                        "train_minutes": (time.time() - t_start) / 60, "peak_vram_gib": peak_vram,
                        "oom_events": trainer.oom_events}
    results = {"seed": args.seed, **train_fields,
               "selection_metric": args.select_metric, "threshold_from_val": threshold,
               "entity_threshold_from_val": ent_threshold,
               "learnable_min_support": args.learnable_min_support,
               "learnable_types": provenance.get("learnable_types", []),
               "graph_backend": dataset.backend, "split_info": split_info, "val": val_at_t}
    for name, idx, mask in (("test", test_idx, "test_mask"), ("expert", expert_idx, "expert_mask")):
        if idx:
            loader, sampler = _loader(dataset, idx, args, False, pin)
            results[name] = trainer.evaluate(loader, sampler, mask, threshold, ent_threshold)
            r = results[name]
            logger.info(f"[{name}] node   AUC {r.get('roc_auc', float('nan')):.4f} AP {r.get('ap', float('nan')):.4f} "
                        f"P {r.get('precision', 0):.4f} R {r.get('recall', 0):.4f} F1 {r.get('f1', 0):.4f} "
                        f"@ val-threshold {threshold:.4f}")
            for lvl in ("entity", "entity_learnable"):
                e = r.get(lvl)
                if e:
                    logger.info(f"[{name}] {lvl:<16} n={int(e['n'])} pos={int(e['pos'])} "
                                f"AUC {e.get('roc_auc', float('nan')):.4f} AP {e.get('ap', float('nan')):.4f} "
                                f"P {e['precision']:.4f} R {e['recall']:.4f} F1 {e['f1']:.4f} "
                                f"@ val-threshold {ent_threshold:.4f}")
        else:
            logger.warning(f"No {name} graphs - {name} metrics unavailable.")

    ckpt.update({"threshold": threshold, "entity_threshold": ent_threshold, "heldout_results": results})
    torch.save(ckpt, weights_path)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, default=float)
    if args.eval_only:
        logger.info(f"Re-scored checkpoint (epoch {best_epoch}) | results -> {results_path}")
    else:
        logger.info(f"Best {args.select_metric} {best_score:.4f} at epoch {best_epoch} | results -> {results_path}")


if __name__ == "__main__":
    main()
