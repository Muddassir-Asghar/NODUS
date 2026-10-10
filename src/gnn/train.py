#!/usr/bin/env python3
"""
Nodus - Architecture-Aware Multi-Agent System for Repository-Level Refactoring
Phase 2 / Step 4: VRAM-Optimised Training Loop (src/gnn/train.py)

Trains NodusGNN for node-level smell detection under a hard 8 GB VRAM budget
(RTX 5060 Laptop).

Memory strategy
  * Lean tensors only: string metadata (node_codes, node_types ...) is stripped before
    batching; only x / edge_index / edge_attr / y / masks ever reach the GPU.
  * Node-budget batching: a custom batch sampler packs graphs until `--max-nodes`
    or `--batch-size` is reached, so one huge graph can never be co-batched with
    others into an OOM. PyG collates a batch into a block-diagonal sparse adjacency
    (edge_index of graph k shifted by the node offset of graphs < k) - no dense N x N.
  * Gradient accumulation over `--accum-steps` micro-batches with an *exact*
    node-weighted mean (see below).
  * Mixed precision: bf16 autocast on Ampere+ (no GradScaler needed), fp16 +
    GradScaler fallback; loss always computed in fp32.
  * Optional gradient checkpointing, per-process VRAM cap, expandable allocator
    segments, periodic torch.cuda.empty_cache(), and OOM recovery that skips the
    batch and halves the node budget instead of crashing.

Loss math (exact accumulation)
    For an accumulation window W of micro-batches with masked train nodes M_b,
        L_W = (1 / sum_b |M_b|) * sum_b sum_{i in M_b} l_i
        l_i = -[ w_pos * y_i * log s(z_i) + (1 - y_i) * log(1 - s(z_i)) ],  w_pos = N_neg / N_pos
    Each micro-batch back-propagates its *sum* (reduction="sum"); right before the
    optimizer step every gradient is divided by sum_b |M_b|. This equals the gradient
    of L_W exactly, independent of how many nodes each micro-batch held (dividing
    each micro-batch mean by accum_steps is only exact for equal-sized batches).
"""

import os

# Must be set before CUDA is initialised: reduces fragmentation on small-VRAM GPUs.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import gc
import json
import logging
import math
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from torch.utils.data import Dataset, Sampler
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.gnn.gnn_model import NUM_EDGE_TYPES, NodusGNN  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("nodus.train")

GIB = 1024 ** 3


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
    return Data(
        x=data.x.float().contiguous(),
        edge_index=data.edge_index.long().contiguous(),
        edge_attr=edge_attr.contiguous(),
        y=y,
        train_mask=data.train_mask.view(-1).bool(),
        val_mask=data.val_mask.view(-1).bool(),
        num_nodes=n,
    )


class LeanGraphDataset(Dataset):
    """Loads embedded .pt graphs; preloads lean copies into RAM (CPU) or reads lazily."""

    def __init__(self, root: Path, preload: bool = True):
        self.files = sorted(root.glob("*.pt"))
        if not self.files:
            raise FileNotFoundError(f"No .pt graphs in {root}. Run embedder.py first.")
        self.preload = preload
        self.cache: List[Data] = []
        self.num_nodes: List[int] = []
        bad: List[str] = []
        for f in self.files:
            try:
                d = to_lean(torch.load(f, map_location="cpu", weights_only=False))
                self.num_nodes.append(int(d.num_nodes))
                if preload:
                    self.cache.append(d)
                else:
                    del d
            except Exception as e:
                bad.append(f.name)
                logger.error(f"Skipping {f.name}: {e}")
        if bad:
            self.files = [f for f in self.files if f.name not in set(bad)]
        gc.collect()

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Data:
        if self.preload:
            return self.cache[idx]
        return to_lean(torch.load(self.files[idx], map_location="cpu", weights_only=False))


class NodeBudgetBatchSampler(Sampler[List[int]]):
    """
    Greedy packing of graphs into batches bounded by both `max_graphs` and `max_nodes`.
    A single graph larger than `max_nodes` is emitted alone (cannot be split here).
    """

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


def select_device(force_cpu: bool, vram_fraction: float) -> torch.device:
    if force_cpu or not torch.cuda.is_available():
        logger.warning("CUDA unavailable or disabled - training on CPU.")
        return torch.device("cpu")
    dev = torch.device("cuda:0")
    try:
        # Smoke-test kernels: catches wheels built without this GPU's arch (e.g. sm_120 on old CUDA)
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
    except Exception as e:
        logger.error(f"CUDA initialisation failed ({e}); falling back to CPU. "
                     f"For RTX 50-series install a CUDA 12.8+ PyTorch build.")
        return torch.device("cpu")


def cuda_mem(device: torch.device) -> str:
    if device.type != "cuda":
        return "cpu"
    return (f"alloc {torch.cuda.memory_allocated(device) / GIB:.2f} GiB | "
            f"reserved {torch.cuda.memory_reserved(device) / GIB:.2f} GiB | "
            f"peak {torch.cuda.max_memory_allocated(device) / GIB:.2f} GiB")


def free_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def compute_metrics(y_true: np.ndarray, prob: np.ndarray) -> Dict[str, float]:
    m: Dict[str, float] = {"n": float(y_true.size), "pos": float(y_true.sum())}
    has_both = 0 < y_true.sum() < y_true.size
    pred = (prob >= 0.5).astype(np.int64)
    m["precision@0.5"] = precision_score(y_true, pred, zero_division=0)
    m["recall@0.5"] = recall_score(y_true, pred, zero_division=0)
    m["f1@0.5"] = f1_score(y_true, pred, zero_division=0)
    if has_both:
        m["roc_auc"] = roc_auc_score(y_true, prob)
        m["ap"] = average_precision_score(y_true, prob)
        prec, rec, thr = precision_recall_curve(y_true, prob)
        f1s = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
        best = int(np.argmax(f1s))
        m["best_f1"], m["best_threshold"] = float(f1s[best]), float(thr[best])
    else:
        m["roc_auc"] = m["ap"] = m["best_f1"] = float("nan")
        m["best_threshold"] = 0.5
    return m


# ----------------------------------------------------------------------------
# Train / eval
# ----------------------------------------------------------------------------
class Trainer:
    def __init__(self, args, model: NodusGNN, device: torch.device, pos_weight: float):
        self.args = args
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="max", factor=0.5, patience=args.lr_patience, min_lr=1e-5)
        pw = torch.tensor([pos_weight], dtype=torch.float32, device=device)
        self.crit_sum = nn.BCEWithLogitsLoss(pos_weight=pw, reduction="sum")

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
        logger.info(f"AMP: {self.amp_dtype or 'disabled'} | GradScaler: {self.scaler.is_enabled()} | "
                    f"pos_weight={pos_weight:.3f}")

    def autocast(self):
        if self.amp_dtype is None:
            return nullcontext()
        return torch.autocast(device_type="cuda", dtype=self.amp_dtype)

    def _optimizer_step(self, window_nodes: int) -> None:
        if self.scaler.is_enabled():
            self.scaler.unscale_(self.optimizer)  # grads must be unscaled before manual division/clipping
        inv = 1.0 / float(window_nodes)
        for p in self.model.parameters():
            if p.grad is not None:
                p.grad.mul_(inv)  # sum-loss gradients -> exact node-weighted mean over the window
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
        logger.warning(f"CUDA OOM during {where} (event #{self.oom_events}); batch skipped, "
                       f"node budget {old} -> {sampler.max_nodes}. {cuda_mem(self.device)}")
        if self.oom_events > self.args.max_oom:
            raise RuntimeError(f"Exceeded --max-oom={self.args.max_oom} OOM events. Reduce --hidden-dim, "
                               f"--heads or enable --grad-checkpointing.")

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
                        logits = self.model(batch.x, batch.edge_index, batch.edge_attr)
                    # fp32 loss for numerical stability of log-sigmoid under bf16/fp16
                    loss_sum = self.crit_sum(logits[mask].float(), batch.y[mask])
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
                    del logits, loss_sum
                del batch
            except torch.cuda.OutOfMemoryError:
                batch = logits = loss_sum = None  # drop references before freeing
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
    def evaluate(self, loader: DataLoader, sampler: NodeBudgetBatchSampler, mask_name: str) -> Dict[str, float]:
        self.model.eval()
        probs, ys = [], []
        loss_total, n_total = 0.0, 0
        for b_idx, batch in enumerate(loader):
            try:
                batch = batch.to(self.device, non_blocking=True)
                mask = getattr(batch, mask_name)
                if int(mask.sum()) == 0:
                    continue
                with self.autocast():
                    logits = self.model(batch.x, batch.edge_index, batch.edge_attr)
                lg = logits[mask].float()
                yt = batch.y[mask]
                loss_total += float(self.crit_sum(lg, yt))
                n_total += int(yt.numel())
                probs.append(torch.sigmoid(lg).cpu())
                ys.append(yt.cpu())
                del batch, logits, lg, yt
            except torch.cuda.OutOfMemoryError:
                batch = logits = None
                self._handle_oom(sampler, f"eval batch {b_idx}")
        free_cuda(self.device)
        if not probs:
            return {"loss": float("nan")}
        y_np = torch.cat(ys).numpy().astype(np.int64)
        p_np = torch.cat(probs).numpy().astype(np.float64)
        metrics = compute_metrics(y_np, p_np)
        metrics["loss"] = loss_total / max(1, n_total)
        return metrics


def select_score(metrics: Dict[str, float], key: str) -> float:
    v = metrics.get(key, float("nan"))
    if v is None or math.isnan(v):
        return -metrics.get("loss", float("inf"))  # fall back to (negated) val loss
    return float(v)


def save_checkpoint(path: Path, model: NodusGNN, epoch: int, metrics: Dict[str, float],
                    args, feature_dim: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "model_config": model.config,
        "feature_dim": feature_dim,
        "epoch": epoch,
        "val_metrics": metrics,
        "threshold": metrics.get("best_threshold", 0.5),
        "train_args": vars(args),
    }, tmp)
    os.replace(tmp, path)  # atomic: never leaves a half-written best_model.pth


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Nodus Phase 2 - VRAM-optimised GNN training")
    p.add_argument("--data-dir", default="data/embedded")
    p.add_argument("--weights", default="src/gnn/weights/best_model.pth")
    p.add_argument("--arch", default="gatv2", choices=["gatv2", "gin"])
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--layers", type=int, default=3, choices=[2, 3])
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--batch-size", type=int, default=4, help="max graphs per micro-batch")
    p.add_argument("--max-nodes", type=int, default=20000, help="max nodes per micro-batch")
    p.add_argument("--min-nodes", type=int, default=1000, help="floor for OOM budget halving")
    p.add_argument("--accum-steps", type=int, default=4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--vram-fraction", type=float, default=0.85)
    p.add_argument("--empty-cache-every", type=int, default=5, help="optimizer steps between empty_cache()")
    p.add_argument("--max-oom", type=int, default=20)
    p.add_argument("--patience", type=int, default=30, help="early-stopping epochs")
    p.add_argument("--lr-patience", type=int, default=10)
    p.add_argument("--select-metric", default="ap", choices=["ap", "best_f1", "roc_auc", "f1@0.5"])
    p.add_argument("--no-preload", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = select_device(args.cpu, args.vram_fraction)

    dataset = LeanGraphDataset(Path(args.data_dir), preload=not args.no_preload)
    feature_dim = int(dataset[0].x.size(1))

    # Class balance over train-mask nodes -> pos_weight = N_neg / N_pos
    n_pos = n_train = n_val = n_val_pos = 0
    train_idx, val_idx = [], []
    for i in range(len(dataset)):
        d = dataset[i]
        tp = int((d.y[d.train_mask] > 0.5).sum())
        n_pos += tp
        n_train += int(d.train_mask.sum())
        n_val += int(d.val_mask.sum())
        n_val_pos += int((d.y[d.val_mask] > 0.5).sum())
        if d.train_mask.any():
            train_idx.append(i)
        if d.val_mask.any():
            val_idx.append(i)
    if n_pos == 0:
        logger.error("No positive (smelly) training nodes. Check label_mapper.py output.")
        sys.exit(1)
    if not val_idx:
        logger.error("No validation nodes. Re-run label_mapper.py with a valid --val-ratio/--split-mode.")
        sys.exit(1)
    pos_weight = (n_train - n_pos) / n_pos
    logger.info(f"Graphs: {len(dataset)} | feature dim {feature_dim} | train nodes {n_train} "
                f"({n_pos} smelly, {n_pos / n_train:.2%}) | val nodes {n_val} ({n_val_pos} smelly)")

    pin = device.type == "cuda"
    train_sampler = NodeBudgetBatchSampler(dataset.num_nodes, train_idx, args.max_nodes,
                                           args.batch_size, shuffle=True, seed=args.seed)
    val_sampler = NodeBudgetBatchSampler(dataset.num_nodes, val_idx, args.max_nodes,
                                         args.batch_size, shuffle=False)
    train_loader = DataLoader(dataset, batch_sampler=train_sampler, num_workers=0, pin_memory=pin)
    val_loader = DataLoader(dataset, batch_sampler=val_sampler, num_workers=0, pin_memory=pin)

    model = NodusGNN(
        in_dim=feature_dim, hidden_dim=args.hidden_dim, num_layers=args.layers, arch=args.arch,
        heads=args.heads, dropout=args.dropout, gradient_checkpointing=args.grad_checkpointing,
    )
    model.set_output_bias(n_pos / n_train)
    logger.info(f"Model: {args.arch.upper()} x{args.layers}, hidden {args.hidden_dim}, "
                f"{model.num_parameters():,} params "
                f"(~{model.num_parameters() * 16 / 2**20:.1f} MiB incl. Adam states)")

    trainer = Trainer(args, model, device, pos_weight)
    weights_path = Path(args.weights)
    best_score, best_epoch, stale = -float("inf"), -1, 0
    history = []

    try:
        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            train_sampler.set_epoch(epoch)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            train_loss = trainer.train_epoch(train_loader, train_sampler)
            val = trainer.evaluate(val_loader, val_sampler, "val_mask")
            score = select_score(val, args.select_metric)
            trainer.scheduler.step(score)
            lr = trainer.optimizer.param_groups[0]["lr"]

            improved = score > best_score + 1e-4
            if improved:
                best_score, best_epoch, stale = score, epoch, 0
                save_checkpoint(weights_path, model, epoch, val, args, feature_dim)
            else:
                stale += 1

            history.append({"epoch": epoch, "train_loss": train_loss, "lr": lr,
                            **{f"val_{k}": v for k, v in val.items()}})
            logger.info(
                f"Epoch {epoch:03d} | train {train_loss:.4f} | val loss {val.get('loss', float('nan')):.4f} "
                f"AP {val.get('ap', float('nan')):.4f} AUC {val.get('roc_auc', float('nan')):.4f} "
                f"F1@.5 {val.get('f1@0.5', 0):.4f} bestF1 {val.get('best_f1', float('nan')):.4f} "
                f"| lr {lr:.1e} | {time.time() - t0:.1f}s | {cuda_mem(device)}"
                + ("  * saved" if improved else "")
            )
            free_cuda(device)

            if stale >= args.patience:
                logger.info(f"Early stopping at epoch {epoch} (no improvement for {args.patience} epochs).")
                break
    except KeyboardInterrupt:
        logger.warning("Training interrupted by user; best checkpoint so far is kept.")
    finally:
        free_cuda(device)
        hist_path = weights_path.parent / "train_history.json"
        hist_path.parent.mkdir(parents=True, exist_ok=True)
        with open(hist_path, "w", encoding="utf-8") as fh:
            json.dump(history, fh, indent=2, default=float)

    logger.info("=== Training Summary ===")
    logger.info(f"Best {args.select_metric}: {best_score:.4f} at epoch {best_epoch}")
    logger.info(f"Weights: {weights_path} | OOM events: {trainer.oom_events}")


if __name__ == "__main__":
    main()
