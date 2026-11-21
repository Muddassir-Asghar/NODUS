#!/usr/bin/env python3
"""
Nodus - non-graph baselines on the exact GNN splits (src/evaluation/baselines.py).  CPU only.

Answers "how much of the GNN's score is due to message passing over the CPG?" by
evaluating, on the same train / val / test / expert node masks:

  prior        constant P(smelly) from training nodes                (AUC = 0.5 by construction)
  type_prior   P(smelly | node type) from training nodes
  size_rule    hand-written rule: enclosing function > 60 lines or class > 300 lines,
               scored by max(fn_lines / 60, class_lines / 300)  (no learning, mirrors the
               Long Method / Large Class oracle thresholds)
  logreg       logistic regression on the same 152-dim node features (no edges)
  mlp          2-layer MLP (128-64) on the same node features (no edges)

Thresholds are picked on validation (best F1) and applied to test / expert, exactly like
train.py. Training data for logreg / mlp is a seeded random subsample of training nodes
(--max-train-nodes) so the script fits in a few GB of RAM.

Metrics are reported per node and per function / class (entity: positive if any of its nodes
is, score = max node score; see src/common/entities.py), with separate validation thresholds.

Outputs reports/baselines.json and reports/baselines.md.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.cpg_schema import CPG_EDGE_TYPES, NODE_TYPE_TO_IDX  # noqa: E402
from src.common.entities import entity_ids  # noqa: E402
from src.gnn.train import compute_metrics, entity_metrics  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout)])
logger = logging.getLogger("nodus.baselines")

MASKS = {"train": "train_mask", "val": "val_mask", "test": "test_mask", "expert": "expert_mask"}
AST = CPG_EDGE_TYPES["AST"]


def size_rule_scores(data, label_mode: Optional[str] = None) -> np.ndarray:
    """Size rule matching the label semantics.

    anchor      : definition nodes score their own size (METHOD lines / 60, TYPE_DECL lines / 300),
                  every other node 0 - the label sits on the definition node.
    containment : every node scores max(enclosing-function lines / 60, enclosing-class lines / 300).
    """
    n = int(data.num_nodes)
    types = list(getattr(data, "node_types", ["UNKNOWN"] * n))
    names = list(getattr(data, "node_names", [""] * n))
    starts = data.line_numbers.numpy()
    ends = getattr(data, "end_lines", data.line_numbers).numpy()
    label_mode = label_mode or str(getattr(data, "label_mode", "containment"))
    if label_mode == "anchor":
        span = (ends - starts + 1).astype(np.float64)
        t = np.asarray(types)
        is_fn = (t == "METHOD") & (np.asarray(names) != "<module>")
        return np.where(is_fn, span / 60.0, np.where(t == "TYPE_DECL", span / 300.0, 0.0))
    ei = data.edge_index.numpy()
    et = data.edge_attr.numpy()
    sel = et == AST
    parent = np.full(n, -1, dtype=np.int64)
    parent[ei[1, sel]] = ei[0, sel]
    children: Dict[int, List[int]] = defaultdict(list)
    for p, c in zip(ei[0, sel], ei[1, sel]):
        children[int(p)].append(int(c))
    fn = np.zeros(n)
    cl = np.zeros(n)
    roots = np.flatnonzero(parent < 0)
    stack = [(int(r), 0.0, 0.0) for r in roots]
    seen = np.zeros(n, dtype=bool)
    while stack:
        v, f, c = stack.pop()
        if seen[v]:
            continue
        seen[v] = True
        span = float(ends[v] - starts[v] + 1)
        if types[v] == "METHOD" and names[v] != "<module>":
            f = span
        elif types[v] == "TYPE_DECL":
            c = span
        fn[v], cl[v] = f, c
        for ch in children.get(v, ()):
            stack.append((ch, f, c))
    return np.maximum(fn / 60.0, cl / 300.0)


def iterate(data_dir: Path):
    for f in sorted(data_dir.glob("*.pt")):
        yield f, torch.load(f, map_location="cpu", weights_only=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="Nodus non-graph baselines (CPU)")
    ap.add_argument("--data-dir", default="data/embedded")
    ap.add_argument("--out-json", default="reports/baselines.json")
    ap.add_argument("--out-md", default="reports/baselines.md")
    ap.add_argument("--max-train-nodes", type=int, default=300_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--learnable-min-support", type=int, default=200)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    data_dir = Path(args.data_dir)

    # ---- pass 1: training statistics and a node subsample --------------------------
    t0 = time.time()
    total_train = 0
    for _, d in iterate(data_dir):
        total_train += int(d.train_mask.sum())
    keep_p = min(1.0, args.max_train_nodes / max(1, total_train))
    X_tr, y_tr = [], []
    type_pos = np.zeros(len(NODE_TYPE_TO_IDX))
    type_cnt = np.zeros(len(NODE_TYPE_TO_IDX))
    n_pos = n_all = 0
    smell_support = None
    for _, d in iterate(data_dir):
        m = d.train_mask.numpy()
        if not m.any():
            continue
        y = d.y.numpy()
        tidx = np.array([NODE_TYPE_TO_IDX.get(t, NODE_TYPE_TO_IDX["UNKNOWN"]) for t in d.node_types])
        np.add.at(type_cnt, tidx[m], 1)
        np.add.at(type_pos, tidx[m], y[m])
        n_pos += float(y[m].sum())
        n_all += int(m.sum())
        ys = getattr(d, "y_smell", None)
        if ys is not None and ys.numel():
            sup = ys.numpy()[m & (y > 0.5)].sum(0)
            smell_support = sup if smell_support is None else smell_support + sup
        pick = m & (rng.random(m.size) < keep_p)
        if pick.any():
            X_tr.append(d.x.numpy()[pick].astype(np.float32))
            y_tr.append(y[pick].astype(np.int64))
    X_tr, y_tr = np.concatenate(X_tr), np.concatenate(y_tr)
    prior = n_pos / max(1, n_all)
    type_prior = np.where(type_cnt > 0, type_pos / np.maximum(type_cnt, 1), prior)
    logger.info(f"Train nodes {n_all} (prior {prior:.3f}); fitting on subsample {len(y_tr)} "
                f"({time.time() - t0:.0f}s)")

    scaler = StandardScaler().fit(X_tr)
    Xs = scaler.transform(X_tr)
    logreg = LogisticRegression(max_iter=300, class_weight="balanced").fit(Xs, y_tr)
    mlp = MLPClassifier(hidden_layer_sizes=(128, 64), early_stopping=True, max_iter=60,
                        random_state=args.seed).fit(Xs, y_tr)
    del X_tr, Xs
    learnable = (smell_support >= args.learnable_min_support) if smell_support is not None else None
    logger.info(f"Models fitted ({time.time() - t0:.0f}s)")

    # ---- pass 2: scores on val / test / expert ---------------------------------------
    models = ["prior", "type_prior", "size_rule", "logreg", "mlp"]
    store: Dict[str, Dict[str, List[np.ndarray]]] = {s: defaultdict(list) for s in ("val", "test", "expert")}
    for gi, (_, d) in enumerate(iterate(data_dir)):
        masks = {s: getattr(d, MASKS[s], None) for s in store}
        masks = {s: m.numpy() for s, m in masks.items() if m is not None and bool(m.any())}
        if not masks:
            continue
        x = scaler.transform(d.x.numpy().astype(np.float32))
        tidx = np.array([NODE_TYPE_TO_IDX.get(t, NODE_TYPE_TO_IDX["UNKNOWN"]) for t in d.node_types])
        scores = {
            "prior": np.full(int(d.num_nodes), prior),
            "type_prior": type_prior[tidx],
            "size_rule": size_rule_scores(d),
            "logreg": logreg.predict_proba(x)[:, 1],
            "mlp": mlp.predict_proba(x)[:, 1],
        }
        y = d.y.numpy()
        ends = getattr(d, "end_lines", None)
        ent = entity_ids(d.node_types, getattr(d, "node_names", None), d.line_numbers.numpy(),
                         (ends if ends is not None else d.line_numbers).numpy())
        keys = np.where(ent >= 0, (gi << 20) | np.maximum(ent, 0), -1)
        ysm = getattr(d, "y_smell", None)
        learn = ((ysm.numpy()[:, learnable] > 0.5).any(1) if learnable is not None and ysm is not None
                 and ysm.size(1) == learnable.size else np.zeros(int(d.num_nodes), bool))
        for s, m in masks.items():
            store[s]["y"].append(y[m])
            store[s]["_keys"].append(keys[m])
            store[s]["_learn"].append(learn[m])
            for k in models:
                store[s][k].append(scores[k][m])

    results: Dict[str, Dict[str, dict]] = {}
    for k in models:
        if not store["val"]["y"]:
            break
        yv, pv = np.concatenate(store["val"]["y"]).astype(np.int64), np.concatenate(store["val"][k])
        thr = compute_metrics(yv, pv)["best_threshold"]
        cat = {s: (np.concatenate(store[s]["_keys"]), np.concatenate(store[s]["_learn"]))
               for s in store if store[s]["y"]}
        ent_thr = entity_metrics(cat["val"][0], yv, pv, cat["val"][1]).get("entity", {}).get("best_threshold", 0.5)
        results[k] = {"val": {**compute_metrics(yv, pv, thr),
                              **entity_metrics(cat["val"][0], yv, pv, cat["val"][1], ent_thr)}}
        for s in ("test", "expert"):
            if store[s]["y"]:
                ys = np.concatenate(store[s]["y"]).astype(np.int64)
                ps = np.concatenate(store[s][k])
                results[k][s] = {**compute_metrics(ys, ps, thr),
                                 **entity_metrics(cat[s][0], ys, ps, cat[s][1], ent_thr)}

    out = {"train_nodes": n_all, "train_prior": prior, "fit_subsample": int(len(y_tr)), "results": results}
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")

    lines = ["# Non-graph baselines (same splits as NodusGNN)", "",
             "Threshold chosen on validation (best F1), applied unchanged to test / expert.", "",
             "| Model | Split | ROC-AUC | AP | Precision | Recall | F1 |", "|---|---|---|---|---|---|---|"]
    for k, per in results.items():
        for s in ("test", "expert"):
            if s in per:
                r = per[s]
                lines.append(f"| {k} | {s} | {r['roc_auc']:.4f} | {r['ap']:.4f} | {r['precision']:.4f} | "
                             f"{r['recall']:.4f} | {r['f1']:.4f} |")
    for lvl, title in (("entity", "Function / class level"),
                       ("entity_learnable", "Function / class level, learnable smell types only")):
        lines += ["", f"## {title}", "",
                  "| Model | Split | Entities | Positive | ROC-AUC | AP | Precision | Recall | F1 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for k, per in results.items():
            for s in ("test", "expert"):
                r = per.get(s, {}).get(lvl)
                if r:
                    lines.append(f"| {k} | {s} | {int(r['n'])} | {int(r['pos'])} | {r['roc_auc']:.4f} | "
                                 f"{r['ap']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} |")
    Path(args.out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
