#!/usr/bin/env python3
"""
Nodus - evaluation report & figure generator (src/evaluation/generate_report_artifacts.py).

Every number in the generated figures and in reports/evaluation_report.md is read from an
artifact on disk - nothing is hard-coded:

  src/gnn/weights/train_history.json        training curves
  src/gnn/weights/eval_results_seed*.json   held-out test / expert results (mean +/- std over seeds)
  data/labeled/manifest.json                corpus, splits, label distribution
  reports/baselines.json                    non-graph baselines (src/evaluation/baselines.py)
  reports/evaluation_summary.json           prompt-token accounting (evaluate_pipeline.py)

Works with both the current (schema v2) artifacts and the Phase-4 ones (legacy keys).
"""

import datetime as _dt
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as ticker  # noqa: E402
import numpy as np  # noqa: E402

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["figure.dpi"] = 300

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
WEIGHTS_DIR = PROJECT_ROOT / "src" / "gnn" / "weights"
HISTORY_PATH = WEIGHTS_DIR / "train_history.json"
MANIFEST_PATH = PROJECT_ROOT / "data" / "labeled" / "manifest.json"
BASELINES_PATH = REPORTS_DIR / "baselines.json"
SUMMARY_PATH = REPORTS_DIR / "evaluation_summary.json"


def _get(h: Dict[str, Any], *keys: str, default: float = float("nan")) -> float:
    """First present key (new names first, Phase-4 '@0.5' names as fallback)."""
    for k in keys:
        if k in h and h[k] is not None:
            return float(h[k])
    return default


def _load_json(path: Path) -> Optional[Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def generate_loss_curve(history: List[Dict[str, Any]]) -> None:
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [_get(h, "val_loss") for h in history]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_loss, label="Training loss", color="#2563eb", linewidth=2.2)
    ax.plot(epochs, val_loss, label="Validation loss", color="#dc2626", linewidth=2.2, linestyle="--")
    i = int(np.nanargmin(val_loss))
    ax.scatter([epochs[i]], [val_loss[i]], color="#b91c1c", s=80, zorder=5,
               label=f"Best val loss {val_loss[i]:.4f} (epoch {epochs[i]})")
    ax.set_title(f"NodusGNN convergence ({len(epochs)} epochs)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Binary cross-entropy (pos-weighted)")
    ax.set_xlim(1, max(epochs))
    ax.legend(frameon=True, loc="upper right", fontsize=10)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "loss_convergence.png", dpi=300)
    plt.close()


def generate_metrics_progression(history: List[Dict[str, Any]]) -> None:
    epochs = [h["epoch"] for h in history]
    series = {
        "ROC-AUC": ([_get(h, "val_roc_auc") for h in history], "#059669", "-"),
        "Average precision": ([_get(h, "val_ap") for h in history], "#2563eb", "-"),
        "Best-threshold F1": ([_get(h, "val_best_f1") for h in history], "#7c3aed", "-."),
        "Recall @0.5": ([_get(h, "val_recall", "val_recall@0.5") for h in history], "#d97706", ":"),
        "Precision @0.5": ([_get(h, "val_precision", "val_precision@0.5") for h in history], "#db2777", "--"),
    }
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    lo = 1.0
    for name, (vals, color, ls) in series.items():
        arr = np.array(vals, dtype=float)
        if np.all(np.isnan(arr)):
            continue
        lo = min(lo, float(np.nanmin(arr)))
        ax.plot(epochs, arr, label=f"{name} (max {np.nanmax(arr):.2%})", color=color, linewidth=2.0, linestyle=ls)
    ax.set_title("NodusGNN validation metrics per epoch", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_xlim(1, max(epochs))
    ax.set_ylim(max(0.0, lo - 0.05), 1.01)
    ax.yaxis.set_major_formatter(ticker.PercentFormatter(1.0))
    ax.legend(frameon=True, loc="lower right", fontsize=9.5)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "metrics_progression.png", dpi=300)
    plt.close()


def _graph_rows(manifest: Any) -> List[Dict[str, Any]]:
    graphs = manifest.get("graphs", []) if isinstance(manifest, dict) else manifest
    rows = []
    for g in graphs:
        repo = g.get("repo")
        if not repo:
            src = (g.get("source_file") or g.get("raw_source") or "").replace("\\", "/")
            repo = src.split("data/raw/", 1)[1].split("/", 1)[0] if "data/raw/" in src else src.split("/", 1)[0]
        rows.append({"repo": repo or "other", "num_nodes": g.get("num_nodes", 0),
                     "pos_nodes": g.get("pos_nodes", 0), "split": g.get("split", "n/a")})
    return rows


def generate_corpus_breakdown(manifest: Any) -> None:
    rows = _graph_rows(manifest)
    nodes: Dict[str, int] = {}
    for r in rows:
        nodes[r["repo"]] = nodes.get(r["repo"], 0) + r["num_nodes"]
    repos = sorted(nodes, key=nodes.get, reverse=True)[:8]
    total = sum(r["num_nodes"] for r in rows)
    pos = sum(r["pos_nodes"] for r in rows)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))
    vals = [nodes[r] / 1e6 for r in repos]
    bars = ax1.bar(repos, vals, color="#2563eb", edgecolor="#334155", linewidth=0.8)
    for b in bars:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.2f}M",
                 ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_title("CPG nodes per repository (millions)", fontsize=11, fontweight="bold")
    ax1.tick_params(axis="x", rotation=20)
    ax2.pie([pos, max(0, total - pos)], labels=["Design-smell nodes", "Other nodes"], autopct="%1.1f%%",
            startangle=140, colors=["#ef4444", "#3b82f6"], wedgeprops=dict(width=0.45, edgecolor="#ffffff"))
    ax2.set_title(f"Node labels (total {total:,})", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "corpus_distribution.png", dpi=300)
    plt.close()


def _aggregate_results() -> Dict[str, Dict[str, Dict[str, float]]]:
    """{split: {metric: {'mean', 'std', 'n'}}} over all eval_results_seed*.json."""
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(WEIGHTS_DIR.glob("eval_results_seed*.json"))]
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for split in ("val", "test", "expert"):
        for level in LEVELS:
            key = split if level == "node" else f"{split}|{level}"
            for m in ("roc_auc", "ap", "precision", "recall", "f1", "n", "pos"):
                vals = []
                for r in runs:
                    src = r.get(split, {}) if level == "node" else r.get(split, {}).get(level, {})
                    if isinstance(src, dict) and src.get(m) is not None:
                        vals.append(src[m])
                if vals:
                    out.setdefault(key, {})[m] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)),
                                                  "n": len(vals)}
    return out


LEVELS = ("node", "entity", "entity_learnable")
LEVEL_NAMES = {"node": "node", "entity": "function/class",
               "entity_learnable": "function/class, learnable types"}


def _fmt(cell: Optional[Dict[str, float]]) -> str:
    if not cell:
        return "n/a"
    return f"{cell['mean']:.4f} ± {cell['std']:.4f}" if cell["n"] > 1 else f"{cell['mean']:.4f}"


def generate_report_markdown(history: List[Dict[str, Any]], manifest: Any) -> None:
    rows = _graph_rows(manifest)
    total_nodes = sum(r["num_nodes"] for r in rows)
    total_pos = sum(r["pos_nodes"] for r in rows)
    split_mode = manifest.get("split_mode", "node") if isinstance(manifest, dict) else "node"
    results = _aggregate_results()
    baselines = _load_json(BASELINES_PATH)
    tokens = (_load_json(SUMMARY_PATH) or {}).get("token_reduction")
    best = max(history, key=lambda h: _get(h, "val_ap", default=-1))
    secs = [h.get("epoch_seconds") for h in history if h.get("epoch_seconds")]

    md: List[str] = [
        "# Nodus - Experimental Report", "",
        f"_Generated {_dt.date.today().isoformat()} from on-disk artifacts by "
        "`src/evaluation/generate_report_artifacts.py`._", "",
        "## 1. Corpus", "",
        f"* Graphs: **{len(rows):,}**, nodes: **{total_nodes:,}**, design-smell nodes: "
        f"**{total_pos:,} ({total_pos / max(1, total_nodes):.1%})**",
        f"* Split mode: **{split_mode}**"
        + (" - validation/test nodes share files with training nodes (leaks; Phase-4 setting)" if split_mode == "node"
           else " - no file contributes nodes to more than one split"), "",
    ]
    if isinstance(manifest, dict) and manifest.get("splits"):
        md += ["| Split | Graphs | Nodes | Positive rate |", "|---|---|---|---|"]
        for k, v in manifest["splits"].items():
            md.append(f"| {k} | {v['graphs']:,} | {v['nodes']:,} | {v['pos_nodes'] / max(1, v['nodes']):.2%} |")
        md.append("")
    if isinstance(manifest, dict) and manifest.get("positive_nodes_per_smell"):
        md += ["| Smell type | Positive nodes |", "|---|---|"]
        md += [f"| {k} | {v:,} |" for k, v in list(manifest["positive_nodes_per_smell"].items())[:15]]
        md.append("")

    md += ["## 2. Held-out results (NodusGNN)", ""]
    if results:
        n_runs = max(c["n"] for s in results.values() for c in s.values())
        md += [f"Thresholds (node level and function/class level) calibrated on validation and applied "
               f"unchanged; {n_runs} seed(s). Function/class level: an entity is positive if any of its "
               "nodes is, scored by its max node probability. *Learnable types* drops entities whose only "
               "labels are smell types with too little training support (e.g. Shotgun Surgery).", "",
               "| Split | Level | Entities / nodes | ROC-AUC | AP | Precision | Recall | F1 |",
               "|---|---|---|---|---|---|---|---|"]
        for split in ("test", "expert", "val"):
            for level in LEVELS:
                key = split if level == "node" else f"{split}|{level}"
                if key in results:
                    r = results[key]
                    n = int(r["n"]["mean"]) if "n" in r else 0
                    md.append(f"| {split} | {LEVEL_NAMES[level]} | {n:,} | {_fmt(r.get('roc_auc'))} | "
                              f"{_fmt(r.get('ap'))} | {_fmt(r.get('precision'))} | {_fmt(r.get('recall'))} | "
                              f"{_fmt(r.get('f1'))} |")
        md.append("")
    else:
        md += ["No held-out results yet (`eval_results_seed*.json` missing). Best **validation** epoch from "
               f"`train_history.json`: epoch {best['epoch']} - AUC {_get(best, 'val_roc_auc'):.4f}, "
               f"AP {_get(best, 'val_ap'):.4f}, F1@0.5 {_get(best, 'val_f1', 'val_f1@0.5'):.4f}, "
               f"recall@0.5 {_get(best, 'val_recall', 'val_recall@0.5'):.4f}."
               + (" These come from a node-level split and are optimistic." if split_mode == "node" else ""), ""]

    if baselines:
        md += ["## 3. Baselines (same splits, no message passing)", "",
               "| Model | Split | Level | ROC-AUC | AP | F1 |", "|---|---|---|---|---|---|"]
        for level in LEVELS:
            for name, per in baselines["results"].items():
                for split in ("test", "expert"):
                    r = per.get(split, {}) if level == "node" else per.get(split, {}).get(level)
                    if r and r.get("roc_auc") is not None:
                        md.append(f"| {name} | {split} | {LEVEL_NAMES[level]} | {r['roc_auc']:.4f} | "
                                  f"{r['ap']:.4f} | {r['f1']:.4f} |")
        md.append("")

    md += ["## 4. Training", "", "| Epoch | Train loss | Val loss | Val AP | Val AUC | Val F1@0.5 | Val recall@0.5 |",
           "|---|---|---|---|---|---|---|"]
    marks = sorted({1, *range(5, len(history) + 1, 5), len(history), int(best["epoch"])})
    for h in history:
        if h["epoch"] in marks:
            md.append(f"| {h['epoch']} | {h['train_loss']:.4f} | {_get(h, 'val_loss'):.4f} | {_get(h, 'val_ap'):.4f} | "
                      f"{_get(h, 'val_roc_auc'):.4f} | {_get(h, 'val_f1', 'val_f1@0.5'):.4f} | "
                      f"{_get(h, 'val_recall', 'val_recall@0.5'):.4f} |")
    if secs:
        md += ["", f"Mean epoch time {np.mean(secs):.1f} s, total {sum(secs) / 60:.1f} min."]
    md.append("")

    if tokens and "structural_context_reduction_pct" not in tokens:     # Phase-4 summary format
        md += ["## 5. CPG-context compression (samples/, Phase-4 measurement)", "",
               f"* Nodes {tokens.get('total_orig_nodes')} -> {tokens.get('total_comp_nodes')} "
               f"(**-{tokens.get('mean_node_prune_pct')}%**); serialised CPG context "
               f"{tokens.get('total_orig_tokens')} -> {tokens.get('total_comp_tokens')} tokens "
               f"(**-{tokens.get('mean_token_reduction_pct')}%**, chars/3.8 estimate).",
               "* Compares full vs. pruned CPG serialisations only; the prompt also contains the full source. "
               "Re-run `src/evaluation/evaluate_pipeline.py` for the raw-source / full-CPG / Nodus prompt comparison.",
               ""]
        tokens = None
    if tokens:
        t = tokens
        md += ["## 5. Prompt-token accounting", "",
               f"Tokenizer: **{t.get('tokenizer')}**" + ("" if t.get("tokens_exact") else " (estimate)")
               + f"; detector: {t.get('detector')}; graph pipeline: {t.get('graph_pipeline')}. "
               "Contexts are measured in the compact format the API sends; the full-CPG baseline uses "
               "the same format, so the context reduction is due to pruning alone.", "",
               "### samples/ (7 small modules)", "",
               f"* Structural context vs. full CPG: **-{t['structural_context_reduction_pct']}%** "
               f"(CPG nodes pruned: {t['node_prune_pct']}%)",
               f"* Whole prompt vs. source + full CPG: **-{t['prompt_reduction_vs_full_cpg_pct']}%**",
               f"* Whole prompt vs. source-only (flat-text) prompt: **{t['prompt_overhead_vs_raw_pct']:+}%** "
               "(the cost of adding structure to a small module)", ""]
        c = t.get("corpus")
        if c:
            md += [f"### Held-out corpus files ({c['files']} test-split files spread over the size range)", "",
                   "*Whole-file*: the model rewrites the module. *Scoped* (`/refactor-smell`, `scope=auto`): "
                   "only the flagged top-level definition plus a module outline is sent and the answer is "
                   "spliced back (modules under 120 lines stay whole-file). *Output basis*: what the model "
                   "has to write back.", "",
                   f"* Totals: whole-file prompt **{c['prompt_overhead_vs_raw_pct']:+}%** vs raw, scoped prompt "
                   f"**{c['scoped_prompt_vs_raw_pct']:+}%** vs raw, output basis **{c['scoped_output_vs_file_pct']:+}%** "
                   f"vs the whole module ({c['entity_scoped_files']} of {c['files']} files entity-scoped).", "",
                   "| Lines | Files | Entity-scoped | Prompt / raw (whole-file) | Prompt / raw (scoped) | "
                   "Output scoped / whole module |", "|---|---|---|---|---|---|"]
            for b in c.get("by_size", []):
                md.append(f"| {b['lines']} | {b['files']} | {b['entity_scoped']} | {b['median_file_prompt_vs_raw']:.2f} | "
                          f"{b['median_scoped_prompt_vs_raw']:.2f} | {b['median_scoped_output_vs_file']:.2f} |")
            md.append("")
    (REPORTS_DIR / "evaluation_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Saved: {REPORTS_DIR / 'evaluation_report.md'}")


def use_run(name: str) -> None:
    """Point every input/output at an isolated run (run_pipeline.sh --run-name NAME). The
    prompt-token summary is shared: it measures the served API, not a training run."""
    global REPORTS_DIR, FIGURES_DIR, WEIGHTS_DIR, HISTORY_PATH, MANIFEST_PATH, BASELINES_PATH
    REPORTS_DIR = PROJECT_ROOT / "reports" / "runs" / name
    FIGURES_DIR = REPORTS_DIR / "figures"
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    WEIGHTS_DIR = PROJECT_ROOT / "src" / "gnn" / "weights" / "runs" / name
    HISTORY_PATH = WEIGHTS_DIR / "train_history.json"
    MANIFEST_PATH = PROJECT_ROOT / "data" / "runs" / name / "labeled" / "manifest.json"
    BASELINES_PATH = REPORTS_DIR / "baselines.json"


def main() -> None:
    import argparse
    p = argparse.ArgumentParser(description="Figures + evaluation_report.md from training artifacts")
    p.add_argument("--run-name", default=None, help="report on data/runs/NAME + weights/runs/NAME")
    args = p.parse_args()
    if args.run_name:
        use_run(args.run_name)
    history = _load_json(HISTORY_PATH)
    manifest = _load_json(MANIFEST_PATH)
    if not history or manifest is None:
        raise SystemExit("train_history.json and data/labeled/manifest.json are required.")
    generate_loss_curve(history)
    generate_metrics_progression(history)
    generate_corpus_breakdown(manifest)
    generate_report_markdown(history, manifest)


if __name__ == "__main__":
    main()
