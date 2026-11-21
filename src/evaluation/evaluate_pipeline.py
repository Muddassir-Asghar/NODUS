#!/usr/bin/env python3
"""
Nodus Evaluation & Metrics Generator (src/evaluation/evaluate_pipeline.py)
Automates empirical measurements across the workspace:
1. Prompt-token accounting on samples/ through the production pipeline (CPG -> GNN ->
   compression) against a raw-source baseline and an uncompressed-CPG baseline, with the
   real Qwen tokenizer when available.
2. Confusion matrix of the held-out test split (exact counts from train.py results).
3. Generation of all publication-grade diagrams and charts for the FYP-1 report.
"""

import json
import logging
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.ticker as ticker
import networkx as nx
import numpy as np
import yaml

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.compression import compress_cpg

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("nodus.evaluation")

REPORTS_DIR = PROJECT_ROOT / "reports"
MID_EVAL_DIR = REPORTS_DIR / "mid_eval1"
FIGURES_DIR = REPORTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
MID_EVAL_DIR.mkdir(parents=True, exist_ok=True)

SAMPLES_DIR = PROJECT_ROOT / "samples"
WEIGHTS_DIR = PROJECT_ROOT / "src" / "gnn" / "weights"
HISTORY_PATH = WEIGHTS_DIR / "train_history.json"
MANIFEST_PATH = PROJECT_ROOT / "data" / "labeled" / "manifest.json"


# ---------------------------------------------------------------------------
# Tokenisation
# ---------------------------------------------------------------------------
class TokenCounter:
    """
    Counts tokens with the real Qwen2.5 tokenizer when available:
      1. ``tokenizers`` + a local tokenizer.json (NODUS_TOKENIZER or src/api/assets/qwen2.5-coder-tokenizer.json)
      2. ``transformers`` AutoTokenizer for Qwen/Qwen2.5-Coder-7B-Instruct (local cache / hub)
    Otherwise falls back to a character estimate and *says so* in every result.
    """

    def __init__(self) -> None:
        self.name = "estimate(chars/3.8)"
        self._encode = None
        path = Path(os.environ.get("NODUS_TOKENIZER", PROJECT_ROOT / "src" / "api" / "assets" /
                                   "qwen2.5-coder-tokenizer.json"))
        try:
            from tokenizers import Tokenizer  # type: ignore
            if path.exists():
                tok = Tokenizer.from_file(str(path))
                self._encode = lambda t: len(tok.encode(t).ids)
                self.name = f"qwen2.5 tokenizer.json ({path.name})"
        except ImportError:
            pass
        if self._encode is None:
            try:
                from transformers import AutoTokenizer  # type: ignore
                tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-7B-Instruct")
                self._encode = lambda t: len(tok.encode(t))
                self.name = "Qwen/Qwen2.5-Coder-7B-Instruct (transformers)"
            except Exception:  # noqa: BLE001 - offline / not installed
                pass
        if self._encode is None:
            logger.warning("No Qwen tokenizer available - token counts are ESTIMATES (chars/3.8). "
                           "pip install tokenizers and place tokenizer.json to measure exactly.")

    @property
    def exact(self) -> bool:
        return self._encode is not None

    def __call__(self, text: str) -> int:
        return self._encode(text) if self._encode else max(1, math.ceil(len(text) / 3.8))


def full_cpg_context(G: nx.DiGraph) -> str:
    """Every node and relation of the CPG in the same compact format the API sends."""
    from src.api.compression import render_prompt_context
    from src.common.cpg_schema import edge_relations
    nodes = [{"id": str(n), "type": a.get("label", "UNKNOWN"), "name": str(a.get("name", "")),
              "code": str(a.get("code", "")).strip()[:120], "line": a.get("line_number", 1),
              "is_flagged_smell": False}
             for n, a in sorted(G.nodes(data=True), key=lambda t: (t[1].get("line_number") or 0, str(t[0])))]
    edges = [{"source": str(u), "target": str(v), "relation": r}
             for u, v, d in G.edges(data=True) for r in edge_relations(d)]
    return render_prompt_context({"summary": {"total_nodes_original": len(nodes), "nodes_retained": len(nodes),
                                              "k_hop": "all"}, "retained_nodes": nodes,
                                  "dependency_graph_edges": edges})


def full_cpg_yaml(G: nx.DiGraph) -> str:
    """Uncompressed structural context: every node and every relation of the CPG."""
    from src.common.cpg_schema import edge_relations
    nodes = [{"id": str(n), "type": a.get("label", "UNKNOWN"), "name": a.get("name", ""),
              "code": str(a.get("code", ""))[:120], "line": a.get("line_number", 1)} for n, a in G.nodes(data=True)]
    edges = [{"source": str(u), "target": str(v), "relation": r}
             for u, v, d in G.edges(data=True) for r in edge_relations(d)]
    return yaml.safe_dump({"summary": {"total_nodes": len(nodes), "total_edges": len(edges)},
                           "nodes": nodes, "edges": edges}, sort_keys=False)


SIZE_BUCKETS = ((0, 120), (120, 300), (300, 800), (800, 10 ** 9))


def _pct(a: float, b: float) -> float:
    return round(100 * (a / max(1, b) - 1), 2)


def _measure_files(items, count, client, main_api) -> Tuple[List[Dict[str, any]], Dict[str, int]]:
    """One row per file: the four prompts, the structural contexts, and the size of what the model
    has to write back (whole module vs. the scoped target), all in tokens."""
    from src.api.scoping import choose_scope

    sys_file = count(client.system_prompt_for(None))
    rows: List[Dict[str, any]] = []
    totals = {k: 0 for k in ("raw", "full_cpg", "nodus", "nodus_scoped", "ctx_full", "ctx_nodus",
                             "ctx_nodus_scoped", "ctx_full_yaml", "ctx_nodus_yaml", "nodes",
                             "nodes_kept", "out_file", "out_scoped")}
    for name, code in items:
        try:
            an = main_api.analyse(code, name.rsplit("/", 1)[-1], 2, "yaml", None)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Skipping {name}: {e}")
            continue
        scope = choose_scope(code, an.findings, "auto")
        # what the API sends (compact line format); the full-CPG baseline uses the same format,
        # so the context reduction measures pruning, not serialisation
        full_ctx = full_cpg_context(an.bundle.G)
        ctx_file, _ = main_api.llm_context(an, None, 2)
        ctx_scoped, _ = main_api.llm_context(an, scope, 2)
        sys_scoped = count(client.system_prompt_for(scope))
        r = {
            "file": name,
            "lines": len(code.splitlines()),
            "detector": an.detector,
            "nodes": an.bundle.G.number_of_nodes(),
            "nodes_retained": an.schema["summary"]["nodes_retained"],
            "flagged_nodes": len(an.flagged_nodes),
            "ctx_tokens_full_cpg": count(full_ctx),
            "ctx_tokens_nodus": count(ctx_file),
            "ctx_tokens_nodus_scoped": count(ctx_scoped),
            "ctx_tokens_full_cpg_yaml": count(full_cpg_yaml(an.bundle.G)),
            "ctx_tokens_nodus_yaml": count(an.context),
            "prompt_tokens_raw": count(client.build_prompt(code, "", None)) + sys_file,
            "prompt_tokens_full_cpg": count(client.build_prompt(code, full_ctx, None)) + sys_file,
            "prompt_tokens_nodus": count(client.build_prompt(code, ctx_file, an.findings_text)) + sys_file,
            "prompt_tokens_nodus_scoped": count(client.build_prompt(code, ctx_scoped, an.findings_text, scope))
            + sys_scoped,
            "scope": scope.as_dict(),
            # the answer must reproduce the whole module (file scope) or only the target
            "output_basis_tokens_file": count(code),
            "output_basis_tokens_scoped": count(scope.target),
        }
        r["node_prune_pct"] = round(100 * (1 - r["nodes_retained"] / max(1, r["nodes"])), 2)
        r["ctx_reduction_pct"] = round(100 * (1 - r["ctx_tokens_nodus"] / max(1, r["ctx_tokens_full_cpg"])), 2)
        r["prompt_reduction_vs_full_cpg_pct"] = round(
            100 * (1 - r["prompt_tokens_nodus"] / max(1, r["prompt_tokens_full_cpg"])), 2)
        r["prompt_overhead_vs_raw_pct"] = _pct(r["prompt_tokens_nodus"], r["prompt_tokens_raw"])
        r["scoped_prompt_vs_raw_pct"] = _pct(r["prompt_tokens_nodus_scoped"], r["prompt_tokens_raw"])
        rows.append(r)
        for k, f in (("raw", "prompt_tokens_raw"), ("full_cpg", "prompt_tokens_full_cpg"),
                     ("nodus", "prompt_tokens_nodus"), ("nodus_scoped", "prompt_tokens_nodus_scoped"),
                     ("ctx_full", "ctx_tokens_full_cpg"), ("ctx_nodus", "ctx_tokens_nodus"),
                     ("ctx_nodus_scoped", "ctx_tokens_nodus_scoped"), ("ctx_full_yaml", "ctx_tokens_full_cpg_yaml"),
                     ("ctx_nodus_yaml", "ctx_tokens_nodus_yaml"),
                     ("nodes", "nodes"), ("nodes_kept", "nodes_retained"),
                     ("out_file", "output_basis_tokens_file"), ("out_scoped", "output_basis_tokens_scoped")):
            totals[k] += r[f]
    return rows, totals


def _summarise(rows, totals, count, main_api) -> Dict[str, any]:
    s = {
        "tokenizer": count.name, "tokens_exact": count.exact,
        "graph_pipeline": main_api.state.pipeline,
        "detector": rows[0]["detector"] if rows else None,
        "files": len(rows),
        "samples": rows,
        "totals": totals,
        "node_prune_pct": round(100 * (1 - totals["nodes_kept"] / max(1, totals["nodes"])), 2),
        "structural_context_reduction_pct": round(100 * (1 - totals["ctx_nodus"] / max(1, totals["ctx_full"])), 2),
        "compact_vs_yaml_context_pct": _pct(totals["ctx_nodus"], totals["ctx_nodus_yaml"]),
        "prompt_reduction_vs_full_cpg_pct": round(100 * (1 - totals["nodus"] / max(1, totals["full_cpg"])), 2),
        "prompt_overhead_vs_raw_pct": _pct(totals["nodus"], totals["raw"]),
        "scoped_prompt_vs_raw_pct": _pct(totals["nodus_scoped"], totals["raw"]),
        "scoped_output_vs_file_pct": _pct(totals["out_scoped"], totals["out_file"]),
        "entity_scoped_files": sum(1 for r in rows if r["scope"]["mode"] == "entity"),
    }
    buckets = []
    for lo, hi in SIZE_BUCKETS:
        b = [r for r in rows if lo <= r["lines"] < hi]
        if not b:
            continue
        ratio = [r["prompt_tokens_nodus_scoped"] / max(1, r["prompt_tokens_raw"]) for r in b]
        ratio_file = [r["prompt_tokens_nodus"] / max(1, r["prompt_tokens_raw"]) for r in b]
        out_ratio = [r["output_basis_tokens_scoped"] / max(1, r["output_basis_tokens_file"]) for r in b]
        buckets.append({"lines": f"{lo}-{hi if hi < 10 ** 9 else 'inf'}", "files": len(b),
                        "entity_scoped": sum(1 for r in b if r["scope"]["mode"] == "entity"),
                        "median_file_prompt_vs_raw": round(float(np.median(ratio_file)), 3),
                        "median_scoped_prompt_vs_raw": round(float(np.median(ratio)), 3),
                        "median_scoped_output_vs_file": round(float(np.median(out_ratio)), 3)})
    s["by_size"] = buckets
    return s


def corpus_benchmark_files(n: int = 40, min_lines: int = 30) -> List[Tuple[str, str]]:
    """``n`` held-out (test split) corpus files spread evenly over the size distribution."""
    try:
        man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    raw = PROJECT_ROOT / "data" / "raw"
    cands = []
    for g in man.get("graphs", []) if isinstance(man, dict) else []:
        if g.get("split") != "test" or not g.get("source_file"):
            continue
        f = raw / g["source_file"]
        try:
            code = f.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        lines = len(code.splitlines())
        if lines >= min_lines:
            cands.append((lines, g["source_file"], code))
    if not cands:
        return []
    cands.sort()
    idx = sorted({int(round(i)) for i in np.linspace(0, len(cands) - 1, min(n, len(cands)))})
    return [(cands[i][1], cands[i][2]) for i in idx]


def measure_token_reduction() -> Dict[str, any]:
    """
    Runs the *production* analysis pipeline (CPG -> GNN -> compression) and compares the prompts
    that differ only in what they carry:

      raw           source code only (flat-text baseline, what a plain LLM call would send)
      full_cpg      source code + the complete CPG serialised (structure without compression)
      nodus         source code + compressed CPG + GNN findings (whole-module refactoring)
      nodus_scoped  what /refactor-smell sends with scope=auto: the flagged definition + module
                    outline + compressed CPG + findings (src/api/scoping.py; small modules stay
                    whole-file)

    Measured on samples/ and on held-out corpus files spread over the size range, because the
    trade-off depends on file size: for a 50-line module any added structure costs more than
    the module itself.
    """
    from src.api import main_api
    from src.api.ollama_client import OllamaClient

    main_api.state.load_resources()
    count = TokenCounter()
    client = OllamaClient()
    samples = [(f.name, f.read_text(encoding="utf-8")) for f in sorted(SAMPLES_DIR.glob("*.py"))]
    rows, totals = _measure_files(samples, count, client, main_api)
    summary = _summarise(rows, totals, count, main_api)
    logger.info(f"[samples | {count.name}] structural context -{summary['structural_context_reduction_pct']}% vs "
                f"full CPG; prompt -{summary['prompt_reduction_vs_full_cpg_pct']}% vs full-CPG prompt; "
                f"{summary['prompt_overhead_vs_raw_pct']:+}% (whole-file) / {summary['scoped_prompt_vs_raw_pct']:+}% "
                f"(scoped) vs the raw-source prompt.")
    corpus = corpus_benchmark_files()
    if corpus:
        c_rows, c_totals = _measure_files(corpus, count, client, main_api)
        c = _summarise(c_rows, c_totals, count, main_api)
        summary["corpus"] = c
        logger.info(f"[corpus test files: {c['files']}] whole-file prompt {c['prompt_overhead_vs_raw_pct']:+}% vs raw, "
                    f"scoped prompt {c['scoped_prompt_vs_raw_pct']:+}% vs raw, scoped output basis "
                    f"{c['scoped_output_vs_file_pct']:+}% vs whole module "
                    f"({c['entity_scoped_files']} of {c['files']} files entity-scoped)")
        for b in c["by_size"]:
            logger.info(f"   lines {b['lines']:>9}: {b['files']:>2} files | prompt/raw whole-file "
                        f"{b['median_file_prompt_vs_raw']:.2f} scoped {b['median_scoped_prompt_vs_raw']:.2f} | "
                        f"output scoped/file {b['median_scoped_output_vs_file']:.2f}")
    return summary


def get_confusion_matrix() -> Dict[str, any]:
    """
    Exact confusion matrix of the held-out TEST split from train.py's eval_results_seed*.json
    (counts computed from predictions at the validation-calibrated threshold).
    Falls back to the Phase-4 validation history (counts back-derived from rates) and labels it so.
    """
    results = sorted(WEIGHTS_DIR.glob("eval_results_seed*.json"))
    if results:
        res = json.loads(results[0].read_text(encoding="utf-8"))
        split = "test" if "test" in res else "val"
        r = res[split]
        out = {k: r.get(k) for k in ("tp", "fp", "fn", "tn", "precision", "recall", "f1", "roc_auc", "ap")}
        out.update(total_nodes=int(r["n"]), threshold=r.get("threshold"), split=split,
                   source=results[0].name, split_mode=(res.get("split_info") or {}).get("split_mode"))
        return out
    with open(HISTORY_PATH, "r", encoding="utf-8") as f:
        last = json.load(f)[-1]
    n, pos = int(last["val_n"]), int(last["val_pos"])
    rec = last.get("val_recall@0.5", last.get("val_recall"))
    prec = last.get("val_precision@0.5", last.get("val_precision"))
    tp = round(pos * rec)
    fp = round(tp / prec - tp)
    return {"tp": tp, "fp": fp, "fn": pos - tp, "tn": n - pos - fp, "precision": prec, "recall": rec,
            "f1": last.get("val_f1@0.5", last.get("val_f1")), "roc_auc": last["val_roc_auc"], "ap": last["val_ap"],
            "total_nodes": n, "threshold": 0.5, "split": "val (node-level split, Phase 4)",
            "source": "train_history.json (counts derived from rates)"}


def plot_confusion_matrix(matrix: Dict[str, any]):
    """Generates publication-quality Confusion Matrix heatmap."""
    fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
    data = np.array([[matrix["tn"], matrix["fp"]],
                     [matrix["fn"], matrix["tp"]]])

    cax = ax.matshow(data, cmap="Blues", alpha=0.85)

    for i in range(2):
        for j in range(2):
            val = data[i, j]
            pct = val / matrix["total_nodes"] * 100
            label = f"{val:,}\n({pct:.1f}%)"
            color = "white" if val > matrix["total_nodes"] * 0.35 else "black"
            ax.text(j, i, label, ha="center", va="center", fontsize=11, fontweight="bold", color=color)

    fig.colorbar(cax)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted Clean (0)", "Predicted Smelly (1)"], fontsize=10, fontweight="bold")
    ax.set_yticklabels(["Actual Clean (0)", "Actual Smelly (1)"], fontsize=10, fontweight="bold")
    ax.set_title(f"Confusion Matrix - {matrix['split']} (threshold = {float(matrix['threshold']):.3f})\n"
                 f"{matrix['total_nodes']:,} nodes", fontsize=11, fontweight="bold", pad=15)
    plt.tight_layout()

    for target_dir in [FIGURES_DIR, MID_EVAL_DIR]:
        p = target_dir / "validation_confusion_matrix.png"
        plt.savefig(p, dpi=300)
    plt.close()
    logger.info("Saved validation_confusion_matrix.png")


def plot_gantt_chart():
    """Generates 16-Week Project Gantt Chart."""
    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=300)

    tasks = [
        ("Phase 1: Ingestion & CPG Setup", 1, 4, True),
        ("Phase 2: POC GNN Model (36 Files)", 3, 6, True),
        ("Phase 3: Context Compression & API", 5, 8, True),
        ("Phase 4: Auto-Oracle & 4.5k Retraining", 7, 9, True),
        ("FYP-1 Mid-Term Evaluation & Report", 8, 9, True),
        ("Phase 5: Multi-Agent Debate (MAD)", 9, 12, False),
        ("Phase 6: Autonomous TDD Verification", 10, 13, False),
        ("Phase 7: SaaS & Benchmark Evaluation", 13, 16, False),
        ("Final Documentation & Defence", 15, 16, False),
    ]

    y_ticks = []
    y_labels = []

    for idx, (task_name, start, end, completed) in enumerate(reversed(tasks)):
        color = "#2563eb" if completed else "#94a3b8"
        hatch = "" if completed else "//"
        bar = ax.barh(idx, end - start, left=start, color=color, edgecolor="#1e293b",
                      height=0.55, hatch=hatch, alpha=0.9)
        status_text = "Done" if completed else "Planned"
        ax.text(end + 0.15, idx, f"{status_text} (W{start}-W{end})",
                va="center", fontsize=8.5, fontweight="bold",
                color="#1e3a8a" if completed else "#64748b")
        y_ticks.append(idx)
        y_labels.append(task_name)

    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels, fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Project Timeline (Weeks 1 to 16)", fontsize=10, fontweight="bold", labelpad=8)
    ax.set_xlim(0, 19)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(2))
    ax.set_title("Nodus 16-Week Implementation Roadmap & Milestone Progress",
                 fontsize=12, fontweight="bold", pad=12)

    ax.axvline(x=8.5, color="#dc2626", linestyle="--", linewidth=1.5)
    ax.text(8.6, len(tasks) - 0.5, "FYP-1 Mid-Term\nEvaluation (Oct 2026)",
            color="#dc2626", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    for target_dir in [FIGURES_DIR, MID_EVAL_DIR]:
        plt.savefig(target_dir / "gantt_chart.png", dpi=300)
    plt.close()
    logger.info("Saved gantt_chart.png")


def plot_gnn_layer_stack():
    """Diagram of the NodusGNN architecture, generated from the actual model configuration."""
    import torch
    from src.gnn.gnn_model import NodusGNN
    meta_path = PROJECT_ROOT / "data" / "embedded" / "embedding_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"struct_dim": 24, "semantic_dim": 128}
    cfg = {"in_dim": int(meta.get("struct_dim", 24)) + int(meta.get("semantic_dim", 128))}
    ckpt_path = WEIGHTS_DIR / "best_model.pth"
    if ckpt_path.exists():
        cfg = torch.load(ckpt_path, map_location="cpu", weights_only=False).get("model_config", cfg)
    model = NodusGNN(**cfg)
    h, heads = model.config["hidden_dim"], model.config["heads"]
    k, in_dim = model.config.get("num_smell_types", 0), model.config["in_dim"]
    struct_dim = in_dim - int(meta.get("semantic_dim", 128))
    head_txt = (f"Concat(h_0, h_3) [N, {2 * h}] -> MLP({2 * h} -> {h} -> 1)"
                + (f"  |  type head -> {k}" if k else "")
                + f"\nSigmoid -> node smell probability ({model.num_parameters():,} parameters)")
    conv_txt = (f"GATv2Conv({h}, {h // heads}, heads={heads}) + edge-type embedding "
                f"(dim={model.config['edge_emb_dim']})\nLayerNorm + GELU + Dropout + residual")
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=300)
    ax.axis("off")

    layers = [
        ("Input Feature Tensor",
         f"x: [N, {in_dim}]\n({struct_dim} structural + {meta.get('semantic_dim', 128)} LSA semantic)",
         "#e0f2fe", "#0284c7"),
        ("Linear Projection & LayerNorm", f"Linear({in_dim} -> {h}) + LayerNorm + GELU + Dropout({model.config['dropout']})",
         "#f1f5f9", "#475569"),
        ("GATv2 Layer 1 (Residual)", conv_txt, "#dbeafe", "#2563eb"),
        ("GATv2 Layer 2 (Residual)", conv_txt, "#dbeafe", "#2563eb"),
        ("GATv2 Layer 3 (Residual)", conv_txt, "#dbeafe", "#2563eb"),
        ("Jumping Knowledge & Classifier", head_txt, "#fef3c7", "#d97706"),
    ]

    y = 0.88
    box_height = 0.10
    for name, desc, bg, border in layers:
        rect = patches.FancyBboxPatch((0.15, y - box_height), 0.70, box_height,
                                      boxstyle="round,pad=0.02,rounding_size=0.015",
                                      fc=bg, ec=border, lw=2)
        ax.add_patch(rect)
        ax.text(0.5, y - 0.035, name, ha="center", va="center", fontsize=10, fontweight="bold", color="#0f172a")
        ax.text(0.5, y - 0.075, desc, ha="center", va="center", fontsize=8.5, color="#334155")
        
        if y > 0.25:
            ax.annotate("", xy=(0.5, y - box_height - 0.035), xytext=(0.5, y - box_height),
                        arrowprops=dict(facecolor=border, width=1.5, headwidth=6, shrink=0.05))
        y -= 0.15

    ax.set_title("NodusGNN Deep Architecture: 3-Layer GATv2 with Jumping Knowledge",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    for target_dir in [FIGURES_DIR, MID_EVAL_DIR]:
        plt.savefig(target_dir / "nodus_gnn_layer_stack.png", dpi=300)
    plt.close()
    logger.info("Saved nodus_gnn_layer_stack.png")


def plot_sparse_block_diagonal():
    """Generates Sparse Block-Diagonal Batching Structure Diagram."""
    fig, ax = plt.subplots(figsize=(6, 5.5), dpi=300)

    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    outer_rect = patches.Rectangle((1, 1), 8, 8, fill=False, edgecolor="#334155", lw=2, linestyle="--")
    ax.add_patch(outer_rect)

    blocks = [
        ((1, 6.5), 2.5, 2.5, "Graph 1 (A1)\nN1=1,250", "#93c5fd", "#1d4ed8"),
        ((3.5, 4.0), 2.5, 2.5, "Graph 2 (A2)\nN2=2,800", "#6ee7b7", "#047857"),
        ((6.0, 1.5), 3.0, 2.5, "Graph 3 (A3)\nN3=3,420", "#fde047", "#b45309"),
    ]

    for (x, y), w, h, lbl, fc, ec in blocks:
        rect = patches.Rectangle((x, y), w, h, fc=fc, ec=ec, lw=2, alpha=0.9)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, lbl, ha="center", va="center", fontsize=9.5, fontweight="bold", color="#0f172a")

    ax.text(7.2, 7.5, "0 (Zero Off-Diagonal)\nNo Cross-Graph Edges", ha="center", va="center", fontsize=9, color="#64748b", fontstyle="italic")
    ax.text(2.5, 2.5, "0 (Zero Off-Diagonal)\nNo Cross-Graph Edges", ha="center", va="center", fontsize=9, color="#64748b", fontstyle="italic")

    ax.set_title("Sparse Block-Diagonal Batch Adjacency Matrix\nO(N+E) Memory Scaling (Zero OOM under 8GB VRAM)",
                 fontsize=11, fontweight="bold", pad=12)
    plt.tight_layout()
    for target_dir in [FIGURES_DIR, MID_EVAL_DIR]:
        plt.savefig(target_dir / "sparse_block_diagonal.png", dpi=300)
    plt.close()
    logger.info("Saved sparse_block_diagonal.png")


def copy_figures_to_mid_eval():
    """Copies all generated figures into reports/mid_eval1 for direct pdflatex inclusion."""
    for img in FIGURES_DIR.glob("*.png"):
        dest = MID_EVAL_DIR / img.name
        dest.write_bytes(img.read_bytes())
        logger.info(f"Copied {img.name} to {dest}")


def main():
    logger.info("==================================================================")
    logger.info("NODUS: AUTOMATED REPORT ARTIFACTS & EVALUATION SUITE")
    logger.info("==================================================================")

    # 1. Token reduction measurement
    reduction_data = measure_token_reduction()

    # 2. Confusion matrix
    conf_matrix = get_confusion_matrix()

    # 3. Plots
    plot_confusion_matrix(conf_matrix)
    plot_gantt_chart()
    plot_gnn_layer_stack()
    plot_sparse_block_diagonal()

    # 4. Copy to reports/mid_eval1
    copy_figures_to_mid_eval()

    # Save summary json
    summary_path = REPORTS_DIR / "evaluation_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "token_reduction": reduction_data,
            "confusion_matrix": conf_matrix
        }, f, indent=2)
    logger.info(f"Saved evaluation summary to {summary_path}")


if __name__ == "__main__":
    main()
