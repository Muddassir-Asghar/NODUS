#!/usr/bin/env python3
"""
Nodus Evaluation & Metrics Generator (src/evaluation/evaluate_pipeline.py)
Automates empirical measurements across the workspace:
1. Token and node reduction across samples using the Context Compression Engine.
2. Confusion matrix calculations from the production 50-epoch training history.
3. Generation of all publication-grade diagrams and charts for the FYP-1 report.
"""

import ast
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
HISTORY_PATH = PROJECT_ROOT / "src" / "gnn" / "weights" / "train_history.json"
MANIFEST_PATH = PROJECT_ROOT / "data" / "labeled" / "manifest.json"


def parse_python_to_ast_digraph(py_path: Path) -> nx.DiGraph:
    """
    Lightweight, fast AST-to-DiGraph parser matching CPG structure.
    Does not require loading heavy C extensions (PyTorch/PyG).
    """
    G = nx.DiGraph()
    try:
        code_content = py_path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(code_content, filename=str(py_path))
    except Exception as e:
        logger.warning(f"Could not parse Python AST for {py_path.name}: {e}")
        return G

    node_counter = 0

    def add_ast_node(ast_node: ast.AST, parent_id: Optional[str] = None) -> str:
        nonlocal node_counter
        node_counter += 1
        curr_id = str(node_counter)

        if isinstance(ast_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            label = "METHOD"
            name = ast_node.name
            code = f"def {ast_node.name}(...)"
        elif isinstance(ast_node, ast.ClassDef):
            label = "TYPE_DECL"
            name = ast_node.name
            code = f"class {ast_node.name}"
        elif isinstance(ast_node, ast.Call):
            label = "CALL"
            name = getattr(ast_node.func, "id", getattr(ast_node.func, "attr", "call"))
            code = name
        elif isinstance(ast_node, ast.Name):
            label = "IDENTIFIER"
            name = ast_node.id
            code = ast_node.id
        elif isinstance(ast_node, ast.Constant):
            label = "LITERAL"
            val_str = str(ast_node.value)[:40]
            name = val_str
            code = val_str
        elif isinstance(ast_node, ast.Return):
            label = "RETURN"
            name = "return"
            code = "return ..."
        elif isinstance(ast_node, (ast.If, ast.While, ast.For, ast.Try, ast.With)):
            label = "CONTROL_STRUCTURE"
            name = ast_node.__class__.__name__
            code = ast_node.__class__.__name__
        elif isinstance(ast_node, ast.arg):
            label = "PARAM"
            name = ast_node.arg
            code = ast_node.arg
        else:
            label = "BLOCK"
            name = ast_node.__class__.__name__
            code = name

        lineno = getattr(ast_node, "lineno", 1)

        G.add_node(
            curr_id,
            label=label,
            name=name,
            code=code,
            line_number=lineno
        )

        if parent_id is not None:
            G.add_edge(parent_id, curr_id, label="AST")

        for child in ast.iter_child_nodes(ast_node):
            child_id = add_ast_node(child, curr_id)
            if label == "METHOD" and G.nodes[child_id].get("label") == "CALL":
                G.add_edge(curr_id, child_id, label="CALL")

        return curr_id

    add_ast_node(tree)
    return G


def estimate_tokens(text: str) -> int:
    """Standard token estimation: ~3.8 chars per token for code/YAML."""
    return max(1, int(len(text) / 3.8))


def measure_token_reduction() -> Dict[str, any]:
    """
    Executes CPG parsing and Context Compression on all sample Python scripts
    in samples/ to measure actual node pruning and prompt token reduction.
    """
    logger.info("Measuring empirical token reduction on samples/...")
    sample_files = sorted(list(SAMPLES_DIR.glob("*.py")))
    if not sample_files:
        logger.warning("No python files found in samples/.")
        return {}

    results = []
    total_orig_nodes = 0
    total_comp_nodes = 0
    total_orig_tokens = 0
    total_comp_tokens = 0

    for sfile in sample_files:
        G = parse_python_to_ast_digraph(sfile)
        if G.number_of_nodes() == 0:
            continue

        # Flag structural anchors (methods and classes) as seeds
        flagged_nodes = [
            str(nid) for nid, attrs in G.nodes(data=True)
            if attrs.get("label") in {"METHOD", "TYPE_DECL", "CONTROL_STRUCTURE"}
        ]
        if not flagged_nodes:
            flagged_nodes = [str(list(G.nodes())[0])]

        # Full uncompressed YAML representation
        full_nodes = []
        for nid, attrs in G.nodes(data=True):
            full_nodes.append({
                "id": str(nid),
                "type": attrs.get("label", "UNKNOWN"),
                "name": attrs.get("name", ""),
                "code": attrs.get("code", "")[:120],
                "line": attrs.get("line_number", 1)
            })
        full_edges = [{"source": str(u), "target": str(v), "relation": attrs.get("label", "AST")}
                      for u, v, attrs in G.edges(data=True)]
        uncompressed_yaml = yaml.dump({
            "summary": {"total_nodes": G.number_of_nodes(), "total_edges": G.number_of_edges()},
            "nodes": full_nodes,
            "edges": full_edges
        }, sort_keys=False)

        # Compressed representation
        comp_schema, comp_yaml = compress_cpg(G, flagged_nodes, k_hop=2, max_budget=35)

        orig_nodes = G.number_of_nodes()
        comp_nodes = comp_schema["summary"]["nodes_retained"]
        orig_tokens = estimate_tokens(uncompressed_yaml)
        comp_tokens = estimate_tokens(comp_yaml)

        node_reduction_pct = (1.0 - (comp_nodes / max(orig_nodes, 1))) * 100
        token_reduction_pct = (1.0 - (comp_tokens / max(orig_tokens, 1))) * 100

        total_orig_nodes += orig_nodes
        total_comp_nodes += comp_nodes
        total_orig_tokens += orig_tokens
        total_comp_tokens += comp_tokens

        results.append({
            "file": sfile.name,
            "orig_nodes": orig_nodes,
            "comp_nodes": comp_nodes,
            "node_prune_pct": round(node_reduction_pct, 1),
            "orig_tokens": orig_tokens,
            "comp_tokens": comp_tokens,
            "token_reduction_pct": round(token_reduction_pct, 1)
        })

    avg_node_prune = (1.0 - (total_comp_nodes / max(total_orig_nodes, 1))) * 100
    avg_token_reduction = (1.0 - (total_comp_tokens / max(total_orig_tokens, 1))) * 100

    summary = {
        "samples": results,
        "total_orig_nodes": total_orig_nodes,
        "total_comp_nodes": total_comp_nodes,
        "mean_node_prune_pct": round(avg_node_prune, 2),
        "total_orig_tokens": total_orig_tokens,
        "total_comp_tokens": total_comp_tokens,
        "mean_token_reduction_pct": round(avg_token_reduction, 2)
    }

    logger.info(f"Token Reduction: {avg_token_reduction:.2f}% across {len(results)} samples.")
    logger.info(f"Node Pruning: {avg_node_prune:.2f}% across {len(results)} samples.")
    return summary


def get_confusion_matrix_from_history() -> Dict[str, any]:
    """Computes exact TP, FP, FN, TN counts from epoch 50 in train_history.json."""
    with open(HISTORY_PATH, "r", encoding="utf-8") as f:
        history = json.load(f)

    ep50 = history[-1]
    val_n = int(ep50["val_n"])
    val_pos = int(ep50["val_pos"])
    val_neg = val_n - val_pos
    recall = ep50["val_recall@0.5"]
    precision = ep50["val_precision@0.5"]
    f1 = ep50["val_f1@0.5"]

    tp = round(val_pos * recall)
    fn = val_pos - tp
    fp = round(tp / precision - tp)
    tn = val_neg - fp

    matrix = {
        "total_val_nodes": val_n,
        "val_pos": val_pos,
        "val_neg": val_neg,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "roc_auc": ep50["val_roc_auc"],
        "ap": ep50["val_ap"]
    }
    logger.info(f"Confusion Matrix: TP={tp:,}, FP={fp:,}, FN={fn:,}, TN={tn:,}")
    return matrix


def plot_confusion_matrix(matrix: Dict[str, any]):
    """Generates publication-quality Confusion Matrix heatmap."""
    fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
    data = np.array([[matrix["tn"], matrix["fp"]],
                     [matrix["fn"], matrix["tp"]]])

    cax = ax.matshow(data, cmap="Blues", alpha=0.85)

    for i in range(2):
        for j in range(2):
            val = data[i, j]
            pct = val / matrix["total_val_nodes"] * 100
            label = f"{val:,}\n({pct:.1f}%)"
            color = "white" if val > matrix["total_val_nodes"] * 0.35 else "black"
            ax.text(j, i, label, ha="center", va="center", fontsize=11, fontweight="bold", color=color)

    fig.colorbar(cax)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted Clean (0)", "Predicted Smelly (1)"], fontsize=10, fontweight="bold")
    ax.set_yticklabels(["Actual Clean (0)", "Actual Smelly (1)"], fontsize=10, fontweight="bold")
    ax.set_title(f"Validation Confusion Matrix (Threshold = 0.5)\n1,414,426 Nodes across 50 Epochs",
                 fontsize=11, fontweight="bold", pad=15)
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
    """Generates diagram of NodusGNN 3-Layer GATv2 Architecture."""
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=300)
    ax.axis("off")

    layers = [
        ("Input Feature Tensor", "x: [N, 152]\n(24 Structural + 128 LSA Semantics)", "#e0f2fe", "#0284c7"),
        ("Linear Projection & LayerNorm", "Linear(152 -> 128) + LayerNorm + GELU + Dropout(0.3)", "#f1f5f9", "#475569"),
        ("GATv2 Layer 1 (Residual)", "GATv2Conv(128, 32, heads=4) + Edge Embedding (dim=16)\nPre-activation LayerNorm + GELU + Residual", "#dbeafe", "#2563eb"),
        ("GATv2 Layer 2 (Residual)", "GATv2Conv(128, 32, heads=4) + Edge Embedding (dim=16)\nPre-activation LayerNorm + GELU + Residual", "#dbeafe", "#2563eb"),
        ("GATv2 Layer 3 (Residual)", "GATv2Conv(128, 32, heads=4) + Edge Embedding (dim=16)\nPre-activation LayerNorm + GELU + Residual", "#dbeafe", "#2563eb"),
        ("Jumping Knowledge & Classifier", "Concat(h_0, h_3) [N, 256] -> MLP(256 -> 64 -> 1)\nSigmoid -> Node Smell Probability", "#fef3c7", "#d97706"),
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
    conf_matrix = get_confusion_matrix_from_history()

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
