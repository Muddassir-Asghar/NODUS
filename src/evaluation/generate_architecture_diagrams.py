#!/usr/bin/env python3
"""
Nodus Architectural Diagrams Generator (src/evaluation/generate_architecture_diagrams.py)
Generates high-resolution publication-quality PNG diagrams for:
1. Fig 2.1: Proposal Architecture Overview
2. Fig 4.1: Use Case Diagram (Actors & UC-1..UC-6)
3. Fig 5.1: Implemented System Architecture
4. Fig 5.2: Domain Model Class Diagram
5. Fig 5.3: Sequence / Activity Diagram
6. Fig 5.4: Auto-Oracle Labeling Pipeline
"""

import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import json as _json  # noqa: E402

from src.common.cpg_schema import NUM_NODE_TYPES, NUM_NUMERIC_FEATURES, STRUCT_DIM  # noqa: E402
from src.common.smells import NUM_DESIGN_SMELLS  # noqa: E402

_SEM_DIM = 128
_meta_path = PROJECT_ROOT / "data" / "embedded" / "embedding_meta.json"
if _meta_path.exists():
    _SEM_DIM = int(_json.loads(_meta_path.read_text()).get("semantic_dim", 128))
FEAT_DIM = STRUCT_DIM + _SEM_DIM
_lab = PROJECT_ROOT / "data" / "labeled" / "manifest.json"
_CORPUS = "labelled corpus"
if _lab.exists():
    _m = _json.loads(_lab.read_text())
    _g = _m.get("graphs", []) if isinstance(_m, dict) else _m
    _CORPUS = f"{len(_g):,} graphs ({sum(x.get('num_nodes', 0) for x in _g):,} nodes)"
EDGE_TXT = "AST + CFG + CDG + REACHING_DEF\n+ CALL / ARGUMENT / REF"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MID_EVAL_DIR = REPORTS_DIR / "mid_eval1"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
MID_EVAL_DIR.mkdir(parents=True, exist_ok=True)


def save_fig(fig, filename: str):
    for d in [FIGURES_DIR, MID_EVAL_DIR]:
        fig.savefig(d / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {filename}")


def generate_proposal_architecture():
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.5)
    ax.axis("off")

    stages = [
        ("Data Ingestion\n& Mining", "Django, SciPy, NumPy\nRaw .py sources", 0.5, "#e0f2fe", "#0284c7"),
        ("CPG Extraction\n(Python CPG / Joern)", EDGE_TXT, 2.1, "#f0fdf4", "#16a34a"),
        ("GNN Smell\nDetector", "NodusGNN (GATv2)\nNode-level probabilities", 3.7, "#fef3c7", "#d97706"),
        ("Context Graph\nCompression", "k-hop neighborhood\n& structural anchors", 5.3, "#ede9fe", "#7c3aed"),
        ("Multi-Agent\nDebate (MAD)", "Architect vs Validator\nPrompt debate loop", 6.9, "#fee2e2", "#dc2626"),
        ("Autonomous TDD\n& Verified PR", "Test execution &\nGitHub pull request", 8.5, "#dcfce7", "#15803d"),
    ]

    for title, desc, x, fc, ec in stages:
        rect = patches.FancyBboxPatch((x, 1.2), 1.35, 2.0, boxstyle="round,pad=0.04,rounding_size=0.03",
                                      fc=fc, ec=ec, lw=1.8)
        ax.add_patch(rect)
        ax.text(x + 0.675, 2.45, title, ha="center", va="center", fontsize=9, fontweight="bold", color="#0f172a")
        ax.text(x + 0.675, 1.65, desc, ha="center", va="center", fontsize=7.5, color="#334155")

        if x < 8.0:
            ax.annotate("", xy=(x + 1.45, 2.2), xytext=(x + 1.35, 2.2),
                        arrowprops=dict(facecolor="#475569", edgecolor="#475569", width=2.0, headwidth=6, shrink=0.05))

    ax.set_title("Nodus End-to-End System Architecture Overview (from Proposal)", fontsize=11, fontweight="bold", pad=12)
    save_fig(fig, "nodus_proposal_architecture.png")


def generate_use_case_diagram():
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    # Boundary box
    system_rect = patches.FancyBboxPatch((2.2, 0.4), 5.6, 5.0, boxstyle="round,pad=0.04",
                                         fc="#f8fafc", ec="#0284c7", lw=2, linestyle="--")
    ax.add_patch(system_rect)
    ax.text(5.0, 5.15, "System Boundary: Nodus Refactoring Engine", ha="center", fontsize=10.5, fontweight="bold", color="#0369a1")

    use_cases = [
        (3.0, 4.3, "UC-1: Ingest Python Repository & Extract CPG"),
        (3.0, 3.5, "UC-2: Autonomous Node Smell Detection (GATv2)"),
        (3.0, 2.7, "UC-3: Context Graph Pruning & Compression"),
        (3.0, 1.9, "UC-4: Local Patch Synthesis (Qwen2.5-Coder)"),
        (3.0, 1.1, "UC-5: Multi-Agent Refactoring Debate (Planned)"),
        (3.0, 0.6, "UC-6: Interactive SaaS Visualization (Cytoscape)"),
    ]

    for x, y, title in use_cases:
        ellipse = patches.FancyBboxPatch((x, y - 0.15), 4.0, 0.45, boxstyle="round,pad=0.04,rounding_size=0.15",
                                        fc="#ffffff", ec="#2563eb", lw=1.4)
        ax.add_patch(ellipse)
        ax.text(x + 2.0, y + 0.08, title, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#1e293b")

    actors = [
        (1.0, 3.8, "Developer\n(Primary Actor)"),
        (1.0, 1.8, "Architect\n(Reviewer)"),
        (9.0, 2.8, "Researcher\n(Evaluator)")
    ]

    for x, y, name in actors:
        circle = plt.Circle((x, y + 0.35), 0.22, color="#0f172a", fill=False, lw=1.6)
        ax.add_patch(circle)
        ax.plot([x, x], [y + 0.13, y - 0.25], color="#0f172a", lw=1.6)
        ax.plot([x - 0.22, x + 0.22], [y, y], color="#0f172a", lw=1.6)
        ax.plot([x, x - 0.2], [y - 0.25, y - 0.55], color="#0f172a", lw=1.6)
        ax.plot([x, x + 0.2], [y - 0.25, y - 0.55], color="#0f172a", lw=1.6)
        ax.text(x, y - 0.8, name, ha="center", fontsize=8, fontweight="bold", color="#0f172a")

    ax.plot([1.2, 3.0], [3.6, 4.3], color="#64748b", lw=1.2)
    ax.plot([1.2, 3.0], [3.6, 3.5], color="#64748b", lw=1.2)
    ax.plot([1.2, 3.0], [3.6, 1.9], color="#64748b", lw=1.2)
    ax.plot([1.2, 3.0], [1.8, 2.7], color="#64748b", lw=1.2)
    ax.plot([1.2, 3.0], [1.8, 1.1], color="#64748b", lw=1.2)
    ax.plot([1.2, 3.0], [1.8, 0.6], color="#64748b", lw=1.2)
    ax.plot([8.8, 7.0], [2.8, 3.5], color="#64748b", lw=1.2)
    ax.plot([8.8, 7.0], [2.8, 4.3], color="#64748b", lw=1.2)

    ax.set_title("Nodus System Use Case Model (Actors & Functional Requirements)", fontsize=11, fontweight="bold")
    save_fig(fig, "nodus_use_case_diagram.png")


def generate_system_architecture():
    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=300)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.8)
    ax.axis("off")

    # Pipeline blocks
    blocks = [
        (0.4, 3.0, 1.6, 1.5, "Input Source\nCode (.py)", "Raw repositories\n(Django, SciPy...)", "#f1f5f9", "#475569"),
        (2.4, 3.0, 1.8, 1.5, "CPG Builder\n(Python / Joern)", EDGE_TXT, "#e0f2fe", "#0284c7"),
        (4.6, 3.0, 1.8, 1.5, "Feature Embedding\nEngine", f"{NUM_NODE_TYPES} node types + {NUM_NUMERIC_FEATURES} num\n+ {_SEM_DIM} LSA = {FEAT_DIM} dims", "#f0fdf4", "#16a34a"),
        (6.8, 3.0, 1.8, 1.5, "NodusGNN\n(3x GATv2)", "Hidden: 128, Heads: 4\nEdge Emb (dim=16)", "#fef3c7", "#d97706"),
        (9.0, 3.0, 1.6, 1.5, "Context Pruning\nEngine", "k=2 hop radius\n~68% token reduction", "#ede9fe", "#7c3aed"),
        (9.0, 0.6, 1.6, 1.5, "Ollama LLM\nSynthesis", "Qwen2.5-Coder-7B\n(4-bit quantized)", "#fee2e2", "#dc2626"),
        (6.8, 0.6, 1.8, 1.5, "Multi-Agent Debate\n& TDD (Planned)", "Architect vs Validator\nTest execution loop", "#f8fafc", "#94a3b8"),
        (4.6, 0.6, 1.8, 1.5, "Verified Pull\nRequest", "Validated syntactic &\nsemantic patch", "#dcfce7", "#15803d"),
        (0.4, 0.6, 3.8, 1.5, "Auto-Oracle Training Branch", f"Radon + Pylint + Flake8 (C901) + Smellcheck -> design-smell taxonomy\n{_CORPUS}", "#fffbeb", "#f59e0b")
    ]

    for x, y, w, h, title, desc, fc, ec in blocks:
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.02",
                                      fc=fc, ec=ec, lw=1.8)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h*0.65, title, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#0f172a")
        ax.text(x + w/2, y + h*0.25, desc, ha="center", va="center", fontsize=7, color="#334155")

    # Connect forward inference flow
    ax.annotate("", xy=(2.3, 3.75), xytext=(2.0, 3.75), arrowprops=dict(facecolor="#0284c7", width=1.5, headwidth=5))
    ax.annotate("", xy=(4.5, 3.75), xytext=(4.2, 3.75), arrowprops=dict(facecolor="#16a34a", width=1.5, headwidth=5))
    ax.annotate("", xy=(6.7, 3.75), xytext=(6.4, 3.75), arrowprops=dict(facecolor="#d97706", width=1.5, headwidth=5))
    ax.annotate("", xy=(8.9, 3.75), xytext=(8.6, 3.75), arrowprops=dict(facecolor="#7c3aed", width=1.5, headwidth=5))
    ax.annotate("", xy=(9.8, 2.2), xytext=(9.8, 2.9), arrowprops=dict(facecolor="#dc2626", width=1.5, headwidth=5))
    ax.annotate("", xy=(8.7, 1.35), xytext=(8.9, 1.35), arrowprops=dict(facecolor="#94a3b8", width=1.5, headwidth=5))
    ax.annotate("", xy=(6.5, 1.35), xytext=(6.7, 1.35), arrowprops=dict(facecolor="#15803d", width=1.5, headwidth=5))
    ax.annotate("", xy=(5.5, 2.9), xytext=(4.0, 2.2), arrowprops=dict(facecolor="#f59e0b", width=1.2, headwidth=5, linestyle="--"))

    ax.set_title("Nodus Implemented System Architecture & Offline Oracle Training Flow", fontsize=11, fontweight="bold", pad=12)
    save_fig(fig, "nodus_system_architecture.png")


def generate_domain_model():
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.5)
    ax.axis("off")

    classes = [
        (0.5, 3.2, 2.2, 1.8, "Repository", ["- repo_name: str", "- commit_hash: str", "- source_files: List"]),
        (3.5, 3.2, 2.2, 1.8, "SourceFile", ["- file_path: Path", "- code: str", "- lines: int", "- cpg: CPG"]),
        (6.5, 3.2, 2.8, 1.8, "CodePropertyGraph", ["- nodes: Dict[str, Node]", "- edges: List[Edge]", "- graph_id: str"]),
        (0.5, 0.6, 2.2, 1.9, "SmellRecord", ["- smell_type: str", "- line_number: int", "- oracle: str", "- severity: str"]),
        (3.5, 0.6, 2.2, 1.9, "Node", ["- node_id: str", "- type: str", f"- feature_x: Tensor[{FEAT_DIM}]", "- y: int, y_smell[K]"]),
        (6.5, 0.6, 2.8, 1.9, "RefactoringPatch", ["- source_file: str", "- diff: str", "- compressed_context: str", "- tdd_status: bool"]),
    ]

    for x, y, w, h, name, fields in classes:
        rect = patches.Rectangle((x, y), w, h, fc="#f8fafc", ec="#1e293b", lw=1.5)
        ax.add_patch(rect)
        hdr = patches.Rectangle((x, y + h - 0.45), w, 0.45, fc="#e2e8f0", ec="#1e293b", lw=1.5)
        ax.add_patch(hdr)
        ax.text(x + w/2, y + h - 0.22, name, ha="center", va="center", fontsize=9.5, fontweight="bold", color="#0f172a")

        y_offset = y + h - 0.75
        for f in fields:
            ax.text(x + 0.12, y_offset, f, fontsize=8, color="#334155")
            y_offset -= 0.30

    # Association lines
    ax.plot([2.7, 3.5], [4.1, 4.1], color="#1e293b", lw=1.5)
    ax.text(2.8, 4.25, "1", fontsize=8, fontweight="bold")
    ax.text(3.3, 4.25, "*", fontsize=8, fontweight="bold")

    ax.plot([5.7, 6.5], [4.1, 4.1], color="#1e293b", lw=1.5)
    ax.text(5.8, 4.25, "1", fontsize=8, fontweight="bold")
    ax.text(6.3, 4.25, "1", fontsize=8, fontweight="bold")

    ax.plot([4.6, 4.6], [3.2, 2.5], color="#1e293b", lw=1.5)
    ax.plot([4.6, 6.5], [2.5, 2.5], color="#1e293b", lw=1.5)
    ax.plot([7.9, 7.9], [3.2, 2.5], color="#1e293b", lw=1.5)

    ax.set_title("Nodus Domain Model Class Diagram (Entities, Attributes & Associations)", fontsize=11, fontweight="bold", pad=12)
    save_fig(fig, "nodus_domain_model.png")


def generate_sequence_diagram():
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.5)
    ax.axis("off")

    lifelines = [
        (1.2, "Client / Web UI"),
        (3.2, "FastAPI Router"),
        (5.2, "CPG Engine (Python / Joern)"),
        (7.2, "NodusGNN Detector"),
        (9.0, "Context Compressor / Ollama")
    ]

    for x, name in lifelines:
        box = patches.FancyBboxPatch((x - 0.8, 6.7), 1.6, 0.6, boxstyle="round,pad=0.02", fc="#e2e8f0", ec="#475569", lw=1.2)
        ax.add_patch(box)
        ax.text(x, 7.0, name, ha="center", va="center", fontsize=8, fontweight="bold", color="#0f172a")
        ax.plot([x, x], [0.6, 6.7], color="#94a3b8", linestyle="--", lw=1.2)

    messages = [
        (6.2, 1.2, 3.2, "1. POST /analyze-and-refactor (source_code)", True),
        (5.4, 3.2, 5.2, "2. parse_code_to_cpg()", True),
        (4.7, 5.2, 3.2, "3. Return NetworkX CPG DiGraph", False),
        (4.0, 3.2, 7.2, "4. run_gnn_inference(G, threshold=0.5)", True),
        (3.3, 7.2, 3.2, "5. Flagged smelly node IDs", False),
        (2.6, 3.2, 9.0, "6. compress_cpg() + query local Qwen2.5", True),
        (1.8, 9.0, 3.2, "7. Refactored code patch + metrics", False),
        (1.1, 3.2, 1.2, "8. JSON Response (patch, nodes, compression)", False),
    ]

    for y, x1, x2, text, forward in messages:
        color = "#2563eb" if forward else "#059669"
        linestyle = "-" if forward else "--"
        ax.annotate("", xy=(x2, y), xytext=(x1, y),
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.4, linestyle=linestyle))
        mid_x = (x1 + x2) / 2
        ax.text(mid_x, y + 0.15, text, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=color)

    ax.set_title("Nodus End-to-End Inference Sequence Diagram", fontsize=11, fontweight="bold", pad=12)
    save_fig(fig, "nodus_sequence_diagram.png")


def generate_auto_oracle_pipeline():
    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    stages = [
        (0.5, 3.2, 2.5, 1.6, "1. Target Repositories", "Django, NumPy, SciPy,\nRequests, BeautifulSoup4,\nSmellyCodeDataset", "#f8fafc", "#475569"),
        (3.8, 3.2, 2.8, 1.6, "2. Multi-Tool Analysis", "• Radon / Flake8: CC > 15\n• Pylint: size & design checks\n• Smellcheck: rule-code table", "#fef3c7", "#d97706"),
        (7.2, 3.2, 2.3, 1.6, "3. Unified Catalog", "data/labels/\nnodus_unified_smells.csv\n(deduplicated CSV)", "#ede9fe", "#7c3aed"),
        (3.8, 0.6, 2.8, 1.7, "4. AST Interval Resolver", "label_mapper.py:\nMaps lines -> AST intervals\nVectorized difference arrays", "#e0f2fe", "#0284c7"),
        (7.2, 0.6, 2.3, 1.7, "5. Binary PyG Tensors", f"data/labeled/*.pt\n{_CORPUS}\nx[{FEAT_DIM}], y[N], y_smell[{NUM_DESIGN_SMELLS}]", "#dcfce7", "#15803d"),
    ]

    for x, y, w, h, title, desc, fc, ec in stages:
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.03",
                                      fc=fc, ec=ec, lw=1.8)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h - 0.35, title, ha="center", va="center", fontsize=9, fontweight="bold", color="#0f172a")
        ax.text(x + w/2, y + h*0.35, desc, ha="center", va="center", fontsize=7.5, color="#334155")

    # Connectors
    ax.annotate("", xy=(3.7, 4.0), xytext=(3.1, 4.0), arrowprops=dict(facecolor="#d97706", width=1.5, headwidth=5))
    ax.annotate("", xy=(7.1, 4.0), xytext=(6.7, 4.0), arrowprops=dict(facecolor="#7c3aed", width=1.5, headwidth=5))
    ax.annotate("", xy=(5.2, 2.4), xytext=(8.3, 3.1), arrowprops=dict(facecolor="#0284c7", width=1.5, headwidth=5, linestyle="--"))
    ax.annotate("", xy=(7.1, 1.45), xytext=(6.7, 1.45), arrowprops=dict(facecolor="#15803d", width=1.5, headwidth=5))

    ax.set_title("Nodus Auto-Oracle Multi-Tool Labeling & Graph Tensor Generation Pipeline", fontsize=11, fontweight="bold", pad=12)
    save_fig(fig, "nodus_auto_oracle_pipeline.png")


def main():
    print("Generating architectural figures for Nodus FYP-1 Report...")
    generate_proposal_architecture()
    generate_use_case_diagram()
    generate_system_architecture()
    generate_domain_model()
    generate_sequence_diagram()
    generate_auto_oracle_pipeline()
    print("All architectural diagrams successfully generated and copied to reports/mid_eval1!")


if __name__ == "__main__":
    main()
