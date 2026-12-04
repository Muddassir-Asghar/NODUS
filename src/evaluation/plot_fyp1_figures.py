"""
Nodus - figures for the FYP-1 report (src/evaluation/plot_fyp1_figures.py).

  reports/figures/agent_ablation.png       improved / verified per condition, read from
                                           reports/agent_benchmark.json (pooled, seed 0)
  reports/figures/nodus_architecture_v2.png the system as built at the end of Iteration 2

    python src/evaluation/plot_fyp1_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "reports" / "figures"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
BLUE, ORANGE = "#257de0", "#f47230"          # categorical slots 1 and 2 (reference palette)

LABELS = {"B3": "B3\nno graph", "S3": "S3\nsingle agent", "A3": "A3\n+ plan", "D3": "D3\n+ debate",
          "F3": "F3\n+ review (full)", "SN": "SN\n7 samples"}


def ablation() -> Path:
    d = json.loads((ROOT / "reports" / "agent_benchmark.json").read_text(encoding="utf-8"))
    c = d["pooled"]["conditions"]
    conds = [k for k in LABELS if k in c]
    imp = [100 * c[k]["improved"] for k in conds]
    ver = [100 * c[k]["verified"] for k in conds]
    n = c[conds[0]]["n"]
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=200)
    x = range(len(conds))
    w = 0.38
    gap = 0.02                                    # surface gap between adjacent bars
    b1 = ax.bar([i - w / 2 - gap / 2 for i in x], ver, w, color=ORANGE, label="Verified", zorder=3)
    b2 = ax.bar([i + w / 2 + gap / 2 for i in x], imp, w, color=BLUE, label="Improved (primary)", zorder=3)
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}",
                    ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_xticks(list(x))
    ax.set_xticklabels([LABELS[k] for k in conds], fontsize=8.5, color=TEXT)
    ax.set_ylabel("% of cases", color=TEXT2, fontsize=9)
    ax.set_ylim(0, 85)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="y", colors=TEXT2, labelsize=8, length=0)
    ax.tick_params(axis="x", length=0)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=2)
    ax.set_title(f"Iteration 2 ablation: {n} cases, seed 0, max 3 attempts", fontsize=10, color=TEXT, loc="left")
    fig.tight_layout()
    out = FIG / "agent_ablation.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def architecture() -> Path:
    fig, ax = plt.subplots(figsize=(11, 6.2), dpi=200)
    ax.set_xlim(0, 110)
    ax.set_ylim(0, 62)
    ax.axis("off")

    def box(x, y, w, h, title, body, edge):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    linewidth=1.4, edgecolor=edge, facecolor="white"))
        ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top", fontsize=8.6, weight="bold", color=TEXT)
        ax.text(x + w / 2, y + h - 6.4, body, ha="center", va="top", fontsize=6.9, color=TEXT2, linespacing=1.35)

    def arrow(x1, y1, x2, y2, dashed=False):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10, linewidth=1.1,
                                     color=TEXT2, linestyle="--" if dashed else "-"))

    ax.text(1, 60.5, "Laptop (RTX 5060, 8 GB): analysis, GNN, verification, Docker sandbox, dashboard",
            fontsize=8.5, color=TEXT, weight="bold")
    ax.text(46, 8.4, "RunPod A40 (48 GB): LLM only, vLLM, reached through an SSH tunnel on loopback",
            fontsize=8.5, color=TEXT, weight="bold")
    # row 1: analysis
    box(1, 41, 19, 16, "Ingestion", "file, zip or public\nGitHub repository\n(workspace sandbox)", BLUE)
    box(23, 41, 19, 16, "CPG builder", "Python-native, 9 relations\n(AST, CFG, CDG,\nREACHING_DEF, CALL, ...)\nJoern as 2nd backend", BLUE)
    box(45, 41, 19, 16, "NodusGNN", "3x GATv2 + smell-type head\n154-dim features\nnode + entity scores", BLUE)
    box(67, 41, 19, 16, "Scope + context", "entity-scoped target,\noutline, compact CPG\ncontext, graph summary\n(repo / file / entity)", BLUE)
    box(89, 41, 20, 16, "Dashboard", "health score, categories,\ngraphs, compare view,\nAI fixes with status", BLUE)
    for x in (20.4, 42.4, 64.4):
        arrow(x + 0.4, 49, x + 2.4, 49)
    arrow(86.4, 49, 88.6, 49)
    # row 2: refactoring
    box(1, 15, 24, 21, "Orchestrator", "single (default):\nProgrammer + repair\n\nagents (optional):\nArchitect plan, debate,\nPatch review", ORANGE)
    box(29, 15, 26, 21, "Deterministic checks", "syntax, no-change, interface\ncallers in other files\nsmell delta (oracle +\ndesign rules)\nrepair on failure", ORANGE)
    box(59, 15, 24, 21, "Behaviour (Docker)", "project tests, or frozen\ncharacterization tests\nno network, read-only,\n2 CPU / 2 GB", ORANGE)
    box(87, 15, 22, 21, "Outcome", "improved > verified >\nsafe > unverified /\nrejected / no change;\nnothing written unless\nthe user applies it", ORANGE)
    arrow(25.6, 25.5, 28.6, 25.5)
    arrow(55.6, 25.5, 58.6, 25.5)
    arrow(83.6, 25.5, 86.6, 25.5)
    arrow(76.5, 40.6, 13, 36.6)
    arrow(98, 36.6, 99, 40.6)
    # pod
    box(1, 1.5, 40, 9, "vLLM: Qwen3.8-27B-FP8", "32k context, prefix caching, JSON-schema output", TEXT2)
    arrow(13, 14.6, 13, 11.0, dashed=True)
    arrow(17, 11.0, 17, 14.6, dashed=True)
    ax.text(46, 4.4, "Local development: the same client talks to Ollama (qwen2.5-coder:7b q4)",
            fontsize=7.2, color=TEXT2)
    out = FIG / "nodus_architecture_v2.png"
    fig.savefig(out, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    for p in (ablation(), architecture()):
        print("wrote", p)
