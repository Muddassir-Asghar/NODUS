"""
Nodus - figures for the panel report (src/evaluation/plot_panel_figures.py).

  reports/figures/agent_ablation_v2.png   improved / verified per condition, read from
                                          reports/agent_benchmark_v2.json (pooled, seed 0)

Same style and colours as plot_fyp1_figures.ablation(), so the two benchmarks read alike.

    python src/evaluation/plot_panel_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "reports" / "figures"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
BLUE, ORANGE = "#257de0", "#f47230"          # categorical slots 1 and 2 (reference palette)

LABELS = {"S-v2": "S-v2\nsingle agent", "SN-v2": "SN-v2\nequal compute", "M-v2": "M-v2\nagents",
          "M-v2-same": "M-v2-same\nEvaluator on Qwen", "M-v2-K1": "M-v2-K1\none plan",
          "M-v2-nodiag": "M-v2-nodiag\nno diagnosis"}


def ablation_v2() -> Path:
    d = json.loads((ROOT / "reports" / "agent_benchmark_v2.json").read_text(encoding="utf-8"))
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
    ax.set_ylim(0, 105)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="y", colors=TEXT2, labelsize=8, length=0)
    ax.tick_params(axis="x", length=0)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=2)
    ax.set_title(f"Agents v2 test set: {n} cases, seed 0, max 3 attempts", fontsize=10, color=TEXT, loc="left")
    fig.tight_layout()
    out = FIG / "agent_ablation_v2.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


if __name__ == "__main__":
    print("wrote", ablation_v2())
