#!/usr/bin/env python3
"""
Nodus - corrected-results figure for the report (src/evaluation/plot_corrected_results.py).

Test-set average precision of NodusGNN vs the strongest non-graph baselines, at node level
and at function/class level, for the graph split and the repository holdout. Read from the
on-disk artifacts (eval_results_seed*.json, baselines.json) so it can be regenerated.

Colours: the first three categorical slots of the validated reference palette (fixed order:
NodusGNN, MLP, size rule); identity is also given by the legend and by direct value labels.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RUNS = {"Graph split": ("src/gnn/weights", "reports/baselines.json"),
        "Repo holdout (SciPy unseen)": ("src/gnn/weights/runs/repo_holdout", "reports/runs/repo_holdout/baselines.json")}
MODELS = [("NodusGNN", "#2a78d6"), ("MLP (no graph)", "#eb6834"), ("Size rule", "#1baf7a")]
LEVELS = [("Node level", None), ("Function / class level", "entity")]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def gnn_ap(weights: Path, level):
    vals = []
    for p in sorted(weights.glob("eval_results_seed*.json")):
        t = json.loads(p.read_text(encoding="utf-8"))["test"]
        vals.append((t[level] if level else t)["ap"])
    return statistics.mean(vals), (statistics.pstdev(vals) if len(vals) > 1 else 0.0)


def base_ap(path: Path, model: str, level):
    t = json.loads(path.read_text(encoding="utf-8"))["results"][model]["test"]
    return (t[level] if level else t)["ap"], 0.0


def collect():
    out = {}
    for run, (w, b) in RUNS.items():
        for lvl_name, lvl in LEVELS:
            out[(run, lvl_name)] = [gnn_ap(ROOT / w, lvl), base_ap(ROOT / b, "mlp", lvl),
                                    base_ap(ROOT / b, "size_rule", lvl)]
    return out


def plot(out_path: Path) -> None:
    data = collect()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True, facecolor=SURFACE)
    runs = list(RUNS)
    width = 0.26
    for ax, (lvl_name, _) in zip(axes, LEVELS):
        ax.set_facecolor(SURFACE)
        for mi, (model, color) in enumerate(MODELS):
            xs = [ri + (mi - 1) * (width + 0.02) for ri in range(len(runs))]
            ys = [data[(r, lvl_name)][mi][0] for r in runs]
            errs = [data[(r, lvl_name)][mi][1] for r in runs]
            has_err = any(e > 0 for e in errs)        # only the GNN has seeds; no zero-width caps
            ax.bar(xs, ys, width=width, color=color, label=model, edgecolor=SURFACE, linewidth=2, zorder=3,
                   yerr=errs if has_err else None, error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 2})
            for x, y, e in zip(xs, ys, errs):
                ax.text(x, y + e + 0.02, f"{y:.2f}", ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_title(lvl_name, fontsize=10, color=INK, loc="left")
        ax.set_xticks(range(len(runs)))
        ax.set_xticklabels(runs, fontsize=9, color=INK2)
        ax.set_ylim(0, 1.08)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(axis="both", colors=INK2, length=0)
    axes[0].set_ylabel("Test average precision", fontsize=9, color=INK2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=3, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor=SURFACE)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    targets = [Path(a) for a in sys.argv[1:]] or [ROOT / "reports" / "figures" / "corrected_results.png"]
    for t in targets:
        plot(t if t.is_absolute() else ROOT / t)
