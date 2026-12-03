#!/usr/bin/env python3
"""
Nodus - blinded human review of the agent benchmark (src/evaluation/review_sheet.py).

  make     a stratified random sample of 40 cases where at least one condition reached
           *improved* (seed 0); for each, the B3, S3 and F3 patches. Each item shows the original
           target and one patched target as "Version A" / "Version B" in random order, with the
           condition hidden; items are shuffled across cases. Writes
             reports/review/review_sheet.html       what the raters read
             reports/review/ratings_template.csv    one row per item, copied once per rater
             data/eval/review_key.json              item -> case, condition, which side is patched
                                                    (keep it away from the raters until both are done)
  analyze  reads two filled rating files and the key; reports mean ratings per condition, the
           Wilcoxon signed-rank test (S3 vs B3, F3 vs S3, paired on cases) and quadratic-weighted
           Cohen's kappa between the raters -> reports/review/review_results.{json,md}

Ratings (1-5): readability and design quality of each version, and "behaviour obviously the same"
for the pair. Because the order is blind, *design improvement* = design(patched) - design(original),
computed from the key; it is the rating the §5.6 decision rule uses.

Usage:
    python src/evaluation/review_sheet.py make
    python src/evaluation/review_sheet.py analyze reports/review/ratings_rater1.csv reports/review/ratings_rater2.csv
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import agent_cases as AC  # noqa: E402
from src.evaluation import agent_stats as S  # noqa: E402

SAMPLE = 40
SEED = 4242
REVIEWED = ("B3", "S3", "F3")
REVIEW_DIR = PROJECT_ROOT / "reports" / "review"
KEY_PATH = PROJECT_ROOT / "data" / "eval" / "review_key.json"
FIELDS = ("a_readability", "a_design", "b_readability", "b_design", "behaviour_same")


def _records(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _patch(resp: Dict[str, Any]) -> str | None:
    chosen = next((a for a in resp.get("attempts") or [] if a["number"] == resp.get("chosen_attempt")), None)
    return (chosen or {}).get("code")


def make(records_path: Path, cases_path: Path) -> Dict[str, Any]:
    cases = {c["id"]: c for c in AC.load_cases(cases_path)[0]}
    by_case: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for r in _records(records_path):
        if r["seed"] == 0:
            by_case[r["case_id"]][r["condition"]] = r
    eligible = sorted(cid for cid, conds in by_case.items()
                      if any(r["derived"]["improved"] for r in conds.values()) and all(c in conds for c in REVIEWED))
    rng = random.Random(SEED)
    strata: Dict[str, List[str]] = defaultdict(list)
    for cid in eligible:
        strata[f"{cases[cid]['set']}/{cases[cid]['size_bucket']}"].append(cid)
    for v in strata.values():
        rng.shuffle(v)
    picked: List[str] = []
    keys = sorted(strata)
    while len(picked) < min(SAMPLE, len(eligible)):          # round-robin over set x size strata
        for k in keys:
            if strata[k] and len(picked) < SAMPLE:
                picked.append(strata[k].pop())
    items, key = [], {}
    for cid in picked:
        case = cases[cid]
        src = (PROJECT_ROOT / case["project_root"] / case["file"]).read_text(encoding="utf-8").splitlines()
        original = "\n".join(src[case["start"] - 1:case["end"]])
        for cond in REVIEWED:
            patch = _patch(by_case[cid][cond]["response"])
            if not patch:
                continue
            items.append({"case": cid, "condition": cond, "original": original, "patched": patch,
                          "patched_side": rng.choice("AB")})
    rng.shuffle(items)
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    blocks = ["<!doctype html><meta charset='utf-8'><title>Nodus refactoring review</title>",
              "<style>body{font-family:system-ui;max-width:1400px;margin:auto}pre{background:#f6f8fa;padding:8px;"
              "overflow:auto;font-size:12px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}"
              "h2{border-top:2px solid #ccc;padding-top:12px}</style>",
              "<h1>Blinded refactoring review</h1><p>For each item rate, from 1 (poor) to 5 (excellent): the "
              "readability and the design quality of Version A and of Version B, and whether the two versions "
              "obviously behave the same (1 = clearly not, 5 = obviously the same). Fill in your copy of "
              "ratings_template.csv. Do not open data/eval/review_key.json before both raters are done.</p>"]
    for i, it in enumerate(items, 1):
        iid = f"item{i:03d}"
        a, b = (it["patched"], it["original"]) if it["patched_side"] == "A" else (it["original"], it["patched"])
        key[iid] = {"case": it["case"], "condition": it["condition"], "patched_side": it["patched_side"]}
        rows.append({"item": iid, **{f: "" for f in FIELDS}})
        blocks.append(f"<h2>{iid}</h2><div class='pair'><div><h3>Version A</h3><pre>{html.escape(a)}</pre></div>"
                      f"<div><h3>Version B</h3><pre>{html.escape(b)}</pre></div></div>")
    (REVIEW_DIR / "review_sheet.html").write_text("\n".join(blocks), encoding="utf-8")
    with open(REVIEW_DIR / "ratings_template.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["item", *FIELDS])
        w.writeheader()
        w.writerows(rows)
    KEY_PATH.parent.mkdir(parents=True, exist_ok=True)
    KEY_PATH.write_text(json.dumps({"seed": SEED, "cases": picked, "items": key}, indent=2), encoding="utf-8")
    return {"eligible_cases": len(eligible), "sampled_cases": len(picked), "items": len(items)}


def _ratings(path: Path) -> Dict[str, Dict[str, int]]:
    out = {}
    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            vals = {f: int(row[f]) for f in FIELDS if str(row.get(f, "")).strip()}
            if len(vals) == len(FIELDS):
                out[row["item"]] = vals
    return out


def unblind(r: Dict[str, int], side: str) -> Dict[str, int]:
    p, o = ("a", "b") if side == "A" else ("b", "a")
    return {"readability": r[f"{p}_readability"], "design": r[f"{p}_design"],
            "design_improvement": r[f"{p}_design"] - r[f"{o}_design"],
            "readability_improvement": r[f"{p}_readability"] - r[f"{o}_readability"],
            "behaviour_same": r["behaviour_same"]}


def analyze(rater_files: List[Path]) -> Dict[str, Any]:
    key = json.loads(KEY_PATH.read_text(encoding="utf-8"))["items"]
    raters = [_ratings(p) for p in rater_files]
    # per (case, condition): mean over raters of the unblinded scores
    per: Dict[tuple, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for r in raters:
        for iid, vals in r.items():
            k = key[iid]
            for dim, v in unblind(vals, k["patched_side"]).items():
                per[(k["case"], k["condition"])][dim].append(v)
    dims = ("readability", "design", "design_improvement", "readability_improvement", "behaviour_same")
    means = {c: {d: round(statistics.mean([statistics.mean(v[d]) for (cid, cc), v in per.items() if cc == c]), 2)
                 for d in dims} for c in REVIEWED if any(cc == c for _, cc in per)}
    tests = {}
    for a, b in (("S3", "B3"), ("F3", "S3")):
        ids = sorted({cid for cid, c in per if c == a} & {cid for cid, c in per if c == b})
        tests[f"{a} vs {b}"] = {d: {"n": len(ids), "p": S.wilcoxon([statistics.mean(per[(i, a)][d]) for i in ids],
                                                                   [statistics.mean(per[(i, b)][d]) for i in ids])}
                                for d in ("design_improvement", "readability", "behaviour_same")}
    kappa = {}
    if len(raters) == 2:
        common = sorted(set(raters[0]) & set(raters[1]))
        for f in FIELDS:
            kappa[f] = S.weighted_kappa([raters[0][i][f] for i in common], [raters[1][i][f] for i in common])
    out = {"raters": [str(p) for p in rater_files], "items_rated": [len(r) for r in raters], "means": means,
           "wilcoxon": tests, "weighted_kappa": kappa}
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    (REVIEW_DIR / "review_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    L = ["# Human review of the refactorings", "", "Generated by `src/evaluation/review_sheet.py analyze`. Ratings 1-5; "
         "design improvement = design(patched) - design(original).", "",
         "| Condition | Readability | Design | Design improvement | Behaviour obviously the same |", "|---|---|---|---|---|"]
    L += [f"| {c} | {m['readability']} | {m['design']} | {m['design_improvement']:+} | {m['behaviour_same']} |"
          for c, m in means.items()]
    L += ["", "| Wilcoxon (paired on cases) | n | Design improvement p | Readability p | Behaviour p |", "|---|---|---|---|---|"]
    for name, t in tests.items():
        L.append(f"| {name} | {t['design_improvement']['n']} | {t['design_improvement']['p']} | "
                 f"{t['readability']['p']} | {t['behaviour_same']['p']} |")
    if kappa:
        L += ["", "Quadratic-weighted Cohen's kappa between the raters: "
              + ", ".join(f"{f} {('-' if v is None else f'{v:.2f}')}" for f, v in kappa.items()) + "."]
    (REVIEW_DIR / "review_results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--records", default="reports/agent_benchmark.records.jsonl")
    m.add_argument("--cases", default=str(AC.CASES_PATH.relative_to(PROJECT_ROOT)))
    an = sub.add_parser("analyze")
    an.add_argument("ratings", nargs=2)
    a = ap.parse_args()
    if a.cmd == "make":
        print(json.dumps(make(PROJECT_ROOT / a.records, PROJECT_ROOT / a.cases), indent=2))
    else:
        print(json.dumps(analyze([Path(p) for p in a.ratings]), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
