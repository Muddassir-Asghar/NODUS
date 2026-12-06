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

Agents v2 (--design v2, instructions_agents_v2.md §5.3): the S-v2 and M-v2 patches, compared M-v2 vs
S-v2, written to reports/review_v2/ with its own key data/eval/review_key_v2.json (the Iteration 2
sheet and key are left alone). A repository-mode item shows every entity the patch may change (target
and call sites) before and after, each labelled with its file and entity.

Usage:
    python src/evaluation/review_sheet.py make
    python src/evaluation/review_sheet.py analyze reports/review/ratings_rater1.csv reports/review/ratings_rater2.csv
    python src/evaluation/review_sheet.py --design v2 make
    python src/evaluation/review_sheet.py --design v2 analyze reports/review_v2/ratings_rater1.csv reports/review_v2/ratings_rater2.csv
    python src/evaluation/review_sheet.py --design v2-cal1 make            # calibration round 1 (dev cases; v2-cal2 = round 2)
    python src/evaluation/review_sheet.py --design v2-cal1 compare rater1.csv rater2.csv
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
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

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


@dataclass(frozen=True)
class Profile:
    reviewed: Tuple[str, ...]
    tests: Tuple[Tuple[str, str], ...]          # (a, b): Wilcoxon a vs b, paired on cases
    review_dir: Path
    key_path: Path
    records: str = "reports/agent_benchmark.records.jsonl"     # make's defaults (relative to the project)
    cases: str = ""                                             # "" = the Iteration 2 cases
    sample: int = SAMPLE                                        # cases taken from the stratified order ...
    offset: int = 0                                             # ... starting here (calibration rounds)
    guide: bool = False                                         # print the scoring guide on the sheet
    exclude_keys: Tuple[Path, ...] = ()                         # cases already shown in these reviews


_CAL_EXCLUDE = (KEY_PATH,)          # calibration items are new to both raters: not the Iteration 2 items
_CAL = dict(tests=(), records="reports/agent_benchmark_dev_v2_a40.records.jsonl", cases="data/eval/agent_cases.json",
            guide=True, exclude_keys=_CAL_EXCLUDE)
PROFILES = {
    "v1": Profile(REVIEWED, (("S3", "B3"), ("F3", "S3")), REVIEW_DIR, KEY_PATH),
    "v2": Profile(("S-v2", "M-v2"), (("M-v2", "S-v2"),), PROJECT_ROOT / "reports" / "review_v2",
                  PROJECT_ROOT / "data" / "eval" / "review_key_v2.json",
                  records="reports/agent_benchmark_v2.records.jsonl", cases="data/eval/agent_cases_v2.json",
                  guide=True),
    # calibration before the v2 review (instructions_agents_v2.md D4): dev cases only, never test cases;
    # two disjoint rounds: the 7 dev cases not in the Iteration 2 review that have a patch under both
    # conditions and are improved under one (A40 dev run), split 4 + 3; the ratings are never results
    "v2-cal1": Profile(("S-v2", "M-v2-same"), review_dir=PROJECT_ROOT / "reports" / "review_v2_calibration" / "round1",
                       key_path=PROJECT_ROOT / "data" / "eval" / "review_key_v2_cal1.json", sample=4, offset=0, **_CAL),
    "v2-cal2": Profile(("S-v2", "M-v2-same"), review_dir=PROJECT_ROOT / "reports" / "review_v2_calibration" / "round2",
                       key_path=PROJECT_ROOT / "data" / "eval" / "review_key_v2_cal2.json", sample=3, offset=4, **_CAL),
}

# Scoring guide (instructions_agents_v2.md D4). Every score has a meaning, so that two raters who see
# the same code give the same number. Each version is scored on its own against these anchors.
GUIDE: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = (
    ("Readability", "How easily a maintainer who has never seen this code understands what it does.", (
        "1: very hard to follow. I had to trace it line by line and still am not sure what it does.",
        "2: hard. Deep nesting, misleading or meaningless names, or logic scattered over helpers that I "
        "have to jump between.",
        "3: understandable with effort. Some long blocks, a few unclear names, or one confusing step.",
        "4: clear. Good names and an obvious flow; one small thing could be clearer.",
        "5: very clear. I understood it on the first read; nothing to improve.")),
    ("Design", "How well the code is structured: one job per function or class, little duplication, "
               "sensible parameters, data used where it lives.", (
        "1: badly structured. Several serious smells: a very long method doing many jobs, many "
        "parameters, duplication, or a class reaching into another class's data.",
        "2: poor. Two or more clear smells, or a split that only moves code around: helpers that are "
        "called once and pass the same long list of parameters through.",
        "3: acceptable. One clear smell remains (e.g. a long method, a long parameter list or feature "
        "envy), the rest is fine.",
        "4: good. Responsibilities are clear; at most a minor issue.",
        "5: very good. Each part has one clear job, no duplication, parameters grouped sensibly; I would "
        "not change the structure.")),
    ("Behaviour obviously the same (one score for the pair)", "Judged by reading only; you do not run "
     "anything.", (
        "1: clearly different. I can name an input for which the two versions give a different result, "
        "error or side effect.",
        "2: probably different. Something changed that can change behaviour, e.g. a default value, the "
        "order of side effects, an exception type, a condition, or what is returned on an edge case.",
        "3: cannot tell without running it. The change is too large or too indirect to check by reading.",
        "4: the same as far as I checked. One spot I did not fully verify.",
        "5: certainly the same. A pure restructuring: every path does the same thing in both versions.")),
)
GUIDE_RULES = (
    "Score each version on its own against the anchors above, not relative to the other version. Two "
    "versions get the same score only when they really match the same anchor.",
    "Use the whole scale. A 1 or a 5 is fine when the anchor fits.",
    "More helpers or more lines do not by themselves mean a better design; neither does less code.",
    "Do not try to guess which version is the original or which method produced a change.",
    "Behaviour: 5 means you are sure. If you are not sure, it is 4 or lower.",
)


def guide_markdown() -> str:
    L = ["# Scoring guide for the human review", ""]
    for name, what, anchors in GUIDE:
        L += [f"## {name}", "", what, ""] + [f"* {a}" for a in anchors] + [""]
    L += ["## Rules", ""] + [f"* {r}" for r in GUIDE_RULES]
    return "\n".join(L) + "\n"


def _guide_html() -> str:
    parts = ["<details open><summary><b>Scoring guide</b> (read before rating; it is the same for every item)"
             "</summary>"]
    for name, what, anchors in GUIDE:
        parts.append(f"<h3>{html.escape(name)}</h3><p>{html.escape(what)}</p><ul>"
                     + "".join(f"<li>{html.escape(a)}</li>" for a in anchors) + "</ul>")
    parts.append("<h3>Rules</h3><ul>" + "".join(f"<li>{html.escape(r)}</li>" for r in GUIDE_RULES) + "</ul>")
    return "".join(parts) + "</details>"


def _labelled(file: str, entity: str, code: str) -> str:
    return f"# file: {file}\n# entity: {entity}\n{code.strip(chr(10))}"


def _original(case: Dict[str, Any]) -> str:
    """The code a patch replaces: the target, and in repository mode also every call-site entity."""
    src = (PROJECT_ROOT / case["project_root"] / case["file"]).read_text(encoding="utf-8").splitlines()
    target = "\n".join(src[case["start"] - 1:case["end"]])
    if case.get("mode") != "repository":
        return target
    parts = [_labelled(case["file"], case["target"], target)]
    parts += [_labelled(cs["file"], cs["entity"], cs["source"]) for cs in case["call_sites"]]
    return "\n\n".join(parts)


def _patched(case: Dict[str, Any], patch: str) -> str:
    """Repository mode: the chosen attempt's code is already labelled blocks; strip the fences."""
    if case.get("mode") != "repository":
        return patch
    return patch.replace("```python\n", "").replace("\n```", "").strip()


def _records(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _patch(resp: Dict[str, Any]) -> str | None:
    chosen = next((a for a in resp.get("attempts") or [] if a["number"] == resp.get("chosen_attempt")), None)
    return (chosen or {}).get("code")


def make(records_path: Path, cases_path: Path, profile: Profile = PROFILES["v1"]) -> Dict[str, Any]:
    reviewed, review_dir, key_path = profile.reviewed, profile.review_dir, profile.key_path
    cases = {c["id"]: c for c in AC.load_cases(cases_path)[0]}
    by_case: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for r in _records(records_path):
        if r["seed"] == 0:
            by_case[r["case_id"]][r["condition"]] = r
    shown = set()
    for kp in profile.exclude_keys:
        if kp.exists():
            shown |= set(json.loads(kp.read_text(encoding="utf-8"))["cases"])
    eligible = sorted(cid for cid, conds in by_case.items()
                      if any(r["derived"]["improved"] for r in conds.values()) and all(c in conds for c in reviewed)
                      and cid not in shown)
    rng = random.Random(SEED)
    strata: Dict[str, List[str]] = defaultdict(list)
    for cid in eligible:
        strata[f"{cases[cid]['set']}/{cases[cid]['size_bucket']}"].append(cid)
    for v in strata.values():
        rng.shuffle(v)
    order: List[str] = []
    keys = sorted(strata)
    while len(order) < len(eligible):                        # round-robin over set x size strata
        for k in keys:
            if strata[k]:
                order.append(strata[k].pop())
    # a prefix of the full order: the same cases as capping the round-robin at `sample` (Iteration 2's sheet)
    picked = order[profile.offset:profile.offset + profile.sample]
    items, key = [], {}
    for cid in picked:
        case = cases[cid]
        original = _original(case)
        for cond in reviewed:
            patch = _patch(by_case[cid][cond]["response"])
            if not patch:
                continue
            items.append({"case": cid, "condition": cond, "original": original, "patched": _patched(case, patch),
                          "patched_side": rng.choice("AB")})
    rng.shuffle(items)
    review_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    blocks = ["<!doctype html><meta charset='utf-8'><title>Nodus refactoring review</title>",
              "<style>body{font-family:system-ui;max-width:1400px;margin:auto}pre{background:#f6f8fa;padding:8px;"
              "overflow:auto;font-size:12px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}"
              "h2{border-top:2px solid #ccc;padding-top:12px}</style>",
              "<h1>Blinded refactoring review</h1><p>For each item rate, from 1 (poor) to 5 (excellent): the "
              "readability and the design quality of Version A and of Version B, and whether the two versions "
              "obviously behave the same (1 = clearly not, 5 = obviously the same). Fill in your copy of "
              f"ratings_template.csv. Do not open data/eval/{key_path.name} before both raters are done.</p>"]
    if profile.guide:
        blocks.append(_guide_html())
        (review_dir / "scoring_guide.md").write_text(guide_markdown(), encoding="utf-8")
    for i, it in enumerate(items, 1):
        iid = f"item{i:03d}"
        a, b = (it["patched"], it["original"]) if it["patched_side"] == "A" else (it["original"], it["patched"])
        key[iid] = {"case": it["case"], "condition": it["condition"], "patched_side": it["patched_side"]}
        rows.append({"item": iid, **{f: "" for f in FIELDS}})
        blocks.append(f"<h2>{iid}</h2><div class='pair'><div><h3>Version A</h3><pre>{html.escape(a)}</pre></div>"
                      f"<div><h3>Version B</h3><pre>{html.escape(b)}</pre></div></div>")
    (review_dir / "review_sheet.html").write_text("\n".join(blocks), encoding="utf-8")
    with open(review_dir / "ratings_template.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["item", *FIELDS])
        w.writeheader()
        w.writerows(rows)
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_text(json.dumps({"seed": SEED, "cases": picked, "items": key}, indent=2), encoding="utf-8")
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


def analyze(rater_files: List[Path], profile: Profile = PROFILES["v1"]) -> Dict[str, Any]:
    reviewed, review_dir = profile.reviewed, profile.review_dir
    key = json.loads(profile.key_path.read_text(encoding="utf-8"))["items"]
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
                 for d in dims} for c in reviewed if any(cc == c for _, cc in per)}
    tests = {}
    for a, b in profile.tests:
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
    review_dir.mkdir(parents=True, exist_ok=True)
    (review_dir / "review_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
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
    (review_dir / "review_results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return out


def compare(rater_files: List[Path], profile: Profile) -> Dict[str, Any]:
    """Calibration: where the two raters disagree, without unblinding (the key is not read), so the
    raters can discuss each item against the scoring guide and still not learn which side is which."""
    r1, r2 = (_ratings(p) for p in rater_files)
    common = sorted(set(r1) & set(r2))
    def dist(r, f):
        return [sum(1 for i in common if r[i][f] == s) for s in range(1, 6)]
    fields = {}
    for f in FIELDS:
        a, b = [r1[i][f] for i in common], [r2[i][f] for i in common]
        fields[f] = {"exact_agreement": round(sum(x == y for x, y in zip(a, b)) / len(common), 2) if common else None,
                     "mean_abs_diff": round(statistics.mean(abs(x - y) for x, y in zip(a, b)), 2) if common else None,
                     "weighted_kappa": S.weighted_kappa(a, b) if common else None,
                     "distribution_1_to_5": [dist(r1, f), dist(r2, f)]}
    same_ab = [sum(1 for i in common if r[i]["a_design"] == r[i]["b_design"]
                   and r[i]["a_readability"] == r[i]["b_readability"]) for r in (r1, r2)]
    discuss = [{"item": i, "fields": {f: [r1[i][f], r2[i][f]] for f in FIELDS if abs(r1[i][f] - r2[i][f]) >= 2}}
               for i in common]
    discuss = [d for d in discuss if d["fields"]]
    out = {"raters": [str(p) for p in rater_files], "items": len(common), "fields": fields,
           "versions_rated_identically": same_ab, "discuss": discuss}
    profile.review_dir.mkdir(parents=True, exist_ok=True)
    (profile.review_dir / "compare.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    n1, n2 = (Path(p).stem for p in rater_files)
    L = ["# Calibration: where the raters differ", "",
         f"Generated by `src/evaluation/review_sheet.py compare` from {n1} and {n2}; {len(common)} items rated by "
         "both. The key is not read: nothing here tells which version is the original.", "",
         "| Field | Exact agreement | Mean difference | Weighted kappa | Scores 1-5 " + n1 + " | Scores 1-5 " + n2 + " |",
         "|---|---|---|---|---|---|"]
    for f, v in fields.items():
        k = "-" if v["weighted_kappa"] is None else f"{v['weighted_kappa']:.2f}"
        L.append(f"| {f} | {v['exact_agreement']} | {v['mean_abs_diff']} | {k} | "
                 f"{v['distribution_1_to_5'][0]} | {v['distribution_1_to_5'][1]} |")
    L += ["", f"Items where both versions got the same readability and design: {n1} {same_ab[0]}, {n2} {same_ab[1]}.",
          "", "## Items to discuss (a difference of 2 or more)", ""]
    L += [f"* {d['item']}: " + ", ".join(f"{f} {a} vs {b}" for f, (a, b) in d["fields"].items()) for d in discuss]
    if not discuss:
        L.append("None.")
    L += ["", "For each item: both raters say which anchor of the scoring guide they used and why, agree which "
          "anchor fits, and note any rule this adds. The calibration ratings themselves are not changed and are "
          "not used in any result."]
    (profile.review_dir / "compare.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--design", choices=sorted(PROFILES), default="v1")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--records", help="default: the design's records (v1 reports/agent_benchmark.records.jsonl, "
                                     "v2 reports/agent_benchmark_v2.records.jsonl, calibration: the A40 dev run)")
    m.add_argument("--cases", help="default: the design's cases (v1 and calibration: the Iteration 2 / dev cases, "
                                   "v2 data/eval/agent_cases_v2.json)")
    an = sub.add_parser("analyze")
    an.add_argument("ratings", nargs=2)
    cp = sub.add_parser("compare", help="calibration: list the disagreements between two raters (no unblinding)")
    cp.add_argument("ratings", nargs=2)
    a = ap.parse_args()
    profile = PROFILES[a.design]
    if a.cmd == "make":
        a.records = a.records or profile.records
        a.cases = a.cases or profile.cases or str(AC.CASES_PATH.relative_to(PROJECT_ROOT))
        if a.design == "v1" and a.records.endswith("_v2.records.jsonl"):
            ap.error("v2 records need --design v2 (its own sheet and key)")
        print(json.dumps(make(PROJECT_ROOT / a.records, PROJECT_ROOT / a.cases, profile), indent=2))
    elif a.cmd == "compare":
        print(json.dumps(compare([Path(p) for p in a.ratings], profile), indent=2))
    else:
        if a.design.startswith("v2-cal"):
            ap.error("calibration ratings are not analysed as results; use compare")
        print(json.dumps(analyze([Path(p) for p in a.ratings], profile), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
