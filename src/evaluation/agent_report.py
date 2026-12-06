"""
Nodus - metrics and report of the agent ablation (src/evaluation/agent_report.py).

Pure functions over benchmark records (agent_benchmark.py writes them), so the report can be
regenerated from the JSON alone and the tests need no model:

  derive(response)      per-run metrics (§5.4), including the x1 variant read from attempt 1
  choose_sn_n(records)  N of the equal-compute control from the F3 and S1 token medians
  summarize(records)    per condition x set (R, C, E, pooled), comparisons 1-7 (§5.5), run-to-run
                        variation, power
  render_md / render_csv
"""

from __future__ import annotations

import csv
import io
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from src.evaluation import agent_stats as S

CONDITIONS = ("B3", "S3", "A3", "D3", "F3")
X1 = {"B3": "B1", "S3": "S1", "A3": "A1", "D3": "D1", "F3": "F1"}
ALL_CONDITIONS = CONDITIONS + ("SN",)
ORDERED = ("B1", "B3", "S1", "S3", "A1", "A3", "D1", "D3", "F1", "F3", "SN")
COMPARISONS = [
    (1, "does the graph summary help", "S3", "B3"),
    (2, "does the plan help", "A3", "S3"),
    (3, "does the debate help", "D3", "A3"),
    (4, "does the patch review help", "F3", "D3"),
    (5, "does the repair loop help", "S3", "S1"),
    (6, "does the full scope pipeline beat the current single agent", "F3", "S3"),
    (7, "do the agents beat the same compute spent on independent samples", "F3", "SN"),
]


@dataclass(frozen=True)
class Comp:
    id: int
    question: str
    a: str
    b: str
    set: Optional[str] = None      # restrict to one set (in the pooled family)
    primary: bool = False          # the single pre-registered primary test: not Holm-corrected


@dataclass(frozen=True)
class Design:
    """A benchmark design: its conditions, x1 variants, equal-compute control, comparisons and the
    pair the /refactor-smell decision is about. V1 is Iteration 2 (instructions_iteration_2.md §5);
    V2 is the pre-registered agents-v2 design (instructions_agents_v2.md §5)."""
    name: str
    conditions: Tuple[str, ...]
    x1: Dict[str, str]
    sn: Optional[str]              # equal-compute control
    sn_full: str                   # its token budget comes from this condition ...
    sn_single: str                 # ... in units of this condition's attempt 1
    ordered: Tuple[str, ...]
    comparisons: Tuple[Comp, ...]
    repeat: Tuple[str, ...]        # run-to-run conditions
    single: str                    # the decision compares agents ...
    agents: str                    # ... with single
    title: str

    @property
    def all_conditions(self) -> Tuple[str, ...]:
        return self.conditions + ((self.sn,) if self.sn else ())


V1 = Design("v1", CONDITIONS, X1, "SN", "F3", "S3", ORDERED, tuple(Comp(*c) for c in COMPARISONS), ("S3", "F3"),
            "S3", "F3", "Agent ablation benchmark")
V2 = Design(
    "v2", ("S-v2", "M-v2", "M-v2-same", "M-v2-K1", "M-v2-nodiag"), {"S-v2": "S-v2 x1"}, "SN-v2", "M-v2", "S-v2",
    ("S-v2 x1", "S-v2", "SN-v2", "M-v2", "M-v2-same", "M-v2-K1", "M-v2-nodiag"),
    (Comp(1, "do the v2 agents beat the v2 single agent (primary)", "M-v2", "S-v2", primary=True),
     Comp(2, "do the agents beat the same compute spent on independent samples", "M-v2", "SN-v2"),
     Comp(3, "does a different Evaluator model help", "M-v2", "M-v2-same"),
     Comp(4, "do alternative plans help", "M-v2", "M-v2-K1"),
     Comp(5, "does the Evaluator's diagnosis help", "M-v2", "M-v2-nodiag"),
     Comp(6, "agents vs single agent, entity set", "M-v2", "S-v2", set="entity"),
     Comp(7, "agents vs single agent, repository set", "M-v2", "S-v2", set="repository")),
    ("S-v2", "M-v2"), "S-v2", "M-v2", "Agents v2 benchmark")
DESIGNS = {"v1": V1, "v2": V2}


def design_of(manifest: Optional[Dict[str, Any]]) -> Design:
    return DESIGNS[(manifest or {}).get("design") or "v1"]
BINARY = ("improved", "verified", "safe", "produced_code", "syntax_ok", "changed", "interface_preserved",
          "fully_resolved", "partly_resolved", "any_introduced")


def _level(v: Optional[Dict[str, Any]]) -> int:
    if not v:
        return -1
    if v.get("improved"):
        return 4
    if v.get("verified"):
        return 3
    if v.get("safe"):
        return 2
    if v.get("syntax_ok") and v.get("changed") and v.get("interface_preserved") and not v.get("target_missing") \
            and not v.get("external_breaks"):
        return 1
    return 0


def _usage(resp: Dict[str, Any]) -> List[Dict[str, Any]]:
    return list(resp.get("planning_usage") or []) + [u for a in resp.get("attempts") or [] for u in a.get("usage") or []]


def derive(resp: Dict[str, Any]) -> Dict[str, Any]:
    """Per-run metrics of one RefactoringResponse (as a dict)."""
    atts = resp.get("attempts") or []
    first = atts[0] if atts else None
    v1 = (first or {}).get("verification")
    chosen = next((a for a in atts if a["number"] == resp.get("chosen_attempt")), None)
    vc = (chosen or {}).get("verification") or {}
    status = resp.get("status")
    n_target = len(resp.get("target_smells") or [])
    resolved = len(vc.get("target_smells_resolved") or [])
    usage = _usage(resp)
    cached = [u.get("cached_prompt_tokens") for u in usage]
    by_role: Dict[str, int] = defaultdict(int)
    by_step: Dict[str, int] = defaultdict(int)
    for u in usage:
        by_role[u["role"]] += u["prompt_tokens"] + u["completion_tokens"]
        by_step[u["step"]] += u["prompt_tokens"] + u["completion_tokens"]
    reviews = [a["verification"]["patch_review"] for a in atts
               if a.get("verification") and a["verification"].get("patch_review") is not None]
    debate = resp.get("debate") or []
    ctx = resp.get("context") or {}
    w1 = (first or {}).get("usage") or []
    return {
        "status": status,
        "improved": status == "improved",
        "verified": status in ("improved", "verified"),
        "safe": status in ("improved", "verified", "safe"),
        "improved_x1": bool(v1 and v1.get("improved")),
        "verified_x1": bool(v1 and v1.get("verified")),
        "safe_x1": bool(v1 and v1.get("safe")),
        "improved_attempt": next((a["number"] for a in atts if (a.get("verification") or {}).get("improved")), None),
        "attempts": len(atts),
        "produced_code": any(a.get("code") for a in atts),
        "syntax_ok": bool(vc.get("syntax_ok")),
        "changed": bool(vc.get("changed")),
        "interface_preserved": bool(vc.get("interface_preserved")),
        "external_callers": int(vc.get("external_callers") or 0),
        "external_resolved": int(vc.get("external_resolved") or 0),
        "external_breaks_caught": sum(1 for a in atts if (a.get("verification") or {}).get("external_breaks")),
        "target_smells": n_target,
        "target_resolved": resolved,
        "fully_resolved": n_target > 0 and resolved == n_target and bool(vc),
        "partly_resolved": 0 < resolved < n_target,
        "introduced": len(vc.get("smells_introduced") or []),
        "any_introduced": bool(vc.get("smells_introduced")),
        "loc_ratio": (vc["loc_after"] / vc["loc_before"]) if vc.get("loc_before") else None,
        "helpers_added": int(vc.get("helpers_added") or 0),
        "behaviour_status": vc.get("behaviour_status") or "no_code",
        "debate_rounds": len(debate),
        "approved_round1": bool(debate and debate[0]["critique"]["approve"]),
        "plan_changed": bool(debate) and resp.get("plan") != debate[0]["plan"],
        "reviews": len(reviews),
        "review_rejections": sum(1 for r in reviews if not r.get("approve")),
        "prompt_tokens": sum(u["prompt_tokens"] for u in usage),
        "completion_tokens": sum(u["completion_tokens"] for u in usage),
        "total_tokens": sum(u["prompt_tokens"] + u["completion_tokens"] for u in usage),
        "x1_tokens": sum(u["prompt_tokens"] + u["completion_tokens"] for u in w1)
        + sum(u["prompt_tokens"] + u["completion_tokens"] for u in resp.get("planning_usage") or []),
        "cached_prompt_tokens": None if (not cached or any(c is None for c in cached)) else sum(cached),
        "tokens_by_role": dict(by_role),
        "tokens_by_step": dict(by_step),
        "repo_level_tokens": ctx.get("repo_level_tokens", 0),
        "file_level_tokens": ctx.get("file_level_tokens", 0),
        "entity_level_tokens": ctx.get("entity_level_tokens", 0),
        "llm_ms": round(sum(u.get("latency_ms") or 0 for u in usage), 1),
        "sandbox_ms": round(sum(((a.get("verification") or {}).get("behaviour") or {}).get("duration_ms") or 0
                                for a in atts), 1),
        "total_ms": resp.get("total_latency_ms"),
    }


def sn_key(i: int, resp: Dict[str, Any]) -> Tuple:
    """Selection among SN samples: first improved, else the §4.6 order (level, fewest introduced,
    most target smells resolved), earliest sample on ties."""
    chosen = next((a for a in resp.get("attempts") or [] if a["number"] == resp.get("chosen_attempt")), None)
    v = (chosen or {}).get("verification")
    return (_level(v), -len((v or {}).get("smells_introduced") or []), len((v or {}).get("target_smells_resolved") or []),
            -i)


def choose_sn_sample(samples: Sequence[Dict[str, Any]]) -> int:
    for i, r in enumerate(samples):
        if r.get("status") == "improved":
            return i
    return max(range(len(samples)), key=lambda i: sn_key(i, samples[i])) if samples else 0


def choose_sn_n(records: Iterable[Dict[str, Any]], seed: int = 0, cap: int = 20, design: Design = V1) -> Optional[int]:
    """Smallest N whose median total tokens per case (N independent single-attempt samples) reach the
    full condition's median (v1: F3 and S1 = S3's attempt 1; v2: M-v2 and S-v2's attempt 1)."""
    f3, s1 = [], []
    for r in records:
        if r.get("seed") != seed:
            continue
        if r["condition"] == design.sn_full:
            f3.append(r["derived"]["total_tokens"])
        elif r["condition"] == design.sn_single:
            s1.append(r["derived"]["x1_tokens"])
    if not f3 or not s1:
        return None
    m_f3, m_s1 = statistics.median(f3), statistics.median(s1)
    if m_s1 <= 0:
        return None
    return max(1, min(cap, math.ceil(m_f3 / m_s1)))


# ------------------------------------------------------------------------------------------
# aggregation
# ------------------------------------------------------------------------------------------
def _rows(records: Iterable[Dict[str, Any]], seed: int = 0,
          buckets: Optional[Dict[str, str]] = None, design: Design = V1) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """{condition (incl. x1 variants): {case_id: derived}} at one seed (``buckets``: case id -> size bucket)."""
    out: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for r in records:
        if r.get("seed") != seed:
            continue
        d = dict(r["derived"])
        d["set"] = r.get("set")
        d["size_bucket"] = (buckets or {}).get(r["case_id"]) or r.get("size_bucket")
        out[r["condition"]][r["case_id"]] = d
        if r["condition"] in design.x1:
            x = dict(d)
            x.update(improved=d["improved_x1"], verified=d["verified_x1"], safe=d["safe_x1"],
                     total_tokens=d["x1_tokens"])
            out[design.x1[r["condition"]]][r["case_id"]] = x
    return out


BUCKETS = ("<60", "60-200", ">200")


def _mean_dict(ds: List[Dict[str, float]]) -> Dict[str, float]:
    """Per-key mean over cases (a key missing from a case counts as 0)."""
    keys = sorted({k for d in ds for k in d})
    return {k: round(sum(d.get(k, 0) for d in ds) / len(ds), 1) for k in keys} if ds else {}


def _median(xs: List[float]) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 1) if xs else None


def condition_table(rows: Dict[str, Dict[str, Dict[str, Any]]], set_name: Optional[str] = None,
                    design: Design = V1) -> Dict[str, Dict[str, Any]]:
    table = {}
    for cond in design.ordered:
        ds = [d for d in rows.get(cond, {}).values() if set_name is None or d.get("set") == set_name]
        if not ds:
            continue
        n = len(ds)
        t = {"n": n}
        for k in BINARY:
            t[k] = round(sum(bool(d.get(k)) for d in ds) / n, 3)
        if cond in design.x1.values():
            table[cond] = {k: t[k] for k in ("n", "improved", "verified", "safe")} | \
                          {"median_total_tokens": _median([d["total_tokens"] for d in ds])}
            continue
        prompt = sum(d["prompt_tokens"] for d in ds)
        cached_known = [d for d in ds if d.get("cached_prompt_tokens") is not None]
        t.update(
            behaviour={s: sum(d["behaviour_status"] == s for d in ds) for s in sorted({d["behaviour_status"] for d in ds})},
            improved_first_attempt=round(sum(d.get("improved_attempt") == 1 for d in ds) / n, 3),
            verified_first_attempt=round(sum(bool(d.get("verified_x1")) for d in ds) / n, 3),
            mean_tokens_by_role=_mean_dict([d.get("tokens_by_role") or {} for d in ds]),
            mean_tokens_by_step=_mean_dict([d.get("tokens_by_step") or {} for d in ds]),
            median_tokens_by_bucket={b: _median([d["total_tokens"] for d in ds if d.get("size_bucket") == b])
                                     for b in BUCKETS if any(d.get("size_bucket") == b for d in ds)},
            mean_attempts=round(sum(d["attempts"] for d in ds) / n, 2),
            median_loc_ratio=_median([d["loc_ratio"] for d in ds]),
            mean_helpers_added=round(sum(d["helpers_added"] for d in ds) / n, 2),
            external_callers=sum(d["external_callers"] for d in ds),
            external_resolved=sum(d["external_resolved"] for d in ds),
            external_breaks_caught=sum(d["external_breaks_caught"] for d in ds),
            median_total_tokens=_median([d["total_tokens"] for d in ds]),
            median_prompt_tokens=_median([d["prompt_tokens"] for d in ds]),
            median_completion_tokens=_median([d["completion_tokens"] for d in ds]),
            prefix_cache_hit_rate=(round(sum(d["cached_prompt_tokens"] for d in cached_known)
                                         / max(1, sum(d["prompt_tokens"] for d in cached_known)), 3)
                                   if cached_known else None),
            prompt_tokens_total=prompt,
            median_total_s=_median([(d["total_ms"] or 0) / 1000 for d in ds]),
            median_llm_s=_median([d["llm_ms"] / 1000 for d in ds]),
            median_sandbox_s=_median([d["sandbox_ms"] / 1000 for d in ds]),
            # LLM + sandbox time of the run's own steps: a cached completion keeps the latency it was
            # measured with, so this is not shortened when a condition reuses another's identical call
            median_compute_s=_median([(d["llm_ms"] + d["sandbox_ms"]) / 1000 for d in ds]),
            mean_repo_level_tokens=round(sum(d["repo_level_tokens"] for d in ds) / n, 1),
            mean_entity_level_tokens=round(sum(d["entity_level_tokens"] for d in ds) / n, 1),
            debate_rounds=round(sum(d["debate_rounds"] for d in ds) / n, 2),
            plan_changed_by_critique=round(sum(d["plan_changed"] for d in ds) / n, 3),
            approved_round1=round(sum(d["approved_round1"] for d in ds) / n, 3),
            review_rejection_rate=(round(sum(d["review_rejections"] for d in ds) / sum(d["reviews"] for d in ds), 3)
                                   if any(d["reviews"] for d in ds) else None),
        )
        table[cond] = t
    return table


def comparisons(rows: Dict[str, Dict[str, Dict[str, Any]]], set_name: Optional[str] = None,
                design: Design = V1) -> List[Dict[str, Any]]:
    """The design's comparisons on the improved outcome. The primary test (if any) is its own family
    (no correction); the others are Holm-corrected together. Set-restricted comparisons belong to the
    pooled family only."""
    primary, secondary = [], []
    for c in design.comparisons:
        if c.set is not None and set_name is not None:
            continue
        only = c.set or set_name
        ra, rb = rows.get(c.a, {}), rows.get(c.b, {})
        ids = sorted(k for k in ra if k in rb and (only is None or ra[k].get("set") == only))
        if not ids:
            continue
        cmp = S.compare(c.id, c.question, c.a, [ra[k]["improved"] for k in ids], c.b, [rb[k]["improved"] for k in ids])
        (primary if c.primary and set_name is None else secondary).append(cmp)
    out = S.finalize(primary) + S.finalize(secondary)
    return [x.as_dict() for x in sorted(out, key=lambda x: x.id)]


def run_to_run(records: Iterable[Dict[str, Any]], conditions: Sequence[str] = ("S3", "F3")) -> Dict[str, Any]:
    out = {}
    by: Dict[Tuple[str, str], Dict[int, bool]] = defaultdict(dict)
    for r in records:
        if r["condition"] in conditions:
            by[(r["condition"], r["case_id"])][r["seed"]] = r["derived"]["improved"]
    for cond in conditions:
        full = [v for (c, _), v in by.items() if c == cond and len(v) >= 3]
        if full:
            flips = sum(len(set(v.values())) > 1 for v in full)
            out[cond] = {"cases": len(full), "flipped": flips, "flip_rate": round(flips / len(full), 3)}
    return out


LATENCY_CAP = 2.5          # §5.6 criterion 3: median latency of F3 at most 2.5x that of S3
ALPHA = 0.05


def decision(summary: Dict[str, Any], review: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The §5.6 rule for the /refactor-smell default, from the pooled seed-0 results (and the human
    review, when its results exist). Switch single -> agents only if all three criteria hold."""
    comps = {c["id"]: c for c in summary["pooled"]["comparisons"]}
    conds = summary["pooled"]["conditions"]
    c6, c7 = comps.get(6), comps.get(7)
    crit1 = None if c6 is None else bool(c6["p_holm"] < ALPHA and c6["diff"] > 0)
    s3, f3 = (conds.get("S3") or {}).get("median_compute_s"), (conds.get("F3") or {}).get("median_compute_s")
    ratio = round(f3 / s3, 2) if s3 and f3 is not None else None
    crit3 = None if ratio is None else ratio <= LATENCY_CAP
    crit2, review_note = None, "pending: the human review has not been analysed yet"
    if review:
        t = ((review.get("wilcoxon") or {}).get("F3 vs S3") or {}).get("design_improvement") or {}
        m = review.get("means") or {}
        mf, ms = (m.get("F3") or {}).get("design_improvement"), (m.get("S3") or {}).get("design_improvement")
        if t.get("n") and mf is not None and ms is not None:
            against = t.get("p") is not None and t["p"] < ALPHA and mf < ms
            crit2 = not against
            review_note = f"F3 {mf:+} vs S3 {ms:+} design improvement, Wilcoxon p = {t.get('p')} (n = {t['n']})"
    crits = [crit1, crit2, crit3]
    if any(c is False for c in crits):
        verdict = "keep single as the default (agents stays available)"
    elif all(c is True for c in crits):
        verdict = "switch the default to agents"
    else:
        verdict = "pending"
    agents_claim = None if c7 is None else bool(c7["p_holm"] < ALPHA and c7["diff"] > 0)
    return {"criterion_1_f3_beats_s3": crit1,
            "criterion_1_detail": None if c6 is None else
            f"F3 {c6['rate_a']:.3f} vs S3 {c6['rate_b']:.3f}, diff {c6['diff']:+.3f}, Holm p = {c6['p_holm']:.3g}",
            "criterion_2_design_not_lower": crit2, "criterion_2_detail": review_note,
            "criterion_3_latency_ratio": ratio, "criterion_3_ok": crit3,
            "verdict": verdict,
            "thesis_may_say_agents_help": agents_claim,
            "thesis_wording": (None if agents_claim is None else
                               "the agents help (F3 beats the equal-compute control SN)" if agents_claim else
                               "not shown that the agents beat the same compute spent on independent samples")}


def decision_v2(summary: Dict[str, Any], review: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """instructions_agents_v2.md §5.4: agents become the default only if (1) the primary test
    M-v2 vs S-v2 is significant in M-v2's favour, (2) M-v2 beats the equal-compute control SN-v2
    (point estimate > 0), (3) M-v2's human design rating is not lower than S-v2's and (4) its median
    compute time is at most 2.5x S-v2's."""
    comps = {c["id"]: c for c in summary["pooled"]["comparisons"]}
    conds = summary["pooled"]["conditions"]
    c1, c2 = comps.get(1), comps.get(2)
    crit1 = None if c1 is None else bool(c1["p"] < ALPHA and c1["diff"] > 0)
    crit2 = None if c2 is None else bool(c2["diff"] > 0)
    s, m = (conds.get("S-v2") or {}).get("median_compute_s"), (conds.get("M-v2") or {}).get("median_compute_s")
    ratio = round(m / s, 2) if s and m is not None else None
    crit4 = None if ratio is None else ratio <= LATENCY_CAP
    crit3, review_note = None, "pending: the human review has not been analysed yet"
    if review:
        t = ((review.get("wilcoxon") or {}).get("M-v2 vs S-v2") or {}).get("design_improvement") or {}
        mm = review.get("means") or {}
        ma, ms = (mm.get("M-v2") or {}).get("design_improvement"), (mm.get("S-v2") or {}).get("design_improvement")
        if t.get("n") and ma is not None and ms is not None:
            crit3 = not (t.get("p") is not None and t["p"] < ALPHA and ma < ms)
            review_note = f"M-v2 {ma:+} vs S-v2 {ms:+} design improvement, Wilcoxon p = {t.get('p')} (n = {t['n']})"
    crits = [crit1, crit2, crit3, crit4]
    verdict = ("keep single as the default (agents stays available)" if any(c is False for c in crits) else
               "switch the default to agents" if all(c is True for c in crits) else "pending")
    return {"design": "v2",
            "criterion_1_primary": crit1,
            "criterion_1_detail": None if c1 is None else
            f"M-v2 {c1['rate_a']:.3f} vs S-v2 {c1['rate_b']:.3f}, diff {c1['diff']:+.3f}, p = {c1['p']:.3g}",
            "criterion_2_beats_equal_compute": crit2,
            "criterion_2_detail": None if c2 is None else f"M-v2 vs SN-v2 diff {c2['diff']:+.3f}",
            "criterion_3_design_not_lower": crit3, "criterion_3_detail": review_note,
            "criterion_4_latency_ratio": ratio, "criterion_4_ok": crit4, "verdict": verdict}


def summarize(records: List[Dict[str, Any]], manifest: Optional[Dict[str, Any]] = None,
              buckets: Optional[Dict[str, str]] = None, review: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    design = design_of(manifest)
    rows = _rows(records, seed=0, buckets=buckets, design=design)
    sets = sorted({r.get("set") for r in records if r.get("set")})
    out = {"manifest": manifest or {}, "design": design.name, "records": len(records),
           "cases": len({r["case_id"] for r in records}),
           "pooled": {"conditions": condition_table(rows, None, design), "comparisons": comparisons(rows, None, design)},
           "by_set": {s: {"conditions": condition_table(rows, s, design), "comparisons": comparisons(rows, s, design)}
                      for s in sets},
           "run_to_run": run_to_run(records, design.repeat),
           "sn_n": (manifest or {}).get("sn_n")}
    out["decision"] = decision(out, review) if design is V1 else decision_v2(out, review)
    return out


# ------------------------------------------------------------------------------------------
# rendering (no hand-typed numbers)
# ------------------------------------------------------------------------------------------
def _pct(x: Optional[float]) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def _cond_md(table: Dict[str, Dict[str, Any]], design: Design = V1) -> List[str]:
    L = ["| Condition | n | Improved | Verified | Safe | Improved on attempt 1 | Fully resolved | Introduced smells "
         "| Median tokens | Prefix-cache hit | Median s: LLM + sandbox (LLM / sandbox) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    of = {v: k for k, v in design.x1.items()}
    for cond, t in table.items():
        if cond in of:
            L.append(f"| {cond} (attempt 1 of {of[cond]}) | {t['n']} | {_pct(t['improved'])} | {_pct(t['verified'])} | "
                     f"{_pct(t['safe'])} | | | | {t['median_total_tokens']} | | |")
            continue
        L.append(f"| {cond} | {t['n']} | {_pct(t['improved'])} | {_pct(t['verified'])} | {_pct(t['safe'])} | "
                 f"{_pct(t['improved_first_attempt'])} | {_pct(t['fully_resolved'])} | {_pct(t['any_introduced'])} | "
                 f"{t['median_total_tokens']} | {_pct(t['prefix_cache_hit_rate'])} | "
                 f"{t['median_compute_s']} ({t['median_llm_s']} / {t['median_sandbox_s']}) |")
    return L


def _comp_md(comps: List[Dict[str, Any]]) -> List[str]:
    L = ["| # | Question | Comparison | Improved (a / b) | a only / b only | Diff [95% CI] | p (Holm) | TOST ±5 | "
         "Detectable diff (80% power) | Result |", "|---|---|---|---|---|---|---|---|---|---|"]
    for c in comps:
        mde = "-" if c["mde"] is None else f"{100 * c['mde']:.0f} pts"
        L.append(f"| {c['id']} | {c['question']} | {c['a']} vs {c['b']} | {_pct(c['rate_a'])} / {_pct(c['rate_b'])} | "
                 f"{c['a_only']} / {c['b_only']} | {100 * c['diff']:+.1f} [{100 * c['ci_low']:+.1f}, {100 * c['ci_high']:+.1f}] | "
                 f"{c['p']:.3g} ({c['p_holm']:.3g}) | {'equivalent' if c['equivalent'] else 'no'} | "
                 f"{mde} | {c['verdict']} |")
    return L


def _agent_md(table: Dict[str, Dict[str, Any]], design: Design = V1) -> List[str]:
    """Secondary metrics of §5.4: attempts, behaviour, size, callers, agent steps and cost breakdown."""
    L = ["| Condition | Verified on attempt 1 | Mean attempts | Behaviour statuses | Median LOC after/before "
         "| Helpers added | External callers (resolved / breaks caught) | Debate rounds | Plan changed by critique "
         "| Approved in round 1 | Review rejects passing patch | Mean tokens by role | Median tokens by size |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for cond, t in table.items():
        if cond in design.x1.values():
            continue
        beh = ", ".join(f"{k} {v}" for k, v in t["behaviour"].items())
        roles = ", ".join(f"{k} {v:.0f}" for k, v in t["mean_tokens_by_role"].items())
        sizes = ", ".join(f"{k}: {v}" for k, v in t["median_tokens_by_bucket"].items()) or "-"
        L.append(f"| {cond} | {_pct(t['verified_first_attempt'])} | {t['mean_attempts']} | {beh} | "
                 f"{t['median_loc_ratio']} | {t['mean_helpers_added']} | {t['external_callers']} "
                 f"({t['external_resolved']} / {t['external_breaks_caught']}) | {t['debate_rounds']} | "
                 f"{_pct(t['plan_changed_by_critique'])} | {_pct(t['approved_round1'])} | "
                 f"{_pct(t['review_rejection_rate'])} | {roles} | {sizes} |")
    return L


def _decision_md(d: Dict[str, Any]) -> List[str]:
    def yn(v):
        return "pending" if v is None else ("yes" if v else "no")
    return ["## Decision rule for the `/refactor-smell` default (§5.6)", "",
            "| Criterion | Holds | Detail |", "|---|---|---|",
            f"| 1. F3 beats S3 after Holm correction | {yn(d['criterion_1_f3_beats_s3'])} | {d['criterion_1_detail'] or '-'} |",
            f"| 2. F3's human design-improvement rating not lower than S3's | {yn(d['criterion_2_design_not_lower'])} | "
            f"{d['criterion_2_detail']} |",
            f"| 3. Median latency of F3 at most {LATENCY_CAP}x S3 | {yn(d['criterion_3_ok'])} | "
            f"ratio {d['criterion_3_latency_ratio']} (median LLM + sandbox time per run, measured with the run's "
            "concurrency; wall time is not used because a cached call returns at once) |", "",
            f"**Verdict: {d['verdict']}.** Comparison 7: {d['thesis_wording'] or 'pending'}.", ""]


def _decision_v2_md(d: Dict[str, Any]) -> List[str]:
    def yn(v):
        return "pending" if v is None else ("yes" if v else "no")
    return ["## Decision rule for the `/refactor-smell` default (agents v2, §5.4)", "",
            "| Criterion | Holds | Detail |", "|---|---|---|",
            f"| 1. Primary: M-v2 beats S-v2 (exact McNemar, α = 0.05) | {yn(d['criterion_1_primary'])} | "
            f"{d['criterion_1_detail'] or '-'} |",
            f"| 2. M-v2 beats the equal-compute control SN-v2 (point estimate) | "
            f"{yn(d['criterion_2_beats_equal_compute'])} | {d['criterion_2_detail'] or '-'} |",
            f"| 3. M-v2's human design-improvement rating not lower than S-v2's | "
            f"{yn(d['criterion_3_design_not_lower'])} | {d['criterion_3_detail']} |",
            f"| 4. Median compute time of M-v2 at most {LATENCY_CAP}x S-v2 | {yn(d['criterion_4_ok'])} | "
            f"ratio {d['criterion_4_latency_ratio']} |", "",
            f"**Verdict: {d['verdict']}.**", ""]


def render_md(summary: Dict[str, Any]) -> str:
    m = summary.get("manifest") or {}
    design = DESIGNS[summary.get("design") or "v1"]
    if design is V1:
        L = ["# Agent ablation benchmark", "",
             f"Generated from `reports/agent_benchmark.json` by `src/evaluation/agent_report.py`. Model `{m.get('model', '?')}` "
             f"(vLLM {m.get('vllm_version', '?')}), prompts `{m.get('prompt_version', '?')}` "
             f"(hash {str(m.get('prompts_hash', '?'))[:12]}), cases sha256 {str(m.get('case_file_sha256') or m.get('case_sha256', '?'))[:12]}, "
             f"git {str(m.get('git_commit', '?'))[:10]}. {summary['records']} runs over {summary['cases']} cases; "
             f"every condition has max_attempts = 3 and its x1 variant is read from attempt 1. "
             f"SN draws N = {summary.get('sn_n') or '?'} independent S1 samples. vLLM batching can make outputs "
             "slightly non-deterministic.", "",
             "Primary outcome: **improved** (safe + no new smells + review approved, and a target smell resolved).", "",
             "## All sets", ""]
        comp_head = "### Comparisons (paired on cases, improved outcome, seed 0; exact McNemar, Holm over 7)"
    else:
        models = m.get("role_models") or {}
        L = [f"# {design.title}", "",
             f"Generated by `src/evaluation/agent_report.py` (design {design.name}, instructions_agents_v2.md). "
             f"Models: {', '.join(f'{k} `{v}`' for k, v in models.items()) or '`' + str(m.get('model', '?')) + '`'}; "
             f"prompts `{m.get('prompt_version', '?')}` (hash {str(m.get('prompts_hash', '?'))[:12]}), cases sha256 "
             f"{str(m.get('case_file_sha256', '?'))[:12]}, git {str(m.get('git_commit', '?'))[:10]}. "
             f"{summary['records']} runs over {summary['cases']} cases; max_attempts = 3 (M-v2: one initial write per "
             f"surviving plan + 2 repairs). SN-v2 draws N = {summary.get('sn_n') or '?'} independent S-v2 single-attempt "
             "samples.", "",
             "Primary outcome: **improved** (verified by the deterministic checks, and a target smell resolved). "
             "Comparison 1 is the single pre-registered primary test (no correction); 2-7 are Holm-corrected together.",
             "", "## All sets", ""]
        comp_head = "### Comparisons (paired on cases, improved outcome, seed 0; exact McNemar)"
    L += _cond_md(summary["pooled"]["conditions"], design)
    L += ["", comp_head, ""]
    L += _comp_md(summary["pooled"]["comparisons"])
    L += ["", "A non-significant result is reported as *not detected*, never as *no effect*; *equivalent* needs the "
          "TOST test within ±5 points.", ""]
    if summary.get("decision"):
        L += _decision_md(summary["decision"]) if design is V1 else _decision_v2_md(summary["decision"])
    L += ["### Attempts, behaviour, size, callers, agent steps and cost (all sets)", ""]
    L += _agent_md(summary["pooled"]["conditions"], design) + [""]
    for s, block in summary["by_set"].items():
        L += [f"## Set {s}", ""] + _cond_md(block["conditions"], design) + [""] + _comp_md(block["comparisons"]) + [""]
        L += _agent_md(block["conditions"], design) + [""]
    rr = summary.get("run_to_run") or {}
    if rr:
        L += ["## Run-to-run variation (seeds 0, 1, 2)", "", "| Condition | Cases | Improved outcome flipped |",
              "|---|---|---|"]
        L += [f"| {c} | {v['cases']} | {v['flipped']} ({_pct(v['flip_rate'])}) |" for c, v in rr.items()]
        L.append("")
    return "\n".join(L) + "\n"


def render_csv(summary: Dict[str, Any]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    keys = ["n", "improved", "verified", "safe", "improved_first_attempt", "verified_first_attempt", "fully_resolved", "partly_resolved",
            "any_introduced", "interface_preserved", "median_loc_ratio", "mean_helpers_added", "median_total_tokens",
            "median_prompt_tokens", "median_completion_tokens", "prefix_cache_hit_rate", "median_compute_s", "median_total_s",
            "median_llm_s", "median_sandbox_s", "debate_rounds", "plan_changed_by_critique", "approved_round1",
            "review_rejection_rate", "external_callers", "external_resolved", "external_breaks_caught"]
    w.writerow(["set", "condition", *keys])
    blocks = [("pooled", summary["pooled"])] + list(summary["by_set"].items())
    for name, block in blocks:
        for cond, t in block["conditions"].items():
            w.writerow([name, cond, *[t.get(k, "") for k in keys]])
    return buf.getvalue()
