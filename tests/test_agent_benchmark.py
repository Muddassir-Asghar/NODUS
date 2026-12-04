"""Agent ablation benchmark (src/evaluation/agent_benchmark.py, agent_report.py, agent_stats.py,
agent_cases.py): resume, x1 from attempt 1, statistics, SN's N, refusing mixed runs, the response
cache. No model and no Docker needed."""

import asyncio
import json

import httpx
import pytest

from src.agents.llm_client import Endpoint, LLMClient, ResponseCache
from src.evaluation import agent_benchmark as AB
from src.evaluation import agent_cases as AC
from src.evaluation import agent_report as AR
from src.evaluation import agent_stats as S


# ------------------------------------------------------------------------------------------
# synthetic responses
# ------------------------------------------------------------------------------------------
def _usage(role="programmer", step="write", p=100, c=50, cached=0):
    return {"role": role, "step": step, "model": "m", "prompt_tokens": p, "cached_prompt_tokens": cached,
            "completion_tokens": c, "estimated": False, "latency_ms": 1000.0, "finish_reason": "stop"}


def _ver(level):
    v = {"syntax_ok": True, "changed": True, "interface_preserved": True, "removed": [], "incompatible": [],
         "target_missing": False, "external_callers": 2, "external_resolved": 1, "external_breaks": [],
         "smells_resolved": [], "smells_remaining": [], "smells_introduced": [], "target_smells_resolved": [],
         "loc_before": 40, "loc_after": 30, "helpers_added": 1, "behaviour": {"duration_ms": 2000.0},
         "behaviour_status": "tests_pass", "patch_review": None, "problems": [],
         "safe": level >= 2, "verified": level >= 3, "improved": level >= 4}
    if level >= 4:
        v["target_smells_resolved"] = ["Long Method @ f"]
    if level < 2:
        v["behaviour_status"] = "regression"
    return v


def _resp(levels, status=None, tokens=(100, 50), planning=()):
    atts = [{"number": i + 1, "kind": "initial" if i == 0 else "repair", "seed": i + 1,
             "usage": [_usage(p=tokens[0], c=tokens[1])], "truncated": False, "verification": _ver(lv),
             "code": "def f(): pass", "module": "def f(): pass\n"} for i, lv in enumerate(levels)]
    best = max(range(len(levels)), key=lambda i: (levels[i], -i))
    st = status or {4: "improved", 3: "verified", 2: "safe"}.get(levels[best], "unverified")
    return {"status": st, "chosen_attempt": best + 1, "attempts": atts, "target_smells": ["Long Method @ f"],
            "debate": [], "plan": None, "planning_usage": list(planning), "total_latency_ms": 5000.0,
            "context": {"repo_level_tokens": 10, "file_level_tokens": 20, "entity_level_tokens": 30}}


def _rec(case_id, cond, seed, resp, set_name="R", manifest=None):
    m = manifest or {"case_sha256": "h", "prompt_version": "agents-v1", "prompts_hash": "p", "model": "m"}
    return {"key": AB.job_key(case_id, cond, seed), "case_id": case_id, "set": set_name, "condition": cond,
            "seed": seed, **{k: m[k] for k in AB.MANIFEST_KEYS}, "case_sha256": m.get("case_sha256", "h"),
            "derived": AR.derive(resp), "response": resp}


# ------------------------------------------------------------------------------------------
def test_x1_variant_is_read_from_attempt_1():
    d = AR.derive(_resp([1, 4]))
    assert d["improved"] and not d["improved_x1"] and d["improved_attempt"] == 2 and d["attempts"] == 2
    rows = AR._rows([_rec("c1", "S3", 0, _resp([1, 4])), _rec("c2", "S3", 0, _resp([4]))])
    assert rows["S3"]["c1"]["improved"] and not rows["S1"]["c1"]["improved"]
    assert rows["S1"]["c2"]["improved"]
    # x1 tokens: attempt 1 (+ planning), not the repair
    assert d["x1_tokens"] == 150 and d["total_tokens"] == 300


def test_derived_metrics():
    r = _resp([4], planning=[_usage("architect", "plan", 200, 100)])
    d = AR.derive(r)
    assert d["fully_resolved"] and d["loc_ratio"] == 0.75 and d["helpers_added"] == 1
    assert d["tokens_by_role"] == {"architect": 300, "programmer": 150} and d["sandbox_ms"] == 2000.0
    assert d["cached_prompt_tokens"] == 0 and d["external_callers"] == 2


def test_mcnemar_holm_tost():
    a = [True] * 8 + [False] * 2 + [True] * 5
    b = [False] * 8 + [True] * 2 + [True] * 5
    assert S.mcnemar_exact(a, b) == pytest.approx(2 * (1 + 10 + 45) / 1024)
    assert S.mcnemar_exact(a, a) == 1.0
    adj = S.holm({"x": 0.01, "y": 0.04, "z": 0.03})
    assert adj == pytest.approx({"x": 0.03, "z": 0.06, "y": 0.06})
    same = [True, False] * 50
    assert S.tost_paired(same, same)["equivalent"]
    assert not S.tost_paired([True] * 100, [False] * 100)["equivalent"]
    # a small, noisy difference over few cases is not "equivalent"
    assert not S.tost_paired([True, False, True, False], [False, True, True, True])["equivalent"]
    # identical outcomes on 8 cases are too few to claim equivalence (the SE must not collapse to 0)
    assert not S.tost_paired([True] * 4 + [False] * 4, [True] * 4 + [False] * 4)["equivalent"]


def test_bootstrap_ci_on_fixed_table():
    a = [1, 1, 1, 0, 1, 0, 1, 1, 0, 1]
    b = [0, 1, 0, 0, 1, 0, 0, 1, 0, 0]
    d, lo, hi = S.bootstrap_diff_ci(a, b, n_boot=2000, seed=1)
    assert d == pytest.approx(0.4) and lo <= d <= hi and -1 <= lo and hi <= 1
    assert (d, lo, hi) == S.bootstrap_diff_ci(a, b, n_boot=2000, seed=1)            # deterministic
    assert S.bootstrap_diff_ci([1, 1, 0], [0, 0, 1], n_boot=500)[0] == pytest.approx(1 / 3)
    assert S.bootstrap_diff_ci([1, 0], [1, 0]) == (0.0, 0.0, 0.0)


def test_comparisons_and_wording():
    recs = []
    for i in range(30):
        recs.append(_rec(f"c{i}", "F3", 0, _resp([4] if i < 20 else [1])))
        recs.append(_rec(f"c{i}", "S3", 0, _resp([4] if i < 5 else [1])))
    s = AR.summarize(recs, {"model": "m"})
    comp6 = next(c for c in s["pooled"]["comparisons"] if c["id"] == 6)
    assert comp6["a_only"] == 15 and comp6["b_only"] == 0 and comp6["significant"] and comp6["verdict"] == "F3 better"
    comp5 = next(c for c in s["pooled"]["comparisons"] if c["id"] == 5)      # S3 vs its own attempt 1
    assert comp5["verdict"] in ("difference not detected", f"equivalent within ±{S.TOST_MARGIN * 100:.0f} points")
    md = AR.render_md(s)
    assert "F3 vs S3" in md and "| F3 better |" in md and "never as *no effect*" in md
    assert AR.render_csv(s).splitlines()[0].startswith("set,condition,n,improved")


def test_decision_rule_and_secondary_metrics():
    recs = []
    for i in range(30):
        recs.append(_rec(f"c{i}", "F3", 0, _resp([4] if i < 20 else [1])))
        recs.append(_rec(f"c{i}", "S3", 0, _resp([4] if i < 5 else [1])))
    buckets = {f"c{i}": ("<60" if i % 2 else ">200") for i in range(30)}
    s = AR.summarize(recs, {"model": "m"}, buckets=buckets)
    d = s["decision"]
    assert d["criterion_1_f3_beats_s3"] and d["criterion_3_ok"] and d["criterion_3_latency_ratio"] == 1.0
    assert d["criterion_2_design_not_lower"] is None and d["verdict"] == "pending"     # no human review yet
    review = {"means": {"F3": {"design_improvement": 0.4}, "S3": {"design_improvement": 1.2}},
              "wilcoxon": {"F3 vs S3": {"design_improvement": {"n": 30, "p": 0.01}}}}
    d = AR.summarize(recs, {"model": "m"}, buckets=buckets, review=review)["decision"]
    assert d["criterion_2_design_not_lower"] is False and d["verdict"].startswith("keep single")
    review["wilcoxon"]["F3 vs S3"]["design_improvement"]["p"] = 0.4                  # lower, but not significant
    d = AR.summarize(recs, {"model": "m"}, buckets=buckets, review=review)["decision"]
    assert d["criterion_2_design_not_lower"] and d["verdict"] == "switch the default to agents"
    t = s["pooled"]["conditions"]["F3"]
    assert set(t["median_tokens_by_bucket"]) == {"<60", ">200"} and "verified_first_attempt" in t
    md = AR.render_md(s)
    assert "Decision rule for the `/refactor-smell` default" in md and "Verified on attempt 1" in md


def test_sn_n_from_f3_and_s1_tokens():
    recs = [_rec(f"c{i}", "F3", 0, _resp([1], tokens=(t, 0))) for i, t in enumerate((1000, 2000, 3000))]
    recs += [_rec(f"c{i}", "S3", 0, _resp([1, 1], tokens=(t, 0))) for i, t in enumerate((400, 500, 600))]
    assert AR.choose_sn_n(recs) == 4                       # ceil(2000 / 500)
    assert AR.choose_sn_n(recs[:3]) is None                # no S3 yet
    samples = [_resp([1]), _resp([4]), _resp([4])]
    assert AR.choose_sn_sample(samples) == 1               # the first improved sample
    assert AR.choose_sn_sample([_resp([1]), _resp([2]), _resp([3])]) == 2


def test_resume_skips_recorded_runs_and_tolerates_a_partial_line(tmp_path):
    paths = AB.Paths(tmp_path / "bench.json")
    manifest = {"case_sha256": "h", "prompt_version": "agents-v1", "prompts_hash": "p", "model": "m"}
    case = {"id": "c1", "set": "R"}
    rec = _rec("c1", "S3", 0, _resp([4]), manifest={**manifest, "case_sha256": AC.case_hash(case)})
    paths.records.write_text(json.dumps(rec) + "\n" + '{"key": "c1|F3|0", "trunc', encoding="utf-8")
    assert [r["key"] for r in AB.load_records(paths, manifest)] == ["c1|S3|0"]
    runner = AB.Runner(None, None, [case], paths, manifest)
    assert asyncio.run(runner.run_job("c1", "S3", 0)) is None       # already done: nothing runs
    jobs = AB.phase_jobs([{"id": "c1"}, {"id": "c2"}], 1, ["S3", "F3", "B3"], [0])
    assert jobs[:3] == [("c1", "F3", 0), ("c1", "S3", 0), ("c1", "B3", 0)]   # case by case, F3 first
    assert [j for j in jobs if AB.job_key(*j) not in runner.done][0] == ("c1", "F3", 0)


def test_refuses_mixed_cases_prompts_or_model(tmp_path):
    paths = AB.Paths(tmp_path / "bench.json")
    base = {"argv": [], "git_commit": "g", "created": "now", "case_sha256": "h", "prompt_version": "agents-v1",
            "prompts_hash": "p", "model": "m"}
    AB.check_manifest(paths, dict(base))
    AB.check_manifest(paths, dict(base))                               # same run: resumes
    AB.check_manifest(paths, {**base, "case_file_sha256": "a rebuilt case file"})   # cases are checked per record
    for k, v in (("prompts_hash", "q"), ("model", "other-model")):
        with pytest.raises(SystemExit):
            AB.check_manifest(paths, {**base, k: v})
    paths.records.write_text(json.dumps(_rec("c1", "S3", 0, _resp([4]), manifest={**base, "model": "x"})) + "\n",
                             encoding="utf-8")
    with pytest.raises(SystemExit):
        AB.load_records(paths, base)
    paths.records.write_text(json.dumps(_rec("c1", "S3", 0, _resp([4]), manifest=base)) + "\n", encoding="utf-8")
    assert len(AB.load_records(paths, base, {"c1": "h", "c2": "x"})) == 1      # unchanged case: kept
    with pytest.raises(SystemExit):
        AB.load_records(paths, base, {"c1": "changed"})                       # the case changed: refused


def test_frozen_case_file_hash_is_verified(tmp_path):
    p = tmp_path / "cases.json"
    AC.write_cases(p, [{"id": "a"}], {"sets": ["R"]})
    assert AC.load_cases(p)[0] == [{"id": "a"}]
    with pytest.raises(FileExistsError):
        AC.write_cases(p, [], {})
    p.write_text(p.read_text(encoding="utf-8").replace('"a"', '"b"'), encoding="utf-8")
    with pytest.raises(ValueError):
        AC.load_cases(p)


def test_stratified_order_is_fixed_and_balanced():
    cands = [{"file": f"f{i}", "target": "t", "size_bucket": b} for i, b in
             enumerate(["<60"] * 5 + ["60-200"] * 5 + [">200"] * 2)]
    o1, o2 = AC.stratified_order(cands, 0), AC.stratified_order(list(reversed(cands)), 0)
    assert [c["file"] for c in o1] == [c["file"] for c in o2]
    assert {c["size_bucket"] for c in o1[:3]} == {"<60", "60-200", ">200"}


def test_frozen_roots_are_hashed_once(tmp_path):
    from src.sandbox import docker_runner as dr
    live, pinned = tmp_path / "live", tmp_path / "pinned"
    for d in (live, pinned):
        d.mkdir()
        (d / "m.py").write_text("x = 1\n", encoding="utf-8")
    dr.freeze_root(pinned)
    h_live, h_pinned = dr.content_hash(live), dr.content_hash(pinned)
    assert h_live == h_pinned
    import os
    for d in (live, pinned):
        (d / "m.py").write_text("x = 22\n", encoding="utf-8")
        os.utime(d / "m.py", ns=(1, 1))
    assert dr.content_hash(live) != h_live          # a normal (dashboard) project is re-checked
    assert dr.content_hash(pinned) == h_pinned      # a frozen checkout is not re-walked


def test_cache_hit_returns_the_identical_completion(tmp_path):
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return httpx.Response(200, json={"model": "m", "choices": [{"message": {"role": "assistant",
                                                                                 "content": f"answer {calls['n']}"},
                                                                     "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 10, "completion_tokens": 5}})

    def client():
        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        return LLMClient(Endpoint(backend="openai", base_url="http://pod/v1", model="m", max_ctx=4096), http=http,
                         cache=ResponseCache(tmp_path / "cache.sqlite"), role_endpoints={})

    msgs = [{"role": "user", "content": "hi"}]
    first = asyncio.run(client().complete(msgs, role="programmer", temperature=0.2, max_tokens=50, seed=1))
    again = asyncio.run(client().complete(msgs, role="programmer", temperature=0.2, max_tokens=50, seed=1))
    other = asyncio.run(client().complete(msgs, role="programmer", temperature=0.2, max_tokens=50, seed=2))
    assert calls["n"] == 2 and again.text == first.text == "answer 1" and again.cache_hit and not first.cache_hit
    assert other.text == "answer 2"                         # a different seed is a different request


def test_extending_set_c_keeps_existing_cases_and_their_hashes(tmp_path, monkeypatch):
    import argparse
    from src.evaluation import build_agent_cases as BC
    old = [{"id": "r1", "set": "R", "file": "a.py", "target": "f"},
           {"id": "c1", "set": "C", "file": "b.py", "target": "g"}]
    out = tmp_path / "cases.json"
    AC.write_cases(out, old, {"sets": ["R", "C"], "r_oracle": "extended"})
    before = {c["id"]: AC.case_hash(c) for c in old}
    seen = {}

    async def fake_build(sets, r_oracle, use_llm, concurrency=4, existing=None):
        seen["existing"] = existing
        return [{"id": "c1", "set": "C", "file": "b.py", "target": "g"},       # a duplicate is not re-added
                {"id": "c2", "set": "C", "file": "d.py", "target": "h", "split": "train"}], \
            {"C": {"candidates": 5, "drawn": 5, "dropped": {}, "kept": 1, "by_bucket": {}}}

    monkeypatch.setattr(BC, "build", fake_build)
    monkeypatch.setattr(BC, "PROJECT_ROOT", tmp_path)
    assert BC.extend_main(argparse.Namespace(out="cases.json", extend="C", r_oracle="extended", concurrency=2)) == 0
    cases, _ = AC.load_cases(out)                                              # hash re-verified
    assert [c["id"] for c in cases] == ["r1", "c1", "c2"] and seen["existing"] == old
    assert {c["id"]: AC.case_hash(c) for c in cases[:2]} == before
    meta = json.loads(AC.meta_path(out).read_text(encoding="utf-8"))
    assert meta["extensions"][0]["added"] == 1 and meta["extensions"][0]["previous_cases"] == 2
