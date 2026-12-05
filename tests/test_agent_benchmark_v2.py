"""Agents v2 design of the benchmark (instructions_agents_v2.md §5): conditions, jobs, the primary
test without correction, set-restricted comparisons, SN-v2's N, the decision rule and refusing to
mix designs. No model and no Docker needed."""

import json

import pytest

from src.evaluation import agent_benchmark as AB
from src.evaluation import agent_report as AR
from tests.test_agent_benchmark import _rec, _resp


def _records(n_cases=30):
    """M-v2 improved on every case, S-v2 on none; the others in between. Half entity, half repository."""
    recs = []
    for i in range(n_cases):
        s = "entity" if i % 2 else "repository"
        cid = f"c{i}"
        recs += [_rec(cid, "M-v2", 0, _resp([4]), s), _rec(cid, "S-v2", 0, _resp([1, 3]), s),
                 _rec(cid, "M-v2-same", 0, _resp([4] if i % 3 else [3]), s),
                 _rec(cid, "M-v2-K1", 0, _resp([3]), s), _rec(cid, "M-v2-nodiag", 0, _resp([4]), s),
                 _rec(cid, "SN-v2", 0, _resp([3]), s)]
    return recs


def test_v2_conditions_share_the_fixes_and_differ_only_where_planned():
    c = AB.CONDITIONS_V2
    for name, p in c.items():
        assert p["stop_at"] == "improved" and p["explain_smells"] and p["graph_context"], name
    assert c["S-v2"]["patch_review"] is False and "plan_candidates" not in c["S-v2"]
    m = c["M-v2"]
    assert (m["plan_candidates"], m["review_mode"], m["diagnose"], m["patch_review"]) == (3, "advise", True, True)
    assert {k: v for k, v in c["M-v2-same"].items() if k != "routes"} == m
    assert c["M-v2-same"]["routes"] == {"evaluator": "programmer"}
    assert {k: v for k, v in c["M-v2-K1"].items() if k != "plan_candidates"} == \
        {k: v for k, v in m.items() if k != "plan_candidates"}
    assert c["M-v2-nodiag"]["diagnose"] is False


def test_v2_jobs():
    cases = [{"id": "a"}, {"id": "b"}]
    j1 = AB.phase_jobs(cases, 1, ["S-v2", "M-v2"], [0], "v2")
    assert j1 == [("a", "M-v2", 0), ("a", "S-v2", 0), ("b", "M-v2", 0), ("b", "S-v2", 0)]
    assert AB.phase_jobs(cases, 2, ["S-v2", "SN-v2"], [0], "v2") == [("a", "SN-v2", 0), ("b", "SN-v2", 0)]
    assert {c for _, c, _ in AB.phase_jobs(cases, 3, [], [], "v2")} == {"S-v2", "M-v2"}
    # v1 unchanged
    assert AB.phase_jobs(cases, 2, ["SN"], [0]) == [("a", "SN", 0), ("b", "SN", 0)]


def test_primary_is_not_corrected_and_set_comparisons_are_in_the_pooled_family():
    s = AR.summarize(_records(), {"design": "v2"})
    assert s["design"] == "v2"
    comps = {c["id"]: c for c in s["pooled"]["comparisons"]}
    assert sorted(comps) == [1, 2, 3, 4, 5, 6, 7]
    assert comps[1]["p_holm"] == comps[1]["p"] and comps[1]["n"] == 30
    assert comps[6]["n"] == 15 and comps[7]["n"] == 15            # entity / repository only
    assert comps[6]["p_holm"] >= comps[6]["p"]
    # by set: the set-restricted comparisons are not repeated, and nothing is primary
    for block in s["by_set"].values():
        ids = [c["id"] for c in block["comparisons"]]
        assert 6 not in ids and 7 not in ids
    assert "S-v2 x1" in s["pooled"]["conditions"]
    md = AR.render_md(s)
    assert "# Agents v2 benchmark" in md and "S-v2 x1 (attempt 1 of S-v2)" in md
    assert "Decision rule for the `/refactor-smell` default (agents v2" in md


def test_v2_decision_rule():
    s = AR.summarize(_records(), {"design": "v2"})
    d = s["decision"]
    assert d["criterion_1_primary"] is True and d["criterion_2_beats_equal_compute"] is True
    assert d["criterion_3_design_not_lower"] is None and d["verdict"] == "pending"
    review = {"means": {"M-v2": {"design_improvement": 0.4}, "S-v2": {"design_improvement": 0.1}},
              "wilcoxon": {"M-v2 vs S-v2": {"design_improvement": {"n": 30, "p": 0.01}}}}
    d2 = AR.decision_v2(s, review)
    assert d2["criterion_3_design_not_lower"] is True and d2["verdict"] == "switch the default to agents"
    # the single agent better on the primary -> keep single
    flipped = [dict(r, condition={"M-v2": "S-v2", "S-v2": "M-v2"}.get(r["condition"], r["condition"]),
                    key=r["key"].replace("M-v2|", "X|").replace("S-v2|", "M-v2|").replace("X|", "S-v2|"))
               for r in _records()]
    d3 = AR.summarize(flipped, {"design": "v2"})["decision"]
    assert d3["criterion_1_primary"] is False and d3["verdict"].startswith("keep single")


def test_sn_v2_n_from_m_v2_tokens():
    recs = [_rec(f"c{i}", "M-v2", 0, _resp([1, 1, 4], tokens=(300, 100))) for i in range(3)]
    recs += [_rec(f"c{i}", "S-v2", 0, _resp([1, 4], tokens=(100, 50))) for i in range(3)]
    # M-v2: 3 x 400 = 1200 tokens; S-v2 attempt 1: 150 -> N = 8
    assert AR.choose_sn_n(recs, design=AR.V2) == 8
    assert AR.choose_sn_n(recs) is None                         # v1 looks for F3 / S3


def test_v1_report_is_unchanged_by_the_design_refactor():
    recs = [_rec("c1", "S3", 0, _resp([4])), _rec("c1", "F3", 0, _resp([3]))]
    s = AR.summarize(recs, {})
    assert s["design"] == "v1" and [c["id"] for c in s["pooled"]["comparisons"]] == [5, 6]
    assert "# Agent ablation benchmark" in AR.render_md(s) and "S1 (attempt 1 of S3)" in AR.render_md(s)


def test_refuses_to_mix_designs_or_role_models(tmp_path):
    paths = AB.Paths(tmp_path / "b.json")
    base = {"argv": [], "git_commit": "x", "created": "t", "prompt_version": "agents-v2", "prompts_hash": "p",
            "model": "m"}
    AB.check_manifest(paths, dict(base, design="v2", role_models={"evaluator": "judge"}))
    with pytest.raises(SystemExit, match="design"):
        AB.check_manifest(paths, dict(base))
    with pytest.raises(SystemExit, match="role_models"):
        AB.check_manifest(paths, dict(base, design="v2", role_models={"evaluator": "qwen"}))
    m = AB.check_manifest(paths, dict(base, design="v2", role_models={"evaluator": "judge"}))
    assert json.loads(paths.manifest.read_text())["design"] == "v2" and m["resumed"]


@pytest.mark.parametrize("argv,cases,out", [
    ([], "data/eval/agent_cases.json", "reports/agent_benchmark.json"),
    (["--design", "v2"], "data/eval/agent_cases_v2.json", "reports/agent_benchmark_v2.json"),
    (["--design", "v2", "--out", "reports/x.json"], "data/eval/agent_cases_v2.json", "reports/x.json"),
])
def test_each_design_has_its_own_cases_and_outputs(monkeypatch, argv, cases, out):
    seen = {}

    async def fake(a, paths):
        seen.update(cases=a.cases, records=paths.records)
        return 0

    monkeypatch.setattr(AB, "main_async", fake)
    monkeypatch.setattr("sys.argv", ["agent_benchmark.py", *argv])
    assert AB.main() == 0
    assert seen["cases"].replace("\\", "/") == cases
    assert seen["records"] == AB.PROJECT_ROOT / out.replace(".json", ".records.jsonl")


def test_v2_report_reads_the_v2_review(tmp_path, monkeypatch):
    """write_reports must take the human review of the run's own design, never the Iteration 2 one."""
    monkeypatch.setattr(AB, "PROJECT_ROOT", tmp_path)
    for d, cond in (("review", "F3"), ("review_v2", "M-v2")):
        (tmp_path / "reports" / d).mkdir(parents=True)
        (tmp_path / "reports" / d / "review_results.json").write_text(json.dumps({"tag": cond}))
    seen = []
    monkeypatch.setattr(AR, "summarize", lambda records, manifest, buckets=None, review=None: seen.append(review) or {})
    monkeypatch.setattr(AR, "render_md", lambda s: "")
    monkeypatch.setattr(AR, "render_csv", lambda s: "")
    monkeypatch.setattr(AB, "load_records", lambda paths, manifest, hashes: [])
    for design, tag in (("v1", "F3"), ("v2", "M-v2")):
        paths = AB.Paths(tmp_path / "reports" / f"b_{design}.json")
        paths.manifest.write_text(json.dumps({"design": design}))
        AB.write_reports(paths)
        assert seen[-1] == {"tag": tag}


def test_code_hash_ignores_line_endings_but_not_content(tmp_path, monkeypatch):
    monkeypatch.setattr(AB, "PROJECT_ROOT", tmp_path)
    (tmp_path / "a.py").write_bytes(b"x = 1\ny = 2\n")
    h = AB.code_hash(("a.py",))
    (tmp_path / "a.py").write_bytes(b"x = 1\r\ny = 2\r\n")          # a CRLF checkout is not a change
    assert AB.code_hash(("a.py",)) == h
    (tmp_path / "a.py").write_bytes(b"x = 1\ny = 3\n")
    assert AB.code_hash(("a.py",)) != h


def test_the_frozen_test_set_runs_only_on_the_frozen_setup(tmp_path):
    state = {"prompt_version": "agents-v2.1", "prompts_hash": "p", "code_hash": "c", "sampling": {"t": 0},
             "retry_temperature": 0.2, "role_models": {"evaluator": "nodus-judge"}, "case_file_sha256": "s"}
    path = tmp_path / "freeze.json"
    with pytest.raises(SystemExit, match="not frozen yet"):
        AB.check_freeze(state, path)
    path.write_text(json.dumps({"frozen_at": "t", "git_commit": "g", **state}), encoding="utf-8")
    AB.check_freeze(state, path)                                      # unchanged: allowed
    for key, value in (("code_hash", "c2"), ("role_models", {"evaluator": "nodus-coder"}), ("retry_temperature", 0.0)):
        with pytest.raises(SystemExit, match=key):
            AB.check_freeze({**state, key: value}, path)


def test_freeze_covers_the_code_the_test_run_depends_on():
    assert {"src/agents/prompts.py", "src/agents/orchestrator.py", "src/agents/llm_client.py",
            "src/sandbox/docker_runner.py", "src/sandbox/characterize.py"} <= set(AB.FROZEN_CODE)
    assert all((AB.PROJECT_ROOT / f).exists() for f in AB.FROZEN_CODE)
