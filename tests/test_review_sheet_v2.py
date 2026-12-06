"""Human review sheet of agents v2 (src/evaluation/review_sheet.py --design v2): its own sheet and key,
the M-v2 vs S-v2 test in the shape decision_v2 reads, and repository-mode items that show every
entity the patch may change. No model, no Docker."""

import csv
import json
from dataclasses import replace

from src.evaluation import agent_report as AR
from src.evaluation import review_sheet as RS

TARGET = "def _render(a, b, c):\n    return a + b + c\n"
CALLER = "def show(x):\n    return _render(x.a, x.b, x.c)"


def _cases(tmp_path):
    (tmp_path / "repo" / "pkg").mkdir(parents=True)
    (tmp_path / "repo" / "pkg" / "core.py").write_text(TARGET, encoding="utf-8")
    base = {"project_root": "repo", "file": "pkg/core.py", "start": 1, "end": 2, "size_bucket": "small"}
    ent = {**base, "id": "e", "set": "entity", "mode": "entity"}
    rep = {**base, "id": "r", "set": "repository", "mode": "repository", "target": "_render",
           "call_sites": [{"file": "pkg/views.py", "entity": "show", "source": CALLER}]}
    return [ent, rep]


def _record(cid, cond, improved, code):
    return {"seed": 0, "case_id": cid, "condition": cond, "derived": {"improved": improved},
            "response": {"chosen_attempt": 1, "attempts": [{"number": 1, "code": code}]}}


def _profile(tmp_path):
    return replace(RS.PROFILES["v2"], review_dir=tmp_path / "review_v2", key_path=tmp_path / "key_v2.json")


def test_v2_profile_is_separate_from_iteration_2():
    v1, v2 = RS.PROFILES["v1"], RS.PROFILES["v2"]
    assert v2.reviewed == ("S-v2", "M-v2") and v2.tests == (("M-v2", "S-v2"),)
    assert v2.review_dir != v1.review_dir and v2.key_path != v1.key_path
    assert v2.key_path.name == "review_key_v2.json"


def test_repository_item_shows_target_and_call_sites(tmp_path, monkeypatch):
    monkeypatch.setattr(RS, "PROJECT_ROOT", tmp_path)
    ent, rep = _cases(tmp_path)
    assert RS._original(ent) == TARGET.rstrip("\n")
    orig = RS._original(rep)
    assert "# file: pkg/core.py\n# entity: _render\n" in orig and "# file: pkg/views.py\n# entity: show\n" in orig
    blocks = "```python\n# file: pkg/core.py\n# entity: _render\ndef _render(p):\n    return p\n```"
    assert RS._patched(rep, blocks) == "# file: pkg/core.py\n# entity: _render\ndef _render(p):\n    return p"
    assert RS._patched(ent, "x = 1") == "x = 1"


def test_make_and_analyze_v2(tmp_path, monkeypatch):
    monkeypatch.setattr(RS, "PROJECT_ROOT", tmp_path)
    cases = _cases(tmp_path)
    monkeypatch.setattr(RS.AC, "load_cases", lambda p: (cases, "digest"))
    recs = tmp_path / "recs.jsonl"
    rows = [_record(c["id"], cond, cond == "M-v2", f"x = {len(cond)}\n") for c in cases for cond in ("S-v2", "M-v2", "SN-v2")]
    recs.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    prof = _profile(tmp_path)
    out = RS.make(recs, tmp_path / "cases.json", prof)
    assert out == {"eligible_cases": 2, "sampled_cases": 2, "items": 4}           # SN-v2 is not reviewed
    key = json.loads(prof.key_path.read_text(encoding="utf-8"))["items"]
    assert {k["condition"] for k in key.values()} == {"S-v2", "M-v2"}
    html = (prof.review_dir / "review_sheet.html").read_text(encoding="utf-8")
    assert "key_v2.json" in html and "S-v2" not in html and "M-v2" not in html    # conditions stay hidden
    # two raters: the patched side gets design 4 for M-v2 and 3 for S-v2, the original always 2
    files = []
    for n in (1, 2):
        p = tmp_path / f"r{n}.csv"
        with open(p, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["item", *RS.FIELDS])
            w.writeheader()
            for iid, k in key.items():
                d = 4 if k["condition"] == "M-v2" else 3
                a, b = (d, 2) if k["patched_side"] == "A" else (2, d)
                w.writerow({"item": iid, "a_readability": 3, "a_design": a, "b_readability": 3, "b_design": b,
                            "behaviour_same": 5})
        files.append(p)
    res = RS.analyze(files, prof)
    assert res["means"]["M-v2"]["design_improvement"] == 2 and res["means"]["S-v2"]["design_improvement"] == 1
    assert set(res["wilcoxon"]) == {"M-v2 vs S-v2"} and res["wilcoxon"]["M-v2 vs S-v2"]["design_improvement"]["n"] == 2
    assert (prof.review_dir / "review_results.json").exists()
    # decision_v2 reads exactly these fields
    dec = AR.decision_v2({"pooled": {"comparisons": [], "conditions": {}}}, res)
    assert dec["criterion_3_design_not_lower"] is True
    assert "M-v2 +2" in dec["criterion_3_detail"] and "S-v2 +1" in dec["criterion_3_detail"]


def _write_ratings(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["item", *RS.FIELDS])
        w.writeheader()
        for iid, vals in rows.items():
            w.writerow({"item": iid, **dict(zip(RS.FIELDS, vals))})


def test_calibration_rounds_are_disjoint_new_to_the_raters_and_blind(tmp_path, monkeypatch):
    monkeypatch.setattr(RS, "PROJECT_ROOT", tmp_path)
    (tmp_path / "repo" / "pkg").mkdir(parents=True)
    (tmp_path / "repo" / "pkg" / "core.py").write_text(TARGET, encoding="utf-8")
    cases = [{"project_root": "repo", "file": "pkg/core.py", "start": 1, "end": 2, "size_bucket": "<60",
              "id": f"c{i:02d}", "set": "C", "mode": "entity"} for i in range(14)]
    monkeypatch.setattr(RS.AC, "load_cases", lambda p: (cases, "digest"))
    recs = tmp_path / "recs.jsonl"
    rows = [_record(c["id"], cond, True, f"x = {len(cond)}\n") for c in cases for cond in ("S-v2", "M-v2-same")]
    recs.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    old_key = tmp_path / "review_key.json"                       # Iteration 2 showed c00-c02 already
    old_key.write_text(json.dumps({"cases": ["c00", "c01", "c02"], "items": {}}), encoding="utf-8")
    picked = []
    for name in ("v2-cal1", "v2-cal2"):
        prof = replace(RS.PROFILES[name], review_dir=tmp_path / name, key_path=tmp_path / f"{name}.json",
                       exclude_keys=(old_key,))
        assert prof.tests == () and prof.guide and prof.cases == "data/eval/agent_cases.json"
        out = RS.make(recs, tmp_path / "cases.json", prof)
        assert out == {"eligible_cases": 11, "sampled_cases": prof.sample, "items": 2 * prof.sample}
        key = json.loads(prof.key_path.read_text(encoding="utf-8"))
        picked.append(set(key["cases"]))
        html = (prof.review_dir / "review_sheet.html").read_text(encoding="utf-8")
        assert "Scoring guide" in html and "S-v2" not in html and "M-v2" not in html
        assert (prof.review_dir / "scoring_guide.md").read_text(encoding="utf-8").startswith("# Scoring guide")
    assert not picked[0] & picked[1]                              # two rounds, different cases
    assert not (picked[0] | picked[1]) & {"c00", "c01", "c02"}    # none the raters have already rated


def test_compare_lists_disagreements_without_the_key(tmp_path):
    prof = replace(RS.PROFILES["v2-cal1"], review_dir=tmp_path / "cal", key_path=tmp_path / "absent.json")
    a, b = tmp_path / "alice.csv", tmp_path / "bob.csv"
    _write_ratings(a, {"item001": (3, 3, 4, 4, 5), "item002": (2, 2, 3, 3, 5)})
    _write_ratings(b, {"item001": (3, 3, 3, 3, 3), "item002": (2, 2, 3, 3, 4)})
    out = RS.compare([a, b], prof)                                # the key file does not exist: never read
    assert out["items"] == 2
    assert out["discuss"] == [{"item": "item001", "fields": {"behaviour_same": [5, 3]}}]
    assert out["fields"]["a_readability"]["exact_agreement"] == 1.0
    assert out["fields"]["behaviour_same"]["distribution_1_to_5"] == [[0, 0, 0, 0, 2], [0, 0, 1, 1, 0]]
    assert out["versions_rated_identically"] == [0, 1]
    md = (prof.review_dir / "compare.md").read_text(encoding="utf-8")
    assert "item001: behaviour_same 5 vs 3" in md and "alice" in md and "bob" in md
