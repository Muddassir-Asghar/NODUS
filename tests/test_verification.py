"""Patch verification (src/api/verification.py)."""
import sys
import textwrap

from src.api import verification as v

LONG = "def big(a):\n" + "".join(f"    a = a + {i}\n" for i in range(70)) + "    return a\n"


def test_interface_removed_and_incompatible_signatures():
    old = "def f(a, b=1): pass\nclass C:\n    def m(self, x): pass\n"
    new = "def f(a, b, c): pass\nclass C:\n    pass\n"
    ch = v.interface_changes(old, new)
    assert ch["removed"] == ["C.m"]
    assert any(c.startswith("f (") and "new required parameter" in c for c in ch["changed"])


def test_interface_allows_added_optional_params_and_private_helpers():
    old = "def f(a): pass\n"
    new = "def _helper(x): return x\ndef f(a, b=None): return _helper(a)\n"
    assert v.interface_changes(old, new) == {"removed": [], "changed": []}


def test_smell_delta_resolved_and_introduced():
    split = "def _part(a):\n    return a + 1\n\ndef big(a):\n    return _part(a)\n"
    d = v.smell_delta(LONG, split, target="big")
    assert d["resolved"] == ["Long Method @ big"] and d["resolution_rate"] == 1.0
    worse = "def big(a, b, c, d, e, f):\n    return a\n"
    d2 = v.smell_delta(LONG, worse, target="big")
    assert "Long Parameter List @ big" in d2["introduced"]


def test_verify_patch_without_tests_reports_not_checked():
    r = v.verify_patch(LONG, "def big(a):\n    return a + sum(range(70))\n", target="big")
    assert r["verified"] and r["behaviour"] == "not_checked" and r["interface_preserved"]


def test_tests_detect_regression(tmp_path, monkeypatch):
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "mod.py").write_text("def add(a, b):\n    return a + b\n")
    (proj / "check.py").write_text(textwrap.dedent("""
        import sys, mod
        sys.exit(0 if mod.add(2, 3) == 5 else 1)
    """))
    monkeypatch.setenv("NODUS_TEST_CMD", f"{sys.executable} check.py")
    ok = v.verify_patch("def add(a, b):\n    return a + b\n", "def add(a, b):\n    return b + a\n",
                        test_root=proj, rel="mod.py")
    bad = v.verify_patch("def add(a, b):\n    return a + b\n", "def add(a, b):\n    return a - b\n",
                         test_root=proj, rel="mod.py")
    assert ok["behaviour"] == "pass" and ok["verified"]
    assert bad["behaviour"] == "regression" and not bad["verified"]
    assert (proj / "mod.py").read_text().endswith("a + b\n")     # original untouched
