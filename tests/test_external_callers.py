"""Cross-file caller check (verification.external_breaks)."""

from src.api.verification import external_breaks

CORE = '''def run(task, retries=1, *, verbose=False):
    return _helper(task) * retries


def _helper(x):
    return len(x)


def unused(a):
    return a


class Engine:
    def __init__(self, name):
        self.name = name

    def start(self, speed, mode="fast"):
        return (self.name, speed, mode)

    @classmethod
    def make(cls, name):
        return cls(name)
'''

APP = '''from pkg.core import run, _helper
from pkg import Engine
import pkg.core as core


def get():
    return None


def main():
    run("t", retries=3)
    _helper("abc")
    e = Engine("x")
    e.start(5, mode="slow")
    core.run("u")
    Engine.make("y")
    obj = get()
    obj.start(1)


class Turbo(Engine):
    def boost(self):
        return self.start(9)
'''

PROJECT = {"pkg/__init__.py": "from .core import Engine, run\n", "pkg/core.py": CORE, "pkg/app.py": APP}


def check(patched):
    return external_breaks(PROJECT, "pkg/core.py", CORE, patched)


def test_unchanged_module_has_callers_and_no_breaks():
    r = check(CORE)
    assert r["breaks"] == [] and r["external_callers"] >= 10 and r["files"] == 2
    assert r["resolved"] < r["external_callers"]          # obj.start(1): counted, not resolvable


def test_removed_name_imported_elsewhere():
    r = check(CORE.replace("def run(task", "def execute(task"))
    text = "\n".join(r["breaks"])
    assert "pkg/app.py:1 imports 'run'" in text            # the import site
    assert "pkg/__init__.py:1" in text                     # the re-export
    assert "core.run('u')" in text                         # module-alias call


def test_renamed_keyword_used_by_caller_in_another_file():
    r = check(CORE.replace('def start(self, speed, mode="fast")', 'def start(self, speed, style="fast")')
              .replace("(self.name, speed, mode)", "(self.name, speed, style)"))
    assert len(r["breaks"]) == 1 and "e.start(5, mode='slow')" in r["breaks"][0]
    assert r["breaks"][0].startswith("pkg/app.py:14 ")


def test_private_helper_used_from_another_file():
    r = check(CORE.replace("_helper", "_count"))
    assert any("'_helper'" in b for b in r["breaks"])


def test_compatible_change_passes():
    r = check(CORE.replace("*, verbose=False", "*, verbose=False, dry_run=False")
              .replace('def start(self, speed, mode="fast")', 'def start(self, speed, mode="fast", gear=1)'))
    assert r["breaks"] == []


def test_unused_name_may_change():
    r = check(CORE.replace("def unused(a):\n    return a\n", ""))
    assert r["breaks"] == []


def test_unresolvable_receiver_counted_not_flagged():
    # one more required parameter: e.start(5, mode=...) and Turbo's self.start(9) break,
    # obj.start(1) (unknown receiver) is not flagged
    r = check(CORE.replace('def start(self, speed, mode="fast")', 'def start(self, speed, gear, mode="fast")'))
    lines = sorted(b.split(" ")[0] for b in r["breaks"])
    assert lines == ["pkg/app.py:14", "pkg/app.py:23"], r["breaks"]
    assert r["external_callers"] > r["resolved"]


def test_constructor_and_classmethod_signatures():
    r = check(CORE.replace("def __init__(self, name):", "def __init__(self, name, owner):"))
    assert any('Engine(\'x\')' in b for b in r["breaks"])
    r = check(CORE.replace("def make(cls, name):", "def make(cls, name, size):"))
    assert any("Engine.make('y')" in b for b in r["breaks"])


def test_single_file_trivially_passes():
    assert external_breaks({}, "m.py", CORE, "") == {"external_callers": 0, "resolved": 0, "breaks": [], "files": 0}
