import sys
from pathlib import Path

from src.common.corpus import corpus_key, is_test_or_migration, iter_python_files, normalise_path
from src.data_prep.auto_oracle import AutoOracle, ChunkRunner, _strip_raw_prefix


def test_every_tool_path_form_maps_to_one_key(tmp_path, monkeypatch):
    raw = tmp_path / "data" / "raw"
    f = raw / "Django" / "django" / "db.py"
    f.parent.mkdir(parents=True)
    f.write_text("x = 1\n")
    monkeypatch.chdir(tmp_path)
    forms = [str(f), "data/raw/Django/django/db.py", "./data/raw/Django/django/db.py", "Django/django/db.py"]
    assert {corpus_key(p, raw) for p in forms} == {"django/django/db.py"}
    assert {corpus_key(p, raw, lower=False) for p in forms[:3]} == {"Django/django/db.py"}
    assert normalise_path("C:\\x\\data\\raw\\Django\\a.py") == "django/a.py"


def test_strip_raw_prefix_keeps_case():
    assert _strip_raw_prefix("data/raw/BeautifulSoup4/bs4/x.py") == "BeautifulSoup4/bs4/x.py"
    assert _strip_raw_prefix("scipy/a.py") == "scipy/a.py"


def test_test_files_and_vendor_dirs_are_skipped(tmp_path):
    for rel in ("pkg/a.py", "pkg/tests/t.py", "pkg/test_b.py", "pkg/migrations/0001.py",
                ".git/hooks/h.py", "pkg/__pycache__/c.py", "pkg/latest.py"):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("")
    names = sorted(str(p.relative_to(tmp_path)).replace("\\", "/")
                   for p in iter_python_files(tmp_path, include_tests=False))
    assert names == ["pkg/a.py", "pkg/latest.py"]
    assert is_test_or_migration("django/tests/x.py") and not is_test_or_migration("numpy/testing/utils.py")


def test_chunk_runner_splits_timed_out_chunks():
    # the "tool" sleeps only for a file named slow.py: the chunk times out, is halved, and
    # every other file is still analysed
    script = "import sys,time; fs=sys.argv[1:]; time.sleep(5 if any('slow' in f for f in fs) else 0); print(len(fs))"
    runner = ChunkRunner(timeout=2, workers=2, name="fake")
    files = [Path(f"f{i}.py") for i in range(7)] + [Path("slow.py")]
    out = runner.run(files, 8, lambda fs: [sys.executable, "-c", script, *fs], lambda t: [int(t)] if t.strip() else [])
    assert sum(out) == 7
    assert runner.stats["file_timeouts"] == 1 and runner.stats["chunk_splits"] >= 1


def test_radon_skips_class_aggregates_and_keeps_methods(tmp_path):
    repo = tmp_path / "raw" / "r"
    repo.mkdir(parents=True)
    branches = "\n".join(f"        if x == {i}:\n            return {i}" for i in range(20))
    (repo / "m.py").write_text(f"class C:\n    def big(self, x):\n{branches}\n        return -1\n")
    oracle = AutoOracle(tmp_path / "raw", tmp_path / "labels", cc_threshold=15, workers=1)
    recs = oracle.run_radon(repo)
    cc = [r for r in recs if r.smell_type == "Complex Method"]
    assert len(cc) == 1 and cc[0].method_name == "big" and cc[0].class_name == "C"
    assert cc[0].file_path == "r/m.py" and cc[0].line_number == 2
