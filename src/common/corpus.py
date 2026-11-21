"""
Corpus path conventions shared by the oracle, the graph converter and the label mapper.

Every label and every graph is keyed by its path *relative to data/raw*, lower-cased, with
forward slashes (``django/django/db/models/base.py``). Tools report paths in different forms
(absolute, relative to the working directory, Windows drive letters); ``corpus_key`` maps all of
them to that one key so labels cannot silently miss their graph.
"""
from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Iterator, Optional

# directories that never contain corpus source
SKIP_DIRS = frozenset({
    ".git", "__pycache__", ".smellcheck-cache", ".tox", ".nox", ".eggs", "build", "dist",
    "venv", ".venv", "env", "site-packages", "node_modules",
})

_RAW_MARKER = re.compile(r"^(?:.*/)?data/raw/", re.IGNORECASE)


def normalise_path(p: str, lower: bool = True) -> str:
    """Forward slashes, no drive letter, no ``data/raw/`` prefix, no outer slashes; lower-cased
    unless ``lower=False`` (the oracle CSV keeps the real case, matching is case-insensitive)."""
    p = str(p).strip().replace("\\", "/")
    p = re.sub(r"^[a-zA-Z]:", "", p)
    p = re.sub(r"/+", "/", p)
    while p.startswith("./"):
        p = p[2:]
    p = _RAW_MARKER.sub("", p.lower() if lower else p)
    return p.strip("/")


def corpus_key(path: str | Path, raw_dir: Optional[Path] = None, cwd: Optional[Path] = None,
               lower: bool = True) -> str:
    """Corpus key of a path reported by any tool (absolute, cwd-relative or raw-relative).

    Pure string arithmetic (no ``Path.resolve``): on WSL's /mnt/c every resolve is several 9P
    round trips, which made mapping ~50k Smellcheck findings take tens of minutes."""
    return _corpus_key(str(path), str(raw_dir) if raw_dir is not None else "",
                       str(cwd) if cwd is not None else os.getcwd(), lower)


@lru_cache(maxsize=200_000)
def _corpus_key(path: str, raw_dir: str, cwd: str, lower: bool) -> str:
    if raw_dir:
        raw = os.path.normpath(os.path.abspath(raw_dir))
        cand = path if os.path.isabs(path) else os.path.join(cwd, path)
        cand = os.path.normpath(cand)
        if cand == raw or cand.startswith(raw + os.sep):
            return normalise_path(os.path.relpath(cand, raw), lower)
    return normalise_path(path, lower)


def is_test_or_migration(rel: str) -> bool:
    r = normalise_path(rel)
    name = r.rsplit("/", 1)[-1]
    return ("/tests/" in f"/{r}" or "/test/" in f"/{r}"
            or name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py"
            or name == "tests.py" or "/migrations/" in f"/{r}")


def iter_python_files(root: Path, include_tests: bool = True, raw_dir: Optional[Path] = None) -> Iterator[Path]:
    """Sorted ``*.py`` files under ``root``, skipping tool/vendor directories."""
    root = Path(root)
    if root.is_file():
        yield root
        return
    base = raw_dir or root
    for f in sorted(root.rglob("*.py")):
        rel_parts = f.relative_to(root).parts
        if any(part in SKIP_DIRS for part in rel_parts[:-1]):
            continue
        if not include_tests and is_test_or_migration(corpus_key(f, base)):
            continue
        if f.is_file():
            yield f
