#!/usr/bin/env python3
"""
Nodus - Architecture-Aware Multi-Agent System for Repository-Level Refactoring
Large-Scale Dataset Fetcher (src/data_prep/fetch_repo.py) - Phase 4

Clones industry-standard open-source Python repositories (django, numpy, scipy,
requests, BeautifulSoup4) into data/raw/ using shallow clones (--depth 1) to conserve
SSD storage and network bandwidth on resource-constrained hardware (e.g. RTX 5060 laptops).
Includes fallback to streaming ZIP extraction and resilient error handling.

Reproducibility
  * After fetching, the exact commit of every git checkout is written to
    data/raw/repos.lock.json; ``--from-lock`` re-creates exactly that corpus later.
  * ``--pysmell-subjects`` checks out the projects analysed by PySmell at the *exact*
    releases PySmell used (django 1.8.2, numpy 1.9.2, ...) into data/raw/pysmell@<subject>/
    so its line-level labels can be applied (label_mapper.py --use-pysmell).
"""

import argparse
import io
import json
import logging
import subprocess
import os
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import quote

import requests
from tqdm import tqdm

try:
    import git
    GIT_AVAILABLE = True
except ImportError:
    GIT_AVAILABLE = False

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("nodus.fetch_repo")

# Large-scale repositories configuration for Phase 4
PHASE4_REPOSITORIES = {
    "django": {
        "repo_id": "django/django",
        "git_url": "https://github.com/django/django.git",
        "zip_url": "https://github.com/django/django/archive/refs/heads/main.zip",
        "default_branch": "main",
        "target_dir": "django",
        "description": "High-level Python web framework",
    },
    "numpy": {
        "repo_id": "numpy/numpy",
        "git_url": "https://github.com/numpy/numpy.git",
        "zip_url": "https://github.com/numpy/numpy/archive/refs/heads/main.zip",
        "default_branch": "main",
        "target_dir": "numpy",
        "description": "Fundamental package for scientific computing with Python",
    },
    "scipy": {
        "repo_id": "scipy/scipy",
        "git_url": "https://github.com/scipy/scipy.git",
        "zip_url": "https://github.com/scipy/scipy/archive/refs/heads/main.zip",
        "default_branch": "main",
        "target_dir": "scipy",
        "description": "Fundamental algorithms for scientific computing in Python",
    },
    "requests": {
        "repo_id": "psf/requests",
        "git_url": "https://github.com/psf/requests.git",
        "zip_url": "https://github.com/psf/requests/archive/refs/heads/main.zip",
        "default_branch": "main",
        "target_dir": "requests",
        "description": "Simple, yet elegant, HTTP library for Python",
    },
    "BeautifulSoup4": {
        "repo_id": "wention/BeautifulSoup4",
        "git_url": "https://github.com/wention/BeautifulSoup4.git",
        "zip_url": "https://github.com/wention/BeautifulSoup4/archive/refs/heads/master.zip",
        "default_branch": "master",
        "target_dir": "BeautifulSoup4",
        "description": "Screen-scraping library for HTML/XML parsing",
    },
}

# Legacy benchmark repositories from Phases 1-3
LEGACY_REPOSITORIES = {
    "SmellyCodeDataset": {
        "repo_id": "HRI-EU/SmellyCodeDataset",
        "git_url": "https://github.com/HRI-EU/SmellyCodeDataset.git",
        "zip_url": "https://github.com/HRI-EU/SmellyCodeDataset/archive/refs/heads/main.zip",
        "default_branch": "main",
        "target_dir": "SmellyCodeDataset",
        "description": "Annotated benchmark dataset for code smells",
    },
    "PySmell": {
        "repo_id": "chenzhifei731/Pysmell",
        "git_url": "https://github.com/chenzhifei731/Pysmell.git",
        "zip_url": "https://github.com/chenzhifei731/Pysmell/archive/refs/heads/master.zip",
        "default_branch": "master",
        "target_dir": "PySmell",
        "description": "Metric-based Python code smell benchmark",
    },
}


# Subjects of the PySmell study at the releases their CSVs were computed on.
PYSMELL_SUBJECTS = {
    "django": ("https://github.com/django/django.git", "1.8.2"),
    "numpy": ("https://github.com/numpy/numpy.git", "v1.9.2"),
    "scipy": ("https://github.com/scipy/scipy.git", "v0.16.0b2"),
    "matplotlib": ("https://github.com/matplotlib/matplotlib.git", "v1.4.3"),
    "tornado": ("https://github.com/tornadoweb/tornado.git", "v4.2.0"),
    "ipython": ("https://github.com/ipython/ipython.git", "rel-3.1.0"),
    "nltk": ("https://github.com/nltk/nltk.git", "3.0.2"),
    "boto": ("https://github.com/boto/boto.git", "2.38.0"),
    "ansible": ("https://github.com/ansible/ansible.git", "v1.9.2-0.1.rc1"),
}
LOCK_FILE = "repos.lock.json"


def _git(args: List[str], cwd: Optional[Path] = None) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True).stdout.strip()


def clone_at_ref(url: str, ref: str, dest: Path) -> bool:
    """Shallow clone of one tag / branch / commit into ``dest`` (skipped if already present)."""
    if dest.exists() and any(dest.rglob("*.py")):
        logger.info(f"{dest.name} already present - skipping.")
        return True
    dest.mkdir(parents=True, exist_ok=True)
    try:
        _git(["init", "-q"], dest)
        _git(["remote", "add", "origin", url], dest)
        _git(["fetch", "-q", "--depth", "1", "origin", ref], dest)
        _git(["checkout", "-q", "FETCH_HEAD"], dest)
        logger.info(f"Checked out {url}@{ref} into {dest}")
        return True
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        logger.error(f"Could not fetch {url}@{ref}: {getattr(e, 'stderr', e)}")
        shutil.rmtree(dest, ignore_errors=True)     # never leave a half-initialised checkout behind
        return False


def write_lock(raw_dir: Path) -> Path:
    """Records url + exact commit of every git checkout under data/raw."""
    lock = {}
    for d in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        if not (d / ".git").exists():
            lock[d.name] = {"url": None, "commit": None, "note": "not a git checkout (ZIP or manual)"}
            continue
        try:
            url = _git(["remote", "get-url", "origin"], d)
        except subprocess.CalledProcessError:
            url = None
        try:
            lock[d.name] = {"url": url, "commit": _git(["rev-parse", "HEAD"], d)}
        except subprocess.CalledProcessError:
            lock[d.name] = {"url": url, "commit": None}
    path = raw_dir / LOCK_FILE
    path.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    logger.info(f"Wrote corpus lock file {path}")
    return path


def download_file_stream(url: str, dest_path: Path, timeout: int = 60) -> bool:
    """
    Downloads a remote file with chunked streaming and progress tracking.
    Uses an 8KB chunk size to keep memory usage minimal.
    """
    try:
        response = requests.get(url, stream=True, timeout=timeout)
        response.raise_for_status()
        total_size = int(response.headers.get("content-length", 0))

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(dest_path, "wb") as f, tqdm(
            desc=dest_path.name,
            total=total_size,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            leave=False,
        ) as bar:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))
        return True
    except Exception as e:
        logger.warning(f"Failed to stream download {url}: {e}")
        return False


def clone_repository(
    name: str,
    config: dict,
    raw_dir: Path,
    shallow: bool = True
) -> Optional[Path]:
    """
    Clones a GitHub repository to data/raw/<target_dir> using GitPython with --depth 1.
    If GitPython or git clone encounters issues, falls back to streaming ZIP archive extraction.
    Skips cloning if the repository already exists on disk.
    """
    dest_path = raw_dir / config["target_dir"]

    # Verify if already cloned and contains files
    if dest_path.exists() and any(dest_path.glob("*.py")):
        py_count = len(list(dest_path.rglob("*.py")))
        logger.info(
            f"Repository '{name}' ({config['repo_id']}) already present in {dest_path} "
            f"({py_count} Python files). Skipping clone."
        )
        return dest_path

    logger.info(f"Acquiring repository '{name}' ({config['repo_id']})...")
    dest_path.mkdir(parents=True, exist_ok=True)

    # Strategy 1: Git clone with --depth 1 shallow clone
    if GIT_AVAILABLE:
        try:
            logger.info(f"Cloning {config['git_url']} (shallow={shallow}) into {dest_path}...")
            clone_kwargs = {"depth": 1} if shallow else {}
            
            # Pass branch if specified, otherwise git clones remote default branch
            branch = config.get("default_branch")
            if branch:
                git.Repo.clone_from(
                    config["git_url"],
                    str(dest_path),
                    branch=branch,
                    **clone_kwargs,
                )
            else:
                git.Repo.clone_from(
                    config["git_url"],
                    str(dest_path),
                    **clone_kwargs,
                )

            py_count = len(list(dest_path.rglob("*.py")))
            logger.info(f"Successfully cloned '{name}' ({py_count} Python files).")
            return dest_path
        except Exception as e:
            logger.warning(
                f"Git clone failed for {name} ({config['git_url']}): {e}. "
                f"Attempting fallback to ZIP archive..."
            )

    # Strategy 2: Download and extract zip archive in streaming chunks
    try:
        zip_url = config.get("zip_url")
        if not zip_url:
            raise ValueError(f"No zip_url configured for repository '{name}'.")

        logger.info(f"Downloading ZIP archive from {zip_url}...")
        resp = requests.get(zip_url, stream=True, timeout=120)
        resp.raise_for_status()

        dest_root = dest_path.resolve()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
            root_prefix = z.namelist()[0]
            for member in z.namelist():
                if member == root_prefix:
                    continue
                rel_name = member[len(root_prefix):]
                if not rel_name:
                    continue
                target_file = (dest_path / rel_name).resolve()
                if dest_root not in target_file.parents and target_file != dest_root:
                    logger.warning(f"Skipping unsafe archive member {member!r} (path traversal)")
                    continue
                if member.endswith("/"):
                    target_file.mkdir(parents=True, exist_ok=True)
                else:
                    target_file.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(member) as src, open(target_file, "wb") as dst:
                        shutil.copyfileobj(src, dst)

        py_count = len(list(dest_path.rglob("*.py")))
        logger.info(f"Successfully extracted ZIP archive for '{name}' ({py_count} Python files).")
        return dest_path
    except Exception as e:
        logger.error(f"Failed to acquire repository '{name}' via both Git and ZIP: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Nodus Large-Scale Dataset Fetcher (Phase 4)"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Root path to data directory (default: 'data').",
    )
    parser.add_argument(
        "--repos",
        nargs="+",
        default=["django", "numpy", "scipy", "requests", "BeautifulSoup4"],
        help="List of repositories to clone (default: django numpy scipy requests BeautifulSoup4).",
    )
    parser.add_argument(
        "--skip-clone",
        action="store_true",
        help="Skip cloning stage if repositories are already acquired.",
    )
    parser.add_argument(
        "--no-shallow",
        action="store_true",
        help="Perform full git clone rather than shallow clone (WARNING: requires large SSD space).",
    )
    parser.add_argument(
        "--include-legacy",
        action="store_true",
        help="Also ensure legacy benchmark datasets (PySmell, SmellyCodeDataset) are acquired.",
    )
    parser.add_argument(
        "--pysmell-subjects",
        nargs="*",
        default=None,
        help="Check out PySmell subjects at their PySmell release tags (names, or 'all').",
    )
    parser.add_argument(
        "--from-lock",
        action="store_true",
        help="Re-create the corpus at the exact commits recorded in data/raw/repos.lock.json.",
    )
    args = parser.parse_args()

    base_data = Path(args.data_dir).resolve()
    raw_dir = base_data / "raw"
    labels_dir = base_data / "labels"

    raw_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    logger.info("===========================================================")
    logger.info("Nodus Large-Scale Corpus Ingestion - Phase 4")
    logger.info(f"Destination raw folder: {raw_dir}")
    logger.info(f"Shallow cloning enabled: {not args.no_shallow}")
    logger.info("===========================================================")

    active_repos: Dict[str, dict] = {}
    for r_name in args.repos:
        if r_name in PHASE4_REPOSITORIES:
            active_repos[r_name] = PHASE4_REPOSITORIES[r_name]
        elif r_name in LEGACY_REPOSITORIES:
            active_repos[r_name] = LEGACY_REPOSITORIES[r_name]
        else:
            logger.warning(f"Unknown repository key '{r_name}'. Skipping.")

    if args.include_legacy:
        for r_name, r_cfg in LEGACY_REPOSITORIES.items():
            if r_name not in active_repos:
                active_repos[r_name] = r_cfg

    if args.from_lock:
        lock = json.loads((raw_dir / LOCK_FILE).read_text(encoding="utf-8"))
        for name, entry in lock.items():
            if entry.get("url") and entry.get("commit"):
                clone_at_ref(entry["url"], entry["commit"], raw_dir / name)
        args.skip_clone = True

    if args.pysmell_subjects is not None:
        names = list(PYSMELL_SUBJECTS) if not args.pysmell_subjects or "all" in args.pysmell_subjects \
            else args.pysmell_subjects
        for subj in names:
            if subj not in PYSMELL_SUBJECTS:
                logger.warning(f"Unknown PySmell subject '{subj}'")
                continue
            url, tag = PYSMELL_SUBJECTS[subj]
            clone_at_ref(url, tag, raw_dir / f"pysmell@{subj}")

    if not args.skip_clone:
        for name, cfg in active_repos.items():
            clone_repository(
                name=name,
                config=cfg,
                raw_dir=raw_dir,
                shallow=not args.no_shallow,
            )

    # Summarize discovered Python sources
    py_files = list(raw_dir.rglob("*.py"))
    logger.info("=== Dataset Ingestion Summary ===")
    logger.info(f"Total Python files currently in {raw_dir}: {len(py_files)}")
    for repo_dir in sorted([d for d in raw_dir.iterdir() if d.is_dir()]):
        count = len(list(repo_dir.rglob("*.py")))
        logger.info(f"  - {repo_dir.name:<25}: {count} Python files")
    write_lock(raw_dir)
    logger.info("Repo fetch stage completed successfully.")


if __name__ == "__main__":
    main()
