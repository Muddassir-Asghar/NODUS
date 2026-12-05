"""
Nodus - Docker sandbox for behaviour checks (src/sandbox/docker_runner.py).

A patch is judged by running the project's tests (or the frozen characterization cases) on the
original and on the patched code. That code is untrusted (LLM output, uploads, GitHub imports), so
it runs in a container with no network, a read-only root, dropped capabilities and hard limits:

  images      nodus-sandbox:<python>-<rev>  pytest / pytest-timeout / coverage (docker/Dockerfile.sandbox)
              nodus-sandbox-dep:<hash>      + the project's declared dependencies, wheels only
                                            (no setup.py of any dependency runs; network only here)
  workspace   NODUS_SANDBOX_DIR/clean/<content hash>   one clean copy per project version
              NODUS_SANDBOX_DIR/runs/<id>              per run: hard-linked copy (cp -al); the patched
                                                       file is unlinked and rewritten, so the clean copy
                                                       is never touched; mounted read-only
  container   --network none --read-only --tmpfs /tmp --memory 2g --cpus 2 --pids-limit 256
              --cap-drop ALL --security-opt no-new-privileges --user 10001:10001

Verdict (project tests): original fails -> inconclusive; both pass -> pass; original passes and
patched fails -> regression; any timeout -> error. The project itself is never pip-installed: its
source root is on PYTHONPATH, so the patched copy is the code that runs.

``NODUS_SANDBOX=none`` falls back to the in-place subprocess runner of verification.py, only with
``NODUS_ALLOW_UNSANDBOXED=1`` and only for trusted code (never uploads or GitHub imports).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from src.agents.schemas import BehaviourRun

logger = logging.getLogger("nodus.sandbox")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = PROJECT_ROOT / "docker" / "Dockerfile.sandbox"
BASE_IMAGE_REVISION = 1
DEFAULT_PYTHON = "3.13"
LABEL = "nodus.sandbox=1"
IGNORE_DIRS = {".git", "venv", ".venv", "node_modules", "__pycache__", "data", "logs", ".pytest_cache",
               ".mypy_cache", ".tox", ".nox", "build", "dist", ".eggs"}
COMPILED_SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".pyx", ".pxd", ".f", ".f90", ".rs", ".cu"}
MAX_OUTPUT_CHARS = 200_000
TAIL_CHARS = 1500
# rerun a failing patched suite once before calling it a regression (NODUS_CONFIRM_REGRESSIONS=0: off)
CONFIRM_REGRESSIONS = os.environ.get("NODUS_CONFIRM_REGRESSIONS", "1") != "0"
BUILD_TIMEOUT = 900


def sandbox_dir() -> Path:
    return Path(os.environ.get("NODUS_SANDBOX_DIR", "~/.cache/nodus/sandbox")).expanduser()


def sandbox_mode() -> str:
    mode = os.environ.get("NODUS_SANDBOX", "docker").strip().lower()
    return mode if mode in ("docker", "none") else "docker"


def unsandboxed_allowed() -> bool:
    return os.environ.get("NODUS_ALLOW_UNSANDBOXED", "0").strip() == "1"


class SandboxError(RuntimeError):
    """The sandbox could not run (Docker unavailable, base image build failed, ...)."""


class SandboxUnsupported(SandboxError):
    """The project cannot be sandboxed in this iteration (compiled extension modules)."""


# ------------------------------------------------------------------------------------------
# test specification
# ------------------------------------------------------------------------------------------
@dataclass
class TestSpec:
    """How to run a project's tests in the sandbox.

    ``pytest_args`` are relative to the project root (the container's /workspace);
    ``source_root`` is put on PYTHONPATH (e.g. "src" for src/ layouts, "." otherwise)."""
    __test__ = False                                  # not a pytest test class

    pytest_args: List[str]
    source_root: str = "."
    per_test_timeout: int = 60
    extras: Tuple[str, ...] = ()                      # pyproject optional-dependencies / dependency-groups
    requirement_files: Tuple[str, ...] = ()           # extra requirements files, relative to the root
    writable_workspace: bool = False
    python: str = DEFAULT_PYTHON
    command: str = ""                                 # the original command (used by the fallback runner)

    @classmethod
    def from_command(cls, cmd: str, **kw) -> "TestSpec":
        """Parse a NODUS_TEST_CMD such as ``env PYTHONPATH=src python -m pytest -q -x tests/a.py``."""
        argv = shlex.split(cmd)
        source_root = "."
        i = 0
        if argv and argv[0] == "env":
            i = 1
        while i < len(argv) and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", argv[i]):
            k, v = argv[i].split("=", 1)
            if k == "PYTHONPATH":
                source_root = v.split(os.pathsep)[0] or "."
            i += 1
        rest = argv[i:]
        if "pytest" in rest:
            args = rest[rest.index("pytest") + 1:]
        elif rest and Path(rest[0]).name.startswith("pytest"):
            args = rest[1:]
        else:
            raise ValueError(f"not a pytest command: {cmd!r}")
        # flags the sandbox sets itself
        args = [a for j, a in enumerate(args)
                if not (a in ("-p",) and j + 1 < len(args) and args[j + 1] == "no:cacheprovider")
                and a != "no:cacheprovider" and not a.startswith("--basetemp") and not a.startswith("--timeout")]
        return cls(pytest_args=args, source_root=source_root, command=cmd, **kw)

    def container_argv(self) -> List[str]:
        return ["python", "-m", "pytest", *self.pytest_args, "-p", "no:cacheprovider",
                "--basetemp=/tmp/pytest", f"--timeout={int(self.per_test_timeout)}"]

    def display(self) -> str:
        return " ".join(shlex.quote(a) for a in self.container_argv())


# ------------------------------------------------------------------------------------------
# docker plumbing
# ------------------------------------------------------------------------------------------
_docker_ok: Tuple[float, bool] = (0.0, False)
_lock = threading.Lock()


def _docker(args: Sequence[str], timeout: float = 60, input_text: Optional[str] = None) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          timeout=timeout, input=input_text)


def docker_available(ttl: float = 30.0) -> bool:
    global _docker_ok
    now = time.time()
    if now - _docker_ok[0] < ttl:
        return _docker_ok[1]
    try:
        ok = shutil.which("docker") is not None and _docker(["info", "--format", "{{.ServerVersion}}"], 20).returncode == 0
    except (OSError, subprocess.SubprocessError):
        ok = False
    _docker_ok = (now, ok)
    return ok


def image_exists(tag: str) -> bool:
    try:
        return _docker(["image", "inspect", tag], 30).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def base_image_tag(python: str = DEFAULT_PYTHON) -> str:
    return f"nodus-sandbox:{python}-{BASE_IMAGE_REVISION}"


def ensure_base_image(python: str = DEFAULT_PYTHON) -> str:
    tag = base_image_tag(python)
    with _lock:
        if image_exists(tag):
            return tag
        logger.info(f"building sandbox base image {tag}")
        p = _docker(["build", "-f", str(DOCKERFILE), "--build-arg", f"PYTHON={python}", "-t", tag,
                     str(DOCKERFILE.parent)], BUILD_TIMEOUT)
        if p.returncode != 0:
            raise SandboxError(f"building {tag} failed:\n{p.stdout[-3000:]}")
    return tag


def sandbox_status() -> Dict[str, object]:
    """For /health: Docker reachable and the base image present."""
    mode = sandbox_mode()
    if mode == "none":
        return {"mode": "none", "available": unsandboxed_allowed(), "docker": None,
                "note": "unsandboxed subprocess runner" + ("" if unsandboxed_allowed() else
                                                           " (disabled: NODUS_ALLOW_UNSANDBOXED is not 1)")}
    ok = docker_available()
    tag = base_image_tag()
    present = ok and image_exists(tag)
    return {"mode": "docker", "available": ok, "docker": ok, "base_image": tag, "base_image_present": present}


# ------------------------------------------------------------------------------------------
# dependencies
# ------------------------------------------------------------------------------------------
def _project_name(pyproject: Dict) -> str:
    return re.sub(r"[-_.]+", "-", str((pyproject.get("project") or {}).get("name", ""))).lower()


def _req_name(line: str) -> str:
    m = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", line)
    return re.sub(r"[-_.]+", "-", m.group(1)).lower() if m else ""


def dependency_requirements(project_root: Path, extras: Sequence[str] = (),
                            requirement_files: Sequence[str] = ()) -> Tuple[List[str], List[str]]:
    """(requirement lines, notes) declared by the project: ``[project].dependencies``,
    ``requirements.txt``, the named optional-dependency extras / dependency-groups and the named
    requirements files. Editable / local references (the project itself) are dropped."""
    notes: List[str] = []
    reqs: List[str] = []
    pyproject: Dict = {}
    pp = project_root / "pyproject.toml"
    if pp.exists():
        try:
            import tomllib
            pyproject = tomllib.loads(pp.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            notes.append(f"pyproject.toml unreadable: {e}")
    self_name = _project_name(pyproject)
    proj = pyproject.get("project") or {}
    optional = proj.get("optional-dependencies") or {}
    groups = pyproject.get("dependency-groups") or {}

    def add(line: str, origin: str, seen_groups: Tuple[str, ...] = ()) -> None:
        s = line.split("#", 1)[0].strip()
        if not s:
            return
        if s.startswith(("-e", "--editable", ".", "/", "file:")) or s.startswith("-r") or s.startswith("-c"):
            notes.append(f"{origin}: skipped '{s}' (local / nested reference; the project is never installed)")
            return
        if s.startswith("-"):
            notes.append(f"{origin}: skipped pip option '{s}'")
            return
        name = _req_name(s)
        if self_name and name == self_name:              # "requests[socks]" -> the socks extra
            for ex in re.findall(r"\[([^\]]*)\]", s)[:1]:
                for e in (x.strip() for x in ex.split(",")):
                    for d in optional.get(e, []):
                        add(d, f"{origin} -> extra '{e}'", seen_groups)
            return
        reqs.append(s)

    for d in proj.get("dependencies") or []:
        add(d, "pyproject dependencies")
    files = ["requirements.txt"] if (project_root / "requirements.txt").exists() else []
    files += [f for f in requirement_files if f not in files]
    for f in files:
        path = (project_root / f).resolve()
        if project_root.resolve() not in path.parents or not path.exists():
            notes.append(f"requirements file {f} not found")
            continue
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            add(line, f)

    def add_group(name: str, stack: Tuple[str, ...]) -> None:
        if name in stack:
            return
        for item in groups.get(name, []):
            if isinstance(item, dict) and "include-group" in item:
                add_group(item["include-group"], stack + (name,))
            elif isinstance(item, str):
                add(item, f"dependency-group '{name}'")

    for ex in extras:
        if ex in optional:
            for d in optional[ex]:
                add(d, f"extra '{ex}'")
        elif ex in groups:
            add_group(ex, ())
        else:
            notes.append(f"extra / group '{ex}' not declared")
    out: List[str] = []
    for r in reqs:
        if r not in out:
            out.append(r)
    return out, notes


@dataclass
class DependencyImage:
    tag: Optional[str]
    ok: bool
    error: str = ""
    requirements: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


_dep_failures: Dict[str, str] = {}


def _wheelhouse_digest(wheelhouse: Optional[Path]) -> str:
    if wheelhouse is None:
        return ""
    h = hashlib.sha1()
    for f in sorted(p for p in wheelhouse.rglob("*") if p.is_file()):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def ensure_dependency_image(project_root: Path, python: str = DEFAULT_PYTHON, extras: Sequence[str] = (),
                            requirement_files: Sequence[str] = (),
                            wheelhouse: Optional[Path] = None) -> DependencyImage:
    """The project's dependency image (built once per hash). With ``wheelhouse`` pip installs
    offline from that directory only (``--no-index --find-links``)."""
    base = ensure_base_image(python)
    reqs, notes = dependency_requirements(project_root, extras, requirement_files)
    if not reqs:
        return DependencyImage(base, True, requirements=[], notes=notes)
    pip_flags = ["--only-binary=:all:"] + (["--no-index", "--find-links", "/tmp/wheelhouse"] if wheelhouse else [])
    digest = hashlib.sha1(json.dumps([python, base, reqs, pip_flags, _wheelhouse_digest(wheelhouse)]).encode()).hexdigest()
    tag = f"nodus-sandbox-dep:{digest[:16]}"
    if digest in _dep_failures:
        return DependencyImage(None, False, _dep_failures[digest], reqs, notes)
    with _lock:
        if image_exists(tag):
            return DependencyImage(tag, True, requirements=reqs, notes=notes)
        with tempfile.TemporaryDirectory(prefix="nodus_depctx_") as tmp:
            ctx = Path(tmp)
            (ctx / "requirements.txt").write_text("\n".join(reqs) + "\n", encoding="utf-8")
            copy_wh = ""
            if wheelhouse:
                shutil.copytree(wheelhouse, ctx / "wheelhouse")
                copy_wh = "COPY wheelhouse /tmp/wheelhouse\n"
            (ctx / "Dockerfile").write_text(
                f"FROM {base}\nUSER root\nCOPY requirements.txt /tmp/nodus-requirements.txt\n{copy_wh}"
                f"RUN pip install {' '.join(pip_flags)} -r /tmp/nodus-requirements.txt "
                f"&& rm -rf /tmp/nodus-requirements.txt /tmp/wheelhouse\nUSER 10001:10001\n", encoding="utf-8")
            logger.info(f"building dependency image {tag} ({len(reqs)} requirement(s))")
            p = _docker(["build", "--label", LABEL, "-t", tag, str(ctx)], BUILD_TIMEOUT)
        if p.returncode != 0:
            err = _pip_error(p.stdout)
            _dep_failures[digest] = err
            return DependencyImage(None, False, err, reqs, notes)
    return DependencyImage(tag, True, requirements=reqs, notes=notes)


def _pip_error(output: str) -> str:
    lines = [ln for ln in output.splitlines() if "ERROR" in ln or "error:" in ln.lower()]
    msg = "\n".join(lines[-8:]) or output[-1500:]
    return ("dependency image build failed (wheels only, --only-binary=:all:):\n" + msg)[:TAIL_CHARS]


# ------------------------------------------------------------------------------------------
# workspace copies
# ------------------------------------------------------------------------------------------
def check_pure_python(project_root: Path) -> None:
    """Raise SandboxUnsupported for projects with compiled extension modules of their own."""
    for dirpath, dirnames, filenames in os.walk(project_root):
        dirnames[:] = [d for d in dirnames if d not in IGNORE_DIRS]
        for f in filenames:
            if Path(f).suffix.lower() in COMPILED_SUFFIXES:
                rel = Path(dirpath, f).relative_to(project_root)
                raise SandboxUnsupported(f"{project_root.name} has compiled extension sources ({rel}); only "
                                         "pure-Python projects can be tested in the sandbox in this iteration.")
    setup = project_root / "setup.py"
    if setup.exists() and re.search(r"\bext_modules\b|\bExtension\(", setup.read_text(encoding="utf-8", errors="replace")):
        raise SandboxUnsupported(f"{project_root.name}/setup.py builds extension modules; only pure-Python "
                                 "projects can be tested in the sandbox in this iteration.")


def _files(root: Path) -> List[Path]:
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORE_DIRS)
        out += [Path(dirpath, f) for f in sorted(filenames)]
    return out


_hash_memo: Dict[Tuple[str, Tuple], str] = {}
_frozen: Dict[str, str] = {}             # resolved root -> content hash (frozen roots only)


def freeze_root(root: Path) -> None:
    """Declare that a project root does not change for the rest of the process (the pinned corpus
    checkouts the benchmark uses). Its content hash is then computed once instead of re-walking
    and re-stat'ing every file on each run (about 70 s for django's 9,000 files on /mnt/c).
    Never use it for dashboard projects: their files change between requests."""
    _frozen.setdefault(str(Path(root).resolve()), "")


def content_hash(root: Path) -> str:
    rkey = str(Path(root).resolve())
    if _frozen.get(rkey):
        return _frozen[rkey]
    files = _files(root)
    stats = [(f, f.stat()) for f in files]
    stat_sig = tuple((str(f.relative_to(root)), s.st_size, s.st_mtime_ns) for f, s in stats)
    key = (rkey, stat_sig)
    if rkey in _frozen:
        digest = _hash_memo.get(key) or _content_digest(root, files)
        _hash_memo[key] = _frozen[rkey] = digest
        return digest
    if key in _hash_memo:
        return _hash_memo[key]
    _hash_memo[key] = _content_digest(root, files)
    return _hash_memo[key]


def _content_digest(root: Path, files: List[Path]) -> str:
    h = hashlib.sha256()
    for f in files:
        h.update(str(f.relative_to(root)).replace("\\", "/").encode() + b"\0")
        h.update(f.read_bytes() + b"\0")
    return h.hexdigest()


def clean_copy(project_root: Path) -> Tuple[Path, str]:
    """NODUS_SANDBOX_DIR/clean/<content hash>: created once per project version."""
    digest = content_hash(project_root)
    dst = sandbox_dir() / "clean" / digest[:24]
    if dst.exists():
        return dst, digest
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".tmp-{uuid.uuid4().hex}"
    shutil.copytree(project_root, tmp, ignore=lambda d, names: [n for n in names if n in IGNORE_DIRS])
    try:
        os.rename(tmp, dst)
    except OSError:                       # another request created it first
        shutil.rmtree(tmp, ignore_errors=True)
    return dst, digest


def run_key(request_id: Optional[str]) -> str:
    """A short, unique name for one request's run directories and containers: a readable prefix plus a
    hash of the WHOLE request id. Cutting the id instead (it was [:24] / [:32]) made different requests
    share a directory: 'bench-<case>-M-v2-...' and 'bench-<case>-M-v2-same-...' both became
    'bench-<case>-M-v2-', and concurrent runs then deleted each other's files (2026-12-05 dev run)."""
    rid = request_id or uuid.uuid4().hex
    return f"{rid[:20]}-{hashlib.sha256(rid.encode('utf-8')).hexdigest()[:12]}"


def make_run_dir(clean: Path, run_id: str, replacements: Dict[str, str], writable: bool = False) -> Path:
    """Per-run copy: hard links (cp -al) or, for a writable workspace, a full copy. Each replaced
    file is unlinked first, so the clean copy keeps its content."""
    runs = sandbox_dir() / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    dst = runs / run_id
    if dst.exists():
        shutil.rmtree(dst)
    flags = "-a" if writable else "-al"
    p = subprocess.run(["cp", flags, str(clean), str(dst)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0:
        raise SandboxError(f"cp {flags} failed: {p.stdout[-500:]}")
    for rel, text in replacements.items():
        path = (dst / rel).resolve()
        if dst.resolve() not in path.parents:
            raise SandboxError(f"replacement path escapes the run directory: {rel}")
        if path.exists() or path.is_symlink():
            path.unlink()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return dst


# ------------------------------------------------------------------------------------------
# container runs
# ------------------------------------------------------------------------------------------
@dataclass
class ContainerResult:
    returncode: Optional[int]
    output: str
    timed_out: bool
    duration_ms: float


def run_container(image: str, run_dir: Path, argv: Sequence[str], *, name: str, timeout: float,
                  source_root: str = ".", writable: bool = False, env: Optional[Dict[str, str]] = None,
                  workdir: str = "/workspace") -> ContainerResult:
    """Run ``argv`` in a hardened container with ``run_dir`` mounted at /workspace. The container
    is always removed; on timeout it is killed first."""
    src = "/workspace" if source_root in ("", ".") else f"/workspace/{source_root.strip('/')}"
    cmd = ["run", "--name", name, "--label", LABEL, "--network", "none", "--read-only",
           "--tmpfs", "/tmp:rw,noexec,nosuid,size=256m", "--memory", "2g", "--memory-swap", "2g",
           "--cpus", "2", "--pids-limit", "256", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
           "--user", "10001:10001", "-e", "HOME=/tmp", "-e", f"PYTHONPATH={src}",
           "-e", "COVERAGE_FILE=/tmp/.coverage", "-e", "PYTHONDONTWRITEBYTECODE=1",
           "-v", f"{run_dir}:/workspace:{'rw' if writable else 'ro'}", "-w", workdir]
    for k, v in (env or {}).items():
        cmd += ["-e", f"{k}={v}"]
    cmd += [image, *argv]
    t0 = time.perf_counter()
    timed_out = False
    try:
        p = subprocess.run(["docker", *cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                           timeout=timeout, errors="replace")
        rc, out = p.returncode, p.stdout or ""
    except subprocess.TimeoutExpired as e:
        timed_out = True
        rc = None
        raw = e.stdout or b""
        out = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
        out += f"\n[nodus] killed after {timeout:.0f}s"
        try:
            _docker(["kill", name], 30)
        except (OSError, subprocess.SubprocessError):
            pass
    finally:
        try:
            _docker(["rm", "-f", name], 30)
        except (OSError, subprocess.SubprocessError):
            pass
    return ContainerResult(rc, out[-MAX_OUTPUT_CHARS:], timed_out, (time.perf_counter() - t0) * 1000.0)


def failure_tail(output: str, limit: int = TAIL_CHARS) -> str:
    """The last pytest failure section (or the end of the output), at most ``limit`` chars."""
    m = list(re.finditer(r"^_{3,} .* _{3,}$", output, re.M))
    if m:
        section = output[m[-1].start():]
        summary = section.find("\n=")
        if summary > 0:
            section = section[:summary]
        return section[-limit:]
    return output[-limit:]


def cleanup_stale(max_age_s: float = 3600.0) -> Dict[str, int]:
    """Startup clean-up: containers labelled nodus.sandbox=1 and run directories older than max_age_s."""
    removed = {"containers": 0, "run_dirs": 0}
    if sandbox_mode() == "docker" and docker_available():
        try:
            p = _docker(["ps", "-aq", "--filter", f"label={LABEL}"], 30)
            ids = [i for i in p.stdout.split() if i]
            if ids:
                _docker(["rm", "-f", *ids], 60)
                removed["containers"] = len(ids)
        except (OSError, subprocess.SubprocessError):
            pass
    runs = sandbox_dir() / "runs"
    if runs.exists():
        now = time.time()
        for d in runs.iterdir():
            try:
                if now - d.stat().st_mtime > max_age_s:
                    shutil.rmtree(d, ignore_errors=True)
                    removed["run_dirs"] += 1
            except OSError:
                pass
    return removed


# ------------------------------------------------------------------------------------------
# project tests: original vs patched
# ------------------------------------------------------------------------------------------
_orig_cache: Dict[str, ContainerResult] = {}


def _orig_cache_path(key: str) -> Path:
    return sandbox_dir() / "cache" / f"orig-{key}.json"


def _cached_original(key: str) -> Optional[ContainerResult]:
    if key in _orig_cache:
        return _orig_cache[key]
    p = _orig_cache_path(key)
    if p.exists():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            _orig_cache[key] = ContainerResult(**d)
            return _orig_cache[key]
        except (ValueError, TypeError):
            return None
    return None


def _store_original(key: str, res: ContainerResult) -> None:
    _orig_cache[key] = res
    p = _orig_cache_path(key)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res.__dict__), encoding="utf-8")


def _verdict(before: ContainerResult, after: Optional[ContainerResult]) -> str:
    if before.timed_out or (after is not None and after.timed_out):
        return "error"
    if before.returncode != 0:
        return "inconclusive"
    if after is None:
        return "error"
    return "pass" if after.returncode == 0 else "regression"


def run_project_tests(project_root: Path, rel: str, original: str, patched: str, spec: TestSpec, *,
                      request_id: Optional[str] = None, attempt: int = 1,
                      extra_files: Optional[Dict[str, str]] = None, timeout: Optional[float] = None,
                      wheelhouse: Optional[Path] = None,
                      patched_files: Optional[Dict[str, str]] = None) -> BehaviourRun:
    """Run the suite on the original and on the patched module in the Docker sandbox.
    ``patched_files`` (repository mode): other files the patch changes; they replace the clean copy's
    files in the patched runs only."""
    timeout = float(timeout or int(os.environ.get("NODUS_TEST_TIMEOUT", "300")))
    rid = run_key(request_id)
    cmd_display = spec.display()

    def result(verdict: str, before: Optional[ContainerResult] = None, after: Optional[ContainerResult] = None,
               tail: str = "") -> BehaviourRun:
        return BehaviourRun(kind="project_tests", sandbox="docker", command=cmd_display,
                            returncode_before=before.returncode if before else None,
                            returncode_after=after.returncode if after else None,
                            timed_out=bool((before and before.timed_out) or (after and after.timed_out)),
                            duration_ms=round((before.duration_ms if before else 0) + (after.duration_ms if after else 0), 1),
                            verdict=verdict, output_tail=tail[-TAIL_CHARS:] if verdict != "pass" else "")

    if not docker_available():
        return result("error", tail="Docker is not available: behaviour not checked "
                                    "(start Docker, or NODUS_SANDBOX=none with NODUS_ALLOW_UNSANDBOXED=1 for trusted code).")
    try:
        check_pure_python(project_root)
        dep = ensure_dependency_image(project_root, spec.python, spec.extras, spec.requirement_files, wheelhouse)
    except SandboxError as e:
        return result("error", tail=str(e))
    if not dep.ok:
        return result("inconclusive", tail=dep.error)
    clean, digest = clean_copy(project_root)
    extra = dict(extra_files or {})
    key = hashlib.sha256(json.dumps([digest, rel, hashlib.sha256(original.encode()).hexdigest(), cmd_display,
                                     dep.tag, sorted(extra.items())]).encode()).hexdigest()[:32]
    argv = spec.container_argv()

    def run_one(code: str, tag: str) -> ContainerResult:
        run_id = f"{rid}-{attempt}-{tag}"
        others = dict(patched_files or {}) if tag != "orig" else {}
        others.pop(rel, None)
        run = make_run_dir(clean, run_id, {**others, rel: code, **extra}, spec.writable_workspace)
        try:
            return run_container(dep.tag, run, argv, name=f"nodus-{run_id}", timeout=timeout,
                                 source_root=spec.source_root, writable=spec.writable_workspace)
        finally:
            shutil.rmtree(run, ignore_errors=True)

    before = _cached_original(key)
    if before is None:
        before = run_one(original, "orig")
        if not before.timed_out:
            _store_original(key, before)
    if before.timed_out or before.returncode != 0:
        return result(_verdict(before, None) if before.timed_out else "inconclusive", before, None,
                      failure_tail(before.output))
    after = run_one(patched, "patch")
    verdict = _verdict(before, after)
    if verdict == "regression" and CONFIRM_REGRESSIONS:
        # a suite that passed on the original and fails on the patch is run once more: some suites
        # (local test servers, timeouts) fail intermittently under load, and one flaky failure
        # must not reject a patch. Both runs failing is a regression; a pass on the retry is a pass.
        first = after
        after = run_one(patched, "patch2")
        verdict = _verdict(before, after)
        after = ContainerResult(after.returncode, after.output, after.timed_out, first.duration_ms + after.duration_ms)
        if verdict == "pass":
            return result("pass", before, after, "")
        return result(verdict, before, after, failure_tail(first.output))
    return result(verdict, before, after, failure_tail(after.output) if verdict != "pass" else "")


def run_project_tests_unsandboxed(project_root: Path, rel: str, original: str, patched: str,
                                  spec: TestSpec) -> BehaviourRun:
    """The verification.py subprocess runner (temporary copy, host interpreter). Callers must have
    checked ``unsandboxed_allowed()`` and that the code is trusted."""
    from src.api import verification
    timeout = int(os.environ.get("NODUS_TEST_TIMEOUT", "300"))
    cmd = shlex.split(spec.command) if spec.command else ["python", "-m", "pytest", *spec.pytest_args]
    t0 = time.perf_counter()
    rc0, out0 = verification._run_tests(project_root, rel, original, cmd, timeout)
    if rc0 != 0:
        return BehaviourRun(kind="project_tests", sandbox="none", command=spec.command or " ".join(cmd),
                            returncode_before=rc0, returncode_after=None, timed_out=rc0 is None,
                            duration_ms=round((time.perf_counter() - t0) * 1000, 1),
                            verdict="error" if rc0 is None else "inconclusive", output_tail=out0[-TAIL_CHARS:])
    rc1, out1 = verification._run_tests(project_root, rel, patched, cmd, timeout)
    verdict = "error" if rc1 is None else ("pass" if rc1 == 0 else "regression")
    return BehaviourRun(kind="project_tests", sandbox="none", command=spec.command or " ".join(cmd),
                        returncode_before=rc0, returncode_after=rc1, timed_out=rc1 is None,
                        duration_ms=round((time.perf_counter() - t0) * 1000, 1), verdict=verdict,
                        output_tail="" if verdict == "pass" else failure_tail(out1))


def run_behaviour_tests(project_root: Path, rel: str, original: str, patched: str, spec: TestSpec, *,
                        trusted: bool, request_id: Optional[str] = None, attempt: int = 1,
                        extra_files: Optional[Dict[str, str]] = None,
                        patched_files: Optional[Dict[str, str]] = None) -> BehaviourRun:
    """Dispatch on NODUS_SANDBOX: Docker (default) or the unsandboxed fallback (trusted code only,
    NODUS_ALLOW_UNSANDBOXED=1, no request-supplied test files)."""
    if sandbox_mode() == "none":
        reason = None
        if not unsandboxed_allowed():
            reason = "NODUS_SANDBOX=none requires NODUS_ALLOW_UNSANDBOXED=1"
        elif not trusted:
            reason = "uploaded / imported code never runs unsandboxed"
        elif extra_files:
            reason = "request-supplied test code runs only in the Docker sandbox"
        elif patched_files:
            reason = "multi-file (repository-mode) patches run only in the Docker sandbox"
        if reason:
            return BehaviourRun(kind="project_tests", sandbox="none", command=spec.command or spec.display(),
                                returncode_before=None, returncode_after=None, timed_out=False, duration_ms=0.0,
                                verdict="error", output_tail=f"behaviour not checked: {reason}")
        return run_project_tests_unsandboxed(project_root, rel, original, patched, spec)
    return run_project_tests(project_root, rel, original, patched, spec, request_id=request_id, attempt=attempt,
                             extra_files=extra_files, patched_files=patched_files)
