#!/usr/bin/env python3
"""
Nodus - FastAPI backend (src/api/main_api.py).

Pipeline per request
  1. Parse source into a CPG with the *same* graph pipeline the loaded checkpoint was
     trained on (schema v2 Python-native / Joern backend, or the frozen Phase-4 v1
     featurizer for old checkpoints) - recorded in the checkpoint, never guessed.
  2. Score every node with NodusGNN (P(smelly) + smell-type head when trained with one).
     Without a usable checkpoint, an explicit size-rule heuristic is used and every
     response says so (``detector: "heuristic"``) - no invented probabilities.
  3. Compress the CPG around the flagged nodes (src/api/compression.py).
  4. Optionally ask the local Qwen2.5-Coder (Ollama) for a refactoring; the result is
     only accepted if it is complete (not truncated) and syntactically valid Python.
  5. Optionally write it to disk - only inside the workspace sandbox, atomically, after
     backing up the original.

Security model (local developer tool)
  * Binds to 127.0.0.1 by default (run_nodus); CORS limited to the dashboard origins and
    state-changing requests from foreign Origins are rejected (CSRF).
  * File writes are confined to NODUS_WORKSPACE_ROOTS (default: samples/), no absolute
    paths, no '..', '.py' only. Backups live in '<root> - Copy/'.

CPU/GPU work runs in a thread pool so one request never blocks the event loop; GNN
inference is serialised with a lock.
"""

from __future__ import annotations

import ast
import contextvars
import gc
import logging
import os
import re
import sys
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Tuple, Union

import networkx as nx
import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.compression import compress_cpg, render_prompt_context  # noqa: E402
from src.agents import graph_summary as hcgs  # noqa: E402
from src.agents.behaviour import Characterization, ProjectTests, test_spec  # noqa: E402
from src.agents.llm_client import Completion, LLMClient, LLMError, RefactorClient, make_refactor_client  # noqa: E402
from src.agents.orchestrator import (ERR_NO_CODE, ERR_TRUNCATED, PRESETS, RefactoringOrchestrator,  # noqa: E402
                                     TaskInput, extract_code)
from src.agents.schemas import AttemptRecord, RefactoringResponse  # noqa: E402
from src.sandbox import docker_runner as dr  # noqa: E402
from src.api.ollama_client import OllamaClient  # noqa: E402
from src.api import projects as proj  # noqa: E402
from src.api.scoping import RefactorScope, choose_scope  # noqa: E402
from src.api.verification import repair_feedback, smell_delta  # noqa: E402
from src.common.cpg_schema import NODE_TYPE_TO_IDX, edge_relations, node_text  # noqa: E402
from src.data_prep.graph_converter import CPGGraphConverter, load_joern_target  # noqa: E402
from src.data_prep.legacy_v1 import build_legacy_graph, legacy_tensors  # noqa: E402
from src.data_prep.python_cpg import build_python_cpg  # noqa: E402
from src.gnn.embedder import CodeEmbedder  # noqa: E402
from src.gnn.gnn_model import NodusGNN  # noqa: E402
from src.common.io_utils import file_sha256  # noqa: E402

REQUEST_ID: contextvars.ContextVar[str] = contextvars.ContextVar("nodus_request_id", default="-")
_RID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class RequestIdFilter(logging.Filter):
    """Adds the current request's id to every log record (%(request_id)s)."""
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = REQUEST_ID.get()
        return True


_handler = logging.StreamHandler(sys.stdout)
_handler.addFilter(RequestIdFilter())
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] [%(request_id)s] %(name)s: %(message)s",
                    handlers=[_handler])
logger = logging.getLogger("nodus.api")

DEVICE = torch.device("cuda" if torch.cuda.is_available() and os.environ.get("NODUS_DEVICE", "") != "cpu"
                      else "cpu")
WEIGHTS_PATH = Path(os.environ.get("NODUS_WEIGHTS", PROJECT_ROOT / "src" / "gnn" / "weights" / "best_model.pth"))
EMBEDDER_PATH = Path(os.environ.get("NODUS_EMBEDDER", PROJECT_ROOT / "src" / "gnn" / "weights" / "embedder.joblib"))
STATIC_DIR = PROJECT_ROOT / "src" / "api" / "static"

WORKSPACE_ROOTS: List[str] = [r.strip().strip("/") for r in
                              os.environ.get("NODUS_WORKSPACE_ROOTS", "samples").split(",") if r.strip()]
DEFAULT_ROOT = WORKSPACE_ROOTS[0]
ALLOWED_ORIGINS: List[str] = [o.strip() for o in os.environ.get(
    "NODUS_CORS_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000").split(",") if o.strip()]
MAX_SOURCE_CHARS = 400_000
CONTEXT_SHARE = 0.5         # graph context <= this share of the rewritten code (chars)
CONTEXT_MIN_CHARS = 600
MIN_TYPE_SUPPORT = 20      # min. positive training nodes before a smell type may be reported


# ============================================================================
# Model state
# ============================================================================
class PipelineState:
    def __init__(self) -> None:
        self.model: Optional[NodusGNN] = None
        self.embedder: Optional[CodeEmbedder] = None
        self.threshold: float = 0.5
        self.feature_dim: int = 0
        self.pipeline: str = "python"          # python | joern | legacy_v1
        self.smell_types: List[str] = []
        self.type_mask: Optional[np.ndarray] = None
        self.checkpoint_info: Dict[str, Any] = {}
        # the LLM the refactoring endpoints use: OllamaClient (default) or RefactorClient
        # (NODUS_LLM_BACKEND=openai, e.g. vLLM on RunPod); the attribute name is kept for tests
        self.ollama_client: Optional[Union[OllamaClient, RefactorClient]] = None
        # the agents' client (per-role endpoints, JSON schemas): /agents/refactor, pipeline="agents",
        # the Characterizer
        self.llm: Optional[LLMClient] = None
        self.joern_extractor = None
        self.lock = threading.Lock()
        self.warnings: List[str] = []
        self.is_loaded = False

    def load_resources(self) -> None:
        if self.is_loaded:
            return
        self.ollama_client = make_refactor_client()
        self.llm = self.ollama_client.client if isinstance(self.ollama_client, RefactorClient) else LLMClient()
        ckpt = torch.load(WEIGHTS_PATH, map_location=DEVICE, weights_only=False) if WEIGHTS_PATH.exists() else None
        emb_path = EMBEDDER_PATH
        if ckpt is not None:
            legacy_emb = WEIGHTS_PATH.parent / "phase4_legacy" / "embedder.joblib"
            expected = ckpt.get("embedder_sha256")
            if int(ckpt.get("feature_schema", 1)) < 2 and legacy_emb.exists():
                emb_path = legacy_emb              # the Phase-4 checkpoint's own embedder
            elif expected and EMBEDDER_PATH.exists() and file_sha256(EMBEDDER_PATH) != expected:
                self.warnings.append("embedder.joblib does not match the checkpoint it is served with "
                                     "(re-fitted after training?) - GNN disabled until retrained.")
                emb_path = None
        if emb_path is not None and Path(emb_path).exists():
            self.embedder = CodeEmbedder.load(Path(emb_path))
        elif emb_path is not None:
            self.warnings.append(f"Embedder not found at {emb_path}")
        if ckpt is not None:
            cfg = dict(ckpt.get("model_config", {}))
            self.threshold = float(ckpt.get("threshold", 0.5))
            self.feature_dim = int(ckpt.get("feature_dim", cfg.get("in_dim", 152)))
            schema = int(ckpt.get("feature_schema", 1))
            backend = str(ckpt.get("graph_backend", "legacy"))
            self.pipeline = "legacy_v1" if schema < 2 else ("joern" if backend == "joern" else "python")
            self.smell_types = list(ckpt.get("smell_types", []))
            support = list(ckpt.get("smell_type_support", [])) or [MIN_TYPE_SUPPORT] * len(self.smell_types)
            # types the head never saw enough positives for are never reported
            self.type_mask = np.array([s >= MIN_TYPE_SUPPORT for s in support], dtype=bool)
            cfg.setdefault("num_smell_types", 0)
            self.model = NodusGNN(**{k: cfg[k] for k in ("in_dim", "hidden_dim", "num_layers", "arch", "heads",
                                                         "dropout", "edge_emb_dim", "num_edge_types",
                                                         "bidirectional", "num_smell_types") if k in cfg}).to(DEVICE)
            self.model.load_state_dict(ckpt["model_state"])
            self.model.eval()
            held = ckpt.get("heldout_results", {})
            self.checkpoint_info = {
                "epoch": ckpt.get("epoch"), "feature_schema": schema, "graph_backend": backend,
                "threshold": self.threshold, "smell_types": len(self.smell_types),
                "test_metrics": {k: held.get("test", {}).get(k) for k in ("roc_auc", "ap", "f1")} if held else None,
                "split_mode": (ckpt.get("split_info") or {}).get("split_mode"),
            }
            if schema < 2:
                self.warnings.append("Serving a Phase-4 (feature schema v1) checkpoint trained with a node-level "
                                     "split; retrain on schema-v2 graphs for held-out-validated scores.")
            if self.pipeline == "joern":
                from src.data_prep.cpg_extractor import JoernExtractor
                self.joern_extractor = JoernExtractor(timeout=120)
            logger.info(f"NodusGNN loaded ({self.pipeline} pipeline, threshold {self.threshold:.4f}, "
                        f"{len(self.smell_types)} smell types) on {DEVICE}")
        else:
            self.warnings.append(f"No GNN checkpoint at {WEIGHTS_PATH}: heuristic detector in use.")
        for w in self.warnings:
            logger.warning(w)
        self.is_loaded = True


state = PipelineState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    await run_in_threadpool(state.load_resources)
    try:
        removed = await run_in_threadpool(dr.cleanup_stale)
        if any(removed.values()):
            logger.info(f"sandbox clean-up: {removed}")
    except Exception as e:  # noqa: BLE001 - a clean-up failure must not stop the API
        logger.warning(f"sandbox clean-up failed: {e}")
    yield
    if isinstance(state.ollama_client, RefactorClient):
        await state.ollama_client.client.aclose()
    if state.llm is not None:
        await state.llm.aclose()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


app = FastAPI(title="Nodus Architecture-Aware Refactoring API", version="2.0.0",
              description="CPG + GNN smell localisation, context compression and local LLM refactoring",
              lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_credentials=False,
                   allow_methods=["GET", "POST", "DELETE"], allow_headers=["Content-Type", "X-Request-ID"],
                   expose_headers=["X-Request-ID"])


@app.middleware("http")
async def reject_foreign_origins(request: Request, call_next):
    """CSRF guard: browsers attach Origin to cross-site POSTs; only the dashboard may mutate state."""
    origin = request.headers.get("origin")
    if request.method in ("POST", "DELETE") and origin and origin not in ALLOWED_ORIGINS:
        return JSONResponse(status_code=403, content={"detail": f"Origin {origin} not allowed"})
    response = await call_next(request)
    # the dashboard is plain ES modules: make the browser revalidate (cheap 304 via ETag) so an update
    # never runs half old, half new code
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


@app.middleware("http")
async def request_id(request: Request, call_next):
    """Every request gets an id: X-Request-ID header, response bodies of the refactoring endpoints,
    every log line, sandbox container names. A well-formed client-supplied id is kept."""
    rid = request.headers.get("x-request-id") or ""
    if not _RID_RE.match(rid):
        rid = uuid.uuid4().hex
    token = REQUEST_ID.set(rid)
    try:
        response = await call_next(request)
    finally:
        REQUEST_ID.reset(token)
    response.headers["X-Request-ID"] = rid
    return response


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
async def serve_dashboard():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"message": "Nodus API is online. Visit /docs for Swagger UI."}


# ============================================================================
# Schemas
# ============================================================================
class _Open(BaseModel):
    """A typed response part that keeps any further keys (older / newer clients)."""
    model_config = ConfigDict(extra="allow")


class Finding(_Open):
    """One flagged region (summarize_findings)."""
    kind: str                               # module | class | function
    name: str
    line: int
    end_line: int
    flagged_nodes: int
    max_probability: float
    mean_probability: float
    detector: str
    metrics: Dict[str, Any] = {}


class CompressionSummary(_Open):
    total_nodes_original: int
    total_edges_original: int
    nodes_retained: int
    edges_retained: int
    k_hop: int
    compression_ratio: float


class LLMMetrics(_Open):
    model: Optional[str] = None
    prompt_tokens: Optional[int] = None
    eval_tokens: Optional[int] = None
    duration_seconds: Optional[float] = None
    num_ctx: Optional[int] = None


class TestsResult(_Open):
    __test__ = False
    command: str
    returncode_before: Optional[int]
    returncode_after: Optional[int]
    verdict: str
    output_tail: str = ""


class InterfaceDelta(_Open):
    removed: List[str]
    changed: List[str]


class SmellDelta(_Open):
    target: str
    target_missing: bool
    before: int
    resolved: List[str]
    remaining: List[str]
    introduced: List[str]
    resolution_rate: Optional[float]


class LegacyVerification(_Open):
    """/refactor-smell's ``verification`` (Iteration 1 shape + the §4.2 levels)."""
    interface: InterfaceDelta
    smells: SmellDelta
    tests: Optional[TestsResult]
    interface_preserved: bool
    behaviour: str
    problems: List[str]
    verified: bool
    attempts: List[Dict[str, Any]]           # {attempt, verified, problems, behaviour} or {attempt, error}
    chosen_attempt: int


class AnalyzeRequest(BaseModel):
    source_code: str = Field(..., max_length=MAX_SOURCE_CHARS, description="Python source to analyse.")
    file_name: Optional[str] = Field("snippet.py", max_length=255)
    k_hop: int = Field(2, ge=1, le=4)
    format: str = Field("yaml", pattern="^(yaml|json)$")
    invoke_llm: bool = Field(False, description="Also ask the local LLM for a refactoring patch.")
    custom_threshold: Optional[float] = Field(None, ge=0.0, le=1.0)


class AnalyzeResponse(BaseModel):
    success: bool
    file_name: str
    total_nodes: int
    detector: str
    graph_pipeline: str
    threshold: float
    flagged_smelly_nodes: List[Dict[str, Any]]
    findings: List[Finding] = []
    compression_summary: CompressionSummary
    compressed_graph_context: str
    compressed_graph_nodes: Optional[List[Dict[str, Any]]] = None
    compressed_graph_edges: Optional[List[Dict[str, Any]]] = None
    refactored_code_patch: Optional[str] = None
    llm_metrics: Optional[LLMMetrics] = None
    warnings: List[str] = []
    execution_time_seconds: float
    error_message: Optional[str] = None


class RefactorSmellRequest(BaseModel):
    source_code: str = Field(..., max_length=MAX_SOURCE_CHARS)
    file_path: Optional[str] = Field("snippet.py", max_length=512)
    smell_id: Optional[str] = None
    smell_title: Optional[str] = Field(None, max_length=200)
    smell_description: Optional[str] = Field(None, max_length=2000)
    affected_nodes: Optional[List[Union[int, str]]] = None
    compressed_graph_context: Optional[str] = Field(
        None, max_length=200_000,
        description="Accepted for compatibility and ignored: the server rebuilds the (scoped, compact) "
                    "context from the same source.")
    k_hop: int = Field(2, ge=1, le=4)
    custom_threshold: Optional[float] = Field(None, ge=0.0, le=1.0)
    scope: str = Field("auto", pattern="^(auto|entity|file)$",
                       description="entity: rewrite only the flagged top-level function/class and splice it "
                                   "back; file: rewrite the whole module; auto: entity unless the module is small")
    apply_to_file: bool = True
    backup: bool = True
    require_verified: bool = Field(False, description="reject (422, nothing written) a patch that removes or "
                                                      "breaks public names, introduces smells or fails tests")
    repair_attempts: int = Field(1, ge=0, le=3, description="re-prompts with the verifier's findings "
                                                            "(removed names, failing tests) when a patch fails")
    pipeline: str = Field("single", pattern="^(single|agents)$",
                          description="single: one Programmer (Iteration 1 prompts); agents: plan, debate, "
                                      "write, patch review (instructions_iteration_2.md §4.3)")
    project_id: Optional[str] = Field(None, max_length=40,
                                      description="the dashboard project the file belongs to: callers in its other "
                                                  "files are checked")
    behaviour: str = Field("tests", pattern="^(tests|characterization|auto|none)$",
                           description="tests: NODUS_TEST_CMD on workspace files; characterization: a frozen "
                                       "LLM-written suite (Docker); auto: tests, else characterization")
    seed: int = Field(0, ge=0, le=1_000_000)


class RefactorSmellResponse(BaseModel):
    success: bool
    smell_id: Optional[str] = None
    refactored_code: str
    refactored_patch: str
    architectural_explanation: Optional[str] = None
    file_path: Optional[str] = None
    target_written_path: Optional[str] = None
    bytes_written: Optional[int] = None
    applied_to_disk: bool = False
    llm_metrics: Optional[LLMMetrics] = None
    verification: Optional[LegacyVerification] = None
    request_id: Optional[str] = None
    warnings: List[str] = []
    execution_time_seconds: float
    error_message: Optional[str] = None


class ApplyRefactorRequest(BaseModel):
    file_path: str = Field(..., max_length=512)
    source_code: str = Field(..., max_length=MAX_SOURCE_CHARS)
    backup: bool = True


class ApplyRefactorResponse(BaseModel):
    success: bool
    file_path: str
    target_written_path: str
    bytes_written: int
    message: str


class RevertFileRequest(BaseModel):
    file_path: str = Field(..., max_length=512)
    original_code: Optional[str] = Field(None, max_length=MAX_SOURCE_CHARS)


class RevertFileResponse(BaseModel):
    success: bool
    file_path: str
    target_written_path: str
    message: str


# ============================================================================
# Workspace sandbox + file IO
# ============================================================================
_DRIVE_RE = re.compile(r"^[A-Za-z]:")


def resolve_workspace_path(file_path: str) -> Tuple[Path, str, str]:
    """
    Maps a client-supplied path onto the workspace sandbox.
    Returns (absolute target, project-relative path, workspace root). Raises HTTP 400.

    'samples/x.py' (any configured root) is used as is; any other relative path - e.g. the
    dashboard's display paths like 'src/main.py' - is mapped to '<default root>/<basename>'.
    """
    raw = (file_path or "").strip().replace("\\", "/")
    if not raw or "\x00" in raw or raw.startswith("/") or _DRIVE_RE.match(raw):
        raise HTTPException(400, "file_path must be a relative path inside the workspace")
    parts = PurePosixPath(raw).parts
    if any(p in ("..", "") for p in parts) or not raw.endswith(".py"):
        raise HTTPException(400, "file_path must be a relative '.py' path without '..'")
    root = parts[0] if parts[0] in WORKSPACE_ROOTS and len(parts) > 1 else DEFAULT_ROOT
    rel = raw if parts[0] == root and len(parts) > 1 else f"{DEFAULT_ROOT}/{parts[-1]}"
    root_abs = (PROJECT_ROOT / root).resolve()
    target = (PROJECT_ROOT / rel).resolve()
    if target != root_abs and root_abs not in target.parents:
        raise HTTPException(400, "file_path escapes the workspace sandbox")
    return target, rel, root


def backup_path_for(rel: str, root: str) -> Path:
    inner = PurePosixPath(rel).relative_to(root)
    return PROJECT_ROOT / f"{root} - Copy" / inner


def validate_python(code: str) -> Optional[str]:
    """Returns None if ``code`` is a syntactically valid module, else an error message."""
    try:
        compile(code, "<refactored>", "exec", dont_inherit=True)
        return None
    except SyntaxError as e:
        return f"SyntaxError at line {e.lineno}: {e.msg}"
    except (ValueError, RecursionError) as e:
        return f"{type(e).__name__}: {e}"


def _atomic_write(target: Path, text: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".nodus_", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        os.replace(tmp, target)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def execute_file_write(target_path_str: str, source_code: str, create_backup: bool = True) -> Dict[str, Any]:
    """Validates, backs up (once, the pristine original) and atomically writes one sandboxed file."""
    err = validate_python(source_code)
    if err:
        raise HTTPException(422, f"Refusing to write invalid Python: {err}")
    target, rel, root = resolve_workspace_path(target_path_str)
    if create_backup and target.exists():
        bak = backup_path_for(rel, root)
        if not bak.exists():
            bak.parent.mkdir(parents=True, exist_ok=True)
            bak.write_bytes(target.read_bytes())
    _atomic_write(target, source_code)
    logger.info(f"Wrote refactored code to {rel}")
    return {"target_written_path": rel, "bytes_written": len(source_code.encode("utf-8")),
            "message": f"Changes successfully implemented in {rel}"}


# ============================================================================
# Graph construction + scoring
# ============================================================================
@dataclass
class GraphBundle:
    G: nx.DiGraph
    node_ids: List[str]
    x_struct: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    node_types: List[str]
    node_codes: List[str]


def _safe_name(file_name: Optional[str]) -> str:
    name = PurePosixPath((file_name or "snippet.py").replace("\\", "/")).name
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name) or "snippet.py"


def build_graph(code: str, file_name: str) -> GraphBundle:
    """CPG for ``code`` with the checkpoint's own graph pipeline. Raises HTTP 422 on invalid Python."""
    name = _safe_name(file_name)
    try:
        ast.parse(code, filename=name)
    except SyntaxError as e:
        raise HTTPException(422, f"Source is not valid Python (line {e.lineno}: {e.msg}); "
                                 "fix the syntax error before analysis.")
    if state.pipeline == "legacy_v1":
        G = build_legacy_graph(code, name)
        ids, x, ei, ea, types, codes = legacy_tensors(G)
        return GraphBundle(G, ids, x, ei, ea, types, codes)

    if state.pipeline == "joern":
        ex = state.joern_extractor
        if ex is None or not ex.available:
            raise HTTPException(503, "The loaded checkpoint was trained on Joern graphs but Joern is not available.")
        with tempfile.TemporaryDirectory(prefix="nodus_api_") as tmp:
            src = Path(tmp) / name
            src.write_text(code, encoding="utf-8")
            if not ex.parse_and_export(src, Path(tmp) / "cpg", name):
                raise HTTPException(500, "Joern failed to build a CPG for this file (see cpg_extraction_errors.log).")
            G, _ = load_joern_target(Path(tmp) / "cpg")
    else:
        G = build_python_cpg(code, name)
    data = CPGGraphConverter.convert_to_pyg_data(G, "snippet", name, state.pipeline)
    if data is None:
        raise HTTPException(422, "Empty program graph.")
    return GraphBundle(G, data.node_ids, data.x, data.edge_index, data.edge_attr, data.node_types, data.node_codes)


def _ast_parents(G: nx.DiGraph) -> Dict[str, str]:
    par: Dict[str, str] = {}
    for u, v, d in G.edges(data=True):
        if "AST" in edge_relations(d):
            par.setdefault(v, u)
    return par


def _enclosing(G: nx.DiGraph, n: str, par: Dict[str, str]) -> Optional[str]:
    cur, guard = n, 0
    while cur is not None and guard < 512:
        a = G.nodes[cur]
        if a.get("label") in ("METHOD", "TYPE_DECL") and a.get("name") not in ("<module>", "<lambda>"):
            return cur
        cur, guard = par.get(cur), guard + 1
    return None


def heuristic_scores(G: nx.DiGraph, node_ids: List[str]) -> np.ndarray:
    """Transparent fallback with the training label semantics (anchor mode): a function scores
    its own lines / 60, a class its own lines / 300 (clipped to 1), all other nodes 0. The
    compressor expands each flagged definition to its scope."""
    out = np.zeros(len(node_ids))
    for i, n in enumerate(node_ids):
        a = G.nodes[n]
        span = float(int(a.get("end_line") or a.get("line_number") or 1) - int(a.get("line_number") or 1) + 1)
        if a.get("label") == "METHOD" and a.get("name") != "<module>":
            out[i] = min(1.0, span / 60.0)
        elif a.get("label") == "TYPE_DECL":
            out[i] = min(1.0, span / 300.0)
    return out


def score_nodes(bundle: GraphBundle) -> Tuple[np.ndarray, Optional[np.ndarray], str, List[str]]:
    """(P(smelly) per node, P(type) per node or None, detector name, warnings)."""
    warnings: List[str] = []
    if state.model is not None and state.embedder is not None:
        texts = [node_text(t, c) for t, c in zip(bundle.node_types, bundle.node_codes)]
        sem = state.embedder.transform(texts)
        x = torch.cat([bundle.x_struct, sem], dim=-1)
        if x.size(1) == state.feature_dim:
            with state.lock, torch.no_grad():
                p, pt = state.model.predict_all(x.to(DEVICE), bundle.edge_index.to(DEVICE),
                                                bundle.edge_attr.to(DEVICE))
            types = pt.cpu().numpy() if pt is not None else None
            if types is not None and state.type_mask is not None and state.type_mask.size == types.shape[1]:
                types = types * state.type_mask[None, :]        # unsupported types -> probability 0
            return p.cpu().numpy(), types, "gnn", warnings
        warnings.append(f"Feature dimension {x.size(1)} != checkpoint {state.feature_dim}; heuristic used.")
    else:
        warnings.append("GNN checkpoint or embedder missing; heuristic size rule used.")
    return heuristic_scores(bundle.G, bundle.node_ids), None, "heuristic", warnings


def _def_metrics(code: str) -> Dict[Tuple[str, int], Dict[str, int]]:
    """(name, first line incl. decorators) -> size / complexity metrics, from the source AST."""
    out: Dict[Tuple[str, int], Dict[str, int]] = {}
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return out
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            m = {"loc": (node.end_lineno or node.lineno) - start + 1}
            if isinstance(node, ast.ClassDef):
                m["methods"] = sum(isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef)) for c in node.body)
            else:
                a = node.args
                params = [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs] + \
                         ([a.vararg.arg] if a.vararg else []) + ([a.kwarg.arg] if a.kwarg else [])
                m["params"] = len([p for p in params if p not in ("self", "cls")])
                m["branches"] = sum(isinstance(c, (ast.If, ast.For, ast.While, ast.Try, ast.BoolOp, ast.IfExp))
                                    for c in ast.walk(node))
            out[(node.name, start)] = m
            out.setdefault((node.name, node.lineno), m)
    return out


def summarize_findings(code: str, bundle: GraphBundle, probs: np.ndarray, type_probs: Optional[np.ndarray],
                       threshold: float, detector: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    """
    Groups flagged nodes by their enclosing function / class.
    Returns (flagged node list, findings list, LLM-facing findings text).
    Smell names come only from the GNN type head; without it, findings are described by
    measured metrics (LOC, parameters, branches) instead of invented labels.
    """
    G = bundle.G
    par = _ast_parents(G)
    metrics = _def_metrics(code)
    flagged_nodes: List[Dict[str, Any]] = []
    groups: Dict[str, List[int]] = {}
    for i, nid in enumerate(bundle.node_ids):
        if probs[i] < threshold:
            continue
        a = G.nodes[nid]
        entry = {"node_id": nid, "label": a.get("label", "UNKNOWN"), "name": a.get("name", ""),
                 "line": int(a.get("line_number") or 1), "smell_probability": round(float(probs[i]), 4)}
        if type_probs is not None and state.smell_types:
            top = np.argsort(-type_probs[i])[:3]
            entry["smell_types"] = [{"type": state.smell_types[k], "probability": round(float(type_probs[i, k]), 4)}
                                    for k in top if type_probs[i, k] >= 0.3]
        flagged_nodes.append(entry)
        groups.setdefault(_enclosing(G, nid, par) or "__module__", []).append(i)

    findings: List[Dict[str, Any]] = []
    for owner, idxs in groups.items():
        p = probs[idxs]
        if owner == "__module__":
            kind, name, line, end = "module", "<module>", 1, max(1, code.count("\n") + 1)
        else:
            a = G.nodes[owner]
            kind = "class" if a.get("label") == "TYPE_DECL" else "function"
            name, line = a.get("name", ""), int(a.get("line_number") or 1)
            end = int(a.get("end_line") or line)
        f: Dict[str, Any] = {"kind": kind, "name": name, "line": line, "end_line": end,
                             "flagged_nodes": len(idxs), "max_probability": round(float(p.max()), 4),
                             "mean_probability": round(float(p.mean()), 4), "detector": detector,
                             "metrics": metrics.get((name, line), {})}
        if type_probs is not None and state.smell_types:
            mean_t = type_probs[idxs].mean(axis=0)
            order = np.argsort(-mean_t)
            f["predicted_smells"] = [{"type": state.smell_types[k], "probability": round(float(mean_t[k]), 4)}
                                     for k in order[:3] if mean_t[k] >= 0.3]
        findings.append(f)
    findings.sort(key=lambda f: (-f["max_probability"], f["line"]))

    if not findings:
        text = "No node exceeded the smell threshold; apply only behaviour-preserving clean-ups."
    else:
        lines = []
        for f in findings[:8]:
            smells = ", ".join(f"{s['type']} ({s['probability']:.0%})" for s in f.get("predicted_smells", []))
            mets = ", ".join(f"{k}={v}" for k, v in f["metrics"].items())
            lines.append(f"- {f['kind']} '{f['name']}' (lines {f['line']}-{f['end_line']}): "
                         f"{f['flagged_nodes']} flagged nodes, max P(smell)={f['max_probability']:.2f}"
                         + (f"; predicted: {smells}" if smells else "") + (f"; metrics: {mets}" if mets else ""))
        text = f"Detector: {detector}. Flagged regions (highest first):\n" + "\n".join(lines)
    return flagged_nodes, findings, text


@dataclass
class Analysis:
    bundle: GraphBundle
    probs: np.ndarray
    type_probs: Optional[np.ndarray]
    detector: str
    threshold: float
    flagged_nodes: List[Dict[str, Any]]
    findings: List[Dict[str, Any]]
    findings_text: str
    schema: Dict[str, Any]
    context: str
    compact_context: str
    warnings: List[str]
    source: str = ""


def analyse(code: str, file_name: str, k_hop: int, fmt: str, threshold: Optional[float]) -> Analysis:
    bundle = build_graph(code, file_name)
    probs, type_probs, detector, warnings = score_nodes(bundle)
    thr = float(threshold) if threshold is not None else (state.threshold if detector == "gnn" else 1.0)
    flagged_nodes, findings, text = summarize_findings(code, bundle, probs, type_probs, thr, detector)
    flagged_ids = [f["node_id"] for f in flagged_nodes]
    scores = {nid: float(p) for nid, p in zip(bundle.node_ids, probs)}
    types = {f["node_id"]: [t["type"] for t in f.get("smell_types", [])] for f in flagged_nodes}
    schema, context = compress_cpg(bundle.G, flagged_ids, k_hop=k_hop, output_format=fmt,
                                   max_budget=None, node_scores=scores, node_smell_types=types)
    _, compact = compress_cpg(bundle.G, flagged_ids, k_hop=1, output_format="yaml", max_budget=15,
                              node_scores=scores, node_smell_types=types)
    return Analysis(bundle, probs, type_probs, detector, thr, flagged_nodes, findings, text,
                    schema, context, compact, warnings + state.warnings, code)


def llm_context(an: Analysis, scope: Optional[RefactorScope], k_hop: int) -> Tuple[str, str]:
    """(context, smaller fallback context) for the LLM prompt, in the compact line format.

    In entity scope the compression is re-seeded with the flagged nodes inside the target (or,
    when the user picked a target the GNN did not flag, with the target's definition node), so
    the model is not given the neighbourhoods of smells it is not asked to fix."""
    G = an.bundle.G
    scores = {nid: float(p) for nid, p in zip(an.bundle.node_ids, an.probs)}
    types = {f["node_id"]: [t["type"] for t in f.get("smell_types", [])] for f in an.flagged_nodes}
    seeds = [f["node_id"] for f in an.flagged_nodes]
    if scope is not None and scope.mode == "entity":
        def line(n: str) -> int:
            return int(G.nodes[n].get("line_number") or 0)
        seeds = [n for n in seeds if scope.start <= line(n) <= scope.end]
        if not seeds:
            seeds = [n for n, a in G.nodes(data=True) if a.get("label") in ("METHOD", "TYPE_DECL")
                     and a.get("name") == scope.name and scope.start <= line(n) <= scope.end][:1]
    full, _ = compress_cpg(G, seeds, k_hop=k_hop, output_format="yaml", max_budget=None,
                           node_scores=scores, node_smell_types=types)
    small, _ = compress_cpg(G, seeds, k_hop=1, output_format="yaml", max_budget=15,
                            node_scores=scores, node_smell_types=types)
    # the graph context may cost at most CONTEXT_SHARE of the code being rewritten (it used to
    # dominate the prompt of small files: ~1.9x the raw-source prompt below 120 lines)
    code_chars = len(scope.target) if scope is not None and scope.mode == "entity" else \
        len(an.source)
    budget = max(CONTEXT_MIN_CHARS, int(CONTEXT_SHARE * code_chars))
    return render_prompt_context(full, max_chars=budget), render_prompt_context(small, max_chars=budget)


# ============================================================================
# LLM output handling
# ============================================================================


def extract_refactored_code_and_explanation(response_text: str, original_code: str = "") -> Tuple[str, str, str]:
    """
    Returns (code, full response, explanation). Picks the longest fenced code block; if the
    whole response is itself valid Python it is used as is. Returns code="" when no
    usable code is present - callers must treat that as a failure (never guess).
    Same rules as the orchestrator (orchestrator.extract_code).
    """
    code, explanation = extract_code(response_text)
    if not code:
        return "", response_text, response_text.strip()
    return code, response_text, explanation or "Refactored code generated by the Coder Agent."


def public_api_warnings(original: str, refactored: str) -> List[str]:
    """Top-level classes / functions that disappeared (likely breaks importers)."""
    def names(src: str) -> set:
        try:
            tree = ast.parse(src)
        except SyntaxError:
            return set()
        return {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and not n.name.startswith("_")}
    missing = sorted(names(original) - names(refactored))
    return [f"Public name(s) removed by the refactoring: {', '.join(missing)}"] if missing else []


# ============================================================================
# Endpoints
# ============================================================================
async def _components() -> Dict[str, Any]:
    gnn = {"loaded": state.model is not None, "embedder_loaded": state.embedder is not None,
           "detector": "gnn" if state.model is not None and state.embedder is not None else "heuristic",
           "graph_pipeline": state.pipeline, "device": str(DEVICE), "checkpoint": state.checkpoint_info}
    llm = await state.llm.health() if state.llm is not None else {}
    try:
        sandbox = await run_in_threadpool(dr.sandbox_status)
    except Exception as e:  # noqa: BLE001
        sandbox = {"available": False, "error": str(e)[:200]}
    return {"gnn": gnn, "llm": llm, "sandbox": sandbox}


@app.get("/health")
async def health_check():
    """Always 200: per-component status (``components``) plus the Iteration 1 keys."""
    ollama_status = await state.ollama_client.check_health() if state.ollama_client else {"status": "uninitialized"}
    return {
        "status": "healthy",
        "device": str(DEVICE),
        "cuda_available": torch.cuda.is_available(),
        "gnn_model_loaded": state.model is not None,
        "embedder_loaded": state.embedder is not None,
        "graph_pipeline": state.pipeline,
        "classification_threshold": state.threshold,
        "checkpoint": state.checkpoint_info,
        "workspace_roots": WORKSPACE_ROOTS,
        "warnings": state.warnings,
        "ollama": ollama_status,          # kept for existing clients; same content as "llm"
        "llm": ollama_status,
        "components": await _components(),
    }


@app.get("/health/ready")
async def health_ready():
    """503 unless every LLM endpoint is reachable and the behaviour sandbox is available (the
    benchmark calls this first; analysis and graphs work without either)."""
    c = await _components()
    llm_ok = bool(c["llm"]) and all(e.get("reachable") for e in c["llm"].values())
    sandbox_ok = bool(c["sandbox"].get("available"))
    body = {"ready": llm_ok and sandbox_ok, "llm": llm_ok, "sandbox": sandbox_ok, "components": c}
    return JSONResponse(status_code=200 if body["ready"] else 503, content=body)


@app.post("/analyze-and-refactor", response_model=AnalyzeResponse)
async def analyze_and_refactor(req: AnalyzeRequest):
    start = time.time()
    code = req.source_code
    if not code.strip():
        raise HTTPException(400, "Source code string cannot be empty.")
    an = await run_in_threadpool(analyse, code, req.file_name or "snippet.py", req.k_hop, req.format,
                                 req.custom_threshold)
    patch, llm_metrics = None, None
    if req.invoke_llm:
        ctx, ctx_small = await run_in_threadpool(llm_context, an, None, req.k_hop)
        res = await state.ollama_client.generate_refactoring(code, ctx, an.findings_text,
                                                             fallback_graph_str=ctx_small)
        if res.get("success"):
            patch = res.get("refactored_patch")
            llm_metrics = {k: res.get(k) for k in ("model", "prompt_tokens", "eval_tokens", "duration_seconds",
                                                   "num_ctx", "truncated")}
            if res.get("truncated"):
                an.warnings.append("LLM output was truncated (hit the generation limit); patch is incomplete.")
        else:
            llm_metrics = {"error": res.get("error")}
    return AnalyzeResponse(
        success=True, file_name=_safe_name(req.file_name), total_nodes=an.bundle.G.number_of_nodes(),
        detector=an.detector, graph_pipeline=state.pipeline, threshold=an.threshold,
        flagged_smelly_nodes=an.flagged_nodes, findings=an.findings,
        compression_summary=an.schema.get("summary", {}), compressed_graph_context=an.context,
        compressed_graph_nodes=an.schema.get("retained_nodes", []),
        compressed_graph_edges=an.schema.get("dependency_graph_edges", []),
        refactored_code_patch=patch, llm_metrics=llm_metrics, warnings=an.warnings,
        execution_time_seconds=round(time.time() - start, 3))


# ---------------------------------------------------------------------------- refactoring
EXTRA_TEST_FILE = "test_nodus_request.py"


@dataclass
class _Where:
    """Where the module lives, for the caller check, the tests and characterization."""
    rel: str                                # repository-relative path (import name, caller check)
    sources: Optional[Dict[str, str]]       # the project (None: a single file)
    root: Optional[Path]                    # directory holding the file (None: build one on demand)
    trusted: bool                           # a server workspace file (the unsandboxed runner may run it)
    test_root: Optional[Path] = None        # NODUS_TEST_CMD applies here


def _locate(file_path: Optional[str], project_id: Optional[str], code: str) -> _Where:
    if project_id:
        p = _project(project_id)
        rel = (file_path or "").replace("\\", "/")
        if rel not in p.paths():
            raise HTTPException(404, "File not found in this project.")
        return _Where(rel, {**p.sources(), rel: code}, p.files_dir, trusted=False)
    if file_path and os.environ.get("NODUS_TEST_CMD"):
        tgt, _, root = resolve_workspace_path(file_path)
        test_root = Path(os.environ.get("NODUS_TEST_ROOT") or (PROJECT_ROOT / root)).resolve()
        if test_root in tgt.parents:
            return _Where(tgt.relative_to(test_root).as_posix(), None, test_root, trusted=True, test_root=test_root)
    return _Where(_safe_name(file_path), None, None, trusted=False)


def _single_root(rel: str, code: str) -> Path:
    """A private directory holding one uploaded file (for characterization / request tests)."""
    import hashlib
    d = dr.sandbox_dir() / "single" / hashlib.sha256(f"{rel}\n{code}".encode("utf-8")).hexdigest()[:16]
    f = d / rel
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(code, encoding="utf-8")
    return d


def _behaviour(kind: str, where: _Where, code: str, scope: RefactorScope, *, rid: str, seed: int,
               test_code: Optional[str] = None):
    """The behaviour check for a request (None: not checked)."""
    cmd = os.environ.get("NODUS_TEST_CMD", "").strip()

    def tests():
        if test_code:
            root = where.root or _single_root(where.rel, code)
            spec = test_spec(cmd) if (cmd and where.test_root is not None) else dr.TestSpec(pytest_args=["-q"])
            spec.pytest_args = [*spec.pytest_args, EXTRA_TEST_FILE]
            return ProjectTests(root, where.rel, spec, trusted=False, request_id=rid,
                                extra_files={EXTRA_TEST_FILE: test_code})
        if cmd and where.test_root is not None:
            return ProjectTests(where.test_root, where.rel, test_spec(cmd), trusted=where.trusted, request_id=rid)
        return None

    def characterization():
        if (scope.mode != "entity" or state.llm is None or dr.sandbox_mode() != "docker"
                or not dr.docker_available()):
            return None
        return Characterization(state.llm, where.root or _single_root(where.rel, code), where.rel, seed=seed,
                                request_id=rid)

    if kind == "tests":
        return tests()
    if kind == "characterization":
        return characterization()
    if kind == "auto":
        return tests() or characterization()
    return None


def _finding_lines(an: Analysis, scope: RefactorScope) -> List[str]:
    out = []
    for f in an.findings:
        if scope.mode == "entity" and not (scope.start <= int(f["line"]) <= scope.end):
            continue
        smells = ", ".join(f"{s['type']} ({s['probability']:.0%})" for s in f.get("predicted_smells", []))
        m = f.get("metrics") or {}
        metrics = ", ".join(f"{k}={v}" for k, v in m.items())
        out.append(f"{f['kind']} {f['name']} (lines {f['line']}-{f['end_line']}): P(smelly) max "
                   f"{f['max_probability']:.2f}" + (f"; {smells}" if smells else "") + (f"; {metrics}" if metrics else ""))
    return out


def _task(an: Analysis, code: str, where: _Where, scope: RefactorScope, context: str,
          focus: List[str]) -> TaskInput:
    entity = scope.mode == "entity"
    summary = hcgs.build(where.sources, where.rel, code, target=scope.name if entity else None,
                         target_src=scope.target, outline=scope.outline if entity else "", entity_text=context,
                         entity_nodes=sum(1 for ln in context.splitlines() if ln.startswith("  #")))
    return TaskInput(source=code, rel=where.rel, scope=scope, findings=focus + _finding_lines(an, scope),
                     summary=summary, sources=where.sources)


def _legacy_writer(code: str, context: str, context_small: str, smell_details: str, scope: RefactorScope,
                   metrics: Dict[int, Dict[str, Any]]):
    """The Iteration 1 Programmer (legacy prompts via state.ollama_client) as an orchestrator writer;
    a repair re-sends the findings plus the verifier's feedback on the previous attempt."""
    async def write(n: int, last: Optional[AttemptRecord]) -> Completion:
        details = smell_details
        if last is not None and last.verification is not None:
            v, run = last.verification, last.verification.behaviour
            details = smell_details + "\n\n" + repair_feedback(
                {"problems": v.problems, "tests": {"verdict": run.verdict, "output_tail": run.output_tail} if run else None})
        res = await state.ollama_client.generate_refactoring(code, context, details, fallback_graph_str=context_small,
                                                             scope=scope)
        if not res.get("success"):
            raise LLMError(str(res.get("error")), status=413 if res.get("too_long") else 503)
        metrics[n] = res
        return Completion(text=res.get("refactored_patch") or "", role="programmer", model=str(res.get("model") or ""),
                          prompt_tokens=int(res.get("prompt_tokens") or 0),
                          completion_tokens=int(res.get("eval_tokens") or 0),
                          cached_prompt_tokens=res.get("cached_prompt_tokens"), reasoning_tokens=0, estimated=False,
                          latency_ms=float(res.get("duration_seconds") or 0.0) * 1000.0,
                          finish_reason="length" if res.get("truncated") else "stop", sampling={})
    return write


def _http_failure(resp: RefactoringResponse) -> HTTPException:
    """The Iteration 1 HTTP error for a request whose first attempt produced no usable code."""
    a = resp.attempts[0] if resp.attempts else None
    err = (a.error if a is not None else None) or "no attempt produced code"
    if err.startswith("LLM call failed: "):
        return HTTPException(resp.failure_status or 503, f"Coder Agent (Ollama) failed: {err[len('LLM call failed: '):]}")
    if err == ERR_TRUNCATED:
        return HTTPException(422, "The model's answer was cut off at the generation limit; nothing was written. "
                                  "Try a smaller file or class.")
    if err == ERR_NO_CODE:
        return HTTPException(422, "The model did not return a Python code block; nothing was written.")
    if err.startswith("invalid Python ("):
        return HTTPException(422, f"The model returned invalid Python ({err[len('invalid Python ('):-1]}); "
                                  "nothing was written.")
    return HTTPException(resp.failure_status or 422, err)


def _legacy_ok(a: AttemptRecord) -> bool:
    """Iteration 1 ``verified``: no verifier problem and no failing / inconclusive behaviour check
    (without a configured check it stays True; ``status`` carries the §4.2 level)."""
    v = a.verification
    return (v is not None and a.module is not None and not v.problems
            and v.behaviour_status in ("tests_pass", "characterized_pass", "not_checked"))


def _legacy_verification(code: str, resp: RefactoringResponse, chosen: AttemptRecord,
                         scope: RefactorScope) -> Dict[str, Any]:
    v = chosen.verification
    run = v.behaviour
    tests = None if run is None else {"command": run.command, "returncode_before": run.returncode_before,
                                      "returncode_after": run.returncode_after, "verdict": run.verdict,
                                      "output_tail": run.output_tail}
    history: List[Dict[str, Any]] = []
    for a in resp.attempts:
        if a.module is None:
            history.append({"attempt": a.number, "error": (a.error or "")[:200]})
        else:
            b = a.verification.behaviour
            history.append({"attempt": a.number, "verified": _legacy_ok(a), "problems": a.verification.problems,
                            "behaviour": b.verdict if b is not None else "not_checked"})
    return {
        "interface": {"removed": v.removed, "changed": v.incompatible},
        "smells": smell_delta(code, chosen.module, scope.name if scope.mode == "entity" else None),
        "tests": tests, "interface_preserved": v.interface_preserved,
        "behaviour": run.verdict if run is not None else "not_checked", "problems": v.problems,
        "verified": _legacy_ok(chosen), "attempts": history, "chosen_attempt": chosen.number,
        # Iteration 2 (instructions_iteration_2.md §4.2)
        "status": resp.status, "safe": v.safe, "verified_strict": v.verified, "improved": v.improved,
        "behaviour_status": v.behaviour_status, "external_callers": v.external_callers,
        "external_resolved": v.external_resolved, "external_breaks": v.external_breaks,
        "target_smells": resp.target_smells, "target_smells_resolved": v.target_smells_resolved,
        "pipeline": resp.pipeline, "notes": resp.warnings,
    }


@app.post("/refactor-smell", response_model=RefactorSmellResponse)
@app.post("/refactor-code", response_model=RefactorSmellResponse)
async def refactor_smell(req: RefactorSmellRequest):
    start = time.time()
    code = req.source_code
    if not code.strip():
        raise HTTPException(400, "Source code string cannot be empty for refactoring.")
    an = await run_in_threadpool(analyse, code, req.file_path or "snippet.py", req.k_hop, "yaml",
                                 req.custom_threshold)

    focus = []
    if req.smell_title:
        focus.append(f"Target flaw selected by the user: {req.smell_title}")
    if req.smell_description:
        focus.append(f"User-facing diagnosis: {req.smell_description}")
    if req.affected_nodes:
        focus.append("Affected CPG nodes: " + ", ".join(str(n) for n in req.affected_nodes[:30]))
    smell_details = "\n".join(focus + [an.findings_text])

    focus_lines = []
    G = an.bundle.G
    for nid in (req.affected_nodes or [])[:30]:
        key = nid if G.has_node(nid) else str(nid)
        if G.has_node(key) and G.nodes[key].get("line_number"):
            focus_lines.append(int(G.nodes[key]["line_number"]))
    scope = choose_scope(code, an.findings, req.scope, focus_lines)
    # the context is rebuilt server-side from the same analysis (compact format, scoped to the
    # target); a client-supplied compressed_graph_context is only an echo of /analyze output
    context, context_small = await run_in_threadpool(llm_context, an, scope, req.k_hop)
    rid = REQUEST_ID.get()
    where = await run_in_threadpool(_locate, req.file_path, req.project_id, code)
    task = await run_in_threadpool(_task, an, code, where, scope, context, focus)
    behaviour = _behaviour(req.behaviour, where, code, scope, rid=rid, seed=req.seed)

    # write -> verify -> repair with the verifier's feedback, in the orchestrator; the first
    # attempt's failures are fatal (422/413/503), a failed repair keeps the best earlier attempt
    metrics: Dict[int, Dict[str, Any]] = {}
    if req.pipeline == "single":
        orch = RefactoringOrchestrator(state.llm, model=getattr(state.ollama_client, "model", None),
                                       writer=_legacy_writer(code, context, context_small, smell_details, scope,
                                                             metrics))
        resp = await orch.run(task, pipeline="single", **PRESETS["single"], max_attempts=1 + req.repair_attempts,
                              behaviour=behaviour, seed=req.seed, request_id=rid, exhaustive=True,
                              stop_on_unusable=True)
    else:
        if state.llm is None:
            raise HTTPException(503, "The agents' LLM client is not initialised.")
        resp = await RefactoringOrchestrator(state.llm).run(
            task, pipeline="agents", **PRESETS["agents"], max_attempts=1 + req.repair_attempts, behaviour=behaviour,
            seed=req.seed, request_id=rid)
    if resp.final_code is None or resp.chosen_attempt is None:
        raise _http_failure(resp)
    chosen = next(a for a in resp.attempts if a.number == resp.chosen_attempt)
    new_code = resp.final_code
    verification = _legacy_verification(code, resp, chosen, scope)
    warnings = an.warnings + chosen.notes
    if new_code.strip() == code.strip():
        warnings.append("The model returned the code unchanged.")
    warnings += [f"Verification: {p}" for p in verification["problems"]]
    if req.require_verified and not verification["verified"]:
        raise HTTPException(422, {"message": "The patch failed verification; nothing was written.",
                                  "verification": verification})

    written = None
    if req.apply_to_file and req.file_path and not req.project_id:
        target, rel, _ = resolve_workspace_path(req.file_path)
        explicit = PurePosixPath(req.file_path.replace("\\", "/")).parts[0] in WORKSPACE_ROOTS
        if target.exists() or explicit:
            written = await run_in_threadpool(execute_file_write, req.file_path, new_code, req.backup)
        else:
            warnings.append(f"Not written: {rel} does not exist (pass a path under {DEFAULT_ROOT}/ to create it).")
    if req.pipeline == "single":
        res = metrics.get(chosen.number, {})
        llm_metrics = {k: res.get(k) for k in ("model", "prompt_tokens", "eval_tokens", "duration_seconds", "num_ctx")}
    else:
        llm_metrics = {"model": resp.model, "prompt_tokens": resp.total_prompt_tokens,
                       "eval_tokens": resp.total_completion_tokens,
                       "cached_prompt_tokens": resp.total_cached_prompt_tokens,
                       "duration_seconds": round(resp.total_latency_ms / 1000.0, 3),
                       "num_ctx": getattr(getattr(state.llm, "endpoint", None), "max_ctx", None),
                       "pipeline": "agents", "plan": resp.plan.model_dump() if resp.plan else None,
                       "debate_rounds": len(resp.debate)}
    return RefactorSmellResponse(
        success=True, smell_id=req.smell_id, refactored_code=new_code, refactored_patch=chosen.raw_answer or "",
        architectural_explanation=chosen.explanation or "Refactored code generated by the Coder Agent.",
        file_path=req.file_path,
        target_written_path=written["target_written_path"] if written else None,
        bytes_written=written["bytes_written"] if written else None, applied_to_disk=written is not None,
        llm_metrics={**llm_metrics, "scope": scope.as_dict()}, verification=verification, warnings=warnings,
        request_id=rid, execution_time_seconds=round(time.time() - start, 3))


class AgentRefactorRequest(BaseModel):
    source_code: str = Field(..., max_length=MAX_SOURCE_CHARS)
    file_path: Optional[str] = Field("snippet.py", max_length=512)
    project_id: Optional[str] = Field(None, max_length=40)
    target: Optional[str] = Field(None, max_length=200,
                                  description="top-level function or class (or Class.method) to refactor; "
                                              "default: the GNN's choice")
    pipeline: str = Field("agents", pattern="^(single|agents|custom)$")
    max_attempts: int = Field(3, ge=1, le=4)
    graph_context: Optional[bool] = Field(None, description="pipeline=custom only")
    plan: Optional[bool] = Field(None, description="pipeline=custom only")
    debate_rounds: Optional[int] = Field(None, ge=0, le=2, description="pipeline=custom only")
    patch_review: Optional[bool] = Field(None, description="pipeline=custom only")
    behaviour: str = Field("auto", pattern="^(tests|characterization|auto|none)$")
    test_code: Optional[str] = Field(None, max_length=200_000,
                                     description="an extra pytest file; runs only in the Docker sandbox")
    seed: int = Field(0, ge=0, le=1_000_000)
    scope: str = Field("auto", pattern="^(auto|entity|file)$")
    k_hop: int = Field(2, ge=1, le=4)
    custom_threshold: Optional[float] = Field(None, ge=0.0, le=1.0)


def _target_lines(code: str, target: str) -> List[int]:
    top = target.split(".", 1)[0]
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise HTTPException(422, f"The source is not valid Python (line {e.lineno}: {e.msg}).")
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == top:
            return [n.lineno]
    raise HTTPException(400, f"target '{target}' is not a top-level function or class of this file")


@app.post("/agents/refactor", response_model=RefactoringResponse)
async def agents_refactor(req: AgentRefactorRequest):
    """The multi-agent pipeline (instructions_iteration_2.md §4.3). Never writes to disk."""
    code = req.source_code
    if not code.strip():
        raise HTTPException(400, "Source code string cannot be empty for refactoring.")
    if state.llm is None:
        raise HTTPException(503, "The agents' LLM client is not initialised.")
    overrides = {k: getattr(req, k) for k in ("graph_context", "plan", "debate_rounds", "patch_review")
                 if getattr(req, k) is not None}
    if overrides and req.pipeline != "custom":
        raise HTTPException(400, f"{', '.join(overrides)}: only with pipeline='custom'")
    params = dict(PRESETS.get(req.pipeline, PRESETS["agents"]))
    params.update(overrides)
    an = await run_in_threadpool(analyse, code, req.file_path or "snippet.py", req.k_hop, "yaml",
                                 req.custom_threshold)
    focus_lines = _target_lines(code, req.target) if req.target else []
    scope = choose_scope(code, an.findings, "entity" if req.target else req.scope, focus_lines)
    context, _ = await run_in_threadpool(llm_context, an, scope, req.k_hop)
    rid = REQUEST_ID.get()
    where = await run_in_threadpool(_locate, req.file_path, req.project_id, code)
    task = await run_in_threadpool(_task, an, code, where, scope, context, [])
    task.warnings += an.warnings
    behaviour = _behaviour(req.behaviour, where, code, scope, rid=rid, seed=req.seed, test_code=req.test_code)
    return await RefactoringOrchestrator(state.llm).run(
        task, pipeline=req.pipeline, **params, max_attempts=req.max_attempts, behaviour=behaviour, seed=req.seed,
        request_id=rid)


@app.post("/apply-refactor", response_model=ApplyRefactorResponse)
async def apply_refactor(req: ApplyRefactorRequest):
    res = await run_in_threadpool(execute_file_write, req.file_path, req.source_code, req.backup)
    return ApplyRefactorResponse(success=True, file_path=req.file_path, **res)


def _revert(file_path: str, original_code: Optional[str]) -> Dict[str, str]:
    target, rel, root = resolve_workspace_path(file_path)
    bak = backup_path_for(rel, root)
    if bak.exists():
        content = bak.read_text(encoding="utf-8")
    elif original_code and original_code.strip():
        err = validate_python(original_code)
        if err:
            raise HTTPException(422, f"original_code is not valid Python: {err}")
        content = original_code
    else:
        raise HTTPException(404, f"No backup or original code available to revert {rel}")
    _atomic_write(target, content)
    return {"target_written_path": rel, "message": f"Reverted {rel} back to original implementation."}


@app.post("/revert-file", response_model=RevertFileResponse)
async def revert_file(req: RevertFileRequest):
    res = await run_in_threadpool(_revert, req.file_path, req.original_code)
    return RevertFileResponse(success=True, file_path=req.file_path, **res)


# ============================================================================
# Project workspaces (dashboard): upload / GitHub / samples, analytics, graphs, compare
# ============================================================================
store = proj.ProjectStore()


def _ai_findings(code: str, rel: str) -> Optional[List[Dict[str, Any]]]:
    """GNN findings of one file for the background review; None when no trained model is loaded."""
    if state.model is None:
        return None
    an = analyse(code, rel, 1, "json", None)
    return an.findings if an.detector == "gnn" else None


def _project(pid: str) -> "proj.Project":
    try:
        return store.get(pid)
    except KeyError:
        raise HTTPException(404, "Project not found.")


def _project_payload(p: "proj.Project") -> Dict[str, Any]:
    an = store.analysis(p)
    return {**p.card(), "skipped": p.meta.get("skipped", {}), "history": p.meta.get("history", [])[-50:],
            "ai_status": dict(p.ai_status), **proj.public_analysis(an),
            "files": sorted(an["files"].values(), key=lambda f: f["path"])}


async def _created(p: "proj.Project") -> Dict[str, Any]:
    payload = await run_in_threadpool(_project_payload, p)
    store.start_ai(p, _ai_findings)
    payload["ai_status"] = dict(p.ai_status)
    return payload


def _ingest_error(e: Exception) -> HTTPException:
    return HTTPException(400, str(e))


class GithubRequest(BaseModel):
    url: str = Field(..., max_length=300)


class ProjectFileWrite(BaseModel):
    path: str = Field(..., max_length=512)
    source: str = Field(..., max_length=MAX_SOURCE_CHARS)


class ProjectFileRef(BaseModel):
    path: str = Field(..., max_length=512)


class CompareRequest(BaseModel):
    before: str = Field(..., max_length=MAX_SOURCE_CHARS)
    after: str = Field(..., max_length=MAX_SOURCE_CHARS)
    file_name: str = Field("file.py", max_length=512)
    project_id: Optional[str] = Field(None, max_length=40, description="analyse both versions inside this project")


@app.get("/api/projects")
async def list_projects():
    return {"projects": store.list()}


@app.post("/api/projects/upload")
async def upload_project(request: Request, filename: str = "upload.py"):
    if int(request.headers.get("content-length") or 0) > proj.MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"The upload is larger than {proj.MAX_UPLOAD_BYTES // 2 ** 20} MB.")
    data = await request.body()
    try:
        p = await run_in_threadpool(store.from_upload, filename, data)
    except proj.IngestError as e:
        raise _ingest_error(e)
    return await _created(p)


@app.post("/api/projects/github")
async def github_project(req: GithubRequest):
    try:
        p = await run_in_threadpool(store.from_github, req.url)
    except proj.IngestError as e:
        raise _ingest_error(e)
    return await _created(p)


@app.post("/api/projects/sample")
async def sample_project():
    try:
        p = await run_in_threadpool(store.from_samples)
    except proj.IngestError as e:
        raise _ingest_error(e)
    return await _created(p)


@app.get("/api/projects/{pid}")
async def get_project(pid: str):
    p = _project(pid)
    if p.ai_status["state"] == "idle":       # e.g. after a server restart: resume the AI review
        return await _created(p)
    return await run_in_threadpool(_project_payload, p)


@app.get("/api/projects/{pid}/status")
async def project_status(pid: str):
    p = _project(pid)
    return {"ai_status": dict(p.ai_status)}


@app.delete("/api/projects/{pid}")
async def delete_project(pid: str):
    _project(pid)
    await run_in_threadpool(store.delete, pid)
    return {"deleted": pid}


@app.get("/api/projects/{pid}/file")
async def project_file(pid: str, path: str):
    p = _project(pid)
    try:
        source = p.read(path)
        original = p.safe_path(path, p.original_dir).read_text(encoding="utf-8", errors="replace")
    except KeyError:
        raise HTTPException(404, "File not found in this project.")
    an = await run_in_threadpool(store.analysis, p)
    return {"path": path, "source": source, "changed": source != original, "info": an["files"].get(path, {}),
            "issues": [proj._public(i) for i in an["issues"] if i["file"] == path],
            "entities": [{k: v for k, v in e.items() if k != "node"} for e in an["_ents"].get(path, [])],
            "duplicates": [g for g in an["duplicates"] if any(o["file"] == path for o in g["occurrences"])]}


@app.get("/api/projects/{pid}/original")
async def project_original(pid: str, path: str):
    p = _project(pid)
    try:
        return {"path": path, "source": p.safe_path(path, p.original_dir).read_text(encoding="utf-8", errors="replace")}
    except KeyError:
        raise HTTPException(404, "File not found in this project.")


@app.get("/api/projects/{pid}/graph")
async def project_graph(pid: str, kind: str = "modules", file: Optional[str] = None):
    p = _project(pid)
    an = await run_in_threadpool(store.analysis, p)
    if kind == "modules":
        return proj.module_graph(an)
    if kind == "calls":
        return await run_in_threadpool(proj.call_graph, an, file)
    if kind == "classes":
        return proj.class_graph(an)
    raise HTTPException(400, "kind must be modules, calls or classes")


def _structure_graph(code: str, rel: str, limit: int = 260) -> Dict[str, Any]:
    """The file's code property graph, reduced to what a person can read: definitions, decisions
    and calls (plus every node the model flagged), each nested under its nearest kept parent,
    with the model's smell probability per node."""
    an = analyse(code, rel, 1, "json", None)
    G = an.bundle.G
    prob = {nid: float(p) for nid, p in zip(an.bundle.node_ids, an.probs)}
    flagged = {f["node_id"] for f in an.flagged_nodes}
    parent: Dict[str, str] = {}
    for u, v, d in G.edges(data=True):
        if "AST" in edge_relations(d):
            parent[v] = u
    rank = {"METHOD": 0, "TYPE_DECL": 0, "CONTROL_STRUCTURE": 2, "RETURN": 3, "CALL": 3}
    cand = [n for n, a in G.nodes(data=True) if a.get("label") in rank or n in flagged]
    cand.sort(key=lambda n: (0 if G.nodes[n].get("label") in ("METHOD", "TYPE_DECL") else 1 if n in flagged else
                             rank.get(G.nodes[n].get("label"), 4), -prob.get(n, 0)))
    keep = set(cand[:limit])
    truncated = len(cand) > limit

    def up(n):
        seen = 0
        while n in parent and seen < 500:
            n = parent[n]
            seen += 1
            if n in keep:
                return n
        return None
    nodes, edges = [], []
    for n in keep:
        a = G.nodes[n]
        lab = a.get("label", "")
        name = a.get("name") or ""
        code_s = (a.get("code") or "").strip().replace("\n", " ")
        text = (f"class {name}" if lab == "TYPE_DECL" else
                ("module" if name == "<module>" else f"def {name}") if lab == "METHOD" else code_s[:48] or lab)
        nodes.append({"id": n, "label": text, "type": lab, "line": int(a.get("line_number") or 0),
                      "probability": round(prob.get(n, 0.0), 3), "flagged": n in flagged})
        p = up(n)
        if p is not None:
            edges.append({"source": p, "target": n, "relation": "contains"})
    for u, v, d in G.edges(data=True):
        if u in keep and v in keep and "CALL" in edge_relations(d) and u != v:
            edges.append({"source": u, "target": v, "relation": "calls"})
    return {"kind": "structure", "file": rel, "nodes": nodes, "edges": edges, "detector": an.detector,
            "threshold": an.threshold, "truncated": truncated}


@app.get("/api/projects/{pid}/structure")
async def project_structure(pid: str, path: str):
    p = _project(pid)
    try:
        code = p.read(path)
    except KeyError:
        raise HTTPException(404, "File not found in this project.")
    try:
        ast.parse(code)
    except SyntaxError as e:
        raise HTTPException(422, f"This file cannot be read (line {e.lineno}: {e.msg}).")
    return await run_in_threadpool(_structure_graph, code, path)


@app.post("/api/projects/{pid}/files")
async def write_project_file(pid: str, req: ProjectFileWrite):
    p = _project(pid)
    try:
        await run_in_threadpool(store.write_file, p, req.path, req.source)
    except KeyError:
        raise HTTPException(404, "File not found in this project.")
    except SyntaxError as e:
        raise HTTPException(422, f"The new version is not valid Python (line {e.lineno}: {e.msg}); nothing was saved.")
    return await _created(p)          # re-reviews the changed file; ai_status tells the dashboard to poll


@app.post("/api/projects/{pid}/restore")
async def restore_project_file(pid: str, req: ProjectFileRef):
    p = _project(pid)
    try:
        await run_in_threadpool(store.restore_file, p, req.path)
    except KeyError:
        raise HTTPException(404, "File not found in this project.")
    return await _created(p)


@app.get("/api/projects/{pid}/download")
async def download_project(pid: str):
    p = _project(pid)
    data = await run_in_threadpool(store.zip_bytes, p)
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", p.meta.get("name") or "project")[:60]
    return Response(content=data, media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{safe}.zip"'})


@app.post("/api/compare")
async def compare_versions(req: CompareRequest):
    for label, src in (("old", req.before), ("new", req.after)):
        try:
            ast.parse(src)
        except SyntaxError as e:
            raise HTTPException(422, f"The {label} version is not valid Python (line {e.lineno}: {e.msg}).")

    def run() -> Dict[str, Any]:
        rel, context, ai_ctx, ai_before = _safe_name(req.file_name), None, None, None
        if req.project_id:
            p = _project(req.project_id)
            name = req.file_name.replace("\\", "/")
            if name in p.paths():
                rel = name
                context = p.sources()
                ai_ctx = dict(p.ai)
                if rel in p.ai and context.get(rel) == req.before:
                    ai_before = p.ai[rel]                    # the review the project view already shows
        if ai_before is None:
            ai_before = _ai_findings(req.before, rel)
        ai_after = _ai_findings(req.after, rel)
        return proj.compare_sources(req.before, req.after, rel, context, ai_before, ai_after, ai_ctx)
    return await run_in_threadpool(run)


# Backward-compatible names used by evaluation scripts / tests
def parse_code_to_cpg(source_code: str, file_name: str) -> nx.DiGraph:
    return build_graph(source_code, file_name).G


__all__ = ["app", "state", "build_graph", "score_nodes", "analyse", "compress_cpg", "execute_file_write",
           "resolve_workspace_path", "extract_refactored_code_and_explanation", "validate_python",
           "NODE_TYPE_TO_IDX"]

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main_api:app", host=os.environ.get("NODUS_HOST", "127.0.0.1"), port=8000, reload=False)
