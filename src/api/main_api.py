#!/usr/bin/env python3
"""
Nodus - Architecture-Aware Multi-Agent System for Repository-Level Refactoring
Phase 3: Production FastAPI Backend (src/api/main_api.py)

Exposes the /analyze-and-refactor endpoint to:
1. Accept raw Python source code strings.
2. Generate the Code Property Graph (CPG) via Joern parsing (with native AST fallback).
3. Execute Phase 2 GNN inference (NodusGNN GATv2) to identify code smells.
4. Compress and prune the CPG context using the Context Compression Engine.
5. Query local Qwen-2.5-Coder via Ollama to produce architectural refactoring patches.

Strictly adheres to an 8GB VRAM envelope (RTX 5060 Laptop): CPU offload for Joern
and graph converter, eval-mode GNN on GPU or CPU, and 4-bit Ollama quantization.
"""

import ast
import gc
import logging
import os
import sys
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import networkx as nx
import torch
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Ensure project root is available in module path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.compression import compress_cpg
from src.api.ollama_client import OllamaClient
from src.data_prep.cpg_extractor import JoernExtractor
from src.data_prep.graph_converter import CPGGraphConverter
from src.gnn.embedder import CodeEmbedder, scale_structural
from src.gnn.gnn_model import NodusGNN

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("nodus.api")

# Device selection: GNN inference can run on CPU or CUDA.
# Running GNN inference on CPU leaves 100% of the 8GB VRAM for Ollama (4.5GB)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Paths to trained model artifacts
WEIGHTS_PATH = PROJECT_ROOT / "src" / "gnn" / "weights" / "best_model.pth"
EMBEDDER_PATH = PROJECT_ROOT / "src" / "gnn" / "weights" / "embedder.joblib"


class PipelineState:
    """Singleton holding loaded models and parsers to avoid redundant initialization."""
    def __init__(self):
        self.model: Optional[NodusGNN] = None
        self.embedder: Optional[CodeEmbedder] = None
        self.threshold: float = 0.5
        self.feature_dim: int = 152
        self.joern_extractor: Optional[JoernExtractor] = None
        self.graph_converter: Optional[CPGGraphConverter] = None
        self.ollama_client: Optional[OllamaClient] = None
        self.is_loaded: bool = False

    def load_resources(self):
        if self.is_loaded:
            return
        logger.info(f"Initializing Nodus Pipeline Services (Target Device: {DEVICE})...")
        self.joern_extractor = JoernExtractor(timeout=120)
        self.graph_converter = CPGGraphConverter()
        self.ollama_client = OllamaClient()

        # Load Embedder
        if EMBEDDER_PATH.exists():
            logger.info(f"Loading TF-IDF/SVD Embedder from {EMBEDDER_PATH}...")
            self.embedder = CodeEmbedder.load(EMBEDDER_PATH)
        else:
            logger.warning(f"Embedder file {EMBEDDER_PATH} not found. Runtime text fallback will be used.")

        # Load GNN Checkpoint
        if WEIGHTS_PATH.exists():
            logger.info(f"Loading NodusGNN weights from {WEIGHTS_PATH}...")
            checkpoint = torch.load(WEIGHTS_PATH, map_location=DEVICE, weights_only=False)
            cfg = checkpoint.get("model_config", {})
            self.threshold = float(checkpoint.get("threshold", 0.5))
            self.feature_dim = checkpoint.get("feature_dim", 152)

            in_dim = cfg.get("in_dim", self.feature_dim)
            hidden_dim = cfg.get("hidden_dim", 128)
            num_layers = cfg.get("num_layers", 3)
            arch = cfg.get("arch", "gatv2")
            heads = cfg.get("heads", 4)
            dropout = cfg.get("dropout", 0.3)
            edge_emb_dim = cfg.get("edge_emb_dim", 16)
            num_edge_types = cfg.get("num_edge_types", 10)
            bidirectional = cfg.get("bidirectional", True)

            self.model = NodusGNN(
                in_dim=in_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                arch=arch,
                heads=heads,
                dropout=dropout,
                edge_emb_dim=edge_emb_dim,
                num_edge_types=num_edge_types,
                bidirectional=bidirectional
            ).to(DEVICE)
            self.model.load_state_dict(checkpoint["model_state"])
            self.model.eval()
            logger.info(f"NodusGNN successfully loaded (Decision threshold: {self.threshold:.4f}).")
        else:
            logger.warning(f"GNN weights not found at {WEIGHTS_PATH}. Will flag heuristics fallback.")
        self.is_loaded = True


state = PipelineState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Load ML models and parsers
    logger.info("FastAPI server starting up...")
    state.load_resources()
    logger.info("Nodus Pipeline Services ready for inference.")
    yield
    # Shutdown: Free resources
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


app = FastAPI(
    title="Nodus Architecture-Aware Refactoring API",
    version="1.0.0",
    description="Context Compression Engine and Multi-Agent Code Smells Refactoring Backend",
    lifespan=lifespan
)

# Enable CORS for frontend/client interactions
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request and Response Schemas
class AnalyzeRequest(BaseModel):
    source_code: str = Field(..., description="Raw Python code to parse and refactor.")
    file_name: Optional[str] = Field("snippet.py", description="Optional filename identifier.")
    k_hop: Optional[int] = Field(2, ge=1, le=4, description="Radius for neighborhood graph retention.")
    format: Optional[str] = Field("yaml", description="Format for graph compression: 'yaml' or 'json'.")
    invoke_llm: Optional[bool] = Field(True, description="Whether to query Ollama for an automated patch.")
    custom_threshold: Optional[float] = Field(None, ge=0.0, le=1.0, description="Override GNN classification threshold.")


class AnalyzeResponse(BaseModel):
    success: bool
    file_name: str
    total_nodes: int
    flagged_smelly_nodes: List[Dict[str, Any]]
    compression_summary: Dict[str, Any]
    compressed_graph_context: str
    refactored_code_patch: Optional[str] = None
    llm_metrics: Optional[Dict[str, Any]] = None
    execution_time_seconds: float
    error_message: Optional[str] = None


@app.get("/health", status_code=status.HTTP_200_OK)
async def health_check():
    """System health check and Ollama connectivity status."""
    ollama_status = await state.ollama_client.check_health() if state.ollama_client else {"status": "uninitialized"}
    return {
        "status": "healthy",
        "device": str(DEVICE),
        "cuda_available": torch.cuda.is_available(),
        "gnn_model_loaded": state.model is not None,
        "embedder_loaded": state.embedder is not None,
        "classification_threshold": state.threshold,
        "ollama": ollama_status
    }


def parse_code_to_cpg(source_code: str, file_name: str) -> nx.DiGraph:
    """
    Parses source code into a CPG DiGraph using Joern CLI if available,
    falling back to Python standard ast parser.
    """
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_file = Path(temp_dir) / file_name
        temp_file.write_text(source_code, encoding="utf-8")
        cpg_out_dir = Path(temp_dir) / "cpg_out"
        cpg_out_dir.mkdir()

        # Attempt Joern parse if binaries are present
        if state.joern_extractor and state.joern_extractor.joern_parse_cmd:
            try:
                success = state.joern_extractor.parse_and_export(temp_file, cpg_out_dir)
                if success:
                    G = state.graph_converter.build_networkx_graph_from_target(cpg_out_dir, slug=file_name)
                    if G.number_of_nodes() > 0:
                        logger.info(f"Successfully generated CPG via Joern: {G.number_of_nodes()} nodes.")
                        return G
            except Exception as e:
                logger.warning(f"Joern extraction encountered error ({e}). Transitioning to AST fallback.")

        # Resilient AST/CFG Parser Fallback
        logger.info("Executing native AST/CFG structural parser fallback.")
        G = state.graph_converter.parse_raw_python_ast(temp_file)
        return G


def run_gnn_inference(
    G: nx.DiGraph,
    source_code: str,
    threshold: float
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Runs NodusGNN over the parsed CPG to identify anomalous/smelly nodes.
    Returns (flagged_node_ids, detailed_flagged_list).
    """
    if G.number_of_nodes() == 0:
        return [], []

    node_list = list(G.nodes())
    pyg_data = state.graph_converter.convert_to_pyg_data(G, graph_id="snippet", source_rel_path="snippet.py")
    if pyg_data is None:
        return [], []

    # If model is loaded, compute deep embeddings and run inference
    if state.model is not None:
        try:
            # 1. Structural features
            x_struct = scale_structural(pyg_data.x)

            # 2. Semantic embeddings
            if state.embedder is not None:
                codes = getattr(pyg_data, "node_codes", [""] * pyg_data.num_nodes)
                types = getattr(pyg_data, "node_types", ["UNKNOWN"] * pyg_data.num_nodes)
                corpus = [f"__{str(t).lower()}__ {c}" for t, c in zip(types, codes)]
                sem_emb = state.embedder.transform(corpus)
                x_full = torch.cat([x_struct, sem_emb], dim=-1).to(DEVICE)
            else:
                # Pad to expected feature dim if embedder is unavailable
                pad_size = max(0, state.feature_dim - x_struct.shape[1])
                x_full = torch.cat([x_struct, torch.zeros((x_struct.shape[0], pad_size))], dim=-1).to(DEVICE)

            edge_index = pyg_data.edge_index.to(DEVICE)
            edge_attr = pyg_data.edge_attr.to(DEVICE)

            with torch.no_grad():
                probs = state.model.predict_proba(x_full, edge_index, edge_attr).cpu().numpy()

            flagged_ids = []
            detailed = []
            for idx, prob_val in enumerate(probs):
                if float(prob_val) >= threshold:
                    node_id = str(node_list[idx])
                    flagged_ids.append(node_id)
                    attrs = G.nodes[node_id]
                    detailed.append({
                        "node_id": node_id,
                        "label": attrs.get("label", "UNKNOWN"),
                        "name": attrs.get("name", ""),
                        "line": attrs.get("line_number", 1),
                        "smell_probability": float(prob_val)
                    })

            logger.info(f"GNN flagged {len(flagged_ids)} problematic nodes (threshold: {threshold:.3f}).")
            return flagged_ids, detailed

        except Exception as e:
            logger.error(f"GNN inference failed ({e}). Proceeding to structural heuristic fallback.", exc_info=True)

    # Heuristic fallback if model checkpoint not present or on tensor mismatch
    logger.info("Applying heuristic smell detector (Long Method / Large Block).")
    flagged_ids = []
    detailed = []
    for node_id, attrs in G.nodes(data=True):
        lbl = str(attrs.get("label", "")).upper()
        deg = G.degree(node_id)
        # Methods or Control Structures with high degree or large code length
        if (lbl in {"METHOD", "TYPE_DECL", "CONTROL_STRUCTURE"} and deg >= 4) or lbl == "METHOD":
            flagged_ids.append(str(node_id))
            detailed.append({
                "node_id": str(node_id),
                "label": lbl,
                "name": attrs.get("name", ""),
                "line": attrs.get("line_number", 1),
                "smell_probability": 0.85
            })

    return flagged_ids, detailed


@app.post("/analyze-and-refactor", response_model=AnalyzeResponse)
async def analyze_and_refactor(req: AnalyzeRequest):
    """
    End-to-End Analysis and Refactoring Pipeline:
    1. Parse raw Python code into CPG.
    2. Run GNN node-level flaw detection.
    3. Prune peripheral nodes with Context Compression Engine.
    4. Send compressed YAML context to local Qwen-2.5-Coder LLM via Ollama.
    """
    start_time = time.time()
    code = req.source_code.strip()

    if not code:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Source code string cannot be empty."
        )

    # Step 1: Parse to CPG
    try:
        G = parse_code_to_cpg(code, req.file_name)
    except Exception as e:
        logger.error(f"Error parsing source code: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to parse source code into CPG: {str(e)}"
        )

    # Step 2: GNN Flaw Detection
    active_threshold = req.custom_threshold if req.custom_threshold is not None else state.threshold
    flagged_ids, detailed_smells = run_gnn_inference(G, code, active_threshold)

    # Step 3: Context Compression
    try:
        compression_schema, compressed_text = compress_cpg(
            graph=G,
            flagged_node_ids=flagged_ids,
            k_hop=req.k_hop,
            output_format=req.format
        )
    except Exception as e:
        logger.error(f"Error during context compression: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Context compression failed: {str(e)}"
        )

    # Step 4: Local LLM Refactoring Patch via Ollama
    refactored_patch = None
    llm_metrics = None

    if req.invoke_llm:
        smell_summary_text = "\n".join([
            f"- Node {s['node_id']} ({s['label']}) at line {s['line']}: probability {s.get('smell_probability', 0):.2f}"
            for s in detailed_smells
        ]) or "No high-confidence smells detected; perform structural cleanup and dead-code removal."

        llm_res = await state.ollama_client.generate_refactoring(
            source_code=code,
            compressed_graph_str=compressed_text,
            smell_details=smell_summary_text
        )

        if llm_res.get("success"):
            refactored_patch = llm_res.get("refactored_patch")
            llm_metrics = {
                "model": llm_res.get("model"),
                "eval_tokens": llm_res.get("eval_tokens"),
                "duration_seconds": llm_res.get("duration_seconds")
            }
        else:
            logger.warning(f"Ollama generation note: {llm_res.get('error')}")
            llm_metrics = {"error": llm_res.get("error")}

    elapsed = round(time.time() - start_time, 3)

    return AnalyzeResponse(
        success=True,
        file_name=req.file_name,
        total_nodes=G.number_of_nodes(),
        flagged_smelly_nodes=detailed_smells,
        compression_summary=compression_schema.get("summary", {}),
        compressed_graph_context=compressed_text,
        refactored_code_patch=refactored_patch,
        llm_metrics=llm_metrics,
        execution_time_seconds=elapsed
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main_api:app", host="0.0.0.0", port=8000, reload=True)
