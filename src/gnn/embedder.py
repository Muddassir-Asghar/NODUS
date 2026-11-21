#!/usr/bin/env python3
"""
Nodus - Architecture-Aware Multi-Agent System for Repository-Level Refactoring
Phase 2 / Step 2: Node Feature Embedder (src/gnn/embedder.py)

Turns the raw `node_codes` / `CODE` strings of every node into a fixed-size dense
vector and concatenates it with the Phase-1 structural features.

Pipeline (CPU only -> zero VRAM):
    code string
      -> code-aware tokenizer (identifiers + camelCase/snake_case sub-tokens + operators)
      -> TF-IDF (sublinear tf, L2 norm, sparse CSR)
      -> TruncatedSVD to `--dim` (default 128)   [Latent Semantic Analysis]
      -> L2 row normalisation
    final x = [ structural (STRUCT_DIM, src/common/cpg_schema.py) | semantic (dim) ]  float32

Node text is produced by ``node_texts()`` (type token + code), the *only* function used
both here and by the API at inference time, so training and serving see identical input.

Why TF-IDF + SVD rather than TF-IDF(max_features=128): truncating the vocabulary to
128 terms throws away almost all identifiers; SVD keeps the dominant co-occurrence
directions of the *whole* vocabulary in 128 dense dims at negligible cost.

The fitted vectorizer + SVD are persisted (joblib) so inference on new repositories
in later phases uses exactly the same feature space.
"""

import argparse
import gc
import importlib
import json
import logging
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from typing import Iterator, List, Optional

import joblib
import numpy as np
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("nodus.embedder")

from src.common.cpg_schema import FEATURE_SCHEMA_VERSION, STRUCT_DIM, node_text  # noqa: E402

# Legacy (feature schema v1, Phase 4) layout: 19 one-hot types + 5 raw numeric columns.
_V1_NUM_NODE_TYPES = 19
_V1_STRUCT_DIM = _V1_NUM_NODE_TYPES + 5
_V1_DEGREE_COLS = [_V1_NUM_NODE_TYPES + 2, _V1_NUM_NODE_TYPES + 3, _V1_NUM_NODE_TYPES + 4]

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|==|!=|<=|>=|->|\*\*|//|[+\-*/%<>=!&|^~@.:,()\[\]{}]")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
MAX_CODE_CHARS = 512  # long literals/blocks add noise and memory; truncate


def code_tokenizer(text: str) -> List[str]:
    """Code-aware tokenizer: full identifiers, their sub-tokens, numbers and operators."""
    tokens: List[str] = []
    for tok in _IDENT_RE.findall(text[:MAX_CODE_CHARS]):
        if tok[0].isalpha() or tok[0] == "_":
            low = tok.lower()
            tokens.append(low)
            parts = [p.lower() for seg in tok.split("_") if seg for p in _CAMEL_RE.findall(seg)]
            if len(parts) > 1:
                tokens.extend(parts)
        elif tok[0].isdigit():
            tokens.append("<num>")
        else:
            tokens.append(tok)
    return tokens


def _importable_tokenizer():
    """
    Returns `code_tokenizer` from the importable module path so the pickled vectorizer
    references `src.gnn.embedder.code_tokenizer` (loadable anywhere) instead of `__main__`.
    """
    if __name__ == "__main__":
        try:
            return importlib.import_module("src.gnn.embedder").code_tokenizer
        except Exception as e:  # pragma: no cover
            logger.warning(f"Could not import src.gnn.embedder ({e}); pickle will reference __main__.")
    return code_tokenizer


def node_texts(data) -> List[str]:
    """Embedder input for every node: '__<type>__ <code>' (identical at train and inference)."""
    codes = getattr(data, "node_codes", None)
    if codes is None:
        codes = getattr(data, "CODE", None)
    if codes is None:
        raise AttributeError("Graph has neither 'node_codes' nor 'CODE' attribute.")
    if len(codes) != int(data.num_nodes):
        raise ValueError(f"{len(codes)} code strings for {int(data.num_nodes)} nodes.")
    types = getattr(data, "node_types", None)
    if types is None or len(types) != len(codes):
        types = ["unknown"] * len(codes)
    return [node_text(t, c) for t, c in zip(types, codes)]


get_node_codes = node_texts  # backward-compatible name


class CodeEmbedder:
    def __init__(self, dim: int = 128, max_features: int = 50000, min_df: int = 1, seed: int = 42):
        self.dim = dim
        self.vectorizer = TfidfVectorizer(
            tokenizer=_importable_tokenizer(),
            lowercase=False,          # tokenizer already lower-cases identifiers
            token_pattern=None,
            ngram_range=(1, 2),
            max_features=max_features,
            min_df=min_df,
            sublinear_tf=True,
            dtype=np.float32,
        )
        self.svd: Optional[TruncatedSVD] = None
        self.seed = seed
        self.out_dim = dim

    def fit(self, corpus: List[str]) -> "CodeEmbedder":
        if not corpus:
            raise ValueError("Empty corpus; nothing to fit.")
        tfidf = self.vectorizer.fit_transform(corpus)
        vocab = tfidf.shape[1]
        logger.info(f"TF-IDF fitted: {tfidf.shape[0]} docs x {vocab} terms (nnz={tfidf.nnz}).")
        # TruncatedSVD needs n_components < n_features; pad with zeros if vocab is tiny
        n_comp = min(self.dim, max(1, vocab - 1), max(1, tfidf.shape[0] - 1))
        self.svd = TruncatedSVD(n_components=n_comp, algorithm="randomized", n_iter=7,
                                random_state=self.seed)
        self.svd.fit(tfidf)
        logger.info(f"SVD fitted: {n_comp} components, explained variance "
                    f"{self.svd.explained_variance_ratio_.sum():.2%}.")
        del tfidf
        gc.collect()
        return self

    def transform(self, codes: List[str]) -> torch.Tensor:
        if self.svd is None:
            raise RuntimeError("Embedder not fitted.")
        z = self.svd.transform(self.vectorizer.transform(codes)).astype(np.float32, copy=False)
        z = normalize(z, norm="l2", axis=1, copy=False)
        if z.shape[1] < self.dim:  # zero-pad when vocabulary was smaller than dim
            z = np.pad(z, ((0, 0), (0, self.dim - z.shape[1])))
        return torch.from_numpy(np.ascontiguousarray(z))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"vectorizer": self.vectorizer, "svd": self.svd, "dim": self.dim}, path)
        logger.info(f"Embedder saved to {path}")

    @classmethod
    def load(cls, path: Path) -> "CodeEmbedder":
        blob = joblib.load(path)
        obj = cls(dim=blob["dim"])
        obj.vectorizer, obj.svd = blob["vectorizer"], blob["svd"]
        return obj


def scale_structural(x: torch.Tensor, feature_schema: int = FEATURE_SCHEMA_VERSION) -> torch.Tensor:
    """
    Schema v2 features are already scaled by cpg_schema.structural_features (identity here).
    Schema v1 (Phase-4 graphs) stored raw degree counts: log1p them as before.
    """
    x = x.to(torch.float32).clone()
    if feature_schema < 2 and x.size(1) == _V1_STRUCT_DIM:
        x[:, _V1_DEGREE_COLS] = torch.log1p(x[:, _V1_DEGREE_COLS].clamp_min(0))
    return x


def iter_graphs(in_dir: Path) -> Iterator[Path]:
    yield from sorted(in_dir.glob("*.pt"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Nodus Phase 2 - TF-IDF/LSA node code embedder")
    parser.add_argument("--in-dir", default="data/labeled")
    parser.add_argument("--out-dir", default="data/embedded")
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--max-features", type=int, default=50000)
    parser.add_argument("--min-df", type=int, default=2)
    parser.add_argument("--fit-on", default="train", choices=["train", "all"],
                        help="train: fit TF-IDF/SVD only on train-mask nodes (no val leakage).")
    parser.add_argument("--embedder-path", default="src/gnn/weights/embedder.joblib")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    in_dir, out_dir = Path(args.in_dir), Path(args.out_dir)
    files = list(iter_graphs(in_dir))
    if not files:
        logger.error(f"No .pt files in {in_dir}. Run label_mapper.py first.")
        sys.exit(1)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pass 1: collect the fitting corpus (strings only; tensors are released immediately)
    corpus: List[str] = []
    for f in files:
        try:
            data = torch.load(f, map_location="cpu", weights_only=False)
            codes = get_node_codes(data)
            if args.fit_on == "train" and getattr(data, "train_mask", None) is not None:
                # only nodes of training files: val/test/expert text never shapes the vocabulary
                idx = data.train_mask.nonzero(as_tuple=True)[0].tolist()
                codes = [codes[i] for i in idx]
            corpus.extend(codes)
            del data
        except Exception as e:
            logger.error(f"Pass 1 failed for {f.name}: {e}")
    logger.info(f"Fitting corpus: {len(corpus)} node strings from {len(files)} graphs.")

    min_df = args.min_df if len(corpus) >= 1000 else 1
    embedder = CodeEmbedder(dim=args.dim, max_features=args.max_features, min_df=min_df, seed=args.seed)
    embedder.fit(corpus)
    del corpus
    gc.collect()
    embedder.save(Path(args.embedder_path))

    # Pass 2: transform graph-by-graph and write
    ok = failed = 0
    feat_dim = None
    for f in files:
        try:
            data = torch.load(f, map_location="cpu", weights_only=False)
            sem = embedder.transform(get_node_codes(data))
            schema = int(getattr(data, "feature_schema", 1))
            struct = scale_structural(data.x, schema) if getattr(data, "x", None) is not None \
                else torch.zeros((int(data.num_nodes), STRUCT_DIM))
            data.x = torch.cat([struct, sem], dim=1).contiguous()
            data.x_struct_dim = struct.size(1)
            if not torch.isfinite(data.x).all():
                raise ValueError("Non-finite values in embedded features.")
            feat_dim = data.x.size(1)
            torch.save(data, out_dir / f.name)
            ok += 1
            del data, sem, struct
        except Exception as e:
            failed += 1
            logger.error(f"Pass 2 failed for {f.name}: {e}", exc_info=True)
        finally:
            gc.collect()

    meta = {"feature_dim": feat_dim, "struct_dim": int(feat_dim - args.dim) if feat_dim else STRUCT_DIM,
            "semantic_dim": args.dim, "embedder_path": args.embedder_path, "fit_on": args.fit_on,
            "feature_schema": FEATURE_SCHEMA_VERSION,
            "explained_variance": float(embedder.svd.explained_variance_ratio_.sum()),
            "graphs_embedded": ok, "graphs_failed": failed}
    with open(out_dir / "embedding_meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    logger.info("=== Embedding Summary ===")
    logger.info(f"Graphs embedded: {ok} (failed: {failed}); node feature dim = {feat_dim}")


if __name__ == "__main__":
    main()
