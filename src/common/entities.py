"""
Entity view of a CPG: which function / class each node belongs to.

Node-level scores and labels answer "is this AST node part of a smell?". Refactoring, the
expert ground truth (SmellyCodeDataset names a class or a method) and the LLM all work on
*entities*, so evaluation is also reported per entity:

* an entity is a METHOD (except the synthetic ``<module>``) or TYPE_DECL node;
* every node belongs to its innermost enclosing entity by line span; nested definitions
  form their own entity, module-level statements belong to none (``-1``);
* entity label = any node of the entity is positive, entity score = max node probability.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

ENTITY_TYPES = ("METHOD", "TYPE_DECL")
MODULE_NAME = "<module>"


def entity_ids(node_types: Sequence[str], node_names: Optional[Sequence[str]],
               starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Per node: index of its innermost enclosing entity node, or -1."""
    types = np.asarray(node_types)
    n = types.size
    starts = np.asarray(starts, dtype=np.int64).reshape(-1)
    ends = np.asarray(ends, dtype=np.int64).reshape(-1)
    out = np.full(n, -1, dtype=np.int64)
    if n == 0 or starts.size != n or ends.size != n:
        return out
    is_ent = np.isin(types, ENTITY_TYPES) & (starts > 0) & (ends >= starts)
    if node_names is not None and len(node_names) == n:
        is_ent &= np.asarray(node_names, dtype=object) != MODULE_NAME
    ent = np.flatnonzero(is_ent)
    if ent.size == 0:
        return out
    # widest first, so inner (narrower) entities overwrite their enclosing ones;
    # ties (same span) keep the later node index, which is deterministic
    order = ent[np.lexsort((ent, -(ends[ent] - starts[ent])))]
    valid = starts > 0
    for e in order:
        inside = valid & (starts >= starts[e]) & (ends <= ends[e])
        out[inside] = e
    out[order] = order          # an entity node always belongs to itself
    return out


def aggregate(keys: np.ndarray, y: np.ndarray, p: np.ndarray,
              extra: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, np.ndarray]:
    """Group node arrays by entity key (keys < 0 are dropped): label = max y, score = max p;
    each ``extra`` boolean array is OR-ed per entity."""
    keep = keys >= 0
    if not keep.any():
        return {"y": np.zeros(0, np.int64), "p": np.zeros(0), **{k: np.zeros(0, bool) for k in (extra or {})}}
    uniq, inv = np.unique(keys[keep], return_inverse=True)
    m = uniq.size
    ey = np.zeros(m, dtype=np.int64)
    ep = np.full(m, -np.inf)
    np.maximum.at(ey, inv, y[keep].astype(np.int64))
    np.maximum.at(ep, inv, p[keep].astype(np.float64))
    out = {"y": ey, "p": ep}
    for k, v in (extra or {}).items():
        acc = np.zeros(m, dtype=bool)
        np.logical_or.at(acc, inv, v[keep].astype(bool))
        out[k] = acc
    return out
