import numpy as np
import torch

from conftest import SAMPLE
from src.common.cpg_schema import FEATURE_SCHEMA_VERSION
from src.data_prep.graph_converter import CPGGraphConverter
from src.data_prep.legacy_v1 import build_legacy_graph, legacy_tensors
from src.data_prep.python_cpg import build_python_cpg
from src.gnn.embedder import node_texts, scale_structural
from src.gnn.gnn_model import NodusGNN
from src.gnn.train import NodeBudgetBatchSampler, compute_metrics, to_lean


def test_node_texts_prefix_type():
    data = CPGGraphConverter.convert_to_pyg_data(build_python_cpg(SAMPLE, "s.py"), "g", "s.py")
    texts = node_texts(data)
    assert len(texts) == data.num_nodes and texts[0].startswith("__file__")


def test_scale_structural_v2_identity_and_v1_log():
    x = torch.rand(5, 26)
    assert torch.equal(scale_structural(x, FEATURE_SCHEMA_VERSION), x)
    v1 = torch.zeros(3, 24)
    v1[:, 21:24] = 9.0
    assert torch.allclose(scale_structural(v1, 1)[:, 21:24], torch.log1p(torch.tensor(9.0)))


def test_legacy_featurizer_shape():
    ids, x, ei, ea, types, codes = legacy_tensors(build_legacy_graph(SAMPLE))
    assert x.shape == (len(ids), 24) and ei.size(1) == ea.numel() and int(ea.max()) <= 1


def test_compute_metrics_threshold():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.6, 0.4, 0.9])
    m = compute_metrics(y, p, threshold=0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)
    assert m["roc_auc"] == 0.75 and 0 <= m["best_threshold"] <= 1


def test_sampler_respects_budget():
    s = NodeBudgetBatchSampler([5, 5, 5, 20, 1], list(range(5)), max_nodes=10, max_graphs=2, shuffle=False)
    batches = list(s)
    assert batches == [[0, 1], [2], [3], [4]]


def test_multitask_forward_backward_cpu():
    G = build_python_cpg(SAMPLE, "s.py")
    d = CPGGraphConverter.convert_to_pyg_data(G, "g", "s.py")
    n = d.num_nodes
    d.y = torch.zeros(n)
    d.y[: n // 3] = 1
    d.y_smell = torch.zeros(n, 4, dtype=torch.bool)
    d.y_smell[: n // 3, 1] = True
    d.train_mask = torch.ones(n, dtype=torch.bool)
    lean = to_lean(d)
    assert lean.test_mask.sum() == 0 and lean.y_smell.shape == (n, 4)
    model = NodusGNN(in_dim=lean.x.size(1), hidden_dim=32, heads=4, num_smell_types=4)
    logits, types = model.forward_all(lean.x, lean.edge_index, lean.edge_attr)
    assert logits.shape == (n,) and types.shape == (n, 4)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, lean.y) + types.mean()
    loss.backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
    legacy = NodusGNN(in_dim=lean.x.size(1), hidden_dim=32, heads=4)       # old checkpoints: no type head
    assert legacy.forward_all(lean.x, lean.edge_index, lean.edge_attr)[1] is None
