#!/usr/bin/env python3
"""
Nodus - Architecture-Aware Multi-Agent System for Repository-Level Refactoring
Phase 2 / Step 3: GNN Flaw Detector (src/gnn/gnn_model.py)

Node-level binary classifier (smelly vs clean) over Code Property Graphs.

Architecture (default: GATv2, 3 layers, hidden 128):
    x [N, F] --Linear--> h0 [N, H]
    for l in 1..L:
        h_l = h_{l-1} + Dropout(GELU(Norm(Conv_l(h_{l-1}, A, e))))     (pre-activation residual)
    logits = MLP(concat(h_0, h_L))  -> [N]                              (jumping knowledge, 2 ends)

Edge handling:
  * CPG edges are directed (AST parent->child, CFG, DDG ...). Information must also
    flow child->parent, so every edge (u->v, type t) is complemented by a reverse
    edge (v->u, type t + NUM_EDGE_TYPES). Edge types are embedded (nn.Embedding) and
    fed to the attention (GATv2 edge_dim) / message function (GINE).
  * Batching: PyG's DataLoader concatenates graphs into one disconnected graph whose
    adjacency is block-diagonal - edge_index of graph k is offset by sum_{j<k} N_j.
    No dense N x N matrix is ever materialised; all message passing is scatter-based
    over the sparse COO edge list, so memory is O(N*H + E*heads), not O(N^2).

VRAM levers exposed here: `hidden_dim`, `heads`, `num_layers`, and
`gradient_checkpointing` (recomputes each conv in backward instead of storing
its activations/attention coefficients - trades ~30% compute for a large cut in
activation memory on big graphs).
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch_geometric.nn import GATv2Conv, GINEConv

NUM_EDGE_TYPES = 10  # graph_converter.CPG_EDGE_TYPES values 0..9


def add_reverse_edges(edge_index: torch.Tensor, edge_type: torch.Tensor,
                      num_edge_types: int = NUM_EDGE_TYPES):
    """(u->v, t)  ->  {(u->v, t), (v->u, t + num_edge_types)}."""
    rev = edge_index.flip(0)
    return (torch.cat([edge_index, rev], dim=1),
            torch.cat([edge_type, edge_type + num_edge_types], dim=0))


class NodusGNN(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 3,
        arch: str = "gatv2",
        heads: int = 4,
        dropout: float = 0.3,
        edge_emb_dim: int = 16,
        num_edge_types: int = NUM_EDGE_TYPES,
        bidirectional: bool = True,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        if not 2 <= num_layers <= 3:
            raise ValueError("num_layers must be 2 or 3 (per Phase-2 spec).")
        arch = arch.lower()
        if arch not in {"gatv2", "gin"}:
            raise ValueError("arch must be 'gatv2' or 'gin'.")
        if arch == "gatv2" and hidden_dim % heads != 0:
            raise ValueError("hidden_dim must be divisible by heads for GATv2.")

        self.config = dict(in_dim=in_dim, hidden_dim=hidden_dim, num_layers=num_layers, arch=arch,
                           heads=heads, dropout=dropout, edge_emb_dim=edge_emb_dim,
                           num_edge_types=num_edge_types, bidirectional=bidirectional)
        self.arch = arch
        self.dropout = dropout
        self.num_edge_types = num_edge_types
        self.bidirectional = bidirectional
        self.gradient_checkpointing = gradient_checkpointing

        total_edge_types = num_edge_types * (2 if bidirectional else 1)
        self.edge_emb = nn.Embedding(total_edge_types, edge_emb_dim)

        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            if arch == "gatv2":
                conv = GATv2Conv(
                    hidden_dim, hidden_dim // heads, heads=heads, concat=True,
                    dropout=dropout, edge_dim=edge_emb_dim, add_self_loops=True,
                    fill_value="mean", share_weights=False,
                )
            else:
                mlp = nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                conv = GINEConv(mlp, train_eps=True, edge_dim=edge_emb_dim)
            self.convs.append(conv)
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.edge_emb.weight, std=0.1)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for conv in self.convs:
            conv.reset_parameters()

    def set_output_bias(self, pos_rate: float) -> None:
        """Initialise the final bias to log(p/(1-p)) so training starts at the empirical prior."""
        p = float(min(max(pos_rate, 1e-4), 1 - 1e-4))
        with torch.no_grad():
            self.head[-1].bias.fill_(torch.logit(torch.tensor(p)).item())

    def _conv_block(self, i: int, h: torch.Tensor, edge_index: torch.Tensor,
                    e: torch.Tensor) -> torch.Tensor:
        out = self.convs[i](h, edge_index, e)
        out = self.norms[i](out)
        out = F.gelu(out)
        out = F.dropout(out, p=self.dropout, training=self.training)
        return h + out

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_type: Optional[torch.Tensor] = None) -> torch.Tensor:
        if edge_type is None:
            edge_type = torch.zeros(edge_index.size(1), dtype=torch.long, device=edge_index.device)
        edge_type = edge_type.view(-1).long().clamp_(0, self.num_edge_types - 1)
        if self.bidirectional:
            edge_index, edge_type = add_reverse_edges(edge_index, edge_type, self.num_edge_types)
        e = self.edge_emb(edge_type)

        h0 = self.input_proj(x)
        h = h0
        for i in range(len(self.convs)):
            if self.gradient_checkpointing and self.training and h.requires_grad:
                h = checkpoint(self._conv_block, i, h, edge_index, e, use_reentrant=False)
            else:
                h = self._conv_block(i, h, edge_index, e)

        return self.head(torch.cat([h0, h], dim=-1)).squeeze(-1)  # [N] raw logits

    @torch.no_grad()
    def predict_proba(self, x, edge_index, edge_type=None) -> torch.Tensor:
        was_training = self.training
        self.eval()
        p = torch.sigmoid(self.forward(x, edge_index, edge_type).float())
        self.train(was_training)
        return p

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
