"""GNN for one molecule-level target."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_max_pool, global_mean_pool


def split_output(output):
    """Hetero output [B, 2] -> (mu, sigma). sigma = softplus(raw) + 1e-3."""
    return output[:, 0], F.softplus(output[:, 1]) + 1e-3


class GNN(nn.Module):
    def __init__(self, node_dim, edge_dim, hidden=256, depth=3, dropout=0.1, hetero=False):
        super().__init__()
        self.hetero = hetero
        self.dropout = dropout
        self.encoder = nn.Linear(node_dim, hidden)
        self.convs = nn.ModuleList([
            GINEConv(nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden)),
                     edge_dim=edge_dim) for _ in range(depth)])
        self.norms = nn.ModuleList([nn.BatchNorm1d(hidden) for _ in range(depth)])
        out = 2 if hetero else 1
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, out))

    def embed(self, batch):
        """Pooled molecule embedding [B, 2 * hidden] (mean and max pooling)."""
        h = self.encoder(batch.x)
        for conv, norm in zip(self.convs, self.norms):
            update = conv(h, batch.edge_index, batch.edge_attr)
            update = F.dropout(F.relu(norm(update)), p=self.dropout, training=self.training)
            h = h + update  # residual connection
        return torch.cat([global_mean_pool(h, batch.batch), global_max_pool(h, batch.batch)], dim=1)

    def forward(self, batch):
        """Raw output: [B, 1] logit, or [B, 2] (mu, raw sigma) if hetero."""
        return self.head(self.embed(batch))


class Hybrid(nn.Module):
    """GNN graph embedding g plus a descriptor embedding d (batch.desc), fused by concat or a learned gate."""

    def __init__(self, node_dim, edge_dim, desc_dim, hidden=64, depth=5, dropout=0.4, desc_hidden=128,
                 fusion="concat", branch_dropout=0.0, hetero=False, n_out=1):
        super().__init__()
        assert fusion in ("concat", "gated")
        self.fusion, self.branch_dropout, self.hetero = fusion, branch_dropout, hetero
        self.zero = None  # "graph" or "desc": zero this branch at prediction time (reliance check)
        self.gnn = GNN(node_dim, edge_dim, hidden, depth, dropout)
        self.gnn.head = nn.Identity()  # only the encoder is reused
        size = 2 * hidden  # size of g
        self.desc = nn.Sequential(nn.Linear(desc_dim, desc_hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(desc_hidden, size), nn.ReLU())
        self.gate = nn.Linear(2 * size, size) if fusion == "gated" else None
        fused_size = 2 * size if fusion == "concat" else size
        out = 2 if hetero else n_out
        self.head = nn.Sequential(nn.Linear(fused_size, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, out))

    def branches(self, batch, zero=None):
        """(g, d) with optional zeroing. In training, branch dropout zeroes one branch per molecule (never both)."""
        g, d = self.gnn.embed(batch), self.desc(batch.desc)
        zero = zero or self.zero
        if zero == "graph":
            g = torch.zeros_like(g)
        elif zero == "desc":
            d = torch.zeros_like(d)
        if self.training and self.branch_dropout > 0:
            drop = torch.rand(len(g), device=g.device) < self.branch_dropout
            drop_graph = torch.rand(len(g), device=g.device) < 0.5
            g = g * (~(drop & drop_graph)).float().unsqueeze(1)
            d = d * (~(drop & ~drop_graph)).float().unsqueeze(1)
        return g, d

    def fuse(self, g, d):
        if self.fusion == "concat":
            return torch.cat([g, d], dim=1)
        gate = torch.sigmoid(self.gate(torch.cat([g, d], dim=1)))
        return gate * g + (1 - gate) * d

    def forward(self, batch, zero=None):
        """Raw output: [B, 1] logit, or [B, 2] (mu, raw sigma) if hetero."""
        return self.head(self.fuse(*self.branches(batch, zero)))

    @torch.no_grad()
    def gate_mean(self, batch):
        """Mean gate value per molecule [B] (1 = all graph, 0 = all descriptors). Gated fusion only."""
        g, d = self.branches(batch)
        return torch.sigmoid(self.gate(torch.cat([g, d], dim=1))).mean(dim=1)
