import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualGraphConv(nn.Module):
    """Inductive residual gated graph convolution: H' = alpha * self(X) + (1 - alpha) * (A_hat * neigh(X))."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.self_linear = nn.Linear(in_features, out_features)
        self.neigh_linear = nn.Linear(in_features, out_features)
        self.gate_logit = nn.Parameter(torch.zeros(()))

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        alpha = torch.sigmoid(self.gate_logit)
        return alpha * self.self_linear(x) + (1.0 - alpha) * torch.matmul(adj, self.neigh_linear(x))


class InductiveTwoHopGCN(nn.Module):
    """2-Hop Inductive Residual Gated GCN matching the updated checkpoint state_dict."""

    def __init__(
        self,
        input_features: int,
        hidden_features: int,
        num_classes: int,
        dropout: float = 0.4,
        input_dropout: float = 0.15,
    ):
        super().__init__()
        self.input_dropout = nn.Dropout(input_dropout)
        self.gcn1 = ResidualGraphConv(input_features, hidden_features)
        self.norm1 = nn.LayerNorm(hidden_features)
        self.gcn2 = ResidualGraphConv(hidden_features, hidden_features)
        self.norm2 = nn.LayerNorm(hidden_features)
        self.output_layer = nn.Linear(hidden_features, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward_logits(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h0 = self.input_dropout(x)
        h1 = self.dropout(F.gelu(self.norm1(self.gcn1(h0, adj))))
        h2 = self.dropout(F.gelu(self.norm2(self.gcn2(h1, adj) + h1)))
        return self.output_layer(h2)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.forward_logits(x, adj), dim=1)


class GraphConvolution(nn.Module):
    """Single Kipf & Welling graph convolution layer: H' = A_hat * (X * W + b)."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        return torch.matmul(adj, self.linear(x))


class GCN(nn.Module):
    """2-layer vanilla GCN used for comparative benchmarking."""

    def __init__(self, input_features: int, hidden_features: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.gcn1 = GraphConvolution(input_features, hidden_features)
        self.gcn2 = GraphConvolution(hidden_features, hidden_features)
        self.output_layer = nn.Linear(hidden_features, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward_logits(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.gcn1(x, adj))
        h = self.dropout(h)
        h = torch.relu(self.gcn2(h, adj))
        h = self.dropout(h)
        return self.output_layer(h)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.forward_logits(x, adj), dim=1)


class MLPBaseline(nn.Module):
    """Feature-only 2-layer MLP baseline (ignores graph topology)."""

    def __init__(self, input_features: int, hidden_features: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.fc1 = nn.Linear(input_features, hidden_features)
        self.fc2 = nn.Linear(hidden_features, hidden_features)
        self.out = nn.Linear(hidden_features, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward_logits(self, x: torch.Tensor, _adj: torch.Tensor | None = None) -> torch.Tensor:
        h = torch.relu(self.fc1(x))
        h = self.dropout(h)
        h = torch.relu(self.fc2(h))
        h = self.dropout(h)
        return self.out(h)

    def forward(self, x: torch.Tensor, adj: torch.Tensor | None = None) -> torch.Tensor:
        return torch.softmax(self.forward_logits(x, adj), dim=1)


class GraphSAGELayer(nn.Module):
    """Mean-aggregator GraphSAGE layer combining self and neighborhood projections."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.self_linear = nn.Linear(in_features, out_features)
        self.neigh_linear = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor, mean_adj: torch.Tensor) -> torch.Tensor:
        neigh = torch.matmul(mean_adj, x)
        return self.self_linear(x) + self.neigh_linear(neigh)


class GraphSAGE(nn.Module):
    """2-layer GraphSAGE network for comparative benchmarking."""

    def __init__(self, input_features: int, hidden_features: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.sage1 = GraphSAGELayer(input_features, hidden_features)
        self.sage2 = GraphSAGELayer(hidden_features, hidden_features)
        self.out = nn.Linear(hidden_features, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward_logits(self, x: torch.Tensor, mean_adj: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.sage1(x, mean_adj))
        h = F.normalize(h, p=2, dim=1)
        h = self.dropout(h)
        h = F.relu(self.sage2(h, mean_adj))
        h = F.normalize(h, p=2, dim=1)
        h = self.dropout(h)
        return self.out(h)

    def forward(self, x: torch.Tensor, mean_adj: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.forward_logits(x, mean_adj), dim=1)


class GATLayer(nn.Module):
    """Dense single-head Graph Attention layer masked by binary adjacency."""

    def __init__(self, in_features: int, out_features: int, negative_slope: float = 0.2):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self.attn_src = nn.Parameter(torch.empty(out_features, 1))
        self.attn_dst = nn.Parameter(torch.empty(out_features, 1))
        nn.init.xavier_uniform_(self.attn_src)
        nn.init.xavier_uniform_(self.attn_dst)
        self.leaky_relu = nn.LeakyReLU(negative_slope)

    def forward(self, x: torch.Tensor, binary_adj_with_self_loops: torch.Tensor) -> torch.Tensor:
        wh = self.linear(x)
        e_src = torch.matmul(wh, self.attn_src)
        e_dst = torch.matmul(wh, self.attn_dst).T
        scores = self.leaky_relu(e_src + e_dst)
        masked = scores.masked_fill(binary_adj_with_self_loops <= 0, float("-inf"))
        alpha = torch.softmax(masked, dim=1)
        return torch.matmul(alpha, wh)


class GAT(nn.Module):
    """2-layer Graph Attention Network for comparative benchmarking."""

    def __init__(self, input_features: int, hidden_features: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.gat1 = GATLayer(input_features, hidden_features)
        self.gat2 = GATLayer(hidden_features, hidden_features)
        self.out = nn.Linear(hidden_features, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward_logits(self, x: torch.Tensor, binary_adj: torch.Tensor) -> torch.Tensor:
        h = F.elu(self.gat1(x, binary_adj))
        h = self.dropout(h)
        h = F.elu(self.gat2(h, binary_adj))
        h = self.dropout(h)
        return self.out(h)

    def forward(self, x: torch.Tensor, binary_adj: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.forward_logits(x, binary_adj), dim=1)
