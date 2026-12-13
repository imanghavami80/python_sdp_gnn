"""GIN encoder and attention pooling for class-level AST graphs."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch_geometric.nn import GINConv, global_add_pool, global_max_pool, global_mean_pool
from torch_geometric.utils import coalesce
from torch_geometric.utils import softmax
from thesis_project.features.ast_schema import FEATURE_DIM, CATEGORY_SIZES


def normalize_ast_structural_features(x: Tensor) -> Tensor:
    """Scale depth per graph, log-transform degree, and clamp the binary flag."""
    if x.dim() != 2 or x.size(-1) != FEATURE_DIM:
        raise ValueError(f"Expected {FEATURE_DIM} AST features, received {tuple(x.shape)}")
    if x.size(0) == 0:
        return x.float()

    normalized = x.float().clone()
    max_depth = torch.clamp(normalized[:, 0].max(), min=1.0)
    normalized[:, 0] = normalized[:, 0] / max_depth
    normalized[:, 1] = torch.log1p(torch.clamp(normalized[:, 1], min=0.0))
    normalized[:, 2] = torch.clamp(normalized[:, 2], min=0.0, max=1.0)
    return normalized


@dataclass(frozen=True)
class ASTEncoderConfig:
    """Configuration for :class:`ASTGINEncoder`."""

    num_node_types: int
    structural_feature_dim: int = FEATURE_DIM
    node_type_embedding_dim: int = 32
    hidden_dim: int = 128
    output_dim: int = 128
    num_layers: int = 3
    dropout: float = 0.2
    use_batch_norm: bool = True
    bidirectional_edges: bool = True
    norm: str = "batch"  # "batch" (original, needs use_batch_norm) or "layer"
    pooling: str = "attention"  # "attention" (original) or "size-aware"

    def __post_init__(self) -> None:
        if self.num_node_types <= 0:
            raise ValueError("num_node_types must be positive")
        if self.structural_feature_dim != FEATURE_DIM:
            raise ValueError(f"AST requires {FEATURE_DIM} structural features")
        if self.node_type_embedding_dim <= 0:
            raise ValueError("node_type_embedding_dim must be positive")
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if self.output_dim <= 0:
            raise ValueError("output_dim must be positive")
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.norm not in {"batch", "layer"} or self.pooling not in POOLING_MODES:
            raise ValueError("Unknown AST normalization or pooling")


POOLING_MODES = {"attention", "size-aware"}


class AttentionPooling(nn.Module):
    """Compute a gated weighted sum of node embeddings for each graph."""

    def __init__(self, hidden_dim: int, dropout: float = 0.0, mode: str = "attention") -> None:
        super().__init__()
        if mode not in POOLING_MODES:
            raise ValueError(f"Unknown pooling mode {mode}")
        # "size-aware" also concatenates mean and max pooling and log(1 + node count),
        # because the attention average alone cannot see how large a graph is.
        self.mode = mode
        self.output_dim = hidden_dim if mode == "attention" else 3 * hidden_dim + 1
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, node_embeddings: Tensor, batch: Tensor) -> tuple[Tensor, Tensor]:
        scores = self.gate(node_embeddings).view(-1)
        attention = softmax(scores, batch)
        pooled = global_add_pool(node_embeddings * attention.unsqueeze(-1), batch)
        if self.mode == "size-aware":
            size = global_add_pool(torch.ones_like(scores).unsqueeze(-1), batch)
            pooled = torch.cat([pooled, global_mean_pool(node_embeddings, batch),
                                global_max_pool(node_embeddings, batch), torch.log1p(size)], dim=-1)
        return pooled, attention


class ASTGINEncoder(nn.Module):
    """Return one GIN and attention-pooled embedding per AST graph."""

    def __init__(self, config: ASTEncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.node_type_embedding = nn.Embedding(config.num_node_types, config.node_type_embedding_dim)
        self.syntax_embeddings = nn.ModuleList(
            [nn.Embedding(size, 8) for size in CATEGORY_SIZES]
        )
        input_dim = config.node_type_embedding_dim + FEATURE_DIM + 3 * 8 - 3
        self.input_projection = nn.Sequential(
            nn.Linear(input_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
        )

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(config.num_layers):
            mlp = nn.Sequential(
                nn.Linear(config.hidden_dim, config.hidden_dim),
                nn.ReLU(),
                nn.Linear(config.hidden_dim, config.hidden_dim),
            )
            self.convs.append(GINConv(mlp, train_eps=True))
            if config.norm == "layer":
                self.norms.append(nn.LayerNorm(config.hidden_dim))
            elif config.use_batch_norm:
                self.norms.append(nn.BatchNorm1d(config.hidden_dim))
            else:
                self.norms.append(nn.Identity())

        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(config.dropout)
        self.pool = AttentionPooling(config.hidden_dim, dropout=config.dropout, mode=config.pooling)
        self.output_projection = nn.Sequential(
            nn.Linear(self.pool.output_dim, config.output_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.output_dim, config.output_dim),
        )

    @property
    def output_dim(self) -> int:
        return self.config.output_dim

    def build_node_input(self, x: Tensor, node_type_id: Tensor) -> Tensor:
        """Concatenate trainable node-type embeddings with structural features."""
        if x.dim() != 2:
            raise ValueError(f"x must have shape [num_nodes, num_features], received {tuple(x.shape)}")
        if x.size(-1) != self.config.structural_feature_dim:
            raise ValueError(
                "Unexpected structural feature dimension: "
                f"expected {self.config.structural_feature_dim}, received {x.size(-1)}"
            )
        if node_type_id.dim() != 1:
            raise ValueError(f"node_type_id must have shape [num_nodes], received {tuple(node_type_id.shape)}")
        if node_type_id.size(0) != x.size(0):
            raise ValueError("x and node_type_id must describe the same number of nodes")

        type_embedding = self.node_type_embedding(node_type_id.long())
        ids = x[:, 3:6]
        if not torch.isfinite(ids).all() or not torch.equal(ids, ids.round()):
            raise ValueError("AST syntax IDs must be finite integers")
        for i, size in enumerate(CATEGORY_SIZES):
            if ids[:, i].numel() and (ids[:, i].min() < 0 or ids[:, i].max() >= size):
                raise ValueError("AST syntax ID outside vocabulary")
        syntax = [emb(ids[:, i].long()) for i, emb in enumerate(self.syntax_embeddings)]
        return torch.cat([type_embedding, x[:, :3], x[:, 6:], *syntax], dim=-1)

    def encode_nodes(self, x: Tensor, node_type_id: Tensor, edge_index: Tensor) -> Tensor:
        """Return contextual node embeddings before graph-level pooling."""
        if edge_index.dim() != 2 or edge_index.size(0) != 2:
            raise ValueError(f"edge_index must have shape [2, num_edges], received {tuple(edge_index.shape)}")

        edge_index = edge_index.long()
        if self.config.bidirectional_edges and edge_index.numel() > 0:
            reverse_edge_index = edge_index.flip(0)
            edge_index = coalesce(torch.cat([edge_index, reverse_edge_index], dim=1), num_nodes=x.size(0))

        h = self.input_projection(self.build_node_input(x, node_type_id))
        for conv, norm in zip(self.convs, self.norms, strict=True):
            residual = h
            h = conv(h, edge_index)
            h = norm(h)
            h = self.activation(h)
            h = self.dropout(h)
            h = h + residual
        return h

    def forward(
        self,
        x: Tensor,
        node_type_id: Tensor,
        edge_index: Tensor,
        batch: Tensor | None = None,
        return_attention: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Encode a batch and optionally return node pooling weights."""
        if batch is None:
            batch = x.new_zeros(x.size(0), dtype=torch.long)
        if batch.dim() != 1 or batch.size(0) != x.size(0):
            raise ValueError("batch must have shape [num_nodes]")

        node_embeddings = self.encode_nodes(x, node_type_id, edge_index)
        pooled, attention = self.pool(node_embeddings, batch.long())
        graph_embeddings = self.output_projection(pooled)
        if return_attention:
            return graph_embeddings, attention
        return graph_embeddings


class ASTGraphClassifier(nn.Module):
    """Supervised graph classifier used to train AST embeddings."""

    def __init__(self, encoder: ASTGINEncoder, dropout: float = 0.2) -> None:
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Sequential(
            nn.LayerNorm(encoder.output_dim),
            nn.Dropout(dropout),
            nn.Linear(encoder.output_dim, 1),
        )

    def encode(self, x: Tensor, node_type_id: Tensor, edge_index: Tensor, batch: Tensor | None = None) -> Tensor:
        """Return graph embeddings without applying the classifier head."""
        return self.encoder(x=x, node_type_id=node_type_id, edge_index=edge_index, batch=batch)

    def forward(self, x: Tensor, node_type_id: Tensor, edge_index: Tensor, batch: Tensor | None = None) -> Tensor:
        """Return one binary-classification logit per AST graph."""
        embeddings = self.encode(x=x, node_type_id=node_type_id, edge_index=edge_index, batch=batch)
        return self.classifier(embeddings).view(-1)
