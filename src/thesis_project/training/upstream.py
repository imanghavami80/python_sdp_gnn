"""Supervised AST and CFG encoder training shared by the within-project evaluator.

Each upstream view is trained as a graph classifier on training classes, selected
by validation loss, then used only through its encoder embeddings. The training
loop is identical for both views; only the dataset fields and model differ.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from torch import Tensor, nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from thesis_project.features.ast_schema import FEATURE_DIM as AST_FEATURE_DIM, NODE_TYPES as AST_NODE_TYPES
from thesis_project.models import (
    ASTEncoderConfig, ASTGINEncoder, ASTGraphClassifier, CFGEdgeAwareGATEncoder, CFGEncoderConfig,
    CFGGraphClassifier, normalize_ast_structural_features, normalize_cfg_structural_features,
)

AST_FIELDS = ("node_type_id",)
CFG_FIELDS = ("node_type_id", "stmt_kind_id", "invoke_kind_id")


class GraphDataset:
    """Lazy per-class graph tensors listed in a ``graph_index.csv``."""

    categorical_fields: tuple[str, ...] = ()
    has_edge_types = False

    def __init__(self, graph_index: pd.DataFrame, indices=None, normalize_structural_features: bool = True) -> None:
        self.graph_index = graph_index.reset_index(drop=True)
        self.normalize_structural_features = normalize_structural_features
        self.indices = list(range(len(self.graph_index))) if indices is None else [int(i) for i in indices]

    def __len__(self) -> int:
        return len(self.indices)

    def normalize(self, x: Tensor) -> Tensor:
        raise NotImplementedError

    def __getitem__(self, item: int) -> Data:
        row_idx = self.indices[item]
        row = self.graph_index.iloc[row_idx]
        x = torch.from_numpy(np.load(row["x_npy"])).float()
        if self.normalize_structural_features:
            x = self.normalize(x)
        fields = {name: torch.from_numpy(np.load(row[f"{name}_npy"])).long() for name in self.categorical_fields}
        fields["edge_index"] = torch.from_numpy(np.load(row["edge_index_npy"])).long()
        if self.has_edge_types:
            fields["edge_type"] = torch.from_numpy(np.load(row["edge_type_npy"])).long()
        return Data(x=x, **fields, y=torch.tensor([float(row["label"])], dtype=torch.float32),
                    row_idx=torch.tensor([row_idx], dtype=torch.long))


class ASTGraphDataset(GraphDataset):
    categorical_fields = AST_FIELDS

    def normalize(self, x: Tensor) -> Tensor:
        return normalize_ast_structural_features(x)


class CFGGraphDataset(GraphDataset):
    categorical_fields = CFG_FIELDS
    has_edge_types = True

    def normalize(self, x: Tensor) -> Tensor:
        return normalize_cfg_structural_features(x)


def graph_inputs(batch: Data) -> tuple[Tensor, ...]:
    """Positional classifier inputs for an AST or CFG batch."""
    if "stmt_kind_id" in batch:
        return (batch.x, batch.node_type_id, batch.stmt_kind_id, batch.invoke_kind_id,
                batch.edge_index, batch.edge_type, batch.batch)
    return batch.x, batch.node_type_id, batch.edge_index, batch.batch


def _require_columns(index: pd.DataFrame, required: set[str], view: str) -> None:
    missing = sorted(required - set(index.columns))
    if missing:
        raise ValueError(f"{view} graph index is missing required columns: {missing}")
    if index.empty:
        raise ValueError(f"{view} graph index is empty")
    labels = set(index["label"].dropna().astype(int).unique())
    if labels - {0, 1}:
        raise ValueError(f"{view} labels must be binary, found: {sorted(labels)}")


def _read_json(path: Path, script: str) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run {script} first.")
    return json.loads(path.read_text(encoding="utf-8"))


def load_ast_inputs(graph_index_path: Path, vocab_path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    if not graph_index_path.exists():
        raise FileNotFoundError(f"Missing AST graph index: {graph_index_path}. Run scripts/extract_promise_ast.py first.")
    index = pd.read_csv(graph_index_path)
    _require_columns(index, {"graph_id", "dataset_name", "name", "source_path", "label", "feature_dim",
                             "x_npy", "node_type_id_npy", "edge_index_npy"}, "AST")
    vocab = _read_json(vocab_path, "scripts/extract_promise_ast.py")
    if set(index["feature_dim"].astype(int)) != {AST_FEATURE_DIM}:
        raise ValueError("Unsupported AST features. Run scripts/extract_promise_ast.py.")
    if vocab != {name: i for i, name in enumerate(AST_NODE_TYPES)}:
        raise ValueError("AST node vocabulary does not match the encoder")
    return index.reset_index(drop=True), {str(k): int(v) for k, v in vocab.items()}


def load_cfg_inputs(graph_index_path: Path, node_vocab_path: Path, stmt_vocab_path: Path, invoke_vocab_path: Path,
                    edge_vocab_path: Path, feature_names_path: Path):
    """Return the CFG index, the four vocabularies and the numeric feature names."""
    if not graph_index_path.exists():
        raise FileNotFoundError(f"Missing CFG graph index: {graph_index_path}. Run scripts/extract_promise_cfg.py first.")
    index = pd.read_csv(graph_index_path)
    _require_columns(index, {"graph_id", "dataset_name", "name", "source_path", "label", "x_npy",
                             "node_type_id_npy", "stmt_kind_id_npy", "invoke_kind_id_npy",
                             "edge_index_npy", "edge_type_npy"}, "CFG")
    vocabs = [{str(k): int(v) for k, v in _read_json(path, "scripts/extract_promise_cfg.py").items()}
              for path in (node_vocab_path, stmt_vocab_path, invoke_vocab_path, edge_vocab_path)]
    feature_names = _read_json(feature_names_path, "scripts/extract_promise_cfg.py")
    if not isinstance(feature_names, list) or not all(isinstance(item, str) for item in feature_names):
        raise ValueError(f"Invalid CFG feature name file: {feature_names_path}")
    return index.reset_index(drop=True), *vocabs, feature_names


def build_ast_model(args, num_node_types: int, device: torch.device) -> tuple[ASTGraphClassifier, ASTEncoderConfig]:
    config = ASTEncoderConfig(
        num_node_types=num_node_types, structural_feature_dim=args.ast_feature_dim,
        node_type_embedding_dim=args.node_type_embedding_dim, hidden_dim=args.hidden_dim,
        output_dim=args.output_dim, num_layers=args.num_layers, dropout=args.dropout,
        use_batch_norm=True, bidirectional_edges=True,
        norm=getattr(args, "norm", "batch"), pooling=getattr(args, "pooling", "attention"),
    )
    return ASTGraphClassifier(ASTGINEncoder(config), dropout=args.dropout).to(device), config


def build_cfg_model(args, node_vocab, stmt_vocab, invoke_vocab, edge_vocab, feature_names,
                    device: torch.device) -> tuple[CFGGraphClassifier, CFGEncoderConfig]:
    config = CFGEncoderConfig(
        num_node_types=len(node_vocab), num_stmt_kinds=len(stmt_vocab), num_invoke_kinds=len(invoke_vocab),
        num_edge_types=len(edge_vocab), structural_feature_dim=len(feature_names),
        node_type_embedding_dim=args.node_type_embedding_dim, stmt_kind_embedding_dim=args.stmt_kind_embedding_dim,
        invoke_kind_embedding_dim=args.invoke_kind_embedding_dim, edge_type_embedding_dim=args.edge_type_embedding_dim,
        hidden_dim=args.hidden_dim, output_dim=args.output_dim, num_layers=args.num_layers, heads=args.heads,
        dropout=args.dropout, attention_dropout=args.attention_dropout, use_layer_norm=True, add_self_loops=False,
        pooling=getattr(args, "pooling", "attention"), reverse_edges=getattr(args, "reverse_edges", False),
    )
    return CFGGraphClassifier(CFGEdgeAwareGATEncoder(config), dropout=args.dropout).to(device), config


def make_loader(dataset: GraphDataset, batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)


def metric_dict(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float | None]:
    y_true = y_true.astype(int)
    y_pred = (y_prob >= threshold).astype(int)
    metrics: dict[str, float | None] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    both = len(set(y_true.tolist())) == 2
    metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob)) if both else None
    metrics["pr_auc"] = float(average_precision_score(y_true, y_prob)) if both else None
    return metrics


def run_epoch(model: nn.Module, loader, loss_fn, device: torch.device,
              optimizer: torch.optim.Optimizer | None = None) -> tuple[float, dict[str, float | None]]:
    """One pass over ``loader``; non-finite losses or gradients stop before ``optimizer.step``."""
    is_training = optimizer is not None
    model.train(is_training)
    total_loss, total_graphs = 0.0, 0
    logits_list: list[Tensor] = []
    targets_list: list[Tensor] = []
    for batch in loader:
        batch = batch.to(device)
        targets = batch.y.float().view(-1)
        if is_training:
            optimizer.zero_grad(set_to_none=True)
        logits = model(*graph_inputs(batch))
        loss = loss_fn(logits, targets)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite training or validation loss")
        if is_training:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0, error_if_nonfinite=True)
            optimizer.step()
        size = int(targets.numel())
        total_loss += float(loss.item()) * size
        total_graphs += size
        logits_list.append(logits.detach())
        targets_list.append(targets.detach())
    if total_graphs == 0:
        raise ValueError("Cannot run an epoch on an empty loader")
    logits = torch.cat(logits_list)
    targets = torch.cat(targets_list)
    return total_loss / total_graphs, metric_dict(targets.cpu().numpy().astype(int), torch.sigmoid(logits).cpu().numpy())


def train_model(model: nn.Module, train_loader, val_loader, labels: np.ndarray, train_indices: np.ndarray,
                args, device: torch.device, view: str = "upstream"):
    """Train with class-weighted BCE and keep the lowest-validation-loss state."""
    train_labels = labels[train_indices]
    positives = int(train_labels.sum())
    negatives = int(len(train_labels) - positives)
    pos_weight_value = float(negatives / positives) if positives else 1.0
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_value], dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    history: list[dict[str, Any]] = []
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    best_score, best_epoch, stale = float("inf"), 0, 0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_metrics = run_epoch(model, train_loader, loss_fn, device, optimizer=optimizer)
        row: dict[str, Any] = {"epoch": epoch, "train_loss": train_loss,
                               **{f"train_{k}": v for k, v in train_metrics.items()}}
        val_loss = None
        if val_loader is not None:
            with torch.no_grad():
                val_loss, val_metrics = run_epoch(model, val_loader, loss_fn, device)
            row.update({"val_loss": val_loss, **{f"val_{k}": v for k, v in val_metrics.items()}})
        score = train_loss if val_loss is None else val_loss
        history.append(row)
        print(f"{view}_epoch={epoch:03d} train_loss={train_loss:.4f} "
              + (f"val_loss={val_loss:.4f} " if val_loss is not None else "")
              + f"train_f1={train_metrics['f1']:.4f}", flush=True)
        if score < best_score - args.min_delta:
            best_score, best_epoch, stale = score, epoch, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        if val_loader is not None and stale >= args.patience:
            print(f"{view}_early_stopping epoch={epoch} best_epoch={best_epoch} best_val_loss={best_score:.4f}",
                  flush=True)
            break
    return best_state, history, dict(best_epoch=best_epoch, best_loss=best_score, pos_weight=pos_weight_value,
                                     train_positives=positives, train_negatives=negatives)


def encode_graphs(model: nn.Module, loader, device: torch.device, output_dim: int,
                  view: str = "upstream") -> tuple[np.ndarray, np.ndarray]:
    """Return (row indices, embeddings) for every graph in ``loader``."""
    model.eval()
    rows: list[np.ndarray] = []
    vectors: list[np.ndarray] = []
    with torch.no_grad():
        total = len(loader)
        for number, batch in enumerate(loader, start=1):
            batch = batch.to(device)
            embeddings = model.encode(*graph_inputs(batch))
            rows.append(batch.row_idx.view(-1).cpu().numpy().astype(int))
            vectors.append(embeddings.cpu().numpy().astype(np.float32))
            if number == 1 or number % 25 == 0 or number == total:
                print(f"{view}_encoding batch={number}/{total}", flush=True)
    if not rows:
        return np.zeros((0,), dtype=np.int64), np.zeros((0, output_dim), dtype=np.float32)
    return np.concatenate(rows), np.concatenate(vectors, axis=0)
