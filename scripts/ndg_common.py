#!/usr/bin/env python3
"""Shared input, encoder and reporting helpers for NDG experiments."""

from __future__ import annotations

import argparse
import json
import random
import hashlib
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_ROOT = REPO_ROOT / "scripts"
SRC_ROOT = REPO_ROOT / "src"
for path in (SCRIPTS_ROOT, SRC_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

try:
    import torch

    from extract_promise_cfg import EDGE_TYPE_TO_ID as CFG_EDGE_TYPE_TO_ID
    from thesis_project.training import upstream
    from thesis_project.training.ndg import ProjectGraph, add_inverse_relations
    from thesis_project.features.ndg_node_inputs import dependency_node_inputs
except ModuleNotFoundError as exc:  # pragma: no cover
    raise SystemExit(
        "Missing GNN dependencies. Install them with:\n"
        "  .venv/bin/pip install -r requirements.txt\n"
        f"Original error: {exc}"
    ) from exc


@dataclass(frozen=True)
class BaseNDGProject:
    dataset_name: str
    names: list[str]
    source_paths: list[str]
    metrics_x: np.ndarray
    y: np.ndarray
    edge_index: np.ndarray
    edge_type: np.ndarray
    edge_count: np.ndarray | None = None  # references per edge (forward and inverse), optional


def attach_edge_counts(projects: dict[str, "BaseNDGProject"], counts_index: Path,
                       num_forward_relations: int) -> None:
    """Add per-edge reference counts from a re-extraction whose edges equal the audited ones."""
    index = pd.read_csv(counts_index).set_index("dataset_name")
    if "edge_count_npy" not in index:
        raise ValueError(f"{counts_index} has no edge counts; rerun scripts/extract_promise_ndg.py")
    for name, project in list(projects.items()):
        row = index.loc[name]
        forward_index = np.load(row["edge_index_npy"]).astype(np.int64)
        forward_type = np.load(row["edge_type_npy"]).astype(np.int64)
        edge_index, edge_type = add_inverse_relations(forward_index, forward_type, num_forward_relations)
        if not (np.array_equal(edge_index, project.edge_index) and np.array_equal(edge_type, project.edge_type)):
            raise ValueError(f"Edge counts in {counts_index} belong to different edges for {name}")
        count = np.load(row["edge_count_npy"]).astype(np.float32)
        if count.shape != forward_type.shape or (count < 1).any():
            raise ValueError(f"Invalid edge counts for {name}")
        projects[name] = replace(project, edge_count=np.concatenate([count, count]))


def validate_cfg_inputs(index_path: Path, edge_vocab: dict[str, int]) -> None:
    index = pd.read_csv(index_path)
    if (index.empty or "construction" not in index
            or not index["construction"].eq("exceptional_control_flow").all()
            or edge_vocab != CFG_EDGE_TYPE_TO_ID):
        raise ValueError("Only canonical CFG inputs are supported. Run scripts/extract_promise_cfg.py.")


def resolve_path(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()


def load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def choose_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable")
        return torch.device("cuda")
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise ValueError("MPS was requested but is unavailable")
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ast_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        ast_feature_dim=args.ast_feature_dim,
        epochs=args.upstream_epochs,
        batch_size=args.ast_batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        min_delta=args.min_delta,
        hidden_dim=args.hidden_dim,
        output_dim=args.embedding_dim,
        num_layers=args.ast_layers,
        node_type_embedding_dim=32,
        dropout=args.dropout,
        seed=args.seed,
        num_workers=args.num_workers,
        no_normalize_structural_features=False,
    )


def cfg_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        epochs=args.upstream_epochs,
        batch_size=args.cfg_batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        min_delta=args.min_delta,
        hidden_dim=args.hidden_dim,
        output_dim=args.embedding_dim,
        num_layers=args.cfg_layers,
        node_type_embedding_dim=32,
        stmt_kind_embedding_dim=16,
        invoke_kind_embedding_dim=8,
        edge_type_embedding_dim=16,
        heads=args.heads,
        dropout=args.dropout,
        attention_dropout=args.attention_dropout,
        num_workers=args.num_workers,
        no_normalize_structural_features=False,
    )


def ndg_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        seed=args.seed,
        epochs=args.ndg_epochs,
        patience=args.patience,
        min_delta=args.min_delta,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        selection=args.selection,
        min_epochs=args.min_epochs,
        threshold=args.threshold,
    )


def encode_view(
    view: str,
    model: torch.nn.Module,
    graph_index: pd.DataFrame,
    indices: np.ndarray,
    args: SimpleNamespace,
    device: torch.device,
) -> dict[tuple[str, str], np.ndarray]:
    """Map (dataset, class name) to the frozen upstream embedding of each listed row."""
    dataset_cls = upstream.ASTGraphDataset if view == "ast" else upstream.CFGGraphDataset
    dataset = dataset_cls(graph_index, indices, normalize_structural_features=True)
    loader = upstream.make_loader(dataset, args.batch_size, shuffle=False, num_workers=args.num_workers)
    rows, embeddings = upstream.encode_graphs(model, loader, device, args.output_dim, view)
    return {
        (str(graph_index.iloc[index]["dataset_name"]), str(graph_index.iloc[index]["name"])): vector
        for index, vector in zip(rows, embeddings, strict=True)
    }


def load_base_ndgs(
    index_path: Path,
    num_forward_relations: int,
) -> dict[str, BaseNDGProject]:
    index = pd.read_csv(index_path)
    required = {"dataset_name", "graph_json", "x_npy", "y_npy", "edge_index_npy", "edge_type_npy"}
    missing = sorted(required - set(index.columns))
    if missing:
        raise ValueError(f"NDG index is missing columns: {missing}")
    if index.empty or "resolution" not in index or not index.resolution.eq("javaparser_symbol_solver").all():
        raise ValueError("Scope-aware NDG inputs required. Run scripts/extract_promise_ndg.py.")
    report_path = index_path.parent.parent / "quality/data_quality.json"
    if not report_path.exists():
        raise ValueError("Audited preparation required. Run scripts/prepare_promise.py first.")
    quality = load_json(report_path)
    if not quality.get("ready_for_training"):
        raise ValueError("Data preparation is incomplete or failed its audit; training is blocked.")
    if str(index_path.resolve()) not in quality.get("input_sha256", {}):
        raise ValueError("NDG index is not covered by the preparation audit; rerun preparation.")
    for artifact, expected_hash in quality.get("input_sha256", {}).items():
        path = Path(artifact)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f"Data changed since its preparation audit: {path}; rerun preparation.")
    projects: dict[str, BaseNDGProject] = {}
    for _, row in index.iterrows():
        dataset_name = str(row["dataset_name"])
        graph = load_json(Path(str(row["graph_json"])))
        nodes = sorted(graph["nodes"], key=lambda node: int(node["id"]))
        checked_sources = {}
        for node in nodes:
            path = Path(node["source_path"])
            if str(path) not in checked_sources:
                checked_sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
            if checked_sources[str(path)] != node["source_sha256"]:
                raise ValueError(f"Source changed since graph extraction: {path}; rerun preparation.")
        edge_index, edge_type = add_inverse_relations(
            np.load(row["edge_index_npy"]).astype(np.int64),
            np.load(row["edge_type_npy"]).astype(np.int64),
            num_forward_relations,
        )
        projects[dataset_name] = BaseNDGProject(
            dataset_name=dataset_name,
            names=[str(node["name"]) for node in nodes],
            source_paths=[str(node["source_path"]) for node in nodes],
            metrics_x=np.load(row["x_npy"]).astype(np.float32),
            y=np.load(row["y_npy"]).astype(np.float32),
            edge_index=edge_index,
            edge_type=edge_type,
        )
    return projects


def assemble_ndgs(
    base_projects: dict[str, BaseNDGProject],
    ast_lookup: dict[tuple[str, str], np.ndarray],
    cfg_lookup: dict[tuple[str, str], np.ndarray],
    embedding_dim: int,
    selected_projects: list[str],
    num_forward_relations: int,
) -> dict[str, ProjectGraph]:
    graphs: dict[str, ProjectGraph] = {}
    for project_name in selected_projects:
        base = base_projects[project_name]
        ast_x = np.zeros((len(base.names), embedding_dim), dtype=np.float32)
        cfg_x = np.zeros((len(base.names), embedding_dim), dtype=np.float32)
        mask = np.zeros((len(base.names), 4), dtype=np.bool_)
        mask[:, :2] = True
        for node_id, name in enumerate(base.names):
            key = (project_name, name)
            if key in ast_lookup:
                ast_x[node_id] = ast_lookup[key]
                mask[node_id, 2] = True
            if key in cfg_lookup:
                cfg_x[node_id] = cfg_lookup[key]
                mask[node_id, 3] = True
        ndg_node_x = dependency_node_inputs(len(base.names), base.edge_index, base.edge_type,
                                            num_forward_relations)
        graphs[project_name] = ProjectGraph(
            dataset_name=project_name,
            names=base.names,
            source_paths=base.source_paths,
            metrics_x=torch.from_numpy(base.metrics_x),
            ast_x=torch.from_numpy(ast_x),
            cfg_x=torch.from_numpy(cfg_x),
            view_mask=torch.from_numpy(mask),
            y=torch.from_numpy(base.y),
            edge_index=torch.from_numpy(base.edge_index),
            edge_type=torch.from_numpy(base.edge_type),
            ndg_node_x=torch.from_numpy(ndg_node_x),
            edge_count=None if base.edge_count is None else torch.from_numpy(base.edge_count),
        )
    return graphs


def aggregate_fold_metrics(fold_metrics: pd.DataFrame, prefix: str) -> dict[str, dict[str, float | int | None]]:
    """Summarize project-level performance without weighting large projects more."""
    summary: dict[str, dict[str, float | int | None]] = {}
    for metric in (
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "mcc",
        "g_mean",
        "roc_auc",
        "pr_auc",
        "brier_score",
    ):
        values = pd.to_numeric(fold_metrics[f"{prefix}_{metric}"], errors="coerce").dropna()
        summary[metric] = {
            "mean": float(values.mean()) if not values.empty else None,
            "std": float(values.std(ddof=1)) if len(values) > 1 else None,
            "median": float(values.median()) if not values.empty else None,
            "valid_projects": int(len(values)),
        }
    return summary


def prepare_output_dir(output_dir: Path) -> None:
    """Never silently replace another scenario's results."""
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"Output directory is not empty: {output_dir}. Choose a new directory.")
    output_dir.mkdir(parents=True, exist_ok=True)

