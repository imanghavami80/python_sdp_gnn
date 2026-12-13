#!/usr/bin/env python3
"""Extract one typed class-level dependency graph per PROMISE project."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from java_source import analyze_sources

EDGE_TYPES = [
    "EXTENDS",
    "IMPLEMENTS",
    "FIELD_TYPE",
    "PARAMETER_TYPE",
    "RETURN_TYPE",
    "OBJECT_CREATION",
    "METHOD_CALL",
]
EDGE_TYPE_TO_ID = {edge_type: idx for idx, edge_type in enumerate(EDGE_TYPES)}

METRIC_COLUMNS = [
    "wmc",
    "dit",
    "noc",
    "cbo",
    "rfc",
    "lcom",
    "ca",
    "ce",
    "npm",
    "lcom3",
    "loc",
    "dam",
    "moa",
    "mfa",
    "cam",
    "ic",
    "cbm",
    "amc",
    "max_cc",
    "avg_cc",
]
def sanitize_filename(value: str, max_len: int = 180) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    if len(safe) <= max_len:
        return safe
    import hashlib

    digest = hashlib.sha1(value.encode("utf-8")).hexdigest()[:12]
    return f"{safe[: max_len - 13]}_{digest}"


def prepare_output_dirs(output_dir: Path, clean: bool) -> tuple[Path, Path]:
    graphs_dir = output_dir / "graphs"
    tensors_dir = output_dir / "tensors"
    output_dir.mkdir(parents=True, exist_ok=True)
    if clean:
        shutil.rmtree(graphs_dir, ignore_errors=True)
        shutil.rmtree(tensors_dir, ignore_errors=True)
    graphs_dir.mkdir(parents=True, exist_ok=True)
    tensors_dir.mkdir(parents=True, exist_ok=True)
    return graphs_dir, tensors_dir


def load_source_roots(summary_path: Path) -> dict[str, Path]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    roots: dict[str, Path] = {}
    for project in summary.get("project_summaries", []):
        roots[str(project["dataset_name"])] = Path(project["source_root"])
    return roots


def load_mapped_rows(input_csv: Path, dataset_filter: str | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(input_csv)
    required = {"dataset_name", "name", "bug", "source_path", "match_strategy", "source_sha256"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required NDG input columns: {missing}")
    if dataset_filter:
        df = df[df["dataset_name"].astype(str) == dataset_filter].copy()
    mapped = df[df["source_path"].notna()].copy()
    mapped = mapped[mapped["match_strategy"].astype(str) != "not_found"].copy()
    mapped = mapped[mapped["match_strategy"].astype(str) != "ambiguous_simple_name"].copy()
    return df.reset_index(drop=True), mapped.reset_index(drop=True)


def feature_columns(df: pd.DataFrame) -> list[str]:
    missing_metrics = [column for column in METRIC_COLUMNS if column not in df.columns]
    if missing_metrics:
        raise ValueError(f"Missing expected metric columns for NDG node features: {missing_metrics}")
    return list(METRIC_COLUMNS)


def validate_graph(
    dataset_name: str,
    x: np.ndarray,
    y: np.ndarray,
    edge_index: np.ndarray,
    edge_type: np.ndarray,
    edges: list[dict[str, Any]],
) -> list[dict[str, str]]:
    issues: list[dict[str, str]] = []
    num_nodes = x.shape[0]
    if y.shape != (num_nodes,):
        issues.append({"dataset_name": dataset_name, "issue": f"Expected y shape {(num_nodes,)}, received {y.shape}"})
    if edge_index.shape != (2, len(edges)):
        issues.append({"dataset_name": dataset_name, "issue": f"Expected edge_index shape {(2, len(edges))}, received {edge_index.shape}"})
    if edge_type.shape != (len(edges),):
        issues.append({"dataset_name": dataset_name, "issue": f"Expected edge_type shape {(len(edges),)}, received {edge_type.shape}"})
    if not np.isfinite(x).all():
        issues.append({"dataset_name": dataset_name, "issue": "Node feature matrix contains non-finite values"})
    if set(np.unique(y)) - {0, 1}:
        issues.append({"dataset_name": dataset_name, "issue": "Classification labels are not binary"})
    if edge_index.size and (edge_index.min() < 0 or edge_index.max() >= num_nodes):
        issues.append({"dataset_name": dataset_name, "issue": "edge_index contains out-of-bounds node ids"})
    if edge_type.size and (edge_type.min() < 0 or edge_type.max() >= len(EDGE_TYPES)):
        issues.append({"dataset_name": dataset_name, "issue": "edge_type contains unsupported ids"})
    if any(edge["source"] == edge["target"] for edge in edges):
        issues.append({"dataset_name": dataset_name, "issue": "Class-level self edge found"})
    typed_keys = {(edge["source"], edge["target"], edge["edge_type"]) for edge in edges}
    if len(typed_keys) != len(edges):
        issues.append({"dataset_name": dataset_name, "issue": "Duplicate typed edge found"})
    return issues


def build_project_ndg(
    dataset_name: str,
    dataset_rows: pd.DataFrame,
    mapped_rows: pd.DataFrame,
    source_root: Path | None,
    features: list[str],
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any], list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    mapped_rows = mapped_rows.sort_values("name").reset_index(drop=True)
    mapped_names = mapped_rows["name"].astype(str).tolist()
    node_name_to_id = {name: idx for idx, name in enumerate(mapped_names)}
    node_names = set(node_name_to_id)

    simple_to_types: dict[str, set[str]] = defaultdict(set)
    for type_name in node_names:
        simple_to_types[type_name.split(".")[-1]].add(type_name)

    x = mapped_rows[features].to_numpy(dtype=np.float32)
    y = (mapped_rows["bug"].to_numpy(dtype=np.float32) > 0).astype(np.int64)
    nodes = [
        {
            "id": node_id,
            "dataset_name": dataset_name,
            "name": str(row["name"]),
            "source_path": str(row["source_path"]),
            "source_sha256": str(row["source_sha256"]),
            "bug": int(row["bug"]),
            "label": int(float(row["bug"]) > 0),
            "features": {feature: float(row[feature]) for feature in features},
        }
        for node_id, (_, row) in enumerate(mapped_rows.iterrows())
    ]

    if source_root is None:
        raise ValueError(f"Missing source root for {dataset_name}")
    print(f"NDG: {dataset_name} ({len(mapped_names)} classes)", flush=True)
    analysis = analyze_sources(source_root, dataset_name, mapped_names, dependencies=True)
    hashes = {f["path"]: f["source_sha256"] for f in analysis["files"]}
    analyzed_names = {g["name"] for g in analysis["graphs"]}
    for _, row in mapped_rows.iterrows():
        if row["name"] not in analyzed_names or hashes.get(str(row.source_path)) != row.source_sha256:
            raise ValueError(f"Stale or incomplete source mapping for {row['name']}; rerun preprocessing")
    edges = []
    for relation in analysis["edges"]:
        source_name, target_name = relation["source_name"], relation["target_name"]
        edge_type_name = relation["edge_type"]
        edges.append({"source": node_name_to_id[source_name], "target": node_name_to_id[target_name],
                      "source_name": source_name, "target_name": target_name,
                      "edge_type": edge_type_name, "edge_type_id": EDGE_TYPE_TO_ID[edge_type_name],
                      "count": int(relation["count"])})
    strict_parses = len(mapped_names)
    parse_fallbacks, parse_failures = [], []
    if edges:
        edge_index = np.array([[edge["source"] for edge in edges], [edge["target"] for edge in edges]], dtype=np.int64)
        edge_type = np.array([edge["edge_type_id"] for edge in edges], dtype=np.int64)
        edge_count = np.array([edge["count"] for edge in edges], dtype=np.int64)
    else:
        edge_index = np.zeros((2, 0), dtype=np.int64)
        edge_type = np.zeros((0,), dtype=np.int64)
        edge_count = np.zeros((0,), dtype=np.int64)

    validation_issues = validate_graph(dataset_name, x, y, edge_index, edge_type, edges)
    graph = {
        "graph_id": dataset_name,
        "dataset_name": dataset_name,
        "graph_type": "class_level_network_dependency_graph",
        "prediction_unit": "PROMISE_class",
        "resolution": "javaparser_symbol_solver",
        "unresolved_dependencies": analysis["unresolved_dependencies"],
        "resolution_counts": analysis["resolution_counts"],
        "source_analysis_file": analysis["analysis_file"],
        "prediction_granularity": "node",
        "source_root": str(source_root) if source_root else None,
        "directed": True,
        "multi_relational": True,
        "num_nodes": len(nodes),
        "num_edges": len(edges),
        "node_feature_dim": int(x.shape[1]),
        "edge_type_vocab_size": len(EDGE_TYPE_TO_ID),
        "nodes": nodes,
        "edges": edges,
    }
    summary = {
        "dataset": dataset_name,
        "dataset_rows": int(len(dataset_rows)),
        "num_nodes": int(len(nodes)),
        "unmapped_rows": int(len(dataset_rows) - len(nodes)),
        "num_edges": int(len(edges)),
        "distinct_file_pairs": int(len({(edge["source"], edge["target"]) for edge in edges})),
        "node_feature_dim": int(x.shape[1]),
        "edge_type_vocab_size": len(EDGE_TYPE_TO_ID),
        "defective_nodes": int(y.sum()),
        "non_defective_nodes": int((y == 0).sum()),
        "strict_parses": int(strict_parses),
        "resolution_counts": analysis["resolution_counts"],
        "jar_problems": analysis["jar_problems"],
        "unresolved_dependencies": len(analysis["unresolved_dependencies"]),
        "fallback_parses": int(len(parse_fallbacks)),
        "parse_failures": int(len(parse_failures)),
        "validation_issues": int(len(validation_issues)),
    }
    tensors = {"x": x, "y": y, "edge_index": edge_index, "edge_type": edge_type, "edge_count": edge_count}
    return graph, tensors, summary, parse_fallbacks, parse_failures, validation_issues


def write_project_outputs(
    graph: dict[str, Any],
    tensors: dict[str, np.ndarray],
    graphs_dir: Path,
    tensors_dir: Path,
) -> dict[str, Any]:
    dataset_name = str(graph["dataset_name"])
    safe_name = sanitize_filename(dataset_name)
    graph_path = graphs_dir / f"{safe_name}.json"
    x_path = tensors_dir / f"{safe_name}_x.npy"
    y_path = tensors_dir / f"{safe_name}_y.npy"
    edge_index_path = tensors_dir / f"{safe_name}_edge_index.npy"
    edge_type_path = tensors_dir / f"{safe_name}_edge_type.npy"
    edge_count_path = tensors_dir / f"{safe_name}_edge_count.npy"

    graph_path.write_text(json.dumps(graph, indent=2), encoding="utf-8")
    np.save(x_path, tensors["x"])
    np.save(y_path, tensors["y"])
    np.save(edge_index_path, tensors["edge_index"])
    np.save(edge_type_path, tensors["edge_type"])
    np.save(edge_count_path, tensors["edge_count"])

    return {
        "graph_id": dataset_name,
        "dataset_name": dataset_name,
        "num_nodes": int(graph["num_nodes"]),
        "num_edges": int(graph["num_edges"]),
        "node_feature_dim": int(graph["node_feature_dim"]),
        "edge_type_vocab_size": int(graph["edge_type_vocab_size"]),
        "graph_json": str(graph_path),
        "resolution": "javaparser_symbol_solver",
        "x_npy": str(x_path),
        "y_npy": str(y_path),
        "edge_index_npy": str(edge_index_path),
        "edge_type_npy": str(edge_type_path),
        "edge_count_npy": str(edge_count_path),
    }



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract project-level NDGs for PROMISE Java SDP datasets.")
    parser.add_argument("--input-csv", type=Path, default=Path("outputs/promise/promise_preprocessed_log1p.csv"))
    parser.add_argument("--preprocess-summary", type=Path, default=Path("outputs/promise/promise_preprocess_summary.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/promise/ndg"))
    parser.add_argument("--dataset-name", help="Optional dataset filter, e.g. ant-1.6")
    parser.add_argument("--no-clean", action="store_true", help="Do not clear existing graph/tensor files before extraction.")
    return parser.parse_args()


def main() -> None:
    started = time.perf_counter()
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    input_csv = (repo_root / args.input_csv).resolve() if not args.input_csv.is_absolute() else args.input_csv.resolve()
    summary_path = (repo_root / args.preprocess_summary).resolve() if not args.preprocess_summary.is_absolute() else args.preprocess_summary.resolve()
    output_dir = (repo_root / args.output_dir).resolve() if not args.output_dir.is_absolute() else args.output_dir.resolve()

    if not input_csv.exists():
        raise FileNotFoundError(f"Missing NDG input CSV: {input_csv}. Run scripts/preprocess_promise.py first.")
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing preprocessing summary: {summary_path}. Run scripts/preprocess_promise.py first.")

    graphs_dir, tensors_dir = prepare_output_dirs(output_dir, clean=not args.no_clean)
    input_df, mapped = load_mapped_rows(input_csv, args.dataset_name)
    features = feature_columns(input_df)
    source_roots = load_source_roots(summary_path)

    index_rows: list[dict[str, Any]] = []
    dataset_summaries: list[dict[str, Any]] = []
    parse_fallbacks: list[dict[str, str]] = []
    parse_failures: list[dict[str, str]] = []
    validation_issues: list[dict[str, str]] = []

    for dataset_name, dataset_rows in input_df.groupby("dataset_name", sort=True):
        dataset_name = str(dataset_name)
        project_mapped = mapped[mapped["dataset_name"].astype(str) == dataset_name].copy()
        if project_mapped.empty:
            continue
        graph, tensors, project_summary, fallbacks, failures, issues = build_project_ndg(
            dataset_name=dataset_name,
            dataset_rows=dataset_rows,
            mapped_rows=project_mapped,
            source_root=source_roots.get(dataset_name),
            features=features,
        )
        index_rows.append(write_project_outputs(graph, tensors, graphs_dir, tensors_dir))
        dataset_summaries.append(project_summary)
        parse_fallbacks.extend(fallbacks)
        parse_failures.extend(failures)
        validation_issues.extend(issues)

    graph_index = pd.DataFrame(index_rows)
    if not graph_index.empty:
        graph_index = graph_index.sort_values(by=["dataset_name"]).reset_index(drop=True)
    graph_index_path = output_dir / "graph_index.csv"
    graph_index.to_csv(graph_index_path, index=False)

    summary = {
        "input_csv": str(input_csv),
        "resolution": "javaparser_symbol_solver",
        "elapsed_seconds": time.perf_counter() - started,
        "preprocess_summary": str(summary_path),
        "output_dir": str(output_dir),
        "dataset_filter": args.dataset_name,
        "input_rows": int(len(input_df)),
        "mapped_rows": int(len(mapped)),
        "graphs_generated": int(len(index_rows)),
        "total_nodes": int(sum(row["num_nodes"] for row in index_rows)),
        "total_edges": int(sum(row["num_edges"] for row in index_rows)),
        "node_feature_dim": len(features),
        "edge_type_vocab_size": len(EDGE_TYPE_TO_ID),
        "defective_nodes": int(sum(row["defective_nodes"] for row in dataset_summaries)),
        "non_defective_nodes": int(sum(row["non_defective_nodes"] for row in dataset_summaries)),
        "fallback_parses": int(len(parse_fallbacks)),
        "parse_failures": int(len(parse_failures)),
        "validation_issues": int(len(validation_issues)),
        "feature_names": features,
        "unresolved_dependencies": sum(row["unresolved_dependencies"] for row in dataset_summaries),
        "edge_types": EDGE_TYPES,
        "datasets": dataset_summaries,
    }

    (output_dir / "feature_names.json").write_text(json.dumps(features, indent=2), encoding="utf-8")
    (output_dir / "edge_type_vocab.json").write_text(json.dumps(EDGE_TYPE_TO_ID, indent=2), encoding="utf-8")
    (output_dir / "parse_fallbacks.json").write_text(json.dumps(parse_fallbacks, indent=2), encoding="utf-8")
    (output_dir / "parse_failures.json").write_text(json.dumps(parse_failures, indent=2), encoding="utf-8")
    (output_dir / "validation_issues.json").write_text(json.dumps(validation_issues, indent=2), encoding="utf-8")
    (output_dir / "ndg_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        "PROMISE NDG extraction finished. "
        f"graphs_generated={len(index_rows)} nodes={summary['total_nodes']} edges={summary['total_edges']} "
        f"fallbacks={summary['fallback_parses']} failures={summary['parse_failures']} "
        f"validation_issues={summary['validation_issues']}"
    )
    print(f"index={graph_index_path}")
    print(f"summary={output_dir / 'ndg_summary.json'}")


if __name__ == "__main__":
    main()
