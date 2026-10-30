#!/usr/bin/env python3
"""Check class/source identities and alignment of all four input views."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from java_source import sha256
from preprocess_promise import METRIC_COLUMNS


def audit(output_root: Path, min_coverage: float = .99) -> dict:
    root = output_root / "promise"
    frame = pd.read_csv(root / "promise_preprocessed_log1p.csv")
    preprocessing = json.loads((root / "promise_preprocess_summary.json").read_text())
    ast = pd.read_csv(root / "ast/graph_index.csv")
    cfg = pd.read_csv(root / "cfg/graph_index.csv")
    ndg = pd.read_csv(root / "ndg/graph_index.csv")
    unavailable = pd.read_csv(root / "cfg/unavailable_views.csv")
    errors, warnings, rows = [], [], []
    if frame.duplicated(["dataset_name", "name"]).any():
        errors.append("Duplicate prediction-unit identifiers")
    for name, group in frame.groupby("dataset_name", sort=True):
        mapped = group[group.source_path.notna()].copy()
        expected = set(mapped.name)
        metadata = next(p for p in preprocessing["project_summaries"] if p["dataset_name"] == name)
        analysis = json.loads(Path(metadata["source_analysis_file"]).read_text())
        files = {f["path"]: f for f in analysis["files"]}
        for path, source in mapped.groupby("source_path"):
            if not Path(path).is_file() or sha256(Path(path)) != source.source_sha256.iloc[0]:
                errors.append(f"{name}: changed source: {path}")
            if not files.get(path, {}).get("parse_ok"):
                errors.append(f"{name}: source did not parse strictly: {path}")
        if not np.isfinite(mapped[METRIC_COLUMNS].to_numpy()).all():
            errors.append(f"{name}: non-finite metrics")
        if len(mapped) / len(group) < min_coverage:
            errors.append(f"{name}: source coverage below {min_coverage:.1%}")
        if mapped.bug.nunique() != 2:
            errors.append(f"{name}: both label classes required")
        labels = mapped.set_index("name").bug.to_dict()
        paths = mapped.set_index("name").source_path.to_dict()
        hashes = mapped.set_index("name").source_sha256.to_dict()
        view_frames = {"ast": ast[ast.dataset_name == name], "cfg": cfg[cfg.dataset_name == name]}
        no_code = unavailable[unavailable.dataset_name == name]
        ast_names = set(view_frames["ast"].name)
        cfg_names = set(view_frames["cfg"].name)
        if ast_names != expected:
            errors.append(f"{name}: AST identities differ from mapped samples")
        if cfg_names & set(no_code.name) or cfg_names | set(no_code.name) != expected:
            errors.append(f"{name}: CFG coverage is neither real graph nor verified non-executable class")
        if not set(no_code.reason) <= {"no_executable_bytecode"}:
            errors.append(f"{name}: unexpected CFG exclusion reason")
        for view, index in view_frames.items():
            if index.name.duplicated().any():
                errors.append(f"{name}: duplicate {view} identities")
            for _, graph in index.iterrows():
                if graph.source_path != paths.get(graph["name"]) or graph.label != labels.get(graph["name"]):
                    errors.append(f"{name}: misaligned {view} class: {graph['name']}")
                if graph.source_sha256 != hashes.get(graph["name"]):
                    errors.append(f"{name}: stale {view} source hash: {graph['name']}")
                if (view == "ast" and graph.parser_mode != "javaparser") or (view == "cfg" and graph.extraction_mode != "soot"):
                    errors.append(f"{name}: substitute graph in {view}")
                x = np.load(graph.x_npy)
                edges = np.load(graph.edge_index_npy)
                if not len(x) or not np.isfinite(x).all() or edges.shape != (2, graph.num_edges):
                    errors.append(f"{name}: invalid {view} tensors: {graph['name']}")
                if edges.size and (edges.min() < 0 or edges.max() >= len(x)):
                    errors.append(f"{name}: out-of-bounds {view} edge: {graph['name']}")
                if view == "ast" and edges.shape[1] != len(x) - 1:
                    errors.append(f"{name}: AST is not a tree: {graph['name']}")
        project = ndg[ndg.dataset_name == name]
        if len(project) != 1:
            errors.append(f"{name}: exactly one NDG required")
            continue
        ndg_record = project.iloc[0]
        graph = json.loads(Path(ndg_record.graph_json).read_text())
        nodes = sorted(graph["nodes"], key=lambda n: n["id"])
        if {n["name"] for n in nodes} != expected or len(nodes) != len(expected):
            errors.append(f"{name}: NDG identities differ from mapped samples")
        matrix, y = np.load(ndg_record.x_npy), np.load(ndg_record.y_npy)
        expected_metrics = mapped.set_index("name").loc[[n["name"] for n in nodes], METRIC_COLUMNS].to_numpy(np.float32)
        if not np.array_equal(matrix, expected_metrics):
            errors.append(f"{name}: NDG ordering and metrics view differ")
        for i, node in enumerate(nodes):
            if node["source_path"] != paths[node["name"]] or node["label"] != labels[node["name"]] or y[i] != node["label"]:
                errors.append(f"{name}: NDG label/source alignment error")
        network = nx.DiGraph()
        network.add_nodes_from(range(len(nodes)))
        network.add_edges_from((e["source"], e["target"]) for e in graph["edges"])
        counts = graph["resolution_counts"]
        resolved = sum(v for k, v in counts.items() if k.startswith("resolved_"))
        unresolved = sum(v for k, v in counts.items() if k.startswith("unresolved_"))
        class_counts = mapped.bug.value_counts().to_dict()
        row = dict(project=name, original_classes=len(group), mapped_classes=len(mapped),
                   source_coverage=len(mapped)/len(group), unique_java_files=mapped.source_path.nunique(),
                   clean_classes=int(class_counts.get(0, 0)), defective_classes=int(class_counts.get(1, 0)),
                   defective_fraction=float(mapped.bug.mean()), ast_graphs=len(ast_names), cfg_graphs=len(cfg_names),
                   cfg_unavailable_no_executable_code=len(no_code), ndg_nodes=len(nodes), ndg_edges=len(graph["edges"]),
                   ndg_isolates=len(list(nx.isolates(network))), ndg_weak_components=nx.number_weakly_connected_components(network),
                   source_reference_resolution=resolved/(resolved+unresolved) if resolved+unresolved else 1.,
                   unresolved_source_references=unresolved, metric_conflict_rows=metadata["metric_conflict_rows"])
        if unresolved:
            warnings.append(f"{name}: {unresolved} references unresolved; excluded from dependency edges, diagnostics saved in NDG JSON")
        if metadata["metric_conflict_rows"]:
            warnings.append(f"{name}: {metadata['metric_conflict_rows']} rows have identical metrics across different labels; distinct classes retained")
        rows.append(row)
    for directory, filename in [("ast", "parse_failures.json"), ("cfg", "parse_failures.json"),
                                ("cfg", "validation_issues.json"), ("ndg", "parse_failures.json"),
                                ("ndg", "validation_issues.json")]:
        if json.loads((root / directory / filename).read_text()):
            errors.append(f"{directory}/{filename} is nonempty")
    fingerprint_paths = [root / "promise_preprocessed_log1p.csv", root / "promise_preprocess_summary.json"]
    for view in ("ast", "cfg", "ndg"):
        fingerprint_paths += [root / view / "graph_index.csv", *sorted((root / view).glob("*vocab.json"))]
        if (root / view / "feature_names.json").exists():
            fingerprint_paths.append(root / view / "feature_names.json")
    result = dict(ready_for_training=not errors, prediction_unit="PROMISE_class",
                  input_sha256={str(p.resolve()): sha256(p) for p in fingerprint_paths},
                  min_source_coverage=min_coverage, projects=rows, errors=errors, warnings=warnings)
    destination = root / "quality"
    destination.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(destination / "project_quality.csv", index=False)
    frame[frame.source_path.isna()].to_csv(destination / "excluded_samples.csv", index=False)
    (destination / "data_quality.json").write_text(json.dumps(result, indent=2))
    lines = ["# Dataset preparation audit", "", f"Ready for training: **{not errors}**.", "",
             "Counts refer to labeled Java classes. Classes sharing a source file must stay in the same evaluation split.", "",
             "| Project | Mapped/original | Defective/clean | AST | CFG | No executable code | NDG edges |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['project']} | {r['mapped_classes']}/{r['original_classes']} | {r['defective_classes']}/{r['clean_classes']} | {r['ast_graphs']} | {r['cfg_graphs']} | {r['cfg_unavailable_no_executable_code']} | {r['ndg_edges']} |")
    lines += ["", "No executable code means a verified class with zero concrete bytecode methods, not an extraction failure. Its CFG view is masked.",
              "", "Unmapped classes are listed in `excluded_samples.csv`. Missing labels are rejected. Metrics use log1p; fitted scaling belongs inside training splits.",
              "", "Source hashes, parsed declarations, class member checks and graph alignment are verified. These checks cannot independently establish the correctness of historical defect labels.",
              "", "## Diagnostics", ""] + ["- " + w for w in errors + warnings]
    (destination / "data_quality.md").write_text("\n".join(lines)+"\n")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"ready_for_training={not errors}; report={destination / 'data_quality.md'}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--min-source-coverage", type=float, default=.99)
    args = parser.parse_args()
    if not 0 <= args.min_source_coverage <= 1:
        parser.error("Coverage must be between 0 and 1")
    if not audit(args.output_root.resolve(), args.min_source_coverage)["ready_for_training"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
