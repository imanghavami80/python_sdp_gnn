#!/usr/bin/env python3
"""Preprocess and source-map PROMISE Java defect datasets."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from java_source import analyze_sources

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
EXPECTED_COLUMNS = ["name", *METRIC_COLUMNS, "bug"]


@dataclass(frozen=True)
class ProjectSpec:
    dataset_name: str
    csv_path: Path
    source_root: Path


@dataclass
class PreprocessResult:
    dataset_name: str
    dataframe: pd.DataFrame
    mapping: pd.DataFrame
    summary: dict[str, Any]


def clean_dataset_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip())


def build_source_index(source_root: Path, dataset_name: str = "source_index") -> tuple[dict[str, list[Path]], dict[str, list[Path]]]:
    """Index actual parsed type declarations, including secondary/member classes."""
    analysis = analyze_sources(source_root, dataset_name)
    fqcn_to_paths: dict[str, list[Path]] = {}
    simple_to_paths: dict[str, list[Path]] = {}
    for declaration in analysis["declarations"]:
        resolved = Path(declaration["source_path"]).resolve()
        for name in {declaration["name"], declaration["binary_name"]}:
            candidates = fqcn_to_paths.setdefault(name, [])
            candidates.append(resolved)
        simple_to_paths.setdefault(declaration["name"].rsplit(".", 1)[-1], []).append(resolved)
    return fqcn_to_paths, simple_to_paths


def map_class_to_file(
    class_name: str,
    fqcn_to_paths: dict[str, list[Path]],
    simple_to_paths: dict[str, list[Path]],
) -> tuple[str | None, str]:
    """Resolve PROMISE class name to a Java source file path."""
    normalized = str(class_name)
    exact = fqcn_to_paths.get(normalized, [])
    if not exact:
        normalized = normalized.replace("$", ".")
        exact = fqcn_to_paths.get(normalized, [])
    if len(exact) == 1:
        return str(exact[0]), "exact_fqcn"
    if len(exact) > 1:
        return None, "ambiguous_fqcn"

    # A simple-name fallback is only defensible for an unqualified dataset
    # class. Falling back from a packaged FQCN can silently map a renamed or
    # unrelated class from another package to the wrong source file.
    if "." in normalized:
        return None, "not_found"

    simple_name = normalized
    candidates = simple_to_paths.get(simple_name, [])
    if len(candidates) == 1:
        return str(candidates[0]), "unique_simple_name"
    if len(candidates) > 1:
        return None, "ambiguous_simple_name"
    return None, "not_found"


def validate_project_frame(dataset_name: str, df: pd.DataFrame) -> None:
    if df.empty:
        raise ValueError(f"{dataset_name}: dataset must contain labeled classes")
    missing = [column for column in EXPECTED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"{dataset_name}: missing expected columns: {missing}")
    if df["name"].isna().any() or (df["name"].astype(str).str.strip() == "").any():
        raise ValueError(f"{dataset_name}: class names must be non-empty")
    labels = pd.to_numeric(df["bug"], errors="coerce")
    if not np.isfinite(labels).all() or (labels < 0).any() or (labels != np.floor(labels)).any():
        raise ValueError(f"{dataset_name}: bug labels must be present, finite, non-negative integer counts")
    metrics = df[METRIC_COLUMNS].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(metrics.to_numpy()).all() or (metrics < 0).any().any():
        raise ValueError(f"{dataset_name}: metrics must be present, finite, numeric and non-negative")
    duplicates = df.loc[df["name"].astype(str).duplicated(keep=False), "name"].astype(str).unique().tolist()
    if duplicates:
        raise ValueError(f"{dataset_name}: duplicate class names are unsupported: {duplicates[:10]}")


def normalize_promise_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Select the qualified-class column from common PROMISE CSV layouts."""
    normalized = df.copy()
    # Several benchmark files start with project ``name`` and ``version``
    # metadata, then repeat ``name`` for the class. Pandas disambiguates the
    # prediction-unit column as ``name.1``.
    if "name.1" in normalized.columns:
        normalized["name"] = normalized["name.1"]
    normalized["name"] = normalized["name"].str.strip()
    return normalized


def discover_projects(projects_root: Path) -> list[ProjectSpec]:
    specs: list[ProjectSpec] = []
    for csv_path in sorted(projects_root.glob("*/*.csv")):
        if csv_path.name == "promise_dataset_summary.csv":
            continue
        dataset_name = clean_dataset_name(csv_path.stem)
        specs.append(ProjectSpec(dataset_name=dataset_name, csv_path=csv_path.resolve(), source_root=(csv_path.parent / csv_path.stem).resolve()))
    return specs


def parse_project_arg(value: str, repo_root: Path) -> ProjectSpec:
    parts = value.split(":", 2)
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("--project must use DATASET_NAME:CSV_PATH:SOURCE_ROOT")
    dataset_name, csv_path, source_root = parts
    return ProjectSpec(
        dataset_name=clean_dataset_name(dataset_name),
        csv_path=(repo_root / csv_path).resolve() if not Path(csv_path).is_absolute() else Path(csv_path).resolve(),
        source_root=(repo_root / source_root).resolve() if not Path(source_root).is_absolute() else Path(source_root).resolve(),
    )


def make_scaler(name: str) -> StandardScaler | MinMaxScaler:
    if name == "standard":
        return StandardScaler()
    if name == "minmax":
        return MinMaxScaler()
    raise ValueError("scaler must be 'standard' or 'minmax'")


def load_raw_projects(specs: list[ProjectSpec]) -> list[pd.DataFrame]:
    raw_frames: list[pd.DataFrame] = []
    for spec in specs:
        if not spec.csv_path.exists():
            raise FileNotFoundError(f"{spec.dataset_name}: missing CSV file: {spec.csv_path}")
        if not spec.source_root.exists():
            raise FileNotFoundError(f"{spec.dataset_name}: missing source root: {spec.source_root}")
        df = normalize_promise_schema(pd.read_csv(spec.csv_path))
        validate_project_frame(spec.dataset_name, df)
        df = df[EXPECTED_COLUMNS].copy()
        df.insert(0, "dataset_name", spec.dataset_name)
        raw_frames.append(df)
    return raw_frames


def preprocess_frames(
    specs: list[ProjectSpec],
    raw_frames: list[pd.DataFrame],
    scaler_name: str,
    scale_scope: str,
) -> list[PreprocessResult]:
    """Log-transform metrics and optionally apply exploratory scaling."""
    if scale_scope not in {"global", "project"}:
        raise ValueError("scale_scope must be 'global' or 'project'")

    work_frames = []
    for frame in raw_frames:
        df = frame.copy()
        validate_project_frame(str(df["dataset_name"].iloc[0]), df)
        df["bug"] = (pd.to_numeric(df["bug"], errors="raise") > 0).astype(int)
        for column in METRIC_COLUMNS:
            df[column] = pd.to_numeric(df[column], errors="coerce")
        work_frames.append(df)

    if scaler_name == "none":
        scaled_by_project = []
        for df in work_frames:
            metrics = df[METRIC_COLUMNS].copy()
            missing_counts = metrics.isna().sum()
            if int(missing_counts.sum()) > 0:
                missing = {column: int(count) for column, count in missing_counts.items() if count > 0}
                raise ValueError(
                    "Leakage-safe preprocessing does not globally impute metrics. "
                    f"Missing values must be handled inside each model fold: {missing}"
                )
            if (metrics < 0).any().any():
                raise ValueError("log1p transformation requires non-negative metric features")
            scaled_by_project.append(pd.DataFrame(np.log1p(metrics), columns=METRIC_COLUMNS))
        effective_scale_scope = "deferred_to_within_project_training"
    elif scale_scope == "global":
        combined_metrics = pd.concat([df[METRIC_COLUMNS] for df in work_frames], ignore_index=True)
        medians = combined_metrics.median(numeric_only=True)
        processed_metrics = combined_metrics.fillna(medians)
        if (processed_metrics < 0).any().any():
            raise ValueError("log1p transformation requires non-negative metric features")
        processed_metrics = np.log1p(processed_metrics)
        scaler = make_scaler(scaler_name)
        scaled_all = pd.DataFrame(scaler.fit_transform(processed_metrics), columns=METRIC_COLUMNS)

        offset = 0
        scaled_by_project: list[pd.DataFrame] = []
        for df in work_frames:
            n_rows = len(df)
            scaled_by_project.append(scaled_all.iloc[offset : offset + n_rows].reset_index(drop=True))
            offset += n_rows
        effective_scale_scope = scale_scope
    else:
        scaled_by_project = []
        for df in work_frames:
            metrics = df[METRIC_COLUMNS].copy()
            metrics = metrics.fillna(metrics.median(numeric_only=True))
            if (metrics < 0).any().any():
                raise ValueError("log1p transformation requires non-negative metric features")
            metrics = np.log1p(metrics)
            scaler = make_scaler(scaler_name)
            scaled_by_project.append(pd.DataFrame(scaler.fit_transform(metrics), columns=METRIC_COLUMNS))
        effective_scale_scope = scale_scope

    results: list[PreprocessResult] = []
    for spec, df, scaled_metrics in zip(specs, work_frames, scaled_by_project):
        scaled_df = pd.DataFrame(
            {
                "dataset_name": df["dataset_name"].astype(str),
                "name": df["name"].astype(str),
                "bug": df["bug"].astype(int),
            }
        )
        for column in METRIC_COLUMNS:
            scaled_df[column] = scaled_metrics[column].astype(float)

        analysis = analyze_sources(spec.source_root, spec.dataset_name)
        fqcn_to_paths, simple_to_paths = build_source_index(spec.source_root, spec.dataset_name)
        declarations = {d["name"]: d for d in analysis["declarations"]}
        files = {f["path"]: f for f in analysis["files"]}
        mapping_rows = []
        for class_name in scaled_df["name"]:
            source_path, match_strategy = map_class_to_file(class_name, fqcn_to_paths, simple_to_paths)
            declaration = (declarations.get(str(class_name)) or declarations.get(str(class_name).replace("$", "."), {})) if source_path else {}
            file_record = files.get(source_path, {})
            mapping_rows.append(
                {
                    "dataset_name": spec.dataset_name,
                    "name": class_name,
                    "source_path": source_path,
                    "match_strategy": "declared_type" if match_strategy == "exact_fqcn" else match_strategy,
                    "source_sha256": file_record.get("source_sha256"),
                    "source_encoding": file_record.get("encoding"),
                    "source_kind": declaration.get("kind"),
                    "class_begin_line": declaration.get("begin_line"),
                    "class_end_line": declaration.get("end_line"),
                    "binary_name": declaration.get("binary_name"),
                    "declared_name": declaration.get("name"),
                }
            )
        mapping_df = pd.DataFrame(mapping_rows)
        resolved = mapping_df[mapping_df.source_path.notna()]
        if resolved.duplicated(["source_path", "declared_name"]).any():
            raise ValueError(f"{spec.dataset_name}: multiple dataset rows refer to the same declared class")
        final_df = scaled_df.merge(mapping_df, on=["dataset_name", "name"], how="left")

        strategy_counts = mapping_df["match_strategy"].value_counts(dropna=False).to_dict()
        bug_label_counts = scaled_df["bug"].value_counts(dropna=False).sort_index().to_dict()
        matched = final_df[final_df.source_path.notna()]
        same_metrics = df.duplicated(METRIC_COLUMNS, keep=False)
        metric_conflicts = df.groupby(METRIC_COLUMNS, dropna=False)["bug"].transform("nunique") > 1
        shared_files = matched.groupby("source_path").size()
        summary = {
            "dataset_name": spec.dataset_name,
            "prediction_unit": "PROMISE_class",
            "parser": analysis["backend"],
            "language_level": analysis["language_level"],
            "source_analysis_file": analysis["analysis_file"],
            "csv_sha256": __import__("hashlib").sha256(spec.csv_path.read_bytes()).hexdigest(),
            "source_files_scanned": len(files),
            "source_files_with_parse_errors": sum(not f["parse_ok"] for f in files.values()),
            "mapped_unique_files": int(matched.source_path.nunique()),
            "files_with_multiple_labeled_classes": int((shared_files > 1).sum()),
            "matched_label_counts": {str(k): int(v) for k, v in matched.bug.value_counts().items()},
            "coverage": float(len(matched) / len(df)) if len(df) else 0.0,
            "metric_duplicate_rows": int(same_metrics.sum()),
            "metric_conflict_rows": int(metric_conflicts.sum()),
            "csv_path": str(spec.csv_path),
            "source_root": str(spec.source_root),
            "rows": int(len(final_df)),
            "columns": int(len(final_df.columns)),
            "feature_columns": len(METRIC_COLUMNS),
            "feature_transform": "log1p",
            "scaler": scaler_name,
            "scale_scope": effective_scale_scope,
            "bug_label_counts": {str(k): int(v) for k, v in bug_label_counts.items()},
            "mapped_classes": int(mapping_df["source_path"].notna().sum()),
            "total_classes": int(len(mapping_df)),
            "match_strategy_counts": {str(k): int(v) for k, v in strategy_counts.items()},
        }
        results.append(PreprocessResult(spec.dataset_name, final_df, mapping_df, summary))

    return results


def write_outputs(results: list[PreprocessResult], output_root: Path, scaler_name: str) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    combined_dir = output_root / "promise"
    combined_dir.mkdir(parents=True, exist_ok=True)

    output_suffix = "log1p" if scaler_name == "none" else scaler_name
    combined_frames = []
    summary_rows = []
    for result in results:
        dataset_dir = output_root / result.dataset_name
        dataset_dir.mkdir(parents=True, exist_ok=True)

        preprocessed_path = dataset_dir / f"{result.dataset_name}_preprocessed_{output_suffix}.csv"
        mapping_path = dataset_dir / f"{result.dataset_name}_name_to_source_mapping.csv"
        mapping_json_path = dataset_dir / f"{result.dataset_name}_name_to_source_mapping.json"
        summary_path = dataset_dir / f"{result.dataset_name}_preprocess_summary.json"

        result.dataframe.to_csv(preprocessed_path, index=False)
        result.mapping.to_csv(mapping_path, index=False)
        exclusions = result.dataframe[result.dataframe.source_path.isna()]
        exclusions.to_csv(dataset_dir / f"{result.dataset_name}_excluded_samples.csv", index=False)
        mapping_json_path.write_text(
            json.dumps(result.mapping.set_index("name")["source_path"].to_dict(), indent=2),
            encoding="utf-8",
        )

        result.summary.update(
            {
                "preprocessed_file": str(preprocessed_path),
                "mapping_csv": str(mapping_path),
                "mapping_json": str(mapping_json_path),
            }
        )
        summary_path.write_text(json.dumps(result.summary, indent=2), encoding="utf-8")

        combined_frames.append(result.dataframe)
        summary_rows.append(result.summary)

    combined = pd.concat(combined_frames, ignore_index=True)
    combined_path = combined_dir / f"promise_preprocessed_{output_suffix}.csv"
    combined_summary_path = combined_dir / "promise_preprocess_summary.json"
    combined.to_csv(combined_path, index=False)

    combined_summary = {
        "datasets": [row["dataset_name"] for row in summary_rows],
        "num_datasets": len(summary_rows),
        "rows": int(len(combined)),
        "columns": int(len(combined.columns)),
        "feature_columns": len(METRIC_COLUMNS),
        "feature_transform": "log1p",
        "scaler": scaler_name,
        "scale_scope": results[0].summary["scale_scope"],
        "defective_samples": int(combined["bug"].sum()),
        "non_defective_samples": int((combined["bug"] == 0).sum()),
        "mapped_classes": int(combined["source_path"].notna().sum()),
        "unmapped_classes": int(combined["source_path"].isna().sum()),
        "combined_preprocessed_file": str(combined_path),
        "project_summaries": summary_rows,
    }
    combined_summary_path.write_text(json.dumps(combined_summary, indent=2), encoding="utf-8")

    print("PROMISE preprocessing complete")
    print(f"datasets={len(summary_rows)} rows={len(combined)} columns={len(combined.columns)}")
    print(f"defective_samples={combined_summary['defective_samples']}")
    print(f"mapped_classes={combined_summary['mapped_classes']}/{len(combined)}")
    print(f"combined_preprocessed_file={combined_path}")
    print(f"combined_summary={combined_summary_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess PROMISE Java SDP datasets.")
    parser.add_argument("--projects-root", type=Path, default=Path("projects"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--scaler",
        choices=["none", "standard", "minmax"],
        default="none",
        help="Default 'none' defers fitted scaling to within-project training and writes log1p metrics.",
    )
    parser.add_argument(
        "--scale-scope",
        choices=["global", "project"],
        default="global",
        help="Use global scaling across all datasets or fit one scaler per project.",
    )
    parser.add_argument(
        "--project",
        action="append",
        default=[],
        metavar="DATASET:CSV_PATH:SOURCE_ROOT",
        help="Explicit project specification. Can be repeated. Defaults to auto-discovery.",
    )
    parser.add_argument("--dataset-name", help="Single-project dataset name.")
    parser.add_argument("--csv-path", type=Path, help="Single-project PROMISE CSV path.")
    parser.add_argument("--source-root", type=Path, help="Single-project source root.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    projects_root = (repo_root / args.projects_root).resolve() if not args.projects_root.is_absolute() else args.projects_root
    output_root = (repo_root / args.output_root).resolve() if not args.output_root.is_absolute() else args.output_root

    specs: list[ProjectSpec]
    if args.csv_path or args.source_root or args.dataset_name:
        if not (args.csv_path and args.source_root and args.dataset_name):
            raise SystemExit("--dataset-name, --csv-path, and --source-root must be provided together")
        csv_path = (repo_root / args.csv_path).resolve() if not args.csv_path.is_absolute() else args.csv_path.resolve()
        source_root = (repo_root / args.source_root).resolve() if not args.source_root.is_absolute() else args.source_root.resolve()
        specs = [ProjectSpec(clean_dataset_name(args.dataset_name), csv_path, source_root)]
    elif args.project:
        specs = [parse_project_arg(value, repo_root) for value in args.project]
    else:
        specs = discover_projects(projects_root)

    if not specs:
        raise SystemExit("No PROMISE datasets found")

    raw_frames = load_raw_projects(specs)
    results = preprocess_frames(specs, raw_frames, scaler_name=args.scaler, scale_scope=args.scale_scope)
    write_outputs(results, output_root=output_root, scaler_name=args.scaler)


if __name__ == "__main__":
    main()
