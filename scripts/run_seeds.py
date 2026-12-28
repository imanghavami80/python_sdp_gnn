#!/usr/bin/env python3
"""Run matched multi-seed experiments and summarize them across seeds.

Two subcommands:

``run``
    Train every requested model for every seed by calling
    ``evaluate_ndg_within_project.py`` with an output folder
    ``<root>/<model>/seed_<seed>``. Finished runs are skipped, so an interrupted
    batch can be resumed. Extra evaluator arguments follow ``--``.

``summarize``
    Read finished runs from one or more labelled roots and write a JSON and a
    Markdown summary: equal-project macro scores per seed, their mean and SD
    across seeds, per-project means, and paired differences against a
    reference label. Seeds missing from any group are reported, not imputed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
EVALUATOR = REPO_ROOT / "scripts" / "evaluate_ndg_within_project.py"
DEV_SEEDS = (17, 29, 71, 101, 2027)
FINAL_SEEDS = (3, 11, 53, 97, 1009)
METRICS = ("f1", "mcc", "pr_auc", "roc_auc", "balanced_accuracy", "precision", "recall", "brier_score")
MODEL_FLAGS = {
    "baseline": ["--fusion", "gated"],
    "cluster": ["--fusion", "cluster", "--fusion-clusters", "3", "--fusion-routing", "cluster"],
    "cluster_uniform": ["--fusion", "cluster", "--fusion-clusters", "3", "--fusion-routing", "uniform"],
}


def parse_seeds(value: str) -> list[int]:
    if value == "dev":
        return list(DEV_SEEDS)
    if value == "final":
        return list(FINAL_SEEDS)
    seeds = [int(item) for item in value.split(",") if item.strip()]
    if not seeds or len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError("Seeds must be 'dev', 'final' or unique comma-separated integers")
    return seeds


def run_directory(root: Path, model: str, seed: int) -> Path:
    return root / model / f"seed_{seed}"


def is_finished(directory: Path) -> bool:
    return (directory / "summary.json").is_file()


def run(args: argparse.Namespace) -> None:
    root = args.root if args.root.is_absolute() else REPO_ROOT / args.root
    extra = args.extra
    for seed in args.seeds:
        for model in args.models:
            directory = run_directory(root, model, seed)
            if is_finished(directory):
                print(f"skip model={model} seed={seed}: finished", flush=True)
                continue
            if directory.exists() and any(directory.iterdir()):
                raise SystemExit(f"Incomplete run folder {directory}; inspect and remove it before resuming.")
            command = [sys.executable, str(EVALUATOR), *MODEL_FLAGS[model], "--seed", str(seed),
                       "--device", args.device, "--require-all-projects", "--output-dir", str(directory), *extra]
            if args.reuse_upstream_root is not None:
                source = args.reuse_upstream_root / "baseline" / f"seed_{seed}"
                source = source if source.is_absolute() else REPO_ROOT / source
                if not is_finished(source):
                    raise SystemExit(f"No finished run to reuse upstream encoders from: {source}")
                command += ["--reuse-upstream", str(source)]
            print(f"run model={model} seed={seed}: {' '.join(command[1:])}", flush=True)
            log = directory.parent / f"seed_{seed}.log"
            directory.parent.mkdir(parents=True, exist_ok=True)
            with log.open("w") as handle:
                result = subprocess.run(command, cwd=REPO_ROOT, stdout=handle, stderr=subprocess.STDOUT)
            if result.returncode:
                raise SystemExit(f"Run failed (model={model}, seed={seed}); see {log}")
    print("all runs finished", flush=True)


def load_group(root: Path) -> dict[int, pd.DataFrame]:
    """Map seed -> metrics.csv for every finished run under ``root``."""
    runs = {}
    for directory in sorted(root.glob("seed_*")):
        if is_finished(directory):
            runs[int(directory.name.removeprefix("seed_"))] = pd.read_csv(directory / "metrics.csv")
    return runs


def split_fingerprint(run_dir: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted((run_dir / "projects").glob("*/split.csv")):
        digest.update(path.parent.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def seed_macro(project_metrics: pd.DataFrame) -> dict[str, float]:
    """Equal-project macro mean of the neural model's test metrics for one run."""
    return {metric: float(pd.to_numeric(project_metrics[metric]).mean()) for metric in METRICS}


TEST_METRICS = ("f1", "mcc", "pr_auc", "roc_auc", "brier_score")
LOWER_IS_BETTER = {"brier_score"}


def cliffs_delta(better: np.ndarray, worse: np.ndarray) -> float:
    """P(x > y) - P(x < y) over all pairs; positive favours ``better``."""
    x, y = np.asarray(better, dtype=float)[:, None], np.asarray(worse, dtype=float)[None, :]
    return float(np.mean(x > y) - np.mean(x < y))


def delta_magnitude(delta: float) -> str:
    """Romano et al. (2006) thresholds."""
    d = abs(delta)
    return "negligible" if d < 0.147 else "small" if d < 0.33 else "medium" if d < 0.474 else "large"


def holm(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as given)."""
    order = np.argsort(p_values)
    adjusted, running = np.empty(len(p_values)), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted.tolist()


def paired_tests(groups, reference: str, seeds: list[int]) -> dict:
    """Wilcoxon signed-rank tests and Cliff's delta over matched (seed, project) pairs.

    Each project of each seed is one pair (same split for both models). p-values
    are Holm-adjusted per metric across the compared groups. Cliff's delta is
    oriented so that a positive value favours the group over the reference
    (for the Brier score, lower is better).
    """
    from scipy.stats import wilcoxon

    def values(label, metric):
        frame = pd.concat([groups[label][s].assign(seed=s) for s in seeds])
        return frame.set_index(["seed", "project"])[metric].astype(float).sort_index()

    result = {label: {} for label in groups if label != reference}
    for metric in TEST_METRICS:
        ref = values(reference, metric)
        raw = {}
        for label in result:
            other = values(label, metric).reindex(ref.index)
            sign = -1.0 if metric in LOWER_IS_BETTER else 1.0
            diffs = sign * (other.to_numpy() - ref.to_numpy())
            try:
                p_value = float(wilcoxon(diffs).pvalue) if np.any(diffs != 0) else 1.0
            except ValueError:
                p_value = 1.0
            delta = cliffs_delta(sign * other.to_numpy(), sign * ref.to_numpy())
            raw[label] = p_value
            result[label][metric] = dict(pairs=int(len(diffs)), pairs_better=int((diffs > 0).sum()),
                                         pairs_worse=int((diffs < 0).sum()), wilcoxon_p=p_value,
                                         cliffs_delta=delta, magnitude=delta_magnitude(delta))
        for label, adjusted in zip(raw, holm(list(raw.values()))):
            result[label][metric]["wilcoxon_p_holm"] = adjusted
    return result


def summarize_groups(groups: dict[str, dict[int, pd.DataFrame]], reference: str | None) -> dict:
    seeds = sorted(set.intersection(*(set(runs) for runs in groups.values()))) if groups else []
    missing = {label: sorted(set().union(*(set(r) for r in groups.values())) - set(runs))
               for label, runs in groups.items()}
    projects = None
    for runs in groups.values():
        for seed in seeds:
            names = sorted(runs[seed]["project"].astype(str))
            if projects is None:
                projects = names
            elif names != projects:
                raise ValueError("All runs must cover the same projects")
    summary: dict = dict(seeds=seeds, missing_seeds=missing, projects=projects or [], groups={})
    per_seed = {label: {seed: seed_macro(runs[seed]) for seed in seeds} for label, runs in groups.items()}
    for label, runs in groups.items():
        table = pd.DataFrame(per_seed[label]).T
        per_project = pd.concat([runs[s].assign(seed=s) for s in seeds]) if seeds else pd.DataFrame()
        summary["groups"][label] = dict(
            per_seed={str(seed): values for seed, values in per_seed[label].items()},
            mean={m: float(table[m].mean()) for m in METRICS} if seeds else {},
            sd={m: float(table[m].std(ddof=1)) if len(seeds) > 1 else None for m in METRICS} if seeds else {},
            per_project_mean={
                str(project): {m: float(pd.to_numeric(frame[m]).mean()) for m in METRICS}
                for project, frame in per_project.groupby("project")
            } if seeds else {},
        )
    if reference is not None:
        if reference not in groups:
            raise ValueError(f"Reference label {reference!r} is not a group")
        summary["reference"] = reference
        summary["paired_vs_reference"] = {}
        for label in groups:
            if label == reference:
                continue
            result = {}
            for metric in METRICS:
                diffs = np.array([per_seed[label][s][metric] - per_seed[reference][s][metric] for s in seeds])
                better = diffs < 0 if metric == "brier_score" else diffs > 0
                worse = diffs > 0 if metric == "brier_score" else diffs < 0
                result[metric] = dict(mean_difference=float(diffs.mean()) if len(diffs) else None,
                                      seeds_better=int(better.sum()), seeds_worse=int(worse.sum()),
                                      per_seed={str(s): float(d) for s, d in zip(seeds, diffs)})
            summary["paired_vs_reference"][label] = result
        if seeds and len(groups) > 1:
            summary["statistical_tests"] = paired_tests(groups, reference, seeds)
    return summary


def markdown(summary: dict, title: str) -> str:
    labels = list(summary["groups"])
    lines = [f"# {title}", "",
             f"Seeds: {', '.join(map(str, summary['seeds'])) or 'none'}. "
             f"Projects: {', '.join(summary['projects'])}.",
             "Each seed's score is the equal-project macro mean; the table averages seeds equally.", ""]
    missing = {k: v for k, v in summary["missing_seeds"].items() if v}
    if missing:
        lines += [f"Seeds excluded because a group lacks them: {missing}", ""]
    lines += ["| Metric | " + " | ".join(f"{label} mean (SD)" for label in labels) + " |",
              "| --- |" + " ---: |" * len(labels)]
    for metric in METRICS:
        cells = []
        for label in labels:
            group = summary["groups"][label]
            mean, sd = group["mean"].get(metric), group["sd"].get(metric)
            cells.append("n/a" if mean is None else f"{mean:.4f}" + (f" ({sd:.4f})" if sd is not None else ""))
        lines.append(f"| {metric} | " + " | ".join(cells) + " |")
    if "paired_vs_reference" in summary:
        reference = summary["reference"]
        lines += ["", f"## Paired differences against `{reference}`", "",
                  "| Group | Metric | Mean difference | Seeds better / worse |", "| --- | --- | ---: | ---: |"]
        for label, result in summary["paired_vs_reference"].items():
            for metric in ("f1", "mcc", "pr_auc", "roc_auc", "brier_score"):
                row = result[metric]
                if row["mean_difference"] is not None:
                    lines.append(f"| {label} | {metric} | {row['mean_difference']:+.4f} | "
                                 f"{row['seeds_better']} / {row['seeds_worse']} |")
    if summary.get("statistical_tests"):
        reference = summary["reference"]
        lines += ["", f"## Statistical tests against `{reference}`", "",
                  "Wilcoxon signed-rank test over matched (seed, project) pairs; p-values Holm-adjusted per "
                  "metric across groups. Cliff's delta > 0 favours the group (Brier: lower is better); "
                  "magnitude by Romano et al. (2006).", "",
                  "| Group | Metric | Pairs better / worse | p (Holm) | Cliff's delta |",
                  "| --- | --- | ---: | ---: | ---: |"]
        for label, result in summary["statistical_tests"].items():
            for metric in TEST_METRICS:
                row = result[metric]
                lines.append(f"| {label} | {metric} | {row['pairs_better']} / {row['pairs_worse']} | "
                             f"{row['wilcoxon_p_holm']:.4f} | {row['cliffs_delta']:+.3f} ({row['magnitude']}) |")
    lines += ["", "## Macro F1 per seed", "", "| Seed | " + " | ".join(labels) + " |",
              "| --- |" + " ---: |" * len(labels)]
    for seed in summary["seeds"]:
        lines.append(f"| {seed} | " + " | ".join(
            f"{summary['groups'][label]['per_seed'][str(seed)]['f1']:.4f}" for label in labels) + " |")
    lines += ["", "## Per-project mean F1 over seeds", "", "| Project | " + " | ".join(labels) + " |",
              "| --- |" + " ---: |" * len(labels)]
    for project in summary["projects"]:
        lines.append(f"| {project} | " + " | ".join(
            f"{summary['groups'][label]['per_project_mean'][project]['f1']:.4f}" for label in labels) + " |")
    return "\n".join(lines) + "\n"


def summarize(args: argparse.Namespace) -> None:
    groups, roots = {}, {}
    for item in args.group:
        label, _, path = item.partition("=")
        if not label or not path or label in groups:
            raise SystemExit("Use unique --group LABEL=PATH entries")
        root = Path(path) if Path(path).is_absolute() else REPO_ROOT / path
        groups[label], roots[label] = load_group(root), root
    summary = summarize_groups(groups, args.reference)
    # Matched comparisons need identical splits for every seed.
    integrity = {}
    for seed in summary["seeds"]:
        prints = {label: split_fingerprint(roots[label] / f"seed_{seed}") for label in groups}
        integrity[str(seed)] = len(set(prints.values())) == 1
    summary["identical_splits_per_seed"] = integrity
    if not all(integrity.values()):
        print(f"WARNING: split files differ within some seeds: {integrity}", flush=True)
    output = args.output if args.output.is_absolute() else REPO_ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    output.with_suffix(".md").write_text(markdown(summary, args.title))
    print(output.with_suffix(".md").read_text())


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Everything after a literal ``--`` is passed to the evaluator unchanged."""
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run", help="Train models for several seeds. Evaluator arguments follow --.")
    runner.add_argument("--root", type=Path, required=True, help="Experiment folder, e.g. outputs/promise/multiseed/step1")
    runner.add_argument("--seeds", type=parse_seeds, default=list(DEV_SEEDS), help="'dev', 'final' or comma-separated")
    runner.add_argument("--models", nargs="+", choices=sorted(MODEL_FLAGS), default=["baseline", "cluster"])
    runner.add_argument("--device", default="cpu")
    runner.add_argument("--reuse-upstream-root", type=Path, default=None,
                        help="Experiment folder whose baseline/seed_<seed> AST/CFG encoders are reused "
                             "(they are identical for every fusion model of a seed)")
    summary = commands.add_parser("summarize", help="Summarize finished runs across seeds.")
    summary.add_argument("--group", action="append", required=True, help="LABEL=PATH to a folder of seed_* runs")
    summary.add_argument("--reference", help="Label used for paired differences")
    summary.add_argument("--output", type=Path, required=True, help="Output path without suffix (.md and .json written)")
    summary.add_argument("--title", default="Multi-seed comparison")
    args = parser.parse_args(argv)
    if args.command == "run":
        args.extra = extra
    elif extra:
        parser.error("Evaluator arguments after -- are only valid with 'run'")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run(args) if args.command == "run" else summarize(args)


if __name__ == "__main__":
    main()
