#!/usr/bin/env python3
"""Analyses of finished runs that need no new training.

``missing-cfg``
    Test scores separately for classes with and without a CFG (the CFG view is
    masked for classes without executable bytecode). For every seed the test
    classes of all projects are pooled, because each project has only a few
    test classes without a CFG. Three probabilities are scored: the final one
    (``probability``), the GNN alone (the saved model re-run without the RF
    blend) and the Random Forest alone (``rf_probability``).

``cluster-assumption``
    Do classes that are close in embedding space need the same mix of views?
    For every baseline run, the per-class view weights of the shared gate are
    compared with K-means clusters of the same descriptors the cluster router
    uses (block-normalized view embeddings of training classes). It reports
    the share of view-weight variance explained by those clusters (eta squared)
    against random clusters of the same sizes and against K-means on the view
    weights themselves (the best K clusters can do), and the agreement (ARI)
    between the two clusterings.

Both read only saved checkpoints and predictions. Test labels are used only
for the scores of ``missing-cfg``; ``cluster-assumption`` uses no labels
except the training-class defect rate per cluster.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from thesis_project.models import NDGEncoderConfig  # noqa: E402
from thesis_project.training.ndg import binary_metrics, make_model  # noqa: E402

VIEWS = ["ndg", "metrics", "ast", "cfg"]
SCORES = ["f1", "mcc", "pr_auc", "roc_auc", "brier_score"]


def load_saved(project_dir: Path):
    saved = torch.load(project_dir / "checkpoints" / "ndg.pt", weights_only=False, map_location="cpu")
    model = make_model(NDGEncoderConfig(**saved["encoder_config"]), torch.device("cpu"))
    model.load_state_dict(saved["model_state_dict"])
    model.eval()
    with torch.no_grad():
        embeddings, info = model.encoder(**saved["model_inputs"], return_attention=True)
        gnn = torch.sigmoid(model.classifier(embeddings).view(-1)).numpy()
    return saved, info, gnn


def runs(root: Path):
    for seed_dir in sorted(root.glob("seed_*")):
        for project_dir in sorted((seed_dir / "projects").glob("*")):
            yield int(seed_dir.name.split("_")[1]), project_dir


def missing_cfg_rows(root: Path) -> pd.DataFrame:
    rows = []
    for seed, project_dir in runs(root):
        saved, _, gnn = load_saved(project_dir)
        mask = saved["model_inputs"]["view_mask"].numpy().astype(bool)
        position = {name: i for i, name in enumerate(saved["node_names"])}
        pred = pd.read_csv(project_dir / "predictions.csv")
        test = pred[pred.split.eq("test")].copy()
        index = test.name.map(position).to_numpy()
        test["has_cfg"] = mask[index, VIEWS.index("cfg")]
        test["gnn_probability"] = gnn[index]
        test["seed"], test["project"] = seed, project_dir.name
        rows.append(test)
    return pd.concat(rows, ignore_index=True)


def score_subsets(frame: pd.DataFrame) -> pd.DataFrame:
    columns = {"final": "probability", "gnn": "gnn_probability"}
    if "rf_probability" in frame:
        columns["rf"] = "rf_probability"
    rows = []
    for (seed, has_cfg), part in frame.groupby(["seed", "has_cfg"]):
        for source, column in columns.items():
            m = binary_metrics(part.label.to_numpy(), part[column].to_numpy(), 0.5)
            rows.append(dict(seed=seed, subset="with CFG" if has_cfg else "without CFG", source=source,
                             classes=len(part), defect_rate=float(part.label.mean()),
                             **{s: m[s] for s in SCORES}))
    return pd.DataFrame(rows)


def eta_squared(values: np.ndarray, labels: np.ndarray) -> float:
    """Share of the total variance of ``values`` (rows x columns) explained by ``labels``."""
    total = ((values - values.mean(0)) ** 2).sum()
    if total <= 0:
        return 0.0
    within = sum(((values[labels == k] - values[labels == k].mean(0)) ** 2).sum() for k in np.unique(labels))
    return float(1 - within / total)


def router_descriptors(view_embeddings: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The cluster router's descriptor: per-view L2-normalized blocks, masked, equal total norm."""
    visible = np.where(mask[..., None], view_embeddings, 0.0)
    norms = np.linalg.norm(visible, axis=-1, keepdims=True)
    normalized = visible / np.maximum(norms, 1e-8)
    return normalized.reshape(len(normalized), -1) / np.sqrt(mask.sum(1))[:, None]


def cluster_assumption_row(saved, info, k: int, seed: int, permutations: int = 200) -> dict:
    train = np.asarray(saved["split"]["train"])
    mask = saved["model_inputs"]["view_mask"].numpy().astype(bool)[train]
    weights = info["view_weights"].numpy()[train]
    descriptors = router_descriptors(info["view_embeddings"].numpy()[train], mask)
    embedding_clusters = KMeans(k, n_init=20, random_state=seed).fit_predict(descriptors)
    weight_clusters = KMeans(k, n_init=20, random_state=seed).fit_predict(weights)
    rng = np.random.default_rng(seed)
    null = [eta_squared(weights, rng.permutation(embedding_clusters)) for _ in range(permutations)]
    observed = eta_squared(weights, embedding_clusters)
    return dict(
        training_classes=len(train),
        view_weight_sd=float(weights.std(0).mean()),
        mean_view_weights={v: float(w) for v, w in zip(VIEWS, weights.mean(0), strict=True)},
        eta2_embedding_clusters=observed,
        eta2_random_clusters=float(np.mean(null)),
        eta2_random_p95=float(np.quantile(null, .95)),
        p_value=float((1 + sum(n >= observed for n in null)) / (1 + permutations)),
        eta2_weight_clusters=eta_squared(weights, weight_clusters),
        ari_embedding_vs_weight_clusters=float(adjusted_rand_score(embedding_clusters, weight_clusters)),
        cluster_sizes=np.bincount(embedding_clusters, minlength=k).tolist(),
    )


def cluster_assumption(root: Path, k: int) -> pd.DataFrame:
    rows = []
    for seed, project_dir in runs(root):
        saved, info, _ = load_saved(project_dir)
        row = cluster_assumption_row(saved, info, k, seed)
        y = pd.read_csv(project_dir / "split.csv")
        train = y[y.split.eq("train")]
        row.update(seed=seed, project=project_dir.name, training_defect_rate=float(train.label.mean()))
        rows.append(row)
    return pd.DataFrame(rows)


def markdown(frame: pd.DataFrame, index: bool = False) -> str:
    """Small Markdown table writer (no optional dependency)."""
    frame = frame.reset_index() if index else frame
    head = "| " + " | ".join(map(str, frame.columns)) + " |"
    rule = "| " + " | ".join("---" for _ in frame.columns) + " |"
    body = ["| " + " | ".join(map(str, row)) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([head, rule, *body])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("missing-cfg")
    a.add_argument("--run", action="append", required=True, metavar="LABEL=ROOT",
                   help="Model root holding seed_* folders; repeat for several models.")
    a.add_argument("--output", type=Path, required=True, help="Output path without suffix (.json and .md).")
    b = sub.add_parser("cluster-assumption")
    b.add_argument("--root", type=Path, required=True, help="Baseline model root holding seed_* folders.")
    b.add_argument("--clusters", type=int, default=3)
    b.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "missing-cfg":
        tables = []
        for spec in args.run:
            label, root = spec.split("=", 1)
            tables.append(score_subsets(missing_cfg_rows(Path(root))).assign(model=label))
        per_seed = pd.concat(tables, ignore_index=True)
        mean = (per_seed.groupby(["model", "source", "subset"])[["classes", "defect_rate", *SCORES]]
                .mean().round(4).reset_index())
        per_seed.to_json(args.output.with_suffix(".json"), orient="records", indent=1)
        args.output.with_suffix(".md").write_text(
            "# Test scores with and without a CFG (mean over seeds; test classes pooled per seed)\n\n"
            + markdown(mean) + "\n")
        print(mean.to_string(index=False))
    else:
        table = cluster_assumption(args.root, args.clusters)
        table.to_json(args.output.with_suffix(".json"), orient="records", indent=1)
        cols = ["eta2_embedding_clusters", "eta2_random_clusters", "eta2_weight_clusters",
                "ari_embedding_vs_weight_clusters", "view_weight_sd"]
        by_project = table.groupby("project")[cols + ["p_value"]].mean().round(3)
        overall = table[cols].mean().round(3)
        significant = int((table.p_value < .05).sum())
        args.output.with_suffix(".md").write_text(
            f"# Clustering assumption (K = {args.clusters}, training classes, baseline view weights)\n\n"
            + markdown(by_project, index=True) + "\n\nOverall mean:\n\n" + markdown(overall.to_frame("mean"), index=True)
            + f"\n\nRuns with p < 0.05 (embedding clusters explain more than random): {significant} of {len(table)}\n")
        print(by_project.to_string())
        print(overall.to_string())
        print(f"p<0.05 in {significant}/{len(table)} runs")


if __name__ == "__main__":
    main()
