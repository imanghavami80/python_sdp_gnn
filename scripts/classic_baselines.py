#!/usr/bin/env python3
"""Classic metric-only baselines on the exact splits of finished GNN runs.

For every ``seed_<seed>`` folder under ``--splits-root`` (for example
``outputs/promise/v2/reference/baseline``), this trains a Random Forest, a
Logistic Regression, Gaussian Naive Bayes, an RBF SVM and XGBoost on the 20 log1p
PROMISE metrics of each project's
**training** classes, scores the **test** classes with threshold 0.5, and
writes one run folder per model and seed:

    <output-root>/<model>/seed_<seed>/
        metrics.csv, summary.json, projects/<project>/{split.csv, predictions.csv}

The layout matches the evaluator's, so ``run_seeds.py summarize`` can put these
models in the same table as the GNN runs (``--group rf=<output-root>/rf``).
Validation classes are not used: these models have no epochs or thresholds to
choose. Test labels are used only for scoring.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from thesis_project.training.ndg import binary_metrics  # noqa: E402

METRIC_COLUMNS = ['f1', 'mcc', 'precision', 'recall', 'accuracy', 'balanced_accuracy', 'g_mean',
                  'roc_auc', 'pr_auc', 'brier_score']
MODELS = ("rf", "lr", "nb", "svm", "xgb")


def make_model(name: str, seed: int, y_train: np.ndarray | None = None):
    """Fixed, commonly used settings; none is tuned on these data."""
    if name == "rf":
        return RandomForestClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced",
                                      random_state=seed, n_jobs=-1)
    if name == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000))
    if name == "nb":
        return GaussianNB()
    if name == "svm":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
                                                   probability=True, random_state=seed))
    if name == "xgb":
        from xgboost import XGBClassifier  # optional dependency, only needed for this model
        positives = max(int(np.sum(y_train)), 1)
        return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, scale_pos_weight=(len(y_train) - positives) / positives,
                             eval_metric="logloss", random_state=seed, n_jobs=-1)
    raise ValueError(f"Unknown model {name!r}")


def fit_predict(name: str, seed: int, x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    """Impute missing metrics with training medians, fit on training rows, return test probabilities."""
    medians = np.nanmedian(x_train, axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians)
    x_train = np.where(np.isnan(x_train), medians, x_train)
    x_test = np.where(np.isnan(x_test), medians, x_test)
    model = make_model(name, seed, y_train)
    model.fit(x_train, y_train)
    return model.predict_proba(x_test)[:, 1]


def run_seed(seed_dir: Path, data: pd.DataFrame, features: list[str], seed: int, output_root: Path,
             models: tuple[str, ...] = MODELS) -> None:
    rows = {name: [] for name in models}
    for split_path in sorted((seed_dir / "projects").glob("*/split.csv")):
        project = split_path.parent.name
        split = pd.read_csv(split_path)
        table = data[data.dataset_name.eq(project)].set_index("name")
        x = table.loc[split.name, features].to_numpy(dtype=float)
        y = split.label.to_numpy(dtype=int)
        train, test = split.split.eq("train").to_numpy(), split.split.eq("test").to_numpy()
        for name in models:
            probabilities = fit_predict(name, seed, x[train], y[train], x[test])
            metrics = binary_metrics(y[test], probabilities, 0.5)
            rows[name].append(dict(project=project, train=int(train.sum()),
                                   validation=int(split.split.eq("validation").sum()), test=int(test.sum()),
                                   test_defective=int(y[test].sum()), threshold=0.5,
                                   **{m: metrics[m] for m in METRIC_COLUMNS}))
            out = output_root / name / f"seed_{seed}" / "projects" / project
            out.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(split_path, out / "split.csv")
            pd.DataFrame(dict(name=split.name[test].to_numpy(), split="test", label=y[test],
                              probability=probabilities, prediction=(probabilities >= 0.5).astype(int))
                         ).to_csv(out / "predictions.csv", index=False)
    for name in models:
        run_dir = output_root / name / f"seed_{seed}"
        metrics = pd.DataFrame(rows[name])
        metrics.to_csv(run_dir / "metrics.csv", index=False)
        summary = dict(model=name, seed=seed, projects=metrics.project.tolist(),
                       mean_over_projects={m: float(metrics[m].mean()) for m in METRIC_COLUMNS},
                       features=features, splits_from=str(seed_dir), test_labels_used_for_training=False)
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits-root", type=Path, required=True,
                        help="Folder with seed_<seed>/projects/<project>/split.csv (a finished GNN model group)")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("outputs/promise"))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS),
                        help="Models to train (default: all; xgb needs the xgboost package)")
    args = parser.parse_args(argv)
    resolve = lambda p: p if p.is_absolute() else REPO_ROOT / p  # noqa: E731
    data_root, splits_root, output_root = map(resolve, (args.data_root, args.splits_root, args.output_root))
    data = pd.read_csv(data_root / "promise_preprocessed_log1p.csv")
    features = json.loads((data_root / "ndg" / "feature_names.json").read_text())
    seed_dirs = sorted(d for d in splits_root.glob("seed_*") if (d / "summary.json").is_file())
    if not seed_dirs:
        raise SystemExit(f"No finished seed_* runs under {splits_root}")
    for seed_dir in seed_dirs:
        seed = int(seed_dir.name.removeprefix("seed_"))
        run_seed(seed_dir, data, features, seed, output_root, tuple(args.models))
        print(f"seed={seed} done", flush=True)


if __name__ == "__main__":
    main()
