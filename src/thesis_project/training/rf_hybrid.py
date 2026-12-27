"""Random Forest helpers for the optional RF hybrid (``--rf-feature``, ``--rf-blend``).

Both options use a Random Forest trained on the 20 PROMISE metrics of a
project's **training** classes only.

* ``rf_probabilities`` gives every class an RF defect probability. Training
  classes get an out-of-fold probability (grouped, stratified 5-fold inside the
  training set, so no class is scored by a forest that saw it or another class
  from the same source file). Validation and test classes get the probability
  of a forest fitted on all training classes.
* ``choose_blend_weight`` picks the weight of the RF probability in
  ``(1 - alpha) * p_model + alpha * p_rf`` on the validation classes.

No test label is read by either function.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold

BLEND_WEIGHTS = (0.0, 0.25, 0.5, 0.75)  # fixed before evaluation, not tuned
RF_FOLDS = 5


def make_forest(seed: int) -> RandomForestClassifier:
    """Same forest as ``scripts/classic_baselines.py``."""
    return RandomForestClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced",
                                  random_state=seed, n_jobs=-1)


def rf_probabilities(x: np.ndarray, y: np.ndarray, train: np.ndarray, groups: np.ndarray,
                     seed: int, folds: int = RF_FOLDS) -> np.ndarray:
    """Out-of-fold RF probabilities for training rows, full-train RF probabilities elsewhere.

    ``x`` holds raw (log1p) metrics with NaN for missing values; they are imputed
    with training medians. Only ``y[train]`` is read.
    """
    x = np.asarray(x, dtype=np.float64)
    train = np.asarray(train)
    medians = np.nanmedian(x[train], axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians)
    x = np.where(np.isnan(x), medians, x)
    y_train = np.asarray(y)[train].astype(int)
    if np.isnan(np.asarray(y, dtype=float)[train]).any():
        raise ValueError("Training labels must be known")
    probabilities = np.full(len(x), np.nan)
    others = np.setdiff1d(np.arange(len(x)), train)
    full = make_forest(seed).fit(x[train], y_train)
    probabilities[others] = full.predict_proba(x[others])[:, 1]
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fit_rows, score_rows in splitter.split(x[train], y_train, groups=np.asarray(groups)[train]):
        forest = make_forest(seed).fit(x[train[fit_rows]], y_train[fit_rows])
        probabilities[train[score_rows]] = forest.predict_proba(x[train[score_rows]])[:, 1]
    if np.isnan(probabilities).any():
        raise ValueError("Some classes received no RF probability")
    return probabilities


def balanced_log_loss(y: np.ndarray, p: np.ndarray) -> float:
    """Class-balanced binary cross-entropy, matching the training loss."""
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    losses = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return float(np.mean([losses[y == c].mean() for c in (0, 1) if (y == c).any()]))


def choose_blend_weight(y_val: np.ndarray, p_model: np.ndarray, p_rf: np.ndarray,
                        weights: tuple[float, ...] = BLEND_WEIGHTS) -> float:
    """Weight with the lowest balanced validation log loss; ties go to the smaller weight."""
    scores = [balanced_log_loss(y_val, (1 - w) * p_model + w * p_rf) for w in weights]
    return float(weights[int(np.argmin(scores))])
