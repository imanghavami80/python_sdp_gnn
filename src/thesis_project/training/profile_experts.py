"""Profile-cluster experts (P3): a second stage on top of the trained baseline.

1. The trained, frozen gated baseline gives every class a *view-usage
   profile*: its four fusion view weights (NDG, metrics, AST, CFG). No label
   is needed for this, so validation and test classes get one too.
2. K-means groups the **training** classes' profiles into K clusters; every
   other class goes to the nearest centroid.
3. Each cluster ``k`` gets a small expert that corrects the baseline logit:
   ``logit = baseline_logit + h . u_k + b_k`` with ``h`` the baseline's final
   class embedding. Experts start at zero, so the model starts as the baseline.
4. Only the experts are trained, on training classes, with the baseline's
   class-balanced loss plus an L2 penalty. Validation loss picks the epoch, and
   epoch 0 (the plain baseline) is a candidate, so a useless expert is dropped.

``control='random'`` keeps the cluster sizes of every split but shuffles which
class is in which cluster: the gain of real clusters over this control is what
the profiles themselves add. K = 1 (one expert for all classes) is the
no-clustering control.

All settings below were fixed before any run; none is tuned on these data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.cluster import KMeans

EPOCHS = 100
LEARNING_RATE = 1e-2
L2 = 1e-2
CANDIDATE_K = (1, 2, 3, 4, 5, 6)


@dataclass
class ProfileExpertResult:
    clusters: int
    assignment: np.ndarray        # cluster of every class
    centroids: np.ndarray         # K x 4 view-weight centroids
    logits: np.ndarray            # corrected logit of every class
    selected_epoch: int           # 0 = plain baseline kept
    validation_loss: float
    expert_weight: np.ndarray     # K x d
    expert_bias: np.ndarray       # K
    history: list[dict]


def assign_clusters(profiles: np.ndarray, train: np.ndarray, k: int, seed: int):
    """K-means on training profiles; every class goes to its nearest centroid."""
    if k == 1:
        return np.zeros(len(profiles), dtype=int), profiles[train].mean(0, keepdims=True)
    fit = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(profiles[train])
    distances = ((profiles[:, None, :] - fit.cluster_centers_[None]) ** 2).sum(-1)
    return distances.argmin(1), fit.cluster_centers_


def shuffle_within_splits(assignment: np.ndarray, split: dict, seed: int) -> np.ndarray:
    """Random-cluster control: same cluster sizes per split, random members."""
    rng = np.random.default_rng(seed)
    shuffled = assignment.copy()
    for indices in split.values():
        indices = np.asarray(indices)
        shuffled[indices] = rng.permutation(assignment[indices])
    return shuffled


def fit_experts(h: np.ndarray, base_logits: np.ndarray, y: np.ndarray, assignment: np.ndarray,
                k: int, train: np.ndarray, val: np.ndarray, seed: int) -> ProfileExpertResult:
    """Train zero-initialized per-cluster logit corrections on training classes only."""
    torch.manual_seed(seed)
    h_t = torch.as_tensor(h, dtype=torch.float32)
    base = torch.as_tensor(base_logits, dtype=torch.float32)
    group = torch.as_tensor(assignment, dtype=torch.long)
    y_t = torch.as_tensor(y, dtype=torch.float32)
    tr, va = torch.as_tensor(train), torch.as_tensor(val)
    if torch.isnan(y_t[tr]).any() or torch.isnan(y_t[va]).any():
        raise ValueError("Training and validation labels must be known")
    pos_weight = (1 - y_t[tr]).sum() / y_t[tr].sum().clamp_min(1)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    weight = torch.zeros(k, h.shape[1], requires_grad=True)
    bias = torch.zeros(k, requires_grad=True)
    optimizer = torch.optim.Adam([weight, bias], lr=LEARNING_RATE)

    def logits():
        return base + (h_t * weight[group]).sum(1) + bias[group]

    with torch.no_grad():
        best_loss = float(criterion(base[va], y_t[va]))
    best = (0, weight.detach().clone(), bias.detach().clone())
    history = [dict(epoch=0, train_loss=float(criterion(base[tr], y_t[tr])), validation_loss=best_loss)]
    for epoch in range(1, EPOCHS + 1):
        optimizer.zero_grad()
        out = logits()
        loss = criterion(out[tr], y_t[tr]) + L2 * (weight.pow(2).sum() + bias.pow(2).sum())
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            out = logits()
            val_loss = float(criterion(out[va], y_t[va]))
        history.append(dict(epoch=epoch, train_loss=float(loss.detach()), validation_loss=val_loss))
        if val_loss < best_loss:
            best_loss, best = val_loss, (epoch, weight.detach().clone(), bias.detach().clone())
    epoch, w, b = best
    with torch.no_grad():
        final = (base + (h_t * w[group]).sum(1) + b[group]).numpy()
    return ProfileExpertResult(k, assignment, np.empty((0, 4)), final, epoch, best_loss,
                               w.numpy(), b.numpy(), history)


def profile_experts(profiles: np.ndarray, h: np.ndarray, base_logits: np.ndarray, y: np.ndarray,
                    split: dict, seed: int, clusters: int | str, control: str = "none") -> ProfileExpertResult:
    """Fit profile-cluster experts for one K, or pick K from ``CANDIDATE_K`` by validation loss.

    ``y`` may hold NaN for test classes; only training and validation labels are read.
    Ties in validation loss go to the smaller K.
    """
    train, val = np.asarray(split["train"]), np.asarray(split["validation"])
    candidates = CANDIDATE_K if clusters == "auto" else (int(clusters),)
    best = None
    for k in candidates:
        if k > len(train):
            continue
        assignment, centroids = assign_clusters(profiles, train, k, seed)
        if control == "random":
            assignment = shuffle_within_splits(assignment, split, seed)
        elif control != "none":
            raise ValueError(f"Unknown control {control!r}")
        result = fit_experts(h, base_logits, y, assignment, k, train, val, seed)
        result.centroids = centroids
        if best is None or result.validation_loss < best.validation_loss - 1e-12:
            best = result
    return best


# --- P3-v2: experts fitted on the validation classes --------------------------------------
#
# The frozen baseline fits its training classes almost perfectly, so experts
# trained there learn nothing that transfers (P3). Here each cluster k gets a
# two-parameter recalibration of the baseline logit, ``a_k * logit + b_k``,
# fitted on the **validation** classes, which the baseline never trained on.
# Stratified 5-fold cross-validation inside the validation classes gives
# out-of-fold losses to choose K (K = 0 is the plain baseline) and out-of-fold
# validation probabilities for the RF blend weight; the chosen K is then
# refitted on all validation classes and applied to the test classes.

VALIDATION_FOLDS = 5
RECALIBRATION_L2 = 0.1  # penalty on (a - 1, b); fixed before any run


def fit_recalibration(logits: np.ndarray, y: np.ndarray, groups: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-cluster (a, b) by class-balanced logistic loss plus an L2 pull towards (1, 0)."""
    z = torch.as_tensor(logits, dtype=torch.float64)
    t = torch.as_tensor(y, dtype=torch.float64)
    g = torch.as_tensor(groups, dtype=torch.long)
    pos_weight = (1 - t).sum() / t.sum().clamp_min(1)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    a = torch.ones(k, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(k, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([a, b], lr=1.0, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = criterion(a[g] * z + b[g], t) + RECALIBRATION_L2 * ((a - 1).pow(2).sum() + b.pow(2).sum())
        loss.backward()
        return loss

    optimizer.step(closure)
    return a.detach().numpy(), b.detach().numpy()


def balanced_loss(logits: np.ndarray, y: np.ndarray, pos_weight: float) -> float:
    z = torch.as_tensor(logits, dtype=torch.float64)
    t = torch.as_tensor(y, dtype=torch.float64)
    return float(torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, dtype=torch.float64))(z, t))


@dataclass
class RecalibrationResult:
    clusters: int                 # 0 = plain baseline kept
    assignment: np.ndarray
    centroids: np.ndarray
    logits: np.ndarray            # final logit of every class (validation rows: refitted in-sample)
    validation_oof_logits: np.ndarray  # out-of-fold logits of the validation rows
    scale: np.ndarray
    bias: np.ndarray
    oof_losses: dict


def profile_recalibration(profiles: np.ndarray, base_logits: np.ndarray, y: np.ndarray, split: dict,
                          seed: int, clusters: int | str, control: str = "none") -> RecalibrationResult:
    """Choose and fit per-cluster recalibrations on validation classes only.

    ``clusters='auto'`` compares K = 0 (plain baseline) and K = 1..6 by
    out-of-fold validation loss (ties go to the smaller K). A fixed K is used
    as given. Only training profiles and validation labels are read.
    """
    from sklearn.model_selection import StratifiedKFold

    train, val = np.asarray(split["train"]), np.asarray(split["validation"])
    y_val = np.asarray(y, dtype=float)[val]
    if np.isnan(y_val).any():
        raise ValueError("Validation labels must be known")
    pos_weight = float((1 - y_val).sum() / max(y_val.sum(), 1))
    folds = list(StratifiedKFold(VALIDATION_FOLDS, shuffle=True, random_state=seed).split(val, y_val))
    candidates = (0, *CANDIDATE_K) if clusters == "auto" else (int(clusters),)
    best, losses = None, {}
    for k in candidates:
        if k == 0:
            assignment, centroids = np.zeros(len(profiles), dtype=int), np.empty((0, 4))
        else:
            assignment, centroids = assign_clusters(profiles, train, k, seed)
            if control == "random":
                assignment = shuffle_within_splits(assignment, split, seed)
            elif control != "none":
                raise ValueError(f"Unknown control {control!r}")
        oof = base_logits[val].astype(np.float64).copy()
        if k > 0:
            for fit_rows, score_rows in folds:
                a, b = fit_recalibration(base_logits[val][fit_rows], y_val[fit_rows],
                                         assignment[val][fit_rows], k)
                g = assignment[val][score_rows]
                oof[score_rows] = a[g] * base_logits[val][score_rows] + b[g]
        loss = balanced_loss(oof, y_val, pos_weight)
        losses[k] = loss
        if best is None or loss < best[0] - 1e-12:
            best = (loss, k, assignment, centroids, oof)
    _, k, assignment, centroids, oof = best
    if k == 0:
        scale, bias, final = np.ones(1), np.zeros(1), base_logits.astype(np.float64)
    else:
        scale, bias = fit_recalibration(base_logits[val], y_val, assignment[val], k)
        final = scale[assignment] * base_logits + bias[assignment]
    return RecalibrationResult(k, assignment, centroids, final, oof, scale, bias, losses)
