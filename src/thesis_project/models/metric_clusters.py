"""Clustering of classes by their scaled PROMISE metrics (training classes only).

Two uses, both fitted on training rows only:

* :class:`LocalClusterHeads` adds one zero-initialized linear correction per
  metric cluster to the classifier logit ("local models", softly weighted).
* :func:`cluster_defect_rate_feature` turns cluster membership into one extra
  metric: the smoothed training defect rate of the class's clusters. Training
  rows receive out-of-fold values so their own label never enters their feature.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
from torch import Tensor, nn


def fit_metric_clusters(x_train: np.ndarray, weights: np.ndarray, clusters: int, seed: int):
    """K-means++ (20 restarts) on training rows; returns centroids and temperature.

    The temperature is the weighted mean squared distance of training rows to
    their nearest centroid, so soft memberships are scale-free.
    """
    x_train = np.asarray(x_train, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if x_train.ndim != 2 or len(x_train) != len(weights) or len(x_train) < clusters:
        raise ValueError('Aligned training rows and at least one row per cluster are required')
    if not np.isfinite(x_train).all() or not (weights > 0).all():
        raise ValueError('Finite metrics and positive weights are required')
    if len(np.unique(x_train, axis=0)) < clusters:
        raise ValueError('Fewer distinct training rows than metric clusters')
    fit = KMeans(n_clusters=clusters, init='k-means++', n_init=20,
                 random_state=int(seed)).fit(x_train, sample_weight=weights)
    distances = ((x_train[:, None, :] - fit.cluster_centers_[None]) ** 2).sum(-1)
    temperature = float(np.average(distances.min(1), weights=weights))
    return fit.cluster_centers_, max(temperature, 1e-6)


def soft_memberships(x: Tensor, centroids: Tensor, temperature: float | Tensor) -> Tensor:
    distances = ((x[:, None, :] - centroids[None]) ** 2).sum(-1)
    return torch.softmax(-distances / temperature, dim=1)


def file_weights(source_paths, indices) -> np.ndarray:
    """Every source file has equal total weight (as in the fusion router)."""
    paths = [str(Path(source_paths[int(i)]).resolve()) for i in indices]
    _, inverse, counts = np.unique(paths, return_inverse=True, return_counts=True)
    return 1 / counts[inverse]


class LocalClusterHeads(nn.Module):
    """Membership-weighted, cluster-specific linear corrections to the logit.

    Corrections start at zero, so an untrained model equals the global one.
    """

    def __init__(self, metrics_dim: int, embedding_dim: int, clusters: int) -> None:
        super().__init__()
        self.clusters = clusters
        self.register_buffer('centroids', torch.zeros(clusters, metrics_dim))
        self.register_buffer('temperature', torch.tensor(1.0))
        self.register_buffer('initialized', torch.tensor(False))
        self.weight = nn.Parameter(torch.zeros(clusters, embedding_dim))
        self.bias = nn.Parameter(torch.zeros(clusters))
        self.fit_metadata = None

    @torch.no_grad()
    def initialize(self, metrics_x: Tensor, train: Tensor, weights: np.ndarray, seed: int) -> dict:
        centroids, temperature = fit_metric_clusters(
            metrics_x[train].cpu().numpy(), weights, self.clusters, seed)
        self.centroids.copy_(torch.as_tensor(centroids, dtype=self.centroids.dtype))
        self.temperature.fill_(temperature)
        self.initialized.fill_(True)
        q = self.memberships(metrics_x[train]).cpu().numpy()
        self.fit_metadata = dict(
            method='local_cluster_heads', clusters=self.clusters, initializer='k-means++ n_init=20',
            features='training-scaled PROMISE metrics', temperature=temperature,
            training_hard_counts=np.bincount(q.argmax(1), minlength=self.clusters).tolist(),
            training_soft_mass=q.mean(0).tolist(), fitting_scope='training classes of this project only',
            seed=int(seed))
        return self.fit_metadata

    def memberships(self, metrics_x: Tensor) -> Tensor:
        if not bool(self.initialized):
            raise ValueError('Local cluster heads must be fitted on training classes first')
        return soft_memberships(metrics_x, self.centroids, self.temperature)

    def forward(self, embeddings: Tensor, metrics_x: Tensor) -> Tensor:
        q = self.memberships(metrics_x)
        local = embeddings @ self.weight.T + self.bias
        return (q * local).sum(1)


def cluster_defect_rate_feature(metrics_x: np.ndarray, labels: np.ndarray, train: np.ndarray,
                                source_paths, clusters: int, seed: int,
                                smoothing: float = 10.0, folds: int = 5,
                                standardize: bool = True):
    """One standardized feature per class: logit of its clusters' defect rate.

    Clusters are fitted once on training metrics (no labels). Cluster defect
    rates use soft counts with an m-estimate toward the overall training rate.
    Validation/test rows use rates from all training rows; each training row
    uses rates computed without its own source-file fold.
    """
    metrics_x = np.asarray(metrics_x, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    train = np.asarray(train, dtype=np.int64)
    if not np.isfinite(labels[train]).all():
        raise ValueError('Training labels must be finite')
    weights = file_weights(source_paths, train)
    centroids, temperature = fit_metric_clusters(metrics_x[train], weights, clusters, seed)
    q = soft_memberships(torch.as_tensor(metrics_x), torch.as_tensor(centroids), temperature).numpy()

    def rate_logits(rows):
        prior = labels[rows].mean()
        counts = q[rows].sum(0)
        positives = (q[rows] * labels[rows, None]).sum(0)
        rates = (positives + smoothing * prior) / (counts + smoothing)
        rates = np.clip(rates, 1e-3, 1 - 1e-3)
        return np.log(rates / (1 - rates))

    feature = q @ rate_logits(train)
    groups = np.array([str(Path(source_paths[int(i)]).resolve()) for i in train])
    unique = np.unique(groups)
    order = np.random.default_rng(seed).permutation(len(unique))
    fold_of_group = {unique[g]: k % folds for k, g in enumerate(order)}
    fold = np.array([fold_of_group[g] for g in groups])
    for k in range(min(folds, len(unique))):
        held = train[fold == k]
        feature[held] = q[held] @ rate_logits(train[fold != k])
    if standardize:
        mean, std = feature[train].mean(), feature[train].std()
        feature = (feature - mean) / (std if std > 1e-6 else 1.0)
    metadata = dict(method='cluster_defect_rate_feature', clusters=clusters, smoothing=smoothing,
                    folds=folds, temperature=temperature, initializer='k-means++ n_init=20',
                    training_rates=(1 / (1 + np.exp(-rate_logits(train)))).tolist(),
                    training_hard_counts=np.bincount(q[train].argmax(1), minlength=clusters).tolist(),
                    fitting_scope='training classes of this project only; out-of-fold for training rows',
                    seed=int(seed))
    return feature, metadata
