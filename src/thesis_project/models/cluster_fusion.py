"""Training-only online spherical clustering routes compact fusion experts."""
from __future__ import annotations

import math

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from torch import Tensor, nn
from torch.nn import functional as F


class ClusterFusionRouter(nn.Module):
    """Mix cluster-specific attention distributions over four view slots.

    Centroids are buffers, updated from training embeddings by online spherical
    K-means. Routing inputs are detached; the defect objective learns fusion
    experts and encoders without forcing embeddings into compact clusters.
    Every expert shares the base attention and fusion projection.
    """

    def __init__(self, dimension, clusters=3, temperature=.2, momentum=.8, routing="cluster",
                 expert_init="random", routing_input="dropout"):
        super().__init__()
        self.clusters = clusters
        self.temperature = temperature
        self.momentum = momentum
        self.routing = routing
        self.expert_init = expert_init
        # "clean": during training, memberships come from dropout-free views
        # that the training loop places in ``routing_views`` before each step.
        self.routing_input = routing_input
        self.routing_views = None
        self.register_buffer("centroids", torch.zeros(clusters, 4, dimension))
        self.register_buffer("centroid_mask", torch.zeros(clusters, 4, dtype=torch.bool))
        self.register_buffer("initialized", torch.tensor(False))
        self.queries = nn.Parameter(torch.empty(clusters, 4, dimension))
        self.bias = nn.Parameter(torch.zeros(clusters, 4))
        # "random" (original): experts differ from the first optimization step.
        # "zero": every expert equals the shared gate at initialization, so the
        # model starts identical to the baseline and differences must be learned.
        if expert_init == "zero":
            nn.init.zeros_(self.queries)
        else:
            nn.init.normal_(self.queries, std=.15)

    @staticmethod
    def normalized(projected: Tensor, mask: Tensor):
        if projected.ndim != 3 or mask.shape != projected.shape[:2] or projected.size(1) != 4:
            raise ValueError("Expected aligned [nodes, 4, width] embeddings and view masks")
        if not mask[:, :2].all() or not torch.isfinite(projected[mask]).all():
            raise ValueError("Finite NDG and Metrics views are required for every class")
        # Zero masked entries before normalization: even NaNs in unavailable
        # views must not alter distances or predictions.
        visible = projected.masked_fill(~mask.bool().unsqueeze(-1), 0)
        return F.normalize(visible.detach(), dim=-1, eps=1e-8)

    def memberships(self, normalized, mask):
        if not bool(self.initialized):
            raise ValueError("Cluster fusion must be initialized from training classes before prediction")
        shared = mask[:, None, :].bool() & self.centroid_mask[None, :, :]
        similarity = torch.einsum("nvd,kvd->nkv", normalized, self.centroids)
        similarity = (similarity * shared).sum(-1) / shared.sum(-1).clamp_min(1)
        if not shared.any(-1).all():
            raise ValueError("A routing centroid has no observed view in common with a class")
        return torch.softmax((similarity - 1) / self.temperature, dim=1)

    @staticmethod
    def cluster_means(normalized, mask, assignment, weights, clusters):
        weighted = F.one_hot(assignment, clusters).to(normalized.dtype) * weights[:, None]
        counts = torch.einsum("nk,nv->kv", weighted, mask.to(normalized.dtype))
        sums = torch.einsum("nk,nvd->kvd", weighted, normalized)
        means = sums / counts.clamp_min(1e-8).unsqueeze(-1)
        return F.normalize(means, dim=-1, eps=1e-8), counts > 1e-8

    @torch.no_grad()
    def initialize(self, projected, mask, weights, seed):
        """Arguments must contain only this project's training rows."""
        normalized = self.normalized(projected, mask)
        if (weights.shape != (len(projected),) or not torch.isfinite(weights).all()
                or (weights <= 0).any() or len(projected) < self.clusters):
            raise ValueError("Positive aligned training weights and enough classes are required")
        matrix = normalized.flatten(1).cpu().numpy().astype(np.float64)
        # Equalize total norm when the number of observed views differs.
        matrix /= np.sqrt(mask.sum(1).cpu().numpy())[:, None]
        if len(np.unique(matrix, axis=0)) < self.clusters:
            raise ValueError("Fewer distinct training embeddings than requested fusion clusters")
        fit = KMeans(n_clusters=self.clusters, init="k-means++", n_init=20,
                     random_state=int(seed)).fit(matrix, sample_weight=weights.cpu().numpy())
        assignment = torch.as_tensor(fit.labels_, device=projected.device, dtype=torch.long)
        means, observed = self.cluster_means(normalized, mask, assignment, weights, self.clusters)
        self.centroids.copy_(means)
        self.centroid_mask.copy_(observed)
        self.initialized.fill_(True)
        # Refine the initializer with exactly the masked spherical geometry
        # used for routing, rather than imputed-view Euclidean distances.
        for _ in range(10):
            updated = self.memberships(normalized, mask).argmax(1)
            if torch.equal(updated, assignment):
                break
            means, observed = self.cluster_means(normalized, mask, updated, weights, self.clusters)
            self.centroids.copy_(torch.where(observed.unsqueeze(-1), means, self.centroids))
            self.centroid_mask.logical_or_(observed)
            assignment = updated
        labels = self.memberships(normalized, mask).argmax(1).cpu().numpy()
        silhouette = (float(silhouette_score(matrix, labels, metric="cosine"))
                      if 1 < len(np.unique(labels)) < len(matrix) else None)
        return dict(method="online_masked_spherical_kmeans", initializer="k-means++ n_init=20",
                    clusters=self.clusters, temperature=self.temperature, momentum=self.momentum,
                    training_classes=len(projected), training_weight_sum=float(weights.sum()),
                    initial_cluster_counts=np.bincount(labels, minlength=self.clusters).tolist(),
                    initial_cosine_silhouette=silhouette,
                    silhouette_scope="zero-masked, block-normalized training descriptors; diagnostic only",
                    fitting_scope="training classes of this project only", seed=int(seed))

    @torch.no_grad()
    def update_centroids(self, projected, mask, weights):
        normalized = self.normalized(projected, mask)
        assignment = self.memberships(normalized, mask).argmax(1)
        means, observed = self.cluster_means(normalized, mask, assignment, weights, self.clusters)
        blended = F.normalize(self.momentum * self.centroids + (1 - self.momentum) * means,
                              dim=-1, eps=1e-8)
        self.centroids.copy_(torch.where(observed.unsqueeze(-1), blended, self.centroids))
        self.centroid_mask.logical_or_(observed)

    def forward(self, projected, mask, base_logits):
        source = projected
        if self.training and self.routing_input == "clean":
            if self.routing_views is None or self.routing_views.shape != projected.shape:
                raise ValueError("Clean routing needs dropout-free views for this forward pass")
            source = self.routing_views
        membership = self.memberships(self.normalized(source, mask), mask)
        routes = (torch.full_like(membership, 1 / self.clusters)
                  if self.routing == "uniform" else membership)
        visible = projected.masked_fill(~mask.bool().unsqueeze(-1), 0)
        tokens = F.layer_norm(visible, (projected.size(-1),))
        specialized = torch.einsum("nvd,kvd->nkv", tokens, self.queries) / math.sqrt(projected.size(-1))
        expert_logits = base_logits[:, None, :] + specialized + self.bias[None, :, :]
        expert_logits = expert_logits.masked_fill(~mask[:, None, :].bool(), torch.finfo(projected.dtype).min)
        expert_weights = torch.softmax(expert_logits, dim=-1)
        final_weights = torch.einsum("nk,nkv->nv", routes, expert_weights)
        return final_weights, dict(cluster_membership=membership, fusion_routes=routes,
                                   expert_view_weights=expert_weights)
