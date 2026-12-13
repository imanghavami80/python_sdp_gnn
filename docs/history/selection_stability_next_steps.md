# Selection stability evidence and next experiments

**Date:** 2026-11-01. This is an exploratory follow-up to the five-seed comparison, not a new prediction experiment. No model was trained and no alternative threshold was applied to test labels.

## Additional check on existing checkpoints

For each Synapse checkpoint, replay full-precision validation scores and resample validation source files 500 times with replacement, stratified by whether a source file contains a defect. Re-optimize F1 threshold in each resample with the existing closest-to-0.5 tie rule. Use bootstrap seed 20261101. Each validation set has 51 classes and 17 defects.

This estimates sensitivity conditional on an already selected checkpoint. It does not include training variability or undo the use of validation in checkpoint selection. The percentiles are not guaranteed generalization confidence intervals.

| Seed | Model | Original threshold | Bootstrap p10 | Median | p90 | p10-p90 positive counts on original validation |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 17 | baseline | 0.4914 | 0.4914 | 0.4914 | 0.6962 | 9.0-35.0 |
| 17 | cluster | 0.5000 | 0.5000 | 0.5000 | 0.6966 | 12.0-35.0 |
| 29 | baseline | 0.7374 | 0.5994 | 0.7374 | 0.7925 | 8.0-33.0 |
| 29 | cluster | 0.7346 | 0.2123 | 0.7346 | 0.7606 | 8.0-38.0 |
| 43 | baseline | 0.4689 | 0.4689 | 0.4698 | 0.5377 | 19.0-34.0 |
| 43 | cluster | 0.4596 | 0.4069 | 0.4596 | 0.4902 | 17.0-34.0 |
| 71 | baseline | 0.1551 | 0.1142 | 0.2461 | 0.4556 | 24.7-50.0 |
| 71 | cluster | 0.1230 | 0.1230 | 0.2911 | 0.5055 | 17.0-49.0 |
| 101 | baseline | 0.5000 | 0.2401 | 0.4794 | 0.5000 | 26.0-50.0 |
| 101 | cluster | 0.5189 | 0.2376 | 0.5189 | 0.5393 | 24.0-50.0 |

Synapse seed 29 has particularly wide clustered threshold sensitivity (p10=0.2123, p90=0.7606). Its bootstrap median remains 0.7346, exactly the existing threshold at the displayed precision. Therefore a simple median of bootstrap-optimal thresholds does not resolve the observed failure. Baseline selection is also unstable.

The archived losses also show checkpoint sensitivity: clustered epochs 2 and 5 have validation losses 0.961920 and 0.959971. A 0.001949 difference changes the chosen state. Alternative epoch states were not archived, so their predictions cannot be recovered from loss-history CSVs alone. This is evidence for a stabilization experiment, not proof that a different selected epoch would fix Synapse.

## Possible threshold-stability experiment, same router

This is a proposal only; the current pipeline still selects one checkpoint by validation loss and a threshold by validation F1. No further implementation is scheduled.

1. Keep K=3 and the current spherical K-means router. Apply the same threshold procedure to ordinary gated fusion and cluster fusion.
2. Estimate a threshold from grouped 3-fold out-of-fold predictions within the outer training partition. Within each fold, refit preprocessing and all supervised AST/CFG/NDG stages without the held-out source-file groups; checkpoint selection requires a separate internal validation portion. Do not reuse embeddings fitted using held-out fold labels.
3. Keep class weighting consistent and account for fold-specific score shifts. Threshold transfer from reduced-data fold models to the final model is not guaranteed.
4. Preserve the original outer test sets and compare both methods on the same predeclared seeds.

Cross-fitted scores provide more calibration observations at the cost of multiple full pipeline fits. This is not implemented and is not a guarantee of improved F1.

## Proposed experiment B: change only the clustering distribution

First alternative: a **regularized, missing-view-aware vMF mixture router** with K=3. Our view blocks lie on unit spheres after L2 normalization. The current router uses a shared temperature, no explicit mixture priors, and hard assignments for centroid updates despite soft fusion memberships. A vMF-based mixture could use soft EM responsibilities, mixture proportions and bounded/shrunk concentration parameters to represent clusters of different sizes and tightness. For multiple independently normalized views, use an appropriate product-of-directional-likelihoods model and marginalize unavailable views; do not call concatenated blocks a full vMF model without accounting for this geometry.

The router must still fit only training classes of each project, preserve source-file weights, and feed the same fusion experts. Numerical normalization constants, concentration estimation, sparse cluster support and identity matching during updates need explicit handling. Better geometric likelihood is not proof of better defect classification.

Second alternative: train-only dimensionality reduction followed by regularized diagonal/tied-covariance GMM. This permits non-spherical groups, but adds PCA/scaling/missing-view choices. Full covariance GMM over the 512-dimensional concatenated embedding is not the preferred starting point for a few hundred training classes.

HDBSCAN is a lower-priority router experiment because it may return noise points, while every class needs a fusion route. A global-expert fallback would be required. Its usefulness here remains empirical; earlier failures on other datasets do not rule it out.

Keep these model changes separate from selection stabilization and do not choose K from the observed test results. The vMF recommendation is based on geometric compatibility, not a measured performance advantage on this dataset.

## Sources

- [scikit-learn threshold tuning guide](https://scikit-learn.org/stable/modules/classification_threshold.html): distinction between score learning and decision threshold, and cross-validated threshold tuning.
- [StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html): keep source-file groups together during folds.
- [Lipton et al., 2014](https://arxiv.org/abs/1402.1892): F1 thresholding depends on the score/batch distribution; a universal 0.5 rule is not justified.
- [Banerjee et al., JMLR 2005](https://www.jmlr.org/papers/v6/banerjee05a.html): vMF mixture clustering on the unit hypersphere, concentration parameters, and the relation to spherical K-means.
- [Gaussian mixture documentation](https://scikit-learn.org/stable/modules/mixture.html): covariance options and regularization.
- [HDBSCAN documentation](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.HDBSCAN.html): noise assignments and out-of-sample routing considerations.

[Machine-readable validation bootstrap results](selection_stability_synapse_validation.json)
