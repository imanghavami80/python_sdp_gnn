# Online cluster-routed fusion: five-seed evaluation

**Date:** 2026-11-01. **Conclusion:** the seed-43 gain does not replicate as a reliable overall improvement. Across five paired seeds, mean macro F1 and MCC are slightly below baseline; F1 variability is higher. Keep the original four-view baseline as the reference.

## Comparison checks

- Seeds: 17, 29, 43, 71, 101. All ten baseline/cluster runs completed on all six projects.
- Every within-seed pair has identical extracted-input fingerprints, source-file split CSVs, core package versions and test class identities/labels. The only effective modeling change is cluster fusion. K=3, temperature=0.2 and momentum=0.8 are fixed.
- The seed-43 baseline predates the new fusion flags, whose absence means ordinary fusion. The other baseline runs explicitly use `--fusion gated`.
- Each seed first averages its six project scores equally; the headline below averages those five macro values equally. No pooled headline score is used.
- Test size is 592-599 classes depending on the grouped split. It matches exactly between methods within each seed. These overlapping splits are not five independent datasets.

## Mean macro results across seeds

| Metric | Baseline mean | Cluster mean | Paired mean change |
| --- | ---: | ---: | ---: |
| f1 | 0.677937 | 0.672090 | -0.005847 |
| mcc | 0.435422 | 0.432962 | -0.002461 |
| balanced_accuracy | 0.717001 | 0.716498 | -0.000503 |
| precision | 0.643882 | 0.635342 | -0.008540 |
| recall | 0.770820 | 0.767217 | -0.003603 |
| pr_auc | 0.770126 | 0.771935 | +0.001809 |
| roc_auc | 0.822209 | 0.823293 | +0.001084 |
| brier_score | 0.182663 | 0.176188 | -0.006475 |

F1 falls by **0.58 percentage points** on average; MCC falls by 0.00246. F1 wins in 3/5 seeds, while MCC wins in only 2/5. The larger losses outweigh the smaller gains. Sample SD of macro F1 across seeds rises from **0.02553 to 0.03551**, indicating greater variability for this collection of splits/initializations.

ROC/PR AUC improve slightly on average. Mean Brier score decreases from 0.18266 to 0.17619 and improves in every seed. This is better mean squared probability error, not proof of complete calibration or better defect classification. Ranking/probability metrics and thresholded decisions need separate interpretation.

## Per-seed macro comparison

| Seed | Baseline F1 | Cluster F1 | F1 change, percentage points | Baseline MCC | Cluster MCC |
| --- | ---: | ---: | ---: | ---: | ---: |
| 17 | 0.712342 | 0.703420 | -0.89 | 0.493391 | 0.479255 |
| 29 | 0.662265 | 0.622928 | -3.93 | 0.420976 | 0.401396 |
| 43 | 0.696518 | 0.709372 | +1.29 | 0.461133 | 0.483238 |
| 71 | 0.651024 | 0.656594 | +0.56 | 0.391162 | 0.406813 |
| 101 | 0.667539 | 0.668138 | +0.06 | 0.410449 | 0.394105 |

The positive seed-43 interpretation was preliminary. Seeds 71 and 101 also improve F1, but seed 101 worsens MCC. Seed 17 declines, and seed 29 has a large F1 loss. These results do not support reporting only the successful seed.

## Per-project averages across the five seeds

| Project | Baseline F1 | Cluster F1 | F1 change | Baseline MCC | Cluster MCC | F1 wins/ties/losses |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| ant-1.7 | 0.505736 | 0.508663 | +0.002926 | 0.353061 | 0.355301 | 3/0/2 |
| jedit-4.1 | 0.677342 | 0.667902 | -0.009440 | 0.573234 | 0.544357 | 1/2/2 |
| lucene-2.4 | 0.757375 | 0.759032 | +0.001657 | 0.317241 | 0.326267 | 3/0/2 |
| poi-3.0 | 0.796469 | 0.812532 | +0.016063 | 0.526183 | 0.559383 | 4/0/1 |
| synapse-1.2 | 0.570862 | 0.532687 | -0.038175 | 0.297148 | 0.286082 | 2/2/1 |
| xalan-2.6 | 0.759840 | 0.751727 | -0.008114 | 0.545667 | 0.526379 | 2/0/3 |

- **POI is the strongest positive case:** mean F1 +0.01606, MCC +0.03320, F1 improves in 4/5 seeds.
- Ant and Lucene have small average F1 gains. jEdit and Xalan have lower mean F1 and MCC.
- Synapse is mostly stable or improved but suffers one severe loss in seed 29. Its five-seed average consequently declines.
- Across 30 project/seed pairs, F1 has 15 wins, 4 ties and 11 losses. MCC has 12 wins, 4 ties and 14 losses. These are descriptive counts, not independent observations for a significance claim.

## Why Synapse seed 29 matters

| Synapse, seed 29 | Baseline | Cluster |
| --- | ---: | ---: |
| Selected epoch | 2 | 5 |
| Decision threshold | 0.73736 | 0.73462 |
| Test true positives / 17 defects | 10 | 4 |
| Test false negatives | 7 | 13 |
| Test false positives | 7 | 3 |
| Test F1 | 0.58824 | 0.33333 |
| Test recall | 0.58824 | 0.23529 |
| Test ROC AUC | 0.79585 | 0.82180 |
| Test PR AUC | 0.65907 | 0.67020 |
| Test Brier score | 0.23899 | 0.16293 |

The clustered model ranks classes somewhat better and reduces probability error, yet the selected threshold/checkpoint produces too few positive decisions on test. The numerical threshold is almost unchanged while the score distribution changes: median test score moves from about 0.686 to 0.449. Keeping similar numerical thresholds does not mean keeping similar decision behavior.

The clustered checkpoint also looks better on validation: F1 0.61538 versus baseline 0.58824. These values were checked by replaying the saved checkpoints at full precision. CSV rounding can change the classification of a boundary validation score. Cluster validation predicts 9 positives, 8 correct; test predicts 7 positives, only 4 correct. This is evidence of a validation-to-test generalization gap, not proof that threshold selection is the sole cause.

The clustered run selects epoch 5 with validation loss 0.959971; its epoch-2 loss is 0.961920. This small difference changes the selected checkpoint. The observations point toward sensitivity to checkpoint/threshold selection and score shifts; they do not establish incorrect labels or a new data-quality defect.

The other five projects in seed 29 average a small positive F1 difference (+0.00378); Synapse drives that seed negative. This is a sensitivity observation only. Synapse must remain in the official aggregate because this failure is part of the method's reliability.

## What happened to clustering and expert use

- All three hard clusters remain active in every logged epoch of all 30 clustered project runs. No empty-cluster collapse was observed.
- Mean maximum training membership across project runs ranges from 0.553 to 0.751, above the uniform value of 0.333.
- Mean absolute attention change relative to the same fitted model's shared gate ranges from 1.06 to 3.04 percentage points. The fusion intervention is active.
- Initial training silhouette ranges from 0.187 to 0.341. All scores concern the fixed K=3 initializer, not final clusters or a comparison of K=2/3/4.
- 12/30 selected checkpoints are at epoch 1 or 2. Brief full-graph optimization leaves expert behavior sensitive to the seeded initialization as well as learning. This alone does not prove undertraining.
- Uniform routing was evaluated only on seed 43. There is no five-seed evidence about its performance or the independent contribution of routing beyond the experts.

## Interpretation and next decision

This configuration has no demonstrated overall F1/MCC improvement. It can help some project structures, especially POI, but has small average ranking gains and occasionally harmful decisions. The Synapse example suggests that score shifts and validation selection deserve attention before another clustering algorithm is substituted. Structural cluster separation is not enough to guarantee a better defect boundary.

Keep these results as a completed negative/mixed experiment and retain the baseline. A defensible next diagnostic is to inspect training-only grouped OOF score distributions, checkpoint sensitivity and validation threshold stability for **both** methods, using the same predeclared procedure. A subsequent change to checkpoint/threshold selection must be evaluated as a new matched baseline-versus-cluster experiment; do not tune thresholds on test scores, remove Synapse, or choose K from this test comparison.

If the original method is revisited, any stabilization should be small and predeclared, such as shrinking specialized fusion toward shared attention. Its value remains a hypothesis and has not been implemented or tested here. A general claim of clustering novelty or superiority is not supported by this five-seed result.

No training, fitting of new models, or algorithm changes were performed for this analysis. Only saved outputs and limited checkpoint replay were used.

## Supporting files

- [Per-seed macro metrics](cluster_fusion_multiseed_seed_metrics.csv)
- [All 30 matched project pairs](cluster_fusion_multiseed_project_pairs.csv)
- [Machine-readable summary](cluster_fusion_multiseed_summary.json)
- [Earlier seed-43-only analysis](cluster_fusion_seed43_results.md)
