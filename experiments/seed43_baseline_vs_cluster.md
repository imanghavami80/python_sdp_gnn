# Seed 43: baseline versus cluster fusion

## Outcome

On the current six-project collection, cluster fusion improves equal-project macro
F1 from **0.671629 to 0.696273** (+0.024644, or 2.464 percentage points) and MCC
from **0.423847 to 0.466185** (+0.042338). F1 and MCC improve in five projects;
Velocity declines slightly. This is one matched seed, not a robustness claim.

## Runs and comparison integrity

- Completed on 2026-11-01; CPU, deterministic algorithms enabled.
- Dataset: Ant 1.7, Camel 1.2, Lucene 2.4, POI 3.0, Synapse 1.2, Velocity 1.6.
- Four views in both models: AST, CFG, NDG and Metrics.
- All six projects completed; no skips. Both runs evaluate the same 522 test classes.
- Split files are byte-identical for all projects. All 26,891 recorded input hashes
  match, and recorded source hashes match. Both runs have the same training settings.
- Stage seeds: split/AST 43, CFG 1043, NDG 2043.
- Baseline: gated view attention. Cluster: three online spherical clusters routing
  three attention experts, temperature 0.2, centroid momentum 0.8.
- Source-file-grouped approximately 60/20/20 holdout; training-only scaling and
  direct centroid fitting. The NDG is transductive: held-out features/edges are visible,
  held-out test labels are not used in loss, checkpoint or threshold selection.
- Checkpoints minimize validation loss; thresholds maximize validation F1. No refit.

## Macro test metrics

Each project contributes equally. F1/Precision/Recall refer to defective label 1.
PR AUC is average precision. Values are not pooled across test classes.

| Metric | Baseline | Cluster | Cluster minus baseline |
| --- | ---: | ---: | ---: |
| accuracy | 0.718335 | 0.745656 | +0.027322 |
| balanced_accuracy | 0.709879 | 0.727458 | +0.017579 |
| precision | 0.598856 | 0.614257 | +0.015400 |
| recall | 0.786182 | 0.809951 | +0.023768 |
| f1 | 0.671629 | 0.696273 | +0.024644 |
| mcc | 0.423847 | 0.466185 | +0.042338 |
| g_mean | 0.692240 | 0.711668 | +0.019428 |
| roc_auc | 0.804958 | 0.813166 | +0.008208 |
| pr_auc | 0.723520 | 0.731468 | +0.007948 |
| brier_score | 0.186603 | 0.182831 | -0.003772 |

Higher is better except Brier score. F1 improves by 3.67% relative and MCC by
9.99% relative. Ranking gains are smaller than decision-metric gains. Reported
summary SDs describe variation across projects, not uncertainty across seeds.

## Per-project test performance

| Project | Test classes | Baseline F1 | Cluster F1 | F1 change | Baseline MCC | Cluster MCC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ant-1.7 | 149 | 0.507463 | 0.521739 | +0.014276 | 0.364714 | 0.378594 |
| camel-1.2 | 118 | 0.553191 | 0.626263 | +0.073071 | 0.263585 | 0.373556 |
| lucene-2.4 | 70 | 0.804348 | 0.817204 | +0.012856 | 0.464887 | 0.500501 |
| poi-3.0 | 88 | 0.844828 | 0.864000 | +0.019172 | 0.548673 | 0.579352 |
| synapse-1.2 | 51 | 0.588235 | 0.634146 | +0.045911 | 0.323529 | 0.416667 |
| velocity-1.6 | 46 | 0.731707 | 0.714286 | -0.017422 | 0.577694 | 0.548439 |

### What changed in the decisions?

- **Camel:** true positives increase 26 -> 31 while false positives stay at 25.
  PR AUC also rises 0.4602 -> 0.5110. This is the clearest project-level gain.
- **Synapse:** false positives fall 19 -> 11, while true positives fall 15 -> 13.
  Fewer false alarms outweigh the two extra missed defects in F1/MCC.
- **POI:** true positives increase 49 -> 54, with false positives 11 -> 15.
  F1/MCC improve, but balanced accuracy falls 0.7656 -> 0.7478: a recall/specificity tradeoff.
- **Ant:** one additional true positive, and one additional false positive.
- **Lucene:** one additional true positive, with unchanged false positives.
- **Velocity:** true positives remain 15 and false positives increase 10 -> 11.
  Its small F1 loss comes from one additional false alarm.

## Cluster behavior

| Project | Selected training hard-cluster counts | Initial training cosine Silhouette | Mean training routing entropy at selected epoch |
| --- | --- | ---: | ---: |
| ant-1.7 | 146 / 162 / 138 | 0.232772 | 0.912828 |
| camel-1.2 | 94 / 105 / 155 | 0.247293 | 0.834836 |
| lucene-2.4 | 68 / 60 / 73 | 0.260701 | 0.898589 |
| poi-3.0 | 68 / 103 / 95 | 0.334614 | 0.833099 |
| synapse-1.2 | 50 / 69 / 35 | 0.287759 | 0.912848 |
| velocity-1.6 | 40 / 55 / 41 | 0.312303 | 0.887426 |

All three clusters are active in every selected project model. The initial
Silhouette values indicate positive but incomplete separation in the chosen
embedding space. They are measured before NDG/fusion training, on training-only
zero-masked concatenated descriptors, not on the final exact masked routing metric.
Only K=3 was run; these scores do not establish the best cluster count.

Routing is soft. Maximum entropy for three equal routes is ln(3) = 1.0986;
observed averages of 0.8331–0.9128 show overlapping routing, not hard partitions.
No collapse into one cluster is evident. Higher Silhouette does not guarantee
better prediction: Velocity separates more than Camel initially but benefits less.

### Example: Camel view weights

Mean final view weights of the test classes assigned to each dominant cluster:

| Local cluster | Classes | NDG | Metrics | AST | CFG |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 35 | 0.4925 | 0.2468 | 0.2293 | 0.0314 |
| 1 | 31 | 0.3873 | 0.3439 | 0.2077 | 0.0611 |
| 2 | 52 | 0.3507 | 0.2941 | 0.2738 | 0.0814 |

Different groups receive different view mixtures, consistent with the method's
hypothesis. These are descriptive averages: shared input-dependent attention
also contributes, and the weights are not causal importance estimates. The
experts change attention from the same model's shared gate by mean absolute
amounts of approximately 0.014–0.030 across projects.

## Threshold sensitivity

Using the saved selected-checkpoint test probabilities and a fixed threshold of
0.5 gives these equal-project macro F1 values:

| Threshold rule | Baseline | Cluster | Difference |
| --- | ---: | ---: | ---: |
| Validation-selected (primary result) | 0.671629 | 0.696273 | +0.024644 |
| Fixed 0.5 (diagnostic) | 0.687028 | 0.703413 | +0.016384 |

The advantage remains at 0.5, but shrinks. It is not entirely explained by the
validation-selected threshold. This is a descriptive sensitivity check, not a
replacement selection rule chosen from test results.

## Interpretation and limits

The complete cluster-fusion model improves the current seed-43 comparison.
Camel supports a genuine ranking and detection improvement; several other gains
are small or reflect threshold-dependent recall/false-alarm tradeoffs. Geometry
alone does not explain which projects benefit.

One seed and six projects do not establish a statistically reliable or general
improvement. The comparison also adds fusion experts alongside clustering, so
it cannot isolate the contribution of geometry-based routing. No uniform-router
control is included in this report. Better coverage improves traceability but
does not independently verify PROMISE label correctness.

The next evidence needed is matched baseline/cluster runs on predeclared further
seeds with unchanged settings, retaining every project and reporting all seeds.
Keep K=3 for that check; do not select K, projects or seeds using test scores.

## Reproduction and source artifacts

The current CLI commands are in the [evaluation guide](../docs/training/evaluate_ndg_within_project.md#commands).
The original run manifests retain the exact arguments/code fingerprints used at
execution time; subsequent documentation/API cleanup does not rewrite those records.
All twelve saved project checkpoints were replayed under the cleaned implementation
with current-field/input selection; maximum probability difference was below 3e-8.
See the evaluation guide for the schema adaptation.

- Baseline: `outputs/promise/within_project/baseline_seed43/`.
- Cluster: `outputs/promise/within_project/cluster_seed43/`.
- Metrics: `within_project_summary.json` and `project_metrics.csv` in each run.
- Decisions: each project's `test_node_predictions.csv`.
- Geometry/weights: `fusion_summary.json`, `fusion_profiles.csv`,
  `fusion_assignments.csv` and `fusion_routing.npz` in the cluster project folders.
- Integrity: `run_manifest.json` and per-project `split.csv`.

Observed end-to-end wall time: baseline 194.65 seconds; cluster 219.13 seconds.
These are individual measurements, not a controlled runtime benchmark.

This report stores the key measurements in Git; generated checkpoints and output
folders are local artifacts and must be preserved separately for exact replay.

## Fixed-seed follow-up audit

The [Persian follow-up report](../docs/reports/clustering_seed43_fa.md) adds a
seed-43 uniform-expert control (macro F1 0.690983, MCC 0.455880), recomputed
project-paired statistics and training-history diagnostics. The original
cluster router remains slightly ahead on F1/MCC, while the uniform control is
slightly ahead on ranking metrics. Final-stage retraining with the current code
exactly reproduced all twelve original selected states, epochs and thresholds.
The original experiment above is retained as a dated record.
