# Online cluster-routed fusion: seed-43 results

**Follow-up:** the [five-seed evaluation](cluster_fusion_multiseed_results.md)
does not confirm this preliminary gain. Mean F1/MCC fall slightly relative to
baseline. The single-seed findings below are preserved as historical evidence.

**Finding:** cluster-routed fusion improves this matched single-seed result. It outperforms both the original four-view baseline and the uniform-routing control on macro F1 and MCC. Replication is still required.

All runs completed on the same six projects and 594 test classes. Extracted-input fingerprints, source-file split CSVs and recorded core package versions match. Training settings match; `require_all_projects` only changes eligibility enforcement. The uniform run uses the same expert architecture with effective routes fixed at 1/3.

## Equal-project macro metrics

| Metric | Baseline | Cluster routing | Uniform routing | Cluster - baseline |
| --- | ---: | ---: | ---: | ---: |
| f1 | 0.696518 | 0.709372 | 0.697992 | +0.012854 |
| mcc | 0.461133 | 0.483238 | 0.461072 | +0.022105 |
| balanced_accuracy | 0.728056 | 0.733166 | 0.726160 | +0.005110 |
| precision | 0.628776 | 0.631396 | 0.626567 | +0.002621 |
| recall | 0.798466 | 0.813017 | 0.794030 | +0.014551 |
| roc_auc | 0.852335 | 0.854467 | 0.854867 | +0.002132 |
| pr_auc | 0.796115 | 0.803589 | 0.800577 | +0.007474 |
| brier_score | 0.160398 | 0.156428 | 0.159492 | -0.003971 |

Macro F1 improves by **1.29 percentage points** against baseline and **1.14 points** against uniform routing. MCC improves by **0.0221** against baseline. Uniform routing changes F1 by only +0.00147 and MCC by -0.00006. This supports a role for routing beyond the added experts on this seed, without proving a general or purely causal clustering benefit. Cluster routing does not win every metric: uniform has slightly higher macro ROC AUC (0.854867 versus 0.854467). Brier score is better when lower.

## Per-project F1

| Project | Baseline | Cluster | Uniform | Cluster - baseline | Cluster - uniform |
| --- | ---: | ---: | ---: | ---: | ---: |
| ant-1.7 | 0.507463 | 0.521739 | 0.500000 | +0.014276 | +0.021739 |
| jedit-4.1 | 0.666667 | 0.666667 | 0.666667 | +0.000000 | +0.000000 |
| lucene-2.4 | 0.804348 | 0.817204 | 0.808511 | +0.012856 | +0.008694 |
| poi-3.0 | 0.844828 | 0.864000 | 0.847458 | +0.019172 | +0.016542 |
| synapse-1.2 | 0.588235 | 0.634146 | 0.619048 | +0.045911 | +0.015099 |
| xalan-2.6 | 0.767568 | 0.752475 | 0.746269 | -0.015092 | +0.006207 |

Cluster routing improves F1 in four projects, ties jEdit, and worsens Xalan relative to baseline. Against uniform routing it wins in five projects and ties jEdit. These are descriptive counts from one seed, not a significance test.

## What changed in the predictions

- **Synapse:** false positives fall from 19 to 11, while false negatives rise from 2 to 4. Precision improves from 0.4412 to 0.5417, and recall falls from 0.8824 to 0.7647. F1 rises from 0.5882 to 0.6341 and MCC from 0.3235 to 0.4167. Uniform routing also helps (F1 0.6190), so not all of this improvement can be credited to clustering.
- **POI:** true positives increase from 49 to 54 and false negatives decrease from 7 to 2, with false positives increasing from 11 to 15. Higher recall raises F1 from 0.8448 to 0.8640 despite lower precision. Uniform reaches only 0.8475.
- **Lucene:** one additional defective class is detected, with the same 14 false positives. F1 improves from 0.8043 to 0.8172. ROC/PR ranking metrics slightly decline relative to baseline, so this is not a uniform improvement in ranking.
- **Ant:** one extra true positive and one extra false positive raise F1 slightly; the total number of correct decisions is unchanged.
- **Xalan:** true positives increase from 71 to 76, but false positives increase from 32 to 44. Recall rises from 0.8659 to 0.9268, while precision falls from 0.6893 to 0.6333. F1 falls from 0.7676 to 0.7525 and MCC from 0.5320 to 0.4913. Uniform routing also worsens Xalan.
- **jEdit:** binary decisions remain identical, but cluster routing improves PR AUC from 0.7026 to 0.7291. Identical F1 does not mean identical probability ranking.

Validation selects both checkpoint and threshold independently for each method. POI and Xalan move toward higher recall; Synapse becomes more selective. Threshold/calibration changes contribute to F1 differences. The results do not establish that routing gains arise solely from better ranking.

## Did the routing actually operate?

| Project | Initial training silhouette | Selected training hard counts | Mean maximum membership | Mean absolute view-weight change from shared gate | Selected epoch |
| --- | ---: | --- | ---: | ---: | ---: |
| ant-1.7 | 0.233 | [146, 162, 138] | 0.577 | 1.50 percentage points | 6 |
| jedit-4.1 | 0.293 | [40, 67, 84] | 0.553 | 1.85 percentage points | 4 |
| lucene-2.4 | 0.261 | [68, 60, 73] | 0.589 | 2.16 percentage points | 11 |
| poi-3.0 | 0.335 | [68, 103, 95] | 0.650 | 1.44 percentage points | 2 |
| synapse-1.2 | 0.288 | [50, 69, 35] | 0.597 | 3.04 percentage points | 2 |
| xalan-2.6 | 0.300 | [203, 267, 57] | 0.669 | 2.74 percentage points | 1 |

All three clusters remain populated throughout training in all projects. Training mean maximum membership is approximately 0.55-0.67, compared with 0.333 for uniform routing. Similar average expert usage across a project does not mean each class receives uniform routing. The selected training entropy is 0.743-0.961 nats, below the uniform maximum ln(3)=1.099.

Silhouettes are **initial training-only diagnostics for the fixed K=3**, computed on zero-masked normalized descriptors. K=2 and K=4 were not tested; these numbers do not identify the best cluster count. They are not final-checkpoint silhouette values or defect-prediction metrics.

For example, in Synapse, expert 0 assigns about 39.2% average training attention to AST, while expert 1 assigns about 37.8% to NDG. Dominant-cluster member profiles also differ: cluster 0 averages 33.9% AST, whereas cluster 2 averages 40.4% NDG. This confirms different fusion behavior, not causal view importance or proof that these preferences are optimal.

## Limits and next experiment

This mechanism changes fusion directly and its attention effect is measurable; it did not remain an almost-zero NDG residual. The uniform control is valuable evidence against attributing the full gain merely to more parameters. However, one seed remains a substantial limitation, particularly because POI/Synapse select epoch 2 and Xalan selects epoch 1. Expert query matrices changed only about 0.7%-3.5% in relative norm from their seeded initialization across projects. Their early preferences therefore still reflect initialization as well as learning. These observations do not invalidate the run, but prevent claiming mature expert specialization or reliable generalization.

Keep this method as a promising candidate and retain the original baseline as the reference. Next, run **baseline, cluster routing and uniform routing on matched seeds 17, 29, 71 and 101**, keeping K=3, temperature=0.2, momentum=0.8 and all other settings fixed. Combine these with seed 43. Assess paired seed differences in macro F1/MCC, project consistency and Xalan false-positive behavior. Do not choose a new K, threshold rule, or project subset from the observed test scores.

No model training or algorithm changes were performed for this analysis. Saved metrics, predictions, routing artifacts and checkpoint parameter comparisons supplied the evidence.

Run folders under `outputs/promise/within_project/`:

- `six_project_clean_four_view_seed43`
- `six_project_cluster_fusion_seed43`
- `six_project_uniform_fusion_seed43`
