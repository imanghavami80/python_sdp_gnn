# Step 4: five-member NDG/fusion ensemble

Seeds: 17, 29, 71, 101, 2027. Projects: ant-1.7, camel-1.2, lucene-2.4, poi-3.0, synapse-1.2, velocity-1.6.
Each seed's score is the equal-project macro mean; the table averages seeds equally.

| Metric | step3_baseline mean (SD) | step3_cluster mean (SD) | step4_baseline mean (SD) | step4_cluster mean (SD) |
| --- | ---: | ---: | ---: | ---: |
| f1 | 0.6679 (0.0114) | 0.6722 (0.0180) | 0.6700 (0.0113) | 0.6689 (0.0089) |
| mcc | 0.4251 (0.0157) | 0.4314 (0.0202) | 0.4278 (0.0119) | 0.4265 (0.0071) |
| pr_auc | 0.7232 (0.0163) | 0.7224 (0.0174) | 0.7375 (0.0091) | 0.7372 (0.0075) |
| roc_auc | 0.7913 (0.0103) | 0.7907 (0.0103) | 0.8018 (0.0048) | 0.8015 (0.0058) |
| balanced_accuracy | 0.7221 (0.0082) | 0.7257 (0.0112) | 0.7246 (0.0051) | 0.7238 (0.0032) |
| precision | 0.6287 (0.0214) | 0.6313 (0.0189) | 0.6355 (0.0130) | 0.6356 (0.0087) |
| recall | 0.7483 (0.0427) | 0.7530 (0.0500) | 0.7403 (0.0214) | 0.7364 (0.0226) |
| brier_score | 0.1945 (0.0032) | 0.1946 (0.0037) | 0.1869 (0.0034) | 0.1870 (0.0036) |

## Paired differences against `step3_baseline`

| Group | Metric | Mean difference | Seeds better / worse |
| --- | --- | ---: | ---: |
| step3_cluster | f1 | +0.0043 | 4 / 1 |
| step3_cluster | mcc | +0.0063 | 4 / 1 |
| step3_cluster | pr_auc | -0.0008 | 2 / 3 |
| step3_cluster | roc_auc | -0.0006 | 1 / 4 |
| step3_cluster | brier_score | +0.0001 | 3 / 2 |
| step4_baseline | f1 | +0.0020 | 3 / 2 |
| step4_baseline | mcc | +0.0027 | 2 / 3 |
| step4_baseline | pr_auc | +0.0143 | 5 / 0 |
| step4_baseline | roc_auc | +0.0105 | 5 / 0 |
| step4_baseline | brier_score | -0.0076 | 5 / 0 |
| step4_cluster | f1 | +0.0010 | 4 / 1 |
| step4_cluster | mcc | +0.0014 | 1 / 4 |
| step4_cluster | pr_auc | +0.0140 | 5 / 0 |
| step4_cluster | roc_auc | +0.0101 | 5 / 0 |
| step4_cluster | brier_score | -0.0075 | 5 / 0 |

## Macro F1 per seed

| Seed | step3_baseline | step3_cluster | step4_baseline | step4_cluster |
| --- | ---: | ---: | ---: | ---: |
| 17 | 0.6568 | 0.6508 | 0.6562 | 0.6572 |
| 29 | 0.6620 | 0.6650 | 0.6633 | 0.6648 |
| 71 | 0.6607 | 0.6632 | 0.6695 | 0.6669 |
| 101 | 0.6773 | 0.6920 | 0.6753 | 0.6791 |
| 2027 | 0.6827 | 0.6899 | 0.6855 | 0.6764 |

## Per-project mean F1 over seeds

| Project | step3_baseline | step3_cluster | step4_baseline | step4_cluster |
| --- | ---: | ---: | ---: | ---: |
| ant-1.7 | 0.5376 | 0.5474 | 0.5552 | 0.5542 |
| camel-1.2 | 0.6189 | 0.6252 | 0.6217 | 0.6207 |
| lucene-2.4 | 0.7331 | 0.7331 | 0.7207 | 0.7195 |
| poi-3.0 | 0.8158 | 0.8143 | 0.8178 | 0.8178 |
| synapse-1.2 | 0.6064 | 0.6284 | 0.6339 | 0.6339 |
| velocity-1.6 | 0.6956 | 0.6847 | 0.6703 | 0.6671 |

## Result against step 3 (single model, same rules otherwise)

| Average over 5 dev seeds | Step 3 baseline | Step 4 baseline | Step 3 cluster | Step 4 cluster |
| --- | ---: | ---: | ---: | ---: |
| F1 | 0.6679 | 0.6700 | 0.6722 | 0.6689 |
| MCC | 0.4251 | 0.4278 | 0.4314 | 0.4265 |
| PR AUC | 0.7232 | 0.7375 | 0.7224 | 0.7372 |
| ROC AUC | (see JSON) | +0.0105 | (see JSON) | +0.0101 |

- Ranking and probability quality improve clearly and consistently: PR AUC
  +0.014, ROC AUC +0.010 and a lower Brier score on all 5 seeds, for both models.
- Thresholded decisions barely move: baseline F1 +0.0020, cluster F1 -0.0033.

## Decision under the fixed rule

The ensemble is a shared change, so both models must pass. The cluster model's
mean F1 decreases (-0.0033), so under the rule fixed in the plan the ensemble is
**not** made the default. The `--ensemble` option was later removed from the code
(not needed); this file is kept as the record of the experiment.

## What this says about clustering

With five averaged NDG/fusion models, cluster fusion and the baseline are equal:
cluster minus baseline is -0.0011 F1, -0.0013 MCC and -0.0003 PR AUC, with 3/2
seed splits on every metric. The +0.0043 F1 lead seen in step 3 was within the
noise of a single NDG/fusion training run. Step 6 (expert initialization that
starts from the baseline) is the planned test of whether routing adds anything.

Runs: `outputs/promise/multiseed/step4_ensemble5/` (not tracked by Git).
