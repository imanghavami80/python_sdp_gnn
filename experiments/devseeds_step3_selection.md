# Step 3: EMA selection, fixed 0.5 threshold, minimum 10 epochs

Seeds: 17, 29, 71, 101, 2027. Projects: ant-1.7, camel-1.2, lucene-2.4, poi-3.0, synapse-1.2, velocity-1.6.
Each seed's score is the equal-project macro mean; the table averages seeds equally.

| Metric | step1_baseline mean (SD) | step1_cluster mean (SD) | step3_baseline mean (SD) | step3_cluster mean (SD) |
| --- | ---: | ---: | ---: | ---: |
| f1 | 0.6441 (0.0231) | 0.6401 (0.0269) | 0.6679 (0.0114) | 0.6722 (0.0180) |
| mcc | 0.3716 (0.0275) | 0.3721 (0.0239) | 0.4251 (0.0157) | 0.4314 (0.0202) |
| pr_auc | 0.7156 (0.0115) | 0.7161 (0.0150) | 0.7232 (0.0163) | 0.7224 (0.0174) |
| roc_auc | 0.7829 (0.0099) | 0.7836 (0.0140) | 0.7913 (0.0103) | 0.7907 (0.0103) |
| balanced_accuracy | 0.6844 (0.0125) | 0.6851 (0.0077) | 0.7221 (0.0082) | 0.7257 (0.0112) |
| precision | 0.5895 (0.0217) | 0.5897 (0.0211) | 0.6287 (0.0214) | 0.6313 (0.0189) |
| recall | 0.7706 (0.0716) | 0.7647 (0.0646) | 0.7483 (0.0427) | 0.7530 (0.0500) |
| brier_score | 0.2011 (0.0029) | 0.1968 (0.0078) | 0.1945 (0.0032) | 0.1946 (0.0037) |

## Paired differences against `step1_baseline`

| Group | Metric | Mean difference | Seeds better / worse |
| --- | --- | ---: | ---: |
| step1_cluster | f1 | -0.0041 | 2 / 3 |
| step1_cluster | mcc | +0.0005 | 3 / 2 |
| step1_cluster | pr_auc | +0.0005 | 4 / 1 |
| step1_cluster | roc_auc | +0.0007 | 3 / 2 |
| step1_cluster | brier_score | -0.0043 | 3 / 2 |
| step3_baseline | f1 | +0.0238 | 5 / 0 |
| step3_baseline | mcc | +0.0535 | 5 / 0 |
| step3_baseline | pr_auc | +0.0076 | 4 / 1 |
| step3_baseline | roc_auc | +0.0084 | 4 / 1 |
| step3_baseline | brier_score | -0.0066 | 5 / 0 |
| step3_cluster | f1 | +0.0281 | 5 / 0 |
| step3_cluster | mcc | +0.0598 | 5 / 0 |
| step3_cluster | pr_auc | +0.0067 | 4 / 1 |
| step3_cluster | roc_auc | +0.0078 | 4 / 1 |
| step3_cluster | brier_score | -0.0065 | 5 / 0 |

## Macro F1 per seed

| Seed | step1_baseline | step1_cluster | step3_baseline | step3_cluster |
| --- | ---: | ---: | ---: | ---: |
| 17 | 0.6221 | 0.6410 | 0.6568 | 0.6508 |
| 29 | 0.6455 | 0.6062 | 0.6620 | 0.6650 |
| 71 | 0.6400 | 0.6316 | 0.6607 | 0.6632 |
| 101 | 0.6308 | 0.6404 | 0.6773 | 0.6920 |
| 2027 | 0.6822 | 0.6810 | 0.6827 | 0.6899 |

## Per-project mean F1 over seeds

| Project | step1_baseline | step1_cluster | step3_baseline | step3_cluster |
| --- | ---: | ---: | ---: | ---: |
| ant-1.7 | 0.5345 | 0.5344 | 0.5376 | 0.5474 |
| camel-1.2 | 0.5739 | 0.5867 | 0.6189 | 0.6252 |
| lucene-2.4 | 0.7512 | 0.7518 | 0.7331 | 0.7331 |
| poi-3.0 | 0.7969 | 0.8112 | 0.8158 | 0.8143 |
| synapse-1.2 | 0.5787 | 0.5276 | 0.6064 | 0.6284 |
| velocity-1.6 | 0.6295 | 0.6287 | 0.6956 | 0.6847 |

## Candidates tried (development seeds, upstream encoders reused from step 1)

| Rule for the NDG/fusion stage | Baseline F1 | Cluster F1 | Baseline MCC | Cluster MCC | Selected epoch <= 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Step 1: lowest val loss, val-F1 threshold | 0.6441 | 0.6401 | 0.3716 | 0.3721 | 17 / 14 of 30 |
| Lowest val loss, threshold 0.5 (control) | 0.6481 | 0.6459 | 0.3975 | 0.3887 | 17 / 14 |
| Smoothed val loss (3 epochs), 0.5 | 0.6438 | 0.6347 | 0.3953 | 0.3861 | 9 / 9 |
| EMA weights (decay 0.9), 0.5 | 0.6501 | 0.6548 | 0.3912 | 0.3965 | 4 / 4 |
| **EMA, 0.5, minimum 10 epochs** | **0.6679** | **0.6722** | **0.4251** | **0.4314** | 0 / 0 |

These were the candidates fixed in the plan (plus the threshold-only control). The
minimum of 10 epochs and the EMA decay of 0.9 were chosen before the runs and were
not tuned.

## Decision

Keep **EMA selection + fixed 0.5 threshold + minimum 10 epochs** as the new default.
Against step 1 it improves macro F1 and MCC on all 5 seeds for both models
(baseline F1 +0.0238, cluster F1 +0.0281; MCC about +0.054 and +0.060).

With the new rule, cluster fusion is ahead of the baseline by +0.0043 macro F1 and
+0.0063 MCC (4 of 5 seeds better), with PR/ROC AUC essentially equal. This is the
first positive average for clustering, but it is smaller than the seed-to-seed spread.

## Observations

- 38 of the 60 project runs select exactly epoch 10, the first eligible epoch. The
  validation loss of the averaged model usually rises after that. Validation loss
  therefore appears to be a poor guide for this stage, even though F1/MCC benefit
  from more training. Choosing a larger minimum from these results would be tuning
  on the development seeds, so it is left as an explicit later question.
- Lucene is the only project that loses (0.751 -> 0.733 mean F1). Velocity, Camel
  and Synapse gain the most.

Runs: `outputs/promise/multiseed/step3_*` (not tracked by Git).
