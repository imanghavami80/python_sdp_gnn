# Step 1: current code on development seeds

Seeds: 17, 29, 71, 101, 2027. Projects: ant-1.7, camel-1.2, lucene-2.4, poi-3.0, synapse-1.2, velocity-1.6.
Each seed's score is the equal-project macro mean; the table averages seeds equally.

| Metric | baseline mean (SD) | cluster mean (SD) |
| --- | ---: | ---: |
| f1 | 0.6441 (0.0231) | 0.6401 (0.0269) |
| mcc | 0.3716 (0.0275) | 0.3721 (0.0239) |
| pr_auc | 0.7156 (0.0115) | 0.7161 (0.0150) |
| roc_auc | 0.7829 (0.0099) | 0.7836 (0.0140) |
| balanced_accuracy | 0.6844 (0.0125) | 0.6851 (0.0077) |
| precision | 0.5895 (0.0217) | 0.5897 (0.0211) |
| recall | 0.7706 (0.0716) | 0.7647 (0.0646) |
| brier_score | 0.2011 (0.0029) | 0.1968 (0.0078) |

## Paired differences against `baseline`

| Group | Metric | Mean difference | Seeds better / worse |
| --- | --- | ---: | ---: |
| cluster | f1 | -0.0041 | 2 / 3 |
| cluster | mcc | +0.0005 | 3 / 2 |
| cluster | pr_auc | +0.0005 | 4 / 1 |
| cluster | roc_auc | +0.0007 | 3 / 2 |
| cluster | brier_score | -0.0043 | 3 / 2 |

## Macro F1 per seed

| Seed | baseline | cluster |
| --- | ---: | ---: |
| 17 | 0.6221 | 0.6410 |
| 29 | 0.6455 | 0.6062 |
| 71 | 0.6400 | 0.6316 |
| 101 | 0.6308 | 0.6404 |
| 2027 | 0.6822 | 0.6810 |

## Per-project mean F1 over seeds

| Project | baseline | cluster |
| --- | ---: | ---: |
| ant-1.7 | 0.5345 | 0.5344 |
| camel-1.2 | 0.5739 | 0.5867 |
| lucene-2.4 | 0.7512 | 0.7518 |
| poi-3.0 | 0.7969 | 0.8112 |
| synapse-1.2 | 0.5787 | 0.5276 |
| velocity-1.6 | 0.6295 | 0.6287 |

## Diagnostics (from saved predictions, no extra training)

- The NDG/fusion checkpoint was selected at epoch 3 or earlier in 17/30 baseline
  and 14/30 cluster project runs (median selected epoch 3 and 4). One epoch is one
  full-batch optimizer step, so most selected models have had very little training.
- A fixed 0.5 threshold gives macro F1 0.6481 (baseline) and 0.6459 (cluster),
  versus 0.6441 and 0.6401 with the validation-F1 threshold.
- Synapse drives most of the cluster loss (0.5787 -> 0.5276 mean F1).

## Conclusion

On the current code, cluster fusion is not better than the baseline on average
(macro F1 -0.0041; MCC, PR AUC and ROC AUC are within +/-0.001). This matches the
earlier five-seed check. The seed-43 gain was within seed-to-seed variation
(SD about 0.02-0.03). These tables are the reference for later steps.
Runs: `outputs/promise/multiseed/step1_current/` (not tracked by Git).
