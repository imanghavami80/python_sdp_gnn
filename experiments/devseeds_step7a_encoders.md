# Step 7a: encoder options (development seeds)

Each option was tested alone against the step-3 defaults (`baseline`, `cluster`),
with full AST/CFG retraining, for both models. Rule (fixed in the plan): keep an
option if, for both models, mean F1 does not drop and MCC drops by at most 0.005,
each compared with the same model under the step-3 defaults. With all options off,
a full retrain of seed 17 reproduced step 3 exactly.

| Option | Baseline F1 / MCC change | Cluster F1 / MCC change | Decision |
| --- | --- | --- | --- |
| `--graph-pooling size-aware` | -0.0232 / -0.0341 | -0.0274 / -0.0400 | rejected |
| `--ast-norm layer` | +0.0003 / +0.0100 | -0.0077 / -0.0010 | rejected (cluster F1) |
| `--cfg-reverse-edges` | +0.0021 / -0.0015 | -0.0082 / -0.0178 | rejected (cluster F1, MCC) |

No option passed, so no combination was run. The options were removed afterwards (by decision);
the code is in commit 4dc9974.

Notes:
- Reverse CFG edges raise PR AUC (+0.015 baseline, +0.013 cluster vs. the baseline;
  4 of 5 seeds) and ROC AUC, but lower the cluster model's F1 and MCC, and the cluster
  model no longer beats the baseline with them.
- AST LayerNorm doubles AST training time and lowers PR AUC by about 0.007.
- Size-aware pooling lowers every metric on every seed; the PROMISE metrics already
  give the fusion model class size.

Seeds: 17, 29, 71, 101, 2027. Projects: ant-1.7, camel-1.2, lucene-2.4, poi-3.0, synapse-1.2, velocity-1.6.
Each seed's score is the equal-project macro mean; the table averages seeds equally.

| Metric | baseline mean (SD) | cluster mean (SD) | pool_baseline mean (SD) | pool_cluster mean (SD) | ln_baseline mean (SD) | ln_cluster mean (SD) | rev_baseline mean (SD) | rev_cluster mean (SD) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| f1 | 0.6679 (0.0114) | 0.6722 (0.0180) | 0.6447 (0.0128) | 0.6448 (0.0163) | 0.6682 (0.0139) | 0.6645 (0.0190) | 0.6700 (0.0246) | 0.6640 (0.0214) |
| mcc | 0.4251 (0.0157) | 0.4314 (0.0202) | 0.3910 (0.0147) | 0.3914 (0.0220) | 0.4351 (0.0304) | 0.4304 (0.0287) | 0.4236 (0.0319) | 0.4136 (0.0264) |
| pr_auc | 0.7232 (0.0163) | 0.7224 (0.0174) | 0.7211 (0.0254) | 0.7207 (0.0280) | 0.7160 (0.0124) | 0.7169 (0.0127) | 0.7381 (0.0124) | 0.7359 (0.0117) |
| roc_auc | 0.7913 (0.0103) | 0.7907 (0.0103) | 0.7848 (0.0096) | 0.7842 (0.0096) | 0.7918 (0.0071) | 0.7915 (0.0090) | 0.7978 (0.0158) | 0.7965 (0.0154) |
| balanced_accuracy | 0.7221 (0.0082) | 0.7257 (0.0112) | 0.7046 (0.0078) | 0.7048 (0.0111) | 0.7275 (0.0159) | 0.7252 (0.0153) | 0.7209 (0.0178) | 0.7158 (0.0151) |
| precision | 0.6287 (0.0214) | 0.6313 (0.0189) | 0.6169 (0.0146) | 0.6168 (0.0165) | 0.6348 (0.0293) | 0.6339 (0.0190) | 0.6258 (0.0232) | 0.6213 (0.0216) |
| recall | 0.7483 (0.0427) | 0.7530 (0.0500) | 0.7075 (0.0389) | 0.7091 (0.0415) | 0.7418 (0.0324) | 0.7332 (0.0439) | 0.7532 (0.0518) | 0.7455 (0.0489) |
| brier_score | 0.1945 (0.0032) | 0.1946 (0.0037) | 0.2021 (0.0034) | 0.2022 (0.0038) | 0.1935 (0.0059) | 0.1934 (0.0053) | 0.1925 (0.0084) | 0.1926 (0.0075) |

## Paired differences against `baseline`

| Group | Metric | Mean difference | Seeds better / worse |
| --- | --- | ---: | ---: |
| cluster | f1 | +0.0043 | 4 / 1 |
| cluster | mcc | +0.0063 | 4 / 1 |
| cluster | pr_auc | -0.0008 | 2 / 3 |
| cluster | roc_auc | -0.0006 | 1 / 4 |
| cluster | brier_score | +0.0001 | 3 / 2 |
| pool_baseline | f1 | -0.0232 | 0 / 5 |
| pool_baseline | mcc | -0.0341 | 0 / 5 |
| pool_baseline | pr_auc | -0.0022 | 2 / 3 |
| pool_baseline | roc_auc | -0.0065 | 1 / 4 |
| pool_baseline | brier_score | +0.0076 | 0 / 5 |
| pool_cluster | f1 | -0.0232 | 0 / 5 |
| pool_cluster | mcc | -0.0337 | 0 / 5 |
| pool_cluster | pr_auc | -0.0025 | 2 / 3 |
| pool_cluster | roc_auc | -0.0072 | 1 / 4 |
| pool_cluster | brier_score | +0.0077 | 0 / 5 |
| ln_baseline | f1 | +0.0003 | 2 / 3 |
| ln_baseline | mcc | +0.0100 | 3 / 2 |
| ln_baseline | pr_auc | -0.0073 | 1 / 4 |
| ln_baseline | roc_auc | +0.0005 | 3 / 2 |
| ln_baseline | brier_score | -0.0010 | 4 / 1 |
| ln_cluster | f1 | -0.0034 | 3 / 2 |
| ln_cluster | mcc | +0.0053 | 4 / 1 |
| ln_cluster | pr_auc | -0.0063 | 2 / 3 |
| ln_cluster | roc_auc | +0.0001 | 3 / 2 |
| ln_cluster | brier_score | -0.0011 | 4 / 1 |
| rev_baseline | f1 | +0.0021 | 3 / 2 |
| rev_baseline | mcc | -0.0015 | 4 / 1 |
| rev_baseline | pr_auc | +0.0148 | 4 / 1 |
| rev_baseline | roc_auc | +0.0064 | 3 / 2 |
| rev_baseline | brier_score | -0.0020 | 3 / 2 |
| rev_cluster | f1 | -0.0039 | 2 / 3 |
| rev_cluster | mcc | -0.0115 | 2 / 3 |
| rev_cluster | pr_auc | +0.0127 | 4 / 1 |
| rev_cluster | roc_auc | +0.0052 | 3 / 2 |
| rev_cluster | brier_score | -0.0019 | 4 / 1 |

## Macro F1 per seed

| Seed | baseline | cluster | pool_baseline | pool_cluster | ln_baseline | ln_cluster | rev_baseline | rev_cluster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | 0.6568 | 0.6508 | 0.6382 | 0.6410 | 0.6501 | 0.6410 | 0.6328 | 0.6340 |
| 29 | 0.6620 | 0.6650 | 0.6382 | 0.6360 | 0.6739 | 0.6519 | 0.6776 | 0.6684 |
| 71 | 0.6607 | 0.6632 | 0.6349 | 0.6303 | 0.6574 | 0.6630 | 0.6589 | 0.6527 |
| 101 | 0.6773 | 0.6920 | 0.6665 | 0.6723 | 0.6836 | 0.6803 | 0.6883 | 0.6756 |
| 2027 | 0.6827 | 0.6899 | 0.6457 | 0.6441 | 0.6759 | 0.6865 | 0.6927 | 0.6895 |

## Per-project mean F1 over seeds

| Project | baseline | cluster | pool_baseline | pool_cluster | ln_baseline | ln_cluster | rev_baseline | rev_cluster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ant-1.7 | 0.5376 | 0.5474 | 0.5271 | 0.5271 | 0.5452 | 0.5438 | 0.5571 | 0.5567 |
| camel-1.2 | 0.6189 | 0.6252 | 0.5861 | 0.5898 | 0.6220 | 0.6138 | 0.6108 | 0.6066 |
| lucene-2.4 | 0.7331 | 0.7331 | 0.7178 | 0.7135 | 0.7651 | 0.7572 | 0.7333 | 0.7300 |
| poi-3.0 | 0.8158 | 0.8143 | 0.8009 | 0.7961 | 0.8049 | 0.8042 | 0.8135 | 0.8074 |
| synapse-1.2 | 0.6064 | 0.6284 | 0.5924 | 0.6015 | 0.6065 | 0.6131 | 0.6149 | 0.6061 |
| velocity-1.6 | 0.6956 | 0.6847 | 0.6440 | 0.6405 | 0.6653 | 0.6549 | 0.6905 | 0.6774 |
