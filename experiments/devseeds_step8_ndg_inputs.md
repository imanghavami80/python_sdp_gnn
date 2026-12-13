# Step 8: NDG input options (development seeds)

Both options change only the NDG/fusion stage and reuse the step-1 AST/CFG encoders.
They were tested alone against the step-3 defaults (`baseline`, `cluster`), for both
models. Rule (fixed in the plan): keep an option if, for both models, mean F1 does
not drop and MCC drops by at most 0.005, each compared with the same model under the
step-3 defaults. With both options off, seed 17 reproduced step 3 exactly.

| Option | Baseline F1 / MCC change | Cluster F1 / MCC change | Decision |
| --- | --- | --- | --- |
| `--ndg-node-input dependencies+metrics` (M7) | +0.0028 / +0.0028 | -0.0018 / -0.0021 | rejected (cluster F1) |
| `--ndg-edge-counts` (M8) | -0.0083 / -0.0095 | -0.0139 / -0.0191 | rejected |

No option passed, so no combination was run. The options were removed afterwards (by decision);
the code is in commit 30ad209. The for-loop scope fix of step 8
changes no NDG tensor (see `step8_loop_scope_fix.md`).

Notes:
- M7 raises PR AUC (+0.008 baseline, +0.0075 cluster) and ROC AUC for both models,
  and synapse F1 by about 6 points, but lowers camel by about 3.5 points. With it the
  cluster model no longer beats the baseline (0.6704 vs 0.6707).
- M8 lowers every headline metric for both models.

Seeds: 17, 29, 71, 101, 2027. Projects: ant-1.7, camel-1.2, lucene-2.4, poi-3.0, synapse-1.2, velocity-1.6.
Each seed's score is the equal-project macro mean; the table averages seeds equally.

| Metric | baseline mean (SD) | cluster mean (SD) | nm_baseline mean (SD) | nm_cluster mean (SD) | ec_baseline mean (SD) | ec_cluster mean (SD) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| f1 | 0.6679 (0.0114) | 0.6722 (0.0180) | 0.6707 (0.0167) | 0.6704 (0.0181) | 0.6596 (0.0061) | 0.6583 (0.0041) |
| mcc | 0.4251 (0.0157) | 0.4314 (0.0202) | 0.4279 (0.0348) | 0.4293 (0.0358) | 0.4156 (0.0166) | 0.4123 (0.0186) |
| pr_auc | 0.7232 (0.0163) | 0.7224 (0.0174) | 0.7310 (0.0197) | 0.7299 (0.0199) | 0.7192 (0.0130) | 0.7178 (0.0108) |
| roc_auc | 0.7913 (0.0103) | 0.7907 (0.0103) | 0.7952 (0.0084) | 0.7954 (0.0070) | 0.7839 (0.0089) | 0.7824 (0.0072) |
| balanced_accuracy | 0.7221 (0.0082) | 0.7257 (0.0112) | 0.7234 (0.0151) | 0.7242 (0.0159) | 0.7173 (0.0044) | 0.7158 (0.0057) |
| precision | 0.6287 (0.0214) | 0.6313 (0.0189) | 0.6372 (0.0381) | 0.6401 (0.0382) | 0.6300 (0.0380) | 0.6293 (0.0384) |
| recall | 0.7483 (0.0427) | 0.7530 (0.0500) | 0.7405 (0.0260) | 0.7353 (0.0310) | 0.7273 (0.0604) | 0.7251 (0.0561) |
| brier_score | 0.1945 (0.0032) | 0.1946 (0.0037) | 0.1920 (0.0082) | 0.1916 (0.0076) | 0.1973 (0.0097) | 0.1971 (0.0089) |

## Paired differences against `baseline`

| Group | Metric | Mean difference | Seeds better / worse |
| --- | --- | ---: | ---: |
| cluster | f1 | +0.0043 | 4 / 1 |
| cluster | mcc | +0.0063 | 4 / 1 |
| cluster | pr_auc | -0.0008 | 2 / 3 |
| cluster | roc_auc | -0.0006 | 1 / 4 |
| cluster | brier_score | +0.0001 | 3 / 2 |
| nm_baseline | f1 | +0.0028 | 3 / 2 |
| nm_baseline | mcc | +0.0028 | 2 / 3 |
| nm_baseline | pr_auc | +0.0078 | 3 / 2 |
| nm_baseline | roc_auc | +0.0038 | 3 / 2 |
| nm_baseline | brier_score | -0.0025 | 2 / 3 |
| nm_cluster | f1 | +0.0025 | 3 / 2 |
| nm_cluster | mcc | +0.0042 | 2 / 3 |
| nm_cluster | pr_auc | +0.0067 | 3 / 2 |
| nm_cluster | roc_auc | +0.0041 | 2 / 3 |
| nm_cluster | brier_score | -0.0029 | 2 / 3 |
| ec_baseline | f1 | -0.0083 | 2 / 3 |
| ec_baseline | mcc | -0.0095 | 1 / 4 |
| ec_baseline | pr_auc | -0.0041 | 2 / 3 |
| ec_baseline | roc_auc | -0.0075 | 2 / 3 |
| ec_baseline | brier_score | +0.0028 | 1 / 4 |
| ec_cluster | f1 | -0.0096 | 2 / 3 |
| ec_cluster | mcc | -0.0128 | 1 / 4 |
| ec_cluster | pr_auc | -0.0054 | 1 / 4 |
| ec_cluster | roc_auc | -0.0089 | 2 / 3 |
| ec_cluster | brier_score | +0.0026 | 2 / 3 |

## Macro F1 per seed

| Seed | baseline | cluster | nm_baseline | nm_cluster | ec_baseline | ec_cluster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | 0.6568 | 0.6508 | 0.6622 | 0.6527 | 0.6595 | 0.6621 |
| 29 | 0.6620 | 0.6650 | 0.6674 | 0.6622 | 0.6693 | 0.6629 |
| 71 | 0.6607 | 0.6632 | 0.6521 | 0.6613 | 0.6529 | 0.6539 |
| 101 | 0.6773 | 0.6920 | 0.6754 | 0.6771 | 0.6602 | 0.6582 |
| 2027 | 0.6827 | 0.6899 | 0.6964 | 0.6988 | 0.6563 | 0.6546 |

## Per-project mean F1 over seeds

| Project | baseline | cluster | nm_baseline | nm_cluster | ec_baseline | ec_cluster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ant-1.7 | 0.5376 | 0.5474 | 0.5444 | 0.5471 | 0.5583 | 0.5608 |
| camel-1.2 | 0.6189 | 0.6252 | 0.5836 | 0.5880 | 0.5870 | 0.5878 |
| lucene-2.4 | 0.7331 | 0.7331 | 0.7294 | 0.7256 | 0.7180 | 0.7099 |
| poi-3.0 | 0.8158 | 0.8143 | 0.8061 | 0.8082 | 0.8216 | 0.8209 |
| synapse-1.2 | 0.6064 | 0.6284 | 0.6689 | 0.6746 | 0.6081 | 0.6084 |
| velocity-1.6 | 0.6956 | 0.6847 | 0.6919 | 0.6789 | 0.6649 | 0.6624 |
