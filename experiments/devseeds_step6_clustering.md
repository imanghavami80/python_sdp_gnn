# Step 6: clustering candidates (development seeds)

All candidates keep the step-3 defaults and reuse the step-1 AST/CFG encoders.
`baseline` and `cluster_old` are the step-3 runs (current defaults). Candidates and
the decision rule were fixed in the implementation plan before these runs.

- **A_experts**: expert router with zero-initialized experts and dropout-free routing.
  **A_uniform**: the same with uniform routing (control).
- **B_localheads**: gated fusion plus per-metric-cluster logit corrections.
- **D_defectrate**: gated fusion plus the out-of-fold cluster defect-rate metric.

**Decision:** no candidate exceeds the baseline on both mean F1 and MCC
(required: F1 > 0.6679 and MCC > 0.4251). The options were removed afterwards (by decision); the code is in
commit c582afc. The original cluster router (`cluster_old`) is still the only
clustering model ahead of the baseline (+0.0043 F1, +0.0063 MCC, 4 of 5 seeds).

**Why A and B do nothing:** checkpoints are selected around epoch 10 (10 full-batch
optimizer steps at lr 1e-3). Zero-initialized parameters move only about 0.002 in
that time (mean absolute value of expert queries and local-head weights), against
0.12 for the randomly initialized original experts. A and B therefore stay
practically equal to the baseline. D changes the inputs: it helps ant and synapse
but hurts camel and velocity, and is negative on average.

Seeds: 17, 29, 71, 101, 2027. Projects: ant-1.7, camel-1.2, lucene-2.4, poi-3.0, synapse-1.2, velocity-1.6.
Each seed's score is the equal-project macro mean; the table averages seeds equally.

| Metric | baseline mean (SD) | cluster_old mean (SD) | A_experts mean (SD) | A_uniform mean (SD) | B_localheads mean (SD) | D_defectrate mean (SD) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| f1 | 0.6679 (0.0114) | 0.6722 (0.0180) | 0.6676 (0.0142) | 0.6661 (0.0146) | 0.6653 (0.0157) | 0.6643 (0.0211) |
| mcc | 0.4251 (0.0157) | 0.4314 (0.0202) | 0.4249 (0.0151) | 0.4231 (0.0154) | 0.4214 (0.0188) | 0.4234 (0.0424) |
| pr_auc | 0.7232 (0.0163) | 0.7224 (0.0174) | 0.7237 (0.0156) | 0.7232 (0.0163) | 0.7242 (0.0167) | 0.7208 (0.0081) |
| roc_auc | 0.7913 (0.0103) | 0.7907 (0.0103) | 0.7914 (0.0102) | 0.7912 (0.0102) | 0.7920 (0.0101) | 0.7899 (0.0133) |
| balanced_accuracy | 0.7221 (0.0082) | 0.7257 (0.0112) | 0.7219 (0.0089) | 0.7209 (0.0088) | 0.7206 (0.0104) | 0.7211 (0.0199) |
| precision | 0.6287 (0.0214) | 0.6313 (0.0189) | 0.6290 (0.0180) | 0.6283 (0.0174) | 0.6257 (0.0185) | 0.6370 (0.0411) |
| recall | 0.7483 (0.0427) | 0.7530 (0.0500) | 0.7475 (0.0442) | 0.7454 (0.0456) | 0.7454 (0.0458) | 0.7269 (0.0390) |
| brier_score | 0.1945 (0.0032) | 0.1946 (0.0037) | 0.1945 (0.0032) | 0.1945 (0.0032) | 0.1944 (0.0034) | 0.1932 (0.0082) |

## Paired differences against `baseline`

| Group | Metric | Mean difference | Seeds better / worse |
| --- | --- | ---: | ---: |
| cluster_old | f1 | +0.0043 | 4 / 1 |
| cluster_old | mcc | +0.0063 | 4 / 1 |
| cluster_old | pr_auc | -0.0008 | 2 / 3 |
| cluster_old | roc_auc | -0.0006 | 1 / 4 |
| cluster_old | brier_score | +0.0001 | 3 / 2 |
| A_experts | f1 | -0.0004 | 3 / 1 |
| A_experts | mcc | -0.0002 | 3 / 1 |
| A_experts | pr_auc | +0.0004 | 4 / 1 |
| A_experts | roc_auc | +0.0000 | 1 / 4 |
| A_experts | brier_score | +0.0000 | 3 / 2 |
| A_uniform | f1 | -0.0018 | 2 / 2 |
| A_uniform | mcc | -0.0021 | 2 / 2 |
| A_uniform | pr_auc | -0.0000 | 2 / 3 |
| A_uniform | roc_auc | -0.0002 | 2 / 3 |
| A_uniform | brier_score | +0.0000 | 2 / 3 |
| B_localheads | f1 | -0.0026 | 1 / 2 |
| B_localheads | mcc | -0.0037 | 1 / 2 |
| B_localheads | pr_auc | +0.0010 | 3 / 2 |
| B_localheads | roc_auc | +0.0007 | 4 / 1 |
| B_localheads | brier_score | -0.0001 | 3 / 2 |
| D_defectrate | f1 | -0.0036 | 3 / 2 |
| D_defectrate | mcc | -0.0017 | 3 / 2 |
| D_defectrate | pr_auc | -0.0024 | 2 / 3 |
| D_defectrate | roc_auc | -0.0014 | 2 / 3 |
| D_defectrate | brier_score | -0.0013 | 3 / 2 |

## Macro F1 per seed

| Seed | baseline | cluster_old | A_experts | A_uniform | B_localheads | D_defectrate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | 0.6568 | 0.6508 | 0.6467 | 0.6467 | 0.6438 | 0.6455 |
| 29 | 0.6620 | 0.6650 | 0.6672 | 0.6601 | 0.6620 | 0.6649 |
| 71 | 0.6607 | 0.6632 | 0.6628 | 0.6628 | 0.6598 | 0.6417 |
| 101 | 0.6773 | 0.6920 | 0.6773 | 0.6773 | 0.6773 | 0.6778 |
| 2027 | 0.6827 | 0.6899 | 0.6837 | 0.6837 | 0.6838 | 0.6915 |

## Per-project mean F1 over seeds

| Project | baseline | cluster_old | A_experts | A_uniform | B_localheads | D_defectrate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ant-1.7 | 0.5376 | 0.5474 | 0.5376 | 0.5376 | 0.5400 | 0.5550 |
| camel-1.2 | 0.6189 | 0.6252 | 0.6175 | 0.6175 | 0.6202 | 0.5927 |
| lucene-2.4 | 0.7331 | 0.7331 | 0.7331 | 0.7331 | 0.7320 | 0.7285 |
| poi-3.0 | 0.8158 | 0.8143 | 0.8158 | 0.8158 | 0.8158 | 0.8164 |
| synapse-1.2 | 0.6064 | 0.6284 | 0.6066 | 0.6066 | 0.6064 | 0.6343 |
| velocity-1.6 | 0.6956 | 0.6847 | 0.6947 | 0.6862 | 0.6777 | 0.6587 |
