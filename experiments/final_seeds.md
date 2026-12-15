# Step 10: final seeds (3, 11, 53, 97, 1009)

Seeds: 3, 11, 53, 97, 1009. Projects: ant-1.7, camel-1.2, lucene-2.4, poi-3.0, synapse-1.2, velocity-1.6.
Each seed's score is the equal-project macro mean; the table averages seeds equally.

| Metric | baseline mean (SD) | cluster mean (SD) | cluster_uniform mean (SD) |
| --- | ---: | ---: | ---: |
| f1 | 0.6458 (0.0182) | 0.6471 (0.0267) | 0.6456 (0.0237) |
| mcc | 0.3804 (0.0270) | 0.3830 (0.0413) | 0.3811 (0.0360) |
| pr_auc | 0.6906 (0.0330) | 0.6889 (0.0350) | 0.6893 (0.0341) |
| roc_auc | 0.7777 (0.0239) | 0.7765 (0.0263) | 0.7763 (0.0256) |
| balanced_accuracy | 0.7007 (0.0139) | 0.7015 (0.0211) | 0.7005 (0.0183) |
| precision | 0.5993 (0.0178) | 0.5999 (0.0237) | 0.5983 (0.0215) |
| recall | 0.7280 (0.0308) | 0.7296 (0.0379) | 0.7289 (0.0375) |
| brier_score | 0.2077 (0.0152) | 0.2084 (0.0165) | 0.2085 (0.0165) |

## Paired differences against `baseline`

| Group | Metric | Mean difference | Seeds better / worse |
| --- | --- | ---: | ---: |
| cluster | f1 | +0.0014 | 3 / 2 |
| cluster | mcc | +0.0026 | 2 / 3 |
| cluster | pr_auc | -0.0018 | 2 / 3 |
| cluster | roc_auc | -0.0012 | 2 / 3 |
| cluster | brier_score | +0.0007 | 2 / 3 |
| cluster_uniform | f1 | -0.0002 | 2 / 3 |
| cluster_uniform | mcc | +0.0007 | 4 / 1 |
| cluster_uniform | pr_auc | -0.0014 | 2 / 3 |
| cluster_uniform | roc_auc | -0.0014 | 1 / 4 |
| cluster_uniform | brier_score | +0.0008 | 2 / 3 |

## Macro F1 per seed

| Seed | baseline | cluster | cluster_uniform |
| --- | ---: | ---: | ---: |
| 3 | 0.6348 | 0.6287 | 0.6348 |
| 11 | 0.6560 | 0.6620 | 0.6523 |
| 53 | 0.6713 | 0.6848 | 0.6808 |
| 97 | 0.6417 | 0.6426 | 0.6435 |
| 1009 | 0.6250 | 0.6177 | 0.6167 |

## Per-project mean F1 over seeds

| Project | baseline | cluster | cluster_uniform |
| --- | ---: | ---: | ---: |
| ant-1.7 | 0.5856 | 0.5807 | 0.5765 |
| camel-1.2 | 0.5395 | 0.5469 | 0.5432 |
| lucene-2.4 | 0.7527 | 0.7611 | 0.7682 |
| poi-3.0 | 0.8035 | 0.8060 | 0.8035 |
| synapse-1.2 | 0.5692 | 0.5640 | 0.5615 |
| velocity-1.6 | 0.6241 | 0.6241 | 0.6207 |
