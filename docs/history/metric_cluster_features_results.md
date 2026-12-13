# Project-local metric cluster features: seed 43 result

## Method and comparison

For each project, training-file PROMISE metrics were imputed and standardized,
reduced with training-fitted PCA, and grouped with K-means++. The best eligible
2–4 cluster solution was chosen by **training-only silhouette**. Seven
descriptors (four soft memberships, relative distance to the nearest center,
boundary margin, and assigned-cluster size fraction) were appended to the
Metrics view for every file. Validation/test labels and metrics did not fit the
cluster model. AST, CFG, NDG, and four-view gated fusion were trained as usual.

The comparison uses the same 12 projects, extracted-input hashes, file splits,
and seed as `four_view_scratch_seed43`. Both evaluate 1,054 test files. Each
project has equal weight in the macro scores.

| Macro metric | Four-view baseline | Cluster features | Change |
| --- | ---: | ---: | ---: |
| F1 | **0.6898** | 0.6638 | −0.0260 |
| MCC | **0.4443** | 0.3826 | −0.0617 |
| Balanced accuracy | **0.7307** | 0.7049 | −0.0258 |
| ROC AUC | **0.8562** | 0.8542 | −0.0020 |
| PR AUC | **0.7558** | 0.7542 | −0.0016 |
| Precision | **0.6241** | 0.5624 | −0.0617 |
| Recall | 0.8222 | **0.8569** | +0.0348 |

## Project results and cluster separation

| Project | Chosen K | Silhouette | Baseline F1 | Cluster F1 | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ant | 2 | 0.243 | 0.525 | 0.602 | +0.078 |
| Camel | 2 | 0.257 | 0.425 | 0.559 | +0.134 |
| Forrest | 2 | 0.213 | 1.000 | 0.500 | −0.500 |
| Ivy | 4 | 0.236 | 0.435 | 0.421 | −0.014 |
| JEdit | 2 | 0.231 | 0.387 | 0.375 | −0.012 |
| Log4j | 2 | 0.252 | 0.930 | 0.974 | +0.044 |
| Lucene | 3 | 0.239 | 0.780 | 0.760 | −0.020 |
| POI | 3 | 0.292 | 0.825 | 0.857 | +0.033 |
| Synapse | 2 | 0.257 | 0.640 | 0.627 | −0.013 |
| Velocity | 2 | 0.234 | 0.667 | 0.652 | −0.014 |
| Xalan | 2 | 0.236 | 0.744 | 0.724 | −0.020 |
| Xerces | 2 | 0.290 | 0.921 | 0.914 | −0.008 |

F1 rose in 4 projects and fell in 8. K=2 was selected in 9 projects, K=3 in
2, and K=4 in 1. Silhouettes ranged from 0.213 to 0.292. They measure metric
group separation, not defect prediction. For example, JEdit's two training
clusters had 1/132 and 27/81 defective files, yet its test F1 fell.

Forrest has only six test files, including one defective file. The cluster
model still found that file, but marked two clean files defective, changing F1
from 1.0 to 0.5. Excluding Forrest **as a sensitivity check only** gives a
mean F1 change of +0.0171 across the other 11 projects; their mean MCC still
falls by 0.0171. Log4j's F1 gain is also misleading: the cluster run predicted
all 39 test files defective (37 true positives, 2 false positives), and its
MCC decreased.

## Conclusion

**This seed does not show a reliable improvement over the four-view baseline.**
Ranking metrics are nearly unchanged, while precision and MCC fall. The
descriptors are derived from the original PROMISE metrics, so they may repeat
information already available to the Metrics projection. Cluster separation
does not establish incremental defect signal. Forrest's tiny test set has a
large effect on the equal-project F1, and one seed cannot establish stability.
The plain four-view model remains the reference while data quality, view
contribution, and cluster-specific residual signal are audited.

Saved evidence: `outputs/promise/within_project/four_view_scratch_seed43/` and
`outputs/promise/within_project/four_view_metric_cluster_features_seed43/`,
especially `within_project_summary.json`, `project_metrics.csv`, and each
project's `metric_cluster_fit.json` and `metric_cluster_features.csv`.
The implementation was removed after this experiment; these outputs and this
report are historical records.
