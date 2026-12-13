# Cluster-guided four-view fusion: seed 43 results

## What was tested

The four-view model combines AST, CFG, NDG, and metrics embeddings. This
experiment grouped training files by their normalized projected embeddings and
used soft cluster membership to adjust the four fusion weights. It tried 2–4
clusters per project, choosing the best valid silhouette score. The ordinary
per-file attention gate remained in place. After five warmup epochs, clustering
was fitted on training files only; validation chose the final checkpoint.

The comparison is with `four_view_scratch_seed43`, the current four-view
baseline. Both runs used the same input hashes, 12 projects, exact file splits,
seed 43, no optional NDG structural features, and 1,054 test files. Numbers
below are **equal-project macro means**, not pooled file scores.

| Metric | Four-view baseline | Cluster-guided | Change |
| --- | ---: | ---: | ---: |
| F1 | 0.6898 | 0.6891 | −0.0007 |
| MCC | 0.4443 | 0.4467 | +0.0024 |
| Balanced accuracy | 0.7307 | 0.7293 | −0.0015 |
| PR-AUC | 0.7558 | 0.7559 | +0.00004 |
| ROC-AUC | 0.8562 | 0.8565 | +0.0002 |

**Conclusion:** this run does not demonstrate a meaningful improvement over
the four-view baseline. F1 and balanced accuracy fell slightly; the small MCC
and AUC gains are negligible at this precision. Keep the ordinary four-view
model as the reference result.

## What happened to the clusters

All 12 projects found an eligible clustering, but the selected checkpoint
actually used it in only **six** projects. In the other six, validation preferred
an earlier ordinary-fusion checkpoint. Among the six that used clusters:

| Project | Selected clusters | Baseline F1 | Cluster-guided F1 | Change |
| --- | ---: | ---: | ---: | ---: |
| Ant | 2 | 0.5246 | 0.5246 | 0.0000 |
| Camel | 2 | 0.4247 | 0.3953 | −0.0293 |
| Log4j | 2 | 0.9296 | 0.9444 | +0.0149 |
| Lucene | 2 | 0.7800 | 0.7800 | 0.0000 |
| Xalan | 3 | 0.7444 | 0.7444 | 0.0000 |
| Xerces | 2 | 0.9212 | 0.9277 | +0.0065 |

### Which cluster count had the best silhouette?

Silhouette measures how distinctly the embedding groups separate: **higher
is better for separation**. The algorithm compared valid K=2, 3, and 4
within each project. It picked the highest eligible score above 0.05. These
scores measure cluster geometry, **not defect-prediction quality**.

| Project | K=2 | K=3 | K=4 | Best eligible K | K in selected model |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ant | **0.176** | 0.145 | 0.157 | 2 | 2 |
| Camel | **0.184** | 0.163 | 0.148 | 2 | 2 |
| Forrest | 0.183 | **0.226** | 0.234* | 3 | 0 |
| Ivy | **0.229** | 0.182 | 0.183 | 2 | 0 |
| JEdit | **0.240** | 0.182 | 0.166 | 2 | 0 |
| Log4j | **0.154** | 0.146 | 0.140 | 2 | 2 |
| Lucene | **0.253** | 0.184 | 0.157 | 2 | 2 |
| POI | **0.304** | 0.258 | 0.230 | 2 | 0 |
| Synapse | 0.174 | 0.190 | **0.192** | 4 | 0 |
| Velocity | **0.195** | 0.192 | 0.169 | 2 | 0 |
| Xalan | 0.176 | **0.253** | 0.235 | 3 | 3 |
| Xerces | **0.374** | 0.306 | 0.208 | 2 | 2 |

*Forrest's K=4 score was numerically higher, but one group was below the
minimum size, so K=4 was rejected. K=0 in the last column means validation
selected a checkpoint from before clustering began. **K=2 won in 9 projects,
K=3 in 2, and K=4 in 1**; only 6 final models used their fitted clusters.
For example, POI had a relatively high best silhouette (0.304), yet its
selected model used no clusters. Clearer groups did not reliably translate
into better defect predictions.

The remaining six projects had the same F1 as the baseline. The fitted
clusters did show different average fusion weights: for example, Xalan's
cluster 1 emphasized AST (mean test weight 0.73), while its other two clusters
emphasized CFG (about 0.47 and 0.46). Yet Xalan's overall F1 did not improve.
These weights describe the learned model; they do not show which view would
perform best on its own.

## Why the gain may be absent

- The ordinary model already assigns **different weights to each file**.
  Cluster-level adjustments may add little information beyond that gate.
- Silhouette selects groups that are well separated in embedding space, not
  groups that benefit from different fusion strategies. The selected projects'
  fitted silhouette scores ranged from 0.154 to 0.374; none of those scores
  establishes a defect-prediction benefit.
- Some clusters primarily separate files with different defect prevalence. In
  Xalan, one test cluster contained 29 defective files out of 29, while another
  contained 9 out of 66. Their different cluster F1 scores therefore cannot
  establish that the cluster-specific weights caused better predictions.
- Validation rejected the clustered checkpoint for half the projects. In the
  projects that retained it, Camel's F1 loss outweighed the small Log4j and
  Xerces gains in the macro mean.

These are explanations consistent with the run, not proven causes. A single
seed and holdout cannot establish whether this method is generally beneficial.
If revisiting it, compare several preset seeds and directly test whether
cluster-specific weighting helps beyond the existing per-file gate.

Sources: `outputs/promise/within_project/four_view_scratch_seed43/` and
`outputs/promise/within_project/four_view_cluster_guided_seed43/`, especially
`within_project_summary.json`, `project_metrics.csv`, and each project's
`cluster_fit.json` and `cluster_profiles.csv`.
