# HDBSCAN clustering: method and results

**Experiment:** `projects_new/` with Forrest 0.7 and Xalan 2.6, seed 43. All 12
projects completed, with 1,054 test files. Values below are means that give each
project equal weight.

## How it enters the pipeline

The evaluator first trains the AST and CFG encoders and scales NDG metrics using
training files. It then applies HDBSCAN to each project's **unlabeled** metrics
and dependency context. PCA reduces metrics to at most six coordinates; graph
degree and the difference from neighbors' metrics add context. HDBSCAN chooses
the number of clusters and may mark files as noise. Validation and test features
and edges are visible, as specified by the within-project transductive protocol;
their labels are not used for clustering.

Four fixed-size features are appended to each NDG node before NDG model training:
cluster membership strength, noise indicator, cluster size, and local density.
`--cluster-role-features` adds four more: the fractions of outgoing and incoming
dependencies within a cluster, participation across clusters, and within-cluster
degree. The [implementation](../../src/thesis_project/features/density_clusters.py)
and [evaluator](../../scripts/evaluate_ndg_within_project.py) record assignments
and feature values for inspection.

## Results against the baseline

| Scenario | PR-AUC ↑ | F1 ↑ | MCC ↑ |
| --- | ---: | ---: | ---: |
| Baseline | 0.759 | 0.628 | 0.401 |
| NDG structural features | 0.761 | 0.632 | 0.411 |
| HDBSCAN density features | 0.761 | 0.715 | 0.439 |
| HDBSCAN density + roles | 0.773 | 0.631 | 0.400 |
| NDG structural + density + roles | 0.724 | 0.606 | 0.329 |

The density-only F1 gain is misleading: Forrest has just **one defective test
file**. All scenarios ranked it first, but only density-only predicted it
defective at the chosen threshold. Without Forrest, mean F1 is **0.689 for
density versus 0.686 for baseline**. The role features give a small PR-AUC gain
but essentially no F1 or MCC gain; combining them with NDG structural features
hurts performance.

HDBSCAN returned **one cluster plus noise in 9 of 12 projects** and marked
**44.7% of files as noise** overall. It usually found outliers rather than
several useful groups of related files. This likely limits the value of the
cluster-role features. **Conclusion:** this single-seed experiment does not
show a reliable overall improvement from clustering. The small ranking gain from
roles needs confirmation across more splits before it can support a research
claim. See the [baseline](../../outputs/promise/within_project/new_baseline_seed43/within_project_summary.json)
and [density-role results](../../outputs/promise/within_project/new_density_roles_seed43/within_project_summary.json).