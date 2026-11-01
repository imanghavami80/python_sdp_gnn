# Experiments

Measured results for the current six-project four-view pipeline. All headline
scores are equal-project macro averages; model and protocol documentation lives
in [docs](../docs/README.md).

| Experiment | Baseline macro F1 | Cluster macro F1 | Scope |
| --- | ---: | ---: | --- |
| [Seed 43: baseline versus cluster fusion](seed43_baseline_vs_cluster.md) | 0.671629 | 0.696273 | Six projects, identical held-out samples, one seed. |

The full model comparison is promising but not yet a robust multi-seed result.
Reports must record datasets, splits, seeds, selection rules, run paths and
limitations. Generated graphs/checkpoints are ignored by Git; retain their
output folders separately.
