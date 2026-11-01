# Improving the four-view baseline

**Current inputs changed:** Camel/Velocity replace jEdit/Xalan. Preparation and
seed-43 preflight passed, but a new matched baseline is pending. Completed scores
discussed below refer to the previous collection; see the
[preparation repair report](../../MY_FOLDER/data_preparation_repair_results.md).

The [current baseline](../training/baseline_results.md) uses the six prepared
projects, seed 43 and no clustering or optional NDG structural features.
**All six projects completed:** macro F1 0.6965, MCC 0.4611 and PR AUC 0.7961.
This single-seed result is the reference for the next matched experiment.

The completed experiment is [online cluster-routed fusion](../features/cluster_fusion.md).
It mixes compact view-attention experts using per-project training clusters.
Compare the baseline, cluster routing, and uniform routing of the same experts.
Community-context and temporary diagnostic code have been removed; historical
findings remain in `MY_FOLDER`. The
[five-seed comparison](../../MY_FOLDER/cluster_fusion_multiseed_results.md)
does not confirm a reliable gain: mean macro F1 is 0.6721 versus baseline
0.6779, with a large Synapse loss in seed 29. Uniform was tested only in seed
43. Retain the baseline. Before changing clustering again, diagnose training-only
checkpoint and threshold stability for both methods; do not tune to test scores.

Change one modeling choice at a time and save each run in a fresh output
directory. Compare the same six projects, retained class identities, source-file
groups, graph inputs and seed. Check `split.csv` and `run_manifest.json`.
Regenerating graphs, changing preprocessing or adding projects establishes a
new experimental setting and requires a matching baseline.

Report equal-project macro F1, MCC, balanced accuracy, ROC AUC and PR AUC,
plus per-project changes. Precision and recall help explain tradeoffs.
`majority_class_macro_project_metrics` is only a dummy predictor; the neural
model's scores are in `model_macro_project_metrics`. Use macro project scores
without pooled headline metrics.

Fit preprocessing on training classes only. Use validation labels for
checkpoint and threshold selection; keep test labels out of model selection.
Evaluate promising changes over additional matched seeds before claiming a
reliable gain. The earlier twelve-project results are documented as
[history](../archive/four_view_baseline_12_projects.md).
