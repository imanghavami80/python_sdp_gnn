# Historical twelve-project four-view baseline

**Historical result.** This experiment used the earlier project collection and
graph extractors. The [current six-project baseline](../training/baseline_results.md)
has completed. Its scores describe a different experimental setting and must
be compared separately.

Saved run: `outputs_old_2/promise/within_project/four_view_scratch_seed43/`.
Figures below were checked against its `within_project_summary.json`.

The run used seed 43, no optional NDG structural features, 12 completed projects
and 1054 held-out class records. Its equal-project macro means were:

| Metric | Historical macro mean |
| --- | ---: |
| F1 | 0.6898 |
| MCC | 0.4443 |
| Balanced accuracy | 0.7307 |
| ROC AUC | 0.8562 |
| PR AUC | 0.7558 |
| Precision | 0.6241 |
| Recall | 0.8222 |

Its `baseline_macro_project_metrics` field describes a training-majority dummy
predictor. Its neural model results are under `model_macro_project_metrics`.

The refreshed collection has six projects, different retained class coverage,
JavaParser AST/dependency extraction and strict bytecode CFG checks. Comparing
its macro scores with this twelve-project run would mix model and dataset changes.
Use the refreshed baseline for subsequent matched experiments.
