# Experiments

Measured results for the current six-project four-view pipeline. All headline
scores are equal-project macro averages; model and protocol documentation lives
in [docs](../docs/README.md).

| Experiment | Baseline macro F1 | Cluster macro F1 | Scope |
| --- | ---: | ---: | --- |
| **[Step 10: final seeds 3, 11, 53, 97, 1009](step10_final_results.md)** | **0.6458** | **0.6471** | Held-out seeds, run once; uniform-routing control 0.6456. Headline result. |
| [Seed 43: baseline versus cluster fusion](seed43_baseline_vs_cluster.md) | 0.671629 | 0.696273 | Six projects, identical held-out samples, one seed. |
| [Step 1: current code, 5 development seeds](devseeds_step1_current.md) | 0.6441 | 0.6401 | Six projects, seeds 17, 29, 71, 101, 2027. |
| [Step 3: EMA selection, 0.5 threshold, min. 10 epochs](devseeds_step3_selection.md) | 0.6679 | 0.6722 | Same seeds; new default selection rules. |
| [Step 4: 5-member NDG/fusion ensemble (removed)](devseeds_step4_ensemble.md) | 0.6700 | 0.6689 | Same seeds; better PR/ROC AUC, rejected for F1; option removed. |
| [Step 6: clustering candidates A, B, D](devseeds_step6_clustering.md) | 0.6679 | best candidate 0.6676 | Same seeds; no candidate beats the baseline (options removed); original cluster router 0.6722. |
| [Step 7a: encoder options](devseeds_step7a_encoders.md) | 0.6679 | 0.6722 | Same seeds; pooling, AST LayerNorm and reverse CFG edges all rejected; options removed. |
| [Step 8: NDG inputs (metrics in NDG, edge counts)](devseeds_step8_ndg_inputs.md) | 0.6679 | 0.6722 | Same seeds; both options rejected (removed); for-loop fix changes no tensor. |

Decisions were made only on the development seeds (17, 29, 71, 101, 2027); the
final seeds were run once at the end. On them, cluster fusion matches the
baseline within seed-to-seed variation. The seed-43 row is the earlier single-seed
result with the old training rules; it is kept for history. Reports must record datasets, splits, seeds, selection rules, run paths and
limitations. Generated graphs/checkpoints are ignored by Git; retain their
output folders separately.

[Persian seed-43 audit and training review](../docs/reports/clustering_seed43_fa.md)
adds independently recomputed statistics and a uniform-routing control.
The audit script (`scripts/audit_seed43_results.py`) and the seed-43 run folders were
removed in the 2026-12-14 cleanup; the script remains in Git history and its output
is kept in `seed43_audit.json`.
