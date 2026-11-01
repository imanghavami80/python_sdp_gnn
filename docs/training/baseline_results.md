# Six-project four-view baseline

**Collection changed:** current preparation replaces jEdit/Xalan with Camel/Velocity.
The results below describe the previous collection. A new matched baseline is
pending; see the [current preparation](../pipeline/data_preparation.md).

**Status: completed, 2026-10-30.** All six projects completed with no skips.
The seed-43 run evaluated 594 held-out classes and took approximately
4 minutes 22 seconds. This is the earlier collection's neural baseline, not a measured result for the current inputs.

## Fixed configuration

| Item | Configuration |
| --- | --- |
| Projects | Ant 1.7, jEdit 4.1, Lucene 2.4, POI 3.0, Synapse 1.2, Xalan 2.6 |
| Prediction unit | Source-mapped PROMISE class; classes sharing a file stay together |
| Retained data | 2,979 classes in 2,940 Java files |
| Views | AST, CFG, NDG, Metrics |
| Fusion | Learned attention gate over available views |
| Clustering / optional structural augmentation | Neither is used |
| Evaluation | Within-project, transductive, grouped approximately 60/20/20 holdout |
| Seed / device | 43 / CPU |
| Reporting | Equal-project macro averages and per-project scores |

AST and CFG encoders are trained on the training partition and selected by
validation loss, then frozen. The NDG encoder, Metrics projection and fusion
are trained next. Validation loss selects their checkpoint; validation F1
selects the prediction threshold. Test labels are withheld from training and
selection. The 214 non-executable classes retain their other views with CFG
masked. See the [preparation report](../pipeline/data_preparation.md).

```bash
.venv/bin/python scripts/evaluate_ndg_within_project.py \
  --no-ndg-structural-features --device cpu --seed 43 \
  --output-dir outputs/promise/within_project/six_project_clean_four_view_seed43
```

## Observed results

These are equal-project macro means; predictions are not pooled.

| Metric | Mean |
| --- | ---: |
| F1 | 0.6965 |
| MCC | 0.4611 |
| Balanced accuracy | 0.7281 |
| ROC AUC | 0.8523 |
| PR AUC | 0.7961 |
| Precision | 0.6288 |
| Recall | 0.7985 |

| Project | Test classes | F1 | MCC | Precision | Recall | ROC AUC | PR AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ant 1.7 | 149 | 0.5075 | 0.3647 | 0.5000 | 0.5152 | 0.8443 | 0.6221 |
| jEdit 4.1 | 60 | 0.6667 | 0.5330 | 0.6000 | 0.7500 | 0.8935 | 0.7026 |
| Lucene 2.4 | 70 | 0.8043 | 0.4649 | 0.7255 | 0.9024 | 0.8259 | 0.8714 |
| POI 3.0 | 88 | 0.8448 | 0.5487 | 0.8167 | 0.8750 | 0.8627 | 0.9193 |
| Synapse 1.2 | 51 | 0.5882 | 0.3235 | 0.4412 | 0.8824 | 0.8304 | 0.7949 |
| Xalan 2.6 | 176 | 0.7676 | 0.5320 | 0.6893 | 0.8659 | 0.8572 | 0.8664 |

All projects show useful ranking, but error tradeoffs differ. Ant detects
17 of 33 defective test classes and misses 16. Synapse detects 15 of 17,
but incorrectly flags 19 of 34 clean classes. The decision thresholds were
already selected by validation F1. These observations motivate investigating
local prediction errors; they do not establish miscalibration or show that
clustering will improve prediction.

The preparation audit establishes source/graph alignment and coverage, not
independent verification of historical defect labels. The earlier clustering
results cannot all be attributed to data quality, and their twelve-project
macro scores are not a matched comparison with this run.

## Saved evidence

Read the following files from that output directory:

- `within_project_summary.json`: completion status and
  `model_macro_project_metrics` means, standard deviations and valid-project
  counts. Record F1, MCC, balanced accuracy, ROC AUC, PR AUC, precision and recall.
- `project_metrics.csv`: scores for each of the six projects.
- `project_eligibility.csv`, project `split.csv` files and `run_manifest.json`:
  verify the project set, splits, seed, preprocessing and extracted inputs.

The completed run uses 1,785 training, 600 validation and 594 test classes.

`majority_class_macro_project_metrics` is the dummy predictor based on each
project's training majority. The neural baseline is represented by
`model_macro_project_metrics`.

Future methods must use matching source inputs,
graph artifacts, project set and splits. The
[earlier twelve-project baseline](../archive/four_view_baseline_12_projects.md)
is historical context; its macro score cannot serve as a matched comparison.
A seed-43 result is an initial baseline; matched additional seeds are needed
for stronger claims.

## Additional baseline seeds

Baseline runs on seeds 17, 29, 71 and 101 are now complete alongside seed 43.
The mean of their equal-project macro F1 values is **0.67794**, with sample SD
**0.02553**; mean MCC is **0.43542**. The seed-43 numbers in this record remain
that individual run's results. See the
[matched five-seed comparison](../../MY_FOLDER/cluster_fusion_multiseed_results.md)
for per-seed values and the cluster-fusion experiment, which did not improve
mean F1/MCC.
