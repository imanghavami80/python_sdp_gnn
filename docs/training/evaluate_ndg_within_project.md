# Within-project evaluation

`scripts/evaluate_ndg_within_project.py` trains one four-view model per project.
It uses only labeled classes from that project. Source-file groups are split approximately
60% training, 20% validation, and 20% test, with both defect classes required
in each partition. The same split is used for AST, CFG, and NDG. Ineligible
projects appear in `project_eligibility.csv` with a reason.

The current collection contains six projects and 2,979 classes. All six passed
the seed-43 baseline run. See the [baseline record](baseline_results.md) for
the fixed configuration and observed results.

## Training flow

1. Train AST and CFG encoders using training classes; choose their checkpoints by
   validation loss. Missing AST/CFG graphs are masked.
2. Derive the NDG node input from directed, typed dependencies. Scale it and
   the dataset metrics using training nodes only. Metrics are a separate view.
3. Train the NDG encoder and gated four-view fusion on the full unlabeled graph,
   using **only training labels** in the loss. Test labels are hidden from the
   training graph.
4. Choose the NDG checkpoint by validation loss and its prediction threshold
   by validation F1. Evaluate that checkpoint once on test classes.

This is **transductive** evaluation: test-class features and dependency edges are
visible, but their labels are not. It estimates prediction for known classes with
withheld labels, not future releases. The AST/CFG checkpoints are frozen during
NDG and fusion training.

## Run from scratch

First run `scripts/prepare_promise.py` as described in the [README](../../README.md), then:

```bash
.venv/bin/python scripts/evaluate_ndg_within_project.py \
  --no-ndg-structural-features --device cpu --seed 43 \
  --output-dir outputs/promise/within_project/six_project_clean_four_view_seed43
```

Use a fresh output directory for each run. `--project ant-1.7` selects one
project. `--preflight-only` checks eligibility without training, also using a
fresh directory. Optional handcrafted NDG features can be tested separately
with `--ndg-structural-features` after running
`scripts/extract_ndg_structural_features.py`.

The [cluster-fusion experiment](../features/cluster_fusion.md) uses
`--fusion cluster`, with `--fusion-routing uniform` as a matched control and
`--fusion gated` as the default baseline. It uses existing dependencies.
Centroids are fitted and updated separately from training rows in each project;
the same NDG loss trains the attention experts from the first epoch. Preflight
checks extraction and split support, without training or fitting clusters.

## Read the results

- `within_project_summary.json` contains **macro averages** under
  `model_macro_project_metrics` and `majority_class_macro_project_metrics`. Every
  completed project has equal weight. It does not contain pooled metrics.
- `project_metrics.csv` contains one test-score row per project.
- `all_test_node_predictions.csv` contains held-out class predictions. It is
  saved for audit, not for computing a pooled headline result.
- `projects/<project>/file_view_embeddings.npz` contains four aligned,
  projected class embeddings, availability masks, and learned fusion weights.
  The filename is retained for compatibility; rows are PROMISE classes.
  `test_node_embeddings.npy` contains the final fused test embeddings.
- Project folders also hold splits, AST/CFG/NDG checkpoints, validation
  histories, and the exact preprocessing parameters needed to replay a model.
- `run_manifest.json` records arguments, environment, seeds, and input hashes.
- Cluster fusion also saves `fusion_summary.json`, `fusion_assignments.csv`,
  `fusion_profiles.csv` and `fusion_routing.npz`, covering cluster support,
  soft membership, entropy and per-expert view weights. Checkpoints retain the
  selected centroids and experts for replay without refitting clusters.

The `majority_class_macro_project_metrics` section is a simple predictor that
always chooses each project's training-majority label. It is not an earlier
neural baseline. The current experiment's scores are under
`model_macro_project_metrics`.

After training, update the [baseline record](baseline_results.md) from its
summary and per-project CSV. Confirm all six projects completed and check the
valid-project counts for each metric. The current seed-43 preflight assigns
594 test classes in total; that count alone is not a model result. Compare
later runs on the same projects, source inputs, split seed and extraction
version. A single seed does not establish robustness.

Older reports used `baseline_macro_project_metrics` for the dummy predictor.
The [historical twelve-project neural baseline](../archive/four_view_baseline_12_projects.md)
used a different collection and graph extraction setup.
