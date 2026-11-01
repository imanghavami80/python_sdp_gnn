# Training utilities

The current experiment uses six prepared projects. Its seed-43 baseline training
run completed; see the [baseline record](baseline_results.md).

`src/thesis_project/training/within_project.py` creates grouped splits, fits
training-only scaling, and trains on labeled training classes while the full
dependency graph is visible. Validation loss selects a checkpoint; validation
F1 selects its decision threshold.

`src/thesis_project/training/ndg.py` holds the four-view graph tensors, binary
metrics, and model-input helpers. The complete experiment is run by
`scripts/evaluate_ndg_within_project.py`; see the
[evaluation guide](evaluate_ndg_within_project.md).

Current JavaParser NDGs require a successful preparation audit. Input and
source hashes are checked before training. The full unlabeled graph can be
visible, but test labels are hidden; AST/CFG checkpoints are selected on
validation data and then frozen. Metrics remain a separately learned view.

Optional cluster fusion is initialized before the first NDG step from the
training classes' four projected embeddings. `initialize_fusion` gives each
source file equal fitting weight. `train_masked` updates centroid buffers after
each optimizer step using training rows only; validation then evaluates that
exact state. The same defect loss trains the attention experts and base model.
Selected checkpoints save centroids alongside weights. See
[the experiment guide](../features/cluster_fusion.md).
