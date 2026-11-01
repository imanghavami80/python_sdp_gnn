# 17 — Testing and Validation

Run `.venv/bin/python -m pytest -q` from the repository root.

The suite covers preprocessing, Java source mapping, AST/CFG extraction and
encoding, typed NDG dependencies, optional structural descriptors, masked late
fusion, source-file grouping, training-only scaling, and held-out-label isolation.
Within-project integration tests verify checkpoint prediction reproduction,
validation-controlled training and identical predictions after test-label changes.
Four-view tests verify directed dependency signatures, metrics/NDG separation,
missing-view masks, training-only scaling, saved view embeddings, macro
aggregation, and checkpoint replay.

`tests/test_cluster_fusion.py` checks normalization, missing-view masks,
training-only centroid fitting/updates, source-file weights, first-step expert
gradients, shared initialization/RNG, uniform controls, test-label masking and
checkpoint replay. Its integration tests mock training and use synthetic graphs.

```bash
.venv/bin/python -m pytest -q tests/test_cluster_fusion.py
```

For a real-data eligibility check without training:

```bash
.venv/bin/python scripts/evaluate_ndg_within_project.py \
  --project ant-1.7 --preflight-only --no-ndg-structural-features \
  --device cpu --seed 43 \
  --output-dir outputs/promise/within_project/verification_preflight
```

Use a fresh output directory. Check source-file split membership, class counts
and view availability. The preparation audit must pass before using the new
JavaParser graphs. The Java frontend integration tests require JDK 17+ and
the pinned libraries from `scripts/java_source.py --setup-tools`. See [the evaluation guide](../training/evaluate_ndg_within_project.md).

At the current preparation checkpoint, 85 tests passed and the saved seed-43
preflight reported six eligible projects and zero ineligible projects. These
checks did not train a model. The subsequent completed seed-43 experiment is
reported separately in the [baseline record](../training/baseline_results.md).
