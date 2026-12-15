# Testing and verification

From the repository root:

```bash
.venv/bin/python -m pytest -q
```

## Coverage

- **Preparation:** strict labels/metrics, class/source mapping, hash-bound scope
  exclusions, dependency archive selection and checksums, stale input rejection.
- **Graph extraction:** declaration-scoped AST syntax, exceptional CFG semantics,
  non-executable view handling and typed scope-aware NDG dependencies.
- **Models:** tensor contracts, syntax/edge embeddings, graph pooling, independent
  NDG message passing, required Metrics view and exact missing-view masks.
- **Evaluation:** grouped splits, training-only preprocessing, equal-project macro
  reporting, withheld test labels and checkpoint prediction reproduction.
- **Cluster fusion:** per-view normalization, masked distances, training-only
  fitting/updates, source-file weights, expert gradients, shared initialization,
  uniform control behavior, routing artifacts and checkpoint replay.

The runner integration tests use synthetic graphs and mock upstream training.
They verify supervision boundaries and artifact behavior, not predictive quality.
Some extraction integration tests invoke Java and require JDK 17+ and the pinned
analysis libraries. Prepare tools explicitly when needed:

```bash
.venv/bin/python scripts/java_source.py --setup-tools
```

A focused model/protocol check:

```bash
.venv/bin/python -m pytest -q tests/test_ndg_encoder.py \
  tests/test_cluster_fusion.py tests/test_within_project.py tests/test_ndg_node_inputs.py
```

For real-data readiness without training:

```bash
.venv/bin/python scripts/evaluate_ndg_within_project.py \
  --preflight-only --require-all-projects --device cpu \
  --output-dir outputs/promise/runs/preflight
```

Use a fresh directory. The quality audit must pass first; preflight checks hashes,
class support, grouping and available views, but does not fit models or clusters.
For changes to input mapping, regenerate all views and rerun the audit. For model
changes, run the focused tests and check that checkpoint replay and held-out-label
isolation still pass. Passing tests say nothing about predictive quality; that
is measured with the [multi-seed runner](training/training_and_evaluation.md#several-seeds).
