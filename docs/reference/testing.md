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
  --preflight-only --require-all-projects --device cpu --seed 43 \
  --output-dir outputs/promise/within_project/verification_seed43
```

Use a fresh directory. The quality audit must pass first; preflight checks hashes,
class support, grouping and available views, but does not fit models or clusters.
For changes to input mapping, regenerate all views and rerun the audit. For model
changes, run the focused tests and check that checkpoint replay and held-out-label
isolation still pass. Predictive results are recorded in
[experiments](../../experiments/README.md), separately from test success.

## Multi-seed experiments

`scripts/run_seeds.py` trains matched runs for several seeds and summarizes them.
Development seeds (`dev`: 17, 29, 71, 101, 2027) decide changes; final seeds
(`final`: 3, 11, 53, 97, 1009) are run once for reported numbers.

```bash
.venv/bin/python scripts/run_seeds.py run --root outputs/promise/multiseed/<name> \
  --seeds dev --models baseline cluster [-- <extra evaluator arguments>]
.venv/bin/python scripts/run_seeds.py summarize \
  --group baseline=outputs/promise/multiseed/<name>/baseline \
  --group cluster=outputs/promise/multiseed/<name>/cluster \
  --reference baseline --output experiments/<name>
```

Finished runs are skipped, so an interrupted batch can be resumed. The summary
checks that both groups used identical split files for every seed.

`--reuse-upstream-root <experiment>` loads each seed's selected AST/CFG encoders
from `<experiment>/baseline/seed_<seed>` instead of retraining them. Use it only
when a change does not touch the AST/CFG stages. Results are then identical to
retraining, and a run takes about 10 seconds per model instead of 3.5 minutes.
