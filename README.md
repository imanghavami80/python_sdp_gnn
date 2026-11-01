# Four-view software defect prediction

Within-project binary defect prediction for Java classes using **AST, CFG, NDG,
and Metrics**. Each project has its own trained model. Two fusion methods are
supported: the gated attention baseline and online cluster-routed attention.

## Pipeline

```text
PROMISE CSV + matching Java source release
  -> declared-class mapping and log1p metrics
  -> class ASTs / bytecode CFGs / project dependency graph
  -> source, bytecode and label-alignment audit
  -> source-file-grouped train / validation / test split per project
  -> train AST and CFG encoders, then freeze them
  -> train NDG encoder, Metrics projection and four-view fusion
  -> validation-selected checkpoint and threshold -> test -> macro project scores
```

NDG nodes start with a 19-value dependency signature derived from the graph.
PROMISE metrics are a separate view; they do not initialize NDG message passing.
Each class has four aligned embedding slots. A non-executable class has a masked
CFG slot, with exactly zero fusion weight. See the
[model flow](docs/features/four_view_dependency_inputs.md).

## Current data and results

The collection is **Ant 1.7, Camel 1.2, Lucene 2.4, POI 3.0, Synapse 1.2 and
Velocity 1.6**. The verified preparation contains 2,600 class samples, 2,600 ASTs,
2,350 real CFGs and 18,971 directed typed NDG edges. The remaining 250 CFG views
are verified non-executable classes, not generated placeholder graphs.
See [coverage and limitations](docs/pipeline/data_preparation.md).

The completed seed-43 experiment evaluates the same 522 test classes in both
methods, with all six projects included:

| Macro project metric | Baseline | Cluster fusion |
| --- | ---: | ---: |
| F1 | 0.6716 | **0.6963** |
| MCC | 0.4238 | **0.4662** |
| PR AUC (average precision) | 0.7235 | **0.7315** |

Cluster fusion improves F1 and MCC in five of six projects. This is a single-seed
result, not evidence of a stable multi-seed gain or a separate causal effect of
clustering versus adding fusion experts. Full results and diagnostics are in
[experiments](experiments/seed43_baseline_vs_cluster.md).

## Setup

Use Python 3.11+ and JDK 17+ with `java` and `javac` on `PATH`.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e . --no-deps
```

Put each dataset at `projects/<project>/<dataset>.csv` and its matching source
release under `projects/<project>/<dataset>/`. Inputs and generated outputs are
local and ignored by Git. Official bytecode and analysis libraries are downloaded
as needed, verified by pinned checksums and reused from `build/`.

## Prepare from scratch

```bash
.venv/bin/python scripts/prepare_promise.py --projects-root projects
```

This runs preprocessing, AST extraction, CFG extraction, NDG extraction and the
quality audit. It creates graphs, not trained neural embeddings. Confirm
`ready_for_training: true` in `outputs/promise/quality/data_quality.json`.
[Preparation details and individual commands](docs/pipeline/data_preparation.md).

## Train and evaluate

Baseline:

```bash
.venv/bin/python scripts/evaluate_ndg_within_project.py \
  --fusion gated --require-all-projects --device cpu --seed 43 \
  --output-dir outputs/promise/within_project/baseline_seed43
```

Cluster fusion:

```bash
.venv/bin/python scripts/evaluate_ndg_within_project.py \
  --fusion cluster --fusion-clusters 3 --fusion-routing cluster \
  --require-all-projects --device cpu --seed 43 \
  --output-dir outputs/promise/within_project/cluster_seed43
```

Each command trains the required AST, CFG, NDG and fusion components from the
prepared graphs. Use a fresh output directory: completed results are never
overwritten. The two directories above already contain the reported seed-43
runs; use another name or seed for a new experiment.

Read `model_macro_project_metrics` in `within_project_summary.json` for the neural
model. `majority_class_macro_project_metrics` is a training-majority dummy
predictor, not the neural baseline. Headline scores weight projects equally;
there is no pooled score. The protocol is transductive: unlabeled test features
and edges are visible, test labels are withheld.

## Documentation and checks

- [Documentation map](docs/README.md): preparation, architecture and training.
- [Cluster fusion](docs/features/cluster_fusion.md): normalization, routing,
  centroid updates and saved diagnostics.
- [Evaluation](docs/training/evaluate_ndg_within_project.md): splits, checkpoint
  selection, threshold and output contracts.
- [Experiments](experiments/README.md): measured results for the current pipeline.
- [Testing](docs/reference/testing.md): unit and integration checks.

```bash
.venv/bin/python -m pytest -q
```
