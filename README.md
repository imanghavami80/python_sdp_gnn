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
  -> validation-selected checkpoint (EMA, >= 10 epochs), threshold 0.5 -> test -> macro project scores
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

Final results on five held-out seeds (3, 11, 53, 97, 1009), fixed in advance and
run once after all design decisions were made on separate development seeds.
Each value is the mean over seeds of the equal-weight mean over the six projects:

| Metric | Baseline (gated fusion) | Cluster fusion | Uniform-routing control |
| --- | ---: | ---: | ---: |
| F1 | 0.6458 | **0.6471** | 0.6456 |
| MCC | 0.3804 | **0.3830** | 0.3811 |
| PR AUC (average precision) | **0.6906** | 0.6889 | 0.6893 |
| ROC AUC | **0.7777** | 0.7765 | 0.7763 |

Cluster fusion performs on par with the baseline: the F1 and MCC gains are far
smaller than the seed-to-seed spread (SD about 0.02–0.04). See the
[final report](experiments/step10_final_results.md) and the
[experiment log](experiments/README.md) for every tested change.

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

One seed of the baseline and of cluster fusion:

```bash
.venv/bin/python scripts/evaluate_ndg_within_project.py \
  --fusion gated --require-all-projects --device cpu --seed 3 \
  --output-dir outputs/promise/runs/baseline_seed3

.venv/bin/python scripts/evaluate_ndg_within_project.py \
  --fusion cluster --fusion-clusters 3 --fusion-routing cluster \
  --require-all-projects --device cpu --seed 3 \
  --output-dir outputs/promise/runs/cluster_seed3
```

Reproduce the final results (15 runs, about 1–2 hours on CPU) and their table:

```bash
.venv/bin/python scripts/run_seeds.py run --root outputs/promise/final \
  --seeds final --models baseline cluster cluster_uniform
.venv/bin/python scripts/run_seeds.py summarize --reference baseline \
  --group baseline=outputs/promise/final/baseline \
  --group cluster=outputs/promise/final/cluster \
  --group cluster_uniform=outputs/promise/final/cluster_uniform \
  --output experiments/final_seeds
```

Each command trains the required AST, CFG, NDG and fusion components from the
prepared graphs. Use a fresh output directory: completed results are never
overwritten.

Open `summary.md` in the output directory: it shows the test scores of every
project and their mean. Headline scores weight projects equally; there is no
pooled score. [All output files](docs/training/evaluate_ndg_within_project.md#outputs-and-interpretation). The protocol is transductive: unlabeled test features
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
