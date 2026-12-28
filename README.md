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
  -> validation-selected checkpoint (EMA, >= 50 epochs)
  -> blend with a training-only Random Forest (weight chosen on validation), threshold 0.5 -> test -> macro project scores
```

NDG nodes start with a 19-value dependency signature derived from the graph.
PROMISE metrics are a separate view; they do not initialize NDG message passing.
Each class has four aligned embedding slots. A non-executable class has a masked
CFG slot, with exactly zero fusion weight. See the
[model overview](docs/model/overview.md).

## Current data and results

The collection is **Ant 1.7, Camel 1.2, Lucene 2.4, POI 3.0, Synapse 1.2 and
Velocity 1.6**. The verified preparation contains 2,600 class samples, 2,600 ASTs,
2,350 real CFGs and 18,971 directed typed NDG edges. The remaining 250 CFG views
are verified non-executable classes, not generated placeholder graphs.
See [coverage and limitations](docs/data/preparation.md).

Final results on five held-out seeds (3, 11, 53, 97, 1009), fixed in advance and
run once after all design decisions were made on separate development seeds
(17, 29, 71, 101, 2027). Each value is the mean over seeds of the equal-weight
mean over the six projects. All models use the same splits.

| Model | F1 | MCC | PR AUC | ROC AUC | Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Four-view GNN, shared gated fusion + RF blend** | **0.6719** | **0.4513** | **0.7405** | **0.8148** | **0.1638** |
| Four-view GNN, cluster fusion (K = 3) + RF blend | 0.6685 | 0.4431 | 0.7384 | 0.8147 | 0.1645 |
| Four-view GNN, uniform-routing control + RF blend | 0.6672 | 0.4400 | 0.7363 | 0.8118 | 0.1664 |
| Random Forest (metrics) | 0.6460 | 0.4283 | 0.7218 | 0.8017 | 0.1649 |
| XGBoost (metrics) | 0.6411 | 0.4103 | 0.7110 | 0.7930 | 0.1819 |
| Logistic Regression (metrics) | 0.6297 | 0.3687 | 0.6779 | 0.7653 | 0.1949 |
| Gaussian Naive Bayes (metrics) | 0.6144 | 0.3545 | 0.6562 | 0.7402 | 0.2610 |
| RBF SVM (metrics) | 0.5712 | 0.3457 | 0.6782 | 0.7688 | 0.1781 |

Wilcoxon signed-rank tests over the 30 (seed, project) pairs, Holm-adjusted:
XGBoost, Logistic Regression, Naive Bayes and SVM are significantly worse than
the gated model on F1, MCC, PR AUC and ROC AUC (p ≤ 0.04). The Random Forest is
significantly worse on PR AUC (p = 0.02); its lower F1 (p = 0.09) and MCC
(p = 0.21) are not significant. Cluster fusion and the uniform control do not
differ significantly from the gated model (negligible effect sizes).

**Clustering ablation** (F1 / MCC). Without the blend, the scores are the
network's own probabilities:

| Fusion | Without RF blend | With RF blend |
| --- | ---: | ---: |
| Shared gate (no clusters) | 0.6566 / 0.4173 | **0.6719 / 0.4513** |
| Cluster-routed experts, K = 3 | **0.6571** / 0.4131 | 0.6685 / 0.4431 |
| Same experts, uniform routing (no clusters) | 0.6432 / 0.3918 | 0.6672 / 0.4400 |

With the same experts, routing by cluster beats uniform routing on every seed
without the blend (F1 +0.014, MCC +0.021, p ≈ 0.005), so the clusters carry real
information. Routing brings the experts back to the level of one shared
gate, but not above it. With the blend, the three fusions are statistically equal.
The number of clusters was checked on the development seeds. K = 2 to 6 all
stay within about 0.6 F1 points of the shared gate, none significantly different.
The validation loss cannot tell them apart, so the pre-declared K = 3 is kept.

**View ablation** (gated model, F1 / MCC):

| Views | Without RF blend | With RF blend |
| --- | ---: | ---: |
| All four | **0.6566 / 0.4173** | **0.6719 / 0.4513** |
| NDG only | 0.6319 / 0.3809 | – |
| Metrics only | 0.6396 / 0.3842 | – |
| AST only | 0.6251 / 0.3441 | – |
| CFG only | 0.5956 / 0.2796 | – |
| All minus NDG | 0.6448 / 0.3974 | 0.6560 / 0.4285 |
| All minus metrics | 0.6485 / 0.4072 | 0.6646 / 0.4406 |
| All minus AST | 0.6403 / 0.3903 | 0.6576 / 0.4286 |
| All minus CFG | 0.6583 / 0.4153 | 0.6715 / 0.4435 |

The four views together beat every single view, and removing NDG or AST
costs the most. CFG adds little on these seeds. No single leave-one-out
difference is significant after Holm correction. The RF blend adds about 1.5 F1
points, and without it the network alone is still above the Random Forest.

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
[Preparation details and individual commands](docs/data/preparation.md).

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

Reproduce the final model table (about 2–3 hours on CPU):

```bash
R=outputs/promise/final
.venv/bin/python scripts/run_seeds.py run --root $R --seeds final --models baseline
.venv/bin/python scripts/run_seeds.py run --root $R --seeds final \
  --models cluster cluster_uniform --reuse-upstream-root $R
.venv/bin/python scripts/classic_baselines.py --splits-root $R/baseline --output-root $R/classic
.venv/bin/python scripts/run_seeds.py summarize --reference baseline \
  --group baseline=$R/baseline --group cluster=$R/cluster --group uniform=$R/cluster_uniform \
  --group rf=$R/classic/rf --group xgb=$R/classic/xgb --group lr=$R/classic/lr \
  --group nb=$R/classic/nb --group svm=$R/classic/svm --output $R/summary
```

Each ablation row is one more `run` on the baseline, with the evaluator options
after `--`. For example, AST only without the blend:

```bash
.venv/bin/python scripts/run_seeds.py run --root $R/ablation/only_ast --seeds final \
  --models baseline --reuse-upstream-root $R -- --no-rf-blend --views ast
```

The cluster and uniform scores without the blend can come from the same runs:
`predictions.csv` stores the RF probability and `metrics.csv` the blend weight.
They can also come from a `--no-rf-blend` run.

Each command trains the required AST, CFG, NDG and fusion components from the
prepared graphs. Use a fresh output directory: completed results are never
overwritten.

Open `summary.md` in the output directory: it shows the test scores of every
project and their mean. Headline scores weight projects equally; there is no
pooled score. [All output files](docs/training/training_and_evaluation.md#outputs-and-interpretation).
The protocol is transductive: unlabeled test features
and edges are visible, test labels are withheld.

## Documentation and checks

[PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) describes the research idea in one file
(problem, gap, proposed method, clustering idea, evaluation and findings).

[docs/README.md](docs/README.md) explains the whole flow in one picture and lists
every document in reading order: data preparation, the three graph extractions,
the AST/CFG/NDG encoders, fusion and cluster fusion, training and evaluation,
and testing.

```bash
.venv/bin/python -m pytest -q
```
