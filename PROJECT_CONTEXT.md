# Project context: four-view GNN software defect prediction

Give this file to anyone (or any AI agent) who needs to understand the project
quickly. It explains the idea, the data, the pipeline, the model and the rules
of the work. Details are in [docs/README.md](docs/README.md).

## 1. The idea in one paragraph

This is a master's thesis project on **software defect prediction**: given a
Java class, predict whether it is defective (has at least one bug) or clean.
Each class is described from **four views**: its syntax tree (**AST**), its
control-flow graph (**CFG**), its position in the project's dependency graph
(**NDG**, network dependency graph) and its 20 classic code **metrics**. Each
graph view is processed by **its own GNN**. The four resulting vectors are
combined by attention-based **fusion**. **Clustering** is used inside the
fusion: classes are clustered and each cluster gets its own fusion "expert", so
different kinds of classes can weight the four views differently.

Two required parts of the design (from the thesis proposal):
- AST, CFG and NDG must each be processed by a separate GNN.
- Clustering must be used in the model. The current form is the cluster-routed
  fusion experts; many other clustering approaches were tried earlier and
  performed worse.

## 2. Data

- Source: the **PROMISE** defect repository. Six projects are used:
  Ant 1.7, Camel 1.2, Lucene 2.4, POI 3.0, Synapse 1.2, Velocity 1.6.
- 2,600 labeled Java classes in total (1,030 defective, 1,570 clean).
- Each CSV row = one class: its name, 20 metrics and a bug count.
  Label = 1 if bug count > 0.
- Metrics: wmc, dit, noc, cbo, rfc, lcom, ca, ce, npm, lcom3, loc, dam, moa,
  mfa, cam, ic, cbm, amc, max_cc, avg_cc (transformed with `log1p`).
- The matching Java **source release** and official **release bytecode** of
  each project are needed to build the graphs.
- Input layout: `projects/<project>/<dataset>.csv` + `projects/<project>/<dataset>/` (source).

## 3. Pipeline

```text
PROMISE CSV + Java source + release bytecode
  │
  │  scripts/prepare_promise.py  (runs all preparation stages below)
  ├─ preprocess_promise.py   map every CSV class to its declaration in the source; label; log1p metrics
  ├─ extract_promise_ast.py  AST per class (JavaParser)
  ├─ extract_promise_cfg.py  CFG per class (Soot, from bytecode)
  ├─ extract_promise_ndg.py  one dependency graph per project (JavaParser symbol solver)
  └─ audit_promise_data.py   checks that labels, sources and all views line up → ready_for_training
  │                          output: outputs/promise/
  │
  │  scripts/evaluate_ndg_within_project.py  (one independent model per project)
  ├─ split classes 60/20/20 → train / validation / test (classes of the same .java file stay together)
  ├─ train AST GNN on train classes → freeze → AST embedding per class
  ├─ train CFG GNN on train classes → freeze → CFG embedding per class
  ├─ train NDG GNN + metrics projection + fusion + classifier together
  ├─ choose checkpoint on validation classes; threshold 0.5
  └─ score test classes once      output: outputs/promise/<run>/summary.md
```

### The three graphs

| Graph | What it is | Nodes / edges | Tool |
| --- | --- | --- | --- |
| AST | Syntax tree of one class | Syntax nodes (179 node types, 20 features: depth, degree, operator, literal kind, child role, …) / parent→child | JavaParser |
| CFG | Control flow of all methods of one class | Bytecode statements / 11 edge types (branch true/false, goto, switch, return, throw, exception handler, …) | Soot `ExceptionalUnitGraph` |
| NDG | Dependencies between classes of one project | Labeled classes / 7 edge types: extends, implements, field type, parameter type, return type, object creation, method call | JavaParser symbol solver |

About 250 classes (interfaces, annotations) have no executable code, so they
have no CFG; their CFG view is masked (weight exactly zero), not faked.

## 4. Model

```text
AST graph  → GIN (3 layers) + attention pooling          → AST vector   ─┐
CFG graph  → edge-aware GATv2 (3 layers) + attn. pooling → CFG vector   ─┤
NDG        → relational GATv2 (2 layers) over project graph → NDG vector ─┼→ per-view projection
metrics    → projection                                  → metrics vector┘          │
                                                                   fusion attention: one weight per view
                                                                                     │
                                          weighted views concatenated → MLP → defect probability
```

- **NDG node input:** 19 dependency features per class (in/out counts per
  relation type, isolation flag, relation diversity), computed from the graph.
  Metrics are *not* the NDG node input; they are a separate fourth view.
  Inverse edges are added, so messages flow both ways.
- **Baseline fusion (`--fusion gated`):** one shared attention gate gives each
  class four weights (NDG, metrics, AST, CFG) that sum to 1.
- **Cluster fusion (`--fusion cluster`):** the main thesis model.
  1. Each project's training classes are clustered (K = 3) by their four
     projected view vectors (spherical k-means, cosine distance, missing views
     ignored).
  2. Each cluster has its own small attention "expert" that weights the four views.
  3. A class gets soft memberships to the clusters (temperature 0.2) and its
     view weights are the membership-weighted mix of the experts.
  4. Centroids are updated online from training classes after every step
     (momentum 0.8); validation/test classes never update them.
  - Control: `--fusion-routing uniform` uses the same experts with equal
    weights, to show whether the clusters themselves matter.

Code: `src/thesis_project/models/` (`ast_encoder.py`, `cfg_encoder.py`,
`ndg_encoder.py`, `cluster_fusion.py`), training in
`src/thesis_project/training/`.

## 5. Training and evaluation protocol

- **Within-project:** each project has its own model; projects are never mixed.
- **Transductive:** the whole project graph is visible, but test labels are
  hidden (set to NaN) during training, checkpoint choice and threshold choice.
- **Loss:** class-weighted binary cross entropy; AdamW, lr 0.001.
- **Checkpoint choice:** exponential moving average (0.9) of the NDG/fusion
  weights, lowest validation loss, not before epoch 10. **Threshold:** 0.5.
- **Metrics:** F1 (defective class), MCC, PR AUC, ROC AUC, precision, recall,
  Brier. A run's score = equal-weight mean over the six projects.
- **Seeds:** one seed = one random split, and results vary a lot between
  splits. Changes are decided on 5 *development* seeds (17, 29, 71, 101, 2027).
  The reported numbers come from 5 *final* seeds (3, 11, 53, 97, 1009), run
  once at the end. `scripts/run_seeds.py` runs and summarizes several seeds.

## 6. Current results (final seeds, mean over 5 seeds)

| Metric | Baseline | Cluster fusion | Uniform control |
| --- | ---: | ---: | ---: |
| F1 | 0.6458 | 0.6471 | 0.6456 |
| MCC | 0.3804 | 0.3830 | 0.3811 |
| PR AUC | 0.6906 | 0.6889 | 0.6893 |
| ROC AUC | 0.7777 | 0.7765 | 0.7763 |

Cluster fusion is on par with the baseline (differences far below the
seed-to-seed spread of about ±0.02–0.04 F1). An earlier single-seed result
(seed 43: 0.672 vs 0.696) did not hold across seeds.

Tried and **rejected** (they lowered F1 or MCC on the development seeds):
model ensembles, zero-initialized cluster experts, per-cluster classifier
heads, cluster defect-rate features, size-aware pooling, AST LayerNorm, reverse
CFG edges, metrics as NDG node input, edge-count weights. Many earlier
clustering ideas (HDBSCAN, Leiden communities, embedding clustering, metric
clusters) were also tried before and were worse than the baseline.

Known open issue: about two thirds of the selected NDG/fusion checkpoints are
the first allowed epoch (10), so training may stop too early; a better,
pre-planned selection rule is the most promising next step.

## 7. Rules for working on this project

- **Results must not go down.** A change is kept only if the mean F1 over the
  development seeds does not drop and MCC drops by at most 0.005, for both the
  baseline and the cluster model. Apply every shared change to both models.
- New ideas go behind a command-line option first, default off, so old results
  stay reproducible.
- Never use test labels for any decision; never pick seeds by their result.
- Git: one branch per step, merged into `dev` with a merge commit (`--no-ff`).
- `docs/` explains only how the code works; experiment records and old notes
  are kept locally in the git-ignored `archive/` folder.

## 8. Quick commands

```bash
# setup
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e . --no-deps

# prepare all data (needs JDK 17+)
.venv/bin/python scripts/prepare_promise.py --projects-root projects

# one run of each model
.venv/bin/python scripts/evaluate_ndg_within_project.py --fusion gated \
  --require-all-projects --device cpu --seed 3 --output-dir outputs/promise/runs/baseline_seed3
.venv/bin/python scripts/evaluate_ndg_within_project.py --fusion cluster --fusion-clusters 3 \
  --fusion-routing cluster --require-all-projects --device cpu --seed 3 \
  --output-dir outputs/promise/runs/cluster_seed3

# several seeds + comparison table
.venv/bin/python scripts/run_seeds.py run --root outputs/promise/final --seeds final \
  --models baseline cluster cluster_uniform
.venv/bin/python scripts/run_seeds.py summarize --reference baseline \
  --group baseline=outputs/promise/final/baseline --group cluster=outputs/promise/final/cluster \
  --output outputs/promise/final/summary

# tests
.venv/bin/python -m pytest -q
```
