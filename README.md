# Four-View Software Defect Prediction

This project predicts defective Java classes **within each project** using AST,
CFG, NDG and Metrics embeddings with gated attention fusion. The NDG starts from
typed dependency descriptors; the original software metrics form a separate
view. See the [model flow](docs/features/four_view_dependency_inputs.md).

## Current status

The current collection contains Ant 1.7, Camel 1.2, Lucene 2.4, POI 3.0,
Synapse 1.2 and Velocity 1.6. Preparation and seed-43 preflight passed on
2026-11-01; no neural experiment has been run on this updated collection.

There are 2,600 mapped classes, 2,600 real ASTs, 2,350 real CFGs and six NDGs
with 18,971 typed edges. The 250 verified non-executable classes have a masked
CFG view. No AST fallback or CFG placeholder was produced. All mapped classes
have official release bytecode. Camel's 18 documented scope exclusions remain
visible in raw coverage; see the [preparation report](docs/pipeline/data_preparation.md)
and [repair results](MY_FOLDER/data_preparation_repair_results.md).

The [earlier six-project baseline](docs/training/baseline_results.md) included
jEdit and Xalan. Its scores do not describe the current Camel/Velocity collection.

## Setup and preparation

Use Python 3.11+ and JDK 17+ with `java` and `javac` on `PATH`.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e . --no-deps
.venv/bin/python scripts/prepare_promise.py --projects-root projects
```

The input layout is `projects/<project>/<dataset>.csv` plus the matching source
tree at `projects/<project>/<dataset>/`. Preparation downloads checksum-verified
analysis libraries and release JARs as needed. Subsequent runs reuse the cache.
JavaParser handles declared-class mapping, ASTs and dependency resolution; Soot
extracts exception-aware CFGs from real bytecode.

Read `outputs/promise/quality/data_quality.md` after preparation. Its JSON report
must confirm readiness; the evaluator checks audited input and source hashes.

## First baseline experiment

After preparation, establish the first baseline for these updated inputs:

```bash
.venv/bin/python scripts/evaluate_ndg_within_project.py \
  --no-ndg-structural-features --device cpu --seed 43 \
  --output-dir outputs/promise/within_project/repaired_six_project_four_view_seed43
```

This trains the AST and CFG encoders, then the NDG encoder, Metrics projection
and four-view fusion within each project. Clustering and optional structural
augmentation are absent from this baseline. The evaluator requires a fresh
result directory. `--preflight-only` checks eligibility without training.

PROMISE records are **classes**, and several can share one source file. Those
classes stay together in the approximately 60/20/20 training/validation/test
split. The full unlabeled project graph is visible; only training labels enter
the loss. Validation selects checkpoints and the decision threshold.

## Reading results

Use `model_macro_project_metrics` in `within_project_summary.json` for the
experiment's results: each completed project receives equal weight. The
`majority_class_macro_project_metrics` section is a training-majority dummy
predictor. Results are reported as macro project averages without pooled scores.

`project_metrics.csv` gives per-project scores. Each project also saves
`file_view_embeddings.npz`: despite its retained filename, it contains aligned
**class** embeddings, view masks and fusion weights. See the
[evaluation guide](docs/training/evaluate_ndg_within_project.md).

Earlier twelve-project results are retained in the
[historical baseline record](docs/archive/four_view_baseline_12_projects.md).
Their project set and graph inputs differ from this collection. Establish the
matching baseline for any changed inputs; compare methods on matching seeds.

See the [documentation map](docs/README.md) for the complete flow.

## Cluster-routed fusion experiment

The implemented experiment uses [online cluster-routed fusion](docs/features/cluster_fusion.md).
Soft membership in per-project training clusters mixes three compact attention
experts, each learning how to combine NDG, Metrics, AST and CFG. No dataset
columns are added. On the previous collection, the [five-seed analysis](MY_FOLDER/cluster_fusion_multiseed_results.md)
does not confirm the initial seed-43 gain: mean macro F1 is 0.6721 for cluster
fusion versus 0.6779 for baseline, and MCC is 0.4330 versus 0.4354.
The original baseline remains the reference. Uniform routing was tested only
on seed 43.

```bash
.venv/bin/python scripts/evaluate_ndg_within_project.py \
  --fusion cluster --fusion-clusters 3 --no-ndg-structural-features \
  --require-all-projects --device cpu --seed 43 \
  --output-dir outputs/promise/within_project/repaired_six_project_cluster_fusion_seed43
```

Use `--fusion-routing uniform` with `--fusion cluster` in a separate directory
for the control. The default `--fusion gated` runs the baseline. Community
context and diagnostic code have been removed; historical reports remain in
`MY_FOLDER`. No additional packages or graph preprocessing are required.
