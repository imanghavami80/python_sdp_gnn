# Four-View Software Defect Prediction

This project predicts defective Java classes **within each project** using AST,
CFG, NDG and Metrics embeddings with gated attention fusion. The NDG starts from
typed dependency descriptors; the original software metrics form a separate
view. See the [model flow](docs/features/four_view_dependency_inputs.md).

## Current status

The current dataset contains **six projects**: Ant 1.7, jEdit 4.1, Lucene 2.4,
POI 3.0, Synapse 1.2 and Xalan 2.6. Source mapping, graph extraction and the
seed-43 baseline run are complete. **All six projects completed: macro F1
0.6965, MCC 0.4611 and PR AUC 0.7961.**

Preparation retained **2,979 of 2,980 labeled classes (99.97%)**, from 2,940
Java source files. It produced 2,979 strict ASTs, 2,765 real CFGs and six NDGs
with 22,644 typed edges. The 214 classes without executable bytecode have a
masked CFG view. No AST fallback or CFG placeholder was generated.

The [data preparation report](docs/pipeline/data_preparation.md) records the
per-project counts, exclusions and remaining data limitations. The
[baseline record](docs/training/baseline_results.md) holds the current experiment
configuration, observed results and limitations.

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

The first run is complete. Its command was:

```bash
.venv/bin/python scripts/evaluate_ndg_within_project.py \
  --no-ndg-structural-features --device cpu --seed 43 \
  --output-dir outputs/promise/within_project/six_project_clean_four_view_seed43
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
