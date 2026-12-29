# Training and within-project evaluation

**Entry point:** `scripts/evaluate_ndg_within_project.py`.
One independent model is trained for each selected project; data from different
projects are not pooled for training or clustering.

## Split and supervision

`split_files` in `src/thesis_project/training/within_project.py` creates an
approximately 60/20/20 train/validation/test split of resolved source-file groups.
Classes sharing a file always remain together. A mixed-label file is stratified
as defective if any of its class rows is defective. Each partition must contain
both classes; at least three source groups per class are required. Actual class
fractions can differ slightly from group fractions.

The same class split is used by every view. Preflight also requires both classes
in the available AST/CFG training and validation graphs. `--require-all-projects`
stops before training if a selected project is ineligible.

## Training stages

1. **AST:** fit the GIN classifier on training ASTs; select the checkpoint by
   validation loss. Encode all available class ASTs with that checkpoint.
2. **CFG:** repeat using the edge-aware GATv2 classifier on real CFGs. Zero-fill
   unavailable embeddings and keep their availability mask false.
3. **Prepare NDG inputs:** derive 19 dependency coordinates from forward edges;
   add separately typed inverse edges for message passing. Impute Metrics from
   training medians and standardize Metrics and dependency signatures using
   training-only statistics. Save those parameters in the checkpoint.
4. **NDG and fusion:** freeze AST/CFG. Jointly train the NDG GAT, per-view
   projections, fusion and binary head using training nodes' labels. Weighted
   binary cross entropy uses the training clean/defective ratio as positive weight.
   AdamW and gradient clipping at norm 5 are used for this stage.
5. **Selection:** keep an exponential moving average (EMA, decay 0.9 per step) of
   the NDG/fusion weights and select the averaged state with the lowest validation
   loss, from epoch 50 onward, with patience and minimum improvement. The average
   smooths the noisy validation curve of these small projects, and the minimum
   stops a model from being chosen after only a few updates. Cluster models save
   the centroids of the selected step. There is no retraining on train+validation.
   Alternatives: `--selection loss` (raw validation loss) or `smoothed`, and
   `--min-epochs N`.
6. **Random Forest blend:** the final probability is
   `(1 - a) * p_model + a * p_rf`, with `a` chosen on the validation classes
   (see [Random Forest hybrid](#random-forest-hybrid)). `--no-rf-blend` keeps
   the model's own probability.
7. **Threshold:** a fixed 0.5, which matches the class-balanced loss.
   `--threshold val_f1` (with `--no-rf-blend`) instead picks the threshold that
   maximizes validation F1.
8. **Test:** evaluate the selected checkpoint/threshold on held-out class labels.
   Test labels are hidden from training/model-selection code, including upstream
   encoder loaders. No test-driven checkpoint or threshold selection occurs.

The protocol is **within-project transductive grouped holdout**. All graph nodes,
unlabeled features and edges are visible, including held-out ones. Training-node
NDG embeddings can therefore depend on held-out features through message passing.
This estimates prediction for known classes with withheld labels, not prediction
for an unseen future release. Direct centroid fitting/updates use training rows
only. See [cluster fusion](../model/cluster_fusion.md) for the router details.

## Default configuration

| Setting | Value |
| --- | --- |
| AST / CFG maximum epochs | 50 each |
| NDG / fusion maximum epochs | 100 |
| Patience / minimum validation-loss improvement | 10 / 0.0001 |
| NDG/fusion selection / minimum epoch / threshold | EMA (0.9) / 50 / 0.5 |
| Learning rate / weight decay | 0.001 / 0.0001 |
| Hidden / embedding width | 128 / 128 |
| AST / CFG / NDG layers | 3 / 3 / 2 |
| GAT heads | 4 |
| Dropout / attention dropout | 0.2 / 0.15 |
| AST / CFG batch size | 32 / 32 |
| Cluster count / temperature / momentum | 3 / 0.2 / 0.8 |

The CLI defaults to seed 43. Invalid optimizer/stopping settings are rejected
before data loading. All stages stop explicitly on non-finite losses or gradient
norms, before applying an invalid optimizer update.

`--seed 43` uses split/AST seed 43, CFG seed 1043 and NDG seed 2043.
Deterministic PyTorch algorithms are enabled by default. Hardware and library
versions are recorded in each run's manifest.

## Commands

Run [preparation](../data/preparation.md) first. Then:

```bash
.venv/bin/python scripts/evaluate_ndg_within_project.py \
  --fusion gated --require-all-projects --device cpu --seed 3 \
  --output-dir outputs/promise/runs/baseline_seed3

.venv/bin/python scripts/evaluate_ndg_within_project.py \
  --fusion cluster --fusion-clusters 3 --fusion-routing cluster \
  --require-all-projects --device cpu --seed 3 \
  --output-dir outputs/promise/runs/cluster_seed3
```

Both commands train all required neural components from the prepared graphs.
Output directories must be empty; use a new directory for each run. `--project ant-1.7` restricts selection;
repeat `--project` to select several. `--preflight-only` checks preparation,
splits and fingerprints without fitting encoders or clusters. CLI details:

```bash
.venv/bin/python scripts/evaluate_ndg_within_project.py --help
```

Without `--output-dir`, paths are `within_project/baseline/seed_<seed>` or
`within_project/cluster/seed_<seed>` under `outputs/promise/`.

## Outputs and interpretation

Start with `summary.md`: one table of test scores per project and their mean.

```text
<run>/
├── summary.md            readable table: test scores per project + mean
├── summary.json          the same mean (and SD across projects) for scripts
├── metrics.csv           one row per project: sizes, threshold, all metrics, selected epochs, seconds
├── run_manifest.json     arguments, versions, stage seeds, data and code SHA-256, project eligibility
└── projects/<project>/
    ├── split.csv         every class with its split (train / validation / test)
    ├── predictions.csv   validation and test classes: label, probability, prediction
    ├── history.csv       per-epoch losses of the AST, CFG and NDG stages; `selected` marks the kept epoch
    ├── checkpoints/      ast.pt, cfg.pt, ndg.pt (ndg.pt also holds the inputs, so it replays predictions)
    ├── clusters.csv          cluster model only: each class's cluster, membership and four view weights
    └── cluster_summary.json  cluster model only: cluster sizes per split, mean view weights per cluster
```

| File | Meaning |
| --- | --- |
| `summary.md` | Test F1, MCC, PR AUC, ROC AUC, precision, recall and Brier score per project; the bold row is the equal-weight mean over projects. |
| `summary.json` | `mean_over_projects`, `std_over_projects` (sample SD across projects, not across seeds), skipped projects and timestamps. |
| `metrics.csv` | All ten metrics per project, the decision threshold, test class counts, selected epochs and run time. |
| `run_manifest.json` | Provenance: exact arguments, library versions, stage seeds, input and source hashes, and why any project was skipped. |
| `split.csv` | Exact grouped membership; two models with the same seed must have identical files. |
| `predictions.csv` | `prediction = probability >= threshold`. Only validation and test classes are listed; test labels were hidden during training. |
| `history.csv` | One row per epoch and stage (`ast`, `cfg`, `ndg`); explains which checkpoint was chosen. |
| `checkpoints/*.pt` | Selected model states, reused by `--reuse-upstream` and for replaying predictions. |

Cluster runs additionally save [routing diagnostics](../model/cluster_fusion.md#diagnostics).
To compare clustering to baseline, compare their separate output directories, or
use the multi-seed runner below.

F1, Precision and Recall use defective label 1. Macro here means averaging the
per-project values, not averaging class-0 and class-1 F1. PR AUC is computed as
average precision.

Comparisons must match inputs, projects, split files and training settings;
inspect hashes rather than assuming identical data from an identical seed.

## Several seeds

One seed is one random split, and scores vary noticeably between splits. Report
the mean over several seeds. `scripts/run_seeds.py` trains matched runs (same
split per seed for every model) and summarizes them. Two fixed seed sets are
built in: `dev` (17, 29, 71, 101, 2027) for deciding on changes, and `final`
(3, 11, 53, 97, 1009), run once at the end for the reported numbers, so the
reported numbers are not tuned to the seeds they are measured on.

```bash
.venv/bin/python scripts/run_seeds.py run --root outputs/promise/multiseed/<name> \
  --seeds dev --models baseline cluster cluster_uniform [-- <extra evaluator arguments>]
.venv/bin/python scripts/run_seeds.py summarize \
  --group baseline=outputs/promise/multiseed/<name>/baseline \
  --group cluster=outputs/promise/multiseed/<name>/cluster \
  --reference baseline --output outputs/promise/multiseed/<name>/summary
```

This writes `summary.md` (mean and SD over seeds, paired differences against the
reference, per-seed and per-project F1) and `summary.json`. Finished runs are
skipped, so an interrupted batch can be resumed. The summary
checks that both groups used identical split files for every seed.

With `--reference`, the summary also tests every other group against the
reference over matched (seed, project) pairs: a two-sided Wilcoxon
signed-rank test (p-values Holm-adjusted per metric across groups) and
Cliff's delta with the Romano et al. (2006) magnitudes (negligible < 0.147 ≤
small < 0.33 ≤ medium < 0.474 ≤ large). A positive delta favours the group;
for the Brier score lower counts as better.

`--reuse-upstream-root <experiment>` loads each seed's selected AST/CFG encoders
from `<experiment>/baseline/seed_<seed>` instead of retraining them. Use it only
when a change does not touch the AST/CFG stages. Results are then identical to
retraining, and a run takes about 10 seconds per model instead of 3.5 minutes.

## Classic baselines on the same splits

`scripts/classic_baselines.py` trains a Random Forest (`rf`), a Logistic
Regression (`lr`), Gaussian Naive Bayes (`nb`), an RBF SVM (`svm`) and XGBoost
(`xgb`, needs the `xgboost` package) with fixed, untuned settings
(`--models` selects a subset) on the 20 metrics of each project's training classes, using the `split.csv`
files of finished runs, and scores the test classes with threshold 0.5. It
writes the same run layout, so the classic models can be added to a multi-seed
summary:

```bash
.venv/bin/python scripts/classic_baselines.py \
  --splits-root outputs/promise/multiseed/<name>/baseline \
  --output-root outputs/promise/multiseed/<name>/classic
.venv/bin/python scripts/run_seeds.py summarize --reference baseline \
  --group baseline=outputs/promise/multiseed/<name>/baseline \
  --group rf=outputs/promise/multiseed/<name>/classic/rf \
  --group lr=outputs/promise/multiseed/<name>/classic/lr \
  --output outputs/promise/multiseed/<name>/summary_with_classic
```

## Random Forest hybrid

Two options use a Random Forest (the same forest as the
classic baseline) trained on the 20 metrics of the **training** classes
([rf_hybrid.py](../../src/thesis_project/training/rf_hybrid.py)):

- `--rf-feature` adds the forest's defect probability as one extra metrics-view
  input. Training classes get an out-of-fold probability (stratified 5-fold,
  grouped by source file, inside the training set), so no class is scored by a
  forest that saw it. Validation and test classes get the probability of a
  forest fitted on all training classes. The column is standardized with
  training statistics.
- `--rf-blend` (**on by default**; `--no-rf-blend` turns it off) replaces the
  final probability with
  `(1 - a) * p_model + a * p_rf`. The weight `a` is chosen from
  0, 0.25, 0.5, 0.75 by the lowest class-balanced log loss on the validation
  classes (ties go to the smaller weight). It requires the fixed 0.5 threshold.
- `--rf-feature` is off by default.

With either option, `predictions.csv` gains an `rf_probability` column; with
`--rf-blend`, `metrics.csv` gains `rf_blend_weight` and `checkpoints/ndg.pt`
stores it, so the saved model plus the RF column reproduce the predictions.

## What each stage sees

| Stage | Training classes | Validation classes | Test classes |
| --- | --- | --- | --- |
| AST / CFG encoders | graphs and labels (training) | graphs and labels (epoch choice) | graphs only, encoded after training |
| Metrics scaling, RF | metrics and labels | – | – |
| NDG/fusion (transductive) | features, edges, labels | features, edges, labels (checkpoint choice) | features and edges, **no labels** |
| RF blend weight | – | labels | – |

Test labels are replaced by NaN before any training code and are read only to
score the final predictions; tests check that flipping them changes no
prediction.

## View ablation

`--views` (gated baseline only) lists the views the fusion may use, for
example `--views ndg,metrics` or `--views cfg`. Left-out views are masked the
same way as a missing CFG, so they get weight zero and cannot change any
prediction. The default is all four views.

The clustering ablation compares the three fusions on the same seeds and
encoders: `baseline` (one shared gate), `cluster` (cluster-routed experts) and
`cluster_uniform` (the same experts with equal routes, no clusters). Each is
scored with and without the RF blend. The network's own probability can come
from a `--no-rf-blend` run. It can also be recovered from a blended run as
`(probability - a * rf_probability) / (1 - a)`, using `rf_blend_weight` from
`metrics.csv`. The network is trained the same way with or without the blend,
so both routes give the same scores.

## Analyses of finished runs

[scripts/view_analysis.py](../../scripts/view_analysis.py) reads saved
checkpoints and predictions and trains nothing:

- `missing-cfg --run baseline=<root> [--run cluster=<root>] --output <path>`:
  test scores for classes with and without a CFG (test classes pooled per
  seed), for the final probability, the GNN alone and the Random Forest alone.
- `cluster-assumption --root <baseline root> [--clusters 3] --output <path>`:
  how much of the per-class view-weight variance K-means clusters of the
  router's descriptors explain (eta squared), against random clusters and
  against K-means on the view weights themselves.

## Replay a saved model

`checkpoints/ndg.pt` holds the selected model and its exact inputs, so test
probabilities can be recomputed without retraining (trusted local files only):

```python
import torch
from thesis_project.models import NDGEncoderConfig
from thesis_project.training.ndg import make_model

checkpoint = torch.load(path, map_location="cpu", weights_only=False)
model = make_model(NDGEncoderConfig(**checkpoint["encoder_config"]), torch.device("cpu"))
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
with torch.no_grad():
    probabilities = torch.sigmoid(model(**checkpoint["model_inputs"]))
test_probabilities = probabilities[checkpoint["split"]["test"]]
```
