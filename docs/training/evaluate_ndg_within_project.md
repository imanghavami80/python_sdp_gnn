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
5. **Selection:** keep an exponential moving average (EMA, decay 0.9) of the NDG/fusion
   weights and select the averaged state with the lowest validation loss, from epoch 10
   onward, with patience and minimum improvement. Cluster models save the matching
   centroid state. There is no retraining on train+validation after selection.
   `--selection loss --min-epochs 1` restores the original rule.
6. **Threshold:** a fixed 0.5, which matches the class-balanced loss.
   `--threshold val_f1` restores the original rule (maximize validation F1).
   See [step 3](../../experiments/devseeds_step3_selection.md) for why the defaults changed.
7. **Test:** evaluate the selected checkpoint/threshold on held-out class labels.
   Test labels are hidden from training/model-selection code, including upstream
   encoder loaders. No test-driven checkpoint or threshold selection occurs.

The protocol is **within-project transductive grouped holdout**. All graph nodes,
unlabeled features and edges are visible, including held-out ones. Training-node
NDG embeddings can therefore depend on held-out features through message passing.
This estimates prediction for known classes with withheld labels, not prediction
for an unseen future release. Direct centroid fitting/updates use training rows
only. See [cluster fusion](../features/cluster_fusion.md) for the router details.

## Default configuration

| Setting | Value |
| --- | --- |
| AST / CFG maximum epochs | 50 each |
| NDG / fusion maximum epochs | 100 |
| Patience / minimum validation-loss improvement | 10 / 0.0001 |
| NDG/fusion selection / minimum epoch / threshold | EMA (0.9) / 10 / 0.5 |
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
Deterministic PyTorch algorithms are enabled by default. The recorded experiments
used CPU. Hardware/library versions are recorded per run.

## Commands

Run [preparation](../pipeline/data_preparation.md) first. Then:

```bash
.venv/bin/python scripts/evaluate_ndg_within_project.py \
  --fusion gated --require-all-projects --device cpu --seed 43 \
  --output-dir outputs/promise/within_project/baseline_seed43

.venv/bin/python scripts/evaluate_ndg_within_project.py \
  --fusion cluster --fusion-clusters 3 --fusion-routing cluster \
  --require-all-projects --device cpu --seed 43 \
  --output-dir outputs/promise/within_project/cluster_seed43
```

Both commands train all required neural components from the prepared graphs.
Output directories must be empty. Change the directory for a new run; the above
paths already hold the reported results. `--project ant-1.7` restricts selection;
repeat `--project` to select several. `--preflight-only` checks preparation,
splits and fingerprints without fitting encoders or clusters. CLI details:

```bash
.venv/bin/python scripts/evaluate_ndg_within_project.py --help
```

Without `--output-dir`, paths are `within_project/baseline/seed_<seed>` or
`within_project/cluster/seed_<seed>` under `outputs/promise/`.

## Outputs and interpretation

| Output | Meaning |
| --- | --- |
| `run_manifest.json` | Arguments, runtime versions, stage seeds, source and input SHA-256 hashes. |
| `project_eligibility.csv` | Class support, view availability and partition sizes for every selected project. |
| `project_metrics.csv` | One row of neural and training-majority test metrics per project, epochs, threshold and timing. |
| `within_project_summary.json` | Equal-project macro mean, sample SD, median and valid-project count for each metric. |
| `all_test_node_predictions.csv` | All held-out predictions for inspection; not a pooled headline score. |
| `projects/<project>/split.csv`, `split.json` | Exact grouped membership, class counts and protocol metadata. |
| `ast_encoder.pt`, `cfg_encoder.pt`, `ndg_encoder.pt` | Selected model states; NDG checkpoint also stores scaled inputs, preprocessing, split and threshold. |
| `*_selection_history.csv` | Training/validation loss history for checkpoint selection. |
| `validation_predictions.csv`, `test_node_predictions.csv` | Probabilities and held-out decisions. |
| `file_view_embeddings.npz` | Four projected class-view matrices, masks, names and attention weights. |
| `test_node_embeddings.npy` | Final fused test embeddings. |

Cluster runs additionally save [routing diagnostics](../features/cluster_fusion.md#diagnostics).

**The current neural model scores are under `model_macro_project_metrics`.**
`majority_class_macro_project_metrics` is a dummy predictor that always selects
that project's training-majority label; it is not the gated neural baseline.
To compare clustering to baseline, read their separate output directories.

F1, Precision and Recall use defective label 1. Macro here means averaging the
per-project values, not averaging class-0 and class-1 F1. PR AUC is computed as
average precision. The summary's SD is across projects, not across repeated seeds.

See the [current result report](../../experiments/seed43_baseline_vs_cluster.md).
Future comparisons must match inputs, projects, split files and training settings;
inspect hashes rather than assuming identical data from an identical seed.

## Replay the reported checkpoints after API cleanup

The recorded seed-43 checkpoints predate the current input/configuration schema.
Their baseline/cluster model parameter tensors are unchanged. For these two runs,
select the current configuration fields and named forward inputs when loading:

```python
from dataclasses import fields
import inspect
import torch
from thesis_project.models import NDGEncoderConfig
from thesis_project.training.ndg import make_model

checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
config_keys = {field.name for field in fields(NDGEncoderConfig)}
config = NDGEncoderConfig(**{
    key: value for key, value in checkpoint["encoder_config"].items()
    if key in config_keys
})
model = make_model(config, torch.device("cpu"))
model.load_state_dict(checkpoint["model_state_dict"], strict=True)
model.eval()
input_keys = set(inspect.signature(model.encoder.forward).parameters)
inputs = {
    key: value for key, value in checkpoint["model_inputs"].items()
    if key in input_keys
}
with torch.no_grad():
    probabilities = torch.sigmoid(model(**inputs))
test_probabilities = probabilities[checkpoint["split"]["test"]]
```

Use this only with trusted local checkpoints. All twelve reported project
checkpoints were replayed after cleanup, matching saved test probabilities within
3e-8. New checkpoints use the current schema directly. Filtering fields is a
specific adaptation for these recorded runs, not a general migration guarantee
for arbitrary model versions.
