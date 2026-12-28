# Cluster fusion: online cluster-routed attention

**Implementation:** `src/thesis_project/models/cluster_fusion.py`, integrated by
`models/ndg_encoder.py`, `training/within_project.py` and
`scripts/evaluate_ndg_within_project.py`.

## Purpose

Classes with similar four-view representations may benefit from similar fusion
strategies. For each project separately, soft cluster memberships route each
class to a mixture of compact attention experts. Each expert learns how to
weight NDG, Metrics, AST and CFG for that class. The shared fusion projection
then consumes the four weighted slots.

```text
four embeddings -> independent projections -> shared attention scores
                            |                         |
                normalized routing vectors    three attention experts
                            |                         |
                   soft cluster memberships ---------+
                                                      |
                                               mixed view weights
                                                      |
                                      weighted-slot concatenation -> classifier
```

The hypothesis is about useful fusion groups, not groups with pure defect
labels. No new dataset columns or clustering auxiliary loss are introduced.

## Initialization and normalization

AST/CFG encoders are trained first and then frozen. Before the first NDG/fusion
optimizer step, obtain the project's training classes' four projected vectors.
The NDG and fusion projections are still untrained at this point; clustering
starts from an initializer and follows their learning.

Normalize each available view independently to unit L2 norm. For K-means++
initialization, concatenate zero-masked view blocks and divide by the square
root of the number of available views. This equalizes total routing-vector norm.
Use 20 restarts and the experiment seed, then refine assignments for up to ten
iterations using the masked cosine geometry used by the actual router.

Unavailable views do not contribute to a class/centroid similarity or that
view's centroid mean. Each source file has total fitting weight one across its
class rows; files declaring more classes do not dominate centroid fitting.

The default is **K=3**. It is fixed before test evaluation, not selected by
Silhouette. The code does not sweep K=2, 3 and 4 automatically.

## Soft routing and fusion

For class `i`, cluster/expert `k`, and view `v`:

```text
s_ik  = mean cosine similarity over views shared by class i and centroid k
q_ik  = softmax_k(s_ik / temperature)
a_ikv = softmax_v(shared_gate(z_iv)
                 + dot(query_kv, LayerNorm(z_iv)) / sqrt(width) + bias_kv)
w_iv  = sum_k(q_ik * a_ikv)
f_i   = shared_fusion_MLP(concat_v(w_iv * z_iv))
```

`z` is the projected view including its learned view identity. Missing views
receive exactly zero attention. Expert attention and final view weights each
sum to one across available views. Each expert's scores are input-dependent,
not a fixed four-number table. Memberships are distance-based weights, not
calibrated probabilities of a view being correct.

At width 128 and K=3, the router adds 1,548 trainable query/bias parameters and
stores 1,536 centroid coordinates as buffers. Shared projections and output
layers are retained. Optional router initialization preserves the random state
used to initialize shared parameters and the classifier for a matched seed.

## Online updates and training boundary

After every optimizer step, recompute projected training embeddings in evaluation
mode. Assign each training class to its nearest centroid and compute source-file-
weighted means per available view. Update centroid vectors with momentum 0.8,
then renormalize. Keep the previous vector for a view with no observed assigned
training members. Centroid IDs stay attached to their experts.

Routing vectors are detached and centroid updates use no gradients. The ordinary
training defect loss learns encoders/projections and expert attention. Centroids
are updated from training rows only; validation/test rows are never direct
fitting observations. The underlying NDG is transductive, so held-out unlabeled
features may still influence training-node embeddings through graph edges.

Checkpoint selection is the same as for the baseline (validation loss of the
EMA-averaged weights, from epoch 50; see
[training](../training/training_and_evaluation.md)). The saved checkpoint holds
the centroids of the selected step, and the decision threshold is 0.5.
Inference uses those saved centroids without refitting. AST and CFG encoders remain frozen throughout NDG/fusion training.

## Run and settings

After [preparation](../data/preparation.md):

```bash
.venv/bin/python scripts/evaluate_ndg_within_project.py \
  --fusion cluster --fusion-clusters 3 --fusion-routing cluster \
  --require-all-projects --device cpu --seed 3 \
  --output-dir outputs/promise/runs/cluster_seed3
```

Defaults: `--fusion-temperature 0.2`, `--fusion-momentum 0.8`. Use a fresh output
directory. `--fusion gated` selects the baseline. A control,
`--fusion cluster --fusion-routing uniform`, averages the same experts with
`1/K` routes. Comparing it with cluster routing separates the effect of the
clusters from the effect of the extra expert parameters.
Changing K or temperature requires a declared validation-based selection plan,
not choosing the best test result.

## Diagnostics

Each project folder of a cluster run has two extra files:

| File | Contents |
| --- | --- |
| `clusters.csv` | One row per class: split, dominant cluster, its membership (0–1) and the final weights of the NDG, metrics, AST and CFG views (they sum to 1). No labels. |
| `cluster_summary.json` | Initial training Silhouette and cluster counts, routing mode, selected epoch, cluster sizes per split, mean view weights per cluster on training classes, how far the weights move from the shared gate, and the number of extra parameters. |

The cluster centroids and expert parameters are stored in `checkpoints/ndg.pt`.

The saved Silhouette is **initial**, training-only cosine Silhouette on
zero-masked concatenated descriptors. It differs from the exact masked routing
distance and does not measure final defect-prediction quality. Cluster IDs are
local to a project/run; cluster 0 is not a universal software category.
Attention patterns are descriptive, not causal explanations.

## Profile-cluster experts (second stage)

`--profile-experts K` (with `--fusion gated`;
[profile_experts.py](../../src/thesis_project/training/profile_experts.py))
is a different way to use clustering. It runs after the gated baseline is
trained and selected, and leaves the baseline unchanged:

1. **Profiles.** The frozen baseline gives every class its four fusion view
   weights (NDG, metrics, AST, CFG). They need no label, so held-out classes
   get them too.
2. **Clusters.** K-means groups the training classes' profiles into K
   clusters; every other class goes to its nearest centroid. Classes are thus
   grouped by *which views the model relies on*, not by embedding similarity.
3. **Experts.** Cluster `k` corrects the baseline logit with
   `h · u_k + b_k`, where `h` is the baseline's final class embedding.
   `u_k` and `b_k` start at zero, so training starts from the baseline.
4. **Training.** Only the experts are trained: 100 full-batch Adam steps
   (learning rate 0.01) on training classes with the baseline's
   class-balanced loss plus an L2 penalty (0.01). Validation loss picks the
   step, and step 0 (the plain baseline) is a candidate.
5. `K = auto` fits K = 1, …, 6 and keeps the K with the lowest validation
   loss (ties go to the smaller K). The RF blend, when on, is applied after.

Controls: `K = 1` is one expert for all classes (no clustering), and
`--profile-control random` keeps every split's cluster sizes but shuffles the
members. Outputs: `clusters.csv` (cluster and view weights per class),
`cluster_summary.json` (centroids, sizes, expert norms, chosen step), a
`profile` stage in `history.csv`, `profile_clusters` / `profile_epoch` in
`metrics.csv`, and the experts in `checkpoints/ndg.pt`.

### Fitting the experts on validation classes

`--profile-fit validation` replaces step 4. The baseline fits its training
classes almost perfectly, so experts learned there do not transfer. Instead,
each cluster gets a two-parameter recalibration of the baseline logit,
`a_k · logit + b_k`, fitted on the **validation** classes (class-balanced
logistic loss with an L2 pull of 0.1 towards `a = 1, b = 0`):

- Stratified 5-fold cross-validation inside the validation classes gives an
  out-of-fold loss for every candidate. `K = auto` compares K = 0 (the plain
  baseline) and K = 1, …, 6 and keeps the lowest (ties: smaller K).
- The chosen K is refitted on all validation classes and applied to the test
  classes. Validation rows keep their out-of-fold scores, which also choose
  the RF blend weight and appear in `predictions.csv`.
- Clusters are still fitted on training profiles only; no test label is read.
