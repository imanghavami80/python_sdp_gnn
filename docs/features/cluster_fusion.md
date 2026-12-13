# Online cluster-routed attention fusion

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

Validation loss selects the complete checkpoint, including centroid buffers.
Validation F1 selects the threshold. Inference uses those saved centroids without
refitting. AST and CFG encoders remain frozen throughout NDG/fusion training.

## Run and settings

After [preparation](../pipeline/data_preparation.md):

```bash
.venv/bin/python scripts/evaluate_ndg_within_project.py \
  --fusion cluster --fusion-clusters 3 --fusion-routing cluster \
  --require-all-projects --device cpu --seed 43 \
  --output-dir outputs/promise/within_project/cluster_seed43
```

Defaults: `--fusion-temperature 0.2`, `--fusion-momentum 0.8`. Use a fresh output
directory. `--fusion gated` selects the baseline. An optional diagnostic control,
`--fusion cluster --fusion-routing uniform`, averages the same experts with
`1/K` routes; it is implemented but was not part of the reported comparison.
Changing K or temperature requires a declared validation-based selection plan,
not choosing the best test result.

## Diagnostics

Each project saves these files in addition to the ordinary model outputs:

| File | Contents |
| --- | --- |
| `fusion_summary.json` | Initial training Silhouette/counts, selected training cluster counts, soft mass, entropy, parameter count and attention change from the same model's shared gate. |
| `fusion_assignments.csv` | Class/source identities, split, dominant cluster, membership confidence/entropy and final four view weights. |
| `fusion_profiles.csv` | Counts, mean soft route and expert/member view weights for each split and cluster. |
| `fusion_routing.npz` | Aligned memberships, effective routes, expert view weights, final weights and masks. |
| `ndg_selection_history.csv` | Losses, active cluster count, training routing entropy and source-file-weighted soft mass per epoch. |
| `ndg_encoder.pt` | Selected centroid buffers, expert/model parameters and inputs for replay. |

The saved Silhouette is **initial**, training-only cosine Silhouette on
zero-masked concatenated descriptors. It differs from the exact masked routing
distance and does not measure final defect-prediction quality. Cluster IDs are
local to a project/run; cluster 0 is not a universal software category.

In the [seed-43 experiment](../../experiments/seed43_baseline_vs_cluster.md),
all three clusters remained active in every project, and cluster fusion improved
macro F1 from 0.6716 to 0.6963. This supports further evaluation of the complete
fusion method. It does not establish robustness or isolate clustering's benefit
from the additional expert parameters. Attention patterns are descriptive,
not causal explanations or proof of research novelty.

A [fixed-seed follow-up audit](../reports/clustering_seed43_fa.md) now includes
the uniform-routing control and separates its contribution from the full
model-versus-baseline gain. It also records the training settings review.
