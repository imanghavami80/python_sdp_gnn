# Online cluster-routed fusion

**Dataset update:** the completed scores below use the previous collection with
jEdit/Xalan. Preparation now uses Camel/Velocity instead; its quality audit and
seed-43 preflight passed, but baseline and cluster-fusion results for these
updated inputs are not available yet.

**Status: five paired seeds completed; no reliable overall improvement.**
Across seeds 17, 29, 43, 71 and 101, mean macro F1 is 0.6721 with cluster routing
versus 0.6779 for baseline; MCC is 0.4330 versus 0.4354. F1 improves in 3/5
seeds, but larger losses outweigh gains. POI is the strongest positive project;
Synapse seed 29 has a severe loss. See the
[five-seed analysis](../../MY_FOLDER/cluster_fusion_multiseed_results.md).
The original four-view model remains the reference. The earlier
[seed-43-only gain](../../MY_FOLDER/cluster_fusion_seed43_results.md) was preliminary.
Uniform routing was run only for seed 43.
Community-context code and its optional Leiden dependencies have been removed.
Historical reports and experiment outputs are preserved.

## Idea and flow

Classes with similar combinations of AST, CFG, NDG and Metrics embeddings may
benefit from similar fusion strategies. Use clusters to route classes to a small
mixture of **fusion experts**. Each expert learns an attention distribution over
the four views, while all experts share the existing projections and final MLP.

```text
AST encoder -----+
CFG encoder -----+--> four view projections --> online soft cluster membership
NDG encoder -----+             |                            |
Metrics MLP -----+             +--> expert 1 view attention -+
                               +--> expert 2 view attention -+--> mixed view weights
                               +--> expert 3 view attention -+          |
                                                   weighted four-view fusion
                                                             |
                                                       defect prediction
```

The change is inside fusion. NDG node initialization and graph message passing
follow the baseline. No dataset feature columns, community pooling, extra GNN,
synthetic classes, or clustering auxiliary loss are introduced.

## How clustering works

Each project has its own model and centroids. AST/CFG encoders are first trained
as usual. Before the first NDG optimization step, initialize the router from
**only training classes' four projected embeddings**, using K-means++ with 20
starts, followed by up to 10 masked spherical clustering refinements.
The initial NDG, Metrics and fusion projections are still untrained at that
point; this is an initializer, not a claim that these are final representations.

Normalize every view vector independently to unit L2 norm. Each available view
therefore has comparable weight in routing regardless of its original scale.
Missing AST/CFG entries are masked, including when computing centroids and
distances. Routing averages cosine similarity across views observed in both the
class and centroid. It does not interpret a missing CFG as a valid zero vector.

The Euclidean K-means++ initializer uses zero-masked, normalized view blocks
concatenated and divided by the square root of the number of observed views.
The subsequent refinements and online updates use the actual masked cosine
geometry. Each training source file has total weight one across its class rows.

There are **three clusters/experts by default**, fixed before evaluating test
results. `--fusion-clusters` changes that count explicitly. There is no automatic
2-4 sweep or silhouette-based choice. Soft membership uses temperature 0.2:

```text
s_ik = average cosine similarity of class i and centroid k over shared views
q_ik = softmax_k(s_ik / temperature)
```

These memberships are distance-based routing weights, not calibrated posterior
probabilities or estimates of a view's accuracy. Spherical K-means avoids
estimating a high-dimensional covariance matrix for each small software group;
this is a simplicity choice rather than an empirical superiority claim over GMM.

After each NDG optimizer step, recompute training embeddings in evaluation mode.
Assign each training class to its nearest centroid and update each observed
centroid-view using a source-file-weighted mean and EMA momentum 0.8. Normalize
the updated centroid again. Keep previous coordinates when no assigned training
class observes that view. Cluster identities remain attached to their experts;
there is no repeated K-means fit that arbitrarily permutes IDs.

Centroids are non-parametric buffers, not optimizer parameters. Router inputs
are detached, so clustering does not pull the encoders toward compact groups.
The defect loss learns the view projections and expert attention. Clustering
follows the changing representation using training data alone.

## How clusters determine fusion

For each expert `k` and available view `v`, learn an input-dependent attention
score using a shared baseline gate plus a small expert-specific query and bias:

```text
a_ikv = softmax_v(shared_gate(z_iv)
                 + dot(query_kv, LayerNorm(z_iv)) / sqrt(width) + bias_kv)
w_iv  = sum_k(q_ik * a_ikv)
f_i   = shared_fusion_MLP(concat_v(w_iv * z_iv))
```

Each expert can favor different views for different classes; its output is not
just a fixed four-number lookup table. Both expert weights and final view
weights sum to one across available views. Unavailable views receive zero.
The ordinary gate provides shared statistical support while cluster membership
controls which specialized weighting strategies contribute to a class.

At width 128 and K=3, only **1,548 trainable parameters** are added. There are
also 1,536 centroid coordinates stored as buffers. Expert queries start with
small nonzero differences, so gradients and routing effects can operate from
the first training epoch. There is no delayed clustering phase or near-zero
residual gate. Shared parameter initialization and the classifier RNG state
are preserved relative to the baseline for matched seeds.

## Relation to research and earlier experiments

The design is an adaptation, not a reproduction or a claim of proven novelty:

- [FuseMoE, NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/7d62a85ebfed2f680eb5544beae93191-Abstract-Conference.html)
  supports mixture-of-experts multimodal fusion and missing modalities. We use
  small attention experts rather than its larger Transformer architecture.
- [Routers Learn the Geometry of Their Experts, 2026 preprint](https://arxiv.org/abs/2605.12476)
  studies an online K-means cosine router in language-model MoE. It motivates
  non-parametric centroid updates; its language-model results are not evidence
  for prediction improvements in software datasets.
- [Mishra and Rathore, Software Quality Journal 2023](https://link.springer.com/article/10.1007/s11219-023-09640-6)
  studies cluster-based MoE in SDP. This establishes related prior work, not
  novelty for simply combining clustering and defect prediction.
- [Improved Multimodal Fusion for Small Datasets, ISBI 2023](https://arxiv.org/abs/2304.00379)
  discusses overfitting risks from expressive fusion layers. This motivates
  sharing the large projection/MLP rather than creating one full model per cluster.
- [Official KMeans API](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html)
  documents K-means++ initialization, restart count, and sample weights.

The historical [cluster-guided fusion experiment](../../MY_FOLDER/cluster_guided_fusion_results.md)
belongs to the same general family. It used a one-time, silhouette-selected
partition after five warmup epochs and adjusted a gate with cluster priors.
Here centroids track training representations, expert attention depends on each
class's view vectors, and the cluster-based mechanism is present from epoch 1.
The difference is substantial operationally, but it is not an unrelated research
idea. It may still fail if these groups do not require different view weighting.

Potential research value lies in testing this compact, missing-view-aware,
source-file-weighted routing mechanism for four-view within-project SDP.
Consistent gains and controls are needed before making a contribution claim.

## Training and controls

Source-file grouped splits, training-only feature scaling, weighted BCE,
validation-loss checkpoint selection, validation-F1 threshold selection and
macro project reporting remain the evaluation protocol. AST/CFG stay frozen
during NDG/fusion training. The base NDG remains transductive: held-out unlabeled
graph features can affect training-node embeddings through message passing,
but validation/test rows are never direct centroid-fitting observations.

The optional **uniform routing control** has the same expert parameters and
initialization, but replaces effective memberships by `1/K` for fusion. It tests
whether geometry-based routing helps beyond averaging the same experts. Equal
parameter counts do not make all functional capacities identical. An optional
K=1 run tests a single attention expert. Do not claim clustering benefit from
improvements that are equally present in the uniform-routing control.

Keep K=3 and the default temperature/momentum for the first experiment. Later
K=2 or K=4 sensitivity checks should be declared and judged using validation,
not selected after reading test scores. Inspect effective cluster usage: empty
or nearly unused clusters and near-uniform memberships are possible. There is
no artificial uniform-load loss forcing equally sized software groups.

## Run

Use the existing prepared graphs and environment; no new dependency installation
or preprocessing is required. Train the new model from the existing graphs:

```bash
.venv/bin/python scripts/evaluate_ndg_within_project.py \
  --fusion cluster --fusion-clusters 3 --no-ndg-structural-features \
  --require-all-projects --device cpu --seed 43 \
  --output-dir outputs/promise/within_project/six_project_cluster_fusion_seed43
```

Optional matched control:

```bash
.venv/bin/python scripts/evaluate_ndg_within_project.py \
  --fusion cluster --fusion-clusters 3 --fusion-routing uniform \
  --no-ndg-structural-features --require-all-projects --device cpu --seed 43 \
  --output-dir outputs/promise/within_project/six_project_uniform_fusion_seed43
```

`--fusion gated` is the default ordinary four-view baseline. Reuse the completed
`six_project_clean_four_view_seed43` if input hashes, source splits, environment
and training settings match. Existing output directories cannot be overwritten.
`--preflight-only` audits input readiness and split support without training;
it cannot fit representation clusters before upstream encoders are available.

## Read the output

The usual `within_project_summary.json` holds equal-project macro results under
`model_macro_project_metrics`. Each project also saves:

| File | What to inspect |
| --- | --- |
| `fusion_summary.json` | Initial training silhouette, initial/final cluster counts, soft mass, entropy, parameter count, and change from the shared attention gate. |
| `fusion_profiles.csv` | For each cluster and split, member counts and mean NDG/Metrics/AST/CFG expert and final weights. No defect-label-based rankings are generated. |
| `fusion_assignments.csv` | Class/source identities, split, dominant geometric cluster, confidence, entropy, and final four weights. |
| `fusion_routing.npz` | Full soft memberships, effective routes, per-expert attention, final attention, masks and aligned names. |
| `ndg_selection_history.csv` | Loss history plus training routing entropy, active hard clusters and source-file-weighted soft mass. |
| `ndg_encoder.pt` | Exact selected centroids, masks and expert weights for replay without refitting clusters. |

Silhouette is a training-only geometry diagnostic on zero-masked concatenated
descriptors, not the exact masked routing distance and not a measure of defect
prediction gain. It does not select K. Training/validation/test profile counts
describe groups; comparing their F1 without accounting for label composition
would not establish a causal effect of fusion weights. The five-seed comparison
is complete and recorded above; no subsequent stabilization experiment has run.
