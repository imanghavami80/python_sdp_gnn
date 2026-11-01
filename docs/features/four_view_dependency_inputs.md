# Four-view model flow

## Prediction unit

One sample is a mapped PROMISE class. A project has one NDG whose nodes follow
the CSV class identities. Several samples can share one Java source file; they
remain together in train, validation or test. Each project has its own model.

| View | Input | Encoder | Output per class |
| --- | --- | --- | --- |
| AST | Declaration-scoped syntax graph | GIN with attention pooling | Syntax embedding |
| CFG | Exceptional control-flow graph from bytecode | Edge-aware GATv2 with attention pooling | Control-flow embedding |
| NDG | Typed project dependencies and dependency signatures | Relational GATv2 | Contextual dependency embedding |
| Metrics | 20 log1p PROMISE metrics | Learned view projection | Metrics embedding |

The current preparation has 2,600 samples. Every sample has an AST, NDG node and
Metrics vector. The 250 non-executable classes have an unavailable CFG slot.

```text
AST graph ----------------> AST GIN -> attention pooling ------+
CFG graph ----------------> CFG GAT -> attention pooling ------+
Project NDG + node inputs -> NDG GAT ---------------------------+-> per-view projections
PROMISE metrics ----------> Metrics projection ----------------+          |
                                                     gated or cluster-routed attention
                                                                        |
                                                 concatenate weighted view slots
                                                                        |
                                                       shared projection -> defect logit
```

## NDG node initialization

`scripts/ndg_common.py` derives node inputs using
`src/thesis_project/features/ndg_node_inputs.py`. The 19 coordinates are:

- log1p total incoming and outgoing dependency counts;
- an isolated-node indicator;
- log1p incoming and outgoing counts for each of seven relation types;
- incoming and outgoing relation diversity: observed types divided by seven.

Only forward extracted edges are counted, so adding inverse relations for
message passing does not double the counts. Labels, AST/CFG embeddings and
PROMISE metrics are not part of NDG initialization. Training rows determine the
mean and standard deviation used to scale this signature.

## Fusion

After independent NDG message passing, all four views pass through separate
projections: LayerNorm, linear, GELU, dropout and linear, followed by learned
view-identity vectors. Default common width is 128. The Metrics projection is
its encoder; there is no separately pretrained Metrics network.

**Baseline:** a shared attention gate computes an input-dependent score for each
view of each class. Masked softmax produces four weights summing to one across
available views. Each projected vector is multiplied by its weight. The four
weighted slots are concatenated and passed through a shared fusion projection,
output projection and binary classifier. This is attention-weighted
concatenation, not a simple unweighted concatenation or weighted sum.

**Cluster fusion:** project-specific soft memberships mix three compact
view-attention experts. The same projections, weighted slots and output layers
are retained. Details are in [cluster fusion](cluster_fusion.md).

Missing AST/CFG slots are masked before fusion and contribute exactly zero.
For clustering, unavailable coordinates are excluded from shared-view distances
and centroid updates. An unavailable view is not evidence of zero program content.

## Training and saved embeddings

The evaluator trains AST and CFG on training classes with validation-controlled
checkpoint selection, then freezes both encoders. It jointly trains NDG,
Metrics/fusion projections and the final classifier. See
[training and evaluation](../training/evaluate_ndg_within_project.md).

`projects/<project>/file_view_embeddings.npz` saves `ndg`, `metrics`, `ast` and
`cfg`, each `[number_of_classes, hidden_dim]`, plus `node_names`, `view_mask` and
`fusion_weights`. These are the selected model's projected vectors, including
view identity, in NDG node order. Missing vectors are zero. Despite the filename,
rows represent class samples. `test_node_embeddings.npy` contains the final
fused test vectors, not the four individual views.

Current observations are in the [experiment report](../../experiments/seed43_baseline_vs_cluster.md).
Attention weights describe the model; they are not causal importance estimates.
