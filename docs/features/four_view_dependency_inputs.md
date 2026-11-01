# Four-view model flow

The current collection has six projects. Each project is trained separately.
Each mapped PROMISE class has four view slots. Classes sharing a source file
stay in the same evaluation split:

| View | How it is built |
| --- | --- |
| AST | A class's syntax graph passes through the AST encoder. |
| CFG | A class's control-flow graph passes through the CFG encoder. |
| NDG | Its typed dependency counts initialize a node in the project dependency graph; a relational GNN processes the graph. |
| Metrics | Its PROMISE metrics pass through a separate learned projection. |

The NDG node input has 19 values: total incoming/outgoing counts, an isolate
flag, incoming/outgoing counts for each of seven dependency types, and two
relation-diversity values. Counts use `log1p`; only original forward edges are
counted. Training classes determine the scaling parameters for both dependency
inputs and metrics. No defect labels are used to build these inputs.

```text
AST graph ── AST encoder ──────────────────┐
CFG graph ── CFG encoder ──────────────────┤
NDG edges + dependency counts ── NDG GNN ─┤── gated late fusion ── defect score
PROMISE metrics ── metrics projection ─────┘
```

## Fusion

Each view is independently projected to the same width. A learned gate scores
the four views and a softmax turns those scores into attention weights that sum
to one **for each class**. Missing AST or CFG
views receive exactly zero weight. The weighted vectors remain in separate
slots, so the final projection can use both view identity and combinations of
views. A classifier then predicts the class's defect probability.

This gate assigns view weights separately for each class. It accommodates
unequal view quality and unavailable source graphs. Its observed performance is
recorded in the [baseline experiment](../training/baseline_results.md).
Metrics do not enter NDG message passing, so the graph embedding reflects
dependencies while the metrics view remains independently available.

For every project, `file_view_embeddings.npz` saves the four projected vectors
in NDG node order: `ndg`, `metrics`, `ast`, and `cfg`, with `node_names`,
`view_mask`, and `fusion_weights`. Missing view vectors are zero. These are the
vectors presented to fusion after projection and view-identity encoding. The
retained filename contains class records in the current dataset.

The refreshed dataset uses class-scoped JavaParser ASTs and verified real Soot
CFGs. Non-executable interfaces/annotations keep a masked CFG view; no substitute
graph is generated. See the [preparation guide](../pipeline/data_preparation.md).

All 2,979 retained classes currently have an AST and an NDG node. The 214
classes with no executable bytecode have a masked CFG slot. Clustering and
optional structural augmentation are absent from the initial baseline.

The next [cluster-routed fusion experiment](cluster_fusion.md) uses soft
memberships in per-project training clusters to mix three compact attention
experts. It changes how the four views are weighted at fusion. Dataset columns
and NDG initialization follow the baseline. Results are pending.
