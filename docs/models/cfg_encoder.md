# CFG encoder

**Implementation:** `src/thesis_project/models/cfg_encoder.py`

## Responsibility

The CFG encoder converts a variable-size class-level CFG into one fixed-size class
embedding. Unlike the AST model, control-flow semantics are carried heavily by
typed edges, so the encoder passes learned relation embeddings directly into
graph attention.

The current preparation supplies 2,350 real class CFGs. The other 250 classes
have no executable bytecode and keep a masked CFG view. See the
[preparation report](../pipeline/data_preparation.md).

## Input Contract

For a batch of CFG graphs:

- `x`: numeric statement and structural features.
- `node_type_id`: broad CFG role IDs.
- `stmt_kind_id`: statement operation IDs.
- `invoke_kind_id`: invocation dispatch IDs.
- `edge_index`: directed control-flow edges.
- `edge_type`: one categorical control-flow relation per edge.
- `batch`: graph assignment per node.

All categorical arrays have one value per node except `edge_type`, which has one
value per edge.

## Node Representation

The encoder concatenates:

```text
node_type_embedding
statement_kind_embedding
invocation_kind_embedding
numeric CFG features
```

Numeric features include statement flags and structural roles. Expected bounded
features are clamped to stable ranges by default. Degree-derived features are
already stored in logarithmic form by extraction.

## Edge Representation

Every control-flow relation ID receives a trainable edge embedding. One GATv2
stack processes the exception-aware directed CFG.

## Architecture

1. Embed node role, statement kind, and invocation kind.
2. Concatenate categorical and numeric node inputs.
3. Project nodes into the hidden space.
4. Embed CFG edge types.
5. Apply the residual edge-aware GATv2 stack.
6. Aggregate nodes with graph-level attention pooling.
7. Project to the configured class embedding dimension.

## Main Classes

### `CFGEncoderConfig`

Defines all vocabulary sizes, numeric feature count, embedding dimensions,
attention heads, layer count, dropout, and output dimension.

### `CFGEdgeAwareGATEncoder`

Produces one embedding per input CFG. Optional outputs expose pooling attention
and layer-level edge attention for diagnostics.

### `CFGGraphClassifier`

Adds a binary classifier head for supervised CFG embedding training.

## Missing CFG views

Preparation generates real CFGs only. A class with no concrete bytecode methods
has no CFG graph; its availability mask is false and its zero-filled embedding
cannot influence fusion. Classes with extraction errors make preparation fail.
The loader also rejects historical placeholder graphs as training inputs.

## Outputs

For `B` real class CFGs and output dimension `D`, the encoder returns `[B, D]`.
Each graph produces one class embedding.

## Consumers

- `src/thesis_project/training/upstream.py`
- `scripts/evaluate_ndg_within_project.py`

## Extension Rules

- Represent program behavior primarily with edge types.
- Keep source-line snippets and identifiers out of the learned numeric vector
  unless a controlled semantic-view experiment requires them.
- Update extractor vocabularies, tensor loaders, config, and tests together.
- Never silently include placeholder CFGs as real training graphs.
