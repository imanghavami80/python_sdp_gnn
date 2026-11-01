# NDG encoder and four-view fusion

**Implementation:** `src/thesis_project/models/ndg_encoder.py`.

## Input contract

`NDGEncoderConfig` defines Metrics, AST, CFG and NDG node-input dimensions,
relation count, hidden/output widths, GAT layers/heads and fusion settings.
Defaults in the experiment runner are hidden/output width 128, two NDG layers,
four heads, dropout 0.2 and attention dropout 0.15.

`NDGMultiViewRelationalGATEncoder.forward` receives:

| Tensor | Shape | Meaning |
| --- | --- | --- |
| `ndg_node_x` | `[N, 19]` for seven relations | Training-scaled dependency signature |
| `metrics_x` | `[N, 20]` | Training-imputed/scaled log1p metrics |
| `ast_x`, `cfg_x` | `[N, embedding_dim]` | Frozen upstream embeddings |
| `view_mask` | `[N, 4]` | Availability in NDG, Metrics, AST, CFG order |
| `edge_index` | `[2, E]` | Forward and separately typed inverse edges |
| `edge_type` | `[E]` | IDs in the forward/inverse relation vocabulary |

NDG and Metrics must be available for every node. AST/CFG may be masked.

## Message passing

1. `ViewProjection` maps the dependency signature to hidden width.
2. Each relation ID receives a trainable 16-dimensional edge embedding.
3. Each GATv2 layer uses these relation embeddings, then residual addition,
   GELU/dropout and LayerNorm. Automatic self-loop insertion is disabled;
   residual paths preserve each node's own information.
4. Concatenate the initial hidden state and all layer outputs, then project to
   the NDG output width. Each class now has a contextual NDG embedding.

Metrics, AST and CFG do not enter these graph updates. The extracted graph has
seven forward relation types; message passing has fourteen after inverse edges.
The collection's 18,971 edge count refers to forward extraction only.

## Late fusion and output

`GatedMultiViewFusion` projects NDG, Metrics, AST and CFG independently to common
width and adds learned view identities. A masked attention gate scores the views.
With `fusion_method="cluster"`, `ClusterFusionRouter` mixes expert-specific
attention distributions using soft training-cluster memberships. Otherwise the
ordinary gate supplies the final weights.

Weights multiply the four view slots before concatenation. A shared linear/GELU/
dropout/LayerNorm fusion layer and a final output projection yield one fused
embedding per class. `NDGNodeClassifier` adds dropout and a scalar linear head;
sigmoid converts logits to defect probabilities.

`return_attention=True` returns fused embeddings plus detached projected views,
view weights, NDG embeddings and final-layer edge attention. Cluster models also
return memberships, effective routes and expert attention. These are diagnostics,
not causal explanations. `return_fusion_inputs=True` exposes projected views for
training-only centroid initialization and updates.

See [four-view flow](../features/four_view_dependency_inputs.md),
[cluster fusion](../features/cluster_fusion.md) and
[evaluation](../training/evaluate_ndg_within_project.md).
