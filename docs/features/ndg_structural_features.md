# Optional NDG structural features

**Current status:** disabled in the completed six-project baseline. These features
have not been evaluated on the refreshed dataset.

**Implementations:** `scripts/extract_ndg_structural_features.py` and
`src/thesis_project/features/ndg_structural.py`

## Objective

This optional NDG augmentation describes the structural role of every labeled
class in its project dependency graph. It does not add a fifth fusion view.
It complements the learned relational GNN: message passing learns from
neighbor content, while the handcrafted branch makes established local and
global network properties directly available to the predictor.

The extractor uses only NDG topology and typed dependency relations. It never
reads defect labels or source-project statistics from another project.

## Features

The default seven NDG relations produce 38 features per class:

- incoming, outgoing, unique, and total dependency degree;
- an isolate indicator;
- incoming and outgoing counts for each typed relation;
- relation diversity and normalized relation entropy;
- PageRank in both dependency directions;
- directed betweenness and incoming/outgoing closeness;
- directed clustering coefficient and normalized core number;
- reciprocal-neighbor and two-hop reachability measures;
- mean neighbor degree; and
- weakly and strongly connected component size fractions.

Counts use `log1p`, bounded quantities are normalized, and betweenness uses at
most 128 deterministic pivots so extraction remains practical on an M4 Mac.
Other global features are exact. The current collection has six graphs and
2,979 class nodes. Extraction and training runtime for this optional experiment
have not been measured on the refreshed collection.

The direction follows the NDG edge convention: an outgoing edge represents a
dependency used by the source class, while an incoming edge represents another
class depending on the current class.

These choices are motivated by prior defect-prediction work using dependency
network measures ([Zimmermann and Nagappan, 2008](https://doi.org/10.1145/1368088.1368161))
and later evidence that ego and global network measures can complement source
code metrics ([Tantithamthavorn et al., 2022](https://arxiv.org/abs/2202.06145)).

## Model Integration

For every within-project split, feature means and standard deviations are learned
from training nodes only. The standardized values pass through their own MLP.
A sigmoid gate then adds them as a residual to the learned NDG embedding:

```text
ndg_embedding = relational_NDG_GNN(node_inputs, typed_dependencies)
structural_state = structural_MLP(structural_features)
enriched_ndg = ndg_embedding + gate * structural_state
prediction_state = late_fusion(enriched_ndg, metrics_embedding, AST_embedding, CFG_embedding)
```

The gate starts near zero (bias `-2`) so the model initially behaves close to
the existing NDG model and increases structural influence only when training
supports it. The encoder exposes the gate through its attention diagnostics.
Here `node_inputs` are typed dependency signatures. This optional augmentation
is separate from the standard four-view inputs.

The branch is disabled by default. When disabled, extraction outputs are not required.

## Optional experiment after the baseline

First complete and document the [six-project baseline](../training/baseline_results.md).
Use the current NDGs described in the [preparation guide](../pipeline/data_preparation.md).
Re-extract these descriptors whenever graph topology or node ordering changes.
Their source-graph fingerprints must match the NDGs selected for evaluation.

```bash
.venv/bin/python scripts/extract_ndg_structural_features.py
.venv/bin/python scripts/evaluate_ndg_within_project.py \
  --ndg-structural-features --device cpu --seed 43 \
  --output-dir outputs/promise/within_project/six_project_ndg_structural_seed43
```

Compare that candidate with the baseline using the same six projects, extracted
inputs and grouped splits. Report equal-project macro metrics and per-project
changes. Repeat matched seeds before making a strong improvement claim.
