# NDG encoder and fusion

The NDG encoder starts each class node with a 19-value, label-free dependency
signature. Relation-aware graph attention passes information along directed,
typed edges and produces one NDG embedding per class. Dataset metrics do not
enter these graph updates.

AST, CFG, NDG, and metrics embeddings are projected to a common width. A
masked softmax gate learns one weight per available view and class. The four
weighted vectors keep separate positions in the fusion layer, followed by a
small projection and binary classifier. Missing AST or CFG embeddings receive
zero weight. The gate weights describe model behavior; they are not causal
feature importance.

Optional handcrafted NDG structural descriptors use a gated residual addition
to the NDG embedding. The default four-view experiment leaves them disabled.

The optional [cluster-routed fusion experiment](../features/cluster_fusion.md)
uses online training-only spherical clusters to mix compact attention experts.
Every expert learns input-dependent weights for the four views. It changes
fusion without adding an NDG context branch. The baseline remains the default
(`--fusion gated`); `--fusion cluster` selects the new method.

See [the model flow](../features/four_view_dependency_inputs.md) for the
diagram and [the evaluation guide](../training/evaluate_ndg_within_project.md)
for training and saved outputs.

The current collection has six project graphs, 2,979 labeled class nodes and
22,644 directed typed edges. JavaParser Symbol Solver supplies the dependencies;
all 2,979 classes have an AST and 214 have a masked CFG view. The
[baseline run](../training/baseline_results.md) is complete. The
[five-seed cluster-fusion result](../../MY_FOLDER/cluster_fusion_multiseed_results.md)
does not confirm the initial seed-43 gain. Mean macro F1 is 0.6721 for cluster
fusion versus 0.6779 for baseline; the ordinary model remains the reference.
