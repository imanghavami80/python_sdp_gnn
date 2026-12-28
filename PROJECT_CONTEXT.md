# A Multi-View Approach to Software Defect Prediction Using Graph Neural Networks and Clustering

*A short description of the research idea behind this project: the problem,
the proposed method, and how it is evaluated.*

## 1. Problem

Modern software systems are large and complex, and defects in them are costly,
especially when they are found after release. **Software defect prediction
(SDP)** aims to point developers to the parts of a system that are most likely
to contain defects, so that testing and review effort can be focused there.

In this work the unit of prediction is the **class**: given a Java class, the
model predicts whether it is *defective* (at least one recorded bug) or *clean*.

Early SDP methods used **hand-crafted metrics** (size, complexity, coupling,
cohesion, inheritance, …) with classical machine learning. Metrics are useful,
but they summarize a class in a few numbers and lose the structure of the code
and the relations between classes.

Deep learning, and in particular **graph neural networks (GNNs)**, can learn
from code represented as graphs. Three graph representations are widely used:

- **Abstract Syntax Tree (AST):** the syntactic structure of the code.
- **Control Flow Graph (CFG):** the possible execution paths.
- **Network Dependency Graph (NDG):** how classes of a project depend on each
  other (inheritance, calls, field and parameter types, object creation, …).

## 2. Research gap

1. **Single-view models miss information.** Many methods use only one graph
   (for example only the AST or only the CFG). Each graph captures only one
   aspect of a program: syntax, behaviour, or its place in the system.
2. **Early fusion blurs the views.** Multi-view methods usually merge the graphs
   into one graph *before* the GNN. This mixes nodes and edges of different
   meaning, and the distinct information of each view can be weakened or lost.
3. **Not all classes are alike.** A small data-holder class, a complex algorithm
   class and a central "hub" class fail for different reasons. A single,
   global way of combining views treats them all the same.

## 3. Proposed idea

The model looks at every class from **four views** and combines them late, with
**clustering** deciding how the views are combined for each kind of class.

```text
                 ┌──────────────┐
  AST of class ─►│  AST GNN     │─► syntax vector ───────┐
                 └──────────────┘                        │
                 ┌──────────────┐                        │
  CFG of class ─►│  CFG GNN     │─► control-flow vector ─┤
                 └──────────────┘                        │     ┌─────────────────────────┐
                 ┌──────────────┐                        ├────►│ late fusion: attention  │
  project NDG ──►│  NDG GNN     │─► dependency vector ───┤     │ weights for the 4 views,│──► defective / clean
                 └──────────────┘                        │     │ chosen per cluster      │
  20 metrics ───────────────────►   metrics vector ──────┘     └─────────────────────────┘
                                                                       ▲
                                         clustering of classes ────────┘
```

### 3.1 Four views, each with its own encoder

| View | What it captures | Encoder |
| --- | --- | --- |
| AST | Syntax and structure of the class's code | GIN (graph isomorphism network) with attention pooling |
| CFG | Control flow of all its methods (branches, loops, returns, exceptions), built from compiled bytecode | Edge-aware graph attention network (GATv2) with attention pooling |
| NDG | The class's position in the project: what it depends on and what depends on it (7 dependency types) | Relational graph attention network over the whole project graph |
| Metrics | The 20 classic PROMISE metrics (size, complexity, coupling, cohesion, …) | Learned projection |

Each graph is processed by **its own GNN**, so the specific information of each
representation is preserved. The AST and CFG are per-class graphs; the NDG is
one graph per project in which every class is a node, so its GNN can pass
information between related classes.

### 3.2 Late fusion with attention

The four vectors of a class are combined only **after** encoding (late fusion).
An attention mechanism gives each view a weight for this particular class (for
example "for this class, the dependency view matters most"). The weighted views
are then combined and classified. If a view does not exist for a class (an
interface has no executable code, so no CFG), it gets weight zero rather than a
fake graph.

### 3.3 Clustering: different fusion for different kinds of classes

The original plan was to add cluster labels as extra input features. In practice
this lowered prediction quality, as did several other uses of clustering
(community detection on the dependency graph, density-based clustering,
clustering of embeddings or metrics). The form that works is to use clustering
**inside the fusion**:

1. The classes of a project are grouped into **K = 3 clusters** by their four
   view vectors, so each cluster contains classes that look similar across views.
2. Each cluster has its own small **attention expert** that learns how to weight
   the four views for that kind of class.
3. A class belongs to the clusters softly (for example 70 % / 20 % / 10 %), and
   its view weights are the mixture of the experts' weights.
4. The cluster centres are updated during training from the training classes
   only, so they follow the representations as the model learns.

The hypothesis is that **groups of similar classes benefit from similar ways of
combining the views**, for example that dependency information matters more for
highly connected classes and syntax for complex standalone ones.

### 3.4 Blending with a metrics Random Forest

On these small projects, a Random Forest on the 20 metrics is a strong model.
The final probability is therefore a blend of the network's probability with the
probability of a Random Forest trained on the same training classes:
`(1 − α)·p_GNN + α·p_RF`. The weight α comes from {0, 0.25, 0.5, 0.75} and is
chosen on the validation classes. The class is predicted defective if the blended
probability is at least 0.5. The network itself (all four views and the fusion)
is unchanged.

## 4. Research questions

1. Does combining AST, CFG, NDG and metrics with separate GNNs and late fusion
   give a strong class-level defect predictor on PROMISE projects?
2. Does cluster-specific fusion improve on a single shared fusion?
3. Do the clusters themselves matter, or only the extra fusion capacity they add?

## 5. Evaluation design

- **Data:** six Java projects from the PROMISE repository (Ant 1.7, Camel 1.2,
  Lucene 2.4, POI 3.0, Synapse 1.2, Velocity 1.6), 2,600 labeled classes
  (about 40 % defective). Each class is matched to its source code and compiled
  bytecode to build the three graphs.
- **Within-project prediction:** one model per project. Classes are split
  60/20/20 into training, validation and test sets; classes from the same source
  file are kept in the same set so the model cannot "recognize" a file.
- **No test leakage:** test labels are hidden during training and during every
  choice (checkpoint, threshold).
- **Compared models:**
  - *Baseline:* the same four-view model with one shared attention fusion.
  - *Cluster fusion:* the proposed cluster-specific fusion.
  - *Uniform control:* the same experts mixed equally, without clusters. It
    separates the effect of clustering from the effect of having more parameters.
  - *Classic baselines* on the 20 metrics, with the same splits: Random Forest,
    XGBoost, Logistic Regression, Gaussian Naive Bayes, and an RBF SVM.
- **Protocol:** transductive. Within a project, the dependency graph contains
  all classes, including unlabeled test classes (their features and edges, never
  their labels). The AST and CFG encoders are trained on training classes only.
- **Ablation:** each view alone, all views minus one, the network with and
  without the Random Forest blend, and the three fusions (shared, cluster,
  uniform).
- **Statistical tests:** Wilcoxon signed-rank tests over the (seed, project)
  pairs with Holm correction, and Cliff's delta effect sizes.
- **Metrics:** F1 and MCC (main), PR AUC, ROC AUC, precision, recall, Brier score,
  averaged equally over the six projects.
- **Robustness:** results change noticeably from one random split to another, so
  every model is run with several random seeds. Design decisions are made on five
  development seeds; the reported numbers come from five separate final seeds that
  are run only once at the end.

## 6. Findings so far

On the five final seeds (mean over seeds):

| Model | F1 | MCC | PR AUC | ROC AUC |
| --- | ---: | ---: | ---: | ---: |
| **Four-view GNN, shared fusion + RF blend** | **0.672** | **0.451** | **0.741** | **0.815** |
| Four-view GNN, cluster fusion + RF blend | 0.669 | 0.443 | 0.738 | 0.815 |
| Four-view GNN, uniform control + RF blend | 0.667 | 0.440 | 0.736 | 0.812 |
| Random Forest | 0.646 | 0.428 | 0.722 | 0.802 |
| XGBoost | 0.641 | 0.410 | 0.711 | 0.793 |
| Logistic Regression | 0.630 | 0.369 | 0.678 | 0.765 |
| Naive Bayes | 0.614 | 0.355 | 0.656 | 0.740 |
| SVM | 0.571 | 0.346 | 0.678 | 0.769 |

- **RQ1:** the four-view model beats all five classic baselines on every main
  metric. The gaps to XGBoost, Logistic Regression, Naive Bayes and SVM are
  significant. Against the Random Forest the gap is significant on PR AUC, but
  not on F1 or MCC.
- **Every view contributes, and together they are best.** Each view alone is
  weaker than the four together (F1 0.60–0.64 vs 0.66 without the blend).
  Removing the dependency graph or the AST costs the most. The CFG adds little
  on the final seeds.
- **The Random Forest blend adds about 1.5 F1 points.** Without it, the network
  alone (F1 0.657) is still above the Random Forest (0.646).
- **RQ2:** cluster fusion does **not** improve on the shared fusion. It is level
  with it: F1 0.657 vs 0.657 without the blend, 0.669 vs 0.672 with it; neither
  difference is significant.
- **RQ3:** the clusters themselves matter. With the same experts, routing by
  cluster beats equal mixing on every seed (without the blend: F1 +0.014,
  MCC +0.021, p ≈ 0.005), and equal mixing is worse than one shared gate.
  Routing by clusters recovers the quality of the shared gate, but does not
  exceed it.
- **The number of clusters K does not matter much.** On the development seeds,
  K = 2 to 6 all score within about 0.6 F1 points of the shared gate, and none
  differs significantly from it. The validation loss is almost the same for
  every K, so the data cannot choose a K. K = 3 was fixed in advance and kept.
- **Why clustering does not add more** (measured, not assumed):
  - The shared gate already chooses view weights per class, which is what
    clustering was meant to add.
  - Classes with similar embeddings only partly need similar view mixes:
    embedding clusters explain about 21 % of the variation in view weights,
    against 73 % for clusters formed on the weights themselves.
  - The network nearly memorizes its training classes, so any extra
    cluster-specific part trained on them gets almost no useful signal. The
    validation sets (45–150 classes per project) are too small to train it
    instead.

  About 20 other ways of using clustering were tested; none beat the shared
  fusion. They include clusters as features, community detection on the
  dependency graph, cluster losses, two-stage experts, pooled training over all
  projects, and K from 1 to 6.
- Evaluating on several seeds was essential: an early single-seed gain for
  clustering (F1 0.672 → 0.696) did not hold on other seeds.
- **Classes without a CFG** (about 10 %) are handled well by the masked fusion.
  The Random Forest is weaker on them, so the blend lowers their F1.

## 7. Contributions

1. A class-level defect prediction model that encodes **AST, CFG and NDG with
   separate GNNs** and combines them with the metrics through **late attention
   fusion**, avoiding the information loss of early graph merging.
2. A way to use **clustering inside the fusion** (cluster-specific attention
   experts with soft membership and online centres), instead of as extra input
   features.
3. A careful evaluation protocol: grouped splits, hidden test labels, a control
   model for the clustering effect, separate development and final seeds,
   classic baselines on the same splits, a full ablation, and paired
   statistical tests.
4. A measured, negative-but-informative result on clustering: the clusters
   carry information, but on these projects cluster-specific fusion cannot beat
   a per-class attention gate. Three reasons are measured.

## 8. Limitations and future work

- Cluster fusion is level with, not better than, the shared fusion. Clustering
  may help more with larger projects or in cross-project prediction, where
  classes are more varied.
- The Random Forest blend contributes a large part of the final probability.
  The network alone is better than the Random Forest, but its F1 advantage is
  small.
- No comparison yet with published state-of-the-art deep models. Comparing on
  the same versions needs the cross-version setting (train on the previous
  release) used in those papers.
- Only six Java projects and within-project prediction are studied; predicting
  defects for a new project (cross-project) is future work.
- Dependency graphs are static: reflection and runtime dispatch are not captured.
- PROMISE defect labels are historical and may contain noise.
