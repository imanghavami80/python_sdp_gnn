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
| Baseline (shared fusion) | 0.646 | 0.380 | 0.691 | 0.778 |
| Cluster fusion | 0.647 | 0.383 | 0.689 | 0.777 |
| Uniform control | 0.646 | 0.381 | 0.689 | 0.776 |

- The four-view model with separate GNNs and late fusion is a working defect
  predictor (F1 ≈ 0.65, ROC AUC ≈ 0.78).
- Cluster fusion performs **on par** with the shared fusion: slightly higher F1
  and MCC, slightly lower AUC, all well within the variation between seeds.
- An earlier single-seed experiment suggested a larger gain (F1 0.672 → 0.696),
  which did not hold across seeds. Evaluating on several seeds was therefore essential.
- Changing how training stops (averaging weights over steps and not stopping too
  early) improved both models by about 2.5 F1 points; it mattered more than the
  fusion design.

## 7. Contributions

1. A class-level defect prediction model that encodes **AST, CFG and NDG with
   separate GNNs** and combines them with the metrics through **late attention
   fusion**, avoiding the information loss of early graph merging.
2. A way to use **clustering inside the fusion** (cluster-specific attention
   experts with soft membership and online centres), instead of as extra input
   features.
3. A careful evaluation protocol: grouped splits, hidden test labels, a control
   model for the clustering effect, and separate development and final seeds.

## 8. Limitations and future work

- The clustering gain is not yet reliable; better ways to let the cluster
  experts specialize (for example longer training or a different stopping rule)
  are a natural next step.
- Only six Java projects and within-project prediction are studied; predicting
  defects for a new project (cross-project) is future work.
- Dependency graphs are static: reflection and runtime dispatch are not captured.
- PROMISE defect labels are historical and may contain noise.
