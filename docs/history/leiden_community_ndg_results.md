# Leiden community NDG: method and results

## Research question

Can a file's **dependency community** provide useful context beyond the
ordinary file-level NDG GNN? The four-view model still represents every file
with AST, CFG, NDG, and Metrics embeddings. This experiment changes only how
the **NDG embedding** is made; the final per-file attention fusion is the same
as in the four-view baseline. It replaces the earlier approach that clustered
learned embeddings to change fusion weights.

## How the model works

```text
Project NDG → Leiden file communities ──────────────────────┐
       └→ typed dependency features → file GNN → file vectors
                                              └→ mean pool by community
                                                 → community graph and GNN
                                                 → context for each file
       file vector + gated community context → NDG vector
       NDG + AST + CFG + Metrics → attention fusion → defect probability
```

1. **Find communities.** [Leiden community detection](https://doi.org/10.1038/s41598-019-41695-z)
   is run once for each project's NDG, before training. It groups files using
   an undirected projection of their original dependency connections, with
   repeated connections contributing more weight. Reverse edges added for GNN
   message passing are excluded here. Weighted modularity at resolution 1
   chooses the number of communities; we do not set K manually. Isolated files
   form singleton communities. No defect labels are used.
2. **Learn file vectors.** The original relational NDG GNN processes directed,
   typed dependency edges. Each file starts with its 19 dependency-derived
   values. Dataset metrics stay in their separate view.
3. **Learn community context.** Mean pooling averages the learned file vectors
   in each community. Original directed dependencies that cross community
   boundaries form a new graph. Its edges carry the `log1p` number of crossing
   dependencies and a direction marker. One community-level attention GNN
   processes that graph. Reverse message edges let it consider both incoming
   and outgoing connections.
4. **Return context to files.** Each file receives its community's resulting
   vector through a learned gate. This enhanced NDG vector enters the unchanged
   four-view attention fusion and defect classifier. Training labels optimize
   the two GNNs and gates, while validation selects the checkpoint and decision
   threshold.

This is **within-project, transductive** evaluation: the full graph and
unlabeled features of train, validation, and test files are visible, but only
training labels enter the loss. Metrics and optional handcrafted NDG structural
descriptors were not used to detect communities. The optional structural
descriptors were disabled in these runs. AST and CFG were trained again in
each experiment; the NDG and fusion model were also trained from scratch.

## Matched experiment

We compared the initial seed **43** and four additional paired seeds chosen
before the repeat runs: **17, 29, 71, and 101**. Within each seed, both models used the same
extracted inputs, 12 projects, exact grouped train/validation/test file splits,
and 1,054 held-out files. Each project contributes equally to a seed's
**macro average**. The final table averages those five macro scores; it never
pools file predictions. Seed 43's historical baseline folder is
`four_view_scratch_seed43`; the other baseline folders are named
`four_view_baseline_seed<seed>`.

| Equal-project metric, averaged over seeds | Baseline | Leiden | Change |
| --- | ---: | ---: | ---: |
| F1 | **0.6602** | 0.6578 | −0.0025 |
| MCC | 0.4109 | **0.4250** | +0.0141 |
| Balanced accuracy | 0.7086 | **0.7128** | +0.0042 |
| PR-AUC | 0.7284 | **0.7456** | +0.0172 |
| ROC-AUC | 0.8088 | **0.8281** | +0.0193 |
| Accuracy | 0.7743 | **0.7915** | +0.0172 |
| Recall | **0.7515** | 0.7307 | −0.0207 |

| Seed | Baseline F1 | Leiden F1 | F1 change | MCC change | PR-AUC change |
| --- | ---: | ---: | ---: | ---: | ---: |
| 17 | 0.6040 | 0.6187 | +0.0147 | −0.0012 | +0.0667 |
| 29 | 0.6652 | 0.6277 | −0.0375 | +0.0370 | +0.0619 |
| 43 | 0.6898 | 0.7164 | +0.0266 | +0.0143 | −0.0160 |
| 71 | 0.7197 | 0.7177 | −0.0020 | +0.0448 | −0.0287 |
| 101 | 0.6224 | 0.6083 | −0.0141 | −0.0247 | +0.0019 |

Leiden improved macro F1 in **2 of 5 seeds**, MCC in **3 of 5**, and PR-AUC
in **3 of 5**. The strong seed-43 F1 gain therefore did not repeat reliably.

### Which projects benefited?

These are each project's **mean paired F1 change** across the five seeds.
“Wins” counts seeds with higher Leiden F1; it does not weight files.

| Project | Mean F1 change | Wins / 5 |
| --- | ---: | ---: |
| Ant | −0.0004 | 3 |
| Camel | **+0.0671** | **5** |
| Forrest | −0.1333 | 0 |
| Ivy | −0.0283 | 3 |
| JEdit | +0.0127 | 3 |
| Log4j | +0.0030 | 2 |
| Lucene | −0.0040 | 3 |
| POI | −0.0086 | 2 |
| Synapse | +0.0235 | 3 |
| Velocity | +0.0121 | 3 |
| Xalan | +0.0238 | 4 |
| Xerces | +0.0032 | 3 |

Camel is the clearest positive case. Most other project effects are small or
change direction across seeds. Ivy, for example, ranged from a gain of 0.215
to a loss of 0.345 in F1. These outcomes do not establish a general benefit
from community context.

### Forrest sensitivity

Forrest has **only six test files**, yet it receives the same weight as every
other project in the official macro result. In seed 29, the baseline found its
one defective file (F1 = 0.667). Leiden ranked that file highest, giving
PR-AUC = ROC-AUC = 1.0, but its validation-selected threshold of 0.5 labeled
all six test files clean (F1 = 0). Thus its F1 loss is a threshold-dependent
error on a tiny test set, not a failure to rank those six files.

As a **sensitivity check only**, omitting Forrest changes the five-seed mean
paired F1 change from −0.0025 to **+0.0094**. It changes the PR-AUC change from
+0.0172 to **−0.0055** and the ROC-AUC change from +0.0193 to **−0.0008**.
The official 12-project result remains the headline; the sensitivity check
shows how much one very small project influences the conclusion.

## Interpretation and next test

**The community model is promising on some projects but does not yet beat the
four-view baseline consistently.** Its five-seed mean F1 is slightly lower,
while MCC and ranking metrics are somewhat higher in the official comparison.
Those ranking gains are not robust to the Forrest sensitivity check. Keep the
ordinary four-view model as the overall reference for now.

Leiden found roughly 27 communities per project on average. About half of
the communities were singletons, though they contained only about 5.5% of
files. The partition produces a higher-level graph, but community quality
alone cannot show that defect predictions improve.
The extra NDG capacity, pooling, community message passing, and threshold
selection have not been isolated. A useful next ablation is **file GNN +
community mean pooling without the community GNN** versus the full model,
using the same matched seeds. Threshold behavior on very small projects should
be examined using validation data only; test labels must not tune it.

## Run and inspect

From already extracted AST, CFG, and NDG data, a repeat run can use this
command with a new output directory:

```bash
.venv/bin/python scripts/evaluate_ndg_within_project.py \
  --leiden-community-ndg --no-ndg-structural-features \
  --device cpu --seed 43 \
  --output-dir outputs/promise/within_project/four_view_leiden_community_seed43_repeat
```

Each run has `within_project_summary.json` (macro results) and
`project_metrics.csv` (one row per project). Per-project
`community_graph.json` records community sizes and modularity;
`file_communities.csv` maps files to communities; and
`file_view_embeddings.npz` includes the community membership, gate values, and
four projected views. The implementation is in
[`leiden_communities.py`](../src/thesis_project/training/leiden_communities.py),
[`ndg_encoder.py`](../src/thesis_project/models/ndg_encoder.py), and
[`evaluate_ndg_within_project.py`](../scripts/evaluate_ndg_within_project.py).
Experiment outputs are under `outputs/promise/within_project/` in the project
root, using the folder names described above and
`four_view_leiden_community_seed<seed>`.
For an example pair, see the saved [seed-43 baseline summary](../outputs/promise/within_project/four_view_scratch_seed43/within_project_summary.json)
and [seed-43 Leiden summary](../outputs/promise/within_project/four_view_leiden_community_seed43/within_project_summary.json).
