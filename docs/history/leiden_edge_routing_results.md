# Leiden-guided NDG edge routing: results

## Question and method

Does using dependency communities to route messages inside the NDG encoder
improve the four-view within-project defect predictor? Leiden partitions each
project's NDG without defect labels. At each file GNN layer, dependency
messages from within and across a file's community are processed separately;
a learned per-file gate combines them. The model still produces one NDG
embedding per file and uses the existing AST, CFG, NDG, and Metrics attention
fusion. There is **no community pooling or community-level GNN** in this
experiment. See the [implementation guide](../docs/features/leiden_edge_routing.md).

## Comparison protocol

Seeds **17, 29, 43, 71, and 101** each pair one edge-routing run with its
four-view baseline. Seed 43's baseline directory is `four_view_scratch_seed43`;
the others are `four_view_baseline_seed<seed>`. Routing directories are
`four_view_leiden_edge_routing_seed<seed>`, all under
`outputs/promise/within_project/`. All 12 projects completed in every run.
Within each pair, extracted-input hashes, project sets, split files, seeds,
training settings, and 1,054 held-out files match. Only the NDG routing
architecture changes. AST, CFG, NDG, fusion, and classifier are retrained in
each run. Handcrafted NDG structural features are disabled.

The headline below is the **mean of five equal-project macro scores**. Each
project gets one vote within a seed, and each seed gets one vote in the final
average. Test predictions from different projects are never pooled. Changes
are routing minus baseline; lower Brier score is better.

| Metric | Four-view baseline | Edge routing | Change |
| --- | ---: | ---: | ---: |
| F1 | **0.6602** | 0.6553 | −0.0049 |
| MCC | **0.4109** | 0.4034 | −0.0075 |
| Balanced accuracy | **0.7086** | 0.7065 | −0.0020 |
| ROC AUC | 0.8088 | **0.8218** | +0.0130 |
| PR AUC | 0.7284 | **0.7402** | +0.0118 |
| Accuracy | **0.7743** | 0.7729 | −0.0014 |
| Brier score ↓ | 0.1784 | **0.1780** | −0.0003 |

| Seed | Baseline F1 | Routing F1 | F1 change | MCC change | PR AUC change |
| --- | ---: | ---: | ---: | ---: | ---: |
| 17 | 0.6040 | 0.6509 | +0.0470 | +0.0628 | +0.0880 |
| 29 | 0.6652 | 0.6419 | −0.0233 | +0.0069 | +0.0020 |
| 43 | 0.6898 | 0.6576 | −0.0322 | −0.0407 | +0.0175 |
| 71 | 0.7197 | 0.6944 | −0.0253 | −0.0225 | −0.0371 |
| 101 | 0.6224 | 0.6318 | +0.0094 | −0.0440 | −0.0113 |

Routing improves macro F1 in **2 of 5 seeds**, MCC in **2 of 5**, and PR AUC
in **3 of 5**. The mean F1 change is small compared with the variation among
the five paired changes (standard deviation **0.0332**). These runs do not
demonstrate a reliable overall improvement.

## Which projects changed?

The table averages each project's *paired* F1 change over five seeds. “Wins”
counts seeds with higher routing F1; ties are possible.

| Project | Baseline mean F1 | Routing mean F1 | Change | Wins / 5 |
| --- | ---: | ---: | ---: | ---: |
| Ant | 0.5387 | 0.5144 | −0.0243 | 2 |
| Camel | 0.4503 | 0.5055 | +0.0552 | 4 |
| Forrest | 0.5333 | 0.2800 | −0.2533 | 0 |
| Ivy | 0.4541 | 0.5021 | +0.0480 | 3 |
| JEdit | 0.4991 | 0.5614 | +0.0624 | 3 |
| Log4j | 0.9620 | 0.9504 | −0.0115 | 0 |
| Lucene | 0.7742 | 0.7694 | −0.0048 | 2 |
| POI | 0.8194 | 0.8071 | −0.0123 | 1 |
| Synapse | 0.5765 | 0.6093 | +0.0328 | 3 |
| Velocity | 0.6740 | 0.6850 | +0.0110 | 3 |
| Xalan | 0.7195 | 0.7538 | +0.0343 | 4 |
| Xerces | 0.9216 | 0.9254 | +0.0038 | 4 |

Across all **60 project-seed pairs**, F1 improves 29 times, worsens 26 times,
and ties 5 times. Camel's gain is the clearest positive pattern; Forrest's
large negative change dominates the headline macro F1 difference.

### Forrest sensitivity and routing diagnostics

Forrest has **six test files, including one defective file**, in every seed.
Its F1 is unchanged in three seeds and worse in seeds 29 and 43. In seed 29,
the routing model misses the defective file; in seed 43, its
validation-selected threshold produces three false positives on the test set.
This makes the equal-project macro F1 sensitive to a few decisions. Only
**2 of Forrest's 29 files** receive both within- and between-community
messages; 18 receive only within-community messages and 9 are isolated. Thus
its F1 loss alone cannot establish that splitting messages is harmful.

As a **post hoc sensitivity check**, omitting Forrest changes the five-seed
mean F1 from **0.6718 to 0.6894** (+0.0177) and gives routing an F1 gain in
4 of 5 seeds. This is not the official 12-project result and should not
replace it. Without Forrest, the mean ROC AUC change is **−0.0003** and PR AUC
change is **+0.0008**. The headline AUC gains therefore do not provide strong
independent evidence of better ranking across the other projects.

Across seeds, about **2,946 of 5,276 files per run** have both message routes,
about **2,131** have only within-community messages, and **199** are isolated.
For files with both routes, the learned final-layer mean weight on the
between-community route is **0.314**. This shows the route is used, but a gate
weight is not a measure of predictive benefit or causal feature importance.

## Conclusion

Keep the plain four-view model as the **reference model**. Edge routing is a
useful, auditable clustering ablation, but five matched seeds do not show a
consistent improvement in the primary macro F1 or MCC. The positive
Forrest-excluded F1 pattern is worth investigating, yet it was identified
after seeing the results and cannot justify changing the headline protocol.
Any next clustering design should be evaluated against the same paired
five-seed baseline before claiming an improvement.
