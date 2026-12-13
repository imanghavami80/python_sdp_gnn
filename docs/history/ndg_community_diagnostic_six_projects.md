# NDG community diagnostic: six-project dataset

**Date:** 2026-10-30. **Finding:** the NDGs have substantial community structure.
POI and Xalan provide the strongest training-only evidence that communities
could address errors remaining in the four-view model. This is a reason to
test a community method, not a measured prediction improvement.

## What was checked

Leiden was applied separately to each project's full unlabeled NDG. Original
directed typed edges were projected to undirected pairs, weighted by the number
of typed connections. Added GNN inverse edges and self-links were excluded.
Resolution 1 was fixed for the primary analysis; 0.5 and 2 were sensitivity
checks. Five seeds were used: 17, 29, 43, 71 and 101.

Labels came **only from the completed baseline's training partition**. Its
saved out-of-fold predictions were reused; each fold's known class-weighted
loss odds shift was reversed before computing residuals. This analytic
adjustment does not guarantee calibration. No new GNN was trained, no outer
validation/test labels were analyzed, and no final model was changed.

## Structural results

| Project | Communities | Isolated classes | Weighted modularity | Stability ARI |
| --- | ---: | ---: | ---: | ---: |
| Ant | 24 | 8 | 0.486 | 0.822 |
| jEdit | 8 | 1 | 0.566 | 0.782 |
| Lucene | 13 | 4 | 0.609 | 0.811 |
| POI | 20 | 11 | 0.548 | 0.838 |
| Synapse | 21 | 12 | 0.514 | 0.769 |
| Xalan | 83 | 59 | 0.656 | 0.872 |

ARI measures agreement between random starts on non-isolated classes: 1 means
identical partitions. Stability is reasonably high, with some uncertain
boundaries. All detected communities are connected in the undirected graph.

Modularity was also checked against 20 degree-preserving randomized graphs.
For this comparison, **both observed and randomized graphs are unweighted and
restricted to the largest connected component**; these scores differ from the
weighted table above. Observed/null-mean modularities were Ant 0.436/0.255,
jEdit 0.530/0.265, Lucene 0.587/0.296, POI 0.514/0.255, Synapse 0.477/0.305,
and Xalan 0.624/0.260. Every observed value exceeded all 20 null values.
The observed modularity therefore is not readily explained by node degrees
alone under this reference model.

Xalan's 83 communities include **59 isolated classes**. The other 24 contain
826 classes. Many singleton communities do not mean that most classes are
isolated. A future model needs an explicit singleton fallback.

Projection choices matter: weighted versus unweighted partition ARI is only
0.421 in Ant, but approximately 0.818 in POI and 0.816 in Xalan. Directed versus
undirected ARIs are 0.908 in POI and 0.869 in Xalan. The two strongest cases are
less sensitive to these choices than Ant.

## Do communities explain prediction errors?

We compared between-community training-label and adjusted-OOF residual
variation with 499 whole-source-file permutations, within file-size and
weighted-degree quartile strata. This controls group size and approximates
degree conditioning. Different community defect rates alone are insufficient;
the residual analysis asks whether the baseline leaves community-related errors.

The initial residual reference highlighted Ant, Lucene, POI and Xalan. A more
conservative sensitivity check excludes communities with fewer than **20
training classes**, without selecting on labels or error magnitude:

| Project | Large-community residual reference q | Interpretation |
| --- | ---: | --- |
| Ant | 0.150 | Initial project-wide evidence weakens |
| jEdit | 0.072 | Tentative |
| Lucene | 0.240 | Initial project-wide evidence weakens |
| POI | **0.006** | Strongest exploratory case |
| Synapse | 0.348 | Weak project-wide evidence |
| Xalan | **0.006** | Strongest exploratory case |

These sensitivity q values apply BH adjustment across the six projects.
The primary label/residual references use a separate adjustment across their
12 hypotheses. These are **exploratory reference values**, not confirmatory
significance tests: OOF fits share training data, graph observations depend
on one another, and degree quartiles cannot control all feature dependence.

Examples of persistent, centered residuals after the class-weight adjustment:

- **POI community 0:** 37 training classes, about **+20.9 percentage points**
  above the project's mean residual; the positive direction repeats in all
  six folds. It contains 33 defective classes, while its mean adjusted score
  is about 0.643.
- **Xalan community 0:** 77 training classes, **+13.9 points**, positive in all
  six folds. Community 8 has 63 training classes, **−16.1 points**, negative in
  all six folds. Both directions repeat across the two OOF repeats.

Positive means relative underprediction; negative means relative
overprediction. These are group averages, not classification error rates or
F1 improvements. No matching test-set correction has been evaluated.

## Recommended next model experiment

Test a **small shared community-context branch** before restoring a full
community-level GNN:

1. Use label-free Leiden communities at the fixed primary resolution.
2. Train the ordinary file/class-level NDG encoder.
3. For each class, average the embeddings of other classes in its community,
   excluding its own source-file group to reduce self-duplication.
4. Add that context through a shared gate, initialized near zero. Use the
   ordinary NDG embedding when no other community members are available.
5. Keep the AST, CFG, Metrics and attention-fusion paths unchanged.

The two-layer NDG already captures local neighborhoods. Roughly 19% of POI's
and 32% of Xalan's within-community ordered class pairs are more than two
hops apart, so community pooling can supply context beyond that receptive
field. This does not guarantee that the extra context is useful.

Compare the unchanged baseline, this context branch, and a parameter-matched
control with shuffled community assignments preserving group sizes and
isolated-class handling. Keep all six projects in the official macro result;
do not restrict evaluation to POI/Xalan because their diagnostics look better.
Use several matched seeds before claiming a gain. The context branch and
prediction experiment are **not implemented by this diagnostic**.

This follows the earlier historical community experiment while removing its
extra community graph/GNN as the first test. Mean community context is an
existing idea; research novelty and benefit still need literature comparison
and controlled evidence.

## Evidence and reproduction

Full outputs: `outputs/promise/diagnostics/leiden_ndg_seed43/`, especially
`community_report.md`, `community_summary.json`, `resolution_diagnostics.csv`,
and each project's community assignments/training diagnostics. The manifest
records input, baseline split and OOF prediction hashes plus library versions.

```bash
# Optional dependencies are already installed in the current environment.
.venv/bin/pip install -r requirements-community-diagnostic.txt
.venv/bin/python scripts/diagnose_ndg_communities.py \
  --baseline-dir outputs/promise/within_project/six_project_clean_four_view_seed43 \
  --oof-dir outputs/promise/within_project/six_project_cluster_diagnostic_seed43 \
  --seed 43 \
  --output-dir outputs/promise/diagnostics/leiden_ndg_seed43_repeat
```

Use a fresh output folder. This performs community detection and descriptive
null comparisons, not GNN training or a defect-prediction experiment.

References: [Leiden paper](https://doi.org/10.1038/s41598-019-41695-z),
[resolution and partition documentation](https://leidenalg.readthedocs.io/en/stable/reference.html).
