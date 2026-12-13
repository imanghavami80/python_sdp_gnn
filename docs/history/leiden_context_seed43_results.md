# Leiden community context: seed-43 results

Historical experiment: this implementation has been removed and replaced by
[online cluster-routed fusion](../docs/features/cluster_fusion.md).

All three runs completed on the same six projects and 594 held-out classes.
Extracted-input fingerprints, source-file splits, and recorded core package
versions match. The comparison uses equal-project macro metrics.

| Metric | Four-view baseline | Leiden context | Shuffled context |
| --- | ---: | ---: | ---: |
| F1 | 0.69651794 | 0.69651794 | 0.69651794 |
| MCC | 0.46113270 | 0.46113270 | 0.46113270 |
| Balanced accuracy | 0.72805580 | 0.72805580 | 0.72805580 |
| Precision | 0.62877562 | 0.62877562 | 0.62877562 |
| Recall | 0.79846619 | 0.79846619 | 0.79846619 |
| ROC AUC | 0.85233493 | 0.85237847 | 0.85237847 |
| PR AUC | 0.79611548 | 0.79614947 | 0.79614947 |
| Brier score (lower is better) | 0.16039826 | 0.16040889 | 0.16040084 |

**No classification improved or worsened.** In both context runs, every held-out
class received the same binary prediction as the baseline. The probabilities
and validation-selected thresholds changed slightly, so these are not copied
results or completely identical models. Maximum absolute test probability
changes were 0.000989 for Leiden and 0.001158 for shuffled context. The tiny
ROC/PR changes also occur in the shuffled control and do not establish a
benefit from real communities.

## Per-project result and effective model change

| Project | F1 in all three runs | Selected NDG epoch in all runs | Mean residual / NDG embedding norm, Leiden |
| --- | ---: | ---: | ---: |
| Ant | 0.507463 | 6 | 0.0466% |
| jEdit | 0.666667 | 5 | 0.0266% |
| Lucene | 0.804348 | 12 | 0.1001% |
| POI | 0.844828 | 2 | 0.0245% |
| Synapse | 0.588235 | 2 | 0.0247% |
| Xalan | 0.767568 | 2 | 0.0409% |

Ratios were measured by replaying the saved checkpoints in evaluation mode,
capturing the NDG embedding immediately before the adapter, then averaging
`norm(context residual) / norm(original NDG embedding)` across project nodes.
No training or additional fitted model was run for this analysis.

## What happened

Leiden communities were generated and used. Shuffling substantially changed
the assignments: active-node ARI against Leiden ranged from -0.002 to 0.042.
Context was available for roughly 93%-99.7% of project classes. The residual
output matrices became nonzero, and eligible-class mean gates were about
0.093-0.118. Thus, the branch was connected and had learned a small correction.
Its contribution nevertheless remained negligible relative to the original
NDG representation.

The initialization deliberately made the output projection zero and the gate
small. At the first backward pass, that zero output projection blocks direct
loss gradients to the adapter's preceding projection and gate; the output
projection can learn first. This is a property of this conservative design,
not evidence that an optimizer was omitted. Full-graph training performs one
optimizer step per NDG epoch. POI, Synapse, and Xalan select epoch 2, leaving
very few updates for the new branch at the checkpoint actually evaluated.
Other projects also retain the same selected epoch as their baselines.

The observed residual size is established. How much initialization, gate
attenuation, early checkpoint selection, or redundant context each contributed
is not established by these runs. Community averaging may also discard useful
member-specific signals, and structural communities need not predict defects.
These remain possible explanations rather than demonstrated causes.

## Interpretation and next decision

This implementation **did not improve the model on seed 43**, and actual
communities did not outperform shuffled context. The earlier training-only
community diagnostic was motivation for an experiment, not a guarantee of gain.
The current result does not demonstrate a new data-quality problem or that
every clustering approach must fail. It provides limited evidence about the
potential of community context because the learned perturbation stayed tiny.

Before running many seeds, a useful next controlled test would address this
weak intervention: predeclare a modest nonzero adapter initialization and
evaluate actual and shuffled memberships with identical training settings.
Use training/validation behavior to check that the branch meaningfully changes
representations. Keep the baseline and all six projects; do not tune to test
scores or force a larger residual simply to obtain different predictions.
If an active branch still matches its shuffled control, there is little reason
to pursue this particular community mechanism. No such modification has been
made as part of this result analysis.

Run folders under `outputs/promise/within_project/`:

- `six_project_clean_four_view_seed43`
- `six_project_leiden_context_seed43`
- `six_project_shuffled_context_seed43`
