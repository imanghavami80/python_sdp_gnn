# Improvement plan v2: stronger model, clustering that beats the baseline

Working plan for branch `improve-v2`. All work stays on this branch; nothing is
merged into `dev` until you decide. The research behind it is in
`archive/reports/improvement_research_2026-12-17.md`.

## Goals

1. **Beat the classic baseline.** On the same splits, a Random Forest on the 20
   metrics currently matches our F1 and beats our MCC and AUC (see the table
   below). The model must clearly beat it.
2. **Make cluster fusion better than the baseline**, with the uniform-routing
   control showing that the clusters themselves cause the gain.
3. **Make the results comparable** with published SDP work.

Starting point (final seeds, mean over 5 seeds × 6 projects):

| Model | F1 | MCC | ROC AUC | PR AUC |
| --- | ---: | ---: | ---: | ---: |
| Random Forest, metrics only | 0.646 | 0.428 | 0.802 | 0.722 |
| Baseline (gated fusion) | 0.646 | 0.380 | 0.778 | 0.691 |
| Cluster fusion | 0.647 | 0.383 | 0.777 | 0.689 |

## Rules (unchanged)

- Every change goes behind a command-line option, off by default, so current
  results stay reproducible.
- Decisions use only the **development seeds** (17, 29, 71, 101, 2027). The
  **final seeds** (3, 11, 53, 97, 1009) are run once, at the end.
- **Keep rule:**
  - *Shared changes* (they affect both models): keep only if mean F1 does not
    drop and MCC drops by at most 0.005, for both the baseline and the cluster
    model.
  - *Cluster-only changes:* keep only if the cluster model beats both the
    current cluster model and the baseline on F1 and MCC, and also beats the
    uniform-routing control.
- Test labels are never used for any decision.
- One commit per step on `improve-v2`, with a short result record.

## Final-seed results (2026-12-29, run once)

Seeds 3, 11, 53, 97, 1009; runs in `outputs/promise/v2/final/`; summaries in
`archive/experiments/v2_final_main.md` and `v2_final_ablation.md`.

| Model | F1 | MCC | PR AUC | ROC AUC | Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Baseline (gated fusion + RF blend)** | **0.6719** | **0.4513** | **0.7405** | **0.8148** | **0.1638** |
| Cluster fusion | 0.6685 | 0.4431 | 0.7384 | 0.8147 | 0.1645 |
| Uniform control | 0.6672 | 0.4400 | 0.7363 | 0.8118 | 0.1664 |
| Random Forest | 0.6460 | 0.4283 | 0.7218 | 0.8017 | 0.1649 |
| XGBoost | 0.6411 | 0.4103 | 0.7110 | 0.7930 | 0.1819 |
| Logistic Regression | 0.6297 | 0.3687 | 0.6779 | 0.7653 | 0.1949 |
| Naive Bayes | 0.6144 | 0.3545 | 0.6562 | 0.7402 | 0.2610 |
| SVM | 0.5712 | 0.3457 | 0.6782 | 0.7688 | 0.1781 |

Against the baseline (Wilcoxon over 30 seed × project pairs, Holm):
XGBoost, LR, NB and SVM are significantly worse on F1, MCC, PR and ROC AUC
(p ≤ 0.04); the RF is worse on PR AUC (p = 0.02) but not significantly on F1
(p = 0.09) or MCC (p = 0.21); cluster fusion and the uniform control do not
differ significantly (p ≥ 0.19, negligible effects). Previous final-seed
result (before v2): baseline F1 0.6458, MCC 0.3804.

Ablation (baseline model, F1 / MCC): GNN without RF blend 0.6566 / 0.4173;
NDG only 0.6319 / 0.3809; metrics only 0.6396 / 0.3842; AST only
0.6251 / 0.3441; CFG only 0.5956 / 0.2796. Without the blend, removing NDG,
metrics or AST lowers F1 (0.6448 / 0.6485 / 0.6403) while removing CFG does
not (0.6583). With the blend, removing NDG or AST costs about 1.5 F1 points,
metrics 0.7 and CFG nothing (0.6715). None of the single leave-one-out
differences is significant after Holm correction.

## Order of work

Done: P0, P1 (minimum 50 epochs), P2 (RF blend), R1, R2, R3, R6, R5; P8; rejected: P3, P3-v2, P6a, P4. Current development-seed
reference: baseline F1 0.6885 / MCC 0.4737, cluster 0.6882 / 0.4759.

Next, in this order (the R items answer an external reviewer's comments):

1. **R1** missing-CFG analysis and **R2** clustering-assumption check (analysis
   only, no new training).
2. **R3** ablation and **R6** more classic baselines.
3. **P3** two-stage cluster fusion, together with **R4** the choice of K.
4. **R5** inductive NDG protocol.
5. P4–P8 as below.

Not in the plan yet: re-implementing state-of-the-art models as baselines.
The user will first choose which published models to compare with.

## Reviewer items (R1–R6)

### R1. Classes without a CFG

> **Status: done (2026-12-28).** Test classes pooled per seed, mean over the
> development seeds (baseline; the cluster model is almost identical):
>
> | Subset (test classes per seed, defect rate) | Final F1 / MCC | GNN alone | RF alone |
> | --- | ---: | ---: | ---: |
> | With CFG (468, 42%) | 0.705 / 0.497 | 0.686 / 0.451 | 0.680 / 0.467 |
> | Without CFG (52, 19%) | 0.614 / 0.555 | **0.690 / 0.642** | 0.532 / 0.443 |
>
> The masking works: the GNN is as good on classes without a CFG as on the
> others. But the RF is weak there, so the blend lowers F1 on them by 7.5
> points. Follow-up idea (not run): a blend weight per CFG availability.

**Comment:** how is fusion done when a class has no CFG?
**Fact:** about 10% of classes have no CFG (250 of 2,600; all have an AST).
Fusion masks that view (`view_mask`: zero vector, attention logit −∞), so the
weights are renormalized over NDG, metrics and AST.
**Do:** report F1/MCC/PR AUC separately for classes with and without a CFG,
for the baseline and the cluster model, from the saved predictions; describe
the masking in `docs/model/`.
**Cost:** very small, no new runs.

### R2. Check the clustering assumption

> **Status: done (2026-12-28).** Baseline runs, K = 3, training classes:
> - View weights do differ between classes (mean SD 0.145 per view).
> - Embedding clusters (what the router uses) explain **21%** of the
>   view-weight variance: far more than random clusters (1%; p < 0.05 in 28 of
>   30 runs), but far less than clusters of the view weights themselves
>   (**73%**). The two clusterings barely agree (ARI 0.14). Same result on
>   classes that have all four views (22% vs 74%).
> - So the reviewer is largely right: similar embeddings only weakly imply a
>   similar mix of views. **P3 should route on the trained baseline's view
>   weights (view-usage profiles), not on the embeddings.**

**Comment:** two classes can have similar embeddings but different reasons
for being defective, or different embeddings but need the same mix of views.
**Do:** on the saved baseline runs, measure whether classes in the same
cluster have similar per-class view weights (within-cluster vs
between-cluster spread of the gate weights, and the agreement between
embedding clusters and clusters of the view weights). If they are not
similar, P3 clusters on the view weights instead of the embeddings.
**Cost:** small, no new runs.

### R3. Ablation

> **Status: done (2026-12-28).** Baseline model, development seeds, runs in
> `outputs/promise/v2/r3/` (P0 encoders reused; defaults reproduced P2).
>
> | Views | Without RF blend F1 / MCC | With RF blend F1 / MCC |
> | --- | ---: | ---: |
> | All four | **0.678 / 0.453** | **0.689 / 0.474** |
> | NDG only | 0.653 / 0.419 | – |
> | Metrics only | 0.637 / 0.377 | – |
> | AST only | 0.637 / 0.352 | – |
> | CFG only | 0.581 / 0.280 | – |
> | All minus NDG | 0.657 / 0.411 | 0.673 / 0.444 |
> | All minus metrics | 0.652 / 0.410 | 0.684 / 0.471 |
> | All minus AST | 0.664 / 0.437 | 0.681 / 0.467 |
> | All minus CFG | 0.663 / 0.435 | 0.686 / 0.476 |
>
> Every view adds to the GNN: removing any one lowers F1 by 1.5–2.6 points
> (on 4–5 of 5 seeds). NDG is the strongest single view; CFG the weakest.
> With the RF blend, NDG still matters most (−1.5 F1); metrics overlap with
> the RF; CFG adds almost nothing (−0.2 F1, MCC +0.003).

**Comment:** the contribution of each view, and of clustering, must be shown.
**Change:** `--views` option (for example `--views ndg,metrics`) that masks
the left-out views with the existing `view_mask`.
**Runs** (development seeds, baseline; RF blend on and off):
- single view: NDG only, metrics only, AST only, CFG only;
- leave one view out: all four views minus one;
- full model with and without the RF blend;
- clustering: baseline vs cluster vs uniform control (and R4).
Repeated once on the final seeds at the end.
**Cost:** medium; reuses the P0 encoders.

### R4. Choice of the number of clusters K

> **Status: done (2026-12-29)** for the cluster router, K = 2…6, dev seeds,
> runs in `outputs/promise/v2/r4k/` (K = 3 reproduces P2 exactly). Test F1 /
> MCC with blend: K=2 0.6857 / 0.4763, K=3 0.6882 / 0.4759, K=4 0.6917 /
> 0.4778, K=5 0.6917 / 0.4837, K=6 0.6909 / 0.4854; shared gate 0.6885 /
> 0.4737. None differs significantly from the shared gate (smallest p =
> 0.099). Validation loss is flat across K (0.5781–0.5785), so it cannot pick
> K; per-project validation choice spreads over all K. K = 3 stays the fixed
> default. Record: `archive/experiments/v2_r4_k_sweep.md`.

**Comment:** why K = 3?
**Runs:** K = 1, 2, 3, 4, 5, 6 on the development seeds (K = 1 is "no
clustering"). K is chosen by validation loss only; test scores are reported
for all K as a sensitivity table. Done together with P3, with its winner.
**Cost:** small; reuses the P0 encoders.

### R5. Inductive NDG protocol

> **Implementation (2026-12-29):** `--inductive-ndg`. Training and model
> selection use the graph without test classes and their edges (NDG node
> inputs recomputed); validation is scored on that graph (so the RF blend
> weight ignores test classes); test classes are added back only for
> inference. This is a second protocol to report next to the transductive
> one, not a change to keep or reject.
>
> **Decision (2026-12-29):** the thesis uses the transductive protocol only;
> the `--inductive-ndg` option was removed (code in commit 16dc05c). The
> results below are kept as a record.
>
> **Results (2026-12-29),** dev seeds, F1 / MCC / PR AUC, runs in
> `outputs/promise/v2/r5/` (defaults reproduced P2 exactly):
>
> | Model | Transductive (default) | Inductive |
> | --- | ---: | ---: |
> | Baseline | 0.6885 / 0.4737 / 0.7687 | 0.6725 / 0.4489 / 0.7557 |
> | Cluster | 0.6882 / 0.4759 / 0.7679 | 0.6765 / 0.4524 / 0.7569 |
> | Uniform control | – | 0.6745 / 0.4514 / 0.7570 |
> | Random Forest | 0.6560 / 0.4297 / 0.7308 | (no graph; same) |
>
> Hiding the test classes from training costs 1.2–1.6 F1 points (Camel and
> Synapse most); seeing unlabeled test classes in the graph helps, as
> expected for a transductive GNN. Inductively the model still beats the RF
> (+1.7 F1, +0.019 MCC, 4 of 5 seeds). The cluster model is ahead of the
> baseline (+0.004 F1, +0.003 MCC, 3 of 5 seeds) but only +0.002 / +0.001
> over the uniform control: within noise.

**Comment:** the evaluation mixes transductive and inductive parts; is there
leakage?
**Fact:** test labels are hidden (NaN) and never used; flipping them leaves
every prediction unchanged (tested). AST/CFG encoders are inductive (trained
on training classes). The NDG is transductive: test nodes' features and
edges are in the graph during training.
**Change:** `--inductive-ndg`: test nodes and their edges are removed from the
graph during training and selection, and added back only for inference.
Report both protocols. Also add a short "what each stage sees" table to
`docs/training/`.
**Cost:** medium.

### R6. More classic baselines

> **Status: done (2026-12-28).** Same splits, development seeds, F1 / MCC /
> PR AUC: RF 0.656 / 0.430 / 0.731, XGBoost 0.648 / 0.406 / 0.721,
> LR 0.632 / 0.365 / 0.701, NB 0.628 / 0.373 / 0.689, SVM 0.568 / 0.347 /
> 0.689. Our model (0.689 / 0.474 / 0.769) beats all five on every metric.

**Comment:** baseline methods are needed for comparison.
**Change:** add Naive Bayes, SVM (RBF, class-balanced) and XGBoost to
`scripts/classic_baselines.py`, on the same splits as RF and LR.
**Cost:** small.

## Steps, highest priority first

### P0. Reference runs and classic baselines (must run first)

> **Status: done (2026-12-17).** Runs in `outputs/promise/v2/reference/`
> (their AST/CFG encoders are reused by later steps).
>
> | Dev seeds, mean | F1 | MCC | PR AUC | ROC AUC |
> | --- | ---: | ---: | ---: | ---: |
> | Baseline | 0.6679 | 0.4251 | 0.7232 | 0.7913 |
> | Cluster | 0.6722 | 0.4314 | 0.7224 | 0.7907 |
> | Uniform control | 0.6713 | 0.4298 | 0.7228 | 0.7909 |
> | Random Forest | 0.6560 | 0.4297 | 0.7308 | 0.7901 |
> | Logistic Regression | 0.6317 | 0.3651 | 0.7012 | 0.7688 |
>
> These are the numbers every later step is compared against.

**What:**
1. Run the current defaults on the development seeds for the baseline, the
   cluster model and the uniform control, with full retraining.
2. Add `scripts/classic_baselines.py`, which trains a Random Forest and a
   Logistic Regression on the 20 metrics using the saved `split.csv` of each
   run, and writes the same metrics table.

**Why:**
- The earlier development-seed runs were deleted during the cleanup.
- Every later step is compared against these runs.
- Their saved AST/CFG encoders make later steps fast (`--reuse-upstream-root`).
- RF/LR must be reported next to the model in every table.

**Cost:** about 1–1.5 hours of background computing, plus a few minutes for
RF/LR.

### P1. Train long enough: stopping rule

> **Status: done (2026-12-27). `--min-epochs 50` is now the default (old rule:
> `--min-epochs 10`).** Runs in `outputs/promise/v2/p1/` (P0 encoders reused; the
> default settings reproduced P0 seed 17 exactly).
>
> | Dev seeds, mean F1 / MCC | Baseline | Cluster | Rule |
> | --- | ---: | ---: | --- |
> | P0 (min 10 epochs) | 0.6679 / 0.4251 | 0.6722 / 0.4314 | reference |
> | min 20 | 0.6722 / 0.4440 | 0.6611 / 0.4258 | fail (cluster F1) |
> | min 30 | 0.6659 / 0.4357 | 0.6593 / 0.4251 | fail (both F1) |
> | **min 50** | **0.6783 / 0.4525** | **0.6735 / 0.4459** | **pass** |
> | final 50 | 0.6794 / 0.4564 | 0.6718 / 0.4445 | fail (cluster F1 −0.0004) |
>
> Min 50 is the only rule that passes. Trade-offs: Brier score worsens
> (0.195 → 0.219), baseline PR AUC −0.004, and the cluster model now trails
> the baseline (−0.0048 F1, ahead on 3 of 5 seeds).

**Problem:** two thirds of the selected NDG/fusion checkpoints are the first
allowed epoch (10). The validation loss on 50–150 classes is too noisy to stop
on, and the fusion and cluster experts barely train.

**Change:** test a fixed, pre-declared set of rules on the development seeds:
- minimum epochs 20, 30 or 50 (EMA selection as today);
- `--selection final`: train a fixed number of epochs (50) and keep the EMA
  weights at the end (no early stopping).

**Pick:** the rule with the best mean development-seed F1 that also passes the
shared keep rule.
**Cost:** small; it reuses the P0 encoders, so the whole step takes minutes.

### P2. Use the metrics as well as a Random Forest does: RF hybrid

> **Status: done (2026-12-27). `--rf-blend` is now the default
> (`--no-rf-blend` turns it off).** Runs in `outputs/promise/v2/p2/` (P0 encoders reused;
> with both options off, seed 17 reproduced P1 exactly).
>
> | Dev seeds, mean | F1 | MCC | PR AUC | ROC AUC | Brier |
> | --- | ---: | ---: | ---: | ---: | ---: |
> | P1 baseline | 0.6783 | 0.4525 | 0.7192 | 0.7910 | 0.2192 |
> | P1 cluster | 0.6735 | 0.4459 | 0.7221 | 0.7933 | 0.2200 |
> | Random Forest | 0.6560 | 0.4297 | 0.7308 | 0.7901 | 0.1691 |
> | `--rf-feature` baseline | 0.6585 | 0.4271 | 0.7154 | 0.7854 | 0.2256 |
> | `--rf-feature` cluster | 0.6548 | 0.4187 | 0.7086 | 0.7834 | 0.2302 |
> | **`--rf-blend` baseline** | **0.6885** | **0.4737** | **0.7687** | **0.8147** | **0.1611** |
> | **`--rf-blend` cluster** | **0.6882** | **0.4759** | **0.7679** | **0.8151** | **0.1602** |
>
> `--rf-feature` fails (F1 drops on almost every seed). `--rf-blend` passes:
> better F1 and MCC on 4/5 (baseline) and 5/5 (cluster) seeds, and better than
> the Random Forest on every metric. The validation-chosen RF weight is 0.75 in
> 37 of 60 project runs, 0.5 in 21, 0.25 in 2.

**Problem:** RF on the metrics has MCC 0.428 and ROC AUC 0.802, higher than our
model.

**Change (two variants, tested separately):**
- `--rf-feature`: a Random Forest is trained on the training classes' metrics;
  its out-of-fold probability (5-fold cross-validation inside the training set,
  so no training label predicts itself) becomes one extra input to the metrics
  view. Validation and test classes get the probability of the RF trained on
  all training classes.
- `--rf-blend`: the final probability is `(1 − α)·p_model + α·p_RF`, with α
  chosen from {0, 0.25, 0.5, 0.75} on the validation classes.

**Cost:** small; reuses the P0 encoders.

### P3. Two-stage cluster fusion, starting from the trained baseline

> **Status: run (2026-12-29), rejected by the keep rule.** Implemented as
> profile-cluster experts (`--profile-experts`, design changed by R2: K-means
> on the baseline's view weights, zero-initialized per-cluster logit
> corrections trained after the frozen baseline). Runs in
> `outputs/promise/v2/p3/` (RF blend on).
>
> | Dev seeds, mean | F1 | MCC | Baseline kept (epoch 0) |
> | --- | ---: | ---: | ---: |
> | Baseline | 0.6885 | 0.4737 | – |
> | Current cluster router | 0.6882 | 0.4759 | – |
> | **P3, K by validation (`auto`)** | 0.6880 | 0.4725 | 80% of runs |
> | Random clusters, `auto` | 0.6884 | 0.4735 | 80% |
> | K = 1 (no clustering) | 0.6883 | 0.4728 | 90% |
> | K = 2 / 3 / 4 / 5 / 6 | 0.6883 / 0.6880 / 0.6880 / 0.6872 / 0.6888 | 0.4735 / 0.4730 / 0.4725 / 0.4721 / 0.4742 | 87–93% |
> | Random clusters, K = 3 | 0.6890 | 0.4748 | 90% |
>
> `auto` chose K = 1 in 25 of 30 runs. **Why it fails:** the frozen
> baseline fits its training classes almost perfectly (class-balanced loss
> 0.074 on training classes vs 1.33 on validation), so experts trained on
> training classes learn corrections that only raise validation loss (1.33 →
> 1.43 after one step). Validation therefore keeps the plain baseline. This
> overfitting gap also explains why earlier cluster methods trained on
> training classes could not help.
>
> **P3-v2 (2026-12-29), also rejected.** `--profile-fit validation`: per-cluster
> recalibration `a_k·logit + b_k` fitted on validation classes with 5-fold
> out-of-fold selection (K = 0 allowed). Runs in `outputs/promise/v2/p3v2/`.
>
> | Dev seeds, mean | F1 | MCC | PR AUC |
> | --- | ---: | ---: | ---: |
> | Baseline | 0.6885 | 0.4737 | 0.7687 |
> | **P3-v2, `auto`** | 0.6842 | 0.4646 | 0.7554 |
> | Random clusters, `auto` | 0.6848 | 0.4646 | 0.7575 |
> | K = 1 (one recalibration) | 0.6865 | 0.4672 | 0.7590 |
> | K = 2 / 3 / 4 / 5 / 6 | 0.6802 / 0.6899 / 0.6847 / 0.6877 / 0.6873 | 0.4591 / 0.4734 / 0.4682 / 0.4723 / 0.4702 | 0.759–0.765 |
> | Random clusters, K = 3 | 0.6864 | 0.4654 | 0.7575 |
>
> `auto` chose K = 1 in 24 of 30 runs and never kept the plain baseline, yet
> every variant lowers PR AUC and almost all lower MCC: with 45–150
> validation classes per project, even two parameters per cluster overfit.
> Real clusters do no better than random ones. K = 3 alone is level with the
> baseline (F1 +0.001, MCC −0.000), within noise.

**Problem:** in joint training the experts start random or at zero and barely
move before the checkpoint is chosen, so clustering adds nothing measurable.

**Change** (`--cluster-stage finetune`):
1. Train the baseline as usual and keep its selected checkpoint.
2. Fit K = 3 clusters on the trained baseline's view vectors of the training
   classes.
3. Copy the trained attention gate into all three experts (with tiny noise).
   Add one FiLM layer per expert (scale and shift of the fused vector, starting
   at identity), so each cluster can also change the decision, not only the
   view weights.
4. Fine-tune only the router, the experts, the FiLM layers and the last fusion
   layer for a fixed number of epochs with their own learning rate; centroids
   keep updating from training classes.
5. Validation loss chooses between the baseline checkpoint and the fine-tuned
   cluster checkpoint.

**Control:** the same fine-tuning with uniform routing.
**Cost:** small to medium; the fine-tuning stage is short, and it reuses P0
encoders.

### P6a. Regularize the NDG/fusion stage (pulled forward from P6)

> **Status: run (2026-12-29), all rejected.** Runs in `outputs/promise/v2/p6a/`
> (P0 encoders reused; defaults reproduced P2 exactly).
>
> | Dev seeds, F1 / MCC | Baseline | Cluster |
> | --- | ---: | ---: |
> | P2 (dropout 0.2, weight decay 1e-4) | 0.6885 / 0.4737 | 0.6882 / 0.4759 |
> | (A) weight decay 1e-2 | 0.6882 / 0.4732 | 0.6893 / 0.4763 |
> | (B) dropout 0.5 | 0.6792 / 0.4622 | 0.6741 / 0.4533 |
> | (C) both | 0.6792 / 0.4622 | 0.6741 / 0.4533 |
>
> (A) changes almost nothing: AdamW's decoupled decay is lr × 1e-2 = 1e-5 per
> step. (B) narrows the gap (selected-epoch validation loss 1.44 → 1.13) but
> lowers F1 and MCC for both models, and the cluster model more. The
> overfitting gap is not what limits the scores.

**Problem (found in P3):** the trained baseline nearly memorizes its training
classes (class-balanced loss 0.074 on training vs 1.33 on validation classes).
**Change:** NDG/fusion-stage-only options `--ndg-dropout` and
`--ndg-weight-decay` (AST/CFG encoders unchanged, so P0 encoders are reused).
Defaults today: dropout 0.2, weight decay 1e-4.
**Candidates, fixed before running:** (A) weight decay 1e-2; (B) dropout 0.5;
(C) both. **Pick:** best mean development F1 that passes the shared keep rule
for both models (RF blend on, compared with P2).

### P4. Train on all six projects together, cluster across projects

> **Design fixed before running (2026-12-29):** `--pooled`. Same per-project
> splits and test sets. One AST encoder and one CFG encoder are trained on the
> training classes of all six projects (validation of all six selects their
> epoch); one NDG/fusion model is trained on the disjoint union of the six
> NDGs (no edges between projects), selected on the pooled validation loss
> with the current rules (EMA, ≥ 50 epochs). Metrics and NDG node inputs are
> scaled per project from that project's training classes. The RF blend stays
> per project. The cluster router fits its K = 3 clusters on the pooled
> training classes. Keep rule: the shared rule for both models against P2,
> plus the cluster goal (cluster > baseline and > uniform control).
> A pooled run on a single project reproduces the per-project run exactly
> (tested).
>
> **Status: run (2026-12-29), rejected.** Runs in `outputs/promise/v2/p4/pooled/`.
>
> | Dev seeds, F1 / MCC / PR AUC | Per project (P2) | Pooled (P4) |
> | --- | ---: | ---: |
> | Baseline | 0.6885 / 0.4737 / 0.7687 | 0.6593 / 0.4297 / 0.7492 |
> | Cluster | 0.6882 / 0.4759 / 0.7679 | 0.6580 / 0.4297 / 0.7488 |
> | Uniform control | – | 0.6580 / 0.4279 / 0.7487 |
>
> Pooling lowers F1 by about 3 points for both models, on every seed; only
> POI gains (+1.3). Velocity (−7) and Synapse (−4.5) lose most. With six times
> more data per cluster, the cluster model is still level with the pooled
> baseline (F1 −0.001, MCC 0.000) and with the uniform control. So the lack of
> data per cluster was not what kept clustering from helping.

**Problem:** each expert learns from only about 50–150 classes of one project.

**Change** (`--pooled-training`):
- **One model** is trained on the training classes of all six projects
  (≈1,560 classes), with a learned project embedding and per-project scaling.
- **Graphs:** each project keeps its own NDG; the six graphs are batched
  together as separate components.
- **Clusters** are fitted across projects, so similar classes from different
  projects share an expert.
- **Split and test labels are unchanged:** each project keeps exactly the same
  split, validation is per project, and every project's test classes are
  scored as today with their labels hidden.

**Protocol name for the thesis:** mixed-project training, within-project testing.
**Cost:** medium; it needs a pooled training loop in the evaluator. Full
retraining per round, about 1–2 hours.

### P5. Cluster-aware mixup for the defective class

**Change** (`--cluster-mixup`): in each NDG/fusion training step, add
synthetic training points by mixing the fused vectors (and labels) of two
training classes **from the same cluster**, sampling defective classes more
often. The mixing weight comes from a Beta(0.4, 0.4) distribution. Clustering
decides which classes are similar enough to mix.

**Cost:** small. It is applied to the best setup after P3/P4.

### P6. Hyperparameter search on the development seeds

**Change:** a small random search (about 30 trials) over learning rate,
weight decay, dropout, hidden width and the P1 epoch setting, judged by mean
**validation** loss over the development seeds. Test results are not looked at
during the search.

**Cost:** medium (computing time), mostly in the background with reused
encoders.

### P7. Cross-version protocol, for direct comparison with published work

**Change:** train on the previous release and test on our versions:

| Project | Train version | Test version |
| --- | --- | --- |
| Ant | 1.6 | 1.7 |
| Camel | 1.0 | 1.2 |
| Lucene | 2.2 | 2.4 |
| POI | 2.5 | 3.0 |
| Synapse | 1.1 | 1.2 |
| Velocity | 1.5 | 1.6 |

This is the setting of DBN semantic features, DP-CNN and DTL-DP, so the numbers
can go in the same table.

**Needs:** the older CSVs, source releases and bytecode, and running the
preparation pipeline for six more versions.
**Cost:** high. Do it after the model is settled.

### P8. Statistical tests for the thesis

> **Status: done (2026-12-29).** `run_seeds.py summarize --reference X` adds
> Wilcoxon signed-rank tests over (seed, project) pairs, Holm-adjusted per
> metric, and Cliff's delta with magnitudes. Dev-seed check against the
> baseline: cluster ≈ baseline on every metric (p ≥ 0.40, negligible); RF,
> XGBoost and LR are significantly worse on F1 (p 0.03 / 0.02 / 0.0001,
> small effects) and on PR/ROC AUC (p ≤ 0.001).

Wilcoxon signed-rank tests over the seed × project pairs, with Cliff's delta
effect sizes, comparing cluster fusion, the baseline, the uniform control,
Random Forest and Logistic Regression. Added to the summary script.
**Cost:** small.

### Optional, only if needed

- **A semantic view:** frozen UniXcoder or CodeT5+ embeddings of each class,
  with long classes split into chunks and averaged. It runs on the Mac's GPU
  (MPS).
- **Balance and diversity loss:** keeps the experts' cluster usage balanced
  and their view weights different. Worth adding only if P3/P4 show expert
  collapse.

## Not repeated (already tried and rejected)

- **Cluster information as features:** cluster IDs or memberships as inputs
  (metrics clusters, HDBSCAN), and the cluster defect-rate feature.
- **Leiden communities:** as features, as a community GNN, and for edge routing.
- **Cluster losses and reweighting:** prototype/cluster auxiliary loss,
  cluster-balanced loss reweighting, cluster-guided gate adjustment.
- **Expert variants trained jointly:** zero-initialized experts, and
  per-cluster heads trained jointly from zero.
- **Other model changes:** NDG-stage ensembles, size-aware pooling, AST
  LayerNorm, reverse CFG edges, metrics as NDG input, edge-count weights.
