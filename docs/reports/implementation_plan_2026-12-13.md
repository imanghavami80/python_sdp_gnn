# Implementation plan (2026-12-13)

This plan turns the [code review](code_review_2026-12-13.md) into ordered steps. Claude carries
out the steps; you review and approve. Item IDs (C1, M1, ...) refer to the review.

## Ground rules

1. **Branch.** All work happens on a new branch, `improve/review-plan`, created from `dev`. There
   is one commit per step (or sub-step). Nothing is pushed or merged without your approval.
2. **New behavior sits behind a CLI flag.** Defaults stay as they are until a step is accepted, so
   the current seed-43 results stay reproducible at every commit.
3. **Two sets of seeds.**
   - **Development seeds** `17, 29, 71, 101, 2027`. These decide whether a change is kept.
   - **Final seeds** `3, 11, 53, 97, 1009`. These are run **once, at the end**, for the numbers in
     the thesis. Making repeated decisions on the development seeds slowly overfits them. The final
     seeds give an unbiased number.
   - Seed 43 is kept only as a historical reference.
4. **Decision rule, fixed now:** a change is kept if the **mean macro F1 over the 5 development
   seeds** does not decrease and mean macro MCC does not fall by more than 0.005. It is checked for
   the model the change targets (both models for shared changes). If F1 rises but MCC falls more
   than that, I report it and you decide.
5. **Fair comparison.** Every change to the shared pipeline applies to both the baseline and the
   cluster model, and both are re-evaluated together.
6. **Each step ends with:** tests passing, a short result entry in `experiments/`, a commit, and a
   one-paragraph status message to you.

Cost estimate: one run (6 projects) takes about 3.5 minutes on CPU. Evaluating a step
(2 models × 5 seeds) therefore takes about 35 minutes, or 1–2 hours for steps that retrain the
encoders several times (cross-fitting).

---

## Steps

### Step 0: Multi-seed tooling
- Add `scripts/run_seeds.py`. It runs `evaluate_ndg_within_project.py` for a list of seeds and
  models into separate output folders. It then writes a table: mean and SD over seeds, per-project
  means, and paired differences between the two models.
- Tests for the aggregation.
- **Commit:** `feat(eval): multi-seed runner and aggregation`.

### Step 1: Measure the current code (C1)
- No model change. Run the baseline and the cluster model on the 5 development seeds.
- Write `experiments/devseeds_current.md`. This is the reference that every later step is compared
  against.
- **Check:** if clustering is not better on average, we still continue. Steps 3–6 exist to make
  the comparison less noisy.

### Step 2: Cleanup with no effect on predictions (review Section 5)
- Delete the legacy javalang AST/NDG code and its tests, and add tests for the JavaParser output.
- Remove the fallback and placeholder leftovers, merge the duplicated AST/CFG trainers into
  `src/thesis_project/training/`, fix the "file-level" wording, and delete `lib/`.
- The javalang vocabulary removal is **not** done here (it changes numbers; it moves to Step 7).
- **Check:** rerun seed 43 for both models. The test probabilities must be **identical** to the
  saved runs.
- **Commit(s):** `refactor: remove legacy javalang paths`, `refactor: shared upstream trainer`.

### Step 3: Stable selection and threshold (C2, C3)
- Add flags: `--selection {loss,smoothed,ema}`, `--min-epochs`, `--threshold {val_f1,fixed}`, and an
  optional NDG-stage learning rate.
- Evaluate a small, fixed set of combinations on the development seeds (no open-ended search):
  1. smoothed + threshold 0.5
  2. EMA + threshold 0.5
  3. the better of 1–2 with `--min-epochs 10`
- Keep the best combination under the decision rule and make it the default.
- **Commit:** `feat(training): stable checkpoint and threshold selection`.

### Step 4: Seed ensembling (C4)
- Add `--ensemble N`: train the NDG/fusion stage N times with different seeds and average the
  probabilities. Try N = 5.
- **Commit:** `feat(training): NDG-stage seed ensemble`.

### Step 5: Cross-fitted upstream embeddings (M1): skipped
- Skipped by decision on 2026-12-13. Measured on the step-3 runs, frozen AST/CFG embeddings
  separate training classes much better than held-out classes (logistic-regression ROC AUC
  0.88 vs 0.75 for AST, 0.87 vs 0.72 for CFG). This remains a known limitation.

### Step 6: Clustering (cleanup of expert routing plus new clustering methods)
Fixed before any run. Every candidate keeps the step-3 defaults and reuses the step-1
AST/CFG encoders. K = 3 clusters everywhere (as before), K-means++ with 20 restarts and the
run seed. Clusters are fitted on training classes only.

Candidates:
- **A. Expert routing, cleaned up** (`--fusion cluster`): experts start at zero, so the model
  starts identical to the baseline (M10), and routing during training uses dropout-free vectors
  (M11). Control: the same with uniform routing.
- **B. Local classifier heads** (`--cluster-method local-heads`, gated fusion): K-means on the
  training classes' scaled metrics. Each cluster adds a zero-initialized linear correction to the
  final logit, weighted by the class's soft membership (softmax of negative squared distance,
  temperature = mean squared distance of training classes to their nearest centroid).
- **D. Cluster defect-rate feature** (`--cluster-method defect-rate`, gated fusion): the same
  metric clusters. Each class receives the membership-weighted logit of its clusters' smoothed
  training defect rate (m-estimate, m = 10, toward the overall training rate) as a 21st metric.
  Training classes get out-of-fold values (5 source-file-grouped folds) so their own label is
  never used.

Decision: a clustering method counts as an improvement if its mean macro F1 **and** MCC over
the development seeds exceed the step-3 baseline (F1 0.6679, MCC 0.4251). If B or D improves,
it is also tested together with A. The best method is then confirmed once on the final seeds.

### Step 7: Encoder improvements (M2, M4, M6, then M3, M5)
- 7a, no re-extraction, fixed before any run. Each option is tested alone against the step-3
  defaults on the development seeds, for both models, with full AST/CFG retraining:
  - `--graph-pooling size-aware` (M2): AST and CFG pooling concatenate the attention average,
    mean, max and log(1 + node count).
  - `--ast-norm layer` (M4): LayerNorm instead of BatchNorm in the AST GIN layers (GraphNorm is
    not tried).
  - `--cfg-reverse-edges` (M6): CFG messages also flow backwards, as separate edge types.
  - Usual rule per option: kept if mean F1 does not drop and MCC drops by at most 0.005, for both
    models. Options that pass are then run together once; the combination is kept only if it
    passes the same rule against the step-3 defaults.
- 7b, with AST re-extraction: fold leaf nodes into their parents (M3), `log1p(depth)` (M5), and the
  javalang vocabulary removal. Rerun the preparation audit.
- **Commits:** one per accepted change.

### Step 8: NDG inputs (M7, M8)
- Fixed before any run. Both options change only the NDG/fusion stage, so they reuse the step-1
  AST/CFG encoders, and each is tested alone against the step-3 defaults, for both models:
  - M7 `--ndg-node-input dependencies+metrics`: the NDG node input is the 19-value dependency
    signature concatenated with the 20 training-scaled PROMISE metrics.
  - M8 `--ndg-edge-counts outputs/promise/ndg_v2/graph_index.csv`: each NDG edge attribute is
    the type embedding plus log(1 + number of references); inverse edges share the count. Counts
    come from the step-8 re-extraction, accepted only if its edges are byte-identical to the
    audited NDG.
  - Usual rule per option (both models keep F1, lose at most 0.005 MCC). If both pass, the
    combination is run once and kept only if it passes the same rule.
- Fix the for-loop scope leak found in step 2: JavaParser keeps a `for` variable visible after
  the loop, so a later same-named field call gets the wrong target. The fix goes into
  `JavaSourceAnalyzer.java` and is applied in the same NDG re-extraction.
- M9 (unsupervised pretraining) is **deferred**. It is a larger project; it is worth doing only if
  time allows after Step 10.

### Step 9: Baselines and ablations (review Section 4)
- Logistic Regression and Random Forest on the 20 metrics, using the same splits and seeds.
- Single-view and leave-one-view-out runs of the final model.
- Optional: repeated grouped 5-fold CV as an extra protocol.

### Step 10: Final evaluation and documentation
> **Status (2026-12-15): done.** Baseline, cluster and the uniform-routing control were run
> once on the final seeds; Step 9 (extra baselines/ablations) was skipped by decision.
> Cluster F1 0.6471 vs baseline 0.6458 (on par). See
> [step10_final_results.md](../../experiments/step10_final_results.md).

- Run the final configuration (baseline and cluster), the baselines and the ablations **once** on
  the final seeds.
- Update the README, `docs/` and `experiments/` with the final numbers.
- Ask you about merging `improve/review-plan` into `dev`.

---

## What you will get after each step
- A commit on `improve/review-plan`.
- One table: development-seed means for both models, before and after the change.
- A clear keep or reject decision according to rule 4.
