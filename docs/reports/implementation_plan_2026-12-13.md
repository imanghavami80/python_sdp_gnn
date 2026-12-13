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

### Step 5: Cross-fitted upstream embeddings (M1)
- Add `--cross-fit K` (default 5). Training-row AST/CFG embeddings come from fold models that did
  not see those rows. Validation/test embeddings come from the full-train model.
- With cross-fitting, re-check the out-of-fold threshold option from C3.
- **Commit:** `feat(training): cross-fitted AST/CFG embeddings`.

### Step 6: Cleaner cluster router (M10, M11)
- Initialize the expert queries to zero, so the cluster model starts exactly as the baseline.
- Compute routing from eval-mode vectors.
- Evaluate the **cluster model only** against Step 5's cluster model, and include the
  uniform-routing control.
- **Commit:** `feat(fusion): baseline-equivalent expert initialization`.

### Step 7: Encoder improvements (M2, M4, M6, then M3, M5)
- 7a, no re-extraction: size-aware pooling (M2), LayerNorm or GraphNorm in the AST encoder (M4),
  typed reverse CFG edges (M6). Each one is accepted or rejected separately.
- 7b, with AST re-extraction: fold leaf nodes into their parents (M3), `log1p(depth)` (M5), and the
  javalang vocabulary removal. Rerun the preparation audit.
- **Commits:** one per accepted change.

### Step 8: NDG inputs (M7, M8)
- M7: test `--ndg-node-input {dependencies,dependencies+metrics}`.
- M8: test edge-multiplicity features (needs an NDG re-extraction that keeps the counts).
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
- Run the final configuration (baseline and cluster), the baselines and the ablations **once** on
  the final seeds.
- Update the README, `docs/` and `experiments/` with the final numbers.
- Ask you about merging `improve/review-plan` into `dev`.

---

## What you will get after each step
- A commit on `improve/review-plan`.
- One table: development-seed means for both models, before and after the change.
- A clear keep or reject decision according to rule 4.
