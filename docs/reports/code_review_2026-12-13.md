# Code review and improvement plan (2026-12-13)

Scope: the documentation in `docs/`, the proposal, all code in `src/` and `scripts/`, the tests,
the saved seed-43 outputs and the earlier experiment notes in `MY_FOLDER/`. **No code was changed.**
The full test suite passes (123 tests).

Every item has a **result risk**: what could happen to the reported scores if we change it.

- **Likely gain**: well-established practice that should raise or stabilize scores.
- **Uncertain**: worth testing, but it could go either way.
- **Neutral**: cleanup only; predictions do not change.
- **Changes numbers**: the code is not wrong, but the change alters random initialization or
  vocabularies, so seed-43 numbers will move.

---

## 1. Summary: the five most important findings

1. **The clustering gain is not yet established.** It rests on one seed (43). In the earlier
   five-seed check (`MY_FOLDER/cluster_fusion_multiseed_results.md`), the same cluster fusion was
   *worse* than the baseline on average (macro F1 0.6721 vs 0.6779). That check used a slightly
   different collection (jEdit/Xalan instead of Camel/Velocity). The current six projects have
   never been evaluated on more than one seed. Fix this first, because every other decision depends on it.
2. **Checkpoint selection is mostly noise.** The NDG/fusion stage trains full-batch: one epoch is
   one optimizer step. POI and Synapse select **epoch 2**, which is two gradient steps from random
   initialization, in *both* the baseline and the cluster model. In those projects, the cluster
   experts are their random initial values plus two steps. Any difference there is not learned
   cluster behavior.
3. **The validation-tuned threshold makes test F1 worse.** With a fixed threshold of 0.5, the
   saved predictions give a higher macro F1 for both models (baseline 0.6716 → 0.6870, cluster
   0.6963 → 0.7034). Validation sets have only about 46–150 classes, so the F1-optimal threshold
   overfits them.
4. **The fusion stage overfits the upstream embeddings (a stacking leak).** The AST and CFG
   encoders are trained on the training classes. They then produce embeddings for those *same*
   classes, and the fusion classifier learns from those embeddings. Training-row embeddings are
   therefore much more separable than validation/test embeddings. This fits the pattern in the
   histories: training loss keeps falling while validation loss rises after only 2–6 steps.
   Cross-fitting (Section 3, M1) is the standard fix and is likely to improve results.
5. **About 20% of the code is dead.** It is the legacy `javalang` AST/NDG path. Production uses
   JavaParser through `JavaSourceAnalyzer.java`, but the old code is still imported, and some
   tests check the dead code instead of the real path.

---

## 2. My understanding of the project, for you to confirm

- Prediction unit: one PROMISE class. There are six projects (Ant 1.7, Camel 1.2, Lucene 2.4,
  POI 3.0, Synapse 1.2, Velocity 1.6) and 2,600 classes. Each project gets its own model.
- Views: **AST** (JavaParser, GIN + attention pooling), **CFG** (Soot bytecode, edge-typed
  GATv2), **NDG** (JavaParser Symbol Solver, 7 relation types + inverse edges, relational GATv2),
  and **Metrics** (20 log1p PROMISE metrics, MLP projection).
- Training: AST and CFG encoders are trained first and then frozen. NDG, the four projections,
  fusion and the classifier are then trained together on the full graph (transductive). There is
  one grouped 60/20/20 split. The checkpoint is chosen by validation loss and the threshold by
  validation F1.
- Clustering (your proposal requirement): a project-local online spherical K-means (K=3) over the
  four projected view vectors. Soft memberships mix three attention "experts" that decide how much
  weight each view gets.
- Deviations from the proposal (fine, as you said): GIN instead of GAT for the AST; clustering is
  used for fusion routing rather than as extra NDG node features (that variant was tried and
  removed, see `MY_FOLDER/metric_cluster_features_results.md`). The cross-project scenario from
  the proposal is not implemented.

The data preparation (mapping, strict parsing, no placeholder graphs, checksums, audit) is
careful and correct. I found no problems in it that affect results.

---

## 3. Issues in the model and training code

### C. Evidence and selection: these decide whether the gain is real

| ID | Issue | Evidence | Recommendation | Result risk |
|---|---|---|---|---|
| C1 | One seed on the current collection | The README and `experiments/` report seed 43 only. The earlier five-seed check showed −0.58 pp F1 for clustering. | Run baseline and cluster with **new** seeds (for example 17, 29, 71, 101, 2027) on the current six projects. Report the mean over seeds. Decide what to keep from that mean, not from seed 43. | Neutral (measurement only) |
| C2 | Selection by single-step validation loss is noisy | [within_project.py:108-142](../../src/thesis_project/training/within_project.py#L108-L142): full-batch training, one step per epoch. POI/Synapse pick epoch 2. In the AST history, Synapse validation loss jumps between 0.72 and 1.32 from one epoch to the next. | (a) Select on a **smoothed** validation curve (moving average over 3–5 epochs). (b) Keep an **EMA of the weights** (or average the last N checkpoints) and evaluate that. (c) Set a minimum number of epochs before selection (for example 10). (d) Lower the NDG-stage LR (for example 3e-4) so one epoch is a smaller step. | Likely gain (stability, especially Synapse/POI) |
| C3 | Threshold chosen by validation F1 overfits | [ndg.py:135-143](../../src/thesis_project/training/ndg.py#L135-L143). Fixed 0.5 is better on test for both models. `MY_FOLDER/selection_stability_next_steps.md` shows the bootstrap threshold ranges from 0.21 to 0.76 for one checkpoint. | Because the loss already uses `pos_weight` = neg/pos, **0.5 is the principled default**. Alternatives: choose the threshold on out-of-fold predictions (this comes free with M1), or shrink it toward 0.5. **Fix the rule before looking at new-seed test results.** | Likely gain |
| C4 | Single models, no ensembling | Each project result is one model from one seed. | **Seed ensembling**: train the NDG/fusion stage with 3–5 seeds and average the probabilities. This is standard practice, cheap here (NDG stage ≈ seconds), and reduces exactly the variance seen in C1–C3. | Likely gain |

### M. Implementation details that probably cost performance

| ID | Issue | Where | Recommendation | Result risk |
|---|---|---|---|---|
| M1 | **Stacking leak**: upstream embeddings for training rows are in-sample | [evaluate_ndg_within_project.py:158-177](../../scripts/evaluate_ndg_within_project.py#L158-L177) encodes every row with a model trained on the training rows | **Cross-fit**: split the training rows into k=5 source-file-grouped folds. Each fold's AST/CFG embeddings come from a model trained on the other folds. Validation/test rows use the full-train model (or the mean of the fold models). The fusion stage then sees the same embedding quality at train and test time. Cost: about 5× AST/CFG training time (still a few minutes). | Likely gain (the largest methodological one) |
| M2 | Attention pooling discards graph size | [ast_encoder.py:61-77](../../src/thesis_project/models/ast_encoder.py#L61-L77) uses a softmax-weighted average, also used by CFG. Size (LOC, node count) is a strong defect signal. | Concatenate `[attention_pool, mean_pool, max_pool, log(num_nodes)]` before the output projection. This mostly helps the AST and CFG encoders on their own. | Uncertain–likely gain |
| M3 | AST graphs are noisy and large | `SimpleName` is 429k of 1.34M nodes (32%). Mean 516 nodes, max 18,831. 3 GIN layers see only 3 hops. | Fold `SimpleName`/`Modifier`/`PrimitiveType` leaves into their parent as features. Graphs shrink by about 40% and become deeper in effect. Consider 4–5 layers afterwards. Needs re-extraction. | Uncertain (likely gain, changes numbers) |
| M4 | AST BatchNorm mixes node statistics across graphs of very different sizes | [ast_encoder.py:106-107](../../src/thesis_project/models/ast_encoder.py#L106-L107). One 18k-node class dominates the batch statistics, which may explain the validation-loss spikes. | Use LayerNorm (as CFG/NDG already do) or PyG `GraphNorm`. | Uncertain–likely gain |
| M5 | AST depth normalized per graph | [ast_encoder.py:23-24](../../src/thesis_project/models/ast_encoder.py#L23-L24): `depth / max_depth`. Absolute nesting depth is lost. | Use `log1p(depth)` instead (or in addition). | Uncertain |
| M6 | CFG message passing runs forward only | [cfg_encoder.py:120-130](../../src/thesis_project/models/cfg_encoder.py#L120-L130): no reverse edges. With 3 layers, a node sees only its 3 predecessors. | Add reverse edges with separate edge types, exactly as the NDG already does ([ndg.py:63-80](../../src/thesis_project/training/ndg.py#L63-L80)). | Likely gain (small) |
| M7 | NDG view only propagates a 19-value degree signature | [ndg_node_inputs.py](../../src/thesis_project/features/ndg_node_inputs.py). Metrics never travel along dependency edges, but neighbor complexity and coupling are the main reason to use a dependency graph in SDP. | Test an NDG input of `[dependency signature ‖ scaled metrics]`. Or test a second NDG pass over the fused class vectors (contextual fusion). Check first whether an earlier variant already did this. Only `ndg_structural_features` is documented as worse. | Uncertain |
| M8 | NDG edge multiplicity is dropped | Edges are unique per (source, target, type). Ant has 5,998 typed edges over 3,863 node pairs. A class calling another 30 times looks the same as one call. | Add `log1p(count)` as an edge feature alongside the type embedding. | Uncertain (small) |
| M9 | Upstream encoders learn from about 150–450 graphs | Per-project AST/CFG training | Pretrain the AST/CFG encoders **without labels** on all classes of all six projects (plus unlabeled source classes), for example with masked node-type prediction or graph contrastive learning. Then fine-tune per project. This is label-free and consistent with the transductive protocol. Larger effort. | Uncertain–likely gain |
| M10 | Cluster experts start different from the baseline | [cluster_fusion.py:32-36](../../src/thesis_project/models/cluster_fusion.py#L32-L36): queries `normal(std=0.15)`. Combined with C2, models selected at epoch 2 are random perturbations of the gate. | Initialize `queries` to **zero**. The cluster model then starts exactly as the baseline, and any difference must be learned. This is the cleanest argument for your thesis: "clustering adds only what training finds useful". | Changes numbers; uncertain |
| M11 | Routing during training uses dropout-noised vectors | The router receives `projected` from a `model.train()` forward pass, but centroids are updated from eval-mode vectors ([within_project.py:110-122](../../src/thesis_project/training/within_project.py#L110-L122)). | Compute memberships from an eval-mode, no-grad projection (it is already detached), so train and eval routing match. | Uncertain (small) |

---

## 4. Evaluation and reporting gaps (thesis credibility, not scores)

1. **No classical baseline.** No Logistic Regression or Random Forest on the 20 metrics exists.
   Reviewers will ask for it first. If RF on metrics alone is close to the GNN, the thesis needs to
   know that now.
2. **No single-view ablations** (AST only, CFG only, NDG only, Metrics only, and leave-one-out).
   Without them, "processing AST/CFG/NDG separately helps" is not demonstrated.
3. **Test sets are tiny** (Velocity 46, Synapse 51), so one class changes F1 by about 2 points.
   Repeated grouped stratified **5-fold CV** uses every class as test once and is the standard
   protocol in SDP papers. Selection still needs an inner validation split.
4. **The cross-project scenario** promised in the proposal is not implemented. Either implement it
   or drop it explicitly in the thesis.
5. **Rules must be fixed before test results are seen.** The seed-43 test set has been viewed
   many times. Judge all changes on the new seeds from C1, with selection rules fixed beforehand.
   Otherwise the improvement will not survive a defense question about it.

---

## 5. Dead code, unused files and cleanup candidates

| Item | Evidence | Recommendation | Result risk |
|---|---|---|---|
| Legacy javalang AST code: `extract_filtered_tree`, `iter_children`, `infer_text_hint`, `is_important` in [extract_promise_ast.py:51-142](../../scripts/extract_promise_ast.py#L51-L142) | Production uses `analyze_sources` (JavaParser). Only `tests/test_representation_extraction.py` calls these. | Delete. Replace the test with one for the JavaParser output. | Neutral |
| Legacy javalang NDG code: [ndg_resolution.py](../../scripts/ndg_resolution.py) (whole file) and `package_name`, `iter_reference_type_names`, the resolver/collector, `build_type_resolver`, `emit_type_dependencies` and `extract_file_dependencies` in [extract_promise_ndg.py:56-245](../../scripts/extract_promise_ndg.py#L56-L245) | `build_project_ndg` uses only `analyze_sources`. | Delete with its tests. | Neutral |
| `tests/test_representation_extraction.py` | Tests the dead code above, so the real JavaParser extraction has weaker coverage than it appears. | Rewrite against `JavaSourceAnalyzer` output. | Neutral |
| `javalang` in `requirements.txt` and the javalang node-type union in [ast_schema.py:3-15](../../src/thesis_project/features/ast_schema.py#L3-L15) | Adds dozens of unused IDs to the 179-type AST vocabulary. | Remove together with the items above. **Changes vocabulary IDs, so re-extraction is required and numbers move.** Bundle it with the next re-extraction (for example M3). | Changes numbers |
| `--include-ast-fallbacks` flag and the `parser_mode == 'fallback'` filter ([evaluate_ndg_within_project.py:76-80, 346-347](../../scripts/evaluate_ndg_within_project.py#L76-L80)); empty `parse_fallbacks.json` outputs | Fallback ASTs no longer exist. | Remove. | Neutral |
| Placeholder handling in [cfg_training.py:158-159](../../scripts/cfg_training.py#L158-L159), `DEFAULT_FEATURE_NAMES` fallback, `lexical_scope` resolution in [ndg_common.py:208](../../scripts/ndg_common.py#L208) | Legacy formats that no longer exist. | Remove. | Neutral |
| Duplicated `run_epoch`/`train_model`/metric code in `scripts/ast_training.py` and `scripts/cfg_training.py` | Near-identical code. These are library modules in `scripts/`, loaded through `sys.path` hacks. | Merge into one trainer under `src/thesis_project/training/`. Do this with C2 so both get the same selection logic. | Neutral |
| Docstrings that say "file-level" ([ast_encoder.py:1](../../src/thesis_project/models/ast_encoder.py#L1), cfg/ndg encoders, `file_view_embeddings.npz`) | The unit is the class. | Rename in docs/comments. Keep the filename for compatibility, or rename it with a note. | Neutral |
| `lib/` (empty vis/tom-select folders) | Leftover pyvis HTML assets; nothing references them. | Delete. | Neutral |
| `build/preparation_repair_before/` (2.9 MB) | One-off backup from the data repair. | Delete once you no longer need the comparison. | Neutral |
| `outputs/promise/ndg_structural/`, `within_project/{baseline_ndg,cluster_ndg,cluster_vmf}_seed43`, `data_repair_preflight_seed43` | Produced by options that no longer exist. The Persian report cites them as history. | Move to an `outputs/archive/` folder rather than deleting, because the audit report references them. | Neutral |
| `MY_FOLDER/` notes | Describe removed methods (Leiden, HDBSCAN, metric clusters, cluster-balanced training, vMF), with useful negative results. | Keep. They are valuable for the thesis "what did not work" chapter. Consider moving them to `docs/history/` (not ignored by Git). | Neutral |
| Documentation inconsistency | `experiments/seed43_baseline_vs_cluster.md` says "No uniform-router control is included", but the follow-up adds one. The README presents the seed-43 gain without mentioning the earlier five-seed result. | Update after C1 is done. | Neutral |

Keep: `scripts/audit_seed43_results.py`, `experiment_audit.py`, `artifact_download.py`,
`java_source.py`, `audit_promise_data.py`. All are used. `networkx` is used by the audit scripts.
`build/java_analysis`, `promise_cfg_release_cache` and `promise_cfg_soot` are caches that the
pipeline reuses.

---

## 6. What is implemented correctly and should not be touched

- Source-file-grouped, stratified split; classes from one file never cross splits.
- Test labels are hidden from every stage (set to 0 upstream, NaN in the NDG stage).
- Scaling and imputation are fitted on training rows only; centroids are fitted on training rows
  only, with source-file weights.
- Exact masking of missing CFG views (zero weight, excluded from distances).
- Typed inverse NDG edges; dependency signature counted on forward edges only.
- `pos_weight` = neg/pos in the loss; macro averaging over projects with equal weight.
- Strict extraction: no placeholder or fallback graphs, checksummed release bytecode.

---

## 7. Recommended order of work

Each step should be judged on the mean over the **new** seeds, with the selection rule fixed
before running.

| Step | Work | Why first | Expected effect |
|---|---|---|---|
| 1 | **C1**: run 5 new seeds, baseline vs cluster, current code | Shows whether we are improving something real | Measurement |
| 2 | Cleanup from Section 5 (except the vocabulary change) + trainer merge | No effect on predictions; makes later steps simpler | Neutral |
| 3 | **C2 + C3 + C4**: smoothed/EMA selection, threshold 0.5 (or out-of-fold), 3–5-seed ensembling | Cheapest, most certain gains in F1 and stability | Likely gain |
| 4 | **M1** cross-fitted upstream embeddings | Removes the overfitting that forces epoch-2 selection | Likely gain |
| 5 | **M10** zero-init experts, **M11** eval-mode routing | Makes the cluster model a clean extension of the baseline | Uncertain; better argument |
| 6 | Encoder improvements: **M2, M4, M6**, then **M3/M5** with re-extraction (bundle the javalang vocabulary removal) | Better AST/CFG views | Uncertain–likely gain |
| 7 | **M7, M8, M9** NDG input and pretraining experiments | Larger changes; only after the basics are stable | Uncertain |
| 8 | Section 4: RF/LR baselines, single-view ablations, optionally 5-fold CV | Needed for the thesis text | Reporting |

Steps 3–5 apply to both the baseline and the cluster model. The comparison stays fair, and
clustering is judged on a stable model rather than on selection noise.
