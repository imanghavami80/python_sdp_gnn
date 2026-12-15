# Documentation map

This documentation describes the current four-view within-project pipeline and
its current six-project collection. Measured results live in
[experiments](../experiments/README.md); model descriptions explain the code.

## Read in this order

1. [Preparation and coverage](pipeline/data_preparation.md): commands from raw
   CSV/source to audited graphs, current counts and remaining limitations.
2. [Four-view flow](features/four_view_dependency_inputs.md): what each embedding
   represents and where attention fusion occurs.
3. [Cluster fusion](features/cluster_fusion.md): project-specific clustering,
   soft routing and fusion experts.
4. [Training and evaluation](training/evaluate_ndg_within_project.md): leakage
   boundaries, model selection, commands and artifact formats.
5. [Final results](../experiments/step10_final_results.md) and the
   [experiment log](../experiments/README.md) of every tested change.

## Implementation details

| Area | Guide | Main implementation |
| --- | --- | --- |
| Mapping and CSV cleaning | [Preprocessing](pipeline/preprocess_promise.md) | `scripts/preprocess_promise.py` |
| Syntax graphs | [AST extraction](pipeline/extract_promise_ast.md) | `scripts/extract_promise_ast.py` |
| Control-flow graphs | [CFG extraction](pipeline/extract_promise_cfg.md) | `scripts/extract_promise_cfg.py` |
| Dependency graphs | [NDG extraction](pipeline/extract_promise_ndg.md) | `scripts/extract_promise_ndg.py` |
| AST representations | [AST encoder](models/ast_encoder.md) | `src/thesis_project/models/ast_encoder.py` |
| CFG representations | [CFG encoder](models/cfg_encoder.md) | `src/thesis_project/models/cfg_encoder.py` |
| NDG and attention fusion | [NDG encoder](models/ndg_encoder.md) | `src/thesis_project/models/ndg_encoder.py` |
| CFG Java backend | [Soot backend](reference/soot_cfg_extractor.md) | `scripts/soot_cfg_extractor.java` |
| Verification | [Testing](reference/testing.md) | `tests/` |

Earlier experiment notes (before the 2026-12-13 review) are in [history](history/README.md).

Raw projects, generated graphs and trained checkpoints are not tracked in Git.
Keep output directories alongside the experiment report for full replay.
