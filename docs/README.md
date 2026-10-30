# Documentation

The current collection has six projects and 2,979 source-mapped labeled classes.
Preparation and the seed-43 baseline completed. **Macro F1 is 0.6965, MCC
0.4611 and PR AUC 0.7961 across all six projects.**

Read these in order:

1. [Project setup and commands](../README.md).
2. [Dataset, preprocessing results and limitations](pipeline/data_preparation.md).
3. [Four-view model and attention fusion](features/four_view_dependency_inputs.md).
4. [Training protocol and result files](training/evaluate_ndg_within_project.md).
5. [Current baseline configuration and results](training/baseline_results.md).

Implementation details:

- Data: [mapping and cleaning](pipeline/preprocess_promise.md),
  [AST extraction](pipeline/extract_promise_ast.md),
  [CFG extraction](pipeline/extract_promise_cfg.md),
  [NDG extraction](pipeline/extract_promise_ndg.md).
- Models: [AST](models/ast_encoder.md), [CFG](models/cfg_encoder.md),
  [NDG and fusion](models/ndg_encoder.md).
- Reference: [Soot backend](reference/soot_cfg_extractor.md),
  [training utilities](training/ndg_training.md),
  [testing](reference/testing.md),
  [improvement protocol](reference/model_improvement.md).
- Optional experiment after the baseline:
  [NDG structural descriptors](features/ndg_structural_features.md).

Historical records describe earlier datasets and implementations:

- [Earlier twelve-project baseline](archive/four_view_baseline_12_projects.md).
- [Earlier representation changes](features/representation_improvements.md).
- [Earlier embedding-clustering experiment](training/embedding_clustering_results.md).

The baseline record uses the completed run's JSON and CSV files. Preparation
coverage and eligibility are data checks; they are not model performance results.
