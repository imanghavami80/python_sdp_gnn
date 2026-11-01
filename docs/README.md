# Documentation

The current collection is Ant, Camel, Lucene, POI, Synapse and Velocity.
Preparation and seed-43 preflight passed: 2,600 mapped classes with real ASTs,
2,350 real CFGs and six NDGs. No neural experiment has run on these updated
inputs. See the [repair results](../MY_FOLDER/data_preparation_repair_results.md).
Earlier jEdit/Xalan baseline scores remain historical records.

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
- Current clustering experiment:
  [Online cluster-routed fusion, research basis and run commands](features/cluster_fusion.md).
- [Six-project NDG community diagnostic and findings](../MY_FOLDER/ndg_community_diagnostic_six_projects.md).

Historical records describe earlier datasets and implementations:

- [Earlier twelve-project baseline](archive/four_view_baseline_12_projects.md).
- [Earlier representation changes](features/representation_improvements.md).
- [Earlier embedding-clustering experiment](training/embedding_clustering_results.md).

The baseline record uses the completed run's JSON and CSV files. Preparation
coverage and eligibility are data checks; they are not model performance results.
