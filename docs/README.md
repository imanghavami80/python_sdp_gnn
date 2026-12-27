# Documentation

This folder explains **how the code works**: how the PROMISE data is turned into
graphs, how each view is encoded, how the views are fused (with or without
clustering), and how a model is trained and evaluated. It does not contain
experiment results.

## The whole flow in one picture

```text
 PROMISE CSV (20 metrics + bug count per class)   Java source release   release bytecode
        │                                                │                     │
        ▼                                                ▼                     ▼
 1. Preprocessing ── map each class to its source file, label = bug > 0, log1p(metrics)
        │
        ├─► 2a. AST extraction  (JavaParser)  one syntax tree per class
        ├─► 2b. CFG extraction  (Soot)        one control-flow graph per class
        ├─► 2c. NDG extraction  (JavaParser symbol solver) one dependency graph per project
        └─► 3.  Audit           check that labels, sources and all three views line up
                                    │
                                    ▼                     outputs/promise/
 ─────────────────────────────── training, one model per project ───────────────────────────────
 4. Split classes 60/20/20 into train / validation / test (classes of one file stay together)
 5. AST GNN  (GIN)        trained on train classes → frozen → one AST embedding per class
 6. CFG GNN  (GATv2)      trained on train classes → frozen → one CFG embedding per class
 7. NDG GNN  (relational GATv2 over the project graph) + metrics projection + fusion
       fusion = attention over the four views (NDG, metrics, AST, CFG) per class
         · baseline: one shared attention gate
         · cluster fusion: classes are clustered; each cluster has its own attention expert
 8. Pick the checkpoint on validation classes, blend with a training-only Random Forest (weight chosen on validation), threshold 0.5 → score the test classes once
                                    │
                                    ▼                     outputs/promise/<run>/summary.md
```

## Read in this order

| # | Document | What it explains | Main code |
| --- | --- | --- | --- |
| 1 | [Data preparation](data/preparation.md) | Inputs, the one command that runs all stages, coverage rules, output files | `scripts/prepare_promise.py` |
| 2 | [Preprocessing](data/preprocessing.md) | Mapping CSV rows to Java classes, labels, metric cleaning | `scripts/preprocess_promise.py` |
| 3 | [AST extraction](data/ast_extraction.md) | Class-scoped syntax trees and their node features | `scripts/extract_promise_ast.py`, `scripts/JavaSourceAnalyzer.java` |
| 4 | [CFG extraction](data/cfg_extraction.md) | Control-flow graphs from release bytecode | `scripts/extract_promise_cfg.py` |
| 5 | [Soot backend](data/soot_backend.md) | The Java program that builds the CFGs | `scripts/soot_cfg_extractor.java` |
| 6 | [NDG extraction](data/ndg_extraction.md) | Typed dependencies between classes of a project | `scripts/extract_promise_ndg.py`, `scripts/JavaSourceAnalyzer.java` |
| 7 | [Model overview](model/overview.md) | The four views, how they meet, and how fusion works | `src/thesis_project/models/` |
| 8 | [AST encoder](model/ast_encoder.md) | GIN encoder for syntax trees | `models/ast_encoder.py` |
| 9 | [CFG encoder](model/cfg_encoder.md) | Edge-aware GATv2 encoder for control flow | `models/cfg_encoder.py` |
| 10 | [NDG encoder and fusion](model/ndg_encoder.md) | Dependency-graph GNN and late fusion | `models/ndg_encoder.py` |
| 11 | [Cluster fusion](model/cluster_fusion.md) | How clustering routes classes to fusion experts | `models/cluster_fusion.py` |
| 12 | [Training and evaluation](training/training_and_evaluation.md) | Split, training stages, checkpoint selection, metrics, output files, multi-seed runs | `scripts/evaluate_ndg_within_project.py`, `scripts/run_seeds.py` |
| 13 | [Testing](testing.md) | What the test suite checks and how to run it | `tests/` |

## Where things live

```text
configs/   Java versions, pinned bytecode/library downloads, documented exclusions
scripts/   command-line stages: preparation, extraction, audit, training, multi-seed runner
src/thesis_project/
  features/   AST schema and NDG node-input features
  models/     AST, CFG and NDG encoders, fusion and cluster router
  training/   AST/CFG graph datasets and training, NDG/fusion training, split, metrics
tests/     unit and integration tests
outputs/   generated data and runs (not in Git)
```
