# Preparing the current six-project dataset

**Verified: 2026-11-01.** Source mapping, AST/CFG/NDG extraction, structural features and the seed-43 eligibility preflight passed. `ready_for_training` is true. No neural experiment has been run on this updated collection.

## Current data

| Dataset | Mapped/raw CSV classes | Defective/clean | AST | Real CFG | Masked CFG | NDG edges |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ant-1.7 | 745/745 | 166/579 | 745 | 682 | 63 | 5998 |
| camel-1.2 | 590/608 | 216/374 | 590 | 512 | 78 | 3878 |
| lucene-2.4 | 339/340 | 203/136 | 339 | 324 | 15 | 2815 |
| poi-3.0 | 442/442 | 281/161 | 442 | 414 | 28 | 3179 |
| synapse-1.2 | 256/256 | 86/170 | 256 | 228 | 28 | 1539 |
| velocity-1.6 | 228/229 | 78/150 | 228 | 190 | 38 | 1562 |

There are 2,600 mapped classes in 2,583 Java files. Source records are classes;
multiple classes in one source file must remain in the same evaluation split.
The 250 masked CFGs belong to 222 interfaces and 28 annotations without
executable bytecode. No AST fallback or CFG placeholder is used.

## Flow and commands

```text
CSV metrics/labels + corresponding Java release source
  -> class mapping and log1p metrics
  -> class AST + official-bytecode CFG + typed project NDG
  -> optional NDG topology descriptors
  -> alignment/quality audit
  -> grouped seed-43 eligibility check
```

```bash
.venv/bin/python scripts/prepare_promise.py --projects-root projects
.venv/bin/python scripts/extract_ndg_structural_features.py --seed 43
```

The preparation wrapper includes the final audit. To rerun only dependency
analysis after updating its pinned libraries:

```bash
.venv/bin/python scripts/extract_promise_ndg.py
.venv/bin/python scripts/extract_ndg_structural_features.py --seed 43
.venv/bin/python scripts/audit_promise_data.py
```

JavaParser parses declared-class ASTs and resolves typed dependencies; Soot
extracts exceptional CFGs. Pinned official release binaries cover all mapped
classes in this collection; no supplemental compilation was needed. Camel's
actual release is 1.2.0. Velocity's shortened dataset identifier is 1.6, but
both its CSV and source POM specify 1.6.1, which is the selected binary version.

## Quality rules and remaining limitations

The default source-coverage gate remains 99% of eligible records. Camel has
18 documented, CSV-hash-bound scope exclusions: five package-info records
and 13 third-party Commons Logging records absent from the supplied source.
Raw coverage remains 590/608 (97.04%); eligible coverage is 590/590 (100%).
Neither labels nor original data rows are changed. Inspect both coverage
columns and the explicit reasons in `excluded_samples.csv`. A changed CSV
or an excluded record that now maps to source requires policy review.

Lucene excludes its generated `RemoteSearchable_Stub`; Velocity excludes an
ambiguous `EscapeReference` class name. These still count against eligible
coverage, which remains above 99%. Historical label correctness is not
independently established by successful source mapping.

Camel reference resolution improved to 99.81%, with 34 remaining parser/symbol
warnings; Velocity now resolves 100%. Other projects resolve at least 99.57%.
Reference-resolution percentages do not measure internal-edge completeness.
Camel and POI retain distinct classes with identical Metrics vectors but
different labels; these are reported, not silently deleted.

Read `outputs/promise/quality/data_quality.md`, `project_quality.csv` and
`excluded_samples.csv`. The evaluator checks audited inputs before training.
Thirty-eight structural features are finite and match the current NDG hashes;
regenerate them whenever dependency graphs change. Training-only fitted
scaling is deferred to the evaluator. Dataset metrics remain the fourth view.

The preflight is saved in
`outputs/promise/within_project/data_repair_preflight_seed43/`. It verifies
eligibility without fitting models. The [repair report](../../MY_FOLDER/data_preparation_repair_results.md)
records the before/after diagnostics. The [previous baseline](../training/baseline_results.md)
used jEdit/Xalan rather than Camel/Velocity and is not a baseline for these inputs.
