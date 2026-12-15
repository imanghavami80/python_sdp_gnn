# Data preparation and coverage

## Inputs and releases

Each CSV row identifies a labeled Java class. The input layout is
`projects/<project>/<dataset>.csv` with its corresponding source release under
`projects/<project>/<dataset>/`. A source file can contain several labeled
classes; these remain separate samples but must share an evaluation split.

| Dataset identifier | Source / official bytecode version |
| --- | --- |
| ant-1.7 | 1.7.0 |
| camel-1.2 | 1.2.0 |
| lucene-2.4 | 2.4.0 |
| poi-3.0 | 3.0-FINAL |
| synapse-1.2 | 1.2 |
| velocity-1.6 | 1.6.1: both the CSV version and source POM identify this release |

`configs/java_projects.json` supplies configured language levels and source
subtree overrides. Projects without an entry use the Java 8 parser default
in `scripts/java_source.py`; this is a parser setting, not the runtime JDK.
Exact-release binaries are pinned in
`configs/java_bytecode.json`. `configs/java_dependencies.json` pins additional
libraries needed for source symbol resolution. Downloads and selected archive
members are checksum-verified. Missing libraries cause a preparation problem,
not a fabricated graph.

## Run all stages

With Python dependencies and JDK 17+ installed:

```bash
.venv/bin/python scripts/prepare_promise.py --projects-root projects
```

The wrapper executes the following stages in order. To run them individually
from the repository root, use:

```bash
.venv/bin/python scripts/preprocess_promise.py --projects-root projects
.venv/bin/python scripts/extract_promise_ast.py
.venv/bin/python scripts/extract_promise_cfg.py
.venv/bin/python scripts/extract_promise_ndg.py
.venv/bin/python scripts/audit_promise_data.py
```

1. **Map and clean:** validate labels/metrics, map actual declarations to source,
   record identities and hashes, and apply `log1p` to the 20 metrics.
2. **AST:** JavaParser extracts the declaration subtree for every mapped class.
   Parsing failures stop extraction; no fallback AST is generated.
3. **CFG:** Soot extracts exceptional control flow from matching release bytecode.
   All mapped classes in this collection have official bytecode. Zero concrete
   methods means an unavailable CFG view; it does not produce a placeholder.
4. **NDG:** JavaParser Symbol Solver resolves directed, typed dependencies using
   the full project source and pinned libraries as context. Only mapped labeled
   classes become graph nodes; unlabeled classes help resolution only.
5. **Audit:** check identities, labels, view coverage, source and bytecode
   provenance, exclusions and graph tensors. The wrapper marks preparation as
   incomplete until all stages pass.

Prepared graphs are not trained embeddings. The evaluation command trains AST
and CFG first, then NDG and fusion. No separate embedding training is required.

## Verified coverage

Snapshot: regenerated 2026-12-15; tensors are byte-identical to the inputs used
for all reported experiments ([final results](../../experiments/step10_final_results.md)).

| Dataset | Mapped/raw classes | Defective/clean | AST | Real CFG | Masked CFG | Forward NDG edges |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ant-1.7 | 745/745 | 166/579 | 745 | 682 | 63 | 5,998 |
| camel-1.2 | 590/608 | 216/374 | 590 | 512 | 78 | 3,878 |
| lucene-2.4 | 339/340 | 203/136 | 339 | 324 | 15 | 2,815 |
| poi-3.0 | 442/442 | 281/161 | 442 | 414 | 28 | 3,179 |
| synapse-1.2 | 256/256 | 86/170 | 256 | 228 | 28 | 1,539 |
| velocity-1.6 | 228/229 | 78/150 | 228 | 190 | 38 | 1,562 |
| **Total** | **2,600/2,620** | **1,030/1,570** | **2,600** | **2,350** | **250** | **18,971** |

The mapped classes occupy 2,583 Java files. The 250 unavailable CFG views are
222 interfaces and 28 annotations with no executable methods.

## Coverage rules and limitations

The source-coverage gate is 99% of eligible records per project. Camel has 18
explicit scope exclusions: five package-info records and 13 third-party Commons
Logging records absent from its supplied source. Their exact names, reasons and
CSV hash are in `configs/promise_exclusions.json`. Raw coverage is still reported
as 590/608 (97.04%); eligible coverage is 590/590 (100%). Changed CSV content or
an excluded class becoming source-mappable requires policy review. Labels are
not used to choose these exclusions.

Lucene's generated `RemoteSearchable_Stub` and Velocity's ambiguous
`EscapeReference` cannot be mapped. These two records count against eligible
coverage; each project still exceeds 99%. Original CSV rows and labels are not
rewritten. Successful source alignment does not independently validate the
historical defect labels.

Reference-resolution rates range from 99.57% to 100%. The six projects have 177
unresolved references in total, including references to external classes.
Resolution percentage is not a measurement of internal NDG edge completeness.
NDGs are static dependencies; reflection and all dynamic dispatch targets are
not captured. Camel and POI also have distinct classes with identical Metrics
vectors but different labels; these are reported, not silently removed.

## Outputs and readiness

```text
outputs/promise/
├── promise_preprocessed_log1p.csv   every class of every project: metrics, label, source mapping
├── promise_preprocess_summary.json  per-project counts and source roots
├── ast/   graph_index.csv, tensors/, node_type_vocab.json, syntax_schema.json, ast_summary.json
├── cfg/   graph_index.csv, tensors/, *_vocab.json, feature_names.json,
│          unavailable_views.csv (classes without executable code), cfg_summary.json
├── ndg/   graph_index.csv, graphs/<project>.json, tensors/, edge_type_vocab.json,
│          feature_names.json, ndg_summary.json
└── quality/
    ├── data_quality.md        readable audit: per-project counts and coverage
    ├── data_quality.json      same, plus input hashes the trainer checks
    └── excluded_samples.csv   classes whose source file could not be found
```

`graph_index.csv` has one row per graph and points to its tensors. Each
`*_summary.json` reports counts plus `parse_failure_details` (and, for CFG/NDG,
`validation_issue_details`); these lists must be empty. Compiler and Soot logs
go to the build cache (`build/promise_cfg_soot/logs/`) because they are only needed
to debug a failed build.

Read the quality report and confirm `ready_for_training: true`. The evaluator
checks audited artifact hashes and source fingerprints; stale inputs block
training. If extraction changes, regenerate affected graphs and rerun the audit.
After changing class mappings, regenerate every view.

Before training, check project eligibility without fitting any neural model:

```bash
.venv/bin/python scripts/evaluate_ndg_within_project.py \
  --preflight-only --require-all-projects --device cpu --seed 43 \
  --output-dir outputs/promise/runs/preflight_seed43
```

Use a fresh output directory. For the verified seed-43 inputs, all six projects
are eligible. Scaling and imputation are fitted later using training rows only.
