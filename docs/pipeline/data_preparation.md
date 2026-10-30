# Preparing the six-project dataset

**Snapshot: 2026-10-30.** Preprocessing, all three graph extractions and the
seed-43 baseline completed for all six projects. The
[baseline record](../training/baseline_results.md) reports the observed scores
separately from the preparation checks below.

## Data and preparation results

The six source releases are Ant 1.7.0, jEdit 4.1, Lucene 2.4.0, POI 3.0-FINAL,
Synapse 1.2 and Xalan 2.6.0. Their dataset/folder names are shown below.
Counts describe labeled **classes**; the retained set occupies 2,940 Java files.

| Dataset | Mapped/original classes | Defective/clean retained | AST | Real CFG | No executable code | NDG edges |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ant-1.7 | 745/745 | 166/579 | 745 | 682 | 63 | 5998 |
| jedit-4.1 | 312/312 | 79/233 | 312 | 297 | 15 | 2548 |
| lucene-2.4 | 339/340 | 203/136 | 339 | 324 | 15 | 2815 |
| poi-3.0 | 442/442 | 281/161 | 442 | 414 | 28 | 3179 |
| synapse-1.2 | 256/256 | 86/170 | 256 | 228 | 28 | 1539 |
| xalan-2.6 | 885/885 | 411/474 | 885 | 820 | 65 | 6565 |

**Total:** 2,979/2,980 labeled classes mapped (99.97%), 1,226 defective and
1,753 clean; 2,979 strict ASTs, 2,765 real CFGs, and six NDGs containing 2,979
nodes and 22,644 typed edges. No AST fallback or CFG placeholder was generated.

The excluded Lucene record is `org.apache.lucene.search.RemoteSearchable_Stub`,
a generated RMI class with no matching source declaration in the supplied
release. Its exclusion is recorded; no substitute source is generated.

The 214 samples without executable bytecode are 209 interfaces and five
annotations. Their CFG view is masked, while their other views remain available.
An interface with actual static initialization can still have a real CFG.

## Reproduce preparation

```bash
.venv/bin/python scripts/prepare_promise.py --projects-root projects
```

This runs source mapping, AST extraction, CFG extraction, NDG extraction and
an alignment audit. JDK 17+ and the Python dependencies are required.
Input layout: `projects/<project>/<dataset>.csv` and the matching source tree
at `projects/<project>/<dataset>/`.

The first run downloads pinned analysis libraries and release JARs. Later runs
reuse checksum-verified caches. Source analysis is cached by source bytes,
encodings, Java levels, library hashes and analyzer code. Configurations are
in `configs/java_projects.json`, `configs/java_bytecode.json` and
`configs/java_dependencies.json`. Ant type libraries use versions declared
in its `lib/libraries.properties`. HTTPS uses a trusted CA bundle.

```text
CSV labels/metrics + matching Java source release
  -> validate values and match actual class declarations
  -> class AST + class CFG + per-project NDG + original metrics
  -> audit identities, source hashes, labels and tensor alignment
  -> four-view training with source-file-grouped splits
```

JavaParser creates class-specific ASTs and resolves dependency symbols. Soot
uses official release bytecode; ten source classes omitted from the Xalan
distribution are compiled strictly. Compilation-error stubs, partial CFGs and
malformed AST substitutes are rejected. See the individual
[preprocessing](preprocess_promise.md), [AST](extract_promise_ast.md),
[CFG](extract_promise_cfg.md) and [NDG](extract_promise_ndg.md) guides.

Read `outputs/promise/quality/data_quality.md` and `data_quality.json`.
`project_quality.csv` contains per-project diagnostics; `excluded_samples.csv`
contains exclusions. A failed preparation invalidates training readiness.
The evaluator verifies audited input and source hashes before accepting the
new graphs. The default minimum mapping coverage is 99% per project.

If running extraction stages individually, finish with:

```bash
.venv/bin/python scripts/audit_promise_data.py
```

## Seed-43 eligibility check

All six projects are eligible. The saved check uses source-file groups and
allocates class records as follows; fractions are approximate because a group
must stay in one partition.

| Dataset | Training | Validation | Test |
| --- | ---: | ---: | ---: |
| ant-1.7 | 446 | 150 | 149 |
| jedit-4.1 | 191 | 61 | 60 |
| lucene-2.4 | 201 | 68 | 70 |
| poi-3.0 | 266 | 88 | 88 |
| synapse-1.2 | 154 | 51 | 51 |
| xalan-2.6 | 527 | 182 | 176 |

Totals are 1,785 training, 600 validation and 594 test classes. Both labels
are represented in every partition. This is an eligibility result, not a
trained model evaluation. Details are in
`outputs/promise/within_project/six_project_data_preflight_seed43/project_eligibility.csv`.

## Remaining limitations

Class imbalance is retained. The 20 metrics receive `log1p`; fitted scaling
uses training classes only. Multiple labeled classes in one file keep their
original class labels and stay together during evaluation.

POI has nine and Xalan has 43 records sharing metric vectors across different
labels. They describe distinct classes, so they are retained and reported.
Correct source matching does not independently establish historical defect-label
accuracy.

JavaParser resolves more than 99.5% of analyzed type/method references in each
project. The remaining 157 references are logged and skipped. These counts
include external libraries and legacy JDK APIs; they are not a direct count of
missing internal NDG edges. Dependency resolution rate and source-matching
coverage are different measurements.

Adding projects or changing graph extraction requires refreshed preparation
and a matching baseline. Earlier twelve-project macro scores do not measure
performance on this collection.

## Tool choices and references

Why these tools: JavaParser handles source ASTs and symbol resolution without
requiring complete historical builds; Soot provides established exception-aware
bytecode CFGs. A source-only platform such as Joern also uses JavaParser, but
introduces another extraction stack. We retain one source frontend and the
existing Soot graph semantics.

Research and tool references:

- [JavaParser](https://github.com/javaparser/javaparser): parser and symbol solver.
- [Soot CFG API](https://javadoc.io/static/ca.mcgill.sable/soot/4.1.0/soot/toolkits/graph/ExceptionalUnitGraph.html): exceptional control flow.
- [Eclipse JDT ASTParser](https://help.eclipse.org/latest/ntopic/org.eclipse.jdt.doc.isv/reference/api/org/eclipse/jdt/core/dom/ASTParser.html): source parsing and binding requirements, considered as an alternative.
- [Joern Java frontend](https://docs.joern.io/frontends/java/): JavaParser ASTs and dependency-assisted type inference.
- [Ferenc et al., PROMISE 2018](https://www.inf.szte.hu/~ferenc/pdf/FTL18-PROMISE-A%20public%20unified%20bug%20dataset%20for%20Java.pdf): source reconciliation and dataset limitations, including Lucene's generated stub.

