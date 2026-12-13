# Data preparation repair: Camel and Velocity

**Date:** 2026-11-01. **Result:** `ready_for_training: true`; all six projects pass seed-43 preflight. No baseline, clustering, or other prediction model was trained.

## Changes

- Pin source-POM dependency versions in `configs/java_dependencies.json`, including Camel's missing JPA, MINA, JoSQL and CXF dependencies and Velocity's JDOM, Commons Collections, logging, Servlet and XML APIs.
- CXF 2.0.2-incubator is taken from its official Apache binary archive. JoSQL 1.5 and GentlyWeb Utils 1.5 are the exact versions declared by Camel, redistributed in Apache Apollo's archive; no Apollo application classes are loaded. Only the two requested dependency JARs are selected from that archive. All downloaded archives and members have pinned SHA-256 hashes, and the downloaded Apache archives were also checked against their published SHA-1 sidecars.
- Reuse the existing release archive reader for dependency archives. No graph algorithm, source code under `projects/`, model, loss, threshold or clustering logic was changed.
- Explicit Camel declarations take priority over alternate transitive versions bundled with CXF. JAXB implementation 2.0.3 is the highest version explicitly declared in the supplied Camel module POMs; the source Camel parent SLF4J 1.3.0 override is retained.
- Document Camel's 18 out-of-scope records in `configs/promise_exclusions.json`: five package-info records and 13 third-party Commons Logging records absent from the supplied Camel source. Rules are exact-name, bound to the original CSV hash, label independent, and rejected if the CSV changes or an excluded class now maps to source.

## Coverage is reported transparently

Camel raw coverage remains **590/608 = 97.04%**. After the 18 documented scope exclusions, eligible-class coverage is **590/590 = 100%**. The default 99% threshold is unchanged. Original CSVs, all excluded records, labels, mapped class identities and row ordering are retained. Other mapping failures still count against coverage: Lucene remains 339/340 and Velocity 228/229. No source or placeholder graph was invented to fill those exclusions.

## NDG comparison

| Project | Reference resolution before | After | Unresolved references | Typed NDG edges |
| --- | ---: | ---: | ---: | ---: |
| ant-1.7 | 99.85% | 99.85% | 70 → 70 | 5998 → 5998 |
| camel-1.2 | 87.00% | 99.81% | 2311 → 34 | 3803 → 3878 |
| lucene-2.4 | 99.98% | 99.98% | 3 → 3 | 2815 → 2815 |
| poi-3.0 | 99.94% | 99.94% | 15 → 15 | 3179 → 3179 |
| synapse-1.2 | 99.58% | 99.58% | 55 → 55 | 1539 → 1539 |
| velocity-1.6 | 94.64% | 100.00% | 535 → 0 | 1552 → 1562 |

These percentages measure source-symbol resolution, not the percentage of all possible internal graph edges recovered. Most formerly unresolved references concern external APIs. Fixing those types can also repair internal method-call/type resolution.

Camel gains 75 typed edges without losing prior edges. Velocity gains 12 and removes two: `CommonsLogLogChute` previously referenced the project's own `runtime.log.Log` through FIELD_TYPE and METHOD_CALL edges. Its source explicitly imports `org.apache.commons.logging.Log`; adding that library corrects the resolution and removes those false internal edges. More edges alone would not prove better quality.

Camel retains 34 unresolved references across five classes: 18 `UnsupportedOperationException` and 16 `UnsolvedSymbolException` diagnostics, concentrated in annotation handling and related calls. These remain explicit warnings, not fabricated edges. Velocity has no unresolved references. Both analysis caches report no JAR-loading problems. This does not independently verify historical defect labels.

## Execution and validation

Executed the existing NDG extractor, regenerated the 38 NDG structural features using seed 43, reran the data audit, and ran evaluator preflight with structural features enabled. AST/CFG extraction did not need to be repeated: their source inputs, identifiers and tensors remain aligned and passed the new audit.

- 2,600 mapped classes in 2,583 Java files; 1,030 defective and 1,570 clean.
- 2,600 real ASTs; zero AST fallbacks or parse failures.
- 2,350 real CFGs from official bytecode; zero placeholders or extraction failures. Another 250 verified non-executable classes (222 interfaces and 28 annotations) keep a masked CFG view.
- Six NDGs, 18,971 typed edges, no fallback parses or validation failures.
- 38 structural features for every mapped class, all finite and with hashes matching the regenerated NDGs.
- Camel/Velocity class order, labels, source hashes and original Metrics vectors match their saved pre-repair graphs exactly.
- Six eligible projects, zero ineligible projects in seed-43 preflight. Both classes appear in all train/validation/test partitions.
- 24 focused tests passed; one unrelated full CFG fixture was deselected. Tests cover CSV schema, strict source parsing, checksum/cache tampering, label-independent scope rules and rejection of stale or invalid exclusions. No model training tests were run.

## Outputs

- `outputs/promise/quality/data_quality.md` and `data_quality.json`
- `outputs/promise/quality/project_quality.csv` (raw and eligible coverage both retained)
- `outputs/promise/quality/excluded_samples.csv` (includes exclusion reasons)
- `outputs/promise/ndg_structural/summary.json`
- `outputs/promise/within_project/data_repair_preflight_seed43/project_eligibility.csv`

The current collection is Ant 1.7, Camel 1.2, Lucene 2.4, POI 3.0, Synapse 1.2 and Velocity 1.6. The corresponding actual Camel and Velocity source/binary releases are 1.2.0 and 1.6.1. Results from the earlier collection containing jEdit/Xalan are historical and cannot substitute for a new matched baseline.
