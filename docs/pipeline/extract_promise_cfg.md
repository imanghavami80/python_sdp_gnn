# CFG extraction

**Implementation:** `scripts/extract_promise_cfg.py` and
`scripts/soot_cfg_extractor.java`.

```bash
.venv/bin/python scripts/extract_promise_cfg.py
```

Soot 4.5.0 extracts an **ExceptionalUnitGraph** from every concrete bytecode
method, including constructors and static initializers. Typed edges distinguish
branches, loops/gotos, switch cases, returns, exception handlers and exception
exits. A class graph is the disconnected union of its method CFGs; separate
methods are not joined by artificial execution edges.

The preferred input is the exact official release bytecode. Its download URL,
archive SHA-256 and individual JAR SHA-256 values are pinned in
`configs/java_bytecode.json`. Libraries are cached in
`build/promise_cfg_release_cache/`. Archives are read for their JAR members;
installers are not executed.

Some distributions omit source tools. The extractor compiles only those missing
mapped classes against the matching release libraries using ECJ. All mapped
classes in the current six projects are covered by official release bytecode;
no supplemental compilation was required. Compilation must succeed without
`-proceedOnError`. An unconfigured project requires a successful strict source
build or a new exact-release manifest entry.

Before accepting a graph, the extractor verifies the class identity, declared
method names/arities and field names against the source. It checks the source
filename and overlapping class line range when bytecode retains debug metadata.
If debug information is absent, provenance explicitly records that the check
was limited to class members. A failed method or compiler error stub
invalidates the class; partial CFGs are not accepted. These checks establish
traceable alignment, not a mathematical proof of source/bytecode equivalence.

There are **no placeholder graphs**. A successfully loaded class with zero
concrete methods is recorded in `unavailable_views.csv`; its CFG view is masked
in fusion. Interfaces with real static initialization can still have a CFG.
Other extraction failures make the command fail.

Tensors, vocabularies, `graph_index.csv` (with provenance) and the summary are
written under `outputs/promise/cfg/`; compiler and Soot logs go to the build cache. Every real CFG retains its source and bytecode hashes.

The current preparation generated 2,350 real CFGs and recorded 250 verified
non-executable classes, with zero extraction or graph-validation failures.
See the [preparation report](data_preparation.md) for per-project coverage.

[Soot ExceptionalUnitGraph API](https://javadoc.io/static/ca.mcgill.sable/soot/4.1.0/soot/toolkits/graph/ExceptionalUnitGraph.html)
