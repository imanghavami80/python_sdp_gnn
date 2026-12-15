# NDG extraction

**Implementation:** `scripts/extract_promise_ndg.py` and
`scripts/JavaSourceAnalyzer.java`.

```bash
.venv/bin/python scripts/extract_promise_ndg.py
```

Each project gets one directed, typed dependency graph. Its nodes are exactly
the mapped labeled PROMISE classes. Dependency analysis uses the full source
tree as context, plus bundled libraries, exact-release JARs, and the installed
JDK. Unlabeled source classes help resolve symbols but are not additional clean
training samples.

JavaParser Symbol Solver resolves actual declarations for inheritance,
implemented interfaces, field types, parameter/return types, object creation
and method calls. Generic type arguments are included for type relationships.
Calls use the statically resolved declaring class; this is not a runtime
call graph and does not infer reflection or every possible virtual target.
Member classes map to their closest labeled enclosing declaration. Classes
without labels do not become guessed endpoints.

A variable declared in a `for` or for-each loop is only visible inside that
loop; a later field with the same name is therefore resolved to the field's
type, not to the loop variable (`isolateLoopVariables` in
`JavaSourceAnalyzer.java`). Each edge also records how often the dependency
occurs (`edge_count`); the model currently uses only whether an edge exists.

No name-only guesses are added when symbol resolution fails. Diagnostics
record the expression, line, relation and error. Resolution rates include
external references as well as internal ones: unresolved references do not all
represent missing internal NDG edges. Legacy APIs absent from the installed
JDK can remain unresolved even when source parsing is complete.

The graph preserves the seven existing relation types. The model initializes
NDG nodes using dependency descriptors derived from these relations. Original
PROMISE metrics remain the separate fourth view; their aligned matrix is
stored alongside the NDG for the evaluator.

Outputs under `outputs/promise/ndg/` include one graph per project, tensors,
relation/feature vocabularies, and a summary. The graph index records
`resolution=javaparser_symbol_solver`. Any source fingerprint mismatch or
missing mapped class stops extraction.

No edge is guessed for an unresolved declaration; unresolved references are
recorded in the project's graph JSON for inspection. The model later adds
separately typed inverse edges for message passing (see
[NDG encoder](../model/ndg_encoder.md)). Coverage is in
[data preparation](preparation.md).

[JavaParser Symbol Solver](https://github.com/javaparser/javaparser/tree/master/javaparser-symbol-solver-core)
