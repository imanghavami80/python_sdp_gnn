# Step 8: for-loop scope fix in NDG extraction

JavaParser's symbol solver keeps a classic or enhanced `for` loop variable visible
after the loop, so a later use of a same-named field resolved to the loop variable's
type. `JavaSourceAnalyzer.java` now renames every loop variable inside its own loop
before symbol solving (the for-each iterable and nested classes that declare the same
name keep their own scope). Try-with-resources, catch parameters, lambdas and blocks
were already scoped correctly. Tests: `tests/test_representation_extraction.py`.

The same re-extraction also records how often each typed dependency occurs
(`count` per edge, `<project>_edge_count.npy`); edges themselves are unchanged.

Re-extracted into `outputs/promise/ndg_v2` for this comparison (the original `outputs/promise/ndg`
is kept; `ndg_v2` was deleted afterwards because its tensors are identical):

| Project | Edges before | Edges after | Removed | Added |
| --- | ---: | ---: | ---: | ---: |
| ant-1.7 | 5998 | 5998 | 0 | 0 |
| camel-1.2 | 3878 | 3878 | 0 | 0 |
| lucene-2.4 | 2815 | 2815 | 0 | 0 |
| poi-3.0 | 3179 | 3179 | 0 | 0 |
| synapse-1.2 | 1539 | 1539 | 0 | 0 |
| velocity-1.6 | 1562 | 1562 | 0 | 0 |

`x`, `y`, `edge_index` and `edge_type` are byte-identical for every project, so the fix
cannot change any model result; no runs were needed. The only resolution change is
one Lucene method call that was unresolved before and now resolves to a dependency
that already existed. Edge multiplicity: median 1, mean 2.47, max 247; 36% of edges
occur more than once.
