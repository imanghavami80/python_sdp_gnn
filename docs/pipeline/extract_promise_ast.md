# AST extraction

**Implementation:** `scripts/extract_promise_ast.py`,
`scripts/JavaSourceAnalyzer.java`, `scripts/java_source.py`.

```bash
.venv/bin/python scripts/extract_promise_ast.py
```

JavaParser 3.28.2 parses the original source with the configured Java language
level. Project compilation and third-party libraries are unnecessary for AST
construction. Syntax errors and recovery nodes fail extraction; there is no
regex-generated replacement tree.

Each labeled class gets its own declaration subtree, including its member and
anonymous classes. Unrelated top-level classes in the same file are excluded.
AST nodes preserve native JavaParser kinds, parent/child roles, child order,
operators, literal categories and prefix/postfix operations. Comments are
excluded. Identifier spellings are not model features. Node kinds and syntax
categories are embedded by the existing AST GIN encoder.

For legacy source, the analyzer corrects one JavaParser metadata issue:
`super.field` can acquire an empty type-argument list, which the Java 1.4
validator mistakes for generics. It clears only that empty metadata before
validation. Source text and genuine type arguments remain intact; malformed
source is still rejected.

Outputs are NumPy tensors (`tensors/`), the node-type vocabulary, the feature
schema (`syntax_schema.json`), `graph_index.csv` and `ast_summary.json` under
`outputs/promise/ast/`. Any failed class is reported,
and the command exits unsuccessfully. Successful preparation requires one
strict AST per mapped sample.

The current preparation generated 2,600 ASTs with zero failures.
These are source graphs; learned embeddings are produced during the baseline
training run. See the [preparation report](data_preparation.md).

[JavaParser source and documentation](https://github.com/javaparser/javaparser)
