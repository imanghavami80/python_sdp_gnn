# Preprocessing: source mapping and data cleaning

**Implementation:** `scripts/preprocess_promise.py` (run by `scripts/prepare_promise.py`).

```bash
.venv/bin/python scripts/preprocess_promise.py --projects-root projects
```

Input layout: `projects/<project>/<dataset>.csv` and
`projects/<project>/<dataset>/` containing the matching Java source release.
For a different layout, `preprocess_promise.py --project DATASET:CSV:SOURCE_ROOT`
accepts explicit locations.

The prediction unit is a **PROMISE class**, not necessarily a separate `.java`
file. A file can declare several labeled classes. We preserve their original
labels, extract a class-specific AST and CFG, and keep classes from the same
file together in the train/validation/test split.

Preprocessing rejects missing/invalid labels, duplicate class identifiers,
non-finite or negative metrics, and duplicate rows for the same declared class.
Positive bug counts become label 1. The 20 original metrics receive `log1p`;
scaling is fitted only on training samples during evaluation. Class imbalance
is preserved. No global oversampling, fitted normalization, or automatic label
correction occurs here.

JavaParser indexes actual declarations, including package-private secondary
classes and nested types. Qualified names must identify one declaration;
ambiguous or missing types remain explicitly unmapped. Source encodings are
recorded (strict UTF-8, otherwise ISO-8859-1); bytes are never silently discarded.
`configs/java_projects.json` fixes language levels, including Java 5 source
subtrees inside otherwise older projects.

The combined CSV and summary are under `outputs/promise/`. The CSV keeps every
row, including classes without a source file (empty `source_path`); the audit
lists those in `quality/excluded_samples.csv`.
Mappings record source SHA-256, declared/binary names, class kind, encoding and
line range. Extraction checks these fingerprints before using the source.
Missing-source records remain in accounting but do not enter training.

Identical metric vectors with different labels are reported, not automatically
deleted: different classes can share the same limited metric description.

The final [quality audit](preparation.md) verifies source/label/view
alignment and writes `outputs/promise/quality/data_quality.md` and JSON/CSV
reports. The default minimum source coverage is 99% per project.
