# Step 2: cleanup reproduces predictions exactly

The step-2 cleanup removed the legacy javalang AST/NDG code, merged the AST and
CFG trainers into `src/thesis_project/training/upstream.py`, froze the AST
vocabulary lists and removed fallback/placeholder leftovers.

Retrained with the cleaned code and compared with the earlier runs:

| Run | Compared with | Max test probability difference | Epochs, thresholds, F1 |
| --- | --- | ---: | --- |
| baseline, seed 43 | `within_project/baseline_seed43` | 0 | identical |
| cluster, seed 43 | `within_project/cluster_seed43` | 0 | identical |
| baseline, seed 17 | step 1 run | 0 | identical |
| cluster, seed 17 | step 1 run | 0 | identical |

The cleanup has no effect on any prediction. Runs: `outputs/promise/multiseed/step2_check/`.

Found while porting the tests: the JavaParser Symbol Solver keeps a `for`-loop
variable visible after the loop. A later call on a same-named field is attributed
to the loop variable's type. This is a rare NDG edge error in the current data;
the fix is scheduled for step 8 (NDG re-extraction).
