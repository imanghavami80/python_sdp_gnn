# Cluster-balanced training: seed 43 result

## What was tested

The four-view model first trains normally within each project. At its selected
baseline checkpoint, KMeans clusters **training files from that project only**
using normalized fused AST, CFG, NDG, and Metrics embeddings. Clean and
defective training files are clustered separately. Smaller groups receive
capped loss weights during a short NDG, fusion, and classifier fine-tuning
stage. Validation may retain the original baseline checkpoint. Test labels
never determine clusters, weights, checkpoints, or thresholds. See the
[method guide](../docs/features/cluster_balanced_training.md).

The [baseline](../outputs/promise/within_project/four_view_scratch_seed43/within_project_summary.json)
and [clustered run](../outputs/promise/within_project/four_view_cluster_balanced_seed43/within_project_summary.json)
used the same seed (43), extracted-input hashes, 12 projects, exact file splits,
and 1,054 held-out files. Their baseline NDG training histories match exactly.
Scores are **equal-project macro means**, not pooled file scores.

| Metric | Four-view baseline | Cluster-balanced | Change |
| --- | ---: | ---: | ---: |
| F1 | **0.6898** | 0.6750 | −0.0148 |
| MCC | **0.4443** | 0.4350 | −0.0093 |
| Balanced accuracy | 0.7307 | **0.7361** | +0.0054 |
| ROC AUC | 0.8562 | 0.8565 | +0.0002 |
| PR AUC | 0.7558 | 0.7577 | +0.0019 |
| Precision | **0.6241** | 0.5836 | −0.0405 |
| Recall | 0.8222 | **0.8644** | +0.0422 |
| Brier score ↓ | 0.1710 | **0.1656** | −0.0054 |

## Project-level F1

| Project | Baseline | Cluster-balanced | Change | Selected stage |
| --- | ---: | ---: | ---: | --- |
| Ant | 0.5246 | 0.5246 | 0.0000 | Fine-tune |
| Camel | 0.4247 | 0.4247 | 0.0000 | Baseline |
| Forrest | 1.0000 | 0.6667 | −0.3333 | Fine-tune |
| Ivy | 0.4348 | 0.5517 | +0.1169 | Fine-tune |
| JEdit | 0.3871 | 0.3871 | 0.0000 | Baseline |
| Log4j | 0.9296 | 0.9296 | 0.0000 | Baseline |
| Lucene | 0.7800 | 0.7800 | 0.0000 | Baseline |
| POI | 0.8246 | 0.8618 | +0.0372 | Fine-tune |
| Synapse | 0.6400 | 0.6400 | 0.0000 | Baseline |
| Velocity | 0.6667 | 0.6667 | 0.0000 | Baseline |
| Xalan | 0.7444 | 0.7459 | +0.0015 | Fine-tune |
| Xerces | 0.9212 | 0.9212 | 0.0000 | Fine-tune |

Validation selected fine-tuning for **6 of 12** projects. F1 rose in three,
fell in one, and tied in eight overall. Forrest's test split has only six
files, with one defective file. Its baseline found that file with no false
positives; fine-tuning added one false positive, changing F1 from 1.0 to
0.6667. **Forrest had one cluster per class and every training weight was 1**,
so its loss cannot be attributed to cluster balancing. Without Forrest, mean
F1 changes from 0.6616 to 0.6758 (+0.0142). This is a sensitivity check,
not a replacement for the official 12-project result.

## Conclusion and missing control

**This seed does not show an overall F1 or MCC improvement over the four-view
baseline.** Recall and balanced accuracy rise, but precision falls. The small
PR AUC and ROC AUC changes are inconclusive. Because the clustered model also
receives extra fine-tuning, this comparison cannot isolate the effect of
clustering. The matched `--fine-tune uniform` run has **not** been completed.
It must use the same seed and fine-tuning settings before claiming that the
cluster weights help or hurt. One seed also cannot establish repeatability.

```bash
.venv/bin/python scripts/evaluate_ndg_within_project.py \
  --fine-tune uniform --no-ndg-structural-features \
  --device cpu --seed 43 \
  --output-dir outputs/promise/within_project/four_view_finetune_uniform_seed43
```

The clustered project folders contain `cluster_fit.json` (class-specific
cluster sizes and silhouettes), `train_clusters.csv` (training assignments and
loss weights), and `fine_tune_report.json` (whether validation kept the
fine-tuned checkpoint). The per-project test scores are in
[`project_metrics.csv`](../outputs/promise/within_project/four_view_cluster_balanced_seed43/project_metrics.csv).
