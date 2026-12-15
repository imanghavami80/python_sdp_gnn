# Step 10: final results on the held-out seeds

Final evaluation of the configuration chosen on the development seeds
(17, 29, 71, 101, 2027). The final seeds 3, 11, 53, 97 and 1009 were fixed in
the [plan](../docs/reports/implementation_plan_2026-12-13.md) before any work
started and were run **once**, after all decisions had been made. Nothing was
changed after seeing these numbers.

Raw tables: [final_seeds.md](final_seeds.md) and [final_seeds.json](final_seeds.json).

## Configuration

- Data: the six PROMISE projects (Ant 1.7, Camel 1.2, Lucene 2.4, POI 3.0,
  Synapse 1.2, Velocity 1.6), 2,600 classes; source-file-grouped
  train/validation/test split per project and seed.
- Training defaults from [step 3](devseeds_step3_selection.md): EMA (0.9)
  checkpoint selection of the NDG/fusion stage, at least 10 epochs, fixed
  decision threshold 0.5.
- Models, each trained from scratch (AST, CFG, NDG and fusion):
  - **baseline**: gated attention fusion (`--fusion gated`);
  - **cluster**: cluster-routed fusion experts, K = 3 (`--fusion cluster --fusion-routing cluster`);
  - **cluster_uniform**: control, the same experts mixed with equal 1/3 weights
    (`--fusion-routing uniform`). It separates the effect of routing by cluster
    from the effect of having extra expert parameters.
- For every seed, all three models used identical splits (checked by the runner).

## Results (mean over 5 seeds; each seed is the equal-weight mean of 6 projects)

| Metric | Baseline | Cluster | Uniform control |
| --- | ---: | ---: | ---: |
| F1 | 0.6458 ± 0.018 | **0.6471** ± 0.027 | 0.6456 ± 0.024 |
| MCC | 0.3804 ± 0.027 | **0.3830** ± 0.041 | 0.3811 ± 0.036 |
| PR AUC | **0.6906** ± 0.033 | 0.6889 ± 0.035 | 0.6893 ± 0.034 |
| ROC AUC | **0.7777** ± 0.024 | 0.7765 ± 0.026 | 0.7763 ± 0.026 |
| Balanced accuracy | 0.7007 | **0.7015** | 0.7005 |
| Precision | 0.5993 | **0.5999** | 0.5983 |
| Recall | 0.7280 | **0.7296** | 0.7289 |
| Brier score (lower is better) | **0.2077** | 0.2084 | 0.2085 |

± is the standard deviation across the 5 seeds.

Cluster minus baseline: F1 +0.0014 (better on 3 of 5 seeds), MCC +0.0026
(2 of 5), PR AUC −0.0018, ROC AUC −0.0012.

| Seed | Baseline F1 | Cluster F1 | Uniform F1 |
| --- | ---: | ---: | ---: |
| 3 | 0.6348 | 0.6287 | 0.6348 |
| 11 | 0.6560 | 0.6620 | 0.6523 |
| 53 | 0.6713 | 0.6848 | 0.6808 |
| 97 | 0.6417 | 0.6426 | 0.6435 |
| 1009 | 0.6250 | 0.6177 | 0.6167 |

| Project (mean F1 over seeds) | Baseline | Cluster | Uniform |
| --- | ---: | ---: | ---: |
| ant-1.7 | 0.5856 | 0.5807 | 0.5765 |
| camel-1.2 | 0.5395 | 0.5469 | 0.5432 |
| lucene-2.4 | 0.7527 | 0.7611 | 0.7682 |
| poi-3.0 | 0.8035 | 0.8060 | 0.8035 |
| synapse-1.2 | 0.5692 | 0.5640 | 0.5615 |
| velocity-1.6 | 0.6241 | 0.6241 | 0.6207 |

## Interpretation

1. **Cluster fusion matches the baseline; it does not clearly beat it.** The
   F1 and MCC gains (+0.0014 and +0.0026) are much smaller than the
   seed-to-seed spread (SD about 0.02–0.04), and the threshold-free metrics
   (PR AUC, ROC AUC) are slightly lower. This agrees with the development seeds
   (+0.0043 F1, 4 of 5 seeds) in direction, but the size is within noise.
2. **Routing by cluster is not what drives the small difference.** The uniform
   control, which uses the same experts without cluster routing, scores almost
   the same as the cluster model.
3. **Seeds matter more than the fusion method.** Macro F1 ranges from 0.618 to
   0.685 across seeds, while the three models differ by at most 0.015 on any
   seed. The single seed-43 result (0.6716 vs 0.6963) was a favourable split.
4. **The final-seed scores are lower than the development-seed scores**
   (baseline F1 0.646 vs 0.668). Both sets of seeds were drawn the same way, so
   this is split-to-split variation, and it is why decisions were made on the
   development seeds and the final seeds were kept untouched.
5. **Checkpoint selection still stops early.** About two thirds of the
   NDG/fusion checkpoints are the first allowed epoch (10). Validation loss
   rises soon after while F1 can still improve, which limits how much any
   fusion design can learn. A different, pre-registered selection criterion is
   the most promising follow-up.

## What can be claimed

- The four-view model (AST, CFG, NDG and metrics, each with its own GNN or
  projection) reaches macro F1 0.646 and ROC AUC 0.778 on unseen seeds.
- Cluster-routed fusion is a working, tested way to use clustering inside the
  model. Under a protocol fixed in advance it performs on par with the gated
  baseline (F1 +0.001, MCC +0.003), with no evidence of a robust improvement.
- Every rejected alternative is documented in this folder with its numbers.
