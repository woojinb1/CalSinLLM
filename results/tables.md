
# Kononova (918)

## Table 2: MAE / RMSE / R2 (mean ± std over 4 runs)

| Model | calc MAE | calc RMSE | calc R2 | sint MAE | sint RMSE | sint R2 |
|---|---|---|---|---|---|---|
| SyntMTE (w/ synth. data) | 152.8 ± 3.9 | 196.9 ± 5.6 | 0.451 | 132.8 ± 1.8 | 177.0 ± 0.7 | 0.566 |
| CalSin-LLM (MPC) | 143.8 ± 2.2 | 196.0 ± 1.3 | 0.456 | 126.1 ± 1.8 | 178.9 ± 2.5 | 0.557 |
| CalSin-LLM (MAGPIE) | 144.0 ± 1.7 | 197.6 ± 1.3 | 0.448 | 128.9 ± 1.9 | 182.3 ± 0.4 | 0.540 |

## Table 3: acc@tau [%]

| Metric | Ours | SyntMTE (raw) | SyntMTE (snap) |
|---|---|---|---|
| calc @±50 K | 33.2 ± 1.5 | 21.4 ± 0.5 | 28.9 ± 2.0 |
| calc @±100 K | 51.8 ± 0.7 | 41.3 ± 1.9 | 47.0 ± 1.3 |
| sint @±50 K | 37.2 ± 1.2 | 25.0 ± 1.5 | 33.0 ± 1.6 |
| sint @±100 K | 58.6 ± 0.8 | 48.1 ± 1.2 | 55.8 ± 1.4 |

## Paired Wilcoxon vs. SyntMTE (orig vs. synth_paper; significant pairs over all 4x4 run pairs)

| Model | task | p | sig pairs |
|---|---|---|---|
| CalSin-LLM (MPC) | calc | 0.0214 | 12/16 |
| CalSin-LLM (MPC) | sint | 0.302 | 6/16 |
| CalSin-LLM (MAGPIE) | calc | 0.0223 | 10/16 |
| CalSin-LLM (MAGPIE) | sint | 0.557 | 3/16 |

## Table 4: 2x2 ablation, MAE / R2

| Config | calc MAE | calc R2 | sint MAE | sint R2 |
|---|---|---|---|---|
| -MP, -RAG | 152.0 ± 1.7 | 0.413 | 144.7 ± 3.4 | 0.429 |
| -MP, +RAG | 152.5 ± 3.7 | 0.382 | 143.0 ± 6.7 | 0.434 |
| +MP, -RAG | 152.1 ± 1.3 | 0.425 | 136.9 ± 2.2 | 0.521 |
| +MP, +RAG (full) | 143.8 ± 2.2 | 0.456 | 126.1 ± 1.8 | 0.557 |

## Table 4 contrasts (x vs. y; paired Wilcoxon over all 4x4 run pairs, p<0.05)

| Contrast | task | mean ΔMAE [K] | sig pairs | orig-vs-orig p |
|---|---|---|---|---|
| RAG alone (-MP, +RAG vs. -MP, -RAG) | calc | +0.5 | 0/16 | 0.262 |
| RAG alone (-MP, +RAG vs. -MP, -RAG) | sint | -1.6 | 2/16 | 0.31 |
| MP alone (+MP, -RAG vs. -MP, -RAG) | calc | +0.1 | 0/16 | 0.655 |
| MP alone (+MP, -RAG vs. -MP, -RAG) | sint | -7.7 | 6/16 | 0.588 |
| RAG given MP (+MP, +RAG (full) vs. +MP, -RAG) | calc | -8.3 | 13/16 | 0.017 |
| RAG given MP (+MP, +RAG (full) vs. +MP, -RAG) | sint | -10.8 | 16/16 | 0.000557 |
| MP given RAG (+MP, +RAG (full) vs. -MP, +RAG) | calc | -8.7 | 12/16 | 9.33e-05 |
| MP given RAG (+MP, +RAG (full) vs. -MP, +RAG) | sint | -16.9 | 14/16 | 4.5e-05 |
| full vs bare (+MP, +RAG (full) vs. -MP, -RAG) | calc | -8.2 | 9/16 | 0.0329 |
| full vs bare (+MP, +RAG (full) vs. -MP, -RAG) | sint | -18.6 | 16/16 | 0.00168 |

## Table 9: 2x2 ablation, acc@tau [%]

| Config | calc @±50 | calc @±100 | sint @±50 | sint @±100 |
|---|---|---|---|---|
| -MP, -RAG | 29.5 ± 1.3 | 51.3 ± 0.5 | 35.6 ± 0.5 | 55.1 ± 0.7 |
| -MP, +RAG | 31.8 ± 2.2 | 49.4 ± 1.1 | 32.5 ± 3.0 | 53.5 ± 1.5 |
| +MP, -RAG | 29.1 ± 0.4 | 50.7 ± 0.3 | 33.7 ± 1.5 | 56.1 ± 1.1 |
| +MP, +RAG (full) | 33.2 ± 1.5 | 51.8 ± 0.7 | 37.2 ± 1.2 | 58.6 ± 0.8 |

## Tables 1 / 5 (single run): augmentation-free rows

| Model | calc MAE | calc RMSE | calc R2 | sint MAE | sint RMSE | sint R2 |
|---|---|---|---|---|---|---|
| SyntMTE (no synth. data) | 157.8 | 207.5 | 0.391 | 144.1 | 192.6 | 0.487 |
| CalSin-LLM (bare) | 152.0 | 202.4 | 0.421 | 141.9 | 199.7 | 0.448 |

Bare adapter vs. SyntMTE (no synth), paired Wilcoxon: calc p=0.0837, sint p=0.404

# 2025 ICSD (181)

## Table 2: MAE / RMSE / R2 (mean ± std over 4 runs)

| Model | calc MAE | calc RMSE | calc R2 | sint MAE | sint RMSE | sint R2 |
|---|---|---|---|---|---|---|
| SyntMTE (w/ synth. data) | 133.7 ± 4.4 | 179.4 ± 7.0 | 0.499 | 122.8 ± 3.6 | 169.0 ± 2.9 | 0.608 |
| CalSin-LLM (MPC) | 136.5 ± 5.0 | 188.0 ± 3.4 | 0.451 | 117.8 ± 4.9 | 160.2 ± 3.1 | 0.648 |
| CalSin-LLM (MAGPIE) | 146.4 ± 4.7 | 202.2 ± 5.7 | 0.364 | 120.5 ± 5.6 | 163.6 ± 4.5 | 0.633 |

## Table 3: acc@tau [%]

| Metric | Ours | SyntMTE (raw) | SyntMTE (snap) |
|---|---|---|---|
| calc @±50 K | 28.4 ± 3.6 | 26.5 ± 2.6 | 38.0 ± 3.3 |
| calc @±100 K | 54.7 ± 3.3 | 52.6 ± 2.5 | 58.3 ± 3.2 |
| sint @±50 K | 39.2 ± 4.8 | 30.3 ± 4.8 | 37.6 ± 4.1 |
| sint @±100 K | 55.3 ± 3.1 | 52.0 ± 4.2 | 56.0 ± 3.1 |

## Paired Wilcoxon vs. SyntMTE (orig vs. synth_paper; significant pairs over all 4x4 run pairs)

| Model | task | p | sig pairs |
|---|---|---|---|
| CalSin-LLM (MPC) | calc | 0.329 | 1/16 |
| CalSin-LLM (MPC) | sint | 0.381 | 0/16 |
| CalSin-LLM (MAGPIE) | calc | 0.04 | 4/16 |
| CalSin-LLM (MAGPIE) | sint | 0.566 | 0/16 |

## Table 4: 2x2 ablation, MAE / R2

| Config | calc MAE | calc R2 | sint MAE | sint R2 |
|---|---|---|---|---|
| -MP, -RAG | 152.4 ± 1.7 | 0.360 | 155.7 ± 5.4 | 0.399 |
| -MP, +RAG | 144.8 ± 4.9 | 0.435 | 139.5 ± 7.0 | 0.525 |
| +MP, -RAG | 161.3 ± 3.0 | 0.268 | 123.4 ± 4.0 | 0.618 |
| +MP, +RAG (full) | 136.5 ± 5.0 | 0.451 | 117.8 ± 4.9 | 0.648 |

## Table 4 contrasts (x vs. y; paired Wilcoxon over all 4x4 run pairs, p<0.05)

| Contrast | task | mean ΔMAE [K] | sig pairs | orig-vs-orig p |
|---|---|---|---|---|
| RAG alone (-MP, +RAG vs. -MP, -RAG) | calc | -7.5 | 0/16 | 0.522 |
| RAG alone (-MP, +RAG vs. -MP, -RAG) | sint | -16.1 | 3/16 | 0.426 |
| MP alone (+MP, -RAG vs. -MP, -RAG) | calc | +9.0 | 1/16 | 0.0681 |
| MP alone (+MP, -RAG vs. -MP, -RAG) | sint | -32.3 | 16/16 | 2.14e-05 |
| RAG given MP (+MP, +RAG (full) vs. +MP, -RAG) | calc | -24.8 | 14/16 | 0.000564 |
| RAG given MP (+MP, +RAG (full) vs. +MP, -RAG) | sint | -5.6 | 1/16 | 0.179 |
| MP given RAG (+MP, +RAG (full) vs. -MP, +RAG) | calc | -8.4 | 1/16 | 0.206 |
| MP given RAG (+MP, +RAG (full) vs. -MP, +RAG) | sint | -21.7 | 14/16 | 0.000287 |
| full vs bare (+MP, +RAG (full) vs. -MP, -RAG) | calc | -15.9 | 3/16 | 0.113 |
| full vs bare (+MP, +RAG (full) vs. -MP, -RAG) | sint | -37.9 | 16/16 | 0.000163 |

## Table 9: 2x2 ablation, acc@tau [%]

| Config | calc @±50 | calc @±100 | sint @±50 | sint @±100 |
|---|---|---|---|---|
| -MP, -RAG | 26.3 ± 1.2 | 52.1 ± 2.0 | 33.2 ± 2.9 | 51.1 ± 3.3 |
| -MP, +RAG | 28.0 ± 4.1 | 52.4 ± 1.9 | 33.4 ± 2.6 | 51.1 ± 5.2 |
| +MP, -RAG | 25.4 ± 1.7 | 54.7 ± 1.3 | 35.4 ± 2.2 | 56.4 ± 2.0 |
| +MP, +RAG (full) | 28.4 ± 3.6 | 54.7 ± 3.3 | 39.2 ± 4.8 | 55.3 ± 3.1 |

## Tables 1 / 5 (single run): augmentation-free rows

| Model | calc MAE | calc RMSE | calc R2 | sint MAE | sint RMSE | sint R2 |
|---|---|---|---|---|---|---|
| SyntMTE (no synth. data) | 142.4 | 199.4 | 0.382 | 151.4 | 198.1 | 0.463 |
| CalSin-LLM (bare) | 153.4 | 204.5 | 0.359 | 152.5 | 204.1 | 0.435 |

Bare adapter vs. SyntMTE (no synth), paired Wilcoxon: calc p=0.472, sint p=0.525
