| Method | seeds | R² | RMSE (°C) | MAE (°C) |
|---|---|---|---|---|
| UTCI formula on estimated MRT, no training | – | 0.620 | 3.267 | 2.731 |
| MLP, estimated MRT | 3 | 0.947 ± 0.002 | 1.221 ± 0.028 | 0.837 ± 0.023 |
| GNN, estimated MRT | 3 | 0.947 ± 0.003 | 1.223 ± 0.038 | 0.813 ± 0.020 |
| Reference: MLP, simulated MRT | 1 | 0.991 | 0.491 | 0.245 |
| Reference: GNN, simulated MRT | 1 | 0.981 | 0.723 | 0.419 |

Per-seed gnn_est: gnn_est_s0: R² 0.944 / RMSE 1.254, gnn_est_s1: R² 0.950 / RMSE 1.180, gnn_est_s2: R² 0.946 / RMSE 1.236

Per-seed gnn_sim: gnn_sim_s0: R² 0.981 / RMSE 0.723

Per-seed mlp_est: mlp_est_s0: R² 0.949 / RMSE 1.192, mlp_est_s1: R² 0.947 / RMSE 1.221, mlp_est_s2: R² 0.945 / RMSE 1.248

Per-seed mlp_sim: mlp_sim_s0: R² 0.991 / RMSE 0.491

## Paired per-scene comparison (estimated MRT, seed-mean per-scene RMSE, 45 test scenes)
- GNN lower RMSE on 33/45 scenes; median diff (GNN − MLP) -0.102 °C; mean -0.037 °C; Wilcoxon p = 0.0292

## Worst 5 test scenes (seed-mean RMSE °C)
| scene | MLP | GNN | share default-height bldgs |
|---|---|---|---|
| 92 | 2.42 | 2.65 | 100% |
| 16 | 2.10 | 1.89 | 36% |
| 257 | 1.68 | 2.23 | 100% |
| 281 | 1.01 | 2.74 | 100% |
| 24 | 1.54 | 1.96 | 11% |

## Hot tail (truth UTCI ≥ 47.0 °C, top 10%, n=16619)
- MLP RMSE 1.29, bias -0.45 °C; GNN RMSE 2.11, bias -1.12 °C

## Error by hour (RMSE °C)
| hour | MLP | GNN |
|---|---|---|
| 8:00 | 1.85 | 1.57 |
| 9:00 | 1.55 | 1.37 |
| 10:00 | 1.21 | 1.25 |
| 11:00 | 0.84 | 1.02 |
| 12:00 | 0.72 | 1.10 |
| 13:00 | 0.93 | 1.27 |
| 14:00 | 1.19 | 1.19 |
| 15:00 | 1.27 | 1.32 |
| 16:00 | 1.52 | 1.08 |
| 17:00 | 0.97 | 0.66 |
| 18:00 | 0.35 | 0.51 |

## Default-height share vs scene RMSE: Pearson r = -0.20 (MLP), -0.08 (GNN)