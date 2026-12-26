# HANDOFF for Claude Code — fair-comparison experiment (MLP vs. heterogeneous GNN on deployable inputs)

You are taking over an experiment that was started in a CPU-only sandbox. Everything below is written so you can finish it on the user's machine (which has a GPU). **Do not modify any original file in the repo; only add files under `04_training/fair_test/`.** Answer the user in Traditional Chinese; keep any text meant for the portfolio in English.

## 1. Why this experiment exists
The V5-300 main model (PI-ST-GNN) reports test R² 0.975 / RMSE 0.83 °C. But in `ablation_v5.log` a plain per-point MLP (R² 0.993, RMSE 0.45 °C) beats both the full PI-ST-GNN (0.966 / 0.98) and the no-physics GNN (0.982 / 0.71). Probable cause: the node inputs contain **simulated** MRT (plus Ta, wind, RH), which are essentially the inputs of UTCI itself, so the task is nearly a lookup and spatial structure adds little.

The deployed Grasshopper tool does not have simulated MRT: it uses the closed-form `estimate_mrt` in `06_deployment/geometry_converter.py`. So the question is: **with the MRT the tool can actually produce, how accurate is each model, and does the graph help?** This feeds a graduate-application portfolio (Columbia GSAPP CDP) where claims must be honest: validated against simulation only, never against field measurement.

## 2. Results so far (same 45 test scenes, 166,188 values; ground truth = Radiance/EnergyPlus UTCI)
| Method | R² | RMSE (°C) | MAE (°C) |
|---|---|---|---|
| UTCI formula on estimated MRT, no training | 0.620 | 3.27 | 2.73 |
| MLP, estimated MRT, seed 0 / 1 / 2 | 0.949 / 0.947 / 0.945 | 1.19 / 1.22 / 1.25 | 0.81 / 0.85 / 0.85 |
| **GNN, estimated MRT** | **TO RUN** | **TO RUN** | **TO RUN** |
| Reference: MLP, simulated MRT (1 seed) | 0.991 | 0.49 | 0.25 |

Raw files are in `results/` (`*.json`, per-scene predictions `*_test.npz`, logs). A GNN run was started on CPU (~158 s/epoch, then ~8 min for 3 epochs after batching) and killed; **its numbers must not be used.**

## 3. Files in this folder
- `run.py` — one run: `--model {mlp,gnn} --mrt {est,sim} --seed N [--epochs 200] [--threads N] [--data PATH] [--out PATH]`. Writes `results/<model>_<mrt>_s<seed>.json` (+ `.pt`, `_test.npz`). Device is `cuda` if available.
- `fast.py` — `make_forward(model)`: runs the 11 hourly steps as one disjoint graph (identical operations/weights as `UrbanGraph.forward`, only batched). Checked equal: max abs diff ≈ 1e-8 (`check_eq.py`).
- `formula.py` — no-learning baseline (pythermalcomfort UTCI on the estimated MRT).
- `check_eq.py` — equivalence check of batched vs original forward on 3 test scenes.
- `live_loss_plot.py` — 3-line stub; `04_training/train.py` imports `LiveLossPlotter` from a module that is absent in the repo.
- `results/` — finished MLP/formula results and logs.

Expected location: `urban-thermal-gnn/04_training/fair_test/`. `run.py` derives the repo root as `ROOT.parent.parent` and adds `04_training`, `03_model`, `02_graph_construction`, repo root and `fair_test` to `sys.path`. Default `--data` is `01_data_generation/outputs/real_simulations_v5/` and must contain `ground_truth_v5.h5`, `scenarios_v5_subset.pkl`, `epw_data.pkl`, `dynamic_edge_cache.h5` (the dataset class reads the cache next to the h5; without it the shadow/veg_et/convective edges are silently missing — make sure the "dynamic_edge_cache.h5 not found" warning does **not** appear). If any of these files are elsewhere, pass `--data`.

I verified in a simulated repo layout (symlinks): MLP epoch-1/2 losses reproduce the earlier log exactly (train 0.24073 / val 0.08329), and `check_eq.py` passes. The GNN training loop itself has **not** been run to completion anywhere.

## 4. How the estimated-MRT dataset wrapper works (`load()` in run.py)
The original `UTCIGraphDataset(h5, scenarios_pkl, epw_pkl, split, dim_air=9)` gives each scene a HeteroData with `air.x` of shape `[N_air, 11, 9]` (normalised) and `air.y` `[N_air, 11]` (normalised UTCI). Feature **index 1 is MRT** (feature order `ta, mrt, va, rh, …`; `formula.py` relies on the same order). The wrapper overwrites only that column:

```python
def estimate_mrt(ta, ghi, svf, shadow, alt):   # copied verbatim from 06_deployment/geometry_converter.py
    alt = math.radians(max(alt, 5.0))
    return ta + (ghi*math.sin(alt)*(1-shadow) + ghi*0.15*svf + ghi*0.10*(1-svf)) / 100.0

# per scene s, per hour index t (hr = ds.sim_hours[t]):
month = int(s.attrs['assigned_month'])
clim  = {c.hour: c for c in epw.get_typical_day(month=month, stat='hottest')}
ta, sh, svf = s['ta'][()], s['in_shadow'][()].astype(np.float32), s['svf'][()]
alt,_ = solar_position(epw.latitude, epw.longitude, epw.timezone, c.month, c.day or 15, hr)
m = estimate_mrt(ta[t], float(c.ghi), svf, sh[t], alt)
g['air'].x[:, t, 1] = (m - st['mrt']['mean']) / st['mrt']['std']     # st = ds.norm_stats (train-split stats of the SIMULATED mrt)
```
Everything else (Ta, wind, RH, SVF, shadow, object features, edges, target) stays as in the dataset. Caveat to keep in mind and to state in any write-up: SVF, shadow and wind are still the **simulation's** values, whereas the deployed tool computes its own geometry-based ones, so this test is still optimistic relative to the tool. The normalisation uses the simulated-MRT mean/std on purpose (the distribution shift is part of the test).

## 5. Training configuration (identical for both models; mirrors `04_training/train.py` except where noted)
- Split: the dataset's own 210 / 45 / 45 (month-stratified). Test = 45 scenes × 11 hours.
- Batch: one scene (graph) per step, fixed order (as `train.py`).
- Loss: **data MSE only** on normalised UTCI. No physics loss, no sensor loss (so numbers are NOT comparable to `ablation.py`/`ablation_v5.log`).
- Optimiser: AdamW, lr 1e-3, weight_decay 1e-4; `ReduceLROnPlateau(mode='min', factor=0.5, patience=10, min_lr=1e-6)` stepped on val MSE; gradient clipping 1.0.
- Stopping: best-val checkpoint; stop after **25** epochs without improvement (`train.py` default is 20 — I used 25 for both models), max 200 epochs.
- Seeds: `torch.manual_seed` / `np.random.seed`. Interim test metrics are written every 5 (MLP) / 2 (GNN) epochs from the best-val weights, so a killed run still leaves a usable partial JSON (`"finished": false` — never report an unfinished run).
- MLP (identical to V0 in `ablation.py`): `Linear(9*11→256) → ReLU → Linear(256→256) → ReLU → Linear(256→11)`, per air point, all 11 hours flattened; ignores graph, objects and climate context.
- GNN: `UrbanGraph(hidden_dim=128, n_rgcn_layers=3, lstm_hidden=256, dim_air=9, out_timesteps=11, dropout=0.1)`; environment/time context from `build_env_time_seq(epw, ds.sim_hours, month=7)` (month 7 hard-coded, as in `train.py`).
- **Unverified assumption:** lr 1e-3 and the dropout/hidden sizes were copied from my reading of `train.py`/`build_model` defaults, not from the checkpoint's config file. Please diff against the config used for `checkpoints_v5_300` and tell the user if they differ.

## 6. Tasks (in this order)
1. **Environment check.** `python -c "import torch;print(torch.cuda.is_available())"`; need `torch_geometric`, `h5py`, `pythermalcomfort`, `pyyaml`. `pip install` what's missing (no lightning needed). Locate the data directory (section 3).
2. **Sanity.** `python check_eq.py` (expect max diff < 1e-6) and `python run.py --model mlp --seed 0 --epochs 3 --out /tmp/t` (epoch-1 train/val ≈ 0.24073 / 0.08329 on CPU; small GPU nondeterminism is fine).
3. **Time one GNN epoch on GPU**, tell the user the estimate, then run **GNN, est MRT, seeds 0, 1, 2** (`python run.py --model gnn --seed N`). Run seeds sequentially unless memory clearly allows parallel. Do not stop early: 25-epoch patience, up to 200 epochs.
4. Optional but valuable (ask the user first if it is slow): `--model gnn --mrt sim --seed 0` as the reference row, to see whether the graph helped when MRT was simulated.
5. `python formula.py` already done; re-run only if data changed.
6. **Aggregate** into `results/summary.csv` and a markdown table: per model mean ± sd over seeds for R², RMSE, MAE; also a **paired per-scene comparison** MLP vs GNN on the same 45 scenes (per-scene RMSE from the `*_test.npz`, which stores one array `[N_air, 11]` per test scene in test-split order; truth is recomputable via the dataset).
7. **Error analysis for the portfolio** (save as CSV/PNG in `results/analysis/`): per-scene RMSE ranking with the worst 5 scenes; error by hour; error vs. share of buildings with default 3-floor height (only ~14% of OSM buildings carry real height tags); error in the hot tail (e.g. top 10% UTCI); a spatial error map (pred − truth) for the 3 worst and 1 typical scene, for both models.

## 7. Reporting rules (honesty is the point)
- Report 3-seed mean ± sd; call the GNN better only if it beats the MLP beyond seed spread **and** wins on most scenes in the paired comparison. If it doesn't, say so plainly: "graph structure did not improve accuracy on this data" is a valid and useful finding.
- Always say: validated against simulation only; SVF/shadow/wind still from the simulation; the 0.975 headline in `V5_HONEST_STATUS.md` used simulated MRT and does not describe the deployed tool.
- Never cite an unfinished run or the killed CPU GNN run.
- Do not claim physics losses improve accuracy; this experiment does not test them.

## 8. What to hand back to the user
1. The final table (section 2 format) with GNN rows filled and the seed spread.
2. `results/` folder (json, logs, npz, analysis).
3. Five or six lines of plain-language interpretation, and any discrepancy found in section 5's unverified assumption.
The assistant that wrote this will use them to fill portfolio pages 6, 7, 9, 10 and the "pending" row of the page-8 table.

## 9. Known pitfalls
- `fast.py` caches merged edge tensors keyed by `air.data_ptr()`. `run.py` therefore moves each graph's tensors to the device **once** (`g._dev`) so the key is stable on GPU; without that the cache never hits and grows without bound. Don't undo it.
- `train.py` is imported only for `build_env_time_seq`; importing it prints a "lightning not installed" warning — harmless.
- Windows: use `--threads` sensibly, run from inside `fair_test/` (`formula.py` and `check_eq.py` call `runpy.run_path('run.py')` by relative path).
