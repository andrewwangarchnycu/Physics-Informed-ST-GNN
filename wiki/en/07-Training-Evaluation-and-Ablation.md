# 07 · Training, Evaluation and Ablation

## 7.1 Why this page separates results by checkpoint, not just by date

This project trained the same architecture on **five distinct dataset generations**, each swapping in more real-world data or a more physically rigorous simulation engine (full detail in [03 · Data Generation and Sensor Calibration](03-Data-Generation-and-Sensor-Calibration.md)). Because the *target itself* changes between generations — from a purely procedural Monte-Carlo scene with a simplified proxy engine, to real OSM geometry with a custom physics approximation, to real OSM geometry with genuine Radiance/EnergyPlus simulation — **R² values from different checkpoints are not directly comparable as a single "accuracy improved/degraded" story.** The project's own status documents insist on this distinction, and this wiki preserves it rather than collapsing everything into one headline number.

## 7.2 Training procedure (common to all versions)

- **Optimiser:** AdamW with `ReduceLROnPlateau` learning-rate scheduling.
- **Early stopping:** patience of 20–25 epochs (varies slightly by run), monitoring validation loss.
- **Loss:** the full composite objective from [06 · Physics-Informed Loss Function](06-Physics-Informed-Loss-Function.md) — data + physics + (where available) sensor supervision.
- **Hardware:** NVIDIA RTX 5070 Ti Laptop GPU, CUDA build of PyTorch (see [02 · System Architecture Overview](02-System-Architecture-Overview.md)); an environment-setup fix during the project confirmed a roughly 3× wall-clock speed-up for a full NSGA-II run once training/inference was correctly moved off an accidental CPU-only PyTorch install (318.9 s vs. 953.7 s for the same optimisation job).

## 7.3 Model-version history

| Checkpoint | Geometry | Physics engine | `dim_air` | Split (train/val/test) | Params | Best epoch | Val R² | Test R² | Test RMSE | Test MAE | Class. Acc. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `checkpoints_v2` | Procedural (Monte-Carlo) | Simplified proxy | 8 | 205/41/54 | — | 90 | 0.9968 | — | — | — | — |
| `checkpoints_v2_fixed` | Procedural (Monte-Carlo) | Simplified proxy | 9 | 205/41/54 | — | 129 | 0.9965 | **0.9957** | **0.194 °C** | **0.104 °C** | **98.3%** |
| `checkpoints_v3` | Procedural (Monte-Carlo) | Simplified proxy | 10 | 205/41/54 | — | 98 | 0.9965 | — | — | — | — |
| `checkpoints_v4` | **Real OSM + real ETH canopy** | Custom Python physics approximation | 9 | 210/45/45 | 1,252,622 | 195 | — | **0.9875** | **0.513 °C** | **0.320 °C** | **95.8%** |
| `checkpoints_v5_300` (**current production**) | Real OSM + real ETH canopy (same as V4) | **Real Radiance + real EnergyPlus** | 9 | 210/45/45 | 1,252,750 | 119 | **0.9837** | **0.9753** | **0.833 °C** | **0.524 °C** | **93.9%** |

`checkpoints_v2_fixed` is the checkpoint the project's paper draft reports its headline architecture-level numbers for (§7.4–7.5 below); `checkpoints_v5_300` is the checkpoint actually loaded by the live deployment server, with an explicit fallback chain (V5-300 → V4 → V2 → V1) if a newer checkpoint file is absent — see [08 · Deployment Architecture](08-Deployment-Architecture.md).

### V5's own internal scaling history

Before reaching 300 scenarios, V5 was validated at two smaller scales, and the project's status document is explicit that each smaller run used a *temporary* weather substitute (TMYx EPW wind speed, in place of real CWA wind) that was fully re-simulated once real CWA data became available:

| V5 stage | Scenarios (train/val/test) | Wind source | Dynamic edges | Val R² | Test R² | Test RMSE | Test MAE | Pass R² ≥ 0.90? |
|---|---|---|---|---|---|---|---|---|
| V5-39 | 27/6/6 | TMYx EPW (placeholder) | Missing (empty) | 0.8293 | 0.3433 | 4.870 °C | 3.803 °C | ❌ Fail |
| V5-150 | 105/24/21 | TMYx EPW (placeholder) | Missing (empty) | 0.9721 | 0.9093 | 1.462 °C | 0.791 °C | ✅ Pass |
| **V5-300 (final)** | 210/45/45 | **Real CWA** | **Present (fixed)** | **0.9837** | **0.9753** | **0.833 °C** | **0.524 °C** | ✅ **Pass** |

The monotonic R² improvement (0.34 → 0.91 → 0.98) is read by the project as confirmation that the early low scores were primarily a small-sample-size artefact rather than an engine or architecture defect — with the important caveat that the dynamic-edge fix and the real-wind-data switch both happened at the 300-scenario stage too, so the final jump cannot be attributed to scenario count alone.

## 7.4 Headline evaluation metrics (`checkpoints_v2_fixed`, paper-reported)

$$R^2 = 1 - \frac{\sum_i (y_i - \hat{y}_i)^2}{\sum_i (y_i - \bar{y})^2}$$

| Metric | Value |
|---|---|
| R² | 0.9957 |
| RMSE | 0.194 °C |
| MAE | 0.104 °C |
| Overall thermal-stress classification accuracy | 98.3% |
| Per-class — Moderate (9–26 °C) | 82.1% |
| Per-class — Strong (26–32 °C) | 95.3% |
| Per-class — Very strong (32–38 °C) | 99.5% |
| Per-class — Extreme (38–46 °C) | 96.4% |
| Per-class — Very extreme (>46 °C) | 51.6% |

54 held-out test scenarios; best checkpoint at epoch 129 of 149, val_loss = 0.0082. The low per-class accuracy in the "very extreme" bin reflects genuine sample scarcity in that range under the July boundary conditions used, not a distinct model weakness confined to that class. The "no thermal stress (<9 °C)" class has no test-set samples at all, since the case-study scenario is a hot July day.

### Inference speed

**61.5 ± 24.4 ms** per scenario (averaged over 200 repetitions; RTX 5070 Ti Laptop GPU; $N_{\text{air}} = 6{,}241$, $T = 11$). For scale: the V5 pipeline's own coupled Radiance + EnergyPlus simulation of the same site averaged **≈61 seconds/scenario** (300 scenarios in ≈5.1 hours — see [03 § 3.5](03-Data-Generation-and-Sensor-Calibration.md)). Dividing these two figures gives an order-of-magnitude speed-up of **roughly 1,000×** — this specific ratio is *this wiki's own derived estimate*, not a number either source document states directly, and it compares two timings that were not measured on the same run or necessarily the same hardware, so it should be read as an order-of-magnitude illustration rather than a controlled benchmark. Even the conservative bound (the GNN's own upper-end latency of ~86 ms) still allows an NSGA-II search to evaluate thousands of candidate designs per hour, where a full physics-based simulation loop would evaluate at most a few dozen.

## 7.5 Ablation study (`checkpoints_v2_fixed` track, 205/41/54 split)

All variants trained on the identical dataset split and hyperparameters, varying only the loss configuration, to isolate the contribution of the graph/LSTM architecture and of each physics term individually (200 epochs maximum, early-stopping patience 25):

| Variant | Description | R² | RMSE (°C) | MAE (°C) | Class. Acc. |
|---|---|---|---|---|---|
| V0 | MLP baseline — no graph, no LSTM (independent per-node regression) | **0.9991** | **0.091** | **0.052** | **99.1%** |
| V3 | Full RGCN+LSTM architecture, physics loss disabled | 0.9963 | 0.179 | 0.085 | 98.6% |
| V4 | + radiation term $\mathcal{L}_{\text{rad}}$ only | 0.9970 | 0.163 | 0.081 | 98.6% |
| V5 | + $\mathcal{L}_{\text{rad}}$ + temporal-smoothness term $\mathcal{L}_{\text{temp}}$ | 0.9956 | 0.197 | 0.108 | 98.1% |
| **V6 (proposed / production)** | **+ $\mathcal{L}_{\text{rad}}$ + $\mathcal{L}_{\text{temp}}$ + wind term $\mathcal{L}_{\text{wind}}$** | **0.9956** | **0.196** | **0.105** | **98.2%** |

**Reading this table correctly matters.** The MLP baseline (V0) achieves the *highest* global R² and lowest RMSE of any variant. That is a real and expected result, not a failure of the graph architecture: V0 has strong per-node statistical signal to exploit, but it has no spatial or temporal inductive bias whatsoever — it cannot propagate a shading effect from one air node to its neighbour, and its predictions are spatially incoherent, since each node is regressed completely independently of every other node. The graph+LSTM variants (V3–V6) knowingly trade a small amount of global point-accuracy for **physically coherent spatial fields**, which is a hard requirement for the downstream NSGA-II optimizer (see [09](09-Generative-Design-Optimization.md)) — an optimizer searching over building layouts needs a UTCI field that responds sensibly and continuously to a moved building, not a field that is accurate on average but spatially inconsistent between adjacent points.

Within the physics-informed variants, adding $\mathcal{L}_{\text{rad}}$ alone (V4) reduces RMSE from 0.179 to 0.163 °C relative to the no-physics baseline (V3) — the single largest accuracy gain of the three terms, consistent with the radiation constraint targeting the most frequent physical violation in the dataset (shaded nodes predicted hotter than sunlit ones under midday summer conditions). Adding $\mathcal{L}_{\text{temp}}$ (V5) and then $\mathcal{L}_{\text{wind}}$ (V6) cost only a marginal further RMSE change (+0.034 °C and −0.001 °C respectively, relative to V4) while constraining violations — temporal oscillation, leeward heat accumulation — that are rare in this particular test set but physically significant in more extreme morphologies not well represented by it.

## 7.6 V4 vs. V5-300: why "more real" does not mean "higher test R²"

`checkpoints_v4` (custom physics approximation, test R² = 0.9875, RMSE = 0.513 °C) outperforms `checkpoints_v5_300` (real Radiance/EnergyPlus, test R² = 0.9753, RMSE = 0.833 °C) on the same 210/45/45 real-geometry split, despite V5's simulation being unambiguously the more physically rigorous of the two. The project's own analysis, which this wiki adopts, gives two concrete reasons rather than treating this as an unexplained regression:

1. **Real ray-traced/EnergyPlus fields are genuinely sharper.** V4's self-written energy-balance approximation is comparatively smooth; real Radiance ray tracing coupled to real EnergyPlus envelope temperatures produces sharper local extremes — MRT peaks above 77 °C at low-SVF pinch points, with about 1.39% of all UTCI values across the 300-scenario V5 dataset clipped at the [-30, 55] °C operating bound. A harder, more extreme ground-truth signal is intrinsically harder for any surrogate to fit exactly, independent of surrogate quality.
2. **Envelope construction is still a standard-assembly approximation**, not real material data, in both V4 and V5 (OSM does not supply envelope construction) — so part of the remaining gap to a fully "real" simulation is attributable to input data limits rather than to the surrogate or even to the physics engine itself.

The gap has also been narrowing steadily as the V5 pipeline scaled up and its dynamic-edge bug was fixed: R² vs. V4's 0.9875 was 0.078 higher at the V5-150 stage and only 0.012 higher at the final V5-300 stage (RMSE gap: 0.95 °C at V5-150 down to 0.32 °C at V5-300) — both figures land in the same order of magnitude, which the project reads as the surrogate converging toward the harder real-physics signal as more training data becomes available, rather than a structural ceiling.

## 7.7 Standard evaluation figure suite

`04_training/viz_training.py` generates a consistent set of diagnostic figures for every checkpoint generation (used identically for V4 and V5-300, enabling direct visual comparison):

- **figA** — training/validation loss convergence curves, validation R² per epoch, learning-rate schedule.
- **figB** — predicted-vs-true scatter over the full test set, plus a residual histogram.
- **figC** — per-hour (08:00–18:00) validation R².
- **figD** — normalised confusion matrix over the six UTCI thermal-stress classes.
- **figE** — spatial comparison (true / predicted / error fields) for a single representative held-out scenario.

For V5-300 specifically: figA shows synchronous, smooth train/val loss decay with no overfitting signature, val R² comfortably clearing the 0.90 deployment threshold; figB shows a scatter tight to the 1:1 line with a symmetric residual distribution centred near 0 °C (mean bias −0.011 °C), with a mild systematic bias still visible in the highest heat-stress band (UTCI > 50 °C); figC shows per-hour R² stable in the 0.92–0.98 range for 08:00–17:00, dropping to 0.844 only at 18:00 (lower sample size/signal-to-noise near sunset) — a substantial improvement over V5-150's mid-day dip to as low as 0.53; figD/figE show a diagonal-dominant confusion matrix (93.9% classification accuracy) and spatially coherent recovery of shading-driven heat-stress gradients.

---
Previous: [06 · Physics-Informed Loss Function](06-Physics-Informed-Loss-Function.md) · Next: [08 · Deployment Architecture](08-Deployment-Architecture.md)
