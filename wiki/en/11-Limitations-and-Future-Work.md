# 11 · Limitations and Future Work

This page consolidates every honestly-scoped limitation raised across the project's own documentation (the paper draft's §5, `V4_HONEST_STATUS.md`, `V5_HONEST_STATUS.md`, and code-level scope notes) into one place, organised by theme rather than by source document.

## 11.1 Ground truth is a calibrated proxy, not an independent physical reference

Every R² figure anywhere in this wiki measures the surrogate's fidelity to a *physics-proxy* target, calibrated against real sensors but not itself validated against a high-fidelity CFD solver (OpenFOAM) or a dedicated microclimate tool such as ENVI-met. This holds even for the most rigorous data-generation generation (V5, real Radiance + EnergyPlus): those are genuine physics engines, but their output has not been independently cross-checked against a second, different physics engine on the same scenes. A preliminary ENVI-met validation for representative scenarios is identified in the paper draft as the most important next step, and has not yet been completed at the time of writing.

## 11.2 Dataset scope is narrow and single-site

All 300 scenarios describe an 80 m × 80 m block under one specific zoning regime (Hsinchu City's FAR/BCR/setback envelope) on one representative hottest-day-of-month condition. The model's generalisability to other climate zones, other block sizes, or other zoning frameworks has not been tested. Because the heterogeneous graph's node features are site-agnostic physical quantities (normalised heights, SVF, temperatures, etc. rather than, say, absolute coordinates tied to Hsinchu specifically), the architecture is inductively capable of transfer in principle — but this has not been demonstrated, and would require retraining or fine-tuning on new-site scenario data.

## 11.3 Real-world input data has specific, named gaps

- **Building envelope material**: OSM supplies footprint and (sparsely) storey count, never construction assembly or material. Both V4 and V5 fall back to a standard construction set (ASHRAE `2019::ClimateZone1::SteelFramed` in V5) rather than real material properties.
- **Building height coverage**: only ~14% of buildings in the Taiwan OSM extract used carry a real height/floor-count tag; the remainder are backfilled with a 3-storey default.
- **Solar irradiance**: sourced from TMY EPW climatology throughout (V1 through V5), never same-day 2025 observation, because the CWA reference station (C0D660) has no radiometer.
- **Wind field spatial resolution**: V4's custom `_shelter_coeff()` applied a per-point street-canyon correction to wind speed; V5's official Ladybug Tools recipe applies one scenario-wide hourly wind-speed value instead (with standard-height reduction only), because supplying custom spatially-varying air-speed matrices to the recipe is not yet implemented. This is a case where the *more* physically rigorous engine (V5) is, on this one specific axis, *less* spatially resolved than the custom approximation it replaced — worth remembering when comparing generations.
- **Single reference weather station**: all CWA-sourced climatology (wind, and temperature/humidity fallback) comes from one station, limiting spatial representativeness across the wider study area.

## 11.4 Physics-loss thresholds are calibrated, not derived

$\delta_{\text{rad}} = 0.5$, $\Delta_{\max} = 0.625$, and the wind term's $1.5\sigma$ trigger (see [06](06-Physics-Informed-Loss-Function.md)) are physically-reasoned constants tuned on the training distribution, not values derived analytically from first principles. Two specific caveats are raised directly by the project:

- The radiation constraint may be **too strict at dawn/dusk**, when thermal inertia can legitimately let a recently-shaded surface stay warmer than a newly-sunlit one — a case the current formula does not distinguish from a genuine violation. Future work: condition the penalty on a lag-adjusted thermal-mass model rather than a flat margin.
- The temporal-smoothness cap may be **too conservative in low-thermal-mass contexts** (e.g. sites dominated by lightweight materials rather than concrete/asphalt), where legitimately faster hourly swings could be incorrectly penalised.

## 11.5 The dynamic-edge cache history is a cautionary example, not a closed issue

As detailed in [04 § 4.4](04-Heterogeneous-Graph-Representation.md), the `shadow`/`veg_et`/`convective` relation types carried zero real edges through every V1–V4 training run because the file `dataset.py` expected (`dynamic_edge_cache.h5`) had never actually been built — a silent fallback to an empty edge set, not a crash, which is exactly why it went unnoticed for as long as it did. V5 fixed the *building* of this cache. Two related items remain open:

- The `convective` relation still uses a **single global wind-direction series per scenario** (a `dataset.py` architectural constraint), not a per-scenario, fully spatially-resolved wind field — even though V5 upgraded that single series from a hard-coded placeholder to a real CWA hourly circular-mean value. Supporting genuinely per-scenario, per-location wind direction would require changing `dataset.py`'s `_build_dynamic_edges` interface.
- The V5-300 validation-R² jump (0.9721 → 0.9837) coincided with both the dynamic-edge fix *and* a scenario-count increase (150 → 300) happening at the same step, so the two contributing effects have not been cleanly isolated by a controlled ablation (e.g. 300 scenarios with and without the fix, holding scenario count constant).

## 11.6 V5's own internal proxy fields carry acknowledged simplifications

- `in_shadow` (an internal NPZ field, distinct from the geometrically exact dynamic-edge shadow calculation) is a derived proxy — shortwave MRT increment below a 3 °C threshold is treated as "effectively unshaded" — rather than the simulation recipe's own native shadow output.
- About 1.39% of UTCI values across the V5-300 dataset are clipped at the [-30, 55] °C operating bound, reflecting genuinely extreme local conditions in the real ray-traced/EnergyPlus fields rather than a simulation defect, but still a hard clip rather than an unbounded true value.

## 11.7 The pedestrian-pathfinding ambition is only partly realised

The project's original thesis outline (see [01 § 1.4](01-Background-and-Literature-Review.md)) proposed a full microclimate-cost-weighted **A\* shortest-path** module, searching over the space of possible pedestrian routes. What exists today (`fitness.py`'s `walkway_exposure()`, see [09 § 9.5](09-Generative-Design-Optimization.md)) validates the underlying penalty formula and the three-objective NSGA-II formulation, but only against **one fixed, pre-specified route** per evaluation — it does not search over routes itself. A full A\*-based multi-route walkway graph, integrated into the fitness evaluation loop so the optimizer could jointly evolve building form *and* discover the best route through it, remains explicitly future work.

## 11.8 Ablation and headline-accuracy figures come from different dataset generations

Readers should not assume the V0–V6 ablation study (§7.5, run on the `checkpoints_v2_fixed` / procedural-geometry track) generalises unchanged to the real-geometry V4/V5 tracks; it has not been re-run there. Similarly, the reported ≈1,000× inference-vs-simulation speed-up (§7.4) is this wiki's own derived estimate from two figures measured in different contexts (a 200-repetition GNN benchmark vs. a full 300-scenario Radiance/EnergyPlus batch), not a controlled head-to-head benchmark — a fair, same-hardware, same-scenario-set comparison remains to be run and is exactly what the paper draft's own placeholder ("speed-up factor will be reported once measured") is waiting on.

## 11.9 Summary table

| Area | What's missing | Planned direction |
|---|---|---|
| Ground truth validation | No independent CFD/ENVI-met cross-check | Preliminary ENVI-met validation on representative scenarios |
| Generalisation | Single site, single zoning regime, single season | Cross-site / cross-climate scenario generation and transfer evaluation |
| Building materials | Standard-assembly defaults, not real construction data | Awaits richer input data sources (not currently available for OSM-derived geometry) |
| Wind field | Scenario-wide single value (V5), no per-point canyon correction | Custom spatially-varying air-speed matrices for the Ladybug Tools recipe |
| Physics-loss thresholds | Fixed constants calibrated on one training distribution | Lag-adjusted thermal-mass model for the temporal term |
| Dynamic edges | Single global wind-direction series; fix/scale-up effects not isolated | `dataset.py` interface change for per-scenario wind fields; controlled ablation |
| Pedestrian routing | Single fixed route, not a searched multi-route graph | Full A\*-based walkway graph integrated into the NSGA-II fitness loop |

---
Previous: [10 · Key Innovations and Contributions](10-Key-Innovations-and-Contributions.md) · Next: [12 · References](12-References.md)
