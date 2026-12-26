# 03 · Data Generation and Sensor Calibration

## 3.1 Case-study site and regulatory envelope

The dataset is generated for an **80 m × 80 m** urban block in **Hsinchu City, Taiwan** (24.80° N, 120.97° E, UTC+8), anchored near NYCU's Guangfu campus. Hsinchu was chosen for three concrete reasons: it exemplifies Taiwan's high-density commercial block typology; the research group already has IoT sensors deployed there, enabling empirical calibration; and CWA (Central Weather Administration) station data are available for the training period (June–September). The applicable zoning envelope, defined in `00_config/site_constraints.yaml`, is:

| Regulation | Value |
|---|---|
| Floor Area Ratio (FAR) | ≤ 2.5 (±0.02 tolerance) |
| Building Coverage Ratio (BCR) | ≤ 0.60 (±0.02 tolerance) |
| Minimum setback | 3.0 m (5.0 m from a road edge) |
| Floor-to-floor height | 3.6 m (dataset-generation default; the downstream optimization module's own default is 4.5 m — see [09](09-Generative-Design-Optimization.md)) |
| Floor count | 3–12 storeys |
| Minimum footprint | 80 m² |

A stochastic sampler populates each scenario with **2–5 discrete buildings** (orthogonal or L-shaped) and **2–5 canopy trees** (4–12 m height), logging Gross Floor Area (GFA) and volumetric centroids as it goes, to keep the 300-scenario dataset morphologically and ecologically heterogeneous.

## 3.2 Climatic forcing

Boundary conditions are drawn from an EnergyPlus Weather (EPW) file for the site — `TWN_NOR_Hsinchu.City.467570_TMYx.2011-2025.epw`, a Typical Meteorological Year file sourced from climate.onebuilding.org (ERA5-based). From it, an 11-hour diurnal sequence (08:00–18:00, hourly) is extracted for the hottest day of the assigned month, using the 15th of that month as the representative simulation day.

## 3.3 Empirical calibration against real sensors

Idealised EPW-driven simulation is bridged to physical reality using two independent real observation networks local to the site:

- **MOENV IoT network** — temperature and humidity sensors in Hsinchu's East District, recording at 10-minute intervals (hourly-averaged for calibration). Sensor placements were chosen to sample the range of Sky View Factor (SVF) and building-density conditions present in the training scenarios.
- **CWA station C0D660 (Hsinchu)** — real hourly wind speed/direction, and a fallback source for temperature/humidity when the IoT reading at a site is unavailable or faulty.

Automated optimisation (Differential Evolution or L-BFGS-B) iteratively refines aerodynamic roughness, pavement albedo and temperature-offset parameters to minimise:

$$\text{Loss} = \text{RMSE}(T_{\text{pred}}, T_{\text{abs}}) + 0.5 \cdot \text{RMSE}(\text{MRT}_{\text{pred}})$$

**This is the single most important honesty caveat in the whole pipeline: the training targets are physics-proxy values, not an independent ground truth.** Even in the most physically rigorous pipeline generation (V5, §3.5 below), UTCI is derived from simplified or semi-empirical radiation/energy models calibrated against sensor data — not validated against a high-fidelity CFD solver such as OpenFOAM or ENVI-met. Every R² figure quoted anywhere in this wiki measures the surrogate's fidelity to *this* proxy, not to an independent CFD reference; closing that gap (e.g. with a preliminary ENVI-met cross-check) is future work (see [11](11-Limitations-and-Future-Work.md)).

## 3.4 Real geometric and ecological data sources

| Source | Role | Honest caveats |
|---|---|---|
| **OpenStreetMap (OSM) building footprints** | Real building plan geometry per scenario, used for shading/SVF/street-canyon calculation | Taiwan OSM height tags are sparse — only ~14% of buildings in the region carry a real `height`/`building:levels` tag; the rest are backfilled with a 3-storey (10.8 m) default. Offline extraction via `pyosmium` against `taiwan-latest.osm.pbf` (rather than live Overpass API calls) surfaced 139,307 buildings region-wide, 20,741 of them with a real height tag, avoiding Overpass rate-limits entirely. |
| **ETH Global Canopy Height** | Real tree-canopy position and height per scenario, at 10 m resolution | Capped at 80 retained trees per scenario (tallest kept) to keep simulation tractable. |
| **CWA station C0D660** | Real hourly wind speed/direction; temperature/humidity fallback | Single station — limited spatial representativeness for the whole region; the station has no solar-radiation sensor, so irradiance always falls back to the TMY EPW climatology rather than a same-day observation. |
| **MOENV IoT network** | Real hourly temperature/humidity per site, and (where usable) direct sensor supervision of the model's predicted UTCI | A meaningful fraction of stations fail sanity checks in any given period (e.g. a reading stuck near 0 °C, or a humidity sensor pinned at 100%) and are filtered, with the pipeline falling back to the CWA station value for that hour. |

## 3.5 Pipeline evolution: V1 → V5

The data-generation pipeline was rebuilt several times, each generation swapping out one honestly-labelled weak point of the previous one while deliberately reusing everything already validated. The table below is the single most load-bearing piece of provenance information in the whole project — it is the reason the wiki labels every accuracy figure by version rather than quoting one number.

| Generation | Geometry | Weather | Physics engine | Grid | Scenarios (train/val/test) |
|---|---|---|---|---|---|
| **V1 / "procedural"** | Purely random Monte-Carlo building placement (no real OSM footprints) | EPW-synthesised | Simplified radiation/EPW-proxy model | 2.0 m spacing, 1,225 nodes/scenario | 300 (205/41/54) |
| **V2** | Same procedural geometry as V1 | EPW + partial CWA calibration | Same simplified proxy engine, adds a surface-temperature (`Ts`) air-node feature (`dim_air`: 8→9) | Upsampled 2× via cubic-spline interpolation to 1.0 m spacing, 6,241 nodes/scenario | 300 (205/41/54) |
| **V3** | Same procedural geometry | Same as V2 | Same engine, adds a street-canyon height/width-ratio feature (`dim_air`: 9→10) | 1.0 m | 300 (205/41/54) |
| **V4** | **Real OSM building footprints** (offline PBF extraction) + **real ETH canopy** | **Real MOENV IoT** (281/300 scenarios for temperature, 212/300 for humidity; CWA fallback otherwise) + **real CWA wind** | Custom Python physics-approximation engine: ray-cast SVF, building/canopy shadow projection, energy-balance MRT, street-canyon wind sheltering, `pythermalcomfort` UTCI | 4 m sensor spacing (~340 nodes/scenario, geometry pruned to the nearest 30 buildings / 20 trees per scenario for CPU tractability) | 300 (210/45/45, stratified by month) |
| **V5** | Same real OSM + ETH geometry as V4 (unchanged) | Same real MOENV/CWA calibration logic as V4 | **Real Radiance 6.0.2 ray tracing + real EnergyPlus 25.2.0 envelope simulation**, orchestrated through Ladybug Tools' official `utci_comfort_map` and `sky_view` recipes — this is the first generation that genuinely calls the named simulation engines | 1.0 m, 6,241 nodes/scenario (same as V2/V3) | Scaled 39 → 150 → 300 (final: 210/45/45, stratified by month) |

A blunt but important note on why V5 exists at all: the V4 status document explicitly records that the earlier data-generation script, despite being named `lbt_batch_runner` (implying Ladybug Tools), **never actually called** Radiance, EnergyPlus, or Ladybug Tools — it was a self-written Python physics approximation. V5 was built specifically to close that gap, and its own status document was written to the same standard of scrutiny, this time confirming genuine engine calls (`radiance/bin/rtrace.exe`, `energyplus.exe`, verified executable; a minimal toy scene was run end-to-end through the real `utci_comfort_map` recipe before the full 300-scenario batch).

### V5 in more detail

- **Honeybee model construction** (`12_build_honeybee_model_v5.py`): buildings are extruded from real OSM footprints to real heights as Honeybee `Room`s with a generic construction/programme and an idealised air-conditioning system, so EnergyPlus can compute envelope surface temperatures (needed for longwave MRT). Trees become semi-transparent (0.4 transmittance) Radiance `Shade` objects at their real canopy position/height/radius, approximating canopy porosity rather than treating foliage as fully opaque.
- **Per-scenario custom EPW** (`13_build_scenario_epw_v5.py`): the base TMY EPW's dry-bulb temperature/RH/wind speed/wind direction hourly values are overwritten, in priority order, by (1) real MOENV IoT hourly profiles where valid, (2) real CWA station month-hour climatology otherwise, (3) the original TMY EPW value only for solar irradiance, which neither station observes. Final tally across 300 scenarios: 281/300 used real IoT temperature, 210/300 used real IoT humidity, and 300/300 used real CWA wind.
- **Simulation execution** (`14_run_lbt_recipe_v5.py`): the official `utci_comfort_map` recipe (Radiance enhanced two-phase shortwave MRT + EnergyPlus envelope-temperature longwave MRT, combined via `ladybug-comfort`'s `OutdoorSolarCal`, with UTCI computed from the recipe's own polynomial — **not** recomputed independently with `pythermalcomfort` as V4 did) plus the official `sky_view` recipe for real ray-traced SVF. All 300 scenarios completed with no failures, at roughly 61 seconds/scenario average (≈5.1 GPU/CPU-hours total).
- **Dynamic-edge cache fix** (`16_build_dynamic_edge_cache_v5.py`): this is arguably the single most consequential bug fix in the project's history (see [04 · Heterogeneous Graph Representation](04-Heterogeneous-Graph-Representation.md) for the mechanism) — the `shadow`, `veg_et` and `convective` RGCN relation types had silently carried **zero real edges** in every prior generation, because `dataset.py` expects a `dynamic_edge_cache.h5` file that had never actually been built. V5 built it via pure geometric post-processing (no re-simulation needed): real solar-azimuth shadow reconstruction via `shapely.STRtree` (≈4 seconds for all 300 scenarios), canopy-radius vegetation lookup, and CWA-derived circular-mean wind direction. Fixing this alone was a substantial contributor to the validation R² improving from 0.9721 (150-scenario, still-broken dynamic edges) to 0.9837 (300-scenario, fixed dynamic edges) — though scenario count grew at the same time, so the two effects cannot be cleanly separated.

### Known limitations carried into V5 (stated plainly, per the project's own disclosure standard)

1. Building envelope constructions and occupancy programmes are ASHRAE-standard defaults (`2019::ClimateZone1::SteelFramed`), not real material data — OSM does not provide envelope construction, so only the footprint and storey count are real.
2. Wind speed is applied as a single scenario-wide hourly value from the CWA profile (with standard-height reduction); it does **not** vary spatially with local building-canyon aspect ratio the way V4's custom `_shelter_coeff()` did — this is the default behaviour of the official `utci_comfort_map` recipe, and supplying custom spatially-varying air-speed matrices is future work.
3. `in_shadow`, an internal NPZ field, is a derived proxy (shortwave MRT increment < 3 °C ⇒ "effectively unshaded") rather than the recipe's native shadow output — this is distinct from, and does not conflict with, the geometrically exact shadow calculation used for the dynamic-edge cache.
4. Solar irradiance is still TMY climatology, not same-day 2025 observation, because the CWA station has no radiometer — identical to the V4 limitation.
5. Real Radiance/EnergyPlus fields are *more* physically extreme than V4's smoother custom approximation: MRT peaks above 77 °C occur at low-SVF pinch points, and about 1.39% of all UTCI values across the 300-scenario dataset (15,680 of 1,126,785) are clipped at the [-30, 55] °C operating bound. This is read as evidence of a harder, more realistic ground-truth signal — not a simulation error — and is the leading explanation for why V5's surrogate test R² (0.9753) sits slightly below V4's (0.9875); see [07 · Training, Evaluation and Ablation](07-Training-Evaluation-and-Ablation.md) for the full comparison.

## 3.6 Supporting data-ingestion modules

Two shared utility packages sit underneath the numbered pipeline scripts and are reused by both the V4 and V5 generations:

- **`sensing_integration/`** — `osm_loader.py` / `osm_pbf_extract.py` (live Overpass and offline PBF building extraction, including a fix for a previously-silent exception that meant buildings had been 100% procedurally generated rather than OSM-sourced), `loader_cwb.py` / `loader_iot.py` (CWA and MOENV parsing), `canopy_loader.py` (ETH canopy height), `noise_removal.py` and `iot_quality_report.py` (sensor sanity-checking), and `sensor_to_graph_features.py` (bridges raw sensor readings into the node-feature schema consumed by `02_graph_construction`).
- **`shared/`** — cross-module dataclasses (`HourlyClimate`, `EPWData` in `climate.py`; `surface_materials.py`), used consistently from data generation through to the deployment server's pickle-based EPW cache (`app.py` explicitly re-registers these classes under `__main__` at startup so the cached pickle can be deserialised).

## 3.7 Output artefacts

Each pipeline generation writes a `ground_truth_<version>.h5` (HDF5, containing per-scenario time-series arrays plus a `normalization` group of global mean/std statistics for `ta`, `mrt`, `va`, `rh`, `utci`), a `scenarios_<version>.pkl` geometry archive, and — from V4 onward — a `site_iot_<version>.pkl` real-sensor archive and a `dynamic_edge_cache.h5` (V5 onward). These are deliberately excluded from git (`.gitignore`) because of their size (the V5 HDF5 file alone is several hundred megabytes) and must be copied by hand between machines, per `ENVIRONMENT_SETUP.md`.

---
Previous: [02 · System Architecture Overview](02-System-Architecture-Overview.md) · Next: [04 · Heterogeneous Graph Representation](04-Heterogeneous-Graph-Representation.md)
