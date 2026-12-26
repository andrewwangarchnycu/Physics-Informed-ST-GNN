# 04 · Heterogeneous Graph Representation

## 4.1 Why a heterogeneous graph, not a grid

Conventional CNN-based microclimate surrogates rasterise the site into a regular 2D matrix. That forces every building, tree and open-space point onto a shared pixel grid regardless of whether they have anything physically in common at that resolution, and it silently discards genuine topological relationships — "this point is downwind of that building" is not a fact a convolution kernel can see unless it happens to fall inside the receptive field. This project instead represents the site directly as a **heterogeneous graph**:

$$G = (V_{\text{obj}} \cup V_{\text{air}},\ E_{\text{semantic}} \cup E_{\text{contiguity}} \cup E_{\text{shadow}} \cup E_{\text{veg\_et}} \cup E_{\text{convective}})$$

where $V_{\text{obj}}$ and $V_{\text{air}}$ are two node populations with different feature schemas, and the five edge (relation) types are consumed directly by the model's Relational Graph Convolution layers (see [05](05-Model-Architecture-PI-ST-GNN.md)). This is built entirely in `02_graph_construction/dataset.py`'s `UTCIGraphDataset`, without a dependency on PyTorch Geometric — node and edge storage are two small custom container classes (`NodeStorage`, `EdgeStorage`), assembled per scenario into a `HeteroGraphData` object.

## 4.2 Node types

### 4.2.1 Object nodes — buildings *and* trees, in one population

A detail that is easy to miss from the paper text alone but is exactly how the code implements it: **"object" nodes are not buildings-only.** Each scenario's object-node tensor is built by concatenating its buildings *then* its trees into a single `(N_obj, 7)` array — buildings occupy indices `[0, N_bldg)`, trees occupy `[N_bldg, N_obj)` — and this ordering is what lets the dynamic-edge builder later address "the 3rd building" or "the 2nd tree" as plain integer offsets into the same tensor.

| Index | Feature | Building value | Tree value |
|---|---|---|---|
| 0 | height / 50.0 | real building height (m) | real canopy height (m) |
| 1 | floors / 12.0 | storey count | 0 (not applicable) |
| 2 | footprint_area / 2000.0 | Shapely polygon area (m²) | π·radius² (m²) |
| 3 | centroid_x / 80.0 | plan centroid | canopy centre |
| 4 | centroid_y / 80.0 | plan centroid | canopy centre |
| 5 | gfa / 20000.0 | Gross Floor Area | 0 (not applicable) |
| 6 | is_L_shape (0/1) | 1 if the footprint is L-shaped | 0 |

All normalisation divisors (50 m height, 12 floors, 2000 m² footprint, 80 m site dimension, 20,000 m² GFA) are fixed constants tied to the case-study site scale, not learned.

### 4.2.2 Air nodes — pedestrian-level thermal-comfort evaluation points

Air nodes are the open-space sensor grid: up to 6,241 points per scenario at 1.0 m spacing (pedestrian height, 1.5 m per `00_config/site_constraints.yaml`). Each carries a `(T, dim_air)` feature sequence — some entries change every hour, some are fixed per scenario:

**V1 schema, `dim_air = 8`:**

| Index | Feature | Temporal? |
|---|---|---|
| 0 | normalized air temperature (Ta) | yes |
| 1 | normalized mean radiant temperature (MRT) | yes |
| 2 | normalized wind velocity (Va) | yes |
| 3 | normalized relative humidity (RH) | yes |
| 4 | Sky View Factor (SVF), [0,1] | no (static) |
| 5 | in-shadow flag (0/1) | yes |
| 6 | nearest building height / 50.0 | no (static) |
| 7 | nearest tree height / 12.0 | no (static) |

**V2 schema, `dim_air = 9`** (the schema of the currently-deployed V5-300 checkpoint — see [07](07-Training-Evaluation-and-Ablation.md)) appends:

| Index | Feature | Temporal? |
|---|---|---|
| 8 | normalized surface temperature (Ts) | yes |

Surface temperature is computed rather than measured directly: `_compute_surface_temp()` combines the EPW's hourly Global Horizontal Irradiance with each sensor's own air temperature, SVF-adjusted wind speed, and a `"concrete"` default material via `shared/surface_materials.py`'s `compute_surface_temp_scalar_batch`, falling back to `Ta + 5 °C` if EPW data or the materials module is unavailable.

A further V3 schema (`dim_air = 10`) adding a street-canyon height/width-ratio feature is defined in the model code and was trained once (`checkpoints_v3`), but is not the schema used by the production V5-300 checkpoint — see [07](07-Training-Evaluation-and-Ablation.md) for the full version history.

### 4.2.3 Global context — not a node, but a per-timestep vector

Meteorological forcing is not attached to any single node; it is injected as a shared, scenario-wide vector at each time step, encoded separately and fused in after the graph convolution stage (see [05](05-Model-Architecture-PI-ST-GNN.md)):

- **Environment vector (7-D):** `[Ta, RH, WS, sin(WD), cos(WD), GHI, SolarAltitude]`
- **Time vector (2-D):** `[sin(hour), cos(hour)]`, a cyclical encoding of time-of-day

## 4.3 Edge (relation) types

Five relation types are recognised by the RGCN encoder (`RGCNBlock.RELATION_TYPES = ["shadow", "veg_et", "convective", "semantic", "contiguity"]`), split into two static relations (fixed for the whole scenario) and three dynamic relations (recomputed every hour):

| Relation | Direction | Static/Dynamic | Definition |
|---|---|---|---|
| **semantic** | object → object | Static | Fully connected among **all** object nodes — buildings *and* trees together — modelling inter-volume spatial/geometric relationships |
| **contiguity** | air → air | Static | k-Nearest-Neighbours, $K=8$, computed once per scenario via `scipy.spatial.cKDTree` and cached; represents local spatial continuity of the open-space thermal field |
| **shadow** | object (building) → air | Dynamic (per hour) | Building casts a shadow onto an air node; source restricted to the building-only index range `[0, N_bldg)` |
| **veg_et** | object (tree) → air | Dynamic (per hour) | A tree's canopy influences (evapotranspirative cooling of) an air node within its canopy radius; source restricted to the tree-only index range `[N_bldg, N_obj)` |
| **convective** | air → air | Dynamic (per hour) | Wind-driven heat convection from an upwind air node to a downwind neighbour |

Two implementation details are worth calling out because they show real engineering care rather than a naïve edge-list dump:

- **`convective` is not an independent spatial query.** It reuses the already-computed static `contiguity` KNN edge set as its *candidate* pool, then filters it every hour by a simple directional test: for each candidate edge, the source→destination vector is dotted against the hour's downwind unit vector (`[sin(wind_dir), cos(wind_dir)]`), and the edge survives only if the destination is genuinely downwind of the source. This means the expensive part (spatial neighbour search) happens once per scenario, not once per scenario-hour.
- **Index offsetting is centralised, not ad hoc.** Object nodes occupy tensor rows `[0, N_obj)` and air nodes occupy `[N_obj, N_obj+N_air)` in the model's concatenated `h_all = [h_obj; h_air]` tensor (see [05](05-Model-Architecture-PI-ST-GNN.md)). `contiguity` edges are cached 0-indexed in air-local space and get `+ N_obj` added when materialised; `shadow`/`veg_et` edges add `+ N_obj` to their air-side destination and, for `veg_et`, `+ n_bldg` to their tree-side source, so that every edge tensor that reaches the RGCN is already expressed in the correct global index space with no further bookkeeping inside the model.

## 4.4 The dynamic-edge cache: an important piece of project history

`shadow`, `veg_et` and `convective` edges are not computed on the fly inside the training loop — they are precomputed once by `01_data_generation/scripts/11_build_dynamic_edge_cache.py` (and its V5 counterpart, `16_build_dynamic_edge_cache_v5.py`) as **pure geometric post-processing** over already-generated scenario geometry and known solar position/wind data, requiring no re-simulation. The result is cached in a `dynamic_edge_cache.h5` file that sits alongside `ground_truth_*.h5`, storing, per scenario and per hour, a `shadow_src` and `veg_src` index array (`-1` meaning "no source that hour") plus a per-hour circular-mean `wind_dir` series.

This matters because, as both `V4_HONEST_STATUS.md` and `V5_HONEST_STATUS.md` record plainly: **this cache file did not exist for a long stretch of the project's history.** `dataset.py` was always written to *expect* it and falls back gracefully — `dynamic_edges = [{}] * T`, i.e. an empty edge set for every hour — when the file is missing, logging a warning rather than crashing. The practical consequence was that the `shadow`, `veg_et` and `convective` relation types were architecturally declared and wired into the RGCN from the beginning, but carried **zero real edges** through every V1–V4 training run: the model could only ever learn from `semantic` and `contiguity` edges, silently doing without three of its five intended relation types.

V5 closed this gap by actually building the cache (`shapely.STRtree`-accelerated solar-shadow reconstruction from real building geometry and real per-scenario solar azimuth — about 4 seconds for all 300 scenarios; canopy-radius membership testing for `veg_src`; real CWA hourly circular-mean wind direction for `wind_dir`, replacing a previously hard-coded single wind-direction constant that an earlier, unused script had left behind). After the fix, validation R² rose from 0.9721 (150-scenario run, still missing dynamic edges) to 0.9837 (300-scenario run, dynamic edges present) — though because scenario count grew at the same time, the two effects are not cleanly separable, and the project's own documentation is careful to say so rather than attribute the entire gain to the edge fix.

## 4.5 From raw geometry to graph tensors, outside the training pipeline

The same node/edge schema has to be built at *inference* time from arbitrary, freshly-drawn Grasshopper or web-front-end geometry, not just from the pre-baked training HDF5 files. That responsibility belongs to `06_deployment/geometry_converter.py`'s `GNNInputBuilder` class, which accepts a JSON payload (site boundary, building footprints/heights, tree positions/radii/heights, sensor resolution, and optionally a pedestrian path) and produces the same `obj_feat` / `air_feat` / `static_edges` / `dynamic_edges` tensors that `dataset.py` produces from stored data — see [08 · Deployment Architecture](08-Deployment-Architecture.md) and [09 · Generative Design Optimization](09-Generative-Design-Optimization.md), which both depend on it.

---
Previous: [03 · Data Generation and Sensor Calibration](03-Data-Generation-and-Sensor-Calibration.md) · Next: [05 · Model Architecture: PI-ST-GNN](05-Model-Architecture-PI-ST-GNN.md)
