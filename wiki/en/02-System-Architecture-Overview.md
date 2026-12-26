# 02 · System Architecture Overview

## 2.1 Five computational modules

The project is organised as one integrated pipeline of five modules, each corresponding to a numbered top-level folder in the repository (`urban-thermal-gnn/`):

```
01_data_generation   → 02_graph_construction → 03_model → 04_training
                                                              │
                                                              ▼
                              07_optimization  ←──────  06_deployment
                              (NSGA-II)                 (FastAPI / WebSocket /
                                                          Grasshopper / Web UI)
```

1. **Parametric Morphology Generation** (`01_data_generation`) — procedurally generates urban morphology scenarios governed by site-specific regulatory constraints (FAR, BCR, setbacks), producing the buildings and trees that will later be simulated.
2. **Dataset Compilation** (`01_data_generation`, `sensing_integration`, `shared`) — assembles a calibrated microclimate dataset by combining EnergyPlus Weather (EPW) forcing data, physics-simulation outputs, and empirical sensor calibration (CWA weather stations, MOENV IoT sensors).
3. **Graph-Based Translation** (`02_graph_construction`) — converts building geometry and open-space sensor grids into a heterogeneous, dynamically-edged graph.
4. **Spatio-Temporal Prediction** (`03_model`, `04_training`) — the PI-ST-GNN itself: architecture, physics-informed loss, training loop, evaluation and ablation tooling.
5. **Generative Design Optimization** (`07_optimization`, `06_deployment`) — couples the trained surrogate to an NSGA-II multi-objective optimizer and serves both prediction and optimization in real time to Grasshopper3D and a standalone web client.

Unlike conventional grid-based CNN approaches, which reduce urban environments to a regularised 2D matrix, this pipeline explicitly preserves the topological relationships between morphological semantics (which building shades which sensor, which tree cools which patch of pavement) and spatio-temporal microclimate dynamics, from data generation all the way through to the graph the network consumes. See [04 · Heterogeneous Graph Representation](04-Heterogeneous-Graph-Representation.md).

## 2.2 Repository map

```
urban-thermal-gnn/
├─ 00_config/                 YAML configuration: site geometry, regulations, sampling, sensing sources
├─ 01_data_generation/
│  ├─ inputs/                 Raw CWA CSVs, MOENV IoT CSVs (humidity/temperature)
│  ├─ loaders/                CWA/EPW loader utilities
│  ├─ outputs/                Generated scenarios, simulation NPZ files, ground_truth*.h5, EPW pickles
│  └─ scripts/                Numbered pipeline stages 00→16 (see 03-Data-Generation-and-Sensor-Calibration.md)
├─ 02_graph_construction/
│  └─ dataset.py              NodeStorage / EdgeStorage / HeteroGraphData / UTCIGraphDataset
├─ 03_model/
│  ├─ urbangraph.py           UrbanGraph — the PI-ST-GNN model class
│  ├─ layers/                 InputMLP, GlobalContextMLP, RGCNBlock/RGCNEncoder, TemporalLSTM, OutputMLP
│  └─ loss/                   data_loss.py, physics_penalty.py
├─ 04_training/
│  ├─ train.py                Main training entry point
│  ├─ evaluate.py, ablation.py, optuna_search.py
│  ├─ checkpoints*/            One directory per model generation (v2, v2_fixed, v3, v4, v5, v5_150, v5_300, ablation_ckpts*)
│  ├─ figures/, viz_output/    Figure-generation scripts and rendered outputs (30+ scripts)
│  └─ viz_training.py          Standard evaluation figure suite (figA–figE)
├─ 05_visualization_outputs/   Standalone exported figures (dataset overview, graph features, training curves)
├─ 06_deployment/
│  ├─ app.py                  FastAPI + WebSocket backend
│  ├─ geometry_converter.py   GNNInputBuilder — arbitrary geometry → graph tensors
│  ├─ frontend/                React + Three.js web viewer (Vite/TypeScript project)
│  └─ gh_component/             Compiled Grasshopper components (.ghpy)
├─ 07_optimization/
│  ├─ chromosome.py           Design genome encode/decode, SBX crossover, polynomial mutation
│  ├─ constraints.py          ConstraintChecker — FAR/BCR/setback/containment/overlap
│  ├─ fitness.py               FitnessEvaluator — genome → GNN inference → objectives
│  ├─ nsga2_engine.py          NSGA2Optimizer — feasibility-first NSGA-II
│  └─ run_real_nsga2.py, run_abc_walkway_nsga2.py   Batch-run entry points
├─ sensing_integration/        Real-world data ingestion: OSM (Overpass + offline PBF), CWA, MOENV IoT, ETH canopy height, noise removal
├─ shared/                     Cross-module dataclasses: HourlyClimate, EPWData, surface_materials
└─ 99_thesis/                  Thesis manuscript, meeting notes, reference papers, writing-style guides
```

## 2.3 Environment and hardware

| Item | Value |
|---|---|
| Python | 3.11.x |
| Deep learning framework | PyTorch (CUDA build; falls back to CPU automatically if no GPU is detected) |
| Development GPU | NVIDIA GeForce RTX 5070 Ti Laptop GPU (12.8 GB VRAM), Blackwell architecture (compute capability 12.0), paired with an AMD Ryzen AI 9 CPU |
| CUDA toolchain | CUDA 13.x wheel (`cu130`) required for this GPU generation; CUDA 12.4/12.6 is sufficient for older RTX 30/40-series cards |
| Physics engines (V5 pipeline) | Radiance 6.0.2 (LBNL-ETA), EnergyPlus 25.2.0 (bundled with OpenStudio 3.11.0), driven through `honeybee`/`ladybug`/`honeybee-radiance`/`honeybee-energy`/`lbt-recipes` |
| Deployment server | FastAPI + Uvicorn, single `/ws` WebSocket endpoint |
| Web front end | React 18.3 + TypeScript 5.6 + Vite 5.4, `@react-three/fiber` 8.17 + `@react-three/drei` 9.114 (Three.js 0.169), `zustand` 4.5 for state, `recharts` 2.13 for charts |
| CAD integration | Rhino 8 / Grasshopper, via three compiled `.ghpy` components |

A dedicated `ENVIRONMENT_SETUP.md` and `check_environment.py` script exist in the repository specifically to make the pipeline reproducible on a second machine, because large binary artefacts (`*.h5`, `*.pkl`, `*.pt`, `*.epw`) are deliberately excluded from git via `.gitignore` and must be copied manually.

## 2.4 Data flow, end to end

1. `00_config/*.yaml` define the site (an 80 m × 80 m block at 24.80° N, 120.97° E, i.e. Hsinchu), the applicable zoning regulations, and how many scenarios/buildings/trees to sample.
2. `01_data_generation/scripts/` procedurally samples building footprints and tree positions honouring those regulations, retrieves/derives EPW climate forcing, runs a physics simulation (the specific engine used has evolved across pipeline generations — see [03 · Data Generation and Sensor Calibration](03-Data-Generation-and-Sensor-Calibration.md)), calibrates against real CWA/MOENV sensor readings, and aggregates everything into a `ground_truth_*.h5` file plus a `scenarios*.pkl` geometry archive.
3. `02_graph_construction/dataset.py` reads that HDF5/pickle pair and, per scenario and per time step, builds a `HeteroGraphData` object: object-node and air-node feature tensors, static edges (semantic, contiguity) and dynamic edges (shadow, vegetation evapotranspiration, convective).
4. `03_model/urbangraph.py`'s `UrbanGraph` consumes that graph sequence and predicts an `(N_air, T)` UTCI tensor in one forward pass.
5. `04_training/train.py` optimises the model against the composite data + physics + sensor loss (see [06](06-Physics-Informed-Loss-Function.md)), producing a checkpoint under `04_training/checkpoints_*/`.
6. `06_deployment/app.py` loads the newest available checkpoint (with an explicit fallback chain, see [08 · Deployment Architecture](08-Deployment-Architecture.md)) and exposes it over WebSocket to both the Grasshopper plug-in and the web front end for `predict` requests.
7. `07_optimization/` wraps the same loaded model inside a `FitnessEvaluator`, so an `optimize` WebSocket request runs a full NSGA-II search (population generated → GNN-scored → non-dominated-sorted → bred → repeated for `n_gen` generations), streaming live progress back to the client.

---
Previous: [01 · Background and Literature Review](01-Background-and-Literature-Review.md) · Next: [03 · Data Generation and Sensor Calibration](03-Data-Generation-and-Sensor-Calibration.md)
