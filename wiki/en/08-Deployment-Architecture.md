# 08 · Deployment Architecture

## 8.1 Two client surfaces, one backend

The trained surrogate is served from a single Python backend and consumed by **two independent client applications**: a native Rhino 8 / Grasshopper plug-in, for designers already working in that CAD environment, and a standalone browser-based 3D viewer, for use without Rhino at all. Both talk to the same FastAPI process over the same WebSocket protocol.

```
                         ┌─────────────────────────┐
   Rhino 8 / Grasshopper │  UTCIPredictor.ghpy      │
   (.ghpy components)    │  UTCIOptimizer.ghpy      │──┐
                         │  MaterialZoneEditor.ghpy │  │
                         └─────────────────────────┘  │
                                                        │  WebSocket  ws://host:8000/ws
   React + Three.js web  ┌─────────────────────────┐  │  JSON action protocol
   viewer (Vite build)   │  ws.ts client            │──┤
                         └─────────────────────────┘  │
                                                        ▼
                                          ┌───────────────────────────┐
                                          │  FastAPI app (app.py)      │
                                          │  - loads UrbanGraph        │
                                          │    checkpoint at startup   │
                                          │  - GNNInputBuilder          │
                                          │    (geometry_converter.py) │
                                          │  - FitnessEvaluator +       │
                                          │    NSGA2Optimizer            │
                                          │    (07_optimization/)       │
                                          └───────────────────────────┘
```

## 8.2 Backend: FastAPI + WebSocket

`06_deployment/app.py` exposes:

- **`GET /health`** — reports device (`cuda`/`cpu`), whether the model and EPW data are loaded, and the auto-detected `dim_air`.
- **`GET /norm_stats`** — the normalisation mean/std for every physical quantity, needed by any client that wants to denormalise raw model output itself.
- **`WS /ws`** — the single functional endpoint. Every message is a JSON object `{ "action": ..., "id": ..., "data": {...} }`; the server replies asynchronously, tagged with the same `id`, so a client can have multiple in-flight requests.

| Client → Server action | Server → Client response(s) |
|---|---|
| `predict` | `predict_result` |
| `optimize` | `optimize_started`, a stream of `optimize_progress`, then `optimize_result` |
| `cancel` | `cancelled` |
| `ping` | `pong` |
| *(any error)* | `error` |

`predict` inference is offloaded to a `ThreadPoolExecutor` (`max_workers = 4`) so it never blocks the async event loop; `optimize` runs the full NSGA-II search in the same executor while streaming live progress back through an `asyncio.Queue`, so a client sees per-generation updates rather than only a final result — see [09 · Generative Design Optimization](09-Generative-Design-Optimization.md) for exactly what each progress message contains.

### Checkpoint loading and auto-detection

At startup, `app.py` selects the newest available checkpoint via an explicit fallback chain — **V5-300 → V4 → V2 → V1** — checking each path's existence in order, and pairs it with the matching normalisation-statistics HDF5 file. Rather than hard-coding the air-node feature width, it **auto-detects `dim_air` from the checkpoint's own weight tensor**: the first layer of the air encoder, `air_encoder.net.0.weight`, has shape `(hidden_dim, dim_air)`, so its second dimension is read directly off the saved `state_dict` before the model is constructed. This means a checkpoint trained with a different air-feature schema (8, 9 or 10 dimensions — see [04](04-Heterogeneous-Graph-Representation.md)) can be dropped in without any code change to the server.

## 8.3 Bridging arbitrary geometry into the graph: `GNNInputBuilder`

Training data comes from a fixed, pre-baked HDF5 file; a live `predict` or `optimize` request comes from whatever geometry a designer just drew. `06_deployment/geometry_converter.py`'s `GNNInputBuilder` class (956 lines) is the component that reconciles the two, accepting a JSON payload —

```json
{
  "site_boundary": [[x, y], ...],
  "buildings": [{"footprint": [[x,y],...], "height": ..., "floor_count": ..., "arcade_depth": ...}, ...],
  "trees": [{"x": ..., "y": ..., "radius": ..., "height": ...}, ...],
  "sensor_resolution": 2.0,
  "path": [[x, y], ...] ,
  "path_canopy": false,
  "path_canopy_width": 3.0
}
```

— and producing exactly the tensor set `03_model/urbangraph.py`'s `UrbanGraph.forward()` expects: `obj_feat`, `air_feat`, `static_edges`, `dynamic_edges`, plus the raw `sensor_pts` array so results can be mapped back onto real-world coordinates for visualisation. This is the same conversion logic used both by the direct `predict` handler and, indirectly, by every fitness evaluation inside the NSGA-II loop (see [09](09-Generative-Design-Optimization.md)) — a single, shared geometry-to-graph code path rather than two independently-maintained ones.

## 8.4 `predict` response contents

A successful `predict_result` payload includes the raw `(N_air, T)` UTCI array (`utci_all`), a time-averaged per-node summary (`utci_mean`), a per-node 6-class thermal-stress classification (`utci_class`, using the same `[-40, 9, 26, 32, 38, 46, 200]` °C bin edges used in evaluation, see [07](07-Training-Evaluation-and-Ablation.md)), an hourly mean/max/min summary, and the measured `inference_ms` for that specific request — giving a client both the full spatial field for rendering and pre-aggregated statistics it doesn't have to recompute itself.

## 8.5 Web front end: a standalone 3D digital-twin viewer

`06_deployment/frontend/` is a self-contained React application (Vite-built), independent of Grasshopper, that renders the same scene, sensor field and optimisation results directly in a browser using WebGL:

| Library | Role |
|---|---|
| React 18.3 + TypeScript 5.6 | Application framework |
| `@react-three/fiber` 8.17 + `@react-three/drei` 9.114 (Three.js 0.169) | Declarative WebGL 3D scene |
| `zustand` 4.5 | Global application state store |
| `recharts` 2.13 | Charting (e.g. Pareto-front / convergence plots) |

Scene components include `Buildings`, `Trees`, `Ground`, `SiteBoundary`, `MaterialZones`, `Arcade`, `Compass`, and a `DragHandle` for interactive geometry editing directly in 3D; the UTCI field itself is rendered by `Heatmap`/`HeatmapField` (with colour mapping in `colorScale.ts`); a `PedestrianPath` component visualises the walkway route used by the optional third NSGA-II objective (see [09](09-Generative-Design-Optimization.md)). Application panels are split into a `Sidebar`, a `SimPanel` (single-shot prediction) and a `GAPanel` (optimisation run configuration and live progress). `ws.ts` wraps the WebSocket protocol described in §8.2, and `payload.ts` serialises the current scene state into exactly the JSON schema `GNNInputBuilder` expects. Once built (`npm run build`), the static output is mounted directly by the FastAPI server itself (`app.mount("/", StaticFiles(...))`), so the same backend process can serve both the API and the web UI with no separate web server required — mounted last in the routing order, specifically so it never shadows `/health`, `/norm_stats` or `/ws`.

## 8.6 Grasshopper plug-in: native compiled components

`06_deployment/gh_component/` provides three components compiled directly for Rhino 8 / Grasshopper (`.ghpy` — a native Grasshopper component assembly, not a scripting-component snippet a user has to paste in):

- **`UTCIPredictor.ghpy`** — sends the current Grasshopper-authored geometry as a `predict` request and returns the UTCI field back into the canvas.
- **`UTCIOptimizer.ghpy`** — configures and launches an `optimize` (NSGA-II) run and streams back live progress plus the final Pareto front, as native Grasshopper outputs.
- **`MaterialZoneEditor.ghpy`** — lets a designer define/edit ground-surface material zones (e.g. paving vs. lawn vs. water) that feed into the surface-temperature computation described in [04 § 4.2.2](04-Heterogeneous-Graph-Representation.md).

Because these are compiled native components rather than ad hoc Python scripting nodes, they integrate with Grasshopper's own data-tree and solution-caching model directly, and this is the client surface the FastAPI backend's own API description (`"Real-time UTCI prediction + GA optimization for Rhino 8 Grasshopper"`) is written for first.

---
Previous: [07 · Training, Evaluation and Ablation](07-Training-Evaluation-and-Ablation.md) · Next: [09 · Generative Design Optimization (NSGA-II)](09-Generative-Design-Optimization.md)
