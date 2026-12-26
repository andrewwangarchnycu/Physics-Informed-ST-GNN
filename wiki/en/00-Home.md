# PI-ST-GNN Project Wiki

## Building Morphology and Urban Open Space Optimization: A Physics-Informed Spatio-Temporal Graph Neural Network Approach

**Authors:** Cheng-An Wang, June-Hao Hou
**Affiliation:** Graduate Institute of Architecture, National Yang Ming Chiao Tung University (NYCU), Taiwan
**Contact:** 890718ding3316@arch.nycu.edu.tw

This wiki is the consolidated knowledge base for the PI-ST-GNN research project — a Physics-Informed Spatio-Temporal Graph Neural Network surrogate model for predicting outdoor thermal comfort (UTCI) from urban building morphology, coupled with an NSGA-II generative design optimizer and a real-time Rhino/Grasshopper + web deployment. It exists as a bilingual, self-contained reference, independent of the code repository, so the core science, engineering and design-research contributions of the project can be understood without reading source code or the thesis manuscript directly.

Language pair: this English (British-spelling) set mirrors a Traditional Chinese (Taiwan-usage) set at `../zh-TW/`, section-for-section, so either can be used as the authoritative version for a given reader.

---

### How to read this wiki

The pages are ordered to follow the project's own five-module computational pipeline, bracketed by motivation at the front and honest limitations at the back:

| # | Page | Covers |
|---|---|---|
| 01 | [Background and Literature Review](01-Background-and-Literature-Review.md) | Why UHI/UTCI matters, prior work in surrogate microclimate modelling, GNNs, and physics-informed learning; the specific research gap this project fills |
| 02 | [System Architecture Overview](02-System-Architecture-Overview.md) | The five-module pipeline, repository layout, environment/hardware stack |
| 03 | [Data Generation and Sensor Calibration](03-Data-Generation-and-Sensor-Calibration.md) | Parametric scenario generation, EPW forcing, real CWA/MOENV IoT/OSM/ETH canopy data, the V1→V5 data-pipeline evolution |
| 04 | [Heterogeneous Graph Representation](04-Heterogeneous-Graph-Representation.md) | Object nodes vs. air nodes, static and dynamic edge relations, the `dataset.py` graph builder |
| 05 | [Model Architecture: PI-ST-GNN](05-Model-Architecture-PI-ST-GNN.md) | Input MLPs, the RGCN encoder, the RGCN-warm-started LSTM, the output head |
| 06 | [Physics-Informed Loss Function](06-Physics-Informed-Loss-Function.md) | The radiation, temporal-smoothness and wind-obstruction soft constraints and their equations |
| 07 | [Training, Evaluation and Ablation](07-Training-Evaluation-and-Ablation.md) | Metrics, the full model-version history (V1/V2/V3/V4/V5), and the V0–V6 ablation study |
| 08 | [Deployment Architecture](08-Deployment-Architecture.md) | FastAPI + WebSocket backend, the React Three Fiber web front end, the Grasshopper plug-in |
| 09 | [Generative Design Optimization (NSGA-II)](09-Generative-Design-Optimization.md) | Chromosome encoding, regulatory constraints, fitness functions, the from-scratch NSGA-II engine |
| 10 | [Key Innovations and Contributions](10-Key-Innovations-and-Contributions.md) | What is genuinely novel here, framed against the literature |
| 11 | [Limitations and Future Work](11-Limitations-and-Future-Work.md) | What is explicitly not yet solved, honestly scoped |
| 12 | [References](12-References.md) | Full bibliography, consolidated from the paper draft and literature review |

---

### Project snapshot

| Item | Value |
|---|---|
| Core model | PI-ST-GNN (`UrbanGraph` class): Input MLP → 3× Relational Graph Convolution (RGCN) → Global-context fusion → RGCN-warm-started LSTM → Output MLP |
| Task | Predict Universal Thermal Climate Index (UTCI) at pedestrian-level "air nodes" across an 11-hour daytime window (08:00–18:00) |
| Case-study site | An 80 m × 80 m urban block in Hsinchu City, Taiwan (24.80° N, 120.97° E), under Hsinchu's FAR ≤ 2.5 / BCR ≤ 0.60 / 3 m-setback zoning envelope |
| Graph scale | Up to 6,241 air nodes + a handful of building ("object") nodes per scenario, 11 time steps |
| Physics constraints | Radiation (shade-vs-sun consistency), temporal smoothness (thermal-inertia cap), wind obstruction (leeward accumulation cap) — all soft, differentiable penalty terms |
| Dataset scale | 300 parametric scenarios, evolved across five data-pipeline generations (V1–V5), from Monte-Carlo synthetic geometry to real OSM buildings + real CWA/MOENV sensor calibration + real Radiance/EnergyPlus physics |
| Current production accuracy | Test R² = 0.9753, RMSE = 0.833 °C (V5-300, the real-Radiance/EnergyPlus checkpoint currently served by the deployment API) |
| Inference speed | 61.5 ± 24.4 ms per scenario (RTX 5070 Ti Laptop GPU, 6,241 nodes × 11 steps) — roughly three orders of magnitude faster than the coupled Radiance/EnergyPlus simulation it is trained to emulate |
| Optimizer | A from-scratch, dependency-free NSGA-II (feasibility-first non-dominated sorting, SBX crossover, polynomial mutation) minimizing mean UTCI and maximizing green ratio, with an optional third pedestrian walkway-exposure objective |
| Deployment | FastAPI + WebSocket backend; a standalone React Three Fiber (Three.js) web viewer; three compiled Grasshopper (`.ghpy`) components for Rhino 8 |

---

### A note on how this project documents itself

The source repository maintains its own "honest status" documents (`V4_HONEST_STATUS.md`, `V5_HONEST_STATUS.md`) that explicitly separate what was *actually* verified from what is approximated or backfilled, and that flag prior over-claims (for example, an earlier data-generation script was named as if it called Ladybug Tools/Radiance/EnergyPlus, but a code audit found it never did — this was corrected in the V5 pipeline, which genuinely does call those engines). This wiki inherits that same disclosure standard: figures from different model versions and different datasets are kept clearly labelled and are never averaged or conflated into a single "the model achieves X" headline number. Where a page reports a metric, it also reports which dataset/checkpoint it belongs to.
