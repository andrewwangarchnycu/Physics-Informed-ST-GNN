# 12 · References

## 12.1 Academic literature cited by the project's paper draft

- Aman, J., Kim, J. B., & Verniz, D. (2023). AI-Integrated Urban Building Energy Simulation: A framework to forecast the morphological impact on daylight availability. *eCAADe Proceedings*, 2, 369–378. https://doi.org/10.52842/conf.ecaade.2023.2.369
- Cheng, W., Chu, Y., Xia, C., Zhang, B., Chen, J., Jia, M., & Wang, W. (2023). Urban GenoGAN: pioneering urban spatial planning using the synergistic integration of GAN, GA, and GIS. *Frontiers in Environmental Science*, 11. https://doi.org/10.3389/fenvs.2023.1287858
- Coccolo, S., Pearlmutter, D., Kaempf, J., & Scartezzini, J. (2018). Thermal Comfort Maps to estimate the impact of urban greening on the outdoor human comfort. *Urban Forestry & Urban Greening*, 35, 91–105. https://doi.org/10.1016/j.ufug.2018.08.007
- Dağlier, Y., Ekici, B., & Korkmaz, K. (2025). Developing Machine Learning Models to Predict Outdoor Thermal Comfort of Kinetic Shading Devices: An approach for global optimization. *eCAADe Proceedings*, 1, 211–216. https://doi.org/10.52842/conf.ecaade.2025.1.211
- Hu, Y., Cheng, X., Wang, S., Chen, J., Zhao, T., & Dai, E. (2021). Time series forecasting for urban building energy consumption based on graph convolutional network. *Applied Energy*, 307, 118231. https://doi.org/10.1016/j.apenergy.2021.118231
- Lopez-Cabeza, V. P., Videras-Rodriguez, M., & Gomez-Melgar, S. (2025). An Open-Source urban digital twin for enhancing outdoor thermal comfort in the city of Huelva (Spain). *Smart Cities*, 8(5), 160. https://doi.org/10.3390/smartcities8050160
- Oskarsson, J. (2025). *Modeling Spatio-Temporal Systems with Graph-based Machine Learning* [Dissertation, Linköping University]. https://doi.org/10.3384/9789181181173
- Raissi, M., Perdikaris, P., & Karniadakis, G. (2018). Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. *Journal of Computational Physics*, 378, 686–707. https://doi.org/10.1016/j.jcp.2018.10.045
- Shan, R., Ning, H., Xu, Q., Su, X., Guo, M., & Jia, X. (2025). Physics-Informed and Explainable graph neural networks for generalizable urban building energy modeling. *Applied Sciences*, 15(16), 8854. https://doi.org/10.3390/app15168854
- Wu, Z., Li, M., Liu, W., Wang, Z., Cheng, J., & Kwok, H. (2024). A Data-Driven Model for Sustainable Performance prediction of residential block layout design using Graph Neural network. *eCAADe Proceedings*, 1, 575–584. https://doi.org/10.52842/conf.ecaade.2024.1.575
- Xin, W., Huang, C., Li, P., Zhong, J., & Yao, J. (2025). UrbanGraph: Physics-Informed Spatio-Temporal Dynamic Heterogeneous Graphs for Urban Microclimate Prediction. *arXiv*. https://doi.org/10.48550/arxiv.2510.00457

## 12.2 Additional literature consulted (project reference library, not yet formally cited in the paper draft)

- Roger, C., Hendrick, M., Burger, M., Peleg, N., Fatichi, S., & Manoli, G. (2026). Hourly Urban Air Temperature Forecasting with Graph Machine Learning. *ARC Geophysical Research*, 2, 3. — A closely related framing of the same underlying problem: a directed, weighted sensor graph combined with a Diffusion Convolutional Recurrent Neural Network (DCRNN) encoder and a multi-horizon MLP decoder, trained on 113 low-cost temperature sensors in Bern, Switzerland, forecasting up to 24 hours ahead (RMSE 2.99 K with past-only meteorology, 1.68 K with future meteorology available) and combined with regression-kriging to produce 50 m-resolution hourly UHI-intensity maps. Distinct from this project in framing (a pure sensor-forecasting graph rather than a design-morphology-driven graph, and no physics-informed loss or generative design coupling), but directly relevant background for the graph-based urban-temperature literature. Retained in the project's own literature folder (`99_thesis/Reference Paper/`).

## 12.3 Foundational algorithms

- Deb, K., Pratap, A., Agarwal, S., & Meyarivan, T. (2002). A fast and elitist multiobjective genetic algorithm: NSGA-II. *IEEE Transactions on Evolutionary Computation*, 6(2), 182–197. — The feasibility-first non-dominated sorting, crowding-distance, and elitist environmental-selection scheme implemented from scratch in `07_optimization/nsga2_engine.py`; see [09 § 9.6](09-Generative-Design-Optimization.md).
- Deb, K., & Agrawal, R. B. (1995). Simulated Binary Crossover for Continuous Search Space. *Complex Systems*, 9(2), 115–148. — The SBX crossover operator used in `07_optimization/chromosome.py`.
- Deb, K. (1996). *Genetic Algorithms for Function Optimization* [Technical report]. — The polynomial mutation operator used alongside SBX in `07_optimization/chromosome.py`.

## 12.4 Standards and reference indices

- Universal Thermal Climate Index (UTCI) — the project's primary outcome metric; six-class thermal-stress classification thresholds (`[-40, 9, 26, 32, 38, 46, 200] °C`) are used consistently across evaluation ([07](07-Training-Evaluation-and-Ablation.md)) and live deployment classification ([08](08-Deployment-Architecture.md)).
- Sky View Factor (SVF), ISO 7726 (referenced in `03_model/loss/physics_penalty.py`'s radiation-constraint rationale) — the standard underlying the radiation-constraint's shade/sun distinction (see [06](06-Physics-Informed-Loss-Function.md)).

## 12.5 Data sources

- **EnergyPlus Weather (EPW) file**: `TWN_NOR_Hsinchu.City.467570_TMYx.2011-2025.epw`, climate.onebuilding.org (ERA5-based Typical Meteorological Year).
- **OpenStreetMap (OSM)**: building footprints, extracted both live (Overpass API) and offline (`pyosmium` against `taiwan-latest.osm.pbf`).
- **ETH Zürich Global Canopy Height** dataset (10 m resolution): tree canopy position and height.
- **Taiwan Central Weather Administration (CWA)**: station C0D660 (Hsinchu), hourly wind/temperature/humidity climatology.
- **Taiwan Ministry of Environment (MOENV) IoT sensor network**: 10-minute-interval temperature/humidity sensors, Hsinchu East District.
- **Ladybug Tools** (`honeybee`, `honeybee-radiance`, `honeybee-energy`, `lbt-recipes`, `ladybug-comfort`): orchestration layer for the V5 pipeline's real Radiance and EnergyPlus simulation (`utci_comfort_map`, `sky_view` recipes).
- **Radiance 6.0.2** (LBNL-ETA) and **EnergyPlus 25.2.0** (bundled with **OpenStudio 3.11.0**): the physics engines actually invoked by the V5 data-generation pipeline.

## 12.6 Primary project documents this wiki was compiled from

These are internal repository documents, not external publications, listed here for provenance since large parts of this wiki (especially [03](03-Data-Generation-and-Sensor-Calibration.md), [07](07-Training-Evaluation-and-Ablation.md), and [11](11-Limitations-and-Future-Work.md)) are drawn directly from them:

- `building_morphology_optimization_framework.md` — the project's paper draft, the primary source for [01](01-Background-and-Literature-Review.md), [05](05-Model-Architecture-PI-ST-GNN.md), [06](06-Physics-Informed-Loss-Function.md), and the headline results in [07](07-Training-Evaluation-and-Ablation.md).
- `V4_HONEST_STATUS.md` and `V5_HONEST_STATUS.md` — itemised, self-audited completion/limitation records for the V4 and V5 data-generation pipelines; the primary source for [03](03-Data-Generation-and-Sensor-Calibration.md) and much of [11](11-Limitations-and-Future-Work.md).
- `PIPELINE_PROGRESS.md` — progress record for the V2 high-resolution data-pipeline rebuild.
- `ENVIRONMENT_SETUP.md` — cross-machine reproducibility guide, source for the version-history detail in [07 § 7.3](07-Training-Evaluation-and-Ablation.md) distinguishing `checkpoints_v2`/`v2_fixed`/`v3`.
- `99_thesis/thesis.md` — the project's original thesis outline, the source for the A\*-pathfinding framing discussed in [01 § 1.4](01-Background-and-Literature-Review.md) and [11 § 11.7](11-Limitations-and-Future-Work.md).
- Source code directly consulted for architectural and numerical accuracy: `03_model/urbangraph.py` and `03_model/layers/*.py`, `03_model/loss/*.py`, `02_graph_construction/dataset.py`, `06_deployment/app.py`, `07_optimization/*.py`, `00_config/site_constraints.yaml`.

---
Previous: [11 · Limitations and Future Work](11-Limitations-and-Future-Work.md) · Back to: [00 · Home](00-Home.md)
