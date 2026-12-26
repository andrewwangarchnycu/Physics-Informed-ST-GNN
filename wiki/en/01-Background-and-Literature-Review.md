# 01 · Background and Literature Review

## 1.1 The problem: thermal comfort cannot keep pace with design iteration

Rapid urbanization and climate change have intensified the Urban Heat Island (UHI) effect, making performance-driven urban design — design that is evaluated against microclimate outcomes as it evolves, not only after it is finished — increasingly necessary. The standard evaluation metric used throughout this project is the **Universal Thermal Climate Index (UTCI)**, a physiological-equivalent-temperature index that captures human outdoor thermal stress as a function of air temperature, mean radiant temperature (MRT), wind speed and relative humidity.

The obstacle is computational cost. Physics-based microclimate simulation — Computational Fluid Dynamics (CFD) engines such as OpenFOAM, or radiation/energy engines such as Radiance and EnergyPlus as orchestrated by Ladybug Tools — can take from minutes to hours per scene. Beyond raw runtime, three further barriers keep these tools out of early-stage design:

1. **They require complete geometric inputs.** They are incompatible with the incomplete, sketch-level representations typical of early design.
2. **They do not tolerate geometric variability well.** Every morphological mutation triggers a full mesh re-generation and re-simulation cycle.
3. **They provide no uncertainty quantification.** A designer receives a single point estimate, not a distribution of plausible outcomes.

The practical consequence is that environmental simulation is usually confined to *post-design validation* rather than being an active, proactive driver inside an iterative generative design loop (Wu et al., 2024).

## 1.2 Prior work this project builds on

### 1.2.1 Machine learning as a simulation accelerator

Recent research has integrated machine learning to accelerate urban performance simulation. Generative Adversarial Networks (GANs), coupled with genetic algorithms and GIS, have been used to synthesise and multi-objectively optimise large-scale urban spatial plans (Cheng et al., 2023 — "Urban GenoGAN"). Purely data-driven surrogate models have also been used to emulate expensive high-fidelity building simulations for residential block layout design (Wu et al., 2024), and ML has been applied specifically to outdoor thermal comfort problems — optimising kinetic shading devices, and evaluating daylight/thermal impacts of morphological attributes (Dağlier et al., 2025; Aman et al., 2023).

### 1.2.2 Graph Neural Networks for non-Euclidean urban structure

Grid-based Convolutional Neural Networks force irregular city geometry into a regularised 2D raster, discarding topological relationships that do not align with a grid. **Graph Neural Networks (GNNs)** instead treat buildings, sensors, or spatial evaluation points as nodes and their physical relationships as edges, which is a much better fit for non-Euclidean urban form (Oskarsson, 2025). Spatiotemporal Graph Convolutional Networks have already been used successfully for urban-scale hourly building energy-consumption forecasting (Hu et al., 2022), and a directed, weighted sensor graph combined with a Diffusion Convolutional Recurrent Neural Network (DCRNN) encoder has been used for hourly urban air-temperature forecasting from a dense low-cost sensor network in Bern, Switzerland (Roger et al., 2026) — a closely related but city-scale, sensor-only (rather than design-morphology-driven) framing of the same underlying spatio-temporal problem.

### 1.2.3 Physics-informed deep learning

Purely data-driven models can behave as "black boxes" that ignore thermodynamic law and, in the worst case, output physically impossible fields — for example a drastic temperature gradient between two adjacent, similarly-shaded zones. **Physics-Informed Neural Networks (PINNs)** address this by embedding physical constraints directly into training, originally for solving nonlinear PDEs (Raissi et al., 2018). The paradigm has since been extended to graph structures: physics-informed, explainable GNNs have benchmarked physical edge features such as inter-building shading for generalisable urban building energy modelling (Shan et al., 2025), and dynamic heterogeneous graphs have been used to explicitly encode causal topologies — localised convection, obstruction — for urban microclimate prediction (Xin et al., 2025, "UrbanGraph").

It is worth being precise about what "physics-informed" means here, because it is easy to conflate with a different, older idea:

> **PINNs vs. grey-box models.** Grey-box models combine a mechanistic sub-model (e.g. a simplified energy-balance equation) with statistically fitted coefficients, keeping an explicit, interpretable physical structure throughout. PINNs, by contrast, are ordinary neural networks whose physical knowledge is injected as *soft constraints in the loss function* — the network architecture itself does not have to mirror any governing equation. The advantage is flexibility: the network can represent relationships that resist closed-form derivation (such as the coupled radiative–convective–conductive exchange in a heterogeneous urban canyon), while the physics loss terms steer training away from physically implausible local minima.

This project follows the PINN pattern, not the grey-box pattern: see [06 · Physics-Informed Loss Function](06-Physics-Informed-Loss-Function.md).

## 1.3 The research gap

Surrogate modelling, spatio-temporal GNNs, and physics-informed neural networks have each been explored separately, but — at the time this project's paper draft was written — no holistic framework combined all three specifically for **optimizing building morphology and urban open space together**. Existing pure-AI models often fail to combine thermal inertia, continuous temporal radiation dynamics, and aerodynamic wake effects into a single architectural design loop; existing morphology-optimization workflows (Wallacei, Galapagos and similar Grasshopper-native tools) typically couple genetic search directly to slow physics solvers rather than to a fast learned surrogate.

This project's stated bridge across that gap is a novel **Physics-Informed Spatio-Temporal Graph Neural Network (PI-ST-GNN)** that:

- fuses **Relational Graph Convolutional Networks (RGCN)** and **Long Short-Term Memory (LSTM)** modules with a physics-guided loss function, rather than using a homogeneous graph or a purely data-driven objective;
- is deployed directly into **Grasshopper3D** (and, in this implementation, also into a standalone web viewer) as an interactive feedback environment, rather than remaining a standalone forecasting benchmark;
- is coupled to a genuine **multi-objective generative optimizer (NSGA-II)** that treats thermal comfort and open-space ecology as co-equal, simultaneously searched objectives rather than a single scalarised target.

The specific combination the paper draft identifies as unaddressed by prior work is the *simultaneous* optimization of three dimensions inside one interactive, design-sketch-speed tool: (i) thermal comfort (UTCI), (ii) ecological quality (canopy coverage), and (iii) statutory compliance (FAR, BCR, setbacks).

## 1.4 Relationship to the original thesis framing

The project's earliest thesis outline (see the repository's `99_thesis/thesis.md` outline) framed the work more specifically around *pedestrian route* thermal comfort: a GNN-based UTCI surrogate feeding an **A\* shortest-path algorithm** with a microclimate-weighted cost function, so that optimization would jointly consider building/open-space form *and* a specific walking path. The system that has actually been built and evaluated (documented in the remaining pages of this wiki) delivers the GNN surrogate and the morphology-level NSGA-II optimizer in full, and includes an initial, honestly-scoped step toward the pathfinding idea — a fixed-route pedestrian heat-exposure objective (see [09 · Generative Design Optimization](09-Generative-Design-Optimization.md)) — while the full multi-route A\*-searched walkway graph remains future work (see [11 · Limitations and Future Work](11-Limitations-and-Future-Work.md)).

---
Next: [02 · System Architecture Overview](02-System-Architecture-Overview.md)
