# 10 · Key Innovations and Contributions

This page collects what is genuinely novel across the project, framed against the specific prior work cited in [01 · Background and Literature Review](01-Background-and-Literature-Review.md), and distinguishes claims the paper draft makes explicitly from extensions this wiki observed directly in the current codebase (which, per the repository's own git history, has continued to evolve past the paper draft's text).

## 10.1 A genuinely heterogeneous, dual-role graph — not a homogeneous sensor graph

Much prior spatio-temporal graph work for urban temperature (e.g. Roger et al., 2026 — see [01 § 1.2.2](01-Background-and-Literature-Review.md)) builds a graph purely over *sensor* nodes, with geometry entering only indirectly as edge weights. This project's graph instead has two structurally different node populations — buildings-and-trees ("object" nodes) and pedestrian-level evaluation points ("air" nodes) — connected through five distinct, semantically meaningful relation types, three of which (`shadow`, `veg_et`, `convective`) are **recomputed every hour** rather than fixed for the whole scenario (see [04](04-Heterogeneous-Graph-Representation.md)). The design decision to fold trees into the *same* object-node population as buildings (rather than a third node type) is a specific, load-bearing implementation choice: it lets `shadow` and `veg_et` edges share one consistent source-indexing scheme (`shadow_src`/`veg_src` as plain offsets into one combined array) without a third relation-aware embedding pathway.

## 10.2 RGCN-warm-started LSTM, not zero-initialised or purely sequential

Rather than initialising the temporal model from zero state (the default for almost every off-the-shelf recurrent architecture) or using a heavier, quadratic-attention sequence model, the LSTM's initial hidden and cell state are derived directly from the spatial RGCN encoding at $t=0$ (§5.5): $h_0 = \tanh(\text{Linear}(h^{\text{RGCN}}_{t_0}))$. This is a small, targeted architectural choice with a clear physical justification (a scene's spatial layout is known upfront and should not have to be re-inferred from a cold start), and it is explicitly reasoned about in the code itself as a deliberate alternative to a Transformer for what is, in this problem, a short and strongly Markovian sequence.

## 10.3 Physics constraints as differentiable soft penalties, correctly distinguished from grey-box modelling

The three physics terms — radiation, temporal smoothness, wind obstruction — are not hand-derived analytic formulas bolted onto the network; they are penalty terms operating directly on the model's own predictions, expressed in normalised units and tuned via Optuna rather than fixed by hand (see [06](06-Physics-Informed-Loss-Function.md)). The ablation study (§7.5) provides genuine empirical evidence for this design, not just a plausibility argument: adding the radiation term measurably improves RMSE over the no-physics baseline, and the project is candid that the temporal and wind terms cost a small amount of accuracy on this particular test distribution while constraining failure modes that are rare in-sample but physically important out-of-sample.

## 10.4 A dependency-free, feasibility-first NSGA-II tightly integrated with async web serving

`07_optimization/nsga2_engine.py` is a complete, correct implementation of Deb et al.'s constrained NSGA-II — feasibility-first non-dominated sorting, crowding distance, SBX crossover, polynomial mutation, μ+λ elitism — written in plain NumPy with no dependency on `pymoo`, `DEAP`, or any other multi-objective optimisation library (see [09](09-Generative-Design-Optimization.md)). It is also, unusually for a from-scratch MOO implementation, built to run inside an async web server from the start: a `threading.Event` cancellation flag and an `asyncio.Queue` progress bridge are first-class parts of the design, not an afterthought bolted on for deployment. This lets a Grasshopper or web client watch a Pareto front evolve generation-by-generation in real time, rather than submitting a batch job and waiting.

## 10.5 A self-intersection-safe free-form building genome

The star-polygon free-form building encoding (§9.2, `radii` parameterised as a single-valued function of angle) is a specific and non-obvious solution to a real problem in evolutionary architectural design: arbitrary polygon genomes are vulnerable to producing self-intersecting, physically nonsensical footprints after crossover or mutation, and typically require an explicit repair or rejection step. Parameterising the footprint boundary as $r(\theta)$ sidesteps the problem structurally — no repair step is needed, and the genome remains a fixed-length real vector fully compatible with unmodified SBX/polynomial-mutation operators. This is a genuine implementation-level contribution visible in the current codebase, beyond what the paper draft's prose describes.

## 10.6 A single geometry-to-graph code path shared by training, live prediction, and optimisation

`GNNInputBuilder` (`06_deployment/geometry_converter.py`) is used identically by the `predict` WebSocket handler and by every single fitness evaluation inside the NSGA-II loop (see [08 § 8.3](08-Deployment-Architecture.md), [09 § 9.4](09-Generative-Design-Optimization.md)). There is one code path from "arbitrary geometry" to "graph tensors the model consumes," not two independently-maintained ones for prediction versus optimisation — a maintainability decision that also functions as a correctness guarantee: the optimizer is scoring designs through exactly the same feature-extraction logic a human designer's single prediction request would go through.

## 10.7 A closed-loop system, not a benchmark model

The paper draft's own framing of its contribution is that surrogate modelling, spatio-temporal GNNs and physics-informed learning have each been explored separately, but not combined and then closed into an interactive design loop that simultaneously handles thermal comfort, ecological quality (canopy coverage), and statutory compliance (FAR/BCR/setbacks) at design-sketch speed (see [01 § 1.3](01-Background-and-Literature-Review.md)). The deployment layer (dual Grasshopper + standalone web client, both against one FastAPI/WebSocket backend, both driving the same NSGA-II engine) is what actually closes that loop, rather than leaving the surrogate as a standalone forecasting benchmark.

## 10.8 A radically transparent, version-labelled evaluation culture

This is a research-process contribution rather than a technical one, but it is unusual enough to be worth naming directly: the project maintains its own "honest status" documents (`V4_HONEST_STATUS.md`, `V5_HONEST_STATUS.md`) that explicitly separate verified fact from approximation, flag prior over-claims (a script named as though it called Ladybug Tools/Radiance/EnergyPlus that, on audit, never actually did — corrected in V5), and refuse to average results across dataset generations that are not directly comparable (see [07](07-Training-Evaluation-and-Ablation.md)). This wiki was written to the same standard deliberately, because collapsing five distinct, honestly-different model generations into one polished headline number would misrepresent exactly the kind of nuance the project's own authors have gone out of their way to preserve.

---
Previous: [09 · Generative Design Optimization (NSGA-II)](09-Generative-Design-Optimization.md) · Next: [11 · Limitations and Future Work](11-Limitations-and-Future-Work.md)
