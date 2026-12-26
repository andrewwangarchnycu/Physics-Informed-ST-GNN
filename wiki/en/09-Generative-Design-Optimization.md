# 09 · Generative Design Optimization (NSGA-II)

## 9.1 Role in the pipeline

Once the surrogate model can score a design in milliseconds (see [07 § 7.4](07-Training-Evaluation-and-Ablation.md)), it becomes practical to wrap it inside a genuine evolutionary multi-objective search rather than only using it for single-shot prediction. `07_optimization/` implements this: a chromosome encoding for building/tree layouts, a regulatory feasibility checker, a fitness evaluator that calls the trained GNN, and a **from-scratch NSGA-II engine written in plain NumPy** — no `pymoo`, `DEAP`, or other external multi-objective optimisation library is used.

## 9.2 Chromosome encoding

`07_optimization/chromosome.py` represents an entire design as a flat, fixed-length real-valued vector in $[0,1]^n$, decoded against a `ChromosomeConfig` (site bounding box, building/tree counts, allowed ranges). Two building-encoding modes are supported, both fixed-length so that SBX crossover and polynomial mutation need no special-casing:

**Rectangular mode (default)** — 6 genes per building: `[cx, cy, w, d, rot, floors]` (centroid, width, depth, rotation 0–180°, floor count), plus 4 genes per tree: `[x, y, radius, height]`.

**Free-form mode** (`cfg.freeform = True`) — each building instead uses `3 + n_shape_verts` genes: `[cx, cy, floors, r₀, r₁, ..., r_{n-1}]`, where the $r_i$ are radial distances from the centroid sampled at $n$ evenly-spaced angles — i.e. a **star-shaped polygon**, $r(\theta)$, defined as a single-valued function of angle. This is a deliberate safety property, not an incidental one: because $r(\theta)$ is single-valued, the resulting footprint is *guaranteed* to be simple (non-self-intersecting) no matter what SBX crossover or polynomial mutation does to the radii — an arbitrary vertex-list genome would not have this guarantee, since crossover between two vertex lists can easily produce a self-intersecting polygon. Free-form mode is an implementation capability beyond what the project's paper draft describes in prose (which documents only the 6-D rectangular genome), and is one of this wiki's flagged genuine extensions — see [10 · Key Innovations and Contributions](10-Key-Innovations-and-Contributions.md).

Default `ChromosomeConfig` ranges: 2 buildings, 4 trees, floor range 2–8, building width/depth 8–30 m, tree radius 1.5–5 m, tree height 3–10 m, floor height 4.5 m (this module's own default — distinct from the 3.6 m used during dataset generation, see [03 § 3.1](03-Data-Generation-and-Sensor-Calibration.md)), free-form radius range 3–15 m with 8 vertices by default.

Genetic operators:
- **SBX crossover** (Simulated Binary Crossover, Deb & Agrawal 1995), $\eta = 20$, applied with probability 0.9.
- **Polynomial mutation** (Deb 1996), $\eta = 20$, per-gene probability $1/n$ by default.

## 9.3 Regulatory feasibility: five constraints, feasibility-first

`07_optimization/constraints.py`'s `ConstraintChecker` computes five non-negative **violation** magnitudes per design (zero means fully compliant):

| Code | Constraint | Formula (violation, ≥0) |
|---|---|---|
| C1 | Floor Area Ratio | $\max(0,\ \text{FAR} - \text{FAR}_{\max})$ |
| C2 | Building Coverage Ratio | $\max(0,\ \text{BCR} - \text{BCR}_{\max})$ |
| C3 | Minimum setback | Summed penetration depth of every building footprint past the inward-offset site boundary |
| C4 | Site containment | Summed penetration depth of every building footprint past the site boundary itself |
| C5 | Building–building overlap | Summed squared overlap estimate between every building pair, via circumscribed-radius approximation |

These combine into a single scalar, $\text{total} = C_1 + C_2 + 0.1\,C_3 + 0.1\,C_4 + 0.01\,C_5$, and a design is **feasible** iff `total < 1e-4`. Defaults (also configurable per API request): `setback = 3.0 m`, `far_max = 3.0`, `bcr_max = 0.6`, `floor_h = 4.5 m` — note `far_max`'s code default (3.0) differs from the FAR 2.5 regulatory ceiling actually used to *generate* the training dataset (see [03 § 3.1](03-Data-Generation-and-Sensor-Calibration.md)); the optimizer's constraint values are request-configurable specifically so a user is not locked to the dataset-generation defaults.

The site polygon is normalised to counter-clockwise winding via a signed shoelace-area check, and the inward setback offset is approximated by moving each vertex toward the polygon centroid by a fixed distance along its centroid-vector — a simplification that is adequate for the convex, near-rectangular site shapes this project targets rather than a general polygon-offset algorithm.

## 9.4 Fitness evaluation: from genome to objectives

`07_optimization/fitness.py`'s `FitnessEvaluator` is the bridge between a raw gene vector and a scored design:

1. **Decode** genes → `Design` (buildings + trees).
2. **Check constraints** — if the total violation exceeds 50.0, return a worst-case fallback objective immediately *without running the GNN at all*. This is a deliberate cheap-reject optimisation: badly infeasible designs are filtered before paying for the (comparatively expensive, though still millisecond-scale) neural-network forward pass.
3. Otherwise, **build the graph** via the same `GNNInputBuilder` used by the deployment server's `predict` handler (see [08 § 8.3](08-Deployment-Architecture.md)), run the trained model, and denormalise the output.
4. **Compute objectives:**
   - $f_1 = \text{mean\_utci}$ — the spatio-temporal mean of predicted UTCI across all air nodes and all 11 hours (minimise).
   - $f_2 = -\text{green\_ratio}$ — negated tree-canopy area (Σ $\pi r^2$ over all trees) divided by site area, capped at 1.0 (stored negated so every objective in the vector can be minimised uniformly; the actual green ratio is maximised).
   - $f_3$ = **walkway thermal exposure** (optional, minimise) — only computed when a fixed pedestrian route is supplied; see §9.5.

If graph construction or model inference raises an exception for any reason (e.g. too few sensor points resolved for a degenerate geometry), the evaluator catches it and again returns the worst-case fallback objective rather than propagating the exception into the optimisation loop — a single malformed individual cannot crash a generation.

## 9.5 The optional third objective: pedestrian walkway exposure

This objective is a direct, honestly-scoped implementation of a formula derived in the project's thesis appendix, ported into `walkway_exposure()`:

$$\Phi(\text{UTCI}) = \frac{\max(0,\ \text{UTCI} - \text{UTCI}_{\text{comfort}})}{\text{UTCI}_{\max} - \text{UTCI}_{\text{comfort}}}, \qquad \text{UTCI}_{\text{comfort}} = 26\,°C,\ \ \text{UTCI}_{\max} = 56\,°C$$

Given a fixed ordered polyline of waypoints (a pedestrian route in site-local coordinates), each consecutive pair forms one walkway edge; that edge's real physical distance is weighted by the heat-stress penalty $\Phi$ at its destination waypoint's nearest sensor node, averaged first over edges (space) and then over the 11 time steps (time), producing a single scalar per design.

**Honest scope disclosure, stated directly in the code and repeated here:** this evaluates **one fixed route per call**, not the full multi-route walkway graph the thesis appendix's derivation is stated in terms of. It validates the already-derived penalty formula and the three-objective NSGA-II formulation on a single representative route; a full A\*-searched multi-route walkway graph — closer to the original thesis outline's ambition (see [01 § 1.4](01-Background-and-Literature-Review.md)) — is explicitly left as future work (see [11](11-Limitations-and-Future-Work.md)). When `walkway_route` is not supplied, the evaluator transparently falls back to the original two-objective formulation.

Related: a `path_canopy` option lets the evaluator additionally account for pedestrian shading canopies along the route (via `compute_covered_mask` in `geometry_converter.py`), with a configurable canopy width.

## 9.6 NSGA-II engine

`07_optimization/nsga2_engine.py`'s `NSGA2Optimizer` follows Deb et al. (2002), implemented directly rather than via a library:

- **Feasibility-first non-dominated sorting** (`fast_non_dominated_sort`) — feasible individuals are Pareto-sorted among themselves by ordinary Pareto dominance; **every** feasible individual is ranked strictly ahead of **every** infeasible one, with infeasible individuals appended as a single trailing front, internally ordered by ascending total constraint violation. This is the standard Deb constrained-domination rule, implemented directly as index bookkeeping rather than through a solver abstraction.
- **Crowding distance** (Deb et al., 2002) — per-front, per-objective normalised spacing, used to preserve diversity along the Pareto front when truncating a generation.
- **Binary tournament selection** — compares two random individuals first by rank, then (on a tie) by crowding distance.
- **μ+λ elitist environmental selection** — parents and offspring are combined (`2n` individuals), re-sorted, and truncated back to `n` by lexicographic `(rank, −crowding)` order, so a strong parent can never be discarded in favour of a weaker offspring.
- **Cancellation** — a `threading.Event` flag lets a long-running search be stopped mid-generation from an external request (see §9.7).

Default run parameters (code-level API defaults, independently configurable per request): `pop_size = 40`, `n_gen = 50`, `crossover_rate = 0.9`, `mutation_eta = 20.0`, `seed = 42`. The paper draft's own reported case-study experiment used a larger configuration — **population 100, 200 generations** — to more thoroughly explore the design space for its published Pareto-front figure.

## 9.7 Live progress and asynchronous execution

`run_sync()` is the actual generational loop; `run_async()` wraps it to run inside a `ThreadPoolExecutor` while pushing per-generation progress dicts onto an `asyncio.Queue`, which is exactly what `06_deployment/app.py`'s `optimize` WebSocket handler drains and forwards to the client as `optimize_progress` messages (see [08 § 8.2](08-Deployment-Architecture.md)). Each progress message reports: `generation`, `n_feasible`, `best_utci`, `best_green`, (`best_walkway_exposure` when the third objective is active), `elapsed_s`, `pareto_count`, and a capped 60-point `pareto_front` array of objective values — small enough to stream every generation for live client-side plotting without waiting for the full search to finish.

## 9.8 Objective formalisation

$$\min f_1 = \text{UTCI}, \qquad \max f_2 = \text{Green Ratio} \qquad \big(\text{optionally: } \min f_3 = \text{Walkway Exposure}\big)$$

which the implementation expresses as the uniform minimisation vector $\min(\text{UTCI},\ -\text{Green Ratio}\ [,\ \text{Walkway Exposure}])$, subject to the five feasibility constraints of §9.3. The terminal output of a completed run is the non-dominated Pareto front: every feasible design on it, with its decoded 3D geometry, its objective values, and its actual computed FAR/BCR, ready to be rendered back into Grasshopper or the web viewer for a designer to browse and select from directly.

---
Previous: [08 · Deployment Architecture](08-Deployment-Architecture.md) · Next: [10 · Key Innovations and Contributions](10-Key-Innovations-and-Contributions.md)
