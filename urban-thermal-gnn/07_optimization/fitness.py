"""
07_optimization/fitness.py
════════════════════════════════════════════════════════════════
Fitness[REMOVED_ZH:3]：[REMOVED_ZH:7] GNN [REMOVED_ZH:2]，compute[REMOVED_ZH:4]

[REMOVED_ZH:2]：
  f1 = mean_utci     — [REMOVED_ZH:5]、[REMOVED_ZH:7] UTCI (°C)，minimize。
                       usage_zones [REMOVED_ZH:2]，[REMOVED_ZH:1] usage-intensity
                       weight compute weighted mean（[REMOVED_ZH:2]weight=1.0，
                       [REMOVED_ZH:1] plain mean [REMOVED_ZH:8]）— see
                       geometry_converter.compute_usage_weights
  f2 = -green_ratio  — [REMOVED_ZH:3]（[REMOVED_ZH:4] / [REMOVED_ZH:4]），maximize（[REMOVED_ZH:2]）

[REMOVED_ZH:4]（[REMOVED_ZH:1] ConstraintChecker compute）[REMOVED_ZH:4] NSGA-II [REMOVED_ZH:2]
feasibility-first [REMOVED_ZH:2]，[REMOVED_ZH:8]。

[REMOVED_ZH:2]：FitnessEvaluator [REMOVED_ZH:5] GNN model [REMOVED_ZH:3]，
      [REMOVED_ZH:5]（app.py）[REMOVED_ZH:5] nsga2_engine [REMOVED_ZH:2]。
"""
from __future__ import annotations
import sys, math, time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import torch

# ── [REMOVED_ZH:2] ────────────────────────────────────────────────────
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parent / "02_graph_construction"))
sys.path.insert(0, str(_HERE.parent / "03_model"))
sys.path.insert(0, str(_HERE.parent / "06_deployment"))

from chromosome import Design, ChromosomeConfig, decode
from constraints import ConstraintChecker

# ── Walkway thermal-exposure penalty (ported from Thesis_GIA appendix
#    appx:walkway_derivation, eq. Phi(UTCI_j) = ReLU(UTCI_j - UTCI_comfort) /
#    (UTCI_max - UTCI_comfort)). UTCI_COMFORT is the fixed comfort threshold
#    used throughout the thesis (26 degC); UTCI_MAX follows the appendix's
#    own reported empirical ceiling (~55-56 degC peak across sampled scenes)
#    used to normalise the penalty to [0,1]. ──────────────────────────────
UTCI_COMFORT = 26.0
UTCI_MAX     = 56.0

# Path-thermal-comfort metrics available as independent Pareto objectives
# (see FitnessEvaluator's path_objectives param) — a user picks any subset,
# each becomes its own f_i in the NSGA-II objective vector rather than being
# folded into a single weighted scalar (keeps the search a genuine Pareto
# front the user can inspect afterwards, not a pre-committed weight guess).
PATH_METRICS = ["phi_penalty", "peak_utci", "mean_utci_path", "exceedance_ratio"]
PATH_METRIC_WORST = {   # objective value used for infeasible/failed evals
    "phi_penalty":      1.0,
    "peak_utci":        60.0,
    "mean_utci_path":   60.0,
    "exceedance_ratio": 1.0,
}


def _phi_penalty(utci: np.ndarray) -> np.ndarray:
    """Elementwise dimensionless heat-stress penalty in [0, 1]."""
    return np.clip(utci - UTCI_COMFORT, 0.0, None) / (UTCI_MAX - UTCI_COMFORT)


def compute_path_metrics(utci: np.ndarray, sensor_pts: np.ndarray,
                          route: List[List[float]]) -> Dict[str, float]:
    """
    Space+time route-thermal-comfort metrics, all computed from the same
    nearest-sensor-per-waypoint pass (Thesis_GIA appx:walkway_derivation
    for phi_penalty; the other three are simpler complementary views of
    the same per-segment UTCI series so a user can see the tradeoff between
    e.g. "low on average" vs "no single bad hotspot").

    NOTE (honest scope disclosure): this evaluates ONE fixed route per call,
    not a full multi-route walkway-graph — see walkway_exposure's original
    docstring / thesis discussion for the same caveat.

    Returns
    -------
    dict with keys PATH_METRICS:
      phi_penalty      — time-averaged, distance-weighted mean heat-stress
                          penalty in [0,1] (Thesis_GIA derivation)
      peak_utci        — worst single (segment, hour) UTCI on the route (°C)
      mean_utci_path   — distance+time-averaged raw UTCI on the route (°C,
                          unlike phi_penalty this is NOT comfort-normalised)
      exceedance_ratio — fraction of (distance x time) on the route above
                          UTCI_COMFORT (26°C), in [0,1]
    """
    if route is None or len(route) < 2:
        return {k: 0.0 for k in PATH_METRICS}
    route = np.asarray(route, dtype=float)
    # nearest sensor index for every waypoint (single nearest-neighbour pass)
    idx = np.array([
        int(np.argmin(((sensor_pts - wp) ** 2).sum(axis=1)))
        for wp in route
    ])
    seg_dist = np.linalg.norm(route[1:] - route[:-1], axis=1)  # (n_seg,)
    dest_idx = idx[1:]                                          # (n_seg,)
    utci_path = utci[dest_idx, :]                               # (n_seg, T)
    w = seg_dist.sum() + 1e-12

    phi = _phi_penalty(utci_path)
    phi_penalty = float(((seg_dist[:, None] * phi).sum(axis=0) / w).mean())

    peak_utci = float(utci_path.max())

    spatial_mean = (seg_dist[:, None] * utci_path).sum(axis=0) / w
    mean_utci_path = float(spatial_mean.mean())

    exceed = (utci_path > UTCI_COMFORT).astype(float)
    spatial_exceed = (seg_dist[:, None] * exceed).sum(axis=0) / w
    exceedance_ratio = float(spatial_exceed.mean())

    return {
        "phi_penalty":      phi_penalty,
        "peak_utci":        peak_utci,
        "mean_utci_path":   mean_utci_path,
        "exceedance_ratio": exceedance_ratio,
    }


def walkway_exposure(utci: np.ndarray, sensor_pts: np.ndarray,
                     route: List[List[float]]) -> float:
    """Back-compat alias for compute_path_metrics(...)["phi_penalty"] — the
    original single-metric walkway exposure (Thesis_GIA appx:walkway_derivation).
    Kept for run_abc_walkway_nsga2.py and other existing callers."""
    return compute_path_metrics(utci, sensor_pts, route)["phi_penalty"]


# ── Population batching: concatenate N individuals' graphs into one
#    block-diagonal mega-graph so FitnessEvaluator.batch_evaluate runs a
#    single model forward pass per generation instead of one per individual.
#    See batch_evaluate's docstring for why this is numerically exact. ──────

def _rebase_indices(idx: np.ndarray, n_obj_i: int,
                     obj_offset: int, air_offset_global: int) -> np.ndarray:
    """Local node index (object space [0,n_obj_i), air space
    [n_obj_i, n_obj_i+n_air_i)) -> global index in the concatenated graph."""
    if idx.size == 0:
        return idx.astype(np.int64)
    is_air = idx >= n_obj_i
    return np.where(is_air, air_offset_global + (idx - n_obj_i),
                     obj_offset + idx).astype(np.int64)


def _concat_gnn_inputs(gnn_ins: List[dict]) -> dict:
    """
    Concatenate GNNInputBuilder.build() outputs for multiple individuals
    into one mega-graph: object nodes of ALL individuals first (in order),
    then air nodes of ALL individuals (in order) — matching
    UrbanGraph.forward()'s own h_all = cat([h_obj, h_air]) layout, just
    with more individuals' worth of each block. Edges are rebased into the
    shared global index space; no edge ever crosses between two
    individuals' subgraphs, so RGCN message passing can't leak information
    between them.
    """
    n_obj_list = [g["obj_feat"].shape[0] for g in gnn_ins]
    n_air_list = [g["sensor_pts"].shape[0] for g in gnn_ins]
    n_obj_total = sum(n_obj_list)

    obj_offsets = np.cumsum([0] + n_obj_list[:-1]).tolist()
    air_offsets_local  = np.cumsum([0] + n_air_list[:-1]).tolist()
    air_offsets_global = [n_obj_total + a for a in air_offsets_local]

    obj_feat = np.concatenate([g["obj_feat"] for g in gnn_ins], axis=0)
    air_feat = np.concatenate([g["air_feat"] for g in gnn_ins], axis=0)
    usage_weights = np.concatenate([g["usage_weights"] for g in gnn_ins], axis=0)

    static_edges: Dict[str, np.ndarray] = {}
    for rel in ("contiguity", "semantic"):
        parts = []
        for g, n_obj_i, obj_off, air_off in zip(gnn_ins, n_obj_list, obj_offsets, air_offsets_global):
            ei = g["static_edges"].get(rel)
            if ei is None or ei.size == 0:
                continue
            src = _rebase_indices(ei[0], n_obj_i, obj_off, air_off)
            dst = _rebase_indices(ei[1], n_obj_i, obj_off, air_off)
            parts.append(np.stack([src, dst]))
        static_edges[rel] = (np.concatenate(parts, axis=1) if parts
                              else np.zeros((2, 0), dtype=np.int64))

    T = len(gnn_ins[0]["dynamic_edges"])
    dynamic_edges: List[dict] = []
    for t in range(T):
        merged_t: dict = {}
        for rel in ("shadow", "veg_et", "convective"):
            parts_src, parts_dst = [], []
            for g, n_obj_i, obj_off, air_off in zip(gnn_ins, n_obj_list, obj_offsets, air_offsets_global):
                edges_t = g["dynamic_edges"][t]
                if rel not in edges_t:
                    continue
                src, dst, _attr = edges_t[rel]
                src = np.asarray(src)
                dst = np.asarray(dst)
                if src.size == 0:
                    continue
                parts_src.append(_rebase_indices(src, n_obj_i, obj_off, air_off))
                parts_dst.append(_rebase_indices(dst, n_obj_i, obj_off, air_off))
            if parts_src:
                merged_t[rel] = (np.concatenate(parts_src), np.concatenate(parts_dst), None)
        dynamic_edges.append(merged_t)

    return {
        "obj_feat":      obj_feat,
        "air_feat":      air_feat,
        "static_edges":  static_edges,
        "dynamic_edges": dynamic_edges,
        "usage_weights": usage_weights,
        "n_obj_list":    n_obj_list,
        "n_air_list":    n_air_list,
    }


class FitnessEvaluator:
    """
    Parameters
    ----------
    model        : [REMOVED_ZH:3] GPU/CPU [REMOVED_ZH:1] UrbanGraph [REMOVED_ZH:2]
    norm_stats   : {"ta":{"mean":…,"std":…}, "utci":…, …}
    epw_data     : EPWData [REMOVED_ZH:2]（[REMOVED_ZH:6]Sequence）
    site_pts     : list of [x,y] [REMOVED_ZH:6]
    cfg          : ChromosomeConfig
    checker      : ConstraintChecker
    device       : "cuda" | "cpu"
    sensor_res   : [REMOVED_ZH:5] (m)
    """

    def __init__(self,
                 model,
                 norm_stats:  dict,
                 epw_data,
                 site_pts:    list,
                 cfg:         ChromosomeConfig,
                 checker:     ConstraintChecker,
                 device:      str = "cuda",
                 sensor_res:  float = 2.0,
                 dim_air:     int = 9,
                 walkway_route: list | None = None,
                 path_canopy: bool = False,
                 path_canopy_width: float = 3.0,
                 wind_speed_override: float | None = None,
                 wind_dir_override: float | None = None,
                 usage_zones: list | None = None,
                 path_objectives: list | None = None):
        self.model       = model
        self.norm_stats  = norm_stats
        self.epw_data    = epw_data
        self.site_pts    = site_pts
        self.cfg         = cfg
        self.checker     = checker
        self.device      = device
        self.sensor_res  = sensor_res
        self.dim_air     = dim_air
        # Fixed pedestrian route (site-local [x,y] waypoints); None disables
        # every path objective (falls back to the original 2-objective
        # evaluator: mean_utci, -green_ratio).
        self.walkway_route = walkway_route
        # Which path-thermal-comfort metrics (see PATH_METRICS) are active
        # Pareto objectives, in order — each becomes its own f_i between
        # mean_utci and -green_ratio, so the GA returns a genuine tradeoff
        # front across all of them rather than one pre-weighted scalar.
        # Default (None, walkway_route set) = ["phi_penalty"] only, i.e.
        # identical to the original single-metric 3-objective behaviour —
        # existing callers (run_abc_walkway_nsga2.py etc.) are unaffected.
        if path_objectives is not None:
            self.path_objectives = [m for m in path_objectives if m in PATH_METRICS]
        else:
            self.path_objectives = ["phi_penalty"] if walkway_route else []
        # Covered pedestrian canopy along walkway_route — see
        # geometry_converter.compute_covered_mask. Only meaningful together
        # with walkway_route (needs >=2 waypoints).
        self.path_canopy       = path_canopy
        self.path_canopy_width = path_canopy_width
        # "what-if" wind exploration knob (see shared.apply_wind_override) —
        # applied uniformly to every GA-evaluated design.
        self.wind_speed_override = wind_speed_override
        self.wind_dir_override   = wind_dir_override
        # Usage-intensity zones (user-drawn) — reweights f1 (mean_utci) so
        # NSGA-II actually optimizes for where people are, not a uniform
        # average over the whole sensor grid. See
        # geometry_converter.compute_usage_weights; None/[] -> weight 1.0
        # everywhere, i.e. identical to the old plain mean.
        self.usage_zones = usage_zones or []

        # [REMOVED_ZH:4]（[REMOVED_ZH:4] import）
        from geometry_converter import GNNInputBuilder
        from train import build_env_time_seq

        self._builder = GNNInputBuilder(norm_stats, epw_data, dim_air=dim_air)
        env_seq, time_seq = build_env_time_seq(epw_data,
                                               list(range(8, 19)),  # 8:00–18:00
                                               month=7,
                                               wind_speed_override=wind_speed_override,
                                               wind_dir_override=wind_dir_override)
        self.env_seq  = env_seq.to(device)
        self.time_seq = time_seq.to(device)

        # [REMOVED_ZH:4]（[REMOVED_ZH:2]compute[REMOVED_ZH:3]）
        from constraints import _poly_area, _site_polygon_ccw
        self._site_area = _poly_area(_site_polygon_ccw(site_pts))

    # ── [REMOVED_ZH:4] ─────────────────────────────────────────────

    @property
    def n_obj(self) -> int:
        return 2 + len(self.path_objectives)

    def evaluate(self, genes: np.ndarray
                 ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Parameters
        ----------
        genes : (n_genes,) float array [0,1]

        Returns
        -------
        objectives  : (n_obj,) [mean_utci, *path_objectives(in order), -green_ratio]
        constraints : (7,) violation vector (≥0)
        """
        design = decode(genes, self.cfg)
        cv     = self.checker.violation_vector(design)
        # worst-case fallback objectives (infeasible / evaluation failure)
        bad = np.array([60.0] + [PATH_METRIC_WORST[m] for m in self.path_objectives] + [0.0])

        if cv.sum() > 50.0:
            return bad, cv

        try:
            objs = self._run_gnn(design)
        except Exception:
            return bad, cv

        return objs, cv

    def batch_evaluate(self, population: np.ndarray
                       ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Parameters
        ----------
        population : (pop_size, n_genes)

        Returns
        -------
        F  : (pop_size, n_obj)  -- see `n_obj` property
        CV : (pop_size, 7)

        Runs ONE forward pass over the whole feasible sub-population
        (concatenated into a single block-diagonal mega-graph — see
        _concat_gnn_inputs) instead of one forward call per individual.
        This is exact, not an approximation: every op in UrbanGraph
        (RGCN message passing, per-node LayerNorm, per-node LSTM) is
        edge-index- or node-local with no cross-sample statistics, so
        concatenating disjoint graphs and running one pass produces
        bit-identical results to evaluating each individual separately —
        it only removes the N-1 redundant Python/CUDA call overheads.
        """
        n = len(population)
        F  = np.empty((n, self.n_obj))
        CV = np.empty((n, 7))
        bad = np.array([60.0] + [PATH_METRIC_WORST[m] for m in self.path_objectives] + [0.0])

        designs = [decode(genes, self.cfg) for genes in population]
        for i in range(n):
            CV[i] = self.checker.violation_vector(designs[i])

        # feasibility-gate exactly as evaluate() did (skip the GNN entirely
        # for individuals that are already known-infeasible)
        #
        # NOTE: a ThreadPoolExecutor across this loop was tried and measured
        # — every worker-count (2/4/8/16) was SLOWER than plain sequential
        # (isolated 5-rep benchmark: sequential mean 3402ms vs threaded
        # 4208-6174ms, all worse, high variance). GIL contention from the
        # Python-level orchestration in build() (dict/list construction,
        # per-hour loops) outweighs whatever the numpy/shapely C calls
        # release the GIL for, at this per-individual task size. Left
        # sequential on measured evidence, not left un-tried.
        candidates = {i for i in range(n) if CV[i].sum() <= 50.0}
        gnn_ins: Dict[int, Tuple[dict, list]] = {}
        for i in range(n):
            if i not in candidates:
                F[i] = bad
                continue
            try:
                payload, route = self._build_payload(designs[i])
                gi = self._builder.build(payload)
                if gi is None or gi["sensor_pts"].shape[0] < 5:
                    raise ValueError("Too few sensor points")
                gnn_ins[i] = (gi, route)
            except Exception:
                F[i] = bad

        if gnn_ins:
            idx_order = list(gnn_ins.keys())
            merged = _concat_gnn_inputs([gnn_ins[i][0] for i in idx_order])

            obj_feat = torch.from_numpy(merged["obj_feat"]).to(self.device)
            air_feat = torch.from_numpy(merged["air_feat"]).to(self.device)
            static_edges = {
                k: torch.from_numpy(v).to(self.device)
                for k, v in merged["static_edges"].items()
            }
            from geometry_converter import dynamic_edges_to_torch
            dynamic_edges = dynamic_edges_to_torch(merged["dynamic_edges"], self.device)

            self.model.eval()
            with torch.no_grad():
                pred = self.model(
                    obj_feat      = obj_feat,
                    air_feat      = air_feat,
                    dynamic_edges = dynamic_edges,
                    static_edges  = static_edges,
                    env_seq       = self.env_seq,
                    time_seq      = self.time_seq,
                )  # (N_air_total, T)

            mu  = self.norm_stats["utci"]["mean"]
            std = self.norm_stats["utci"]["std"]
            utci_all = pred.cpu().numpy() * std + mu  # (N_air_total, T)

            air_cursor = 0
            for k, i in enumerate(idx_order):
                n_air_i = merged["n_air_list"][k]
                utci_i  = utci_all[air_cursor: air_cursor + n_air_i]
                air_cursor += n_air_i

                gi, route = gnn_ins[i]
                try:
                    F[i] = self._objectives_from_utci(
                        designs[i], utci_i, gi["sensor_pts"], gi["usage_weights"], route)
                except Exception:
                    F[i] = bad

        return F, CV

    # ── [REMOVED_ZH:2] GNN [REMOVED_ZH:2] ────────────────────────────────────────

    def _build_payload(self, design: Design) -> Tuple[dict, list]:
        """Predict-style payload for one Design; returns (payload, route)."""
        # design.path is set when cfg.path_freeform evolved a route for this
        # individual (anchors fixed, intermediate points optimized); falls
        # back to the externally-fixed self.walkway_route otherwise.
        route = design.path if design.path is not None else self.walkway_route

        payload = {
            "site_boundary": self.site_pts,
            "buildings": [
                d
                for b in design.buildings
                for d in b.to_payload_dicts(self.cfg.floor_height, self.cfg.arcade_depth)
            ],
            "trees": [
                {"x": t.x, "y": t.y,
                 "radius": t.radius, "height": t.height}
                for t in design.trees
            ],
            "sensor_resolution": self.sensor_res,
            "path": route,
            "path_canopy": self.path_canopy,
            "path_canopy_width": self.path_canopy_width,
            "wind_speed_override": self.wind_speed_override,
            "wind_dir_override": self.wind_dir_override,
            "usage_zones": self.usage_zones,
        }
        return payload, route

    def _objectives_from_utci(self, design: Design, utci: np.ndarray,
                               sensor_pts: np.ndarray, usage_weights: np.ndarray,
                               route: list) -> np.ndarray:
        """(N_air, T) denormalised UTCI for one individual -> objective array
        (n_obj,): [mean_utci, *self.path_objectives(in order), -green_ratio]."""
        # usage-intensity-weighted mean (f1). usage_weights defaults to
        # all-1.0 when no usage_zones are set, so this is exactly the old
        # plain mean.mean() in that case — not a behaviour change unless
        # the user actually drew intensity zones.
        mean_utci = float(np.average(utci, weights=np.broadcast_to(
            usage_weights[:, None], utci.shape)))

        # [REMOVED_ZH:3]：[REMOVED_ZH:5] / [REMOVED_ZH:4]
        tree_canopy = sum(math.pi * t.radius**2 for t in design.trees)
        green_ratio = min(1.0, tree_canopy / (self._site_area + 1e-6))

        objs = [mean_utci]
        if self.path_objectives:
            path_vals = compute_path_metrics(utci, sensor_pts, route)
            objs.extend(path_vals[m] for m in self.path_objectives)
        objs.append(-green_ratio)
        return np.array(objs)

    def _run_gnn(self, design: Design) -> np.ndarray:
        """Single-individual path (kept for standalone/back-compat use —
        batch_evaluate no longer calls this, see its own docstring)."""
        payload, route = self._build_payload(design)

        gnn_inputs = self._builder.build(payload)
        if gnn_inputs is None or gnn_inputs["sensor_pts"].shape[0] < 5:
            raise ValueError("Too few sensor points")

        sensor_pts = gnn_inputs["sensor_pts"]
        obj_feat   = torch.from_numpy(gnn_inputs["obj_feat"]).to(self.device)
        air_feat   = torch.from_numpy(gnn_inputs["air_feat"]).to(self.device)
        static_edges = {
            k: torch.from_numpy(v).to(self.device)
            for k, v in gnn_inputs["static_edges"].items()
        }
        from geometry_converter import dynamic_edges_to_torch
        dynamic_edges = dynamic_edges_to_torch(gnn_inputs["dynamic_edges"], self.device)

        self.model.eval()
        with torch.no_grad():
            pred = self.model(
                obj_feat      = obj_feat,
                air_feat      = air_feat,
                dynamic_edges = dynamic_edges,
                static_edges  = static_edges,
                env_seq       = self.env_seq,
                time_seq      = self.time_seq,
            )  # (N_air, T)

        mu  = self.norm_stats["utci"]["mean"]
        std = self.norm_stats["utci"]["std"]
        utci = pred.cpu().numpy() * std + mu   # (N_air, T)

        return self._objectives_from_utci(
            design, utci, sensor_pts, gnn_inputs["usage_weights"], route)
