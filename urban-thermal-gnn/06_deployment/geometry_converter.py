"""
06_deployment/geometry_converter.py
════════════════════════════════════════════════════════════════
[REMOVED_ZH:1] Rhino/GH [REMOVED_ZH:2] JSON [REMOVED_ZH:3] GNN [REMOVED_ZH:4]

[REMOVED_ZH:2] JSON [REMOVED_ZH:2]（[REMOVED_ZH:2] GhPython）：
{
  "site_boundary": [[x,y], ...],         # [REMOVED_ZH:4]
  "buildings": [
    { "footprint": [[x,y],...],          # [REMOVED_ZH:4]（[REMOVED_ZH:6]）
      "height": 18.0,                    # [REMOVED_ZH:2] (m)
      "floor_count": 4 }
  ],
  "trees": [
    { "x":10,"y":20,"radius":3,"height":5 }
  ],
  "sensor_resolution": 2.0              # [REMOVED_ZH:4] (m)
}

[REMOVED_ZH:2]：
{
  "sensor_pts":   (N, 2) float32         # [REMOVED_ZH:5]
  "obj_feat":     (N_obj, 7) float32     # [REMOVED_ZH:6]
  "air_feat":     (N_air, T, 9) float32  # [REMOVED_ZH:6] (V2+/V4 dim_air=9; includes surface-temp feature)
  "static_edges": {"contiguity": (2,E),  # KNN air-air [REMOVED_ZH:1]（[REMOVED_ZH:1] N_obj offset）
                   "semantic":  (2,E2)}  # fully-connected obj-obj [REMOVED_ZH:1]
}

[REMOVED_ZH:2]compute（[REMOVED_ZH:3]，[REMOVED_ZH:2] EnergyPlus [REMOVED_ZH:2]）：
  SVF       : [REMOVED_ZH:10]
  in_shadow : [REMOVED_ZH:8]
  MRT       : radiation balance with directional building and tree shade (shared/mrt_physics.py)
  ta/rh/va  : [REMOVED_ZH:4] EPW [REMOVED_ZH:3] + [REMOVED_ZH:8]
"""
from __future__ import annotations
import sys, math
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parent / "02_graph_construction"))
sys.path.insert(0, str(_HERE.parent / "04_training"))

from shared import mrt_physics

try:
    import shapely
    from shapely.geometry import Polygon, Point, MultiPolygon
    from shapely.ops import unary_union
    from shapely.affinity import translate as _sh_translate
    from shapely import STRtree
    _SHAPELY = True
except ImportError:
    _SHAPELY = False

# v3 optional integrations
try:
    from sensing_integration.osm_loader import (
        compute_canyon_hw_ratios, canyon_wind_reduction,
    )
    _OSM_CANYON = True
except ImportError:
    _OSM_CANYON = False

try:
    from sensing_integration.canopy_loader import CanopyHeightLoader
    _CANOPY = True
except ImportError:
    _CANOPY = False


# ════════════════════════════════════════════════════════════════
# 1. [REMOVED_ZH:7]
# ════════════════════════════════════════════════════════════════

def generate_sensor_grid(site_pts: list,
                          buildings: list,
                          resolution: float = 2.0) -> np.ndarray:
    """
    [REMOVED_ZH:4]（[REMOVED_ZH:8]）[REMOVED_ZH:1] resolution [REMOVED_ZH:7]。

    Returns
    -------
    pts : (N, 2) float32
    """
    if _SHAPELY:
        return _grid_shapely(site_pts, buildings, resolution)
    else:
        return _grid_fallback(site_pts, buildings, resolution)


def _grid_shapely(site_pts, buildings, resolution):
    site_poly  = Polygon(site_pts)
    bldg_polys = []
    for b in buildings:
        try:
            poly = Polygon(b["footprint"])
            if poly.is_valid and poly.area > 0:
                bldg_polys.append(poly.buffer(0.1))  # slight inset avoid edge
        except Exception:
            pass

    occupied = unary_union(bldg_polys) if bldg_polys else None
    minx, miny, maxx, maxy = site_poly.bounds

    xs = np.arange(minx + resolution/2, maxx, resolution)
    ys = np.arange(miny + resolution/2, maxy, resolution)

    pts = []
    for x in xs:
        for y in ys:
            pt = Point(x, y)
            if site_poly.contains(pt):
                if occupied is None or not occupied.contains(pt):
                    pts.append([x, y])

    if len(pts) == 0:
        pts = [[minx + (maxx-minx)*0.5, miny + (maxy-miny)*0.5]]

    return np.array(pts, dtype=np.float32)


def _grid_fallback(site_pts, buildings, resolution):
    """Shapely [REMOVED_ZH:9]（[REMOVED_ZH:8]）"""
    pts_arr = np.array(site_pts)
    minx, miny = pts_arr.min(axis=0)
    maxx, maxy = pts_arr.max(axis=0)

    xs = np.arange(minx + resolution/2, maxx, resolution)
    ys = np.arange(miny + resolution/2, maxy, resolution)

    # [REMOVED_ZH:2] AABB
    bldg_aabb = []
    for b in buildings:
        fp = np.array(b["footprint"])
        bldg_aabb.append((fp[:,0].min(), fp[:,1].min(),
                          fp[:,0].max(), fp[:,1].max()))

    pts = []
    for x in xs:
        for y in ys:
            if not _point_in_polygon(x, y, site_pts):
                continue
            in_bldg = False
            for (bx0, by0, bx1, by1) in bldg_aabb:
                if bx0 <= x <= bx1 and by0 <= y <= by1:
                    in_bldg = True
                    break
            if not in_bldg:
                pts.append([x, y])

    return np.array(pts, dtype=np.float32) if pts else \
           np.array([[(minx+maxx)/2, (miny+maxy)/2]], dtype=np.float32)


def _point_in_polygon(x, y, poly):
    """Ray-casting point-in-polygon test"""
    n, inside = len(poly), False
    px, py = x, y
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > py) != (yj > py) and
                px < (xj-xi)*(py-yi)/(yj-yi+1e-12) + xi):
            inside = not inside
        j = i
    return inside


# ════════════════════════════════════════════════════════════════
# 2. [REMOVED_ZH:4]compute
# ════════════════════════════════════════════════════════════════

def compute_svf(sensor_pts: np.ndarray,
                buildings:  list,
                n_dirs:     int = 16) -> np.ndarray:
    """
    [REMOVED_ZH:8] (SVF)。

    [REMOVED_ZH:6]，[REMOVED_ZH:1] n_dirs [REMOVED_ZH:3]compute[REMOVED_ZH:7]，
    SVF = 1 - mean(sin(max_elevation_per_direction))

    Returns
    -------
    svf : (N,) float32, values in [0.05, 1.0]
    """
    N   = len(sensor_pts)
    svf = np.ones(N, dtype=np.float32)
    if not buildings:
        return svf

    angles = np.linspace(0, 2*np.pi, n_dirs, endpoint=False)  # (n_dirs,)
    pts = np.asarray(sensor_pts, dtype=np.float64)             # (N, 2)

    # Vectorized over sensor_pts + angles (was a per-point, per-angle Python
    # loop — O(N * n_dirs) Python-level ops per building; this is the same
    # arithmetic done as O(1) numpy calls per building instead). Kept the
    # per-building outer loop since building count is small and each
    # building's contribution is independent (subtraction is order-free).
    for b in buildings:
        h  = float(b.get("height", 10.0))
        fp = np.array(b["footprint"], dtype=float)
        c  = fp.mean(axis=0)
        r_bldg = np.sqrt(((fp - c)**2).sum(axis=1)).max() + 0.5

        dx = c[0] - pts[:, 0]
        dy = c[1] - pts[:, 1]
        dist = np.hypot(dx, dy)                                # (N,)
        close = dist < 0.5

        bldg_dir   = np.arctan2(dy, dx)                         # (N,)
        half_angle = np.arctan2(r_bldg, np.maximum(dist, 1e-9)) # (N,)
        max_el     = np.arctan2(h, np.maximum(dist - r_bldg, 0.5))  # (N,)

        diff = np.abs(((angles[None, :] - bldg_dir[:, None] + np.pi)
                        % (2*np.pi)) - np.pi)                    # (N, n_dirs)
        blocked = diff < half_angle[:, None]                     # (N, n_dirs)
        blocked_frac = (blocked * np.sin(max_el)[:, None]).sum(axis=1) / n_dirs  # (N,)

        far = ~close
        svf[far] -= blocked_frac[far].astype(np.float32)
        svf[close] = 0.1

    return np.clip(svf, 0.05, 1.0).astype(np.float32)


def compute_in_shadow(sensor_pts: np.ndarray,
                       buildings:  list,
                       sol_alt_deg: float,
                       sol_az_deg:  float) -> np.ndarray:
    """
    [REMOVED_ZH:2]Shadowcompute：[REMOVED_ZH:12]Shadow。

    Returns
    -------
    in_shadow : (N,) float32, 0.0 [REMOVED_ZH:1] 1.0
    """
    N         = len(sensor_pts)
    in_shadow = np.zeros(N, dtype=np.float32)

    if sol_alt_deg < 3.0 or not buildings:
        return in_shadow

    sol_alt = math.radians(sol_alt_deg)
    sol_az  = math.radians(sol_az_deg)

    # [REMOVED_ZH:5]（Shadow[REMOVED_ZH:4]）
    shade_dx = -math.cos(sol_alt) * math.sin(sol_az)
    shade_dy = -math.cos(sol_alt) * math.cos(sol_az)

    pts = np.asarray(sensor_pts, dtype=np.float64)  # (N, 2) — was a per-point
    # Python loop; vectorized here the same way as compute_svf.

    for b in buildings:
        h  = float(b.get("height", 10.0))
        fp = np.array(b["footprint"], dtype=float)
        c  = fp.mean(axis=0)
        r_bldg = np.sqrt(((fp - c)**2).sum(axis=1)).max()

        # Shadow[REMOVED_ZH:2]
        shadow_len = h / math.tan(sol_alt)

        vx = pts[:, 0] - c[0]
        vy = pts[:, 1] - c[1]
        proj = vx * shade_dx + vy * shade_dy               # (N,)
        valid = (proj > 0) & (proj <= shadow_len)
        lat = np.hypot(vx - proj*shade_dx, vy - proj*shade_dy)  # (N,)
        width = r_bldg * (1.0 - proj / (shadow_len + 1e-6)) + 0.5
        hit = valid & (lat < width)
        in_shadow[hit] = 1.0

    return in_shadow


def compute_nearest_building_height(sensor_pts: np.ndarray,
                                     buildings:  list) -> np.ndarray:
    """[REMOVED_ZH:12] (m)"""
    N   = len(sensor_pts)
    bh  = np.zeros(N, dtype=np.float32)
    if not buildings:
        return bh

    pts = np.asarray(sensor_pts, dtype=np.float64)                       # (N, 2)
    heights = np.array([float(b.get("height", 0)) for b in buildings])   # (M,)

    # (N, M) distance matrix -> nearest building per point. Was an O(N*M)
    # Python double loop; fine to materialize the full matrix since M
    # (building count) is small.
    # Distance to the wall, as in the training data (_static_fields in
    # 14_run_lbt_recipe_v5.py), not to the building centre.
    import shapely
    polys = np.array([shapely.Polygon(np.asarray(b["footprint"], dtype=float)[:, :2]) for b in buildings])
    d = shapely.distance(shapely.points(pts)[:, None], polys[None, :])
    nearest = np.argmin(d, axis=1)
    bh = heights[nearest].astype(np.float32)

    return bh


def compute_nearest_tree_height(sensor_pts:    np.ndarray,
                                 trees:          list,
                                 canopy_loader=None) -> np.ndarray:
    """
    Nearest tree height per sensor point (m).

    Parameters
    ----------
    canopy_loader : CanopyHeightLoader instance (v3).  When provided, samples
                   the raster at each sensor point and uses the raster value
                   where it exceeds the nearest-tree fallback.
    """
    N  = len(sensor_pts)
    th = np.zeros(N, dtype=np.float32)
    if not trees:
        # v3: even without explicit tree list, canopy raster may show canopy
        if canopy_loader is not None and getattr(canopy_loader, "available", False):
            pts_list = [(float(pt[0]), float(pt[1])) for pt in sensor_pts]
            th = canopy_loader.sample_local_points(pts_list)
        return th

    pts = np.asarray(sensor_pts, dtype=np.float64)  # (N, 2)
    tree_pos = np.array([
        [t.get("x", t.get("pos", (0, 0))[0]), t.get("y", t.get("pos", (0, 0))[1])]
        for t in trees
    ], dtype=np.float64)                             # (M, 2)
    tree_h = np.array([float(t.get("height", 0)) for t in trees])  # (M,)

    d = np.linalg.norm(pts[:, None, :] - tree_pos[None, :, :], axis=2)  # (N, M)
    nearest = np.argmin(d, axis=1)
    th = tree_h[nearest].astype(np.float32)

    # v3: blend with canopy raster (take max — raster reveals broader canopy)
    if canopy_loader is not None and getattr(canopy_loader, "available", False):
        pts_list   = [(float(pt[0]), float(pt[1])) for pt in sensor_pts]
        raster_h   = canopy_loader.sample_local_points(pts_list)
        th         = np.maximum(th, raster_h)

    return th


def compute_overhead_tree_height(sensor_pts: np.ndarray, trees: list,
                                 canopy_loader=None) -> np.ndarray:
    """Height of the tallest canopy directly above each point, 0 in the open (as in training)."""
    th = np.zeros(len(sensor_pts), dtype=np.float32)
    pts = np.asarray(sensor_pts, dtype=np.float64)
    for t in trees:
        x, y = (t["x"], t["y"]) if "x" in t else t["pos"][:2]
        h = float(t.get("height", 5.0)); r = float(t.get("radius", h * 0.4))
        th[(np.hypot(pts[:, 0] - x, pts[:, 1] - y) <= r) & (th < h)] = h
    if canopy_loader is not None and getattr(canopy_loader, "available", False):
        th = np.maximum(th, canopy_loader.sample_local_points([(float(a), float(b)) for a, b in pts]))
    return th


def compute_street_canyon_factor(sensor_pts: np.ndarray,
                                  roads:      list,
                                  buildings:  list,
                                  radius:     float = 30.0) -> np.ndarray:
    """
    Street canyon H/W ratio per sensor point (v3 feature dim 9).

    Uses road geometry and flanking building heights.
    Returns (N,) float32 clipped to [0, 5].
    Falls back to zeros if OSM canyon module is unavailable.
    """
    if _OSM_CANYON and roads:
        return compute_canyon_hw_ratios(sensor_pts, roads, buildings, radius)
    return np.zeros(len(sensor_pts), dtype=np.float32)


# ════════════════════════════════════════════════════════════════
# 2b. Dynamic-edge sources (shadow / veg_et / convective) — live port of
#     01_data_generation/scripts/16_build_dynamic_edge_cache_v5.py so the
#     deployed model gets the same relation types it was trained with,
#     computed on-the-fly from whatever geometry the user is editing
#     (training used a precomputed per-scenario cache; there is no cache
#     for a live-edited scene, so this reproduces the same geometry test).
# ════════════════════════════════════════════════════════════════

def shadow_src_for_hour(sensor_pts: np.ndarray, buildings: list,
                         sol_alt: float, sol_az: float) -> np.ndarray:
    """(N,) int64 building-local index (0..n_bldg-1) shadowing each sensor
    point at this hour, or -1. Ported from shadow_src_for_hour() in
    16_build_dynamic_edge_cache_v5.py, adapted to dict-footprint buildings."""
    n = len(sensor_pts)
    out = np.full(n, -1, dtype=np.int64)
    if not _SHAPELY or sol_alt <= 2.0 or not buildings:
        return out
    alt_r = math.radians(sol_alt)
    az_r  = math.radians(sol_az)
    polys, idxs = [], []
    for i, b in enumerate(buildings):
        h = float(b.get("height", 10.0))
        try:
            fp_poly = Polygon(b["footprint"])
            if not fp_poly.is_valid or fp_poly.area <= 0:
                continue
        except Exception:
            continue
        sl  = h / max(math.tan(alt_r), 1e-6)
        sdx = -math.sin(az_r) * sl
        sdy = -math.cos(az_r) * sl
        shadow = fp_poly.union(_sh_translate(fp_poly, sdx, sdy)).convex_hull
        if shadow.is_empty:
            continue
        polys.append(shadow)
        idxs.append(i)
    if not polys:
        return out
    idxs   = np.array(idxs)
    tree   = STRtree(polys)
    points = shapely.points(sensor_pts[:, 0], sensor_pts[:, 1])
    pt_idx, poly_idx = tree.query(points, predicate="within")
    if len(pt_idx) == 0:
        return out
    # a point may fall in multiple shadows; keep the lowest building index
    order = np.lexsort((idxs[poly_idx], pt_idx))
    pt_idx_sorted, poly_idx_sorted = pt_idx[order], poly_idx[order]
    _, first_pos = np.unique(pt_idx_sorted, return_index=True)
    out[pt_idx_sorted[first_pos]] = idxs[poly_idx_sorted[first_pos]]
    return out


def compute_covered_mask(sensor_pts: np.ndarray, buildings: list,
                          path: list | None, path_canopy: bool,
                          path_canopy_width: float) -> np.ndarray:
    """
    (N,) bool — sensor points under a permanent architectural cover: a
    ground-floor arcade/colonnade (building["arcade_depth"] > 0, a ring just
    outside the footprint) and/or a covered pedestrian canopy along `path`
    (path_canopy=True, a buffered strip of width path_canopy_width).

    This is a deliberate approximation, not a re-simulation: the model has
    no "roofed pedestrian zone" input, so we reuse the existing, already-
    trained in_shadow/SVF feature slots — a permanent roof is physically a
    permanent shadow + near-zero sky view, which is exactly what those
    features already encode for the sun-cast-shadow case. See _build_air_feat.
    """
    n = len(sensor_pts)
    out = np.zeros(n, dtype=bool)
    if not _SHAPELY:
        return out

    zones = []
    for b in buildings:
        depth = float(b.get("arcade_depth", 0.0))
        if depth <= 0:
            continue
        try:
            fp_poly = Polygon(b["footprint"])
            if not fp_poly.is_valid or fp_poly.area <= 0:
                continue
        except Exception:
            continue
        ring = fp_poly.buffer(depth).difference(fp_poly)
        if not ring.is_empty:
            zones.append(ring)

    if path_canopy and path and len(path) >= 2:
        try:
            from shapely.geometry import LineString
            strip = LineString(path).buffer(max(path_canopy_width, 0.1) / 2.0)
            if not strip.is_empty:
                zones.append(strip)
        except Exception:
            pass

    if not zones:
        return out

    covered = unary_union(zones)
    points = shapely.points(sensor_pts[:, 0], sensor_pts[:, 1])
    return shapely.contains(covered, points)


def compute_usage_weights(sensor_pts: np.ndarray, usage_zones: list) -> np.ndarray:
    """
    (N,) float32 — per-sensor pedestrian-usage-intensity weight, user-drawn
    zones (e.g. plaza/entrance vs. leftover open space). Default 1.0
    (neutral) outside every zone, so a scene with no zones drawn reduces to
    the plain uniform mean — this is a strict generalisation of mean_utci,
    not a separate code path. Weight can be >1 (busier than average) or <1
    (quieter, e.g. unused lawn); overlapping zones: last one in the list
    wins for a given point.
    """
    n = len(sensor_pts)
    out = np.ones(n, dtype=np.float32)
    if not usage_zones or not _SHAPELY:
        return out

    polys = []
    for z in usage_zones:
        try:
            w = float(z.get("weight", 1.0))
            poly = Polygon(z["polygon"])
            if poly.is_valid and poly.area > 0:
                polys.append((poly, w))
        except Exception:
            continue
    if not polys:
        return out

    points = shapely.points(sensor_pts[:, 0], sensor_pts[:, 1])
    for poly, w in polys:
        inside = shapely.contains(poly, points)
        out[inside] = w   # last zone in the list wins for overlaps (plain
                          # overwrite, not max — a <1 zone must be able to
                          # override the >=1 default)
    return out


def veg_src_static(sensor_pts: np.ndarray, trees: list) -> np.ndarray:
    """(N,) int64 tree-local index (0..n_tree-1) of the nearest enclosing
    canopy covering each sensor point, or -1. Time-invariant (canopy
    position doesn't move). Ported from veg_src_static() in
    16_build_dynamic_edge_cache_v5.py."""
    n = len(sensor_pts)
    out = np.full(n, -1, dtype=np.int64)
    if not trees:
        return out
    tpos = np.array([[float(t.get("x", 0.0)), float(t.get("y", 0.0))] for t in trees])
    trad = np.array([float(t.get("radius", t.get("height", 5.0) * 0.4)) for t in trees])
    d = np.linalg.norm(sensor_pts[:, None, :] - tpos[None, :, :], axis=2)  # (N, M)
    within = d <= trad[None, :]
    d_masked = np.where(within, d, np.inf)
    best = np.argmin(d_masked, axis=1)
    has_any = within.any(axis=1)
    out[has_any] = best[has_any]
    return out


def estimate_mrt(ta_vals: np.ndarray,
                  ghi:       float,
                  svf:       np.ndarray,
                  in_shadow: np.ndarray,
                  sol_alt_deg: float) -> np.ndarray:
    """
    Superseded by shared/mrt_physics.py; the tool no longer calls it. Kept because the
    archived comparison in 04_training/fair_test and 08_showcase was run with it.
    It has no tree shade and no long-wave term, and reads about 13 degC low.
    """
    sol_alt = math.radians(max(sol_alt_deg, 5.0))
    direct  = ghi * math.sin(sol_alt) * (1.0 - in_shadow)
    delta   = (direct + ghi * 0.15 * svf + ghi * 0.10 * (1 - svf)) / 100.0
    return (ta_vals + delta).astype(np.float32)


# ════════════════════════════════════════════════════════════════
# 3. GNN [REMOVED_ZH:5]
# ════════════════════════════════════════════════════════════════

class GNNInputBuilder:
    """
    [REMOVED_ZH:4]：
        builder = GNNInputBuilder(norm_stats, epw_data, dim_air=9)
        result  = builder.build(payload_dict)

    result keys:
        sensor_pts   : (N, 2)
        obj_feat     : (N_obj, 7)
        air_feat     : (N_air, T, dim_air)
        static_edges : {"contiguity": (2,E), "semantic": (2,E2)}
    """

    SIM_HOURS = list(range(8, 19))   # 8:00 – 18:00, T=11

    def __init__(self, norm_stats: dict, epw_data, dim_air: int = 9,
                 canopy_loader=None, osm_loader=None, feature_version: int = 5):
        # Must be the version the checkpoint was trained with: 6 = geometric shade flag
        # and own weather sequence, 5 = the older definitions (see dataset.py).
        self.feature_version = feature_version
        self.norm_stats     = norm_stats
        self.epw_data       = epw_data
        self.dim_air        = dim_air
        self.canopy_loader  = canopy_loader   # v3: CanopyHeightLoader
        self.osm_loader     = osm_loader      # v3: OSMLoader

        # Pre-fetch OSM roads once for canyon computation (dim_air >= 10)
        self._osm_roads: list = []
        if osm_loader is not None and dim_air >= 10:
            try:
                self._osm_roads = osm_loader.get_road_segments_local()
            except Exception:
                pass

    def _build_clim_map(self, month: int,
                         wind_speed_override: float | None = None,
                         wind_dir_override: float | None = None) -> dict:
        # Design-day weather of the training simulations (CWB means + EPW sun), not the
        # hottest EPW day, whose 7-9 m/s wind lies far outside the training range.
        from shared import apply_wind_override, load_design_day
        typical = load_design_day(month)
        typical = apply_wind_override(typical, wind_speed_override, wind_dir_override)
        return {h.hour: h for h in typical}

    def weather_sequence(self, month: int, wind_speed_override: float | None = None,
                         wind_dir_override: float | None = None):
        """(env_seq, time_seq) tensors for the model, matching the training of this feature version."""
        import torch
        if self.feature_version < 6:
            from train import build_env_time_seq
            return build_env_time_seq(self.epw_data, self.SIM_HOURS, month=month,
                                      wind_speed_override=wind_speed_override, wind_dir_override=wind_dir_override)
        from shared import weather_sequence
        day = self._build_clim_map(month, wind_speed_override, wind_dir_override)
        col = lambda k: [getattr(day[h], k) for h in self.SIM_HOURS]
        env, clock = weather_sequence(month, self.SIM_HOURS, col("ta"), col("rh"), col("wind_speed"), col("wind_dir"),
                                      col("ghi"), self.epw_data.latitude, self.epw_data.longitude, self.epw_data.timezone)
        return torch.from_numpy(env), torch.from_numpy(clock)

    def _sun(self, clim) -> tuple:
        """(altitude, azimuth) at the middle of the weather hour, as in the simulations.
        solar_position() takes the end of the hour, hence the + 1."""
        from shared import solar_position
        return solar_position(self.epw_data.latitude, self.epw_data.longitude,
                              self.epw_data.timezone, clim.month, clim.day or 15, clim.hour + 1)

    def build(self, payload: dict) -> dict | None:
        site_pts       = payload["site_boundary"]
        buildings      = payload.get("buildings", [])
        trees          = payload.get("trees", [])
        resolution     = float(payload.get("sensor_resolution", 2.0))
        month          = int(payload.get("month", 7))
        # "what-if" wind exploration knob — see shared.apply_wind_override;
        # None (default) keeps the real EPW/CWB typical-day wind.
        wind_speed_override = payload.get("wind_speed_override")
        wind_dir_override    = payload.get("wind_dir_override")
        # Local var, NOT instance state (self._clim_map used to be mutated
        # here) — build() must be safe to call concurrently from multiple
        # threads on one shared GNNInputBuilder (see FitnessEvaluator's
        # thread-pool-parallel population evaluation), and mutating self
        # here would race across threads.
        clim_map = self._build_clim_map(month, wind_speed_override, wind_dir_override)
        # v3: prefer OSM-derived material zones; fall back to payload zones
        material_zones = payload.get("material_zones", None)
        if material_zones is None and self.osm_loader is not None:
            try:
                material_zones = self.osm_loader.get_material_zones()
            except Exception:
                pass

        # 1. [REMOVED_ZH:5]
        sensor_pts = generate_sensor_grid(site_pts, buildings, resolution)
        N_air = len(sensor_pts)
        T     = len(self.SIM_HOURS)

        if N_air < 3:
            return None

        # 2. [REMOVED_ZH:6] (N_obj, 7) — buildings THEN trees, matching the
        #    training object-node ordering (02_graph_construction/dataset.py
        #    _extract_object_features). Trees were previously missing here
        #    entirely, which made the "veg_et" relation structurally
        #    impossible to wire (no tree object node to be its edge source).
        obj_feat_bldg = self._build_obj_feat(buildings)
        n_bldg_rows   = obj_feat_bldg.shape[0] if buildings else 0
        tree_rows     = _tree_obj_rows(trees)
        obj_feat      = (np.concatenate([obj_feat_bldg, tree_rows], axis=0)
                          if tree_rows.shape[0] else obj_feat_bldg)
        N_obj         = obj_feat.shape[0]

        # 3. [REMOVED_ZH:6] (N_air, T, dim_air) — incl. arcade / path-canopy
        #    forced cover (see compute_covered_mask)
        covered_mask = compute_covered_mask(
            sensor_pts, buildings,
            payload.get("path"), bool(payload.get("path_canopy", False)),
            float(payload.get("path_canopy_width", 3.0)))
        air_feat = self._build_air_feat(sensor_pts, buildings, trees, T,
                                         material_zones=material_zones,
                                         covered_mask=covered_mask,
                                         clim_map=clim_map)

        # 4. Static Edges
        static_edges = self._build_static_edges(sensor_pts, N_obj, N_air, N_obj)

        # 5. Dynamic Edges (shadow / veg_et / convective, per hour) — see
        #    module docstring 2b. Previously stubbed to [{}]*T by callers
        #    (app.py, fitness.py), which silently dropped all three RGCN
        #    relation types every timestep (03_model/layers/rgcn_block.py
        #    skips any relation missing from the dict). Built live here so
        #    time-of-day shading/wind actually reaches the model.
        dynamic_edges = self._build_dynamic_edges(
            sensor_pts, buildings, trees, n_bldg_rows, N_obj, T, clim_map)

        # 6. Usage-intensity weights (user-drawn zones) — see
        #    compute_usage_weights; defaults to all-1.0 (uniform mean) when
        #    no zones are drawn, so this is a strict generalisation of the
        #    plain mean_utci, not a separate code path.
        usage_weights = compute_usage_weights(sensor_pts, payload.get("usage_zones", []))

        return {
            "sensor_pts":    sensor_pts,
            "obj_feat":      obj_feat,
            "air_feat":      air_feat,
            "static_edges":  static_edges,
            "dynamic_edges": dynamic_edges,
            "usage_weights": usage_weights,
        }

    # ── [REMOVED_ZH:4] ──────────────────────────────────────────────

    def _build_obj_feat(self, buildings: list) -> np.ndarray:
        """
        (N_bldg, 7). Centroid (cols 3-4) is raw cx/80, cy/80 — matches
        02_graph_construction/dataset.py _extract_object_features exactly
        (was previously site-relative here, a normalization mismatch vs.
        what the model was trained on).
        """
        if not buildings:
            return np.zeros((1, 7), dtype=np.float32)

        rows = []
        for b in buildings:
            h      = float(b.get("height",      10.0))
            fl     = int(b.get("floor_count",    round(h / 4.5)))
            fp     = np.array(b["footprint"])
            area   = abs(_shoelace(fp))
            cx, cy = fp.mean(axis=0)
            gfa    = area * fl
            # is_L_shape：[REMOVED_ZH:3] > 4 → [REMOVED_ZH:3]
            is_L   = 1.0 if len(fp) > 4 else 0.0

            rows.append([
                h        / 50.0,    # 0: height
                fl       / 12.0,    # 1: floors
                area     / 2000.0,  # 2: footprint area
                cx       / 80.0,    # 3: centroid_x
                cy       / 80.0,    # 4: centroid_y
                gfa      / 20000.0, # 5: GFA
                is_L,               # 6: is_L_shape
            ])

        return np.array(rows, dtype=np.float32)

    # ── [REMOVED_ZH:6] ─────────────────────────────────────────

    def _build_air_feat(self, sensor_pts, buildings, trees, T,
                         material_zones=None, covered_mask=None, clim_map=None) -> np.ndarray:
        N  = len(sensor_pts)
        ns = self.norm_stats
        dim = self.dim_air
        if covered_mask is None:
            covered_mask = np.zeros(N, dtype=bool)

        # Sky / canopy / wall shares of the upper hemisphere, ray-cast per point.
        views = mrt_physics.view_factors(sensor_pts, buildings, trees)
        # arcade / path-canopy: a solid roof hides the sky (see compute_covered_mask)
        sky, canopy, wall = views
        roof_sky    = np.where(covered_mask, np.minimum(sky, 0.15), sky)
        roof_canopy = np.where(covered_mask, 0.0, canopy)
        views = (roof_sky, roof_canopy, 1.0 - roof_sky - roof_canopy)
        svf = roof_sky.astype(np.float32)
        bh  = compute_nearest_building_height(sensor_pts, buildings)
        # As in the training data: the height of the canopy directly overhead, else 0
        th  = compute_overhead_tree_height(sensor_pts, trees,
                                           canopy_loader=self.canopy_loader)
        bh_n = (bh / 50.0).astype(np.float32)
        th_n = (th / 12.0).astype(np.float32)

        # v3: street canyon H/W ratio (used if dim_air >= 10)
        canyon_hw = np.zeros(len(sensor_pts), dtype=np.float32)
        if dim >= 10:
            canyon_hw = compute_street_canyon_factor(
                sensor_pts, self._osm_roads, buildings
            )
        # Canyon wind reduction factor (applied to va below)
        canyon_wind_factor = np.ones(len(sensor_pts), dtype=np.float32)
        if _OSM_CANYON and dim >= 10 and self._osm_roads:
            canyon_wind_factor = canyon_wind_reduction(canyon_hw)

        # Resolve per-sensor material types from zones (for dim_air >= 9)
        sensor_materials = None
        if dim >= 9 and material_zones:
            try:
                from shared.surface_materials import assign_materials_to_sensors
                sensor_materials = assign_materials_to_sensors(
                    sensor_pts.tolist(), material_zones)
            except Exception:
                pass

        feat = np.zeros((N, T, dim), dtype=np.float32)

        for t_idx, hr in enumerate(self.SIM_HOURS):
            clim = clim_map.get(hr)
            if clim is None:
                continue

            sol_alt, sol_az = self._sun(clim)

            ta  = np.full(N, clim.ta,         dtype=np.float32)
            rh  = np.full(N, clim.rh,         dtype=np.float32)
            ghi = float(clim.ghi)

            # The training simulations use one wind speed for the whole site
            # (canyon_wind_factor is 1 unless dim_air >= 10).
            va = (clim.wind_speed * canyon_wind_factor).astype(np.float32)

            # Physical MRT: directional building + tree shade, see shared/mrt_physics.py
            clear, through = mrt_physics.sun_exposure(
                sensor_pts, buildings, trees, sol_alt, sol_az)
            clear = clear & ~covered_mask
            mrt, mrt_sw = mrt_physics.mrt(
                ta, rh, float(clim.dni), float(clim.dhi), sol_alt, views, clear, through,
                horizontal_ir=float(clim.horizontal_ir))
            mrt = mrt.astype(np.float32)
            # Same definition as the training data. Version 6: a building or canopy blocks the sun.
            # Version 5 (14_run_lbt_recipe_v5.py): short wave adds less than 3 degC to MRT, which
            # diffuse light alone exceeds by day, so that flag was almost always 0 before 18:00.
            in_shadow = (mrt_physics.beam_blocked(clear, through) if self.feature_version >= 6
                         else (mrt_sw < 3.0).astype(np.float32))

            # [REMOVED_ZH:3]
            ta_n  = _norm(ta,  ns, "ta")
            mrt_n = _norm(mrt, ns, "mrt")
            va_n  = _norm(va,  ns, "va")
            rh_n  = _norm(rh,  ns, "rh")

            feat[:, t_idx, 0] = ta_n
            feat[:, t_idx, 1] = mrt_n
            feat[:, t_idx, 2] = va_n
            feat[:, t_idx, 3] = rh_n
            feat[:, t_idx, 4] = svf           # not normalized, [0,1]
            feat[:, t_idx, 5] = in_shadow     # 0/1
            feat[:, t_idx, 6] = bh_n
            feat[:, t_idx, 7] = th_n

            # ── V2: surface temperature (9th feature, index 8) ────
            if dim >= 9:
                rh_frac = clim.rh / 100.0  # EPW stores 0-100

                try:
                    from shared.surface_materials import compute_surface_temp_scalar_batch

                    if sensor_materials:
                        # Per-sensor material: group by material, compute batch
                        ts_raw = np.zeros(N, dtype=np.float32)
                        # Collect unique materials
                        mat_groups: dict = {}
                        for i, pt in enumerate(sensor_pts):
                            mat = sensor_materials.get(
                                (float(pt[0]), float(pt[1])), "concrete")
                            mat_groups.setdefault(mat, []).append(i)

                        for mat_name, indices in mat_groups.items():
                            idx = np.array(indices)
                            ts_raw[idx] = compute_surface_temp_scalar_batch(
                                mat_name, ta[idx], ghi, va[idx], rh_frac)
                    else:
                        # Default: all concrete
                        ts_raw = compute_surface_temp_scalar_batch(
                            "concrete", ta, ghi, va, rh_frac)

                except ImportError:
                    # Graceful fallback: surface temp ≈ air temp + solar offset
                    ts_raw = ta + ghi * (1.0 - 0.35) / (5.7 + 3.8 * va + 5.0)

                # Normalize using ts stats or fallback
                ts_stats = ns.get("ts", {"mean": ns["ta"]["mean"] + 5.0,
                                          "std": ns["ta"]["std"] * 1.2})
                ts_n = ((ts_raw - ts_stats["mean"]) /
                        (ts_stats["std"] + 1e-8)).astype(np.float32)
                feat[:, t_idx, 8] = ts_n

            # ── V3: street canyon H/W ratio (10th feature, index 9) ─
            if dim >= 10:
                # Normalise: divide by 3 so typical canyon (H/W=1) → 0.33
                feat[:, t_idx, 9] = (canyon_hw / 3.0).astype(np.float32)

        return feat

    # ── Static Edges ───────────────────────────────────────────────

    def _build_static_edges(self, sensor_pts: np.ndarray,
                              N_obj: int, N_air: int,
                              n_obj: int) -> dict:
        edges = {}

        # Contiguity (KNN air-air)，[REMOVED_ZH:1] N_obj [REMOVED_ZH:2]
        knn_ei = _knn_edges(sensor_pts, k=8) + N_obj
        edges["contiguity"] = knn_ei.astype(np.int64)

        # Semantic (fully-connected obj-obj)
        if N_obj >= 2:
            src, dst = [], []
            for i in range(N_obj):
                for j in range(N_obj):
                    if i != j:
                        src.append(i); dst.append(j)
            edges["semantic"] = np.array([src, dst], dtype=np.int64)

        return edges

    # ── Dynamic Edges (shadow / veg_et / convective) ─────────────────

    def _build_dynamic_edges(self, sensor_pts: np.ndarray,
                              buildings: list, trees: list,
                              n_bldg_rows: int, N_obj: int, T: int,
                              clim_map: dict) -> list:
        """
        list[T] of {rel: (src, dst, None)} int64 numpy arrays, matching the
        format UrbanGraph._merge_edges (03_model/urbangraph.py) expects.

        Object-node index space is [0, N_obj): buildings occupy
        [0, n_bldg_rows), trees occupy [n_bldg_rows, N_obj) — see
        _tree_obj_rows/build(). Air-node index space is [N_obj, N_obj+N_air),
        so every air-side endpoint is offset by +N_obj.
        """
        if not _SHAPELY:
            return [{}] * T

        knn_raw = _knn_edges(sensor_pts, k=8)          # (2, E) local air idx, no offset
        veg_src = veg_src_static(sensor_pts, trees)     # (N,) time-invariant

        out = []
        for hr in self.SIM_HOURS[:T]:
            edges_t: dict = {}
            clim = clim_map.get(hr)
            if clim is None:
                out.append(edges_t)
                continue

            sol_alt, sol_az = self._sun(clim)

            # shadow: building object -> shadowed air node
            shadow_src = shadow_src_for_hour(sensor_pts, buildings, sol_alt, sol_az)
            mask = shadow_src >= 0
            if mask.any():
                air_idx  = np.where(mask)[0]
                bldg_idx = shadow_src[mask]
                edges_t["shadow"] = (bldg_idx, air_idx + N_obj, None)

            # veg_et: tree object -> air node within canopy radius
            mask = veg_src >= 0
            if mask.any():
                air_idx  = np.where(mask)[0]
                tree_idx = veg_src[mask] + n_bldg_rows
                edges_t["veg_et"] = (tree_idx, air_idx + N_obj, None)

            # convective: KNN air-air neighbours filtered by wind direction
            # (dst is downwind of src), same test as dataset.py training path
            if knn_raw.shape[1] > 0:
                wd = math.radians(float(clim.wind_dir))
                # wind_dir is where the wind comes FROM (CWB/EPW), so air moves the opposite way
                downwind = -np.array([math.sin(wd), math.cos(wd)])
                src_local, dst_local = knn_raw[0], knn_raw[1]
                vec  = sensor_pts[dst_local] - sensor_pts[src_local]
                keep = (vec @ downwind) > 0
                if keep.any():
                    edges_t["convective"] = (
                        src_local[keep].astype(np.int64) + N_obj,
                        dst_local[keep].astype(np.int64) + N_obj,
                        None,
                    )

            out.append(edges_t)

        return out


def dynamic_edges_to_torch(dynamic_edges_raw: list, device) -> list:
    """Convert GNNInputBuilder.build()'s ``dynamic_edges`` (list[T] of
    {rel: (src_np, dst_np, None)}) to the torch-tensor form UrbanGraph.forward
    expects. Shared by app.py's predict path and fitness.py's GA evaluator so
    both attach the same shadow/veg_et/convective relations at inference."""
    import torch
    return [
        {rel: (torch.from_numpy(src).to(device), torch.from_numpy(dst).to(device), None)
         for rel, (src, dst, _attr) in edges_t.items()}
        for edges_t in dynamic_edges_raw
    ]


def _tree_obj_rows(trees: list) -> np.ndarray:
    """
    Tree rows for the shared (N_obj, 7) object-feature schema, matching
    02_graph_construction/dataset.py _extract_object_features's tree
    encoding exactly (raw cx/80, cy/80 — NOT site-relative; floors/gfa/
    is_L are the building-only "not applicable" 0 fields for trees).
    """
    if not trees:
        return np.zeros((0, 7), dtype=np.float32)
    rows = []
    for t in trees:
        h  = float(t.get("height", 5.0))
        r  = float(t.get("radius", h * 0.4))
        cx = float(t.get("x", 0.0))
        cy = float(t.get("y", 0.0))
        rows.append([
            h / 50.0,                    # 0: height (tree height)
            0.0,                         # 1: floors (n/a)
            (math.pi * r * r) / 2000.0,  # 2: footprint area (canopy)
            cx / 80.0,                   # 3: centroid_x
            cy / 80.0,                   # 4: centroid_y
            0.0,                         # 5: GFA (n/a)
            0.0,                         # 6: is_L_shape (n/a)
        ])
    return np.array(rows, dtype=np.float32)


# ════════════════════════════════════════════════════════════════
# [REMOVED_ZH:4]
# ════════════════════════════════════════════════════════════════

def _norm(arr: np.ndarray, ns: dict, key: str) -> np.ndarray:
    mu  = ns[key]["mean"]
    std = ns[key]["std"]
    return ((arr - mu) / (std + 1e-8)).astype(np.float32)


def _shoelace(pts: np.ndarray) -> float:
    xs, ys = pts[:, 0], pts[:, 1]
    return 0.5 * (np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1)))


def _knn_edges(pts: np.ndarray, k: int = 8) -> np.ndarray:
    """Build KNN [REMOVED_ZH:3] (2, E)，0-indexed"""
    try:
        from scipy.spatial import cKDTree
        k_eff  = min(k, len(pts) - 1)
        tree   = cKDTree(pts)
        _, idx = tree.query(pts, k=k_eff + 1)
        src, dst = [], []
        for i, nbrs in enumerate(idx):
            for j in nbrs[1:]:
                src.append(i); dst.append(int(j))
        return np.array([src, dst], dtype=np.int64)
    except ImportError:
        # [REMOVED_ZH:3] fallback
        N  = len(pts)
        kk = min(k, N - 1)
        src, dst = [], []
        for i in range(N):
            dists = np.linalg.norm(pts - pts[i], axis=1)
            dists[i] = np.inf
            nbrs = np.argsort(dists)[:kk]
            for j in nbrs:
                src.append(i); dst.append(int(j))
        return np.array([src, dst], dtype=np.int64)
