"""
07_optimization/chromosome.py
════════════════════════════════════════════════════════════════
[REMOVED_ZH:5]：[REMOVED_ZH:2] / [REMOVED_ZH:2] [REMOVED_ZH:2] + [REMOVED_ZH:2] [REMOVED_ZH:2]

[REMOVED_ZH:3] = flat float array，[REMOVED_ZH:7] [0, 1]
  rect mode (default):
  [b0_cx, b0_cy, b0_w, b0_d, b0_rot, b0_floors,   ← building 0
   b1_cx, …                                         ← building 1
   t0_x,  t0_y, t0_r, t0_h,                        ← tree 0
   t1_x,  …                                         ← tree 1 ]

  freeform mode (cfg.freeform=True): each building is
  [cx, cy, floors, r_0, r_1, ..., r_{n_shape_verts-1}] instead of the
  6 rect genes — a star-shaped polygon (radius per evenly-spaced angle),
  same fixed-length-genome property as rect mode so SBX/mutation need no
  changes. See BuildingGene.footprint_polygon().

[REMOVED_ZH:4]：
  SBX crossover (Deb & Agrawal 1995)
  Polynomial mutation (Deb 1996)
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import List, Tuple
import numpy as np

GENES_PER_BUILDING_RECT = 6   # cx, cy, w, d, rot, floors
GENES_PER_TREE          = 4   # x, y, radius, height
GENES_PER_TOWER         = 2   # tower_scale, tower_extra_floors — appended
                               # to a building's genes when cfg.tower_enabled
# Back-compat alias (some callers/tests may still reference the old name)
GENES_PER_BUILDING = GENES_PER_BUILDING_RECT


def _poly_area(pts: np.ndarray) -> float:
    """Shoelace polygon area. Local copy (constraints.py has its own) to
    avoid a circular import — constraints.py already imports from here."""
    n = len(pts)
    xs, ys = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1)))


# ── [REMOVED_ZH:8] ──────────────────────────────────────────

@dataclass
class BuildingGene:
    cx:     float          # footprint centroid x (m, [REMOVED_ZH:5])
    cy:     float
    w:      float = 0.0    # footprint width  (m) — rect mode only
    d:      float = 0.0    # footprint depth  (m) — rect mode only
    rot:    float = 0.0    # rotation angle   (degrees, 0–180) — rect mode only
    floors: int   = 1      # number of floors
    # Free-form mode: radial distance (m) from (cx,cy) at N evenly-spaced
    # angles, i.e. a star-shaped polygon r(theta) sampled at N points. None
    # -> rectangle mode (w/d/rot). Always yields a simple (non-self-
    # intersecting) polygon since r(theta) is a single-valued function of
    # angle, which is what makes it safe to evolve with SBX/mutation
    # (arbitrary vertex-list genomes could self-intersect after crossover).
    radii:  List[float] | None = None
    # Podium+tower massing (力體造型, no-retrain approximation — see
    # tower_footprint_polygon()'s docstring for the physical model and its
    # limits). None -> plain single-volume building (identical to before
    # this field existed). When set: a second, smaller volume ("tower") is
    # stacked on the same centroid, scaled to `tower_scale` x this
    # building's own footprint, reaching `tower_extra_floors` floors above
    # this building's own floor count.
    tower_scale:        float | None = None   # in (0, 1); None = no tower
    tower_extra_floors: int = 0

    @property
    def height(self, floor_h: float = 4.5) -> float:
        return self.floors * floor_h

    def footprint_polygon(self) -> np.ndarray:
        """(N, 2) — rectangle (4 corners) or free-form star polygon."""
        if self.radii is not None:
            n = len(self.radii)
            angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
            r = np.asarray(self.radii, dtype=float)
            return np.stack([
                self.cx + r * np.cos(angles),
                self.cy + r * np.sin(angles),
            ], axis=1)

        hw, hd = self.w / 2, self.d / 2
        corners = np.array([[-hw, -hd], [hw, -hd],
                             [hw,  hd], [-hw,  hd]], dtype=float)
        theta = math.radians(self.rot)
        c, s = math.cos(theta), math.sin(theta)
        R = np.array([[c, -s], [s, c]])
        return (corners @ R.T) + np.array([self.cx, self.cy])

    def tower_footprint_polygon(self) -> np.ndarray:
        """Tower footprint: this building's own footprint_polygon() scaled
        by tower_scale about the SAME centroid (cx, cy). Scaling any
        polygon's vertices toward its own centroid by a factor in (0,1)
        can't move a point outside the original polygon (true for convex
        rectangles and for the star-shaped radius-per-angle free-form
        polygons alike, since each vertex just moves along its own radius
        toward the center) — so the tower is always fully contained in the
        podium footprint by construction, with no separate collision check
        needed against C3/C4/C5/C6 (all podium-footprint-based already)."""
        poly = self.footprint_polygon()
        c = np.array([self.cx, self.cy])
        return c + (poly - c) * self.tower_scale

    def gfa(self) -> float:
        """Total gross floor area: podium footprint x its own floors, plus
        (when a tower is set) tower footprint x tower_extra_floors — the
        extra floors sit above the podium, so only their own (smaller)
        footprint counts toward that portion, not the podium's. Used by
        ConstraintChecker.c1_far so a tower can't hide buildable area from
        the FAR cap."""
        total = _poly_area(self.footprint_polygon()) * self.floors
        if self.tower_scale is not None:
            total += _poly_area(self.tower_footprint_polygon()) * self.tower_extra_floors
        return total

    def to_payload_dicts(self, floor_height: float, arcade_depth: float) -> List[dict]:
        """[{footprint, height, floor_count, arcade_depth}, ...] — one dict
        for the podium, plus one more for the tower when set. This is the
        shape GNNInputBuilder.build() expects (06_deployment/geometry_
        converter.py): the tower is sent as an ordinary second building
        object at the SAME (cx,cy), extending from the ground to its own
        (taller) total height — i.e. it geometrically overlaps the podium's
        volume from 0..podium_height rather than starting at podium_height.
        This is a deliberate simplification (no z-offset/base-elevation
        field exists in the schema, and compute_svf/compute_in_shadow both
        assume every building is a ground-based prismatic volume — adding a
        true elevated volume would need retraining, see the item-5
        feasibility note this implements). The overlap only affects the
        shading estimate's precision directly under/adjacent to the podium
        footprint (SVF blocking is additive per building, so a sensor very
        close to both volumes can be shaded slightly more than physically
        exact); it does not affect FAR/BCR accounting, which is handled
        separately by gfa() using only the true incremental floor areas."""
        base = {
            "footprint":   self.footprint_polygon().tolist(),
            "height":      self.floors * floor_height,
            "floor_count": self.floors,
            "arcade_depth": arcade_depth,
        }
        if self.tower_scale is None:
            return [base]
        tower_floors = self.floors + self.tower_extra_floors
        tower = {
            "footprint":   self.tower_footprint_polygon().tolist(),
            "height":      tower_floors * floor_height,
            "floor_count": tower_floors,
            "arcade_depth": 0.0,  # tower has no ground-floor eave of its own
        }
        return [base, tower]

    def to_gene_dicts(self) -> List[dict]:
        """[{cx,cy,w,d,rot,floors[,radii]}, ...] — external/JSON shape (same
        as Design.to_dict()'s per-building dict), one for the podium plus
        one more for the tower when set. Emitting the tower as a second,
        ordinary building-shaped dict (rather than a nested field) means
        the frontend's existing Pareto-apply path — which only knows
        {cx,cy,w,d,rot,floors,radii?} — needs no changes to render or let
        the user re-edit a podium+tower design as two independent boxes."""
        base = {"cx": self.cx, "cy": self.cy, "w": self.w, "d": self.d,
                "rot": self.rot, "floors": self.floors,
                **({"radii": self.radii} if self.radii is not None else {})}
        if self.tower_scale is None:
            return [base]
        tower_floors = self.floors + self.tower_extra_floors
        if self.radii is not None:
            tower = {"cx": self.cx, "cy": self.cy, "w": 0.0, "d": 0.0, "rot": 0.0,
                     "floors": tower_floors,
                     "radii": [r * self.tower_scale for r in self.radii]}
        else:
            tower = {"cx": self.cx, "cy": self.cy,
                     "w": self.w * self.tower_scale, "d": self.d * self.tower_scale,
                     "rot": self.rot, "floors": tower_floors}
        return [base, tower]


@dataclass
class TreeGene:
    x:      float
    y:      float
    radius: float
    height: float


@dataclass
class Design:
    buildings: List[BuildingGene] = field(default_factory=list)
    trees:     List[TreeGene]     = field(default_factory=list)
    # Optimized pedestrian route (only set when cfg.path_freeform=True) —
    # the user's original waypoints stay fixed as pass-through anchors;
    # this is the full route including those anchors + evolved intermediate
    # points. None when the route isn't part of the genome (fixed route).
    path: List[Tuple[float, float]] | None = None

    def to_dict(self) -> dict:
        return {
            "buildings": [d for b in self.buildings for d in b.to_gene_dicts()],
            "trees": [
                {"x": t.x, "y": t.y, "radius": t.radius, "height": t.height}
                for t in self.trees
            ],
            **({"path": [list(p) for p in self.path]} if self.path is not None else {}),
        }

    @staticmethod
    def from_dict(d: dict) -> "Design":
        bldgs = [BuildingGene(**b) for b in d.get("buildings", [])]
        trees = [TreeGene(**t)     for t in d.get("trees", [])]
        for b in bldgs:
            b.floors = int(round(b.floors))
        path = [tuple(p) for p in d["path"]] if d.get("path") is not None else None
        return Design(buildings=bldgs, trees=trees, path=path)


# ── [REMOVED_ZH:6] ──────────────────────────────────────────────

@dataclass
class ChromosomeConfig:
    """
    [REMOVED_ZH:8]。[REMOVED_ZH:1] Grasshopper [REMOVED_ZH:7]Build[REMOVED_ZH:1]
    [REMOVED_ZH:2] JSON [REMOVED_ZH:2] FastAPI [REMOVED_ZH:3]。
    """
    site_bbox:    Tuple[float, float, float, float] = (0.0, 0.0, 80.0, 80.0)
    n_buildings:  int   = 2
    n_trees:      int   = 4
    floor_range:  Tuple[int, int]     = (2, 8)
    bldg_w_range: Tuple[float, float] = (8.0, 30.0)
    bldg_d_range: Tuple[float, float] = (8.0, 30.0)
    tree_r_range: Tuple[float, float] = (1.5, 5.0)
    tree_h_range: Tuple[float, float] = (3.0, 10.0)
    floor_height: float = 4.5         # m/floor
    arcade_depth: float = 0.0         # m; >0 = uniform ground-floor arcade
                                       # applied to every optimized building
    freeform:       bool = False      # True -> star-polygon buildings instead
                                       # of rect(w,d,rot); see BuildingGene
    n_shape_verts:  int = 8           # free-form only: radii sampled per bldg
    shape_r_range:  Tuple[float, float] = (3.0, 15.0)  # free-form radius range (m)

    # Pedestrian path free-form optimization. The user's drawn waypoints
    # (path_anchors) are fixed pass-through points — decode() only evolves
    # n_path_verts intermediate points PER SEGMENT, each a perpendicular
    # offset from that segment's straight baseline (bounded by
    # path_offset_range). This guarantees the optimized route still starts/
    # ends/passes through every anchor in order and can't produce a wild
    # self-crossing genome the way free (x,y) control points could.
    path_freeform:        bool = False
    path_anchors:         Tuple[Tuple[float, float], ...] = ()
    n_path_verts:         int = 3
    path_offset_range:    Tuple[float, float] = (-8.0, 8.0)   # m, perpendicular to segment
    path_avoid_buildings: bool = False   # optional C7 collision constraint

    # Podium+tower massing (力體造型) — see BuildingGene.tower_footprint_
    # polygon()/gfa()/to_payload_dicts() for the decode-time geometry and
    # the FAR-accounting fix. Off by default: identical genome layout/
    # behaviour to every run before this feature existed.
    tower_enabled:          bool = False
    tower_scale_range:      Tuple[float, float] = (0.35, 0.7)
    tower_extra_floor_range: Tuple[int, int]    = (2, 10)

    @property
    def genes_per_building(self) -> int:
        # freeform: cx, cy, [floors], radius_0..radius_{n-1}
        base = (3 + self.n_shape_verts) if self.freeform else GENES_PER_BUILDING_RECT
        return base + (GENES_PER_TOWER if self.tower_enabled else 0)

    @property
    def genes_per_path(self) -> int:
        if not self.path_freeform or len(self.path_anchors) < 2:
            return 0
        return (len(self.path_anchors) - 1) * self.n_path_verts

    @property
    def n_genes(self) -> int:
        return (self.n_buildings * self.genes_per_building
                + self.n_trees   * GENES_PER_TREE
                + self.genes_per_path)

    @property
    def site_w(self) -> float:
        return self.site_bbox[2] - self.site_bbox[0]

    @property
    def site_h(self) -> float:
        return self.site_bbox[3] - self.site_bbox[1]

    def to_dict(self) -> dict:
        return {
            "site_bbox":    list(self.site_bbox),
            "n_buildings":  self.n_buildings,
            "n_trees":      self.n_trees,
            "floor_range":  list(self.floor_range),
            "bldg_w_range": list(self.bldg_w_range),
            "bldg_d_range": list(self.bldg_d_range),
            "tree_r_range": list(self.tree_r_range),
            "tree_h_range": list(self.tree_h_range),
            "floor_height": self.floor_height,
            "arcade_depth": self.arcade_depth,
            "freeform":      self.freeform,
            "n_shape_verts": self.n_shape_verts,
            "shape_r_range": list(self.shape_r_range),
            "path_freeform":        self.path_freeform,
            "path_anchors":         [list(p) for p in self.path_anchors],
            "n_path_verts":         self.n_path_verts,
            "path_offset_range":    list(self.path_offset_range),
            "path_avoid_buildings": self.path_avoid_buildings,
            "tower_enabled":           self.tower_enabled,
            "tower_scale_range":       list(self.tower_scale_range),
            "tower_extra_floor_range": list(self.tower_extra_floor_range),
        }

    @staticmethod
    def from_dict(d: dict) -> "ChromosomeConfig":
        return ChromosomeConfig(
            site_bbox    = tuple(d["site_bbox"]),
            n_buildings  = d["n_buildings"],
            n_trees      = d["n_trees"],
            floor_range  = tuple(d["floor_range"]),
            bldg_w_range = tuple(d["bldg_w_range"]),
            bldg_d_range = tuple(d["bldg_d_range"]),
            tree_r_range = tuple(d["tree_r_range"]),
            tree_h_range = tuple(d["tree_h_range"]),
            floor_height = d.get("floor_height", 4.5),
            arcade_depth = d.get("arcade_depth", 0.0),
            freeform      = d.get("freeform", False),
            n_shape_verts = d.get("n_shape_verts", 8),
            shape_r_range = tuple(d.get("shape_r_range", (3.0, 15.0))),
            path_freeform        = d.get("path_freeform", False),
            path_anchors         = tuple(tuple(p) for p in d.get("path_anchors", [])),
            n_path_verts         = d.get("n_path_verts", 3),
            path_offset_range    = tuple(d.get("path_offset_range", (-8.0, 8.0))),
            path_avoid_buildings = d.get("path_avoid_buildings", False),
            tower_enabled           = d.get("tower_enabled", False),
            tower_scale_range       = tuple(d.get("tower_scale_range", (0.35, 0.7))),
            tower_extra_floor_range = tuple(d.get("tower_extra_floor_range", (2, 10))),
        )


# ── [REMOVED_ZH:2] / [REMOVED_ZH:2] ───────────────────────────────────────────────

def decode(genes: np.ndarray, cfg: ChromosomeConfig) -> Design:
    """[0,1]^n → Design"""
    genes = np.clip(genes, 0.0, 1.0)
    xmin, ymin = cfg.site_bbox[0], cfg.site_bbox[1]
    sw, sh = cfg.site_w, cfg.site_h

    buildings: List[BuildingGene] = []
    trees:     List[TreeGene]     = []
    idx = 0
    gpb = cfg.genes_per_building

    for _ in range(cfg.n_buildings):
        g = genes[idx:idx + gpb]; idx += gpb

        if cfg.freeform:
            mg  = cfg.shape_r_range[1] + 0.5     # centroid margin (max radius)
            cx  = xmin + _lerp(g[0], mg, sw - mg)
            cy  = ymin + _lerp(g[1], mg, sh - mg)
            fl  = int(np.clip(round(_lerp(g[2], *cfg.floor_range)), *cfg.floor_range))
            radii = [_lerp(g[3 + i], *cfg.shape_r_range) for i in range(cfg.n_shape_verts)]
            bg = BuildingGene(cx=cx, cy=cy, floors=fl, radii=radii)
        else:
            w   = _lerp(g[2], *cfg.bldg_w_range)
            d   = _lerp(g[3], *cfg.bldg_d_range)
            mg  = max(w, d) / 2.0 + 0.5          # centroid margin
            cx  = xmin + _lerp(g[0], mg, sw - mg)
            cy  = ymin + _lerp(g[1], mg, sh - mg)
            rot = g[4] * 180.0
            fl  = int(round(_lerp(g[5], *cfg.floor_range)))
            fl  = int(np.clip(fl, *cfg.floor_range))
            bg = BuildingGene(cx=cx, cy=cy, w=w, d=d, rot=rot, floors=fl)

        if cfg.tower_enabled:
            bg.tower_scale = _lerp(g[-2], *cfg.tower_scale_range)
            bg.tower_extra_floors = int(round(_lerp(g[-1], *cfg.tower_extra_floor_range)))
        buildings.append(bg)

    for _ in range(cfg.n_trees):
        g = genes[idx:idx + GENES_PER_TREE]; idx += GENES_PER_TREE
        r  = _lerp(g[2], *cfg.tree_r_range)
        tx = xmin + _lerp(g[0], r, sw - r)
        ty = ymin + _lerp(g[1], r, sh - r)
        th = _lerp(g[3], *cfg.tree_h_range)
        trees.append(TreeGene(x=tx, y=ty, radius=r, height=th))

    path = None
    if cfg.genes_per_path > 0:
        path_genes = genes[idx:idx + cfg.genes_per_path]; idx += cfg.genes_per_path
        path = decode_path(path_genes, cfg.path_anchors, cfg.n_path_verts, cfg.path_offset_range)

    return Design(buildings=buildings, trees=trees, path=path)


def decode_path(path_genes: np.ndarray,
                 anchors: Tuple[Tuple[float, float], ...],
                 n_path_verts: int,
                 offset_range: Tuple[float, float]) -> List[Tuple[float, float]]:
    """
    Fixed anchors + n_path_verts evolved perpendicular-offset points per
    segment -> full ordered route. Guarantees the route starts at
    anchors[0], ends at anchors[-1], and passes through every anchor in
    between, in order — the genome can only bend each segment, not
    reorder or skip anchors.
    """
    route: List[Tuple[float, float]] = [tuple(anchors[0])]
    idx = 0
    for s in range(len(anchors) - 1):
        p0 = np.array(anchors[s], dtype=float)
        p1 = np.array(anchors[s + 1], dtype=float)
        seg_vec = p1 - p0
        seg_len = float(np.hypot(*seg_vec)) + 1e-9
        perp = np.array([-seg_vec[1], seg_vec[0]]) / seg_len   # unit perpendicular

        for j in range(n_path_verts):
            t = (j + 1) / (n_path_verts + 1)
            g = path_genes[idx]; idx += 1
            offset = _lerp(g, *offset_range)
            pt = p0 + t * seg_vec + offset * perp
            route.append((float(pt[0]), float(pt[1])))

        route.append(tuple(anchors[s + 1]))

    return route


def encode(design: Design, cfg: ChromosomeConfig) -> np.ndarray:
    """Design → [0,1]^n（[REMOVED_ZH:10]）"""
    genes = np.zeros(cfg.n_genes)
    xmin, ymin = cfg.site_bbox[0], cfg.site_bbox[1]
    sw, sh = cfg.site_w, cfg.site_h
    idx = 0
    gpb = cfg.genes_per_building

    for b in design.buildings:
        if cfg.freeform and b.radii is not None:
            mg = cfg.shape_r_range[1] + 0.5
            genes[idx+0] = _inv_lerp(b.cx - xmin, mg, sw - mg)
            genes[idx+1] = _inv_lerp(b.cy - ymin, mg, sh - mg)
            genes[idx+2] = _inv_lerp(b.floors, *cfg.floor_range)
            for i, r in enumerate(b.radii):
                genes[idx + 3 + i] = _inv_lerp(r, *cfg.shape_r_range)
        else:
            mg = max(b.w, b.d) / 2.0 + 0.5
            genes[idx+0] = _inv_lerp(b.cx - xmin, mg, sw - mg)
            genes[idx+1] = _inv_lerp(b.cy - ymin, mg, sh - mg)
            genes[idx+2] = _inv_lerp(b.w, *cfg.bldg_w_range)
            genes[idx+3] = _inv_lerp(b.d, *cfg.bldg_d_range)
            genes[idx+4] = b.rot / 180.0
            genes[idx+5] = _inv_lerp(b.floors, *cfg.floor_range)

        if cfg.tower_enabled:
            if b.tower_scale is not None:
                genes[idx + gpb - 2] = _inv_lerp(b.tower_scale, *cfg.tower_scale_range)
                genes[idx + gpb - 1] = _inv_lerp(b.tower_extra_floors, *cfg.tower_extra_floor_range)
            else:
                genes[idx + gpb - 2] = 0.0
                genes[idx + gpb - 1] = 0.0
        idx += gpb

    for t in design.trees:
        genes[idx+0] = _inv_lerp(t.x - xmin, t.radius, sw - t.radius)
        genes[idx+1] = _inv_lerp(t.y - ymin, t.radius, sh - t.radius)
        genes[idx+2] = _inv_lerp(t.radius, *cfg.tree_r_range)
        genes[idx+3] = _inv_lerp(t.height, *cfg.tree_h_range)
        idx += GENES_PER_TREE

    return np.clip(genes, 0.0, 1.0)


# ── [REMOVED_ZH:4] ──────────────────────────────────────────────────

def sbx_crossover(p1: np.ndarray, p2: np.ndarray,
                   eta: float = 20.0,
                   prob: float = 0.9) -> Tuple[np.ndarray, np.ndarray]:
    """Simulated Binary Crossover"""
    if np.random.rand() > prob:
        return p1.copy(), p2.copy()

    c1, c2 = p1.copy(), p2.copy()
    for i in range(len(p1)):
        if np.random.rand() < 0.5 or abs(p1[i] - p2[i]) < 1e-10:
            continue
        y1, y2 = min(p1[i], p2[i]), max(p1[i], p2[i])
        dy = y2 - y1 + 1e-12
        u  = np.random.rand()

        for sign, ya in ((+1, y1), (-1, y2)):
            if sign == +1:
                beta = 1.0 + 2.0 * ya / dy
            else:
                beta = 1.0 + 2.0 * (1.0 - ya) / dy
            alpha = 2.0 - beta ** (-(eta + 1))
            if u <= 1.0 / alpha:
                bq = (u * alpha) ** (1.0 / (eta + 1))
            else:
                bq = (1.0 / (2.0 - u * alpha)) ** (1.0 / (eta + 1))
            if sign == +1:
                c1[i] = np.clip(0.5 * ((y1 + y2) - bq * dy), 0, 1)
            else:
                c2[i] = np.clip(0.5 * ((y1 + y2) + bq * dy), 0, 1)

    return c1, c2


def polynomial_mutation(x: np.ndarray,
                         eta: float = 20.0,
                         prob: float | None = None) -> np.ndarray:
    """Polynomial Mutation"""
    n    = len(x)
    prob = prob if prob is not None else 1.0 / n
    y = x.copy()
    for i in range(n):
        if np.random.rand() < prob:
            u = np.random.rand()
            delta = ((2*u)**(1/(eta+1)) - 1.0) if u < 0.5 \
                else (1.0 - (2*(1-u))**(1/(eta+1)))
            y[i] = np.clip(y[i] + delta, 0.0, 1.0)
    return y


def random_individual(cfg: ChromosomeConfig) -> np.ndarray:
    return np.random.rand(cfg.n_genes)


# ── [REMOVED_ZH:4] ───────────────────────────────────────────────────
def _lerp(t, lo, hi):
    return lo + t * (hi - lo)

def _inv_lerp(v, lo, hi):
    r = hi - lo
    return np.clip((v - lo) / r, 0.0, 1.0) if abs(r) > 1e-12 else 0.5
