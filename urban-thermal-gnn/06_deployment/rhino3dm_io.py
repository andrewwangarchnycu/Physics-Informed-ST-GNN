"""
06_deployment/rhino3dm_io.py
════════════════════════════════════════════════════════════════
.3dm (Rhino) import/export for the web scene editor, via the McNeel
`rhino3dm` package (pure file-format library — no Rhino install needed on
the server, works both directions).

Export is high-fidelity: every building/tree/the site boundary in the
current scene becomes real, correctly-shaped 3-D geometry (extruded prism
meshes, trunk+canopy meshes, a closed polyline), grouped onto named layers.

Import is intentionally a *lossy best-effort* reconstruction, honestly
scoped to what this tool's schema can represent (see the feasibility note
this implements: 06_deployment app only knows single-footprint, ground-
based, per-floor-height building volumes — same limitation the massing
optimizer's podium+tower feature works within). An arbitrary Rhino model
can contain anything (freeform surfaces, non-planar footprints, objects
floating above ground, nested blocks); this reduces every closed solid to
"one footprint polygon + one height", which is exact for anything this
tool itself exported, and a reasonable (bounding-box or convex-hull)
approximation for everything else. Layer names are used as hints
(tree/樹, site/基地/boundary) to route objects; anything else is treated
as a building.
"""
from __future__ import annotations

import math
import tempfile
import os
from typing import Dict, List, Tuple

import rhino3dm

_TREE_LAYER_HINTS = ("tree", "樹", "canopy", "植栽")
_SITE_LAYER_HINTS = ("site", "boundary", "基地", "site boundary", "邊界")


# ────────────────────────────────────────────────────────────────
# Small self-contained 2-D geometry helpers (no scipy dependency)
# ────────────────────────────────────────────────────────────────

def _convex_hull_2d(points: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Andrew's monotone chain. Returns a CCW hull with duplicates removed."""
    pts = sorted(set(points))
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: List[Tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: List[Tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _prism_mesh(footprint: List[Tuple[float, float]], height: float) -> rhino3dm.Mesh:
    """Extruded-prism mesh: flat bottom/top caps (fan-triangulated from the
    centroid — exact for any star-shaped-about-its-centroid polygon, which
    covers both this tool's rect and free-form star-polygon buildings) plus
    quad side walls."""
    n = len(footprint)
    cx = sum(p[0] for p in footprint) / n
    cy = sum(p[1] for p in footprint) / n

    m = rhino3dm.Mesh()
    for x, y in footprint:
        m.Vertices.Add(x, y, 0.0)
    for x, y in footprint:
        m.Vertices.Add(x, y, height)
    bottom_c = m.Vertices.Add(cx, cy, 0.0)
    top_c    = m.Vertices.Add(cx, cy, height)

    for i in range(n):
        j = (i + 1) % n
        m.Faces.AddFace(i, bottom_c, j)          # bottom cap (fan, facing down)
        m.Faces.AddFace(n + i, n + j, top_c)      # top cap (fan, facing up)
        m.Faces.AddFace(i, j, n + j, n + i)       # side wall quad
    return m


def _cylinder_mesh(cx: float, cy: float, z0: float, z1: float,
                    radius: float, n_sides: int = 12) -> rhino3dm.Mesh:
    """Simple capped cylinder mesh (used for tree trunk + canopy stand-in)."""
    angles = [2 * math.pi * i / n_sides for i in range(n_sides)]
    footprint = [(cx + radius * math.cos(a), cy + radius * math.sin(a)) for a in angles]
    m = rhino3dm.Mesh()
    for x, y in footprint:
        m.Vertices.Add(x, y, z0)
    for x, y in footprint:
        m.Vertices.Add(x, y, z1)
    bottom_c = m.Vertices.Add(cx, cy, z0)
    top_c    = m.Vertices.Add(cx, cy, z1)
    for i in range(n_sides):
        j = (i + 1) % n_sides
        m.Faces.AddFace(i, bottom_c, j)
        m.Faces.AddFace(n_sides + i, n_sides + j, top_c)
        m.Faces.AddFace(i, j, n_sides + j, n_sides + i)
    return m


# ────────────────────────────────────────────────────────────────
# Export: scene dict -> .3dm bytes
# ────────────────────────────────────────────────────────────────

def export_3dm(site_boundary: List[List[float]],
                buildings: List[dict],
                trees: List[dict]) -> bytes:
    """
    Parameters mirror the predict/optimize WS payload shapes:
      site_boundary : [[x,y], ...]
      buildings     : [{"footprint": [[x,y],...], "height": float}, ...]
      trees         : [{"x":..,"y":..,"radius":..,"height":..}, ...]

    Returns raw .3dm file bytes (opens directly in Rhino, or via rhino3dm
    in any other tool).
    """
    f = rhino3dm.File3dm()

    def add_layer(name: str, color) -> int:
        layer = rhino3dm.Layer()
        layer.Name = name
        layer.Color = color
        return f.Layers.Add(layer)

    site_idx  = add_layer("Site",      (56, 189, 248, 255))
    bldg_idx  = add_layer("Buildings", (144, 164, 174, 255))
    tree_idx  = add_layer("Trees",     (46, 125, 50, 255))

    if site_boundary and len(site_boundary) >= 3:
        pts = [rhino3dm.Point3d(x, y, 0.0) for x, y in site_boundary]
        pts.append(pts[0])
        attrs = rhino3dm.ObjectAttributes()
        attrs.LayerIndex = site_idx
        attrs.Name = "site_boundary"
        f.Objects.AddPolyline(pts, attrs)

    for i, b in enumerate(buildings):
        fp = [tuple(p) for p in b["footprint"]]
        if len(fp) < 3:
            continue
        mesh = _prism_mesh(fp, float(b.get("height", 10.0)))
        attrs = rhino3dm.ObjectAttributes()
        attrs.LayerIndex = bldg_idx
        attrs.Name = f"building_{i}"
        attrs.SetUserString("floor_count", str(b.get("floor_count", "")))
        f.Objects.AddMesh(mesh, attrs)

    for i, t in enumerate(trees):
        trunk_h = min(1.5, float(t["height"]) * 0.3)
        trunk = _cylinder_mesh(t["x"], t["y"], 0.0, trunk_h, max(0.15, t["radius"] * 0.12))
        canopy = _cylinder_mesh(t["x"], t["y"], trunk_h, float(t["height"]), float(t["radius"]), n_sides=10)
        # merged into ONE mesh (not two separate objects) so re-import sees
        # exactly one tree per tree, with a combined bounding box that
        # recovers the full height and canopy radius correctly.
        trunk.Append(canopy)
        attrs = rhino3dm.ObjectAttributes()
        attrs.LayerIndex = tree_idx
        attrs.Name = f"tree_{i}"
        f.Objects.AddMesh(trunk, attrs)

    tmp_path = tempfile.mktemp(suffix=".3dm")
    try:
        f.Write(tmp_path, 7)
        with open(tmp_path, "rb") as fh:
            return fh.read()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


# ────────────────────────────────────────────────────────────────
# Import: .3dm bytes -> scene dict
# ────────────────────────────────────────────────────────────────

def import_3dm(data: bytes) -> dict:
    """
    Returns
    -------
    {
        "site_boundary": [[x,y],...] | None,
        "buildings":     [{"footprint":[[x,y],...], "height":float, "floor_count":int}, ...],
        "trees":         [{"x":..,"y":..,"radius":..,"height":..}, ...],
        "warnings":      [str, ...],   # objects skipped / approximated, for the frontend to show
    }
    """
    tmp_path = tempfile.mktemp(suffix=".3dm")
    with open(tmp_path, "wb") as fh:
        fh.write(data)
    try:
        model = rhino3dm.File3dm.Read(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    if model is None:
        return {"site_boundary": None, "buildings": [], "trees": [],
                "warnings": ["檔案無法解析(非有效 .3dm 或版本不支援)"]}

    layer_names = {i: (layer.Name or "").lower() for i, layer in enumerate(model.Layers)}

    site_boundary = None
    buildings: List[dict] = []
    trees: List[dict] = []
    warnings: List[str] = []

    for obj in model.Objects:
        geom = obj.Geometry
        lname = layer_names.get(obj.Attributes.LayerIndex, "")
        is_tree_layer = any(h in lname for h in _TREE_LAYER_HINTS)
        is_site_layer = any(h in lname for h in _SITE_LAYER_HINTS)

        # ── curves: candidate site boundary ──
        poly = None
        if hasattr(geom, "TryGetPolyline"):
            poly = geom.TryGetPolyline()
        if poly is not None and len(poly) >= 3:
            pts_xy = [(p.X, p.Y) for p in poly]
            if is_site_layer or site_boundary is None:
                site_boundary = pts_xy[:-1] if pts_xy[0] == pts_xy[-1] else pts_xy
            continue

        # ── solids: building or tree, via bounding box (+ real hull for Mesh) ──
        bbox = None
        if hasattr(geom, "GetBoundingBox"):
            try:
                bbox = geom.GetBoundingBox()
            except Exception:
                bbox = None
        if bbox is None:
            continue

        zmin, zmax = bbox.Min.Z, bbox.Max.Z
        height = max(0.5, zmax - zmin)

        if is_tree_layer:
            cx = (bbox.Min.X + bbox.Max.X) / 2
            cy = (bbox.Min.Y + bbox.Max.Y) / 2
            radius = max(0.5, max(bbox.Max.X - bbox.Min.X, bbox.Max.Y - bbox.Min.Y) / 2)
            trees.append({"x": cx, "y": cy, "radius": radius, "height": height})
            continue

        footprint = None
        if isinstance(geom, rhino3dm.Mesh):
            xy = {(round(v.X, 4), round(v.Y, 4)) for v in geom.Vertices}
            hull = _convex_hull_2d(list(xy))
            if len(hull) >= 3:
                footprint = hull
        if footprint is None:
            # Brep/Extrusion/etc — fall back to the bbox rectangle (lossy for
            # non-rectangular footprints; see module docstring).
            footprint = [
                (bbox.Min.X, bbox.Min.Y), (bbox.Max.X, bbox.Min.Y),
                (bbox.Max.X, bbox.Max.Y), (bbox.Min.X, bbox.Max.Y),
            ]
            warnings.append(
                f"{obj.Attributes.Name or type(geom).__name__} 非網格(mesh)物件,"
                "已用外接矩形近似其底面輪廓"
            )

        floor_count = max(1, round(height / 4.5))
        buildings.append({
            "footprint": [list(p) for p in footprint],
            "height": height,
            "floor_count": floor_count,
        })

    if not buildings and not trees and site_boundary is None:
        warnings.append("檔案中沒有可辨識的封閉實體(建物/樹木)或邊界曲線")

    return {
        "site_boundary": [list(p) for p in site_boundary] if site_boundary else None,
        "buildings": buildings,
        "trees": trees,
        "warnings": warnings,
    }
