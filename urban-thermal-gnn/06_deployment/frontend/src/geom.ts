import * as THREE from "three";
import type { Vec2 } from "./types";

// World convention: worldX = site.x (east), worldY = height (up),
// worldZ = -site.y (i.e. +worldZ = south). The negation is required, not
// cosmetic: (east, up, north) as an (X,Y,Z) triple is LEFT-HANDED (in a
// right-handed ENU frame east x north = up, but east x up = -north — see
// the OSM-import mirror investigation this fixes), while three.js/
// OrbitControls' camera basis construction (cross-product-based lookAt)
// assumes right-handed. (east, up, south) IS right-handed (east x up =
// south), which is why worldZ carries a minus sign here. site-local (x,y)
// itself is untouched everywhere else (+y still means north for the
// physics pipeline, GA chromosome, compass, wind direction, etc.) — only
// this render-time mapping changed.
export function toWorld(x: number, y: number, h = 0): THREE.Vector3 {
  return new THREE.Vector3(x, h, -y);
}

export function fromWorldPoint(p: THREE.Vector3): Vec2 {
  return [p.x, -p.z];
}

// For extruded / flat shape geometry: build with v = y so that after
// rotating the mesh by -90deg about X, world Z ends up equal to -y
// (matching toWorld's convention above).
export function buildShape(polygon: Vec2[]): THREE.Shape {
  const shape = new THREE.Shape();
  polygon.forEach(([x, y], i) => {
    if (i === 0) shape.moveTo(x, y);
    else shape.lineTo(x, y);
  });
  shape.closePath();
  return shape;
}

// Mirrors BuildingGene.footprint_polygon()'s free-form branch in
// 07_optimization/chromosome.py: radius per evenly-spaced angle starting
// at 0, i.e. a star-shaped polygon.
export function starFootprint(cx: number, cy: number, radii: number[]): Vec2[] {
  const n = radii.length;
  return radii.map((r, i) => {
    const angle = (2 * Math.PI * i) / n;
    return [cx + r * Math.cos(angle), cy + r * Math.sin(angle)] as Vec2;
  });
}

export function polygonCentroid(polygon: Vec2[]): Vec2 {
  let cx = 0,
    cy = 0;
  for (const [x, y] of polygon) {
    cx += x;
    cy += y;
  }
  return [cx / polygon.length, cy / polygon.length];
}

export const FLAT_ROTATION: [number, number, number] = [-Math.PI / 2, 0, 0];

function signedArea(poly: Vec2[]): number {
  let a = 0;
  for (let i = 0; i < poly.length; i++) {
    const [x0, y0] = poly[i];
    const [x1, y1] = poly[(i + 1) % poly.length];
    a += x0 * y1 - x1 * y0;
  }
  return a / 2;
}

// Shoelace polygon area, m^2. Used for live FAR/BCR display (client-side,
// no backend round-trip needed).
export function polygonArea(poly: Vec2[]): number {
  return Math.abs(signedArea(poly));
}

// Buffer a single road centerline segment into a `width`-wide rectangle —
// used to turn OSM road centerlines (sensing_integration/osm_loader.py
// get_road_segments_local()) into paveable material-zone polygons on
// import, since the scene editor has no separate "road" concept.
export function roadSegmentToPolygon(p0: Vec2, p1: Vec2, width: number): Vec2[] {
  const dx = p1[0] - p0[0];
  const dy = p1[1] - p0[1];
  const len = Math.hypot(dx, dy) || 1;
  const nx = (-dy / len) * (width / 2);
  const ny = (dx / len) * (width / 2);
  return [
    [p0[0] + nx, p0[1] + ny],
    [p1[0] + nx, p1[1] + ny],
    [p1[0] - nx, p1[1] - ny],
    [p0[0] - nx, p0[1] - ny],
  ];
}

function lineIntersect(p1: Vec2, d1: Vec2, p2: Vec2, d2: Vec2): Vec2 | null {
  const denom = d1[0] * d2[1] - d1[1] * d2[0];
  if (Math.abs(denom) < 1e-9) return null;
  const t = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / denom;
  return [p1[0] + d1[0] * t, p1[1] + d1[1] * t];
}

// Outward offset of a simple polygon by `depth` (miter join per vertex,
// falls back to the offset endpoint average when an edge pair is
// near-parallel). Approximate — good enough for the box/L-shaped
// footprints this editor produces; not a robust CAD-grade polygon offset
// (may misbehave on sharply concave or self-intersecting shapes).
export function offsetPolygon(poly: Vec2[], depth: number): Vec2[] {
  const n = poly.length;
  if (n < 3 || depth <= 0) return poly;
  const ccw = signedArea(poly) > 0;

  const edgeOffsets: { a: Vec2; b: Vec2; dir: Vec2 }[] = [];
  for (let i = 0; i < n; i++) {
    const a = poly[i];
    const b = poly[(i + 1) % n];
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const len = Math.hypot(dx, dy) || 1;
    const dir: Vec2 = [dx / len, dy / len];
    // outward normal: rotate direction -90deg for CCW, +90deg for CW
    const normal: Vec2 = ccw ? [dir[1], -dir[0]] : [-dir[1], dir[0]];
    edgeOffsets.push({
      a: [a[0] + normal[0] * depth, a[1] + normal[1] * depth],
      b: [b[0] + normal[0] * depth, b[1] + normal[1] * depth],
      dir,
    });
  }

  const out: Vec2[] = [];
  for (let i = 0; i < n; i++) {
    const prev = edgeOffsets[(i - 1 + n) % n];
    const cur = edgeOffsets[i];
    const hit = lineIntersect(prev.a, prev.dir, cur.a, cur.dir);
    out.push(hit ?? [(prev.b[0] + cur.a[0]) / 2, (prev.b[1] + cur.a[1]) / 2]);
  }
  return out;
}
