import { useEffect, useMemo } from "react";
import * as THREE from "three";
import { useScene } from "../store";
import { toWorld, FLAT_ROTATION } from "../geom";
import { ABSOLUTE_STOPS, colorForValue, computeAutoStops } from "../colorScale";
import { SENSOR_RESOLUTION } from "../constants";

// Rasterizes the (already grid-aligned) sensor_pts + per-hour UTCI values
// into a low-res canvas texture and lets the GPU's linear filtering
// interpolate it into a smooth continuous field — much cheaper than
// per-pixel scattered-point interpolation, and exact since the backend's
// generate_sensor_grid() (geometry_converter.py) already snaps sensor_pts
// onto a regular resolution-spaced grid within the site bbox. Cells with
// no sensor (inside a building footprint, or outside the site polygon)
// are left fully transparent so buildings/ground show through the holes.
export default function HeatmapField() {
  const result = useScene((s) => s.sim.result);
  const hourIdx = useScene((s) => s.sim.hourIdx);
  const colorMode = useScene((s) => s.sim.colorMode);
  const site = useScene((s) => s.site);

  const canvas = useMemo(() => document.createElement("canvas"), []);
  const texture = useMemo(() => {
    const t = new THREE.CanvasTexture(canvas);
    t.flipY = false;
    t.minFilter = THREE.LinearFilter;
    t.magFilter = THREE.LinearFilter;
    t.generateMipmaps = false;
    t.wrapS = THREE.ClampToEdgeWrapping;
    t.wrapT = THREE.ClampToEdgeWrapping;
    return t;
  }, [canvas]);
  const bbox = useMemo(() => {
    const xs = site.map((p) => p[0]);
    const ys = site.map((p) => p[1]);
    return { minx: Math.min(...xs), maxx: Math.max(...xs), miny: Math.min(...ys), maxy: Math.max(...ys) };
  }, [site]);

  useEffect(() => {
    if (!result) return;
    const { minx, maxx, miny, maxy } = bbox;
    const res = SENSOR_RESOLUTION;
    const ncols = Math.max(1, Math.ceil((maxx - minx) / res));
    const nrows = Math.max(1, Math.ceil((maxy - miny) / res));

    canvas.width = ncols;
    canvas.height = nrows;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, ncols, nrows);

    const col = result.utci_all.map((row) => row[hourIdx]).filter((v) => v !== undefined);
    const stops = colorMode === "auto" ? computeAutoStops(col).stops : ABSOLUTE_STOPS;

    const img = ctx.createImageData(ncols, nrows);
    for (let i = 0; i < result.sensor_pts.length; i++) {
      const [x, y] = result.sensor_pts[i];
      const v = result.utci_all[i]?.[hourIdx];
      if (v === undefined) continue;
      const c = Math.min(ncols - 1, Math.max(0, Math.floor((x - minx) / res)));
      // row 0 = southernmost (smallest site.y); matches the plane's
      // rotateX(-90) + flipY=false world-Z mapping under toWorld's
      // (x, h, -y) convention (world Z = -site.y) — see geom.ts.
      const r = Math.min(nrows - 1, Math.max(0, Math.floor((y - miny) / res)));
      const color = colorForValue(v, stops);
      const idx = (r * ncols + c) * 4;
      img.data[idx] = Math.round(color.r * 255);
      img.data[idx + 1] = Math.round(color.g * 255);
      img.data[idx + 2] = Math.round(color.b * 255);
      img.data[idx + 3] = 235;
    }
    ctx.putImageData(img, 0, 0);
    texture.needsUpdate = true;
  }, [result, hourIdx, colorMode, bbox, canvas, texture]);

  if (!result) return null;

  const cx = (bbox.minx + bbox.maxx) / 2;
  const cy = (bbox.miny + bbox.maxy) / 2;
  const w = Math.max(1, bbox.maxx - bbox.minx);
  const h = Math.max(1, bbox.maxy - bbox.miny);

  return (
    <mesh position={toWorld(cx, cy, 0.04)} rotation={FLAT_ROTATION}>
      <planeGeometry args={[w, h]} />
      <meshBasicMaterial map={texture} transparent side={THREE.DoubleSide} />
    </mesh>
  );
}
