import * as THREE from "three";

export const RAMP = ["#2196f3", "#4caf50", "#ffeb3b", "#ff9800", "#d32f2f"];
export const ABSOLUTE_STOPS: [number, string][] = [
  [10, "#2196f3"],
  [22, "#4caf50"],
  [30, "#ffeb3b"],
  [38, "#ff9800"],
  [50, "#d32f2f"],
];

export function colorForValue(v: number, stops: [number, string][]): THREE.Color {
  if (v <= stops[0][0]) return new THREE.Color(stops[0][1]);
  for (let i = 0; i < stops.length - 1; i++) {
    const [v0, c0] = stops[i];
    const [v1, c1] = stops[i + 1];
    if (v <= v1) {
      const t = (v - v0) / (v1 - v0);
      return new THREE.Color(c0).lerp(new THREE.Color(c1), t);
    }
  }
  return new THREE.Color(stops[stops.length - 1][1]);
}

// Auto-ranged stops for a single column of values: zooms the ramp to the
// column's actual spread (with a floor + small padding) instead of a fixed
// wide range, so small real deltas (e.g. shading, ~0.1-1 degC) stay visible
// instead of getting lost inside a scale sized for the full diurnal swing.
export function computeAutoStops(values: number[]): { stops: [number, string][]; lo: number; hi: number } {
  const rawLo = Math.min(...values);
  const rawHi = Math.max(...values);
  const span = Math.max(rawHi - rawLo, 0.5) * 1.1;
  const mid = (rawLo + rawHi) / 2;
  const lo = mid - span / 2;
  const hi = mid + span / 2;
  const stops: [number, string][] = RAMP.map((c, i) => [lo + ((hi - lo) * i) / (RAMP.length - 1), c]);
  return { stops, lo, hi };
}
