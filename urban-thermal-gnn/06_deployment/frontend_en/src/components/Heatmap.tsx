import { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { useScene } from "../store";
import { ABSOLUTE_STOPS, colorForValue, computeAutoStops } from "../colorScale";

export default function Heatmap() {
  const result = useScene((s) => s.sim.result);
  const hourIdx = useScene((s) => s.sim.hourIdx);
  const colorMode = useScene((s) => s.sim.colorMode);
  const meshRef = useRef<THREE.InstancedMesh>(null);

  const n = result?.sensor_pts.length ?? 0;

  useEffect(() => {
    const mesh = meshRef.current;
    if (!mesh || !result) return;

    const col = result.utci_all.map((row) => row[hourIdx]).filter((v) => v !== undefined);
    const stops = colorMode === "auto" ? computeAutoStops(col).stops : ABSOLUTE_STOPS;

    const dummy = new THREE.Object3D();
    dummy.rotation.x = -Math.PI / 2;
    for (let i = 0; i < n; i++) {
      const [x, y] = result.sensor_pts[i];
      dummy.position.set(x, 1.1, -y);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
      const v = result.utci_all[i]?.[hourIdx] ?? 20;
      mesh.setColorAt(i, colorForValue(v, stops));
    }
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  }, [result, hourIdx, colorMode, n]);

  // small discrete markers (vs. HeatmapField's continuous rasterized surface)
  // so "Points" mode visibly reads as individual UTCI sensor points, not a
  // blocky mosaic filling the whole grid cell.
  const geometry = useMemo(() => new THREE.CircleGeometry(0.35, 10), []);
  const material = useMemo(
    () => new THREE.MeshBasicMaterial({ side: THREE.DoubleSide, transparent: true, opacity: 0.95 }),
    []
  );

  if (!result || n === 0) return null;

  return <instancedMesh ref={meshRef} args={[geometry, material, n]} />;
}
