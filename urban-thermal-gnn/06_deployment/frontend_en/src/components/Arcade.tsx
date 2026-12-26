import { useMemo } from "react";
import * as THREE from "three";
import { buildShape, offsetPolygon, FLAT_ROTATION } from "../geom";
import type { BuildingBlock } from "../types";

const EAVE_HEIGHT = 3.2;
const EAVE_THICKNESS = 0.25;

// Ground-floor exterior eave/awning (地面層外簷廊): a thin roof slab
// cantilevered straight out from the ground-floor exterior wall — no
// columns, nothing else changes about the building mass. Physically it's
// still just the offset ring outside the footprint (see
// geometry_converter.compute_covered_mask on the backend, which forces
// in_shadow/low-SVF under that same ring) — this component only renders
// what that mask represents; the cantilever/no-column choice is purely
// visual.
export default function Arcade({ b }: { b: BuildingBlock }) {
  const outer = useMemo(() => offsetPolygon(b.footprint, b.arcadeDepth), [b.footprint, b.arcadeDepth]);

  const slabGeometry = useMemo(() => {
    const shape = buildShape(outer);
    const hole = new THREE.Path();
    b.footprint.forEach(([x, y], i) => (i === 0 ? hole.moveTo(x, -y) : hole.lineTo(x, -y)));
    hole.closePath();
    shape.holes.push(hole);
    return new THREE.ExtrudeGeometry(shape, { depth: EAVE_THICKNESS, bevelEnabled: false });
  }, [outer, b.footprint]);

  return (
    <mesh geometry={slabGeometry} rotation={FLAT_ROTATION} position={[0, EAVE_HEIGHT, 0]}>
      <meshStandardMaterial color="#78909c" transparent opacity={0.9} />
    </mesh>
  );
}
