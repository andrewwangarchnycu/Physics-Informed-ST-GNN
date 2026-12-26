import { useMemo } from "react";
import * as THREE from "three";
import { Text } from "@react-three/drei";
import { useScene } from "../store";
import { toWorld, buildShape, FLAT_ROTATION } from "../geom";
import type { Vec2 } from "../types";

const ARROW_LEN = 3.2;

// Arrow needle polygon in site-local coords, tip pointing toward +y.
// Fed through buildShape() (the same v=-y + rotateX(-90) convention used
// by Buildings/MaterialZones) so "+y in site space" lands on world +Z,
// matching the geometry_converter.py convention where site-local +y is
// treated as true north for the solar-shadow calculations.
const ARROW: Vec2[] = [
  [-0.35, 0],
  [0.35, 0],
  [0.35, ARROW_LEN * 0.55],
  [0.9, ARROW_LEN * 0.55],
  [0, ARROW_LEN],
  [-0.9, ARROW_LEN * 0.55],
  [-0.35, ARROW_LEN * 0.55],
];

// Site-local +y is treated as true north throughout the physics pipeline
// (geometry_converter.py's compute_in_shadow / solar_position feed solar
// azimuth directly against site-local y — az=0 -> -y shadow direction,
// i.e. the sun sits to the +y/north side at solar noon). This is a visual
// confirmation of that existing convention, not a new physics input.
export default function Compass() {
  const site = useScene((s) => s.site);
  const xs = site.map((p) => p[0]);
  const ys = site.map((p) => p[1]);
  const cx = Math.min(...xs) - 6;
  const cy = Math.max(...ys) + 6;

  const arrowGeometry = useMemo(() => new THREE.ShapeGeometry(buildShape(ARROW)), []);

  return (
    <group>
      <mesh geometry={arrowGeometry} rotation={FLAT_ROTATION} position={toWorld(cx, cy, 0.06)}>
        <meshBasicMaterial color="#ef4444" side={THREE.DoubleSide} transparent opacity={0.9} />
      </mesh>
      <Text
        position={toWorld(cx, cy + ARROW_LEN + 0.9, 0.06)}
        rotation={FLAT_ROTATION}
        fontSize={1.2}
        color="#ef4444"
        anchorX="center"
        anchorY="middle"
      >
        N
      </Text>
    </group>
  );
}
