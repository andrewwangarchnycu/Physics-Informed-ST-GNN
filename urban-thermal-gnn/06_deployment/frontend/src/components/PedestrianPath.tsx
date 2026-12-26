import { Line } from "@react-three/drei";
import * as THREE from "three";
import { useScene } from "../store";
import { toWorld, FLAT_ROTATION } from "../geom";
import DragHandle from "./DragHandle";
import type { Vec2 } from "../types";

const CANOPY_HEIGHT = 2.6;

// One flat panel per path segment. Local mesh rotation.z = angle (angle =
// atan2 of the segment's site-space direction) so the panel's length axis
// lines up with the segment BEFORE the parent group's FLAT_ROTATION lays it
// flat. Composing local rotateZ(angle) with the outer rotateX(-90deg) sends
// local +X (1,0,0) -> world (cos(angle), 0, -sin(angle)) = (dx, 0, -dy)/len,
// matching toWorld's (x, h, -y) convention (world Z = -site.y) — verified
// by tracing where the local length axis lands in world (X,Z).
function CanopySegment({ a, b }: { a: Vec2; b: Vec2 }) {
  const width = useScene((s) => s.pathCanopy.width);
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const len = Math.hypot(dx, dy);
  if (len < 1e-6) return null;
  const angle = Math.atan2(dy, dx);
  const mid: Vec2 = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];

  return (
    <group position={toWorld(mid[0], mid[1], CANOPY_HEIGHT)} rotation={FLAT_ROTATION}>
      <mesh rotation={[0, 0, angle]}>
        <planeGeometry args={[len, width]} />
        <meshStandardMaterial color="#8d6e63" transparent opacity={0.75} side={THREE.DoubleSide} />
      </mesh>
    </group>
  );
}

export default function PedestrianPath() {
  const path = useScene((s) => s.path);
  const removePathVertex = useScene((s) => s.removePathVertex);
  const addPathVertex = useScene((s) => s.addPathVertex);
  const pathCanopy = useScene((s) => s.pathCanopy);

  if (path.length === 0) return null;
  const pts = path.map(([x, y]) => toWorld(x, y, 0.08));

  return (
    <group>
      {path.length >= 2 && <Line points={pts} color="#ffeb3b" lineWidth={3} dashed={false} />}
      {pathCanopy.enabled &&
        path.slice(0, -1).map((a, i) => <CanopySegment key={i} a={a} b={path[i + 1]} />)}
      {path.map(([x, y], i) => (
        <DragHandle
          key={i}
          x={x}
          y={y}
          h={0.08}
          color="#ffeb3b"
          target={{ kind: "path_vertex", index: i }}
          onDoubleClick={() => removePathVertex(i)}
        />
      ))}
      {/* append a waypoint near the last point so users can extend the route */}
      {path.length >= 1 && (
        <mesh
          position={toWorld(path[path.length - 1][0] + 4, path[path.length - 1][1], 0.08)}
          onClick={(e) => {
            e.stopPropagation();
            const [lx, ly] = path[path.length - 1];
            addPathVertex(lx + 4, ly);
          }}
        >
          <sphereGeometry args={[0.3, 10, 10]} />
          <meshStandardMaterial color="#fff59d" />
        </mesh>
      )}
    </group>
  );
}
