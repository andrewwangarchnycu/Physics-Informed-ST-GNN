import { useMemo } from "react";
import * as THREE from "three";
import { useScene } from "../store";
import { buildShape, polygonCentroid, FLAT_ROTATION } from "../geom";
import { MATERIAL_COLORS } from "../types";
import DragHandle from "./DragHandle";
import type { MaterialZone } from "../types";

function ZoneMesh({ z }: { z: MaterialZone }) {
  const geometry = useMemo(() => new THREE.ShapeGeometry(buildShape(z.polygon)), [z.polygon]);
  return (
    <mesh geometry={geometry} rotation={FLAT_ROTATION} position={[0, 0.01, 0]}>
      <meshStandardMaterial color={MATERIAL_COLORS[z.material]} transparent opacity={0.55} side={THREE.DoubleSide} />
    </mesh>
  );
}

// Whole-zone move handle — same ground-raycast drag pipeline as the
// building move handle (robust across camera angles).
function ZoneMoveHandle({ z }: { z: MaterialZone }) {
  const [cx, cy] = polygonCentroid(z.polygon);
  return (
    <DragHandle x={cx} y={cy} h={0.06} color="#00e5ff" target={{ kind: "zone_move", id: z.id }} />
  );
}

export default function MaterialZones() {
  const zones = useScene((s) => s.materialZones);
  const removeZoneVertex = useScene((s) => s.removeZoneVertex);

  return (
    <group>
      {zones.map((z) => (
        <group key={z.id}>
          <ZoneMesh z={z} />
          <ZoneMoveHandle z={z} />
          {z.polygon.map(([x, y], i) => (
            <DragHandle
              key={i}
              x={x}
              y={y}
              h={0.05}
              color={MATERIAL_COLORS[z.material]}
              target={{ kind: "zone_vertex", id: z.id, index: i }}
              onDoubleClick={() => removeZoneVertex(z.id, i)}
            />
          ))}
        </group>
      ))}
    </group>
  );
}
