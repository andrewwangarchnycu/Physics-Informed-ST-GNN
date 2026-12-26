import { useMemo } from "react";
import * as THREE from "three";
import { useScene } from "../store";
import { buildShape, polygonCentroid, FLAT_ROTATION } from "../geom";
import DragHandle from "./DragHandle";
import type { UsageZone } from "../types";

// blue (quiet, weight<1) -> grey (neutral, weight=1) -> red (busy, weight>1)
function weightColor(w: number): string {
  if (w <= 1) {
    const t = Math.max(0, Math.min(1, w));
    return new THREE.Color("#2196f3").lerp(new THREE.Color("#9e9e9e"), t).getStyle();
  }
  const t = Math.max(0, Math.min(1, (w - 1) / 3)); // saturate by weight=4
  return new THREE.Color("#9e9e9e").lerp(new THREE.Color("#d32f2f"), t).getStyle();
}

function ZoneMesh({ z }: { z: UsageZone }) {
  const geometry = useMemo(() => new THREE.ShapeGeometry(buildShape(z.polygon)), [z.polygon]);
  return (
    <mesh geometry={geometry} rotation={FLAT_ROTATION} position={[0, 0.015, 0]}>
      <meshStandardMaterial color={weightColor(z.weight)} transparent opacity={0.45} side={THREE.DoubleSide} />
    </mesh>
  );
}

function ZoneMoveHandle({ z }: { z: UsageZone }) {
  const [cx, cy] = polygonCentroid(z.polygon);
  return (
    <DragHandle x={cx} y={cy} h={0.07} color="#00e5ff" target={{ kind: "usage_zone_move", id: z.id }} />
  );
}

export default function UsageZones() {
  const zones = useScene((s) => s.usageZones);
  const removeUsageZoneVertex = useScene((s) => s.removeUsageZoneVertex);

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
              h={0.06}
              color={weightColor(z.weight)}
              target={{ kind: "usage_zone_vertex", id: z.id, index: i }}
              onDoubleClick={() => removeUsageZoneVertex(z.id, i)}
            />
          ))}
        </group>
      ))}
    </group>
  );
}
