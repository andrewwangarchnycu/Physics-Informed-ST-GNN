import { useState } from "react";
import { Html } from "@react-three/drei";
import { useScene } from "../store";
import { toWorld } from "../geom";

export default function Trees() {
  const trees = useScene((s) => s.trees);
  const setDrag = useScene((s) => s.setDrag);
  const removeTree = useScene((s) => s.removeTree);
  const drag = useScene((s) => s.drag);
  const [hoveredId, setHoveredId] = useState<string | null>(null);

  return (
    <group>
      {trees.map((t) => {
        const isActive = drag?.kind === "tree" && drag.id === t.id;
        return (
          <group key={t.id} position={toWorld(t.x, t.y, 0)}>
            <mesh position={[0, t.height * 0.35, 0]}>
              <cylinderGeometry args={[0.15, 0.2, t.height * 0.7, 6]} />
              <meshStandardMaterial color="#6d4c41" />
            </mesh>
            <mesh
              position={[0, t.height * 0.75, 0]}
              onPointerDown={(e) => {
                e.stopPropagation();
                setDrag({ kind: "tree", id: t.id });
              }}
              onDoubleClick={(e) => {
                e.stopPropagation();
                removeTree(t.id);
              }}
              onPointerOver={(e) => {
                e.stopPropagation();
                setHoveredId(t.id);
              }}
              onPointerOut={(e) => {
                e.stopPropagation();
                setHoveredId((cur) => (cur === t.id ? null : cur));
              }}
            >
              <sphereGeometry args={[t.radius, 12, 12]} />
              <meshStandardMaterial color={isActive ? "#ff5252" : "#2e7d32"} transparent opacity={0.85} />
              {hoveredId === t.id && (
                <Html distanceFactor={12} style={{ pointerEvents: "none" }}>
                  <div className="hover-tooltip">
                    Tree {t.id.slice(0, 8)}
                    <br />
                    Crown radius {t.radius.toFixed(1)} m · height {t.height.toFixed(1)} m
                  </div>
                </Html>
              )}
            </mesh>
          </group>
        );
      })}
    </group>
  );
}
