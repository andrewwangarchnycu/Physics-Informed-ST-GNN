import { useMemo, useState } from "react";
import { ThreeEvent } from "@react-three/fiber";
import { Html } from "@react-three/drei";
import * as THREE from "three";
import { useScene } from "../store";
import { buildShape, polygonArea, polygonCentroid, toWorld, FLAT_ROTATION } from "../geom";
import DragHandle from "./DragHandle";
import Arcade from "./Arcade";
import type { BuildingBlock } from "../types";

// Ground-plane move handle (X/Y-in-plan axes) — reuses the same
// ground-raycast drag pipeline as vertex/tree/zone dragging (robust across
// camera angles, unlike a screen-space-delta gizmo). Paired with
// HeightHandle's vertical drag (Z/height axis) this gives the building
// 3-axis control: plan-move + height-resize.
function MoveHandle({ b }: { b: BuildingBlock }) {
  const [cx, cy] = polygonCentroid(b.footprint);
  return (
    <DragHandle x={cx} y={cy} h={0.08} color="#00e5ff" target={{ kind: "building_move", id: b.id }} />
  );
}

function HeightHandle({ b }: { b: BuildingBlock }) {
  const bumpBuildingHeight = useScene((s) => s.bumpBuildingHeight);
  const selectBuilding = useScene((s) => s.selectBuilding);
  const [cx, cy] = polygonCentroid(b.footprint);

  const onDown = (e: ThreeEvent<PointerEvent>) => {
    e.stopPropagation();
    selectBuilding(b.id);
    (e.target as any).setPointerCapture?.(e.pointerId);
  };
  const onMove = (e: ThreeEvent<PointerEvent>) => {
    if (e.buttons !== 1) return;
    const dy = (e.nativeEvent as PointerEvent).movementY ?? 0;
    bumpBuildingHeight(b.id, -dy * 0.1);
  };

  return (
    <mesh position={toWorld(cx, cy, b.height + 0.6)} onPointerDown={onDown} onPointerMove={onMove}>
      <coneGeometry args={[0.6, 1.2, 4]} />
      <meshStandardMaterial color="#ff9800" />
    </mesh>
  );
}

function BuildingMesh({ b, selected }: { b: BuildingBlock; selected: boolean }) {
  const selectBuilding = useScene((s) => s.selectBuilding);
  const [hovered, setHovered] = useState(false);
  const geometry = useMemo(() => {
    const shape = buildShape(b.footprint);
    return new THREE.ExtrudeGeometry(shape, { depth: b.height, bevelEnabled: false });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [b.footprint, b.height]);
  const footprintArea = useMemo(() => polygonArea(b.footprint), [b.footprint]);
  const [cx, cy] = useMemo(() => polygonCentroid(b.footprint), [b.footprint]);

  return (
    <mesh
      geometry={geometry}
      rotation={FLAT_ROTATION}
      onClick={(e) => {
        e.stopPropagation();
        selectBuilding(b.id);
      }}
      onPointerOver={(e) => {
        e.stopPropagation();
        setHovered(true);
      }}
      onPointerOut={(e) => {
        e.stopPropagation();
        setHovered(false);
      }}
    >
      <meshStandardMaterial
        color={selected ? "#ffb74d" : "#90a4ae"}
        transparent
        opacity={0.88}
      />
      {hovered && (
        // Local coords, not toWorld(): this Html is a child of the mesh,
        // which already carries FLAT_ROTATION — pass pre-rotation (x,y,z)
        // per buildShape's convention so the mesh's own rotation lands it
        // at world (cx, height, -cy).
        <Html position={[cx, cy, b.height + 0.5]} distanceFactor={12} style={{ pointerEvents: "none" }}>
          <div className="hover-tooltip">
            Building {b.id.slice(0, 8)}
            <br />
            Height {b.height.toFixed(1)} m · {b.floors} floors · footprint {footprintArea.toFixed(0)} m²
          </div>
        </Html>
      )}
    </mesh>
  );
}

export default function Buildings() {
  const buildings = useScene((s) => s.buildings);
  const selectedBuildingId = useScene((s) => s.selectedBuildingId);
  const removeBuildingVertex = useScene((s) => s.removeBuildingVertex);

  return (
    <group>
      {buildings.map((b) => {
        const selected = b.id === selectedBuildingId;
        return (
          <group key={b.id}>
            <BuildingMesh b={b} selected={selected} />
            {b.arcadeEnabled && <Arcade b={b} />}
            {selected && <HeightHandle b={b} />}
            {selected && <MoveHandle b={b} />}
            {selected &&
              b.footprint.map(([x, y], i) => (
                <DragHandle
                  key={i}
                  x={x}
                  y={y}
                  h={0.05}
                  color="#42a5f5"
                  target={{ kind: "building_vertex", id: b.id, index: i }}
                  onDoubleClick={() => removeBuildingVertex(b.id, i)}
                />
              ))}
          </group>
        );
      })}
    </group>
  );
}
