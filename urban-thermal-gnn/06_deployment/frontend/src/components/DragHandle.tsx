import { ThreeEvent } from "@react-three/fiber";
import { useScene } from "../store";
import { toWorld } from "../geom";
import type { DragTarget } from "../types";

interface Props {
  x: number;
  y: number;
  h?: number;
  color?: string;
  target: DragTarget;
  onDoubleClick?: () => void;
}

export default function DragHandle({ x, y, h = 0.15, color = "#ffcc00", target, onDoubleClick }: Props) {
  const setDrag = useScene((s) => s.setDrag);
  const drag = useScene((s) => s.drag);
  const isActive = drag !== null && JSON.stringify(drag) === JSON.stringify(target);

  const onDown = (e: ThreeEvent<PointerEvent>) => {
    e.stopPropagation();
    setDrag(target);
  };

  return (
    <mesh
      position={toWorld(x, y, h)}
      onPointerDown={onDown}
      onDoubleClick={(e) => {
        e.stopPropagation();
        onDoubleClick?.();
      }}
    >
      <sphereGeometry args={[isActive ? 0.55 : 0.4, 12, 12]} />
      <meshStandardMaterial color={isActive ? "#ff5252" : color} />
    </mesh>
  );
}
