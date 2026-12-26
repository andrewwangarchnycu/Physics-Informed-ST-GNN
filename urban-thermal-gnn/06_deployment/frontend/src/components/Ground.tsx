import { ThreeEvent } from "@react-three/fiber";
import { useScene } from "../store";
import { fromWorldPoint } from "../geom";

export default function Ground() {
  const dragMoveTo = useScene((s) => s.dragMoveTo);
  const drag = useScene((s) => s.drag);

  const onMove = (e: ThreeEvent<PointerEvent>) => {
    if (!drag) return;
    const [x, y] = fromWorldPoint(e.point);
    dragMoveTo(x, y);
  };

  return (
    <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.02, 0]} onPointerMove={onMove}>
      <planeGeometry args={[2000, 2000]} />
      <meshStandardMaterial
        color="#e7e2d4"
        polygonOffset
        polygonOffsetFactor={1}
        polygonOffsetUnits={1}
      />
    </mesh>
  );
}
