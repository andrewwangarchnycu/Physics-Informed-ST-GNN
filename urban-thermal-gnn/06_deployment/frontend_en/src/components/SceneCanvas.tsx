import { useEffect, useRef } from "react";
import { Canvas, useThree } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import { useScene } from "../store";
import Ground from "./Ground";
import SiteBoundary from "./SiteBoundary";
import Buildings from "./Buildings";
import Trees from "./Trees";
import MaterialZones from "./MaterialZones";
import UsageZones from "./UsageZones";
import PedestrianPath from "./PedestrianPath";
import Heatmap from "./Heatmap";
import HeatmapField from "./HeatmapField";
import Compass from "./Compass";

// Repositions the camera to a north-up bird's-eye view on demand (see
// store.cameraResetToken). Under toWorld's (x, h, -y) convention (world Z
// = -site.y, i.e. +worldZ = south — see geom.ts), a camera offset toward
// +worldZ (south) from its target, looking back north-and-down, gives
// BOTH screen-right = world +X = east AND screen-up = world -Z = north
// simultaneously (verified via the camera basis cross-product: xAxis =
// cross(worldUp, camera.position-target) comes out world+X only when the
// vertical camera's tiny horizontal offset is toward +worldZ). The
// opposite offset (-worldZ) gives north-up but WEST on the right — this
// sign is load-bearing, not arbitrary. Slightly off-vertical (not
// perfectly overhead) to avoid the OrbitControls polar-angle singularity
// straight down, which would make screen-up ambiguous.
function CameraController({ controlsRef }: { controlsRef: React.RefObject<any> }) {
  const camera = useThree((s) => s.camera);
  const site = useScene((s) => s.site);
  const token = useScene((s) => s.cameraResetToken);

  useEffect(() => {
    if (token === 0) return;
    const xs = site.map((p) => p[0]);
    const ys = site.map((p) => p[1]);
    const cx = (Math.min(...xs) + Math.max(...xs)) / 2;
    const cy = (Math.min(...ys) + Math.max(...ys)) / 2;
    const size = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys), 20);
    const targetWorldZ = -cy;

    camera.position.set(cx, size * 1.3, targetWorldZ + size * 0.15);
    const controls = controlsRef.current;
    if (controls) {
      controls.target.set(cx, 0, targetWorldZ);
      controls.update();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [token]);

  return null;
}

export default function SceneCanvas() {
  const drag = useScene((s) => s.drag);
  const setDrag = useScene((s) => s.setDrag);
  const selectBuilding = useScene((s) => s.selectBuilding);
  const heatmapStyle = useScene((s) => s.sim.heatmapStyle);
  const showGrid = useScene((s) => s.showGrid);
  const controlsRef = useRef<any>(null);

  useEffect(() => {
    const up = () => setDrag(null);
    window.addEventListener("pointerup", up);
    return () => window.removeEventListener("pointerup", up);
  }, [setDrag]);

  return (
    <Canvas
      shadows
      camera={{ position: [70, 70, 30], fov: 45, near: 0.1, far: 3000 }}
      onPointerMissed={() => selectBuilding(null)}
    >
      <color attach="background" args={["#dcebf3"]} />
      <hemisphereLight intensity={0.9} groundColor="#cbd9c9" />
      <directionalLight position={[60, 100, 40]} intensity={1.15} castShadow />
      <Ground />
      <Compass />
      <SiteBoundary />
      <Buildings />
      <Trees />
      <MaterialZones />
      <UsageZones />
      <PedestrianPath />
      {heatmapStyle === "field" ? <HeatmapField /> : <Heatmap />}
      {showGrid && <gridHelper args={[400, 100, "#b6c4cc", "#d3e0e6"]} />}
      <CameraController controlsRef={controlsRef} />
      <OrbitControls ref={controlsRef} enabled={!drag} makeDefault target={[40, 0, -40]} />
    </Canvas>
  );
}
