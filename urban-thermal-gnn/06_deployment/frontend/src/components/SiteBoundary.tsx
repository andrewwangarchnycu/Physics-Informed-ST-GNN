import { Line } from "@react-three/drei";
import { useScene } from "../store";
import { toWorld } from "../geom";
import DragHandle from "./DragHandle";

export default function SiteBoundary() {
  const site = useScene((s) => s.site);
  const removeSiteVertex = useScene((s) => s.removeSiteVertex);

  const pts = [...site, site[0]].map(([x, y]) => toWorld(x, y, 0.02));

  return (
    <group>
      <Line points={pts} color="#5eead4" lineWidth={2} />
      {site.map(([x, y], i) => (
        <DragHandle
          key={i}
          x={x}
          y={y}
          h={0.02}
          color="#5eead4"
          target={{ kind: "site_vertex", index: i }}
          onDoubleClick={() => removeSiteVertex(i)}
        />
      ))}
    </group>
  );
}
