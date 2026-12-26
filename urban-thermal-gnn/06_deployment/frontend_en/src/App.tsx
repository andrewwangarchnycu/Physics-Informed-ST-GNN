import SceneCanvas from "./components/SceneCanvas";
import Sidebar from "./panels/Sidebar";
import SimPanel from "./panels/SimPanel";
import GAPanel from "./panels/GAPanel";

export default function App() {
  return (
    <div className="app">
      <SceneCanvas />
      <div className="overlay overlay-left">
        <Sidebar />
      </div>
      <div className="overlay overlay-right">
        <SimPanel />
        <GAPanel />
      </div>
    </div>
  );
}
