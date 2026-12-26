import { useScene } from "./store";
import { simSocket } from "./ws";
import { buildPredictPayload } from "./payload";

// Shared with SimPanel's predict button — factored out so other flows
// (e.g. GAPanel's "apply Pareto design") can trigger the same UTCI
// prediction against whatever is currently in the store, without
// duplicating the payload-build / store-update sequence.
export async function runUtciPredict(): Promise<void> {
  const s = useScene.getState();
  s.setSimRunning(true);
  s.setSimError(null);
  try {
    const payload = buildPredictPayload(
      s.site, s.buildings, s.trees, s.materialZones, s.sim.month, s.path, s.pathCanopy, s.windOverride, s.usageZones
    );
    const data = await simSocket.predict(payload);
    useScene.getState().setSimResult(data);
  } catch (e: any) {
    useScene.getState().setSimError(e?.message ?? String(e));
  }
}
