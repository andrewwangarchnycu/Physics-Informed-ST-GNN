import { useScene } from "../store";
import { runUtciPredict } from "../actions";
import { computeAutoStops, RAMP } from "../colorScale";
import { WIND_SPEED_MIN, WIND_SPEED_MAX, compassLabel } from "../constants";
import type { SimResult } from "../types";

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

function AutoRangeLegend({ result, hourIdx }: { result: SimResult; hourIdx: number }) {
  const col = result.utci_all.map((row) => row[hourIdx]).filter((v) => v !== undefined);
  const { lo, hi } = computeAutoStops(col);
  return (
    <div className="legend-row auto-legend">
      <span>{lo.toFixed(1)}°C</span>
      <div
        className="ramp-bar"
        style={{ background: `linear-gradient(90deg, ${RAMP.join(",")})` }}
      />
      <span>{hi.toFixed(1)}°C</span>
    </div>
  );
}

export default function SimPanel() {
  const sim = useScene((s) => s.sim);
  const setHourIdx = useScene((s) => s.setHourIdx);
  const setMonth = useScene((s) => s.setMonth);
  const setColorMode = useScene((s) => s.setColorMode);
  const setHeatmapStyle = useScene((s) => s.setHeatmapStyle);
  const windOverride = useScene((s) => s.windOverride);
  const setWindOverrideEnabled = useScene((s) => s.setWindOverrideEnabled);
  const setWindOverrideSpeed = useScene((s) => s.setWindOverrideSpeed);
  const setWindOverrideDir = useScene((s) => s.setWindOverrideDir);

  const hours = sim.result?.hours ?? Array.from({ length: 11 }, (_, i) => 8 + i);
  const currentHour = hours[sim.hourIdx] ?? hours[0];

  return (
    <div className="panel sim-panel">
      <h3>V5 Thermal Comfort Simulation (UTCI)</h3>
      <button className="primary" onClick={runUtciPredict} disabled={sim.running}>
        {sim.running ? "Running…" : "Run UTCI prediction"}
      </button>
      {sim.error && <div className="error">{sim.error}</div>}

      <label>
        Month: {MONTHS[sim.month - 1]}
        <input
          type="range"
          min={1}
          max={12}
          value={sim.month}
          onChange={(e) => setMonth(Number(e.target.value))}
        />
      </label>
      <p className="hint">After changing the month, press “Run UTCI prediction” again</p>

      <label>
        Time: {currentHour}:00
        <input
          type="range"
          min={0}
          max={hours.length - 1}
          value={sim.hourIdx}
          onChange={(e) => setHourIdx(Number(e.target.value))}
        />
      </label>

      <div className="section">
        <label className="color-mode-toggle">
          <input
            type="checkbox"
            checked={windOverride.enabled}
            onChange={(e) => setWindOverrideEnabled(e.target.checked)}
          />
          Wind what-if mode (replaces the day's real wind field)
        </label>
        {windOverride.enabled && (
          <>
            <label>
              Wind speed: {windOverride.speed.toFixed(1)} m/s
              <input
                type="range"
                min={WIND_SPEED_MIN}
                max={WIND_SPEED_MAX}
                step={0.1}
                value={windOverride.speed}
                onChange={(e) => setWindOverrideSpeed(Number(e.target.value))}
              />
            </label>
            <label>
              Wind direction: {windOverride.dir.toFixed(0)}° ({compassLabel(windOverride.dir)})
              <input
                type="range"
                min={0}
                max={359}
                value={windOverride.dir}
                onChange={(e) => setWindOverrideDir(Number(e.target.value))}
              />
            </label>
            <p className="hint">
              Range matches the training data's wind distribution (CWB Jun–Aug observations, 0–8 m/s). Air temperature, humidity and solar radiation still come from the month's real EPW data; only wind is replaced, so the combination is not a real observed day.
            </p>
          </>
        )}
      </div>

      <div className="mode-switch-row">
        <span className="mode-switch-label">Display</span>
        <div className="mode-switch">
          <button
            className={sim.heatmapStyle === "points" ? "active" : ""}
            onClick={() => setHeatmapStyle("points")}
          >
            Points
          </button>
          <button
            className={sim.heatmapStyle === "field" ? "active" : ""}
            onClick={() => setHeatmapStyle("field")}
          >
            Heatmap
          </button>
        </div>
      </div>

      {sim.result && (
        <div className="legend">
          <label className="color-mode-toggle">
            <input
              type="checkbox"
              checked={sim.colorMode === "auto"}
              onChange={(e) => setColorMode(e.target.checked ? "auto" : "absolute")}
            />
            Auto-scale colours (emphasise spatial differences at this hour, e.g. shade cooling)
          </label>
          {sim.colorMode === "auto" && <AutoRangeLegend result={sim.result} hourIdx={sim.hourIdx} />}
          <div className="legend-row">
            <span style={{ background: "#2196f3" }} /> Cool &lt;22°C
            <span style={{ background: "#4caf50" }} /> Comfortable
            <span style={{ background: "#ffeb3b" }} /> 30°C
            <span style={{ background: "#ff9800" }} /> 38°C
            <span style={{ background: "#d32f2f" }} /> Hot &gt;50°C
          </div>
          <div>
            Mean UTCI: {sim.result.summary.mean_utci}°C | Max: {sim.result.summary.max_utci}°C |
            Sensor points: {sim.result.sensor_pts.length}
          </div>
          {sim.result.summary.mean_utci_weighted !== sim.result.summary.mean_utci && (
            <div className="hint">Usage-weighted mean UTCI: {sim.result.summary.mean_utci_weighted}°C</div>
          )}
        </div>
      )}
    </div>
  );
}
