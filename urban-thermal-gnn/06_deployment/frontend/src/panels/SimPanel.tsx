import { useScene } from "../store";
import { runUtciPredict } from "../actions";
import { computeAutoStops, RAMP } from "../colorScale";
import { WIND_SPEED_MIN, WIND_SPEED_MAX, compassLabel } from "../constants";
import type { SimResult } from "../types";

const MONTHS = ["1月", "2月", "3月", "4月", "5月", "6月", "7月", "8月", "9月", "10月", "11月", "12月"];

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
      <h3>V5 熱舒適模擬 (UTCI)</h3>
      <button className="primary" onClick={runUtciPredict} disabled={sim.running}>
        {sim.running ? "運算中…" : "開始 UTCI 預測"}
      </button>
      {sim.error && <div className="error">{sim.error}</div>}

      <label>
        月份: {MONTHS[sim.month - 1]}
        <input
          type="range"
          min={1}
          max={12}
          value={sim.month}
          onChange={(e) => setMonth(Number(e.target.value))}
        />
      </label>
      <p className="hint">變更月份需重新按「開始 UTCI 預測」</p>

      <label>
        時間: {currentHour}:00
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
          風速風向探索模式(what-if,取代當日真實風場)
        </label>
        {windOverride.enabled && (
          <>
            <label>
              風速: {windOverride.speed.toFixed(1)} m/s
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
              風向: {windOverride.dir.toFixed(0)}° ({compassLabel(windOverride.dir)})
              <input
                type="range"
                min={0}
                max={359}
                value={windOverride.dir}
                onChange={(e) => setWindOverrideDir(Number(e.target.value))}
              />
            </label>
            <p className="hint">
              範圍對齊訓練資料實際風速分佈(CWB六至八月觀測0-8 m/s);氣溫/濕度/日射仍用當月真實EPW資料,只有風被替換,兩者非同一天真實組合。
            </p>
          </>
        )}
      </div>

      <div className="mode-switch-row">
        <span className="mode-switch-label">顯示模式</span>
        <div className="mode-switch">
          <button
            className={sim.heatmapStyle === "points" ? "active" : ""}
            onClick={() => setHeatmapStyle("points")}
          >
            感測點
          </button>
          <button
            className={sim.heatmapStyle === "field" ? "active" : ""}
            onClick={() => setHeatmapStyle("field")}
          >
            熱力圖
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
            自動縮放色階(放大當下時刻的空間差異,例如遮蔭降溫)
          </label>
          {sim.colorMode === "auto" && <AutoRangeLegend result={sim.result} hourIdx={sim.hourIdx} />}
          <div className="legend-row">
            <span style={{ background: "#2196f3" }} /> 涼 &lt;22°C
            <span style={{ background: "#4caf50" }} /> 舒適
            <span style={{ background: "#ffeb3b" }} /> 30°C
            <span style={{ background: "#ff9800" }} /> 38°C
            <span style={{ background: "#d32f2f" }} /> 熱 &gt;50°C
          </div>
          <div>
            平均 UTCI: {sim.result.summary.mean_utci}°C ｜ 最高: {sim.result.summary.max_utci}°C ｜
            感測點: {sim.result.sensor_pts.length}
          </div>
          {sim.result.summary.mean_utci_weighted !== sim.result.summary.mean_utci && (
            <div className="hint">使用強度加權平均 UTCI: {sim.result.summary.mean_utci_weighted}°C</div>
          )}
        </div>
      )}
    </div>
  );
}
