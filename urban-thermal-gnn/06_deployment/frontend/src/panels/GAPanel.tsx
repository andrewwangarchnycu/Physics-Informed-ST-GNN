import { useState } from "react";
import { LineChart, Line, ScatterChart, Scatter, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from "recharts";
import { useScene } from "../store";
import { simSocket } from "../ws";
import { buildOptimizePayload } from "../payload";
import { runUtciPredict } from "../actions";
import { WIND_SPEED_MIN, WIND_SPEED_MAX, compassLabel } from "../constants";
import { PATH_METRICS, PATH_METRIC_LABELS } from "../types";
import type { GAProgress, ParetoDesign, PathMetric } from "../types";

const PATH_METRIC_COLORS: Record<PathMetric, string> = {
  phi_penalty: "#f472b6",
  peak_utci: "#f87171",
  mean_utci_path: "#fb923c",
  exceedance_ratio: "#a78bfa",
};

// 0 pareto designs after a completed run isn't a crash — it means NSGA-II
// never found a feasible individual within n_gen (verified empirically:
// plain rect-mode with 3 buildings needs ~10 generations from random init
// to reach full feasibility; each advanced toggle stacks another
// simultaneous constraint, e.g. C5 building-overlap/C6 tree-collision get
// much harder with freeform's large shape_r_range, C7 path-avoid-buildings
// adds yet another). Surface the concrete, evidence-based fixes instead of
// a bare "failed".
function zeroFeasibleHint(cfg: {
  freeform: boolean;
  tower_enabled: boolean;
  path_freeform: boolean;
  path_avoid_buildings: boolean;
  path_objectives: PathMetric[];
}): string {
  const active: string[] = [];
  if (cfg.freeform) active.push("建築自由造型");
  if (cfg.tower_enabled) active.push("力體造型(塔樓)");
  if (cfg.path_freeform) active.push("路徑自由造型");
  if (cfg.path_avoid_buildings) active.push("路徑不可穿越建築");
  if (cfg.path_objectives.length > 1) active.push(`${cfg.path_objectives.length}個路徑目標`);

  const lines = [
    "最佳化完成但沒有可行解(Pareto解=0) — 不是程式錯誤,是世代數不夠讓GA演化出可行解。",
  ];
  if (active.length > 0) {
    lines.push(`目前同時開啟:${active.join("、")} — 進階選項疊加會讓限制式更難同時滿足。`);
  }
  lines.push("建議:世代數拉到50-100、族群數拉到40-60再試一次。");
  if (cfg.freeform) {
    lines.push("或縮小「造型半徑範圍」上限(例如從15m降到8-10m),初始可行機率會高很多。");
  }
  return lines.join(" ");
}

export default function GAPanel() {
  const site = useScene((s) => s.site);
  const path = useScene((s) => s.path);
  const usageZones = useScene((s) => s.usageZones);
  const ga = useScene((s) => s.ga);
  const setGaConfig = useScene((s) => s.setGaConfig);
  const setGaRunning = useScene((s) => s.setGaRunning);
  const pushGaProgress = useScene((s) => s.pushGaProgress);
  const setGaPareto = useScene((s) => s.setGaPareto);
  const setGaError = useScene((s) => s.setGaError);
  const resetGaLog = useScene((s) => s.resetGaLog);
  const applyParetoDesign = useScene((s) => s.applyParetoDesign);
  const [expandedIdx, setExpandedIdx] = useState<number | null>(null);

  const cfg = ga.config;

  const apply = (d: ParetoDesign) => {
    applyParetoDesign(d, 4.5);
    runUtciPredict();
  };

  const togglePathObjective = (m: PathMetric) => {
    const has = cfg.path_objectives.includes(m);
    setGaConfig({
      path_objectives: has ? cfg.path_objectives.filter((x) => x !== m) : [...cfg.path_objectives, m],
    });
  };

  const start = async () => {
    resetGaLog();
    setGaError(null);
    const payload = buildOptimizePayload(site, path, usageZones, cfg);
    const { id, result } = simSocket.optimize(payload, (p: GAProgress) => pushGaProgress(p));
    setGaRunning(true, id);
    try {
      const data = await result;
      const pareto = data.pareto_designs ?? [];
      setGaPareto(pareto);
      if (pareto.length === 0) {
        setGaError(zeroFeasibleHint(cfg));
      }
    } catch (e: any) {
      setGaError(e?.message ?? String(e));
    } finally {
      setGaRunning(false);
    }
  };

  const cancel = () => {
    if (ga.jobId) simSocket.cancel(ga.jobId);
    setGaRunning(false);
  };

  const latestFront = ga.log.length ? ga.log[ga.log.length - 1].pareto_front : [];
  const scatterData = latestFront.map((row) => ({
    utci: row[0],
    green: row[row.length - 1],
  }));

  return (
    <div className="panel ga-panel">
      <h3>NSGA-II 最佳化</h3>
      <div className="ga-config">
        <label>
          建築數
          <input type="number" min={1} max={8} value={cfg.n_buildings} onChange={(e) => setGaConfig({ n_buildings: Number(e.target.value) })} />
        </label>
        <label>
          樹木數
          <input type="number" min={0} max={20} value={cfg.n_trees} onChange={(e) => setGaConfig({ n_trees: Number(e.target.value) })} />
        </label>
        <label>
          族群數
          <input type="number" min={8} max={200} value={cfg.pop_size} onChange={(e) => setGaConfig({ pop_size: Number(e.target.value) })} />
        </label>
        <label>
          世代數
          <input type="number" min={1} max={300} value={cfg.n_gen} onChange={(e) => setGaConfig({ n_gen: Number(e.target.value) })} />
        </label>
        <label>
          建蔽率上限 (BCR)
          <input type="number" step={0.05} min={0.05} max={1} value={cfg.bcr_max}
            onChange={(e) => setGaConfig({ bcr_max: Number(e.target.value) })} />
        </label>
        <label>
          容積率上限 (FAR)
          <input type="number" step={0.1} min={0.1} value={cfg.far_max}
            onChange={(e) => setGaConfig({ far_max: Number(e.target.value) })} />
        </label>
        <label>
          退縮距離 (m)
          <input type="number" step={0.5} min={0} value={cfg.setback}
            onChange={(e) => setGaConfig({ setback: Number(e.target.value) })} />
        </label>
        <label>
          樹冠半徑範圍 (m)
          <div className="range-pair">
            <input type="number" step={0.5} min={0.5} value={cfg.tree_r_min}
              onChange={(e) => setGaConfig({ tree_r_min: Number(e.target.value) })} />
            <span>–</span>
            <input type="number" step={0.5} min={cfg.tree_r_min} value={cfg.tree_r_max}
              onChange={(e) => setGaConfig({ tree_r_max: Number(e.target.value) })} />
          </div>
        </label>
        <label>
          樹高範圍 (m)
          <div className="range-pair">
            <input type="number" step={0.5} min={1} value={cfg.tree_h_min}
              onChange={(e) => setGaConfig({ tree_h_min: Number(e.target.value) })} />
            <span>–</span>
            <input type="number" step={0.5} min={cfg.tree_h_min} value={cfg.tree_h_max}
              onChange={(e) => setGaConfig({ tree_h_max: Number(e.target.value) })} />
          </div>
        </label>
        <label>
          <input
            type="checkbox"
            checked={cfg.use_walkway}
            onChange={(e) => setGaConfig({ use_walkway: e.target.checked })}
          />
          納入行人路徑目標(需≥2點)
        </label>
        {cfg.use_walkway && (
          <div className="path-objectives">
            <span className="hint">路徑熱舒適指標(可複選,各自成獨立Pareto目標,非加權合併)</span>
            {PATH_METRICS.map((m) => (
              <label key={m} className="color-mode-toggle">
                <input
                  type="checkbox"
                  checked={cfg.path_objectives.includes(m)}
                  onChange={() => togglePathObjective(m)}
                />
                {PATH_METRIC_LABELS[m]}
              </label>
            ))}
          </div>
        )}
        <label>
          <input
            type="checkbox"
            checked={cfg.use_path_canopy}
            disabled={!cfg.use_walkway}
            onChange={(e) => setGaConfig({ use_path_canopy: e.target.checked })}
          />
          路徑加風雨走廊(頂蓋)
        </label>
        <label>
          外簷雨庇深度 (m,0=關閉)
          <input type="number" step={0.5} min={0} value={cfg.arcade_depth}
            onChange={(e) => setGaConfig({ arcade_depth: Number(e.target.value) })} />
        </label>
        <label>
          <input
            type="checkbox"
            checked={cfg.path_freeform}
            disabled={!cfg.use_walkway}
            onChange={(e) => setGaConfig({ path_freeform: e.target.checked })}
          />
          路徑自由造型最佳化(起訖點/必經點不變,中間彎折最佳化)
        </label>
        {cfg.use_walkway && cfg.path_freeform && (
          <>
            <label>
              每段插入控制點數
              <input type="number" min={1} max={8} value={cfg.n_path_verts}
                onChange={(e) => setGaConfig({ n_path_verts: Number(e.target.value) })} />
            </label>
            <label>
              彎折偏移範圍 (m)
              <div className="range-pair">
                <input type="number" step={0.5} value={cfg.path_offset_min}
                  onChange={(e) => setGaConfig({ path_offset_min: Number(e.target.value) })} />
                <span>–</span>
                <input type="number" step={0.5} value={cfg.path_offset_max}
                  onChange={(e) => setGaConfig({ path_offset_max: Number(e.target.value) })} />
              </div>
            </label>
            <label>
              <input
                type="checkbox"
                checked={cfg.path_avoid_buildings}
                onChange={(e) => setGaConfig({ path_avoid_buildings: e.target.checked })}
              />
              路徑不可穿越建築量體(碰撞檢查)
            </label>
          </>
        )}
        <label>
          <input
            type="checkbox"
            checked={cfg.freeform}
            onChange={(e) => setGaConfig({ freeform: e.target.checked })}
          />
          建築自由造型最佳化(星形多邊形,非矩形)
        </label>
        {cfg.freeform && (
          <>
            <label>
              造型控制點數
              <input type="number" min={4} max={16} value={cfg.n_shape_verts}
                onChange={(e) => setGaConfig({ n_shape_verts: Number(e.target.value) })} />
            </label>
            <label>
              造型半徑範圍 (m)
              <div className="range-pair">
                <input type="number" step={0.5} min={1} value={cfg.shape_r_min}
                  onChange={(e) => setGaConfig({ shape_r_min: Number(e.target.value) })} />
                <span>–</span>
                <input type="number" step={0.5} min={cfg.shape_r_min} value={cfg.shape_r_max}
                  onChange={(e) => setGaConfig({ shape_r_max: Number(e.target.value) })} />
              </div>
            </label>
          </>
        )}
        <label>
          <input
            type="checkbox"
            checked={cfg.tower_enabled}
            onChange={(e) => setGaConfig({ tower_enabled: e.target.checked })}
          />
          力體造型(裙樓+塔樓最佳化,無需重訓)
        </label>
        {cfg.tower_enabled && (
          <>
            <p className="hint path-objectives">
              塔樓與裙樓同中心,縮放裙樓輪廓為塔樓外形,疊加額外樓層 — 近似造型,非連續懸挑/斜切
            </p>
            <label>
              塔樓縮放比例
              <div className="range-pair">
                <input type="number" step={0.05} min={0.1} max={0.95} value={cfg.tower_scale_min}
                  onChange={(e) => setGaConfig({ tower_scale_min: Number(e.target.value) })} />
                <span>–</span>
                <input type="number" step={0.05} min={cfg.tower_scale_min} max={0.95} value={cfg.tower_scale_max}
                  onChange={(e) => setGaConfig({ tower_scale_max: Number(e.target.value) })} />
              </div>
            </label>
            <label>
              塔樓額外樓層
              <div className="range-pair">
                <input type="number" min={1} value={cfg.tower_extra_floor_min}
                  onChange={(e) => setGaConfig({ tower_extra_floor_min: Number(e.target.value) })} />
                <span>–</span>
                <input type="number" min={cfg.tower_extra_floor_min} value={cfg.tower_extra_floor_max}
                  onChange={(e) => setGaConfig({ tower_extra_floor_max: Number(e.target.value) })} />
              </div>
            </label>
          </>
        )}
        <label>
          <input
            type="checkbox"
            checked={cfg.use_wind_override}
            onChange={(e) => setGaConfig({ use_wind_override: e.target.checked })}
          />
          風速風向探索模式(what-if,全部量體套同一組風場)
        </label>
        {cfg.use_wind_override && (
          <>
            <label>
              風速 (m/s)
              <input type="number" step={0.1} min={WIND_SPEED_MIN} max={WIND_SPEED_MAX} value={cfg.wind_speed}
                onChange={(e) => setGaConfig({ wind_speed: Number(e.target.value) })} />
            </label>
            <label>
              風向: {cfg.wind_dir}° ({compassLabel(cfg.wind_dir)})
              <input type="range" min={0} max={359} value={cfg.wind_dir}
                onChange={(e) => setGaConfig({ wind_dir: Number(e.target.value) })} />
            </label>
          </>
        )}
      </div>

      {!ga.running ? (
        <button className="primary" onClick={start}>
          開始最佳化
        </button>
      ) : (
        <button className="danger" onClick={cancel}>
          取消
        </button>
      )}
      {ga.error && <div className="error">{ga.error}</div>}

      {ga.log.length > 0 && (
        <>
          <div className="chart-title">
            世代 {ga.log[ga.log.length - 1].generation}/{ga.log[ga.log.length - 1].n_gen} ｜ 可行解{" "}
            {ga.log[ga.log.length - 1].n_feasible} ｜ 最佳UTCI {ga.log[ga.log.length - 1].best_utci}°C
          </div>
          <ResponsiveContainer width="100%" height={120}>
            <LineChart data={ga.log}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="generation" stroke="#94a3b8" fontSize={10} />
              <YAxis stroke="#94a3b8" fontSize={10} />
              <Tooltip contentStyle={{ background: "#ffffff", border: "1px solid #e2e8f0", borderRadius: 10 }} />
              <Line type="monotone" dataKey="best_utci" stroke="#f97316" dot={false} name="最佳UTCI" />
            </LineChart>
          </ResponsiveContainer>
          {cfg.use_walkway &&
            cfg.path_objectives.map((m) => (
              <div key={m}>
                <div className="chart-title">最佳 {PATH_METRIC_LABELS[m]}</div>
                <ResponsiveContainer width="100%" height={90}>
                  <LineChart data={ga.log}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="generation" stroke="#94a3b8" fontSize={10} />
                    <YAxis stroke="#94a3b8" fontSize={10} />
                    <Tooltip contentStyle={{ background: "#ffffff", border: "1px solid #e2e8f0", borderRadius: 10 }} />
                    <Line
                      type="monotone"
                      dataKey={`best_${m}`}
                      stroke={PATH_METRIC_COLORS[m]}
                      dot={false}
                      name={PATH_METRIC_LABELS[m]}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            ))}
          <div className="chart-title">即時 Pareto 前緣 (UTCI vs 綠覆率)</div>
          <ResponsiveContainer width="100%" height={140}>
            <ScatterChart>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="utci" name="UTCI" stroke="#94a3b8" fontSize={10} />
              <YAxis dataKey="green" name="綠覆率" stroke="#94a3b8" fontSize={10} />
              <Tooltip contentStyle={{ background: "#ffffff", border: "1px solid #e2e8f0", borderRadius: 10 }} />
              <Scatter data={scatterData} fill="#0d9488" />
            </ScatterChart>
          </ResponsiveContainer>
        </>
      )}

      {ga.pareto.length > 0 && (
        <div className="pareto-list">
          <div className="section-head">
            <span>最終 Pareto 解 ({ga.pareto.length})</span>
          </div>
          {ga.pareto.slice(0, 12).map((d, i) => (
            <div key={i} className="pareto-entry">
              <div className="row">
                <span
                  className="row-label"
                  onClick={() => setExpandedIdx(expandedIdx === i ? null : i)}
                >
                  {expandedIdx === i ? "▾" : "▸"} UTCI {d.mean_utci}°C ｜ 綠覆 {(d.green_ratio * 100).toFixed(0)}%
                  {cfg.path_objectives
                    .map((m) => (d[m] !== undefined ? ` ｜ ${PATH_METRIC_LABELS[m]} ${d[m]!.toFixed(3)}` : ""))
                    .join("")}
                </span>
                <button onClick={() => apply(d)} title="套用並自動開始 UTCI 預測">
                  套用
                </button>
              </div>
              {expandedIdx === i && (
                <div className="pareto-detail">
                  <div>平均UTCI: {d.mean_utci}°C ｜ 綠覆率: {(d.green_ratio * 100).toFixed(1)}%</div>
                  {cfg.path_objectives.map(
                    (m) =>
                      d[m] !== undefined && (
                        <div key={m}>
                          {PATH_METRIC_LABELS[m]}: {d[m]!.toFixed(4)}
                        </div>
                      )
                  )}
                  <div>容積率(FAR): {d.far} ｜ 建蔽率(BCR): {d.bcr} ｜ 違規量: {d.violation}</div>
                  <div>建築數: {d.design.buildings.length} ｜ 樹木數: {d.design.trees.length}</div>
                  {d.design.buildings.map((b, bi) => (
                    <div key={bi} className="hint">
                      量體{bi + 1}: {b.floors}層
                      {b.radii
                        ? ` ｜ 自由造型(${b.radii.length}控制點, 半徑 ${Math.min(...b.radii).toFixed(1)}–${Math.max(...b.radii).toFixed(1)}m)`
                        : ` ｜ ${b.w.toFixed(1)}×${b.d.toFixed(1)}m, 旋轉${b.rot.toFixed(0)}°`}
                    </div>
                  ))}
                  {d.design.path && (
                    <div className="hint">路徑: {d.design.path.length}點(自由造型最佳化)</div>
                  )}
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
