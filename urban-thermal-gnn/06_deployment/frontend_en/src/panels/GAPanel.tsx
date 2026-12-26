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
  if (cfg.freeform) active.push("free-form buildings");
  if (cfg.tower_enabled) active.push("tower massing");
  if (cfg.path_freeform) active.push("free-form path");
  if (cfg.path_avoid_buildings) active.push("path avoids buildings");
  if (cfg.path_objectives.length > 1) active.push(`${cfg.path_objectives.length} path objectives`);

  const lines = [
    "Optimisation finished with no feasible design (0 Pareto solutions). This is not a bug: there were too few generations for the GA to reach a feasible design.",
  ];
  if (active.length > 0) {
    lines.push(`Currently enabled: ${active.join(", ")}. Combining advanced options makes the constraints harder to satisfy together.`);
  }
  lines.push("Suggestion: raise generations to 50–100 and population to 40–60, then try again.");
  if (cfg.freeform) {
    lines.push("Or lower the upper bound of “Form radius range” (e.g. from 15 m to 8–10 m); the initial designs are then much more likely to be feasible.");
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
      <h3>NSGA-II Optimisation</h3>
      <div className="ga-config">
        <label>
          Buildings
          <input type="number" min={1} max={8} value={cfg.n_buildings} onChange={(e) => setGaConfig({ n_buildings: Number(e.target.value) })} />
        </label>
        <label>
          Trees
          <input type="number" min={0} max={20} value={cfg.n_trees} onChange={(e) => setGaConfig({ n_trees: Number(e.target.value) })} />
        </label>
        <label>
          Population
          <input type="number" min={8} max={200} value={cfg.pop_size} onChange={(e) => setGaConfig({ pop_size: Number(e.target.value) })} />
        </label>
        <label>
          Generations
          <input type="number" min={1} max={300} value={cfg.n_gen} onChange={(e) => setGaConfig({ n_gen: Number(e.target.value) })} />
        </label>
        <label>
          Max site coverage (BCR)
          <input type="number" step={0.05} min={0.05} max={1} value={cfg.bcr_max}
            onChange={(e) => setGaConfig({ bcr_max: Number(e.target.value) })} />
        </label>
        <label>
          Max floor area ratio (FAR)
          <input type="number" step={0.1} min={0.1} value={cfg.far_max}
            onChange={(e) => setGaConfig({ far_max: Number(e.target.value) })} />
        </label>
        <label>
          Setback (m)
          <input type="number" step={0.5} min={0} value={cfg.setback}
            onChange={(e) => setGaConfig({ setback: Number(e.target.value) })} />
        </label>
        <label>
          Crown radius range (m)
          <div className="range-pair">
            <input type="number" step={0.5} min={0.5} value={cfg.tree_r_min}
              onChange={(e) => setGaConfig({ tree_r_min: Number(e.target.value) })} />
            <span>–</span>
            <input type="number" step={0.5} min={cfg.tree_r_min} value={cfg.tree_r_max}
              onChange={(e) => setGaConfig({ tree_r_max: Number(e.target.value) })} />
          </div>
        </label>
        <label>
          Tree height range (m)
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
          Include pedestrian path objectives (needs ≥2 points)
        </label>
        {cfg.use_walkway && (
          <div className="path-objectives">
            <span className="hint">Path thermal comfort metrics (multi-select; each is a separate Pareto objective, not a weighted sum)</span>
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
          Add covered walkway to path (canopy)
        </label>
        <label>
          Ground-floor awning depth (m, 0 = off)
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
          Free-form path optimisation (endpoints and waypoints fixed; bends optimised)
        </label>
        {cfg.use_walkway && cfg.path_freeform && (
          <>
            <label>
              Control points per segment
              <input type="number" min={1} max={8} value={cfg.n_path_verts}
                onChange={(e) => setGaConfig({ n_path_verts: Number(e.target.value) })} />
            </label>
            <label>
              Bend offset range (m)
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
              Path may not cross buildings (collision check)
            </label>
          </>
        )}
        <label>
          <input
            type="checkbox"
            checked={cfg.freeform}
            onChange={(e) => setGaConfig({ freeform: e.target.checked })}
          />
          Free-form building optimisation (star polygon, not rectangle)
        </label>
        {cfg.freeform && (
          <>
            <label>
              Form control points
              <input type="number" min={4} max={16} value={cfg.n_shape_verts}
                onChange={(e) => setGaConfig({ n_shape_verts: Number(e.target.value) })} />
            </label>
            <label>
              Form radius range (m)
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
          Tower massing (podium + tower optimisation, no retraining)
        </label>
        {cfg.tower_enabled && (
          <>
            <p className="hint path-objectives">
              The tower shares the podium's centre and is a scaled copy of its outline with extra floors stacked on top: an approximation, not continuous cantilevers or chamfers.
            </p>
            <label>
              Tower scale
              <div className="range-pair">
                <input type="number" step={0.05} min={0.1} max={0.95} value={cfg.tower_scale_min}
                  onChange={(e) => setGaConfig({ tower_scale_min: Number(e.target.value) })} />
                <span>–</span>
                <input type="number" step={0.05} min={cfg.tower_scale_min} max={0.95} value={cfg.tower_scale_max}
                  onChange={(e) => setGaConfig({ tower_scale_max: Number(e.target.value) })} />
              </div>
            </label>
            <label>
              Tower extra floors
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
          Wind what-if mode (same wind field for all designs)
        </label>
        {cfg.use_wind_override && (
          <>
            <label>
              Wind speed (m/s)
              <input type="number" step={0.1} min={WIND_SPEED_MIN} max={WIND_SPEED_MAX} value={cfg.wind_speed}
                onChange={(e) => setGaConfig({ wind_speed: Number(e.target.value) })} />
            </label>
            <label>
              Wind direction: {cfg.wind_dir}° ({compassLabel(cfg.wind_dir)})
              <input type="range" min={0} max={359} value={cfg.wind_dir}
                onChange={(e) => setGaConfig({ wind_dir: Number(e.target.value) })} />
            </label>
          </>
        )}
      </div>

      {!ga.running ? (
        <button className="primary" onClick={start}>
          Start optimisation
        </button>
      ) : (
        <button className="danger" onClick={cancel}>
          Cancel
        </button>
      )}
      {ga.error && <div className="error">{ga.error}</div>}

      {ga.log.length > 0 && (
        <>
          <div className="chart-title">
            Generation {ga.log[ga.log.length - 1].generation}/{ga.log[ga.log.length - 1].n_gen} | feasible{" "}
            {ga.log[ga.log.length - 1].n_feasible} | best UTCI {ga.log[ga.log.length - 1].best_utci}°C
          </div>
          <ResponsiveContainer width="100%" height={120}>
            <LineChart data={ga.log}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="generation" stroke="#94a3b8" fontSize={10} />
              <YAxis stroke="#94a3b8" fontSize={10} />
              <Tooltip contentStyle={{ background: "#ffffff", border: "1px solid #e2e8f0", borderRadius: 10 }} />
              <Line type="monotone" dataKey="best_utci" stroke="#f97316" dot={false} name="Best UTCI" />
            </LineChart>
          </ResponsiveContainer>
          {cfg.use_walkway &&
            cfg.path_objectives.map((m) => (
              <div key={m}>
                <div className="chart-title">Best {PATH_METRIC_LABELS[m]}</div>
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
          <div className="chart-title">Live Pareto front (UTCI vs green cover)</div>
          <ResponsiveContainer width="100%" height={140}>
            <ScatterChart>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="utci" name="UTCI" stroke="#94a3b8" fontSize={10} />
              <YAxis dataKey="green" name="Green cover" stroke="#94a3b8" fontSize={10} />
              <Tooltip contentStyle={{ background: "#ffffff", border: "1px solid #e2e8f0", borderRadius: 10 }} />
              <Scatter data={scatterData} fill="#0d9488" />
            </ScatterChart>
          </ResponsiveContainer>
        </>
      )}

      {ga.pareto.length > 0 && (
        <div className="pareto-list">
          <div className="section-head">
            <span>Final Pareto designs ({ga.pareto.length})</span>
          </div>
          {ga.pareto.slice(0, 12).map((d, i) => (
            <div key={i} className="pareto-entry">
              <div className="row">
                <span
                  className="row-label"
                  onClick={() => setExpandedIdx(expandedIdx === i ? null : i)}
                >
                  {expandedIdx === i ? "▾" : "▸"} UTCI {d.mean_utci}°C | green {(d.green_ratio * 100).toFixed(0)}%
                  {cfg.path_objectives
                    .map((m) => (d[m] !== undefined ? ` | ${PATH_METRIC_LABELS[m]} ${d[m]!.toFixed(3)}` : ""))
                    .join("")}
                </span>
                <button onClick={() => apply(d)} title="Apply and run UTCI prediction">
                  Apply
                </button>
              </div>
              {expandedIdx === i && (
                <div className="pareto-detail">
                  <div>Mean UTCI: {d.mean_utci}°C | Green cover: {(d.green_ratio * 100).toFixed(1)}%</div>
                  {cfg.path_objectives.map(
                    (m) =>
                      d[m] !== undefined && (
                        <div key={m}>
                          {PATH_METRIC_LABELS[m]}: {d[m]!.toFixed(4)}
                        </div>
                      )
                  )}
                  <div>FAR: {d.far} | BCR: {d.bcr} | Violation: {d.violation}</div>
                  <div>Buildings: {d.design.buildings.length} | Trees: {d.design.trees.length}</div>
                  {d.design.buildings.map((b, bi) => (
                    <div key={bi} className="hint">
                      Building {bi + 1}: {b.floors} floors
                      {b.radii
                        ? ` | free-form (${b.radii.length} control points, radius ${Math.min(...b.radii).toFixed(1)}–${Math.max(...b.radii).toFixed(1)}m)`
                        : ` | ${b.w.toFixed(1)}×${b.d.toFixed(1)}m, rotation ${b.rot.toFixed(0)}°`}
                    </div>
                  ))}
                  {d.design.path && (
                    <div className="hint">Path: {d.design.path.length} points (free-form optimised)</div>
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
