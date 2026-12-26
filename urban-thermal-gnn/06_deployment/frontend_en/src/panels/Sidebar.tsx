import { useRef, useState } from "react";
import { useScene } from "../store";
import { MATERIALS } from "../types";
import { polygonArea } from "../geom";
import { clearCudaCache, exportScene3dm, importOsm, importScene3dm } from "../fileIO";

export default function Sidebar() {
  const site = useScene((s) => s.site);
  const addSiteVertex = useScene((s) => s.addSiteVertex);
  const showGrid = useScene((s) => s.showGrid);
  const setShowGrid = useScene((s) => s.setShowGrid);
  const resetCameraNorthUp = useScene((s) => s.resetCameraNorthUp);
  const buildings = useScene((s) => s.buildings);
  const selectedBuildingId = useScene((s) => s.selectedBuildingId);
  const selectBuilding = useScene((s) => s.selectBuilding);
  const addBuilding = useScene((s) => s.addBuilding);
  const removeBuilding = useScene((s) => s.removeBuilding);
  const setBuildingFloors = useScene((s) => s.setBuildingFloors);
  const addBuildingVertex = useScene((s) => s.addBuildingVertex);
  const setBuildingArcade = useScene((s) => s.setBuildingArcade);
  const setBuildingArcadeDepth = useScene((s) => s.setBuildingArcadeDepth);

  const trees = useScene((s) => s.trees);
  const addTree = useScene((s) => s.addTree);
  const removeTree = useScene((s) => s.removeTree);
  const setTreeRadius = useScene((s) => s.setTreeRadius);
  const setTreeHeight = useScene((s) => s.setTreeHeight);

  const zones = useScene((s) => s.materialZones);
  const addMaterialZone = useScene((s) => s.addMaterialZone);
  const removeMaterialZone = useScene((s) => s.removeMaterialZone);
  const setZoneMaterial = useScene((s) => s.setZoneMaterial);
  const addZoneVertex = useScene((s) => s.addZoneVertex);

  const usageZones = useScene((s) => s.usageZones);
  const addUsageZone = useScene((s) => s.addUsageZone);
  const removeUsageZone = useScene((s) => s.removeUsageZone);
  const setUsageZoneWeight = useScene((s) => s.setUsageZoneWeight);
  const addUsageZoneVertex = useScene((s) => s.addUsageZoneVertex);

  const path = useScene((s) => s.path);
  const clearPath = useScene((s) => s.clearPath);
  const pathCanopy = useScene((s) => s.pathCanopy);
  const setPathCanopyEnabled = useScene((s) => s.setPathCanopyEnabled);
  const setPathCanopyWidth = useScene((s) => s.setPathCanopyWidth);

  const importRhino3dm = useScene((s) => s.importRhino3dm);
  const importOsmResult = useScene((s) => s.importOsmResult);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [ioStatus, setIoStatus] = useState<string | null>(null);
  const [ioBusy, setIoBusy] = useState(false);
  const [osmLat, setOsmLat] = useState(25.0330);
  const [osmLon, setOsmLon] = useState(121.5654);
  const [osmRadius, setOsmRadius] = useState(100);
  const [cacheStatus, setCacheStatus] = useState<string | null>(null);

  const handleClearCudaCache = async () => {
    setCacheStatus("Clearing…");
    try {
      const r = await clearCudaCache();
      setCacheStatus(
        r.device !== "cuda"
          ? "Running on CPU; no GPU cache to clear"
          : `Cleared, freed ${r.freed_mb?.toFixed(0)} MB (${r.reserved_before_mb?.toFixed(0)}→${r.reserved_after_mb?.toFixed(0)}MB)`
      );
    } catch (e: any) {
      setCacheStatus(`Failed: ${e?.message ?? e}`);
    }
  };

  const handleExport3dm = async () => {
    setIoBusy(true);
    setIoStatus(null);
    try {
      await exportScene3dm(site, buildings, trees);
      setIoStatus("Exported scene.3dm");
    } catch (e: any) {
      setIoStatus(`Export failed: ${e?.message ?? e}`);
    } finally {
      setIoBusy(false);
    }
  };

  const handleImport3dmFile = async (file: File) => {
    setIoBusy(true);
    setIoStatus(null);
    try {
      const r = await importScene3dm(file);
      importRhino3dm(r);
      const warn = r.warnings.length ? ` (${r.warnings.length} warnings: ${r.warnings[0]})` : "";
      setIoStatus(`Imported ${r.buildings.length} buildings / ${r.trees.length} trees${warn}`);
    } catch (e: any) {
      setIoStatus(`Import failed: ${e?.message ?? e}`);
    } finally {
      setIoBusy(false);
    }
  };

  const handleOsmImport = async () => {
    setIoBusy(true);
    setIoStatus(null);
    try {
      const r = await importOsm(osmLat, osmLon, osmRadius);
      importOsmResult(r);
      setIoStatus(`OSM import: ${r.n_buildings} buildings / ${r.n_material_zones} material zones / ${r.n_roads} roads`);
    } catch (e: any) {
      setIoStatus(`OSM import failed: ${e?.message ?? e}`);
    } finally {
      setIoBusy(false);
    }
  };

  const siteArea = polygonArea(site);
  const buildingAreas = buildings.map((b) => polygonArea(b.footprint));
  const totalFootprint = buildingAreas.reduce((a, x) => a + x, 0);
  const totalGFA = buildings.reduce((a, b, i) => a + buildingAreas[i] * b.floors, 0);
  const siteBCR = siteArea > 0 ? totalFootprint / siteArea : 0;
  const siteFAR = siteArea > 0 ? totalGFA / siteArea : 0;

  return (
    <div className="panel sidebar">
      <h3>Site and Massing</h3>
      <p className="hint">Drag control points to edit; double-click a point to delete it</p>

      <label className="color-mode-toggle">
        <input type="checkbox" checked={showGrid} onChange={(e) => setShowGrid(e.target.checked)} />
        Show ground grid (turn off if it flickers)
      </label>
      <button onClick={resetCameraNorthUp} title="Switch to a north-up top view for comparison with real maps">
        North-up top view
      </button>
      <button onClick={handleClearCudaCache} title="Release PyTorch GPU cache (try this on CUDA out-of-memory before restarting the server)">
        Clear GPU cache
      </button>
      {cacheStatus && <p className="hint">{cacheStatus}</p>}

      <div className="section">
        <div className="section-head">
          <span>Site boundary ({site.length} pts)</span>
          <button onClick={addSiteVertex} title="Add a control point on the longest edge">
            +Vertex
          </button>
        </div>
      </div>

      <div className="section">
        <div className="section-head">
          <span>File import / export</span>
        </div>
        <div className="row">
          <button disabled={ioBusy} onClick={handleExport3dm}>
            Export .3dm
          </button>
          <button disabled={ioBusy} onClick={() => fileInputRef.current?.click()}>
            Import .3dm
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept=".3dm"
            style={{ display: "none" }}
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) handleImport3dmFile(file);
              e.target.value = "";
            }}
          />
        </div>
        <p className="hint">
          Imports are added (existing massing is kept). Any Rhino geometry is reduced to one footprint polygon plus height; curved or cantilevered forms are approximated.
        </p>
        <div className="row">
          <input type="number" step={0.0001} value={osmLat} title="Latitude" placeholder="Latitude"
            onChange={(e) => setOsmLat(Number(e.target.value))} />
          <input type="number" step={0.0001} value={osmLon} title="Longitude" placeholder="Longitude"
            onChange={(e) => setOsmLon(Number(e.target.value))} />
          <input type="number" step={10} min={20} max={500} value={osmRadius} title="Radius (m)" placeholder="Radius (m)"
            onChange={(e) => setOsmRadius(Number(e.target.value))} />
        </div>
        <button disabled={ioBusy} onClick={handleOsmImport}>
          Import real OSM buildings / roads
        </button>
        {ioStatus && <p className="hint">{ioStatus}</p>}
      </div>

      <div className="section">
        <div className="section-head">
          <span>Buildings ({buildings.length})</span>
          <button onClick={addBuilding}>+ Add building</button>
        </div>
        <p className="hint">
          Site coverage (BCR) {(siteBCR * 100).toFixed(1)}% · Floor area ratio (FAR) {siteFAR.toFixed(2)}
          {" "}(site {siteArea.toFixed(0)} m² · footprint {totalFootprint.toFixed(0)} m² · GFA {totalGFA.toFixed(0)} m²)
        </p>
        {buildings.map((b, i) => (
          <div key={b.id}>
            <div className={"row" + (b.id === selectedBuildingId ? " row-selected" : "")}>
              <span onClick={() => selectBuilding(b.id)} className="row-label">
                {b.id.slice(0, 8)} · {b.height.toFixed(1)}m · {buildingAreas[i].toFixed(0)}m²
                {" "}· BCR {siteArea > 0 ? ((buildingAreas[i] / siteArea) * 100).toFixed(1) : "0.0"}%
                {" "}· FAR {siteArea > 0 ? ((buildingAreas[i] * b.floors) / siteArea).toFixed(2) : "0.00"}
              </span>
              <input
                type="number"
                min={1}
                value={b.floors}
                onChange={(e) => setBuildingFloors(b.id, Number(e.target.value))}
                title="Floors"
              />
              <button onClick={() => addBuildingVertex(b.id)} title="Add a control point on the longest edge">
                +Vertex
              </button>
              <button onClick={() => removeBuilding(b.id)} className="danger">
                Delete
              </button>
            </div>
            {b.id === selectedBuildingId && (
              <div className="row sub-row">
                <label className="color-mode-toggle">
                  <input
                    type="checkbox"
                    checked={b.arcadeEnabled}
                    onChange={(e) => setBuildingArcade(b.id, e.target.checked)}
                  />
                  Ground-floor awning
                </label>
                <input
                  type="number"
                  step={0.5}
                  min={0.5}
                  value={b.arcadeDepth}
                  disabled={!b.arcadeEnabled}
                  onChange={(e) => setBuildingArcadeDepth(b.id, Number(e.target.value))}
                  title="Awning depth (m)"
                />
              </div>
            )}
          </div>
        ))}
      </div>

      <div className="section">
        <div className="section-head">
          <span>Trees ({trees.length})</span>
          <button onClick={() => addTree(40, 40)}>+ Add tree</button>
        </div>
        {trees.map((t) => (
          <div key={t.id} className="row">
            <span className="row-label">{t.id.slice(0, 8)}</span>
            <input
              type="number"
              step={0.5}
              min={0.5}
              value={t.radius}
              onChange={(e) => setTreeRadius(t.id, Number(e.target.value))}
              title="Crown radius (m)"
            />
            <input
              type="number"
              step={0.5}
              min={1}
              value={t.height}
              onChange={(e) => setTreeHeight(t.id, Number(e.target.value))}
              title="Tree height (m)"
            />
            <button onClick={() => removeTree(t.id)} className="danger">
              Delete
            </button>
          </div>
        ))}
      </div>

      <div className="section">
        <div className="section-head">
          <span>Paving material zones ({zones.length})</span>
        </div>
        <div className="material-add">
          {MATERIALS.map((m) => (
            <button key={m} onClick={() => addMaterialZone(m)}>
              +{m}
            </button>
          ))}
        </div>
        {zones.map((z) => (
          <div key={z.id} className="row">
            <select value={z.material} onChange={(e) => setZoneMaterial(z.id, e.target.value as any)}>
              {MATERIALS.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
            <button onClick={() => addZoneVertex(z.id)} title="Add a control point on the longest edge">
              +Vertex
            </button>
            <button onClick={() => removeMaterialZone(z.id)} className="danger">
              Delete
            </button>
          </div>
        ))}
      </div>

      <div className="section">
        <div className="section-head">
          <span>Usage intensity zones ({usageZones.length})</span>
          <button onClick={addUsageZone}>+ Add usage zone</button>
        </div>
        <p className="hint">Weight &gt;1 = busier (plazas, entrances), &lt;1 = less used (idle lawn), 1 = neutral. Applied to the GA's mean_utci objective and the weighted mean in prediction.</p>
        {usageZones.map((z) => (
          <div key={z.id} className="row">
            <span className="row-label">{z.id.slice(0, 8)}</span>
            <input
              type="number"
              step={0.1}
              min={0}
              value={z.weight}
              onChange={(e) => setUsageZoneWeight(z.id, Number(e.target.value))}
              title="Usage weight"
            />
            <button onClick={() => addUsageZoneVertex(z.id)} title="Add a control point on the longest edge">
              +Vertex
            </button>
            <button onClick={() => removeUsageZone(z.id)} className="danger">
              Delete
            </button>
          </div>
        ))}
      </div>

      <div className="section">
        <div className="section-head">
          <span>Pedestrian path ({path.length} pts)</span>
          <button onClick={clearPath}>Clear</button>
        </div>
        <p className="hint">Click the yellow ball at the path end to extend; drag nodes to adjust; double-click to delete</p>
        <label className="color-mode-toggle">
          <input
            type="checkbox"
            checked={pathCanopy.enabled}
            onChange={(e) => setPathCanopyEnabled(e.target.checked)}
          />
          Covered walkway (path canopy)
        </label>
        <input
          type="number"
          step={0.5}
          min={0.5}
          value={pathCanopy.width}
          disabled={!pathCanopy.enabled}
          onChange={(e) => setPathCanopyWidth(Number(e.target.value))}
          title="Canopy width (m)"
        />
      </div>
    </div>
  );
}
