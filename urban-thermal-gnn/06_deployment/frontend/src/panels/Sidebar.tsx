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
    setCacheStatus("清除中…");
    try {
      const r = await clearCudaCache();
      setCacheStatus(
        r.device !== "cuda"
          ? "目前跑在CPU,無GPU快取可清"
          : `已清除,釋放 ${r.freed_mb?.toFixed(0)}MB(${r.reserved_before_mb?.toFixed(0)}→${r.reserved_after_mb?.toFixed(0)}MB)`
      );
    } catch (e: any) {
      setCacheStatus(`失敗: ${e?.message ?? e}`);
    }
  };

  const handleExport3dm = async () => {
    setIoBusy(true);
    setIoStatus(null);
    try {
      await exportScene3dm(site, buildings, trees);
      setIoStatus("已匯出 scene.3dm");
    } catch (e: any) {
      setIoStatus(`匯出失敗: ${e?.message ?? e}`);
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
      const warn = r.warnings.length ? ` (${r.warnings.length} 項警告: ${r.warnings[0]})` : "";
      setIoStatus(`已匯入 ${r.buildings.length} 建物 / ${r.trees.length} 樹木${warn}`);
    } catch (e: any) {
      setIoStatus(`匯入失敗: ${e?.message ?? e}`);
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
      setIoStatus(`OSM 匯入: ${r.n_buildings} 建物 / ${r.n_material_zones} 材質分區 / ${r.n_roads} 道路`);
    } catch (e: any) {
      setIoStatus(`OSM 匯入失敗: ${e?.message ?? e}`);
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
      <h3>基地與量體</h3>
      <p className="hint">拖曳控制點調整;雙擊控制點刪除頂點</p>

      <label className="color-mode-toggle">
        <input type="checkbox" checked={showGrid} onChange={(e) => setShowGrid(e.target.checked)} />
        顯示地面網格(若與地面閃爍可關閉)
      </label>
      <button onClick={resetCameraNorthUp} title="鏡頭切到北向鳥瞰,方便跟Google地圖等真實地圖對照(東西不會因視角旋轉而錯位)">
        北向鳥瞰視角
      </button>
      <button onClick={handleClearCudaCache} title="手動釋放PyTorch GPU快取(遇到CUDA out of memory時可先試這個,不必重啟伺服器)">
        清除GPU快取
      </button>
      {cacheStatus && <p className="hint">{cacheStatus}</p>}

      <div className="section">
        <div className="section-head">
          <span>基地邊界 ({site.length} 點)</span>
          <button onClick={addSiteVertex} title="在最長邊新增控制點">
            +頂點
          </button>
        </div>
      </div>

      <div className="section">
        <div className="section-head">
          <span>檔案匯入匯出</span>
        </div>
        <div className="row">
          <button disabled={ioBusy} onClick={handleExport3dm}>
            匯出 .3dm
          </button>
          <button disabled={ioBusy} onClick={() => fileInputRef.current?.click()}>
            匯入 .3dm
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
          匯入為新增(不覆蓋現有量體);任意 Rhino 幾何降維為單一輪廓多邊形+高度,曲面/懸挑造型會失真近似
        </p>
        <div className="row">
          <input type="number" step={0.0001} value={osmLat} title="緯度" placeholder="緯度"
            onChange={(e) => setOsmLat(Number(e.target.value))} />
          <input type="number" step={0.0001} value={osmLon} title="經度" placeholder="經度"
            onChange={(e) => setOsmLon(Number(e.target.value))} />
          <input type="number" step={10} min={20} max={500} value={osmRadius} title="半徑(m)" placeholder="半徑(m)"
            onChange={(e) => setOsmRadius(Number(e.target.value))} />
        </div>
        <button disabled={ioBusy} onClick={handleOsmImport}>
          匯入 OSM 真實建物/道路資料
        </button>
        {ioStatus && <p className="hint">{ioStatus}</p>}
      </div>

      <div className="section">
        <div className="section-head">
          <span>建築量體 ({buildings.length})</span>
          <button onClick={addBuilding}>+ 新增量體</button>
        </div>
        <p className="hint">
          總建蔽率(BCR) {(siteBCR * 100).toFixed(1)}% · 總容積率(FAR) {siteFAR.toFixed(2)}
          {" "}(基地 {siteArea.toFixed(0)}m² · 總建築面積 {totalFootprint.toFixed(0)}m² · 總樓地板面積 {totalGFA.toFixed(0)}m²)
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
                title="樓層數"
              />
              <button onClick={() => addBuildingVertex(b.id)} title="在最長邊新增控制點">
                +頂點
              </button>
              <button onClick={() => removeBuilding(b.id)} className="danger">
                刪除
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
                  外簷雨庇
                </label>
                <input
                  type="number"
                  step={0.5}
                  min={0.5}
                  value={b.arcadeDepth}
                  disabled={!b.arcadeEnabled}
                  onChange={(e) => setBuildingArcadeDepth(b.id, Number(e.target.value))}
                  title="雨庇深度 (m)"
                />
              </div>
            )}
          </div>
        ))}
      </div>

      <div className="section">
        <div className="section-head">
          <span>樹木 ({trees.length})</span>
          <button onClick={() => addTree(40, 40)}>+ 新增樹木</button>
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
              title="冠徑 (m)"
            />
            <input
              type="number"
              step={0.5}
              min={1}
              value={t.height}
              onChange={(e) => setTreeHeight(t.id, Number(e.target.value))}
              title="樹高 (m)"
            />
            <button onClick={() => removeTree(t.id)} className="danger">
              刪除
            </button>
          </div>
        ))}
      </div>

      <div className="section">
        <div className="section-head">
          <span>鋪面材質分區 ({zones.length})</span>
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
            <button onClick={() => addZoneVertex(z.id)} title="在最長邊新增控制點">
              +頂點
            </button>
            <button onClick={() => removeMaterialZone(z.id)} className="danger">
              刪除
            </button>
          </div>
        ))}
      </div>

      <div className="section">
        <div className="section-head">
          <span>使用強度分區 ({usageZones.length})</span>
          <button onClick={addUsageZone}>+ 新增強度分區</button>
        </div>
        <p className="hint">權重&gt;1=較多人使用(廣場/入口),&lt;1=較少使用(閒置草地);1=中性,套用GA的mean_utci目標與predict的加權平均</p>
        {usageZones.map((z) => (
          <div key={z.id} className="row">
            <span className="row-label">{z.id.slice(0, 8)}</span>
            <input
              type="number"
              step={0.1}
              min={0}
              value={z.weight}
              onChange={(e) => setUsageZoneWeight(z.id, Number(e.target.value))}
              title="使用強度權重"
            />
            <button onClick={() => addUsageZoneVertex(z.id)} title="在最長邊新增控制點">
              +頂點
            </button>
            <button onClick={() => removeUsageZone(z.id)} className="danger">
              刪除
            </button>
          </div>
        ))}
      </div>

      <div className="section">
        <div className="section-head">
          <span>行人路徑 ({path.length} 點)</span>
          <button onClick={clearPath}>清空</button>
        </div>
        <p className="hint">點擊路徑末端黃球延伸;拖曳節點調整;雙擊刪除節點</p>
        <label className="color-mode-toggle">
          <input
            type="checkbox"
            checked={pathCanopy.enabled}
            onChange={(e) => setPathCanopyEnabled(e.target.checked)}
          />
          風雨走廊(路徑頂蓋)
        </label>
        <input
          type="number"
          step={0.5}
          min={0.5}
          value={pathCanopy.width}
          disabled={!pathCanopy.enabled}
          onChange={(e) => setPathCanopyWidth(Number(e.target.value))}
          title="頂蓋寬度 (m)"
        />
      </div>
    </div>
  );
}
