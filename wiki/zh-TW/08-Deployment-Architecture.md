# 08 · 部署架構

## 8.1 兩種客戶端介面,共用一套後端

訓練完成之代理模型由單一 Python 後端提供服務,並由**兩個獨立的客戶端應用程式**消費:一個為原生 Rhino 8／Grasshopper 外掛,供已習慣於該 CAD 環境工作之設計者使用;另一個為獨立、以瀏覽器運作之 3D 檢視器,完全無需 Rhino 即可使用。兩者皆透過相同的 WebSocket 協定,與同一個 FastAPI 程序溝通。

```
                         ┌─────────────────────────┐
   Rhino 8／Grasshopper  │  UTCIPredictor.ghpy      │
   (.ghpy 元件)          │  UTCIOptimizer.ghpy      │──┐
                         │  MaterialZoneEditor.ghpy │  │
                         └─────────────────────────┘  │
                                                        │  WebSocket  ws://host:8000/ws
   React + Three.js 網頁 ┌─────────────────────────┐  │  JSON 動作協定
   前端(Vite 建置)       │  ws.ts 客戶端             │──┤
                         └─────────────────────────┘  │
                                                        ▼
                                          ┌───────────────────────────┐
                                          │  FastAPI 應用程式(app.py)  │
                                          │  - 啟動時載入 UrbanGraph    │
                                          │    模型權重                 │
                                          │  - GNNInputBuilder          │
                                          │    (geometry_converter.py) │
                                          │  - FitnessEvaluator +       │
                                          │    NSGA2Optimizer            │
                                          │    (07_optimization/)       │
                                          └───────────────────────────┘
```

## 8.2 後端:FastAPI + WebSocket

`06_deployment/app.py` 對外提供:

- **`GET /health`**——回報裝置(`cuda`／`cpu`)、模型與 EPW 資料是否已載入,以及自動偵測所得之 `dim_air`。
- **`GET /norm_stats`**——每一物理量之標準化平均值／標準差,供任何需要自行反標準化模型原始輸出之客戶端使用。
- **`WS /ws`**——唯一的功能性端點。每一則訊息皆為 JSON 物件 `{ "action": ..., "id": ..., "data": {...} }`;伺服器以相同的 `id` 標記非同步回應,使客戶端得以同時發出多個進行中的請求。

| 客戶端 → 伺服器動作 | 伺服器 → 客戶端回應 |
|---|---|
| `predict` | `predict_result` |
| `optimize` | `optimize_started`,一連串 `optimize_progress`,最後 `optimize_result` |
| `cancel` | `cancelled` |
| `ping` | `pong` |
| (任何錯誤) | `error` |

`predict` 推論被卸載至一個 `ThreadPoolExecutor`(`max_workers = 4`),以確保絕不阻塞非同步事件迴圈;`optimize` 則於同一執行器中執行完整的 NSGA-II 搜尋,同時透過 `asyncio.Queue` 即時串流進度回傳,因此客戶端可看到逐代更新,而非僅有最終結果——各進度訊息之確切內容,詳見 [09 · 生成式設計最佳化](09-Generative-Design-Optimization.md)。

### 權重載入與自動偵測

啟動時,`app.py` 依明確的退回鏈——**V5-300 → V4 → V2 → V1**——依序檢查各路徑是否存在,選取可取得之最新權重,並配對相符之標準化統計 HDF5 檔案。它並未將空氣節點特徵寬度寫死,而是**直接由權重張量自動偵測 `dim_air`**:空氣編碼器第一層 `air_encoder.net.0.weight` 之形狀為 `(hidden_dim, dim_air)`,故於建構模型之前,直接由已儲存的 `state_dict` 讀取其第二維度。這代表以不同空氣特徵結構(8、9 或 10 維——見 [04](04-Heterogeneous-Graph-Representation.md))訓練之權重,無需修改任何伺服器程式碼即可直接替換使用。

## 8.3 將任意幾何銜接進圖結構:`GNNInputBuilder`

訓練資料來自固定、預先烘焙完成的 HDF5 檔案;而一次即時的 `predict` 或 `optimize` 請求,則來自設計者剛剛繪製完成的任意幾何。`06_deployment/geometry_converter.py` 之 `GNNInputBuilder` 類別(共 956 行)正是負責銜接兩者的元件,其接受一個 JSON 資料負載——

```json
{
  "site_boundary": [[x, y], ...],
  "buildings": [{"footprint": [[x,y],...], "height": ..., "floor_count": ..., "arcade_depth": ...}, ...],
  "trees": [{"x": ..., "y": ..., "radius": ..., "height": ...}, ...],
  "sensor_resolution": 2.0,
  "path": [[x, y], ...] ,
  "path_canopy": false,
  "path_canopy_width": 3.0
}
```

——並產出與 `03_model/urbangraph.py` 之 `UrbanGraph.forward()` 所期待完全一致之張量組:`obj_feat`、`air_feat`、`static_edges`、`dynamic_edges`,以及原始 `sensor_pts` 陣列,以便將結果對應回真實世界座標進行視覺化。此一轉換邏輯同時被直接的 `predict` 處理程序,以及間接地被 NSGA-II 迴圈中每一次適應度評估(見 [09](09-Generative-Design-Optimization.md))所使用——是單一、共用的幾何轉圖形程式碼路徑,而非兩套各自獨立維護的邏輯。

## 8.4 `predict` 回應內容

一次成功的 `predict_result` 資料負載包含原始 `(N_air, T)` UTCI 陣列(`utci_all`)、逐節點時間平均摘要(`utci_mean`)、逐節點六級熱壓力分級(`utci_class`,採用與評估階段相同的 `[-40, 9, 26, 32, 38, 46, 200]`°C 分級門檻,見 [07](07-Training-Evaluation-and-Ablation.md))、逐時平均／最大／最小摘要,以及該次請求實際量測之 `inference_ms`——讓客戶端同時取得完整空間場(供渲染使用)與預先彙整之統計數據,無需自行重新計算。

## 8.5 網頁前端:獨立之 3D 數位雙生檢視器

`06_deployment/frontend/` 為一個完全自足、獨立於 Grasshopper 之外的 React 應用程式(以 Vite 建置),直接於瀏覽器中以 WebGL 渲染相同的場景、感測場與最佳化結果:

| 套件 | 角色 |
|---|---|
| React 18.3 + TypeScript 5.6 | 應用程式框架 |
| `@react-three/fiber` 8.17 + `@react-three/drei` 9.114(Three.js 0.169) | 宣告式 WebGL 3D 場景 |
| `zustand` 4.5 | 全域應用程式狀態管理 |
| `recharts` 2.13 | 圖表繪製(例如帕累托前緣／收斂曲線圖) |

場景元件包含 `Buildings`、`Trees`、`Ground`、`SiteBoundary`、`MaterialZones`、`Arcade`、`Compass`,以及一個可於 3D 場景中直接互動編輯幾何之 `DragHandle`;UTCI 場本身由 `Heatmap`／`HeatmapField` 渲染(色階映射於 `colorScale.ts` 中定義);`PedestrianPath` 元件則將可選第三項 NSGA-II 目標函數所使用之步道路線視覺化(見 [09](09-Generative-Design-Optimization.md))。應用程式面板分為 `Sidebar`、`SimPanel`(單次預測)與 `GAPanel`(最佳化執行設定與即時進度)。`ws.ts` 封裝 8.2 節所述之 WebSocket 協定,`payload.ts` 則將目前場景狀態序列化為 `GNNInputBuilder` 所期待之 JSON 格式。建置完成後(`npm run build`),靜態輸出直接由 FastAPI 伺服器本身掛載(`app.mount("/", StaticFiles(...))`),因此同一個後端程序即可同時提供 API 與網頁介面服務,無需另立網頁伺服器——此掛載刻意排在路由順序最後,確保不會遮蔽 `/health`、`/norm_stats` 或 `/ws`。

## 8.6 Grasshopper 外掛:原生編譯元件

`06_deployment/gh_component/` 提供三個為 Rhino 8／Grasshopper 直接編譯之元件(`.ghpy`——原生 Grasshopper 元件組件,而非使用者需自行貼上的腳本元件片段):

- **`UTCIPredictor.ghpy`**——將目前 Grasshopper 中建構之幾何送出為 `predict` 請求,並將 UTCI 場結果傳回畫布中。
- **`UTCIOptimizer.ghpy`**——設定並啟動一次 `optimize`(NSGA-II)執行,並以原生 Grasshopper 輸出即時串流回傳進度與最終帕累托前緣。
- **`MaterialZoneEditor.ghpy`**——讓設計者定義／編輯地表材質分區(例如鋪面、草坪、水面),作為 [04 § 4.2.2](04-Heterogeneous-Graph-Representation.md) 所述地表溫度計算之輸入。

由於這些是原生編譯元件,而非臨時的 Python 腳本節點,它們得以直接整合進 Grasshopper 本身的資料樹與運算快取模型——這也正是 FastAPI 後端自身 API 說明文字(`"Real-time UTCI prediction + GA optimization for Rhino 8 Grasshopper"`)所優先針對之客戶端介面。

---
上一頁:[07 · 訓練、評估與消融研究](07-Training-Evaluation-and-Ablation.md) · 下一頁:[09 · 生成式設計最佳化(NSGA-II)](09-Generative-Design-Optimization.md)
