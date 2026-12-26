# 02 · 系統架構總覽

## 2.1 五大運算模組

本專案組織為一條整合管線,共五大模組,分別對應儲存庫(`urban-thermal-gnn/`)中一個編號的頂層資料夾:

```
01_data_generation   → 02_graph_construction → 03_model → 04_training
                                                              │
                                                              ▼
                              07_optimization  ←──────  06_deployment
                              (NSGA-II)                 (FastAPI／WebSocket／
                                                          Grasshopper／網頁介面)
```

1. **參數化型態生成**(`01_data_generation`)——依基地特定法規約束(容積率、建蔽率、退縮)程序化生成都市型態場景,產出後續將被模擬之建物與樹木。
2. **資料集彙整**(`01_data_generation`、`sensing_integration`、`shared`)——結合 EnergyPlus 氣象檔(EPW)邊界資料、物理模擬輸出,以及實測感測校準(CWA 氣象站、MOENV IoT 感測器),彙整成校準後的微氣候資料集。
3. **圖形化轉譯**(`02_graph_construction`)——將建物幾何與開放空間感測網格轉換為具動態邊之異質圖。
4. **時空預測**(`03_model`、`04_training`)——PI-ST-GNN 本身:架構、物理資訊損失函數、訓練迴圈、評估與消融工具。
5. **生成式設計最佳化**(`07_optimization`、`06_deployment`)——將訓練完成之代理模型耦合至 NSGA-II 多目標最佳化引擎,並即時將預測與最佳化服務提供給 Grasshopper3D 與獨立網頁客戶端。

不同於傳統以網格為基礎的 CNN 方法(將都市環境化約為規則化二維矩陣),本管線從資料生成一路到模型所消費的圖形,皆明確保留了型態語意(哪一棟建物遮蔽哪一個感測點、哪一棵樹木冷卻哪一塊鋪面)與時空微氣候動態之間的拓樸關係。詳見 [04 · 異質圖表示法](04-Heterogeneous-Graph-Representation.md)。

## 2.2 儲存庫目錄地圖

```
urban-thermal-gnn/
├─ 00_config/                 YAML 設定檔:基地幾何、法規、抽樣設定、感測資料來源
├─ 01_data_generation/
│  ├─ inputs/                 原始 CWA CSV、MOENV IoT CSV(濕度／氣溫)
│  ├─ loaders/                CWA／EPW 讀取工具
│  ├─ outputs/                生成場景、模擬 NPZ 檔、ground_truth*.h5、EPW pickle 檔
│  └─ scripts/                編號 00→16 之管線各階段(詳見 03-Data-Generation-and-Sensor-Calibration.md)
├─ 02_graph_construction/
│  └─ dataset.py              NodeStorage／EdgeStorage／HeteroGraphData／UTCIGraphDataset
├─ 03_model/
│  ├─ urbangraph.py           UrbanGraph——PI-ST-GNN 模型類別
│  ├─ layers/                 InputMLP、GlobalContextMLP、RGCNBlock／RGCNEncoder、TemporalLSTM、OutputMLP
│  └─ loss/                   data_loss.py、physics_penalty.py
├─ 04_training/
│  ├─ train.py                主要訓練進入點
│  ├─ evaluate.py、ablation.py、optuna_search.py
│  ├─ checkpoints*/            每一世代模型各自的權重資料夾(v2、v2_fixed、v3、v4、v5、v5_150、v5_300、ablation_ckpts*)
│  ├─ figures/、viz_output/    圖表生成腳本與輸出結果(30 餘支腳本)
│  └─ viz_training.py          標準評估圖表套組(figA–figE)
├─ 05_visualization_outputs/   獨立匯出圖表(資料集總覽、圖特徵、訓練曲線)
├─ 06_deployment/
│  ├─ app.py                  FastAPI + WebSocket 後端
│  ├─ geometry_converter.py   GNNInputBuilder——任意幾何 → 圖張量
│  ├─ frontend/                React + Three.js 網頁檢視器(Vite／TypeScript 專案)
│  └─ gh_component/             編譯完成之 Grasshopper 元件(.ghpy)
├─ 07_optimization/
│  ├─ chromosome.py           設計基因型編碼／解碼、SBX 交配、多項式突變
│  ├─ constraints.py          ConstraintChecker——容積率／建蔽率／退縮／基地涵蓋／重疊
│  ├─ fitness.py               FitnessEvaluator——基因型 → GNN 推論 → 目標函數
│  ├─ nsga2_engine.py          NSGA2Optimizer——可行性優先 NSGA-II
│  └─ run_real_nsga2.py、run_abc_walkway_nsga2.py   批次執行進入點
├─ sensing_integration/        真實世界資料擷取:OSM(Overpass + 離線 PBF)、CWA、MOENV IoT、ETH 樹冠高度、雜訊過濾
├─ shared/                     跨模組資料類別:HourlyClimate、EPWData、surface_materials
└─ 99_thesis/                  論文手稿、會議紀錄、參考文獻、寫作風格指南
```

## 2.3 環境與硬體

| 項目 | 內容 |
|---|---|
| Python | 3.11.x |
| 深度學習框架 | PyTorch(CUDA 版本;未偵測到 GPU 時自動退回 CPU) |
| 開發用 GPU | NVIDIA GeForce RTX 5070 Ti 筆電 GPU(12.8 GB VRAM),Blackwell 架構(運算能力 12.0),搭配 AMD Ryzen AI 9 處理器 |
| CUDA 工具鏈 | 此代 GPU 需 CUDA 13.x 版本(`cu130`);較舊之 RTX 30／40 系列則 CUDA 12.4／12.6 即已足夠 |
| 物理引擎(V5 管線) | Radiance 6.0.2(LBNL-ETA)、EnergyPlus 25.2.0(隨 OpenStudio 3.11.0 一併安裝),透過 `honeybee`／`ladybug`／`honeybee-radiance`／`honeybee-energy`／`lbt-recipes` 驅動 |
| 部署伺服器 | FastAPI + Uvicorn,單一 `/ws` WebSocket 端點 |
| 網頁前端 | React 18.3 + TypeScript 5.6 + Vite 5.4、`@react-three/fiber` 8.17 + `@react-three/drei` 9.114(Three.js 0.169)、`zustand` 4.5 作狀態管理、`recharts` 2.13 作圖表 |
| CAD 整合 | Rhino 8／Grasshopper,透過三個編譯完成之 `.ghpy` 元件 |

儲存庫中特別備有 `ENVIRONMENT_SETUP.md` 與 `check_environment.py` 腳本,專門用於在第二部機器上重現整套管線,因為大型二進位檔案(`*.h5`、`*.pkl`、`*.pt`、`*.epw`)刻意透過 `.gitignore` 排除於 git 版本控制之外,須手動搬移。

## 2.4 端到端資料流程

1. `00_config/*.yaml` 定義基地(北緯 24.80 度、東經 120.97 度,即新竹市,一處 80 m × 80 m 街廓)、適用之土地使用管制規範,以及要抽樣的場景／建物／樹木數量。
2. `01_data_generation/scripts/` 依上述法規程序化抽樣建物足跡與樹木位置,擷取或推導 EPW 氣候邊界,執行物理模擬(所採用之引擎隨管線世代演進而不同——詳見 [03 · 資料生成與感測校準](03-Data-Generation-and-Sensor-Calibration.md)),對照真實 CWA／MOENV 感測數據進行校準,最終彙整為 `ground_truth_*.h5` 檔案,並附帶 `scenarios*.pkl` 幾何檔。
3. `02_graph_construction/dataset.py` 讀取該 HDF5／pickle 檔案配對,逐場景、逐時間步建構一個 `HeteroGraphData` 物件:物件節點與空氣節點特徵張量、靜態邊(語意、鄰接)與動態邊(遮蔭、植栽蒸發散、對流)。
4. `03_model/urbangraph.py` 之 `UrbanGraph` 讀入此圖序列,以單次前向傳播預測出一個 `(N_air, T)` 的 UTCI 張量。
5. `04_training/train.py` 依複合式資料損失 + 物理損失 + 感測損失(見 [06](06-Physics-Informed-Loss-Function.md))最佳化模型,產出存放於 `04_training/checkpoints_*/` 之權重檔。
6. `06_deployment/app.py` 載入目前可取得之最新權重(具明確的退回鏈,見 [08 · 部署架構](08-Deployment-Architecture.md)),並透過 WebSocket 將其同時提供給 Grasshopper 外掛與網頁前端,以回應 `predict` 請求。
7. `07_optimization/` 將同一個已載入的模型包裝進 `FitnessEvaluator` 中,因此一個 `optimize` WebSocket 請求即可執行完整的 NSGA-II 搜尋(生成族群 → 以 GNN 評分 → 非支配排序 → 交配繁殖 → 重複執行至第 `n_gen` 代),並即時將進度串流回客戶端。

---
上一頁:[01 · 研究背景與文獻回顧](01-Background-and-Literature-Review.md) · 下一頁:[03 · 資料生成與感測校準](03-Data-Generation-and-Sensor-Calibration.md)
