# PI-ST-GNN 專案 Wiki

## 建築型態與都市開放空間最佳化:物理資訊時空圖神經網路方法

**作者:** 王承安（Cheng-An Wang）、侯君昊（June-Hao Hou）
**所屬單位:** 國立陽明交通大學建築研究所
**聯絡方式:** 890718ding3316@arch.nycu.edu.tw

本 wiki 是 PI-ST-GNN 研究專案的整合知識庫——一個以物理資訊時空圖神經網路(Physics-Informed Spatio-Temporal Graph Neural Network)作為代理模型,由都市建築型態預測戶外熱舒適性(UTCI),並結合 NSGA-II 生成式設計最佳化演算法,以及即時的 Rhino/Grasshopper 與網頁部署系統。本文件為雙語、獨立於程式碼庫之外的參考資料,讓讀者不需直接閱讀原始碼或論文手稿,即可理解本專案的核心科學、工程與設計研究貢獻。

語言對應:此份繁體中文(台灣用語)版本與 `../en/` 之英式英文版本逐節對應,兩者皆可作為特定讀者群之權威版本使用。

---

### 如何閱讀本 wiki

各頁面依循本專案自身的五大運算模組管線順序編排,前段為研究動機,末段則為誠實揭露之限制:

| # | 頁面 | 內容涵蓋 |
|---|---|---|
| 01 | [研究背景與文獻回顧](01-Background-and-Literature-Review.md) | 都市熱島效應／UTCI 為何重要、微氣候代理模型與圖神經網路、物理資訊學習之既有研究;本專案填補之研究缺口 |
| 02 | [系統架構總覽](02-System-Architecture-Overview.md) | 五大運算模組管線、儲存庫目錄結構、環境與硬體架構 |
| 03 | [資料生成與感測校準](03-Data-Generation-and-Sensor-Calibration.md) | 參數化場景生成、EPW 氣象邊界、真實 CWA／MOENV IoT／OSM／ETH 樹冠資料、V1→V5 資料管線演進 |
| 04 | [異質圖表示法](04-Heterogeneous-Graph-Representation.md) | 建物節點與空氣節點、靜態與動態邊關係、`dataset.py` 圖建構器 |
| 05 | [模型架構:PI-ST-GNN](05-Model-Architecture-PI-ST-GNN.md) | 輸入 MLP、RGCN 編碼器、以 RGCN 暖啟動之 LSTM、輸出層 |
| 06 | [物理資訊損失函數](06-Physics-Informed-Loss-Function.md) | 輻射、時間平滑性、風阻塞三項軟約束及其數學式 |
| 07 | [訓練、評估與消融研究](07-Training-Evaluation-and-Ablation.md) | 評估指標、完整模型版本演進史(V1／V2／V3／V4／V5)、V0–V6 消融研究 |
| 08 | [部署架構](08-Deployment-Architecture.md) | FastAPI + WebSocket 後端、React Three Fiber 網頁前端、Grasshopper 外掛 |
| 09 | [生成式設計最佳化(NSGA-II)](09-Generative-Design-Optimization.md) | 染色體編碼、法規約束、適應度函數、從零打造之 NSGA-II 引擎 |
| 10 | [核心創新與貢獻](10-Key-Innovations-and-Contributions.md) | 本研究相較既有文獻真正的創新之處 |
| 11 | [限制與未來工作](11-Limitations-and-Future-Work.md) | 明確標示尚未解決之課題,誠實界定範疇 |
| 12 | [參考文獻](12-References.md) | 綜合論文手稿與文獻回顧之完整書目 |

---

### 專案概覽

| 項目 | 內容 |
|---|---|
| 核心模型 | PI-ST-GNN(`UrbanGraph` 類別):輸入 MLP → 3 層關係圖卷積(RGCN)→ 全域環境脈絡融合 → 以 RGCN 暖啟動之 LSTM → 輸出 MLP |
| 任務 | 於 11 小時日間時窗(08:00–18:00)預測行人尺度「空氣節點」之全球通用熱氣候指數(UTCI) |
| 案例基地 | 台灣新竹市一處 80 m × 80 m 都市街廓(北緯 24.80 度、東經 120.97 度),受新竹市容積率 ≤2.5、建蔽率 ≤0.60、退縮 3 m 之土地使用管制規範 |
| 圖規模 | 每場景最多 6,241 個空氣節點,另加少量建物(「物件」)節點,共 11 個時間步 |
| 物理約束 | 輻射(遮蔭與日照一致性)、時間平滑性(熱慣性上限)、風阻塞(背風堆積上限)——皆為可微分之軟性懲罰項 |
| 資料集規模 | 300 個參數化場景,歷經五代資料管線演進(V1–V5),從蒙地卡羅隨機幾何,演進至真實 OSM 建物 + 真實 CWA／MOENV 感測校準 + 真實 Radiance／EnergyPlus 物理模擬 |
| 目前正式部署精確度 | 測試集 R² = 0.9753,RMSE = 0.833°C(V5-300,即部署 API 目前使用之真實 Radiance／EnergyPlus 權重) |
| 推論速度 | 每場景 61.5 ± 24.4 毫秒(RTX 5070 Ti 筆電 GPU,6,241 節點 × 11 時步)——較其所模擬之 Radiance／EnergyPlus 耦合模擬約快三個數量級 |
| 最佳化引擎 | 從零打造、無外部套件依賴之 NSGA-II(可行性優先非支配排序、SBX 交配、多項式突變),同時極小化平均 UTCI 並極大化綠覆率,並可選配第三項行人步道熱暴露目標 |
| 部署方式 | FastAPI + WebSocket 後端;獨立之 React Three Fiber(Three.js)網頁檢視器;三個為 Rhino 8 編譯之 Grasshopper(`.ghpy`)元件 |

---

### 關於本專案自我記錄方式的說明

原始儲存庫維護自身的「誠實現況」文件(`V4_HONEST_STATUS.md`、`V5_HONEST_STATUS.md`),明確區分「已實際驗證」與「近似或回填」之內容,並標記先前的過度宣稱(例如某資料生成腳本命名影射其呼叫 Ladybug Tools／Radiance／EnergyPlus,但程式碼審查發現其實際上從未呼叫——此問題已於 V5 管線修正,該版本確實真正呼叫上述引擎)。本 wiki 承襲相同的揭露標準:不同模型版本、不同資料集之數據皆清楚標註來源,絕不平均或混淆成單一「本模型達成 X」的headline數字。凡本 wiki 引用某項指標之處,亦同時註明其對應之資料集／權重版本。
