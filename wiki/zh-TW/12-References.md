# 12 · 參考文獻

## 12.1 本專案論文手稿引用之學術文獻

- Aman, J., Kim, J. B., & Verniz, D. (2023). AI-Integrated Urban Building Energy Simulation: A framework to forecast the morphological impact on daylight availability. *eCAADe Proceedings*, 2, 369–378. https://doi.org/10.52842/conf.ecaade.2023.2.369
- Cheng, W., Chu, Y., Xia, C., Zhang, B., Chen, J., Jia, M., & Wang, W. (2023). Urban GenoGAN: pioneering urban spatial planning using the synergistic integration of GAN, GA, and GIS. *Frontiers in Environmental Science*, 11. https://doi.org/10.3389/fenvs.2023.1287858
- Coccolo, S., Pearlmutter, D., Kaempf, J., & Scartezzini, J. (2018). Thermal Comfort Maps to estimate the impact of urban greening on the outdoor human comfort. *Urban Forestry & Urban Greening*, 35, 91–105. https://doi.org/10.1016/j.ufug.2018.08.007
- Dağlier, Y., Ekici, B., & Korkmaz, K. (2025). Developing Machine Learning Models to Predict Outdoor Thermal Comfort of Kinetic Shading Devices: An approach for global optimization. *eCAADe Proceedings*, 1, 211–216. https://doi.org/10.52842/conf.ecaade.2025.1.211
- Hu, Y., Cheng, X., Wang, S., Chen, J., Zhao, T., & Dai, E. (2021). Time series forecasting for urban building energy consumption based on graph convolutional network. *Applied Energy*, 307, 118231. https://doi.org/10.1016/j.apenergy.2021.118231
- Lopez-Cabeza, V. P., Videras-Rodriguez, M., & Gomez-Melgar, S. (2025). An Open-Source urban digital twin for enhancing outdoor thermal comfort in the city of Huelva (Spain). *Smart Cities*, 8(5), 160. https://doi.org/10.3390/smartcities8050160
- Oskarsson, J. (2025). *Modeling Spatio-Temporal Systems with Graph-based Machine Learning*〔博士論文,林雪平大學〕. https://doi.org/10.3384/9789181181173
- Raissi, M., Perdikaris, P., & Karniadakis, G. (2018). Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. *Journal of Computational Physics*, 378, 686–707. https://doi.org/10.1016/j.jcp.2018.10.045
- Shan, R., Ning, H., Xu, Q., Su, X., Guo, M., & Jia, X. (2025). Physics-Informed and Explainable graph neural networks for generalizable urban building energy modeling. *Applied Sciences*, 15(16), 8854. https://doi.org/10.3390/app15168854
- Wu, Z., Li, M., Liu, W., Wang, Z., Cheng, J., & Kwok, H. (2024). A Data-Driven Model for Sustainable Performance prediction of residential block layout design using Graph Neural network. *eCAADe Proceedings*, 1, 575–584. https://doi.org/10.52842/conf.ecaade.2024.1.575
- Xin, W., Huang, C., Li, P., Zhong, J., & Yao, J. (2025). UrbanGraph: Physics-Informed Spatio-Temporal Dynamic Heterogeneous Graphs for Urban Microclimate Prediction. *arXiv*. https://doi.org/10.48550/arxiv.2510.00457

## 12.2 額外參考文獻(專案文獻資料庫,尚未正式列入論文手稿引用清單)

- Roger, C., Hendrick, M., Burger, M., Peleg, N., Fatichi, S., & Manoli, G. (2026). Hourly Urban Air Temperature Forecasting with Graph Machine Learning. *ARC Geophysical Research*, 2, 3. ——與本專案高度相關之同一問題另一種框架:結合有向加權感測器圖與擴散卷積遞迴神經網路(DCRNN)編碼器,以及多時距 MLP 解碼器,於瑞士伯恩市 113 個低成本溫度感測器上訓練,可預測未來最長 24 小時(僅提供過去氣象資料時 RMSE 為 2.99 K,若可取得未來氣象資料則為 1.68 K),並結合迴歸克利金法(regression-kriging)產出 50 m 解析度之逐時都市熱島強度地圖。與本專案之框架差異在於:其為純感測器預測導向之圖(而非由設計型態驅動之圖),且未包含物理資訊損失函數或生成式設計耦合機制,但作為都市氣溫圖形學習相關文獻,仍具直接參考價值。保存於本專案自身之文獻資料夾(`99_thesis/Reference Paper/`)中。

## 12.3 基礎演算法

- Deb, K., Pratap, A., Agarwal, S., & Meyarivan, T. (2002). A fast and elitist multiobjective genetic algorithm: NSGA-II. *IEEE Transactions on Evolutionary Computation*, 6(2), 182–197. ——`07_optimization/nsga2_engine.py` 中從零實作之可行性優先非支配排序、擁擠距離與菁英式環境選擇機制之出處;見 [09 § 9.6](09-Generative-Design-Optimization.md)。
- Deb, K., & Agrawal, R. B. (1995). Simulated Binary Crossover for Continuous Search Space. *Complex Systems*, 9(2), 115–148. ——`07_optimization/chromosome.py` 所採用之 SBX 交配運算子出處。
- Deb, K. (1996). *Genetic Algorithms for Function Optimization*〔技術報告〕. ——`07_optimization/chromosome.py` 中與 SBX 並用之多項式突變運算子出處。

## 12.4 標準與參考指標

- 全球通用熱氣候指數(UTCI)——本專案主要之成果評估指標;六級熱壓力分級門檻(`[-40, 9, 26, 32, 38, 46, 200]`°C)於評估階段([07](07-Training-Evaluation-and-Ablation.md))與即時部署分級([08](08-Deployment-Architecture.md))中皆一致採用。
- 天空可見率(SVF)、ISO 7726(於 `03_model/loss/physics_penalty.py` 輻射約束之立論說明中引用)——輻射約束區分遮蔭／日照之基礎標準(見 [06](06-Physics-Informed-Loss-Function.md))。

## 12.5 資料來源

- **EnergyPlus 氣象檔(EPW)**:`TWN_NOR_Hsinchu.City.467570_TMYx.2011-2025.epw`,取自 climate.onebuilding.org(以 ERA5 為基礎之典型氣象年)。
- **OpenStreetMap(OSM)**:建物足跡,同時以即時(Overpass API)與離線(以 `pyosmium` 處理 `taiwan-latest.osm.pbf`)兩種方式擷取。
- **ETH 蘇黎世聯邦理工學院全球樹冠高度資料集**(解析度 10 m):樹冠位置與高度。
- **台灣中央氣象署(CWA)**:C0D660 測站(新竹),逐時風場／氣溫／濕度氣候值。
- **台灣環境部(MOENV)物聯網感測器網路**:每 10 分鐘記錄一次之氣溫／濕度感測器,位於新竹市東區。
- **Ladybug Tools**(`honeybee`、`honeybee-radiance`、`honeybee-energy`、`lbt-recipes`、`ladybug-comfort`):V5 管線用以調度真實 Radiance 與 EnergyPlus 模擬(`utci_comfort_map`、`sky_view` recipe)之協調層。
- **Radiance 6.0.2**(LBNL-ETA)與 **EnergyPlus 25.2.0**(隨 **OpenStudio 3.11.0** 一併安裝):V5 資料生成管線實際呼叫之物理引擎。

## 12.6 本 wiki 編纂所依據之專案原始文件

以下為儲存庫內部文件,並非對外發表之出版物,於此列出以供溯源之用,因本 wiki 有相當大篇幅(尤其是 [03](03-Data-Generation-and-Sensor-Calibration.md)、[07](07-Training-Evaluation-and-Ablation.md)、[11](11-Limitations-and-Future-Work.md))係直接彙整自這些文件:

- `building_morphology_optimization_framework.md`——本專案之論文手稿,為 [01](01-Background-and-Literature-Review.md)、[05](05-Model-Architecture-PI-ST-GNN.md)、[06](06-Physics-Informed-Loss-Function.md),以及 [07](07-Training-Evaluation-and-Ablation.md) 中 headline 結果之主要來源。
- `V4_HONEST_STATUS.md` 與 `V5_HONEST_STATUS.md`——V4 與 V5 資料生成管線之逐項、自我審查之完成度／限制記錄;為 [03](03-Data-Generation-and-Sensor-Calibration.md) 與 [11](11-Limitations-and-Future-Work.md) 大部分內容之主要來源。
- `PIPELINE_PROGRESS.md`——V2 高解析度資料管線重建之進度記錄。
- `ENVIRONMENT_SETUP.md`——跨機器可重現性指南,為 [07 § 7.3](07-Training-Evaluation-and-Ablation.md) 中區分 `checkpoints_v2`／`v2_fixed`／`v3` 版本演進細節之出處。
- `99_thesis/thesis.md`——本專案最初之論文大綱,為 [01 § 1.4](01-Background-and-Literature-Review.md)與 [11 § 11.7](11-Limitations-and-Future-Work.md) 中 A\* 路徑規劃構想討論之出處。
- 為求架構與數值準確性而直接查閱之原始碼:`03_model/urbangraph.py` 及 `03_model/layers/*.py`、`03_model/loss/*.py`、`02_graph_construction/dataset.py`、`06_deployment/app.py`、`07_optimization/*.py`、`00_config/site_constraints.yaml`。

---
上一頁:[11 · 限制與未來工作](11-Limitations-and-Future-Work.md) · 返回:[00 · 首頁](00-Home.md)
