# 06 · 物理資訊損失函數

## 6.1 複合式目標函數

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{data}} + \mathcal{L}_{\text{physics}} + \lambda_{\text{sense}}\, \mathcal{L}_{\text{sensor}}, \qquad \mathcal{L}_{\text{physics}} = \mathcal{L}_{\text{rad}} + \mathcal{L}_{\text{temp}} + \mathcal{L}_{\text{wind}}$$

本專案並未直接離散化控制方程式(例如 Navier–Stokes 方程式),而是將每一物理項表示為一個**可微分之軟性約束**:當預測結果已符合該物理關係時懲罰值為零,違反程度愈大則懲罰值愈大(依各項而定,呈二次方或線性成長)。這正是 PINN 方法有別於灰箱模型之關鍵特徵——該區別詳見 [01 · 研究背景與文獻回顧,第 1.2.3 節](01-Background-and-Literature-Review.md)。三項物理損失皆實作於 `03_model/loss/physics_penalty.py`;資料損失與感測損失則位於 `03_model/loss/data_loss.py`。

## 6.2 資料保真度項

$$\mathcal{L}_{\text{data}} = \frac{1}{N \cdot T}\sum_{i,t} w_t\,\big(\hat{u}_{i,t} - u_{i,t}\big)^2$$

預測值與參考(代理)UTCI 之間的一般化遮罩均方誤差(MSE),可選配逐時品質權重 $w_t \in [0,1]$(例如用以降低校準可信度較低時段之權重);未提供權重時則化簡為一般均方誤差。

## 6.3 輻射約束

$$\mathcal{L}_{\text{rad}} = \frac{\lambda_1}{|T_{\odot}|} \sum_{t \in T_{\odot}} \Big[\max\!\big(0,\ \bar{u}_{\text{shade},t} - \bar{u}_{\text{sun},t} + \delta_{\text{rad}}\big)\Big]^2$$

- $T_{\odot} = \{t : \alpha_t > 10°\}$——太陽仰角超過 10 度之時段,亦即排除日出／日落前後、日照與遮蔭區尚無法有意義區分之時段。
- $\bar{u}_{\text{sun},t}$、$\bar{u}_{\text{shade},t}$——第 $t$ 小時,日照節點(SVF > 0.5 且未處於遮蔭中)與遮蔭節點(SVF < 0.5 且處於遮蔭中)之預測 UTCI 平均值。
- $\delta_{\text{rad}} = 0.5$(標準化單位)——一個容許的小幅邊際值,依訓練資料分布校準而得。
- $\lambda_1 = 0.1$(預設權重,經 Optuna 調校)。

**此項所強制之物理關係:** 在任何具有意義太陽仰角之時段,平均而言,遮蔭開放空間之預測值不應比日照開放空間高出超過此一邊際值。此為消融研究(見 [07](07-Training-Evaluation-and-Ablation.md))中,單一物理項所帶來準確度提升幅度最大者——它直接針對本專案自身分析所辨識出、純資料驅動模型在夏季正午條件下最常犯的物理錯誤。

## 6.4 時間平滑性約束

$$\mathcal{L}_{\text{temp}} = \frac{\lambda_2}{N(T-1)} \sum_{i=1}^{N} \sum_{t=1}^{T-1} \max\!\big(0,\ |\hat{u}_{i,t} - \hat{u}_{i,t-1}| - \Delta_{\max}\big)$$

- $\Delta_{\max} = 0.625$(標準化單位),對應之物理上限約為每小時 **5°C**,其立論基礎為高密度都市材料(混凝土、瀝青)之熱慣性,會抑制逐時溫度變化的劇烈程度。
- $\lambda_2 = 0.05$(預設權重)。

**此項所強制之物理關係:** 任一空氣節點,若逐時 UTCI 變化超出此上限,超出部分將被線性懲罰。本專案自身之限制說明明確指出,此常數為經物理推論、依訓練資料分布校準所得之數值,而非普世成立之定律:在低熱慣性之情境下,此上限可能過於保守;未來工作規劃將此懲罰項改為依延遲修正之熱質量模型而定,而非單一固定門檻值(見 [11](11-Limitations-and-Future-Work.md))。

## 6.5 風阻塞約束

$$\mathcal{L}_{\text{wind}} = \frac{\lambda_3}{|\mathcal{N}_{\text{tall}}|\cdot T} \sum_{i \in \mathcal{N}_{\text{tall}}} \sum_{t=1}^{T} \max\!\big(0,\ \hat{u}_{i,t} - (\bar{u}_t + 1.5\,\sigma_t)\big)$$

- $\mathcal{N}_{\text{tall}} = \{i : b_i > 0.4\}$——鄰近高層建物之空氣節點,其中 $b_i$ 為該節點標準化後之鄰近建物高度特徵(門檻值 0.4,依 50 m 標準化除數換算,約對應真實高度 >20 m)。
- $\bar{u}_t$、$\sigma_t$——第 $t$ 小時,**所有**空氣節點預測 UTCI 之空間平均值與標準差。
- $\lambda_3 = 0.05$(預設權重)。

**此項所強制之物理關係:** 高層建物附近(潛在的背風／尾流堆積區域)之預測 UTCI,不應超出全場景平均值 1.5 個標準差以上,以懲罰純資料驅動模型原本沒有理由主動避免的不合理局部熱堆積現象。

## 6.6 感測監督項

$$\mathcal{L}_{\text{sensor}} = \text{MSE}\big(\hat{u}[\text{mask}],\ u_{\text{sensor}}[\text{mask}]\big)$$

於存在真實 MOENV IoT 讀值(`sensor_utci`)且經布林遮罩 `mask` 標記為有效之處,模型會直接以該實測值進行監督,而不僅止於物理代理目標——這是疊加於代理擬合資料損失之上、貨真價實的實測校準訊號。此項於複合式目標函數中權重為 $\lambda_{\text{sense}} = 0.5$,亦是本專案誠實現況文件中所述、V4／V5 結果較先前純程序化資料集生成更具實證可信度之原因所在:300 個場景中有 281 個攜帶真正的 `sensor_utci` 監督訊號(見 [03](03-Data-Generation-and-Sensor-Calibration.md)、[07](07-Training-Evaluation-and-Ablation.md))。

## 6.7 權重選定與敏感度分析

預設權重 $\lambda_1 = 0.1$、$\lambda_2 = 0.05$、$\lambda_3 = 0.05$ 係透過 **Optuna** 超參數搜尋所選定,而非人工調校;論文手稿附錄 B 另報告了一項敏感度分析,分別將每個 $\lambda$ 值於 $\{0, 0.01, 0.05, 0.1, 0.2\}$ 範圍內獨立掃描、其餘兩者固定。三項門檻值($\delta_{\text{rad}}$、$\Delta_{\max}$,以及風力項之 $1.5\sigma$ 觸發條件)皆為經物理推論、依訓練資料分布校準所得之數值,而非由第一原理解析推導而來——這是一項明確、已被承認的簡化,而非疏漏(見 [11 · 限制與未來工作](11-Limitations-and-Future-Work.md))。

---
上一頁:[05 · 模型架構:PI-ST-GNN](05-Model-Architecture-PI-ST-GNN.md) · 下一頁:[07 · 訓練、評估與消融研究](07-Training-Evaluation-and-Ablation.md)
