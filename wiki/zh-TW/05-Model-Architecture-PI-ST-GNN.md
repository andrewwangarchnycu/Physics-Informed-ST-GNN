# 05 · 模型架構:PI-ST-GNN

## 5.1 管線總覽

模型類別為 `UrbanGraph`(`03_model/urbangraph.py`)。其前向傳播依循單一直線管線:

```
輸入 MLP(物件、空氣節點分別處理)
        │
        ▼
逐時 RGCN(3 層,5 種關係型別)  ──┐
        │                          │  (t = 0 額外獨立再執行一次,
        ▼                          │   用以暖啟動 LSTM)
全域環境脈絡 MLP  ── (環境 + 時間) ──►│
        │                          │
        ▼                          ▼
     融合 MLP  ◄─────── 串接 ───────  RGCN(t=0)輸出 → h₀／c₀ 投影
        │
        ▼
   時間 LSTM(以 RGCN 暖啟動,而非零初始化)
        │
        ▼
   輸出 MLP  →  (N_air, T) 預測 UTCI 序列,一次性、非自迴歸輸出
```

## 5.2 輸入編碼器

`InputMLP`(`03_model/layers/input_mlp.py`)是一個共用的小型區塊——`Linear → LayerNorm → ReLU → Dropout → Linear → ReLU`——被實例化兩次,分別採用不同輸入寬度:一次用於物件節點(`in_dim = 7`),一次用於空氣節點(`in_dim = dim_air`,依結構版本為 8／9／10,見 [04](04-Heterogeneous-Graph-Representation.md))。兩者皆投影至相同的 `hidden_dim`(預設 128),正因如此,物件與空氣嵌入向量才能串接為單一節點群體,以進行圖卷積運算。

`GlobalContextMLP`(同一檔案內)則分別以兩個小型 MLP 編碼 7 維環境向量與 2 維時間向量,並將二者串接,產生每一時間步一個寬度為 `hidden_dim + hidden_dim/2` 的環境脈絡向量。此脈絡向量並不進入圖卷積階段——它是在圖卷積完成後才被融合進來(見 5.4 節)。

## 5.3 關係圖卷積(RGCN)

`RGCNBlock`(`03_model/layers/rgcn_block.py`)實作單一層關係卷積,作用於節點群體 `h_all = [h_obj; h_air]` 之上,涵蓋 [04](04-Heterogeneous-Graph-Representation.md) 所述之五種關係型別:

$$h_i^{(l+1)} = \sigma\!\left(\text{LayerNorm}\!\left(W_{\text{self}} h_i^{(l)} + \sum_{r \in \mathcal{R}} \frac{1}{|\mathcal{N}_i^r|} \sum_{j \in \mathcal{N}_i^r} W_r\, h_j^{(l)} \;+\; W_{\text{res}} h_i^{(l)}\right)\right)$$

具體而言,每一關係 $r$ 皆持有一組專屬的線性權重 $W_r$(無偏置項);訊息以 $W_r h_j$ 計算(對每個來源節點 $j$),散射至其目的節點 $i$,並以入度 $|\mathcal{N}_i^r|$(下限鉗制為 1,以避免孤立節點產生除以零的錯誤,同時使其保持不變)作平均。各關係之貢獻加總後,再加上一個獨立的自身迴圈變換 $W_{\text{self}}$,整體再經過殘差連接(`in_dim == out_dim` 時為 `Identity`,否則為一個習得的線性投影)、LayerNorm、以及 PReLU 激活函數,最後才施加 dropout。

`RGCNEncoder` 堆疊 `n_rgcn_layers`(預設 **3** 層)個此類區塊,第一層之後皆為 `hidden_dim → hidden_dim`。此編碼器於 11 個時間步序列的**每一小時皆獨立執行一次**——某小時 $t$ 之空氣節點嶄新編碼,結合該小時之動態邊集合,通過全部 3 層 RGCN,產生 `air_hidden[:, t, :]`。由於 `dynamic_edges` 每小時皆會改變(遮蔭／植栽蒸發散／對流三種關係具時效性——見 [04](04-Heterogeneous-Graph-Representation.md)),這種逐時重新執行的機制,正是遮蔭與風驅動關係得以隨一日之中真正動態變化、而非凍結於初始狀態的關鍵所在。

## 5.4 全域環境脈絡融合

在逐時 RGCN 通過後,產生形狀為 `(N_air, T, hidden_dim)` 的 `air_hidden`,此時環境／時間脈絡向量(由 `GlobalContextMLP` 對整個序列編碼一次,形狀為 `(T, ctx_dim)`)會被廣播至所有空氣節點並串接:`[air_hidden ; ctx_expanded]` → 形狀 `(N_air, T, hidden_dim + ctx_dim)`。一個「融合 MLP」(`Linear → ReLU → Dropout`)將此投影降維至 `lstm_hidden`(預設 **256**),得到 LSTM 將消費之逐時、逐節點輸入序列。

## 5.5 以 RGCN 暖啟動之 LSTM——本架構之核心構想

若一個序列模型自零隱藏／單元狀態初始化,便得純粹依靠資料才能「學會」某場景初期各小時取決於其空間配置這項事實——但這項事實其實早已可得,不需要從冷啟動狀態重新推論。`TemporalLSTM`(`03_model/layers/lstm_layer.py`)藉由直接從 RGCN 於 $t=0$ 時之空間編碼結果,推導其初始隱藏狀態與單元狀態,避開了此一問題:

$$h_0 = \tanh\!\big(\text{Linear}_h(h^{\text{RGCN}}_{v, t_0})\big), \qquad c_0 = \tanh\!\big(\text{Linear}_c(h^{\text{RGCN}}_{v, t_0})\big)$$

在程式碼中,`UrbanGraph.forward()` 會**額外獨立**再執行一次 RGCN 編碼器,僅針對 $t=0$ 之節點群體與邊集合,單純為取得此一種子嵌入(`h0_air`),再線性投影自 `hidden_dim` 至 `lstm_hidden`,作為 `h0_feat` 餵入 `TemporalLSTM`。LSTM 本身為標準的 `nn.LSTM`(預設 `num_layers = 1`、`batch_first = True`),作用於融合後 `(N_air, T, lstm_hidden)` 的序列之上——亦即**每一個空氣節點各自是一條獨立的 LSTM 序列**,長度 $T=11$,空間上的訊息僅透過逐時 RGCN 嵌入與此暖啟動種子傳入,節點與節點之間並無任何顯式的遞迴連接。

選擇使用 LSTM(而非例如 Transformer)這項設計決策,程式碼本身的說明理由是:此問題並非一般性的長距離序列建模問題,而是一個短(11 步)、且高度馬可夫性質的物理過程(某小時的熱狀態絕大部分取決於前一小時的狀態,加上該小時的邊界驅動)——這正好發揮 LSTM 之所長,而不必為如此短的序列付出 Transformer 二次方複雜度之注意力機制成本。

## 5.6 輸出層與非自迴歸預測

`OutputMLP`(`03_model/layers/output_mlp.py`,預設為 2 層 MLP)僅讀取 LSTM 之**最終**隱藏狀態 `lstm_out[:, -1, :]`,直接映射為一個 `(N_air, T)` 張量——即每一個空氣節點完整 11 小時的 UTCI 軌跡,一次性預測完成。這是一項刻意的設計選擇:若採自迴歸、逐時解碼之方式,每小時的預測結果須回饋作為下一小時的輸入,誤差將沿序列累積;而從單一摘要狀態一次性預測整條軌跡,則完全避開此一失效模式,代價是要求 LSTM 最終狀態必須已編碼全日動態所需的一切資訊。

## 5.7 預設超參數

| 參數 | 預設值 | 意義 |
|---|---|---|
| `hidden_dim` | 128 | 物件／空氣編碼器與 RGCN 層之寬度 |
| `n_rgcn_layers` | 3 | 每小時堆疊之 RGCN 區塊數量 |
| `lstm_hidden` | 256 | LSTM 隱藏／單元狀態寬度 |
| `lstm_layers` | 1 | 堆疊之 LSTM 層數 |
| `out_timesteps` | 11 | 預測序列長度(08:00–18:00) |
| `dropout` | 0.1 | 貫穿編碼器、RGCN 區塊、融合層與 LSTM 輸出 |
| `dim_air` | 9(V2 結構;見 [04](04-Heterogeneous-Graph-Representation.md)) | 空氣節點輸入特徵寬度 |

總可學習參數量約為 **125 萬**——具體而言,V4 權重為 1,252,622,V5-300 權重為 1,252,750(兩者皆 `dim_air = 9`;此微小差異反映各訓練執行過程中偶發的差異,而非架構本身之變更)。`build_model(cfg)` 直接由一個純字典(讀自 `00_config/urbangraph_params.yaml`)建構 `UrbanGraph`,因此超參數由設定檔驅動,而非於各呼叫點寫死。

## 5.8 訓練時期損失函數進入點

`UrbanGraph.compute_loss()` 是唯一將前向傳播結果組裝成完整訓練目標函數的地方,結合了純資料保真度損失、物理資訊懲罰項,以及(可選的)真實感測器直接監督訊號:

```python
l_data  = data_loss(pred, target, quality_w)
l_phys  = total_physics_loss(pred, svf, in_shadow, sol_alt_seq, bldg_height, lambdas)
l_sense = sensor_supervision_loss(pred, sensor_utci, sensor_mask)   # 若可用
l_total = l_data + l_phys + lambda_sense * l_sense
```

各項損失(包含三項物理懲罰之完整數學式)之詳細內容,見 [06 · 物理資訊損失函數](06-Physics-Informed-Loss-Function.md)。

---
上一頁:[04 · 異質圖表示法](04-Heterogeneous-Graph-Representation.md) · 下一頁:[06 · 物理資訊損失函數](06-Physics-Informed-Loss-Function.md)
