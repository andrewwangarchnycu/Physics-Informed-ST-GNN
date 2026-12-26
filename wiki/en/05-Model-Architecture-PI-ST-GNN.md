# 05 · Model Architecture: PI-ST-GNN

## 5.1 Pipeline at a glance

The model class is `UrbanGraph` (`03_model/urbangraph.py`). Its forward pass follows one straight pipeline:

```
Input MLP (object, air, separately)
        │
        ▼
per-hour RGCN (3 layers, 5 relation types)  ──┐
        │                                      │  (t = 0 also run once more,
        ▼                                      │   standalone, to seed the LSTM)
Global-Context MLP  ── (environment + time) ──►│
        │                                      │
        ▼                                      ▼
     Fusion MLP  ◄─────────── concat ─────────  RGCN(t=0) output → h₀ / c₀ projection
        │
        ▼
   Temporal LSTM (warm-started from RGCN, not zero-initialised)
        │
        ▼
   Output MLP  →  (N_air, T) predicted UTCI sequence, one shot, non-autoregressive
```

## 5.2 Input encoders

`InputMLP` (`03_model/layers/input_mlp.py`) is a small shared block — `Linear → LayerNorm → ReLU → Dropout → Linear → ReLU` — instantiated twice with different input widths: once for object nodes (`in_dim = 7`) and once for air nodes (`in_dim = dim_air`, 8/9/10 depending on schema version, see [04](04-Heterogeneous-Graph-Representation.md)). Both project into the same `hidden_dim` (default 128), which is what allows object and air embeddings to be concatenated into one node population for graph convolution.

`GlobalContextMLP`, in the same file, separately encodes the 7-D environment vector and 2-D time vector through two small MLPs and concatenates them, producing a `hidden_dim + hidden_dim/2`-wide context vector per time step. This context never enters the graph convolution — it is fused in afterwards (§5.4).

## 5.3 Relational Graph Convolution (RGCN)

`RGCNBlock` (`03_model/layers/rgcn_block.py`) implements one relational-convolution layer over the node population `h_all = [h_obj; h_air]`, for the five relation types described in [04](04-Heterogeneous-Graph-Representation.md):

$$h_i^{(l+1)} = \sigma\!\left(\text{LayerNorm}\!\left(W_{\text{self}} h_i^{(l)} + \sum_{r \in \mathcal{R}} \frac{1}{|\mathcal{N}_i^r|} \sum_{j \in \mathcal{N}_i^r} W_r\, h_j^{(l)} \;+\; W_{\text{res}} h_i^{(l)}\right)\right)$$

Concretely, per relation $r$ the block holds a dedicated linear weight $W_r$ (no bias); messages are computed as $W_r h_j$ for every source $j$, scattered to their destination $i$ and averaged by in-degree $|\mathcal{N}_i^r|$ (clamped to at least 1, so isolated nodes are untouched rather than producing a division by zero). Relation contributions are summed, a separate self-loop transform $W_{\text{self}}$ is added, and the whole thing goes through a residual connection (`Identity` when `in_dim == out_dim`, else a learned linear projection), LayerNorm, and a PReLU activation, with dropout applied last.

`RGCNEncoder` stacks `n_rgcn_layers` (default **3**) of these blocks, all at `hidden_dim → hidden_dim` after the first. The encoder is applied **independently at every hour** of the 11-step sequence — a fresh air-node encoding for hour $t$, combined with that hour's dynamic edge set, is passed through all 3 RGCN layers, producing `air_hidden[:, t, :]`. Because `dynamic_edges` changes every hour (shadow/veg_et/convective are hour-specific — see [04](04-Heterogeneous-Graph-Representation.md)), this per-hour re-run is what lets shading and wind-driven relations genuinely vary through the day rather than being frozen at their initial state.

## 5.4 Global-context fusion

After the per-hour RGCN pass produces `air_hidden` of shape `(N_air, T, hidden_dim)`, the environment/time context (encoded once for the whole sequence by `GlobalContextMLP`, shape `(T, ctx_dim)`) is broadcast across all air nodes and concatenated: `[air_hidden ; ctx_expanded]` → shape `(N_air, T, hidden_dim + ctx_dim)`. A `Fusion MLP` (`Linear → ReLU → Dropout`) projects this down to `lstm_hidden` (default **256**), giving the per-hour, per-node input sequence the LSTM will consume.

## 5.5 RGCN-warm-started LSTM — the architecture's central idea

A plain sequence model initialised from zero hidden/cell state has to *learn*, purely from data, that a scene's early hours depend on its spatial layout — a fact that is already available and does not need to be inferred from a cold start. `TemporalLSTM` (`03_model/layers/lstm_layer.py`) avoids this by deriving its initial hidden and cell state directly from the RGCN's own spatial encoding at $t=0$:

$$h_0 = \tanh\!\big(\text{Linear}_h(h^{\text{RGCN}}_{v, t_0})\big), \qquad c_0 = \tanh\!\big(\text{Linear}_c(h^{\text{RGCN}}_{v, t_0})\big)$$

In code, `UrbanGraph.forward()` runs the RGCN encoder *one extra time*, standalone, on the $t=0$ node population and edge set, purely to obtain this seed embedding (`h0_air`), which is then linearly projected from `hidden_dim` to `lstm_hidden` and fed to `TemporalLSTM` as `h0_feat`. The LSTM itself is a standard `nn.LSTM` (`num_layers = 1` by default, `batch_first = True`), operating over the fused `(N_air, T, lstm_hidden)` sequence — i.e. **each air node is its own independent LSTM sequence**, of length $T=11$, spatially informed only through the per-hour RGCN embeddings and this warm-start seed, not through any explicit recurrent connection between nodes.

The design choice to use an LSTM at all — rather than, say, a Transformer — is explained in the code's own reasoning: this is not a general long-range sequence-modelling problem, it is a short (11-step), strongly Markovian physical process (this hour's thermal state is overwhelmingly determined by the previous hour's state plus this hour's forcing), which plays to an LSTM's strengths without paying a Transformer's quadratic-attention cost for a sequence this short.

## 5.6 Output head and non-autoregressive prediction

`OutputMLP` (`03_model/layers/output_mlp.py`, a 2-layer MLP by default) takes only the LSTM's **final** hidden state, `lstm_out[:, -1, :]`, and maps it directly to an `(N_air, T)` tensor — the entire 11-hour UTCI trajectory for every air node, predicted in one shot. This is a deliberate choice: an autoregressive, hour-by-hour decoder would need to feed each hour's prediction back in as the next hour's input, accumulating error across the sequence; predicting the whole trajectory from one summary state avoids that failure mode entirely, at the cost of requiring the final LSTM state to already encode everything needed about the full-day dynamic.

## 5.7 Default hyperparameters

| Parameter | Default | Meaning |
|---|---|---|
| `hidden_dim` | 128 | Width of object/air encoders and RGCN layers |
| `n_rgcn_layers` | 3 | Number of stacked RGCN blocks per hour |
| `lstm_hidden` | 256 | LSTM hidden/cell state width |
| `lstm_layers` | 1 | Stacked LSTM layers |
| `out_timesteps` | 11 | Predicted sequence length (08:00–18:00) |
| `dropout` | 0.1 | Applied throughout encoders, RGCN blocks, fusion and LSTM output |
| `dim_air` | 9 (V2 schema; see [04](04-Heterogeneous-Graph-Representation.md)) | Air-node input feature width |

Total learnable parameters are on the order of **1.25 million** — specifically 1,252,622 for the V4 checkpoint and 1,252,750 for the V5-300 checkpoint (both `dim_air = 9`; the small difference reflects incidental differences between training runs rather than an architecture change). `build_model(cfg)` constructs a `UrbanGraph` directly from a plain dict (as loaded from `00_config/urbangraph_params.yaml`), so hyperparameters are configuration-driven rather than hard-coded at each call site.

## 5.8 Training-time loss entry point

`UrbanGraph.compute_loss()` is the single place that assembles the full training objective from a forward pass's output, bundling together the plain data-fidelity loss, the physics-informed penalty terms, and (optionally) direct real-sensor supervision:

```python
l_data  = data_loss(pred, target, quality_w)
l_phys  = total_physics_loss(pred, svf, in_shadow, sol_alt_seq, bldg_height, lambdas)
l_sense = sensor_supervision_loss(pred, sensor_utci, sensor_mask)   # if available
l_total = l_data + l_phys + lambda_sense * l_sense
```

Full detail on each term — including the exact equations for the three physics penalties — is in [06 · Physics-Informed Loss Function](06-Physics-Informed-Loss-Function.md).

---
Previous: [04 · Heterogeneous Graph Representation](04-Heterogeneous-Graph-Representation.md) · Next: [06 · Physics-Informed Loss Function](06-Physics-Informed-Loss-Function.md)
