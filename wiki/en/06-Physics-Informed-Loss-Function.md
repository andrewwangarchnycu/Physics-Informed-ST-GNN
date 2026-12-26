# 06 · Physics-Informed Loss Function

## 6.1 Composite objective

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{data}} + \mathcal{L}_{\text{physics}} + \lambda_{\text{sense}}\, \mathcal{L}_{\text{sensor}}, \qquad \mathcal{L}_{\text{physics}} = \mathcal{L}_{\text{rad}} + \mathcal{L}_{\text{temp}} + \mathcal{L}_{\text{wind}}$$

Rather than discretising governing equations (e.g. Navier–Stokes) directly, each physics term is a **differentiable soft constraint**: a penalty that is zero when a prediction already respects the physical relationship and grows (quadratically or linearly, depending on the term) the further a prediction violates it. This is the defining feature of the PINN approach as distinct from a grey-box model — see [01 · Background and Literature Review, §1.2.3](01-Background-and-Literature-Review.md) for that distinction. All three terms are implemented in `03_model/loss/physics_penalty.py`; the data and sensor terms are in `03_model/loss/data_loss.py`.

## 6.2 Data fidelity term

$$\mathcal{L}_{\text{data}} = \frac{1}{N \cdot T}\sum_{i,t} w_t\,\big(\hat{u}_{i,t} - u_{i,t}\big)^2$$

Plain masked MSE between predicted and reference (proxy) UTCI, with an optional per-timestep quality weight $w_t \in [0,1]$ (used, for example, to down-weight hours whose calibration is less trustworthy); when no weights are supplied it reduces to ordinary mean-squared error.

## 6.3 Radiation constraint

$$\mathcal{L}_{\text{rad}} = \frac{\lambda_1}{|T_{\odot}|} \sum_{t \in T_{\odot}} \Big[\max\!\big(0,\ \bar{u}_{\text{shade},t} - \bar{u}_{\text{sun},t} + \delta_{\text{rad}}\big)\Big]^2$$

- $T_{\odot} = \{t : \alpha_t > 10°\}$ — hours whose solar altitude exceeds 10°, i.e. excluding near-sunrise/sunset hours when sunlit and shaded zones are not yet meaningfully distinguishable.
- $\bar{u}_{\text{sun},t}$, $\bar{u}_{\text{shade},t}$ — the mean predicted UTCI, at hour $t$, over sunlit nodes ($\text{SVF} > 0.5$ and not currently in shadow) and shaded nodes ($\text{SVF} < 0.5$ and in shadow) respectively.
- $\delta_{\text{rad}} = 0.5$ (normalised units) — a small allowed margin, calibrated on the training distribution.
- $\lambda_1 = 0.1$ (default weight, Optuna-tuned).

**What it enforces:** on average, at any hour with meaningful sun angle, shaded open space should not be predicted hotter than sunlit open space by more than the margin. This is the single physics term that produced the largest measurable accuracy gain in the ablation study (see [07](07-Training-Evaluation-and-Ablation.md)) — it directly targets what the project's own analysis identifies as the most frequent physical violation a purely data-driven model makes under summer midday conditions.

## 6.4 Temporal smoothness constraint

$$\mathcal{L}_{\text{temp}} = \frac{\lambda_2}{N(T-1)} \sum_{i=1}^{N} \sum_{t=1}^{T-1} \max\!\big(0,\ |\hat{u}_{i,t} - \hat{u}_{i,t-1}| - \Delta_{\max}\big)$$

- $\Delta_{\max} = 0.625$ (normalised units), intended to correspond to a physical cap of roughly **5 °C/hour**, motivated by the thermal inertia of dense urban materials (concrete, asphalt) which dampens how quickly hourly temperatures can swing.
- $\lambda_2 = 0.05$ (default weight).

**What it enforces:** an hour-to-hour UTCI jump beyond the cap, at any single air node, is penalised linearly past the threshold. The project's own limitations note is explicit that this constant is a physically-reasoned, training-distribution-calibrated value, not a universal law: in low-thermal-mass contexts the cap may be too conservative, and future work is planned to condition the penalty on a lag-adjusted thermal-mass model rather than a single fixed threshold (see [11](11-Limitations-and-Future-Work.md)).

## 6.5 Wind obstruction constraint

$$\mathcal{L}_{\text{wind}} = \frac{\lambda_3}{|\mathcal{N}_{\text{tall}}|\cdot T} \sum_{i \in \mathcal{N}_{\text{tall}}} \sum_{t=1}^{T} \max\!\big(0,\ \hat{u}_{i,t} - (\bar{u}_t + 1.5\,\sigma_t)\big)$$

- $\mathcal{N}_{\text{tall}} = \{i : b_i > 0.4\}$ — air nodes proximal to tall buildings, where $b_i$ is the node's normalised nearby-building-height feature (threshold 0.4 corresponds to roughly >20 m real height, given the 50 m normalisation divisor).
- $\bar{u}_t$, $\sigma_t$ — the spatial mean and standard deviation of predicted UTCI across *all* air nodes at hour $t$.
- $\lambda_3 = 0.05$ (default weight).

**What it enforces:** predicted UTCI near tall buildings (candidate leeward/wake-accumulation zones) should not run away above the scene-wide mean by more than 1.5 standard deviations, penalising unrealistic localized heat pooling that a purely data-driven model has no reason to avoid on its own.

## 6.6 Sensor supervision term

$$\mathcal{L}_{\text{sensor}} = \text{MSE}\big(\hat{u}[\text{mask}],\ u_{\text{sensor}}[\text{mask}]\big)$$

Where a real MOENV IoT reading (`sensor_utci`) exists and is marked valid by a boolean `mask`, the model is directly supervised against that observation rather than only the physics-proxy target — a genuine empirical grounding signal layered on top of the proxy-fitted data loss. This term is weighted by $\lambda_{\text{sense}} = 0.5$ in the composite objective and is what the project's honest-status documents describe as the reason V4/V5 results are more empirically credible than the earlier purely-procedural dataset generations: 281 of 300 scenarios carry a genuine `sensor_utci` supervision signal (see [03](03-Data-Generation-and-Sensor-Calibration.md), [07](07-Training-Evaluation-and-Ablation.md)).

## 6.7 Weight selection and sensitivity

Default weights $\lambda_1 = 0.1$, $\lambda_2 = 0.05$, $\lambda_3 = 0.05$ were selected via an **Optuna** hyperparameter search rather than hand-tuned, and a sensitivity analysis sweeping each $\lambda$ independently over $\{0, 0.01, 0.05, 0.1, 0.2\}$ while holding the other two fixed is reported in the paper draft's Appendix B. All three thresholds ($\delta_{\text{rad}}$, $\Delta_{\max}$, and the $1.5\sigma$ wind trigger) are physically reasoned and calibrated on the training distribution rather than derived analytically from first principles — an explicit, acknowledged simplification rather than an oversight (see [11 · Limitations and Future Work](11-Limitations-and-Future-Work.md)).

---
Previous: [05 · Model Architecture: PI-ST-GNN](05-Model-Architecture-PI-ST-GNN.md) · Next: [07 · Training, Evaluation and Ablation](07-Training-Evaluation-and-Ablation.md)
