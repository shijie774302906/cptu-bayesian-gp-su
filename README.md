# cptu-bayesian-gp-su

Explicit, LLM-free Bayesian–Gaussian Process probabilistic models for predicting clay undrained shear strength ($S_u$) from piezocone penetration testing (CPTu) under sparse local calibration.

This repository provides the standalone Python implementations and frozen 25-site historical parameters accompanying:

> **Agent-Assisted Exploration and Mechanism Distillation of Probabilistic Models for Undrained Shear Strength Prediction from CPTu**
> Jie Shi, Chao Shi, and Zhongkun Ouyang (*Computers and Geotechnics*, submitted)

All five models run deterministically in pure `numpy` + `scipy` (~0.05–0.08 s per site on a single CPU core) with no MCMC sampling, no numerical hyperparameter refitting at deployment, and no LLM calls.

---

## Included Models

| Model | Function | Inputs | Structure & Recommended Use |
|---|---|---|---|
| **SG-BGP** *(default)* | `predict_sg_bgp` | Standard CPTu $(X_1, X_2, X_3, B_q)$ | Compact three-formula model combining frozen 25-site LOSO stacking with a local residual GP weighted by a label-free dual-radius support gate. Recommended routine default, especially under sparse or depth-clustered sampling. |
| **EW-BGP** | `predict_ew_bgp` | Standard CPTu $(X_1, X_2, X_3, B_q)$ | Ungated equal-weight Bayesian–GP ($g = 0.5$) sharing the same stacked prior and residual GP. Useful when local calibration covers the full target sounding well or under strong regional extrapolation. |
| **Formula-feature GP fusion** | `predict_formula_gp_fusion` | Standard CPTu $\rightarrow$ 9-formula library | Inverse-variance linear pool of SG-BGP with a GP kernel defined over the four-formula standardized log-strength coordinates. |
| **Expert fusion** | `predict_expert_fusion` | Standard CPTu $\rightarrow$ 9-formula library | Inverse-variance linear pool of SG-BGP with Bayesian model averaging across nine empirical CPTu correlations with linear-$B_q$ residual calibration. |
| **Correlated-error fusion** | `predict_correlated_error_fusion` | Standard CPTu $\rightarrow$ 9-formula library | Inverse-variance linear pool of SG-BGP with a correlated-error normal–inverse-Wishart (NIW) Student-$t$ branch using population-risk simplex weighting. |

All models output exact finite Gaussian-mixture distributions on the normalized log-strength scale $y = \ln(S_u / \sigma_v')$, from which exact predictive medians, central prediction intervals (e.g., 95% PI), physical strength bounds $S_u = \sigma_v' \exp(y)$, and closed-form CRPS are computed directly.

---

## Installation

```bash
git clone https://github.com/shijie774302906/cptu-bayesian-gp-su.git
cd cptu-bayesian-gp-su
pip install -e .
```

Runtime dependencies are strictly `numpy>=1.24` and `scipy>=1.10`.

---

## Quickstart

Pass physical CPTu stresses `(qt, u2, sigma_v, sigma_v_eff)` (plus `u0` if different from `sigma_v - sigma_v_eff`) and sparse local laboratory/field `su` measurements for calibration, or pass pre-normalized indices `(X1, X2, X3, Bq)` and `y = ln(Su / sigma_v_eff)` directly:

```python
from cptu_bayesian_gp import predict_sg_bgp, predict_all_models

# Sparse local calibration records (e.g., 4 laboratory Su tests paired with CPTu)
calibration = {
    "qt": [420.0, 560.0, 710.0, 880.0],           # kPa
    "u2": [290.0, 395.0, 510.0, 640.0],           # kPa
    "sigma_v": [95.0, 130.0, 175.0, 225.0],       # kPa
    "sigma_v_eff": [48.0, 65.0, 88.0, 112.0],     # kPa
    "su": [18.5, 24.0, 31.2, 39.5],               # kPa
}

# Unmeasured CPTu depths to predict (never include labels here)
query = {
    "qt": [490.0, 635.0, 795.0],
    "u2": [342.0, 452.0, 575.0],
    "sigma_v": [112.0, 152.0, 200.0],
    "sigma_v_eff": [56.0, 76.0, 100.0],
}

# 1. Recommended compact default: SG-BGP
pred = predict_sg_bgp(calibration, query)
summary = pred.summary(sigma_v_eff=query["sigma_v_eff"])
print("SG-BGP Su median (kPa):", summary["su_median"].round(2))
print("SG-BGP 95% PI lower   :", summary["su_lower"].round(2))
print("SG-BGP 95% PI upper   :", summary["su_upper"].round(2))

# 2. Run all five models in one pass (reusing the shared SG-BGP backbone)
all_preds = predict_all_models(calibration, query)
for name, p in all_preds.items():
    s = p.summary(sigma_v_eff=query["sigma_v_eff"])
    print(f"{name:26s} -> median Su: {s['su_median'].round(2)}")
```

Run the included end-to-end example:

```bash
python examples/quickstart.py
```

---

## Input Formats & Stacking Weight Selection

- **CPTu input formats** (for both `calibration` and `query`):
  1. Physical stresses: `qt`, `u2`, `sigma_v`, `sigma_v_eff` (optional `u0`, defaulting to `sigma_v - sigma_v_eff`);
  2. Normalized indices: `X1`, `X2`, `X3`, `Bq`;
  3. Log-normalized indices: `logx` of shape `(n, 3)` (`[ln X1, ln X2, ln X3]`) and `bq` of shape `(n,)`.
- **Calibration labels**: either physical `su` (requires `sigma_v_eff`) or normalized `y = ln(Su / sigma_v_eff)`.
- **LOSO stacking weights** (`Table A.2` of the manuscript):
  - By default (`calibration_fraction=None`), the package automatically selects the nearest 25-site historical calibration-count bin for the local calibration sample size $n$.
  - For benchmark reproduction at a nominal calibration percentage ($10\%, 20\%, \dots, 80\%$), pass `calibration_fraction=10` (or `0.10`, etc.).
  - Custom simplex weights `(w1, w2, w3)` can also be passed via `stack_weights=...`.

---

## Frozen Historical Artifacts & Data Notice

`cptu_bayesian_gp/artifacts/frozen_history25.npz` stores only compact sufficient statistics, standardized feature coordinates, Cholesky factors, and fitted prior parameters precomputed from the 25 historical soft-clay sites of CLAY/6/535 (Ching et al., 2014). **No raw third-party laboratory strength records or proprietary external site tables are redistributed in this repository.** All original CPTu datasets analyzed in the manuscript are publicly available from their respective cited sources.

---

## Testing

```bash
pytest
```

---

## License

Released under the [MIT License](LICENSE).
