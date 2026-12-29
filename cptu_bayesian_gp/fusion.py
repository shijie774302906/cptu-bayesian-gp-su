"""Three multi-formula fusion extensions built on the SG-BGP anchor.

Implements the three frozen fusion models retained in the manuscript:
  1. Formula-feature GP fusion (H10-r3)
  2. Expert fusion (H03-r4)
  3. Correlated-error fusion (H06-r4)
"""
from __future__ import annotations

import itertools
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.special import logsumexp, roots_genlaguerre

from .backbone import (
    _combine_backbone,
    _gp_target_mixture,
    compute_support_gate,
    load_frozen_artifacts,
    predict_gp_branch,
    predict_stack_branch,
    resolve_stack_weights,
)
from .data_types import PreparedSite, prepare_site_inputs
from .mixture import MixturePrediction, inverse_variance_pool


def _formula_logs(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    logs = np.full(values.shape, np.nan, dtype=np.float64)
    logs[mask] = np.log(values[mask])
    return logs


# ---------------------------------------------------------------------------
# 1. Formula-feature GP fusion (H10-r3)
# ---------------------------------------------------------------------------


def _predict_formula_gp_branch(site: PreparedSite) -> Tuple[MixturePrediction, Dict[str, Any]]:
    art = load_frozen_artifacts()
    eligible_hist = art["h10_eligible_cols"].tolist()  # [0, 1, 3, 4]
    target_ok = site.cal_formula_mask.all(axis=0) & site.query_formula_mask.all(axis=0)

    local_indices = [i for i, col in enumerate(eligible_hist) if bool(target_ok[col])]
    if not local_indices:
        raise ValueError("No formula in the historical four-formula subset [0, 1, 3, 4] spans calibration and query.")
    retained_cols = [eligible_hist[i] for i in local_indices]
    bitmask = sum(1 << i for i in local_indices)

    sub = art["h10_subsets"][bitmask]
    d = len(local_indices)
    norm_factor = np.sqrt(2.0 / d)

    centers = art["h10_formula_centers"][local_indices]
    scales = art["h10_formula_scales"][local_indices]
    hx_geom = art["h10_hx_log_std"][:, local_indices] * norm_factor

    c_logs = _formula_logs(site.cal_formula_values, site.cal_formula_mask)
    q_logs = _formula_logs(site.query_formula_values, site.query_formula_mask)
    cx_geom = ((c_logs[:, retained_cols] - centers) / scales) * norm_factor
    qx_geom = ((q_logs[:, retained_cols] - centers) / scales) * norm_factor

    # Local site-affine basis remains standardized (ln X1, Bq) centered at target calibration mean.
    gp_center, gp_scale = art["gp_center"], art["gp_scale"]
    cx_std = (np.column_stack((site.cal_logx[:, 0], site.cal_bq)) - gp_center) / gp_scale
    qx_std = (np.column_stack((site.query_logx[:, 0], site.query_bq)) - gp_center) / gp_scale
    target_center = cx_std.mean(axis=0)
    cb, qb = cx_std - target_center, qx_std - target_center

    co = site.cal_logx[:, 0] - np.log(15.0)
    qo = site.query_logx[:, 0] - np.log(15.0)
    cr = site.cal_y - co

    w, m, s = _gp_target_mixture(
        cx_geom,
        qx_geom,
        cb,
        qb,
        cr,
        qo,
        hx_geom,
        sub["hchol"],
        sub["hinv_one"],
        sub["hdenom"],
        sub["hmean"],
        sub["halpha"],
        sub["theta"],
    )
    branch = MixturePrediction(weights=w, locations=m, scales=s, model_name="formula_gp_branch")
    return branch, {"retained_formula_indices": retained_cols}


def _formula_gp_from_site(site: PreparedSite, anchor: MixturePrediction) -> MixturePrediction:
    branch, detail = _predict_formula_gp_branch(site)
    pooled, _ = inverse_variance_pool(
        anchor,
        branch,
        model_name="Formula-feature GP fusion",
        extra_metadata={**anchor.metadata, **detail},
    )
    return pooled


# ---------------------------------------------------------------------------
# 2. Expert fusion (H03-r4)
# ---------------------------------------------------------------------------


def _predict_expert_branch(site: PreparedSite) -> Tuple[MixturePrediction, Dict[str, Any]]:
    art = load_frozen_artifacts()
    cf = _formula_logs(site.cal_formula_values, site.cal_formula_mask)
    qf = _formula_logs(site.query_formula_values, site.query_formula_mask)
    cm, qm = site.cal_formula_mask, site.query_formula_mask
    cy = site.cal_y

    center, spread = art["h03_bq_center"], art["h03_bq_spread"]
    cz = np.column_stack((np.ones(len(site.cal_bq)), (site.cal_bq - center) / spread))
    qz = np.column_stack((np.ones(len(site.query_bq)), (site.query_bq - center) / spread))

    indices = list(range(9))
    eligible = qm[:, indices] & np.all(cm[:, indices], axis=0)[None, :]
    if np.any(~np.any(eligible, axis=1)):
        raise ValueError("No empirical formula is valid across all calibration rows and every query row.")

    nquery = len(qf)
    ncomponents = 48 * len(indices)
    logweights = np.full((nquery, ncomponents), -np.inf, dtype=np.float64)
    locations = np.full((nquery, ncomponents), float(cy.mean()), dtype=np.float64)
    scales = np.ones((nquery, ncomponents), dtype=np.float64)

    nodes, q_weights = roots_genlaguerre(48, 2.0)
    q_weights = q_weights / q_weights.sum()
    gram = cz.T @ cz

    for slot, j in enumerate(indices):
        qk = eligible[:, slot]
        if not np.any(qk):
            continue
        mu = art["h03_prior_mu"][j]
        cov = art["h03_prior_cov"][j]
        noise = float(art["h03_prior_noise"][j])
        prior_prec = np.linalg.inv(cov)
        sign, logdet_cov = np.linalg.slogdet(cov)
        if sign <= 0:
            raise ValueError(f"Invalid historical prior covariance for formula {j}.")

        y_res = cy - cf[:, j]
        rhs = cz.T @ y_res
        variances = 2.0 * noise / nodes
        qz_sub = qz[qk]
        qf_sub = qf[qk, j]

        locs_j, scales_j, joint_w_j = [], [], []
        for var_val, qw in zip(variances, q_weights):
            prec = prior_prec + gram / var_val
            post_cov = np.linalg.inv(prec)
            beta = post_cov @ (prior_prec @ mu + rhs / var_val)
            err = y_res - cz @ beta
            shift = beta - mu
            quad = float(err @ err) / var_val + float(shift @ prior_prec @ shift)
            sign_p, logdet_prec = np.linalg.slogdet(prec)
            if sign_p <= 0:
                raise ValueError(f"Invalid posterior precision for formula {j}.")
            logdet_marg = len(y_res) * np.log(var_val) + logdet_cov + logdet_prec
            joint_w_j.append(np.log(float(qw)) - 0.5 * (logdet_marg + quad))
            param_var = np.sum((qz_sub @ post_cov) * qz_sub, axis=1)
            if np.any(param_var < -1e-8):
                raise ValueError("Negative predictive parameter variance in expert branch.")
            locs_j.append(qf_sub + qz_sub @ beta)
            scales_j.append(np.sqrt(var_val + np.maximum(param_var, 0.0)))

        cols = slice(48 * slot, 48 * (slot + 1))
        logweights[qk, cols] = np.asarray(joint_w_j, dtype=np.float64)[None, :]
        locations[qk, cols] = np.column_stack(locs_j)
        scales[qk, cols] = np.column_stack(scales_j)

    logweights -= logsumexp(logweights, axis=1, keepdims=True)
    weights = np.exp(logweights)
    expert_posterior = weights.reshape(nquery, len(indices), 48).sum(axis=2)
    branch = MixturePrediction(weights=weights, locations=locations, scales=scales, model_name="expert_branch")
    return branch, {"expert_posterior_weights": expert_posterior}


def _expert_from_site(site: PreparedSite, anchor: MixturePrediction) -> MixturePrediction:
    branch, detail = _predict_expert_branch(site)
    pooled, _ = inverse_variance_pool(
        anchor,
        branch,
        model_name="Expert fusion",
        extra_metadata={**anchor.metadata, **detail},
    )
    return pooled


# ---------------------------------------------------------------------------
# 3. Correlated-error fusion (H06-r4)
# ---------------------------------------------------------------------------


def _simplex_qp(covariance: np.ndarray) -> Tuple[np.ndarray, float]:
    """Exact active-set simplex QP solver minimizing w^T Q w over the probability simplex."""
    q = np.asarray(covariance, dtype=np.float64)
    m = len(q)
    if q.shape != (m, m) or not (1 <= m <= 12) or not np.isfinite(q).all():
        raise ValueError("Invalid covariance matrix for simplex QP.")
    if not np.allclose(q, q.T, rtol=0.0, atol=1e-12):
        raise ValueError("Covariance matrix is not symmetric.")
    np.linalg.cholesky(q)
    a = q / max(float(np.max(np.diag(q))), 1e-15)

    best = None
    for size in range(1, m + 1):
        for subset in itertools.combinations(range(m), size):
            ix = list(subset)
            v = np.linalg.solve(a[np.ix_(ix, ix)], np.ones(size))
            if v.sum() <= 0.0:
                continue
            v /= v.sum()
            if v.min() < -1e-10:
                continue
            w = np.zeros(m, dtype=np.float64)
            w[ix] = np.maximum(v, 0.0)
            w /= w.sum()
            risk = float(w @ a @ w)
            if best is None or risk < best[0]:
                best = (risk, w)
    if best is None:
        raise ValueError("No feasible simplex QP solution found.")

    risk, w = best
    grad = a @ w
    active = w > 1e-8
    inactive_err = float(max(0.0, np.max(risk - grad[~active]))) if (~active).any() else 0.0
    kkt = max(float(np.max(np.abs(grad[active] - risk))), inactive_err)
    if kkt > 1e-7 or abs(float(w.sum()) - 1.0) > 1e-12 or float(w.min()) < 0.0:
        raise ValueError(f"Simplex QP KKT verification failed (kkt={kkt}).")
    return w, kkt


def _h06_historical_prior(keep: Tuple[int, ...], separate_noise: bool) -> Tuple[np.ndarray, np.ndarray]:
    """Retrieve exact site-balanced historical NIW prior moments for formula subset ``keep``."""
    art = load_frozen_artifacts()
    m = len(keep)
    base_cov = 0.25 * (0.5 * np.eye(m, dtype=np.float64) + 0.5 * np.ones((m, m), dtype=np.float64))

    sig = art["h06_unique_masks"][:, list(keep)].all(axis=1)
    matches = np.flatnonzero(np.all(art["h06_rs_sigs"] == sig[None, :], axis=1))
    if len(matches) == 0:
        return np.zeros(m, dtype=np.float64), 4.0 * base_cov

    rs_idx = int(matches[0])
    g = int(art["h06_rs_g"][rs_idx])
    if g == 0:
        return np.zeros(m, dtype=np.float64), 4.0 * base_cov

    ix = list(keep)
    emp_mean = art["h06_rs_mean"][rs_idx, ix]
    within_cov = art["h06_rs_within"][rs_idx][np.ix_(ix, ix)]
    between_cov = art["h06_rs_between"][rs_idx][np.ix_(ix, ix)]
    emp_cov = within_cov + between_cov

    a = g / (g + 1.0)
    mu0 = a * emp_mean
    if separate_noise:
        cov0 = a * within_cov + (1.0 - a) * base_cov
    else:
        cov0 = a * emp_cov + (1.0 - a) * base_cov + a * (1.0 - a) * np.outer(emp_mean, emp_mean)
    cov0 = 0.5 * (cov0 + cov0.T)
    np.linalg.cholesky(cov0)
    return mu0, 4.0 * cov0


def _predict_correlated_error_branch(site: PreparedSite) -> Tuple[MixturePrediction, Dict[str, Any]]:
    cal = _formula_logs(site.cal_formula_values, site.cal_formula_mask)
    query = _formula_logs(site.query_formula_values, site.query_formula_mask)
    cmask, qmask = site.cal_formula_mask, site.query_formula_mask
    y = site.cal_y

    n = len(cal)
    kappa, df = 1.0 + n, 6.0 + n
    nodes, gamma_weight = roots_genlaguerre(64, df / 2.0 - 1.0)
    if not np.isfinite(nodes).all() or not np.isfinite(gamma_weight).all() or np.any(nodes <= 0.0):
        raise ValueError("Invalid Gamma-precision quadrature for Student-t discretization.")
    gamma_weight = gamma_weight / gamma_weight.sum()
    precision = nodes / (df / 2.0)

    common_cal = cmask.all(axis=0)
    cache: Dict[Tuple[int, ...], Tuple[np.ndarray, np.ndarray, float]] = {}
    weights, locations, scales = [], [], []
    query_weights_meta = []

    for qi in range(len(query)):
        keep = tuple(j for j in range(9) if bool(common_cal[j]) and bool(qmask[qi, j]))
        if not keep:
            raise ValueError("No empirical formula spans all calibration rows and this query row.")
        if keep not in cache:
            mu0, psi0_within = _h06_historical_prior(keep, separate_noise=True)
            _, psi0_pop = _h06_historical_prior(keep, separate_noise=False)
            residual = cal[:, list(keep)] - y[:, None]
            mean = residual.mean(axis=0)
            dev = residual - mean
            shift = mean - mu0
            scatter = dev.T @ dev + (n / kappa) * np.outer(shift, shift)

            psi = psi0_within + scatter
            mu = (mu0 + n * mean) / kappa
            shape = (kappa + 1.0) / (kappa * df) * psi

            pop_psi = psi0_pop + scatter
            decision_cov = ((kappa + 1.0) / (kappa * (df - 2.0))) * pop_psi
            w_opt, _ = _simplex_qp(decision_cov)
            scale = float(np.sqrt(w_opt @ shape @ w_opt))
            cache[keep] = (mu, w_opt, scale)

        mu, w_opt, scale = cache[keep]
        loc = float((query[qi, list(keep)] - mu) @ w_opt)
        weights.append(gamma_weight)
        locations.append(np.full(64, loc, dtype=np.float64))
        scales.append(scale / np.sqrt(precision))
        query_weights_meta.append({"expert_indices": list(keep), "expert_weights": w_opt.tolist()})

    branch = MixturePrediction(
        weights=np.asarray(weights, dtype=np.float64),
        locations=np.asarray(locations, dtype=np.float64),
        scales=np.asarray(scales, dtype=np.float64),
        model_name="correlated_error_branch",
    )
    return branch, {"correlated_error_experts": query_weights_meta}


def _correlated_error_from_site(site: PreparedSite, anchor: MixturePrediction) -> MixturePrediction:
    branch, detail = _predict_correlated_error_branch(site)
    pooled, _ = inverse_variance_pool(
        anchor,
        branch,
        model_name="Correlated-error fusion",
        extra_metadata={**anchor.metadata, **detail},
    )
    return pooled


# ---------------------------------------------------------------------------
# Public API functions
# ---------------------------------------------------------------------------


def _build_sg_bgp(
    site: PreparedSite,
    calibration_fraction: Optional[Union[int, float]],
    stack_weights: Optional[Sequence[float]],
    verify_quadrature: bool,
) -> MixturePrediction:
    sw, pct = resolve_stack_weights(
        len(site.cal_y),
        calibration_fraction=calibration_fraction,
        stack_weights=stack_weights,
    )
    stack_branch = predict_stack_branch(site, sw, verify_quadrature=verify_quadrature)
    gp_branch = predict_gp_branch(site)
    gate = compute_support_gate(site)
    return _combine_backbone(stack_branch, gp_branch, gate, "SG-BGP", sw, pct)


def predict_formula_gp_fusion(
    calibration: Mapping[str, Any],
    query: Mapping[str, Any],
    *,
    calibration_fraction: Optional[Union[int, float]] = None,
    stack_weights: Optional[Sequence[float]] = None,
    verify_quadrature: bool = True,
) -> MixturePrediction:
    """Predict undrained shear strength with Formula-feature GP fusion (H10-r3)."""
    site = prepare_site_inputs(calibration, query, need_formulas=True)
    anchor = _build_sg_bgp(site, calibration_fraction, stack_weights, verify_quadrature)
    return _formula_gp_from_site(site, anchor)


def predict_expert_fusion(
    calibration: Mapping[str, Any],
    query: Mapping[str, Any],
    *,
    calibration_fraction: Optional[Union[int, float]] = None,
    stack_weights: Optional[Sequence[float]] = None,
    verify_quadrature: bool = True,
) -> MixturePrediction:
    """Predict undrained shear strength with Expert fusion (H03-r4)."""
    site = prepare_site_inputs(calibration, query, need_formulas=True)
    anchor = _build_sg_bgp(site, calibration_fraction, stack_weights, verify_quadrature)
    return _expert_from_site(site, anchor)


def predict_correlated_error_fusion(
    calibration: Mapping[str, Any],
    query: Mapping[str, Any],
    *,
    calibration_fraction: Optional[Union[int, float]] = None,
    stack_weights: Optional[Sequence[float]] = None,
    verify_quadrature: bool = True,
) -> MixturePrediction:
    """Predict undrained shear strength with Correlated-error fusion (H06-r4)."""
    site = prepare_site_inputs(calibration, query, need_formulas=True)
    anchor = _build_sg_bgp(site, calibration_fraction, stack_weights, verify_quadrature)
    return _correlated_error_from_site(site, anchor)


def predict_all_models(
    calibration: Mapping[str, Any],
    query: Mapping[str, Any],
    *,
    calibration_fraction: Optional[Union[int, float]] = None,
    stack_weights: Optional[Sequence[float]] = None,
    verify_quadrature: bool = True,
) -> Dict[str, MixturePrediction]:
    """Run all five explicit models in one pass, reusing the shared SG-BGP backbone."""
    site = prepare_site_inputs(calibration, query, need_formulas=True)
    sw, pct = resolve_stack_weights(
        len(site.cal_y),
        calibration_fraction=calibration_fraction,
        stack_weights=stack_weights,
    )
    stack_branch = predict_stack_branch(site, sw, verify_quadrature=verify_quadrature)
    gp_branch = predict_gp_branch(site)
    gate = compute_support_gate(site)

    sg_bgp = _combine_backbone(stack_branch, gp_branch, gate, "SG-BGP", sw, pct)
    ew_bgp = _combine_backbone(stack_branch, gp_branch, 0.5, "EW-BGP", sw, pct)

    return {
        "SG-BGP": sg_bgp,
        "EW-BGP": ew_bgp,
        "Formula-feature GP fusion": _formula_gp_from_site(site, sg_bgp),
        "Expert fusion": _expert_from_site(site, sg_bgp),
        "Correlated-error fusion": _correlated_error_from_site(site, sg_bgp),
    }
