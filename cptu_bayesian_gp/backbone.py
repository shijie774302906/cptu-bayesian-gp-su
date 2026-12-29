"""Core Bayesian-GP backbone: SG-BGP (support-gated) and EW-BGP (equal-weight).

Loads precomputed 25-site historical parameters from ``artifacts/frozen_history25.npz``
and performs exact deterministic local Bayesian updating and quadrature without MCMC,
numerical hyperparameter refitting, or LLM calls.
"""
from __future__ import annotations

from functools import lru_cache
from importlib import resources
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import brentq, minimize_scalar
from scipy.special import logsumexp, ndtr, ndtri, roots_legendre

from .data_types import PreparedSite, prepare_site_inputs
from .mixture import MixturePrediction


def _unpack_tril(packed: np.ndarray, n: int) -> np.ndarray:
    mat = np.zeros((n, n), dtype=np.float64)
    mat[np.tril_indices(n)] = packed
    return mat


@lru_cache(maxsize=1)
def load_frozen_artifacts() -> Dict[str, Any]:
    """Load and cache the frozen 25-site historical parameters and Cholesky factors."""
    artifact_ref = resources.files("cptu_bayesian_gp.artifacts").joinpath("frozen_history25.npz")
    with resources.as_file(artifact_ref) as npz_path:
        raw = dict(np.load(npz_path, allow_pickle=False))

    n_hist = int(raw["n_history"])
    data: Dict[str, Any] = {
        "n_history": n_hist,
        "n_history_sites": int(raw["n_history_sites"]),
        "m_prior_means": raw["m_prior_means"],
        "m_prior_covs": raw["m_prior_covs"],
        "m_sigma_upper": raw["m_sigma_upper"],
        "loso_fractions": raw["loso_fractions"],
        "loso_stack_weights": raw["loso_stack_weights"],
        "loso_mean_cal_n": raw["loso_mean_cal_n"],
        "gp_center": raw["gp_center"],
        "gp_scale": raw["gp_scale"],
        "gp_theta": raw["gp_theta"],
        "gp_hx_std": raw["gp_hx_std"],
        "gp_hchol": (_unpack_tril(raw["gp_hchol_tril"], n_hist), True),
        "gp_hinv_one": raw["gp_hinv_one"],
        "gp_hdenom": float(raw["gp_hdenom"]),
        "gp_hmean": float(raw["gp_hmean"]),
        "gp_halpha": raw["gp_halpha"],
        "gate_support_scale": float(raw["gate_support_scale"]),
        "gate_coverage_scale": float(raw["gate_coverage_scale"]),
        "h10_eligible_cols": raw["h10_eligible_cols"],
        "h10_formula_centers": raw["h10_formula_centers"],
        "h10_formula_scales": raw["h10_formula_scales"],
        "h10_hx_log_std": raw["h10_hx_log_std"],
        "h10_subsets": {},
        "h03_bq_center": float(raw["h03_bq_center"]),
        "h03_bq_spread": float(raw["h03_bq_spread"]),
        "h03_prior_mu": raw["h03_prior_mu"],
        "h03_prior_cov": raw["h03_prior_cov"],
        "h03_prior_noise": raw["h03_prior_noise"],
        "h06_unique_masks": raw["h06_unique_masks"],
        "h06_rs_sigs": raw["h06_rs_sigs"],
        "h06_rs_g": raw["h06_rs_g"],
        "h06_rs_mean": raw["h06_rs_mean"],
        "h06_rs_within": raw["h06_rs_within"],
        "h06_rs_between": raw["h06_rs_between"],
    }
    for bitmask in range(1, 16):
        prefix = f"h10_sub_{bitmask:02d}_"
        data["h10_subsets"][bitmask] = {
            "theta": raw[prefix + "theta"],
            "hchol": (_unpack_tril(raw[prefix + "hchol_tril"], n_hist), True),
            "hinv_one": raw[prefix + "hinv_one"],
            "hdenom": float(raw[prefix + "hdenom"]),
            "hmean": float(raw[prefix + "hmean"]),
            "halpha": raw[prefix + "halpha"],
        }
    return data


def resolve_stack_weights(
    n_cal: int,
    *,
    calibration_fraction: Optional[Union[int, float]] = None,
    stack_weights: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, Optional[int]]:
    """Resolve frozen 25-site LOSO stacking weights for base correlations M1-M3.

    Parameters
    ----------
    n_cal : int
        Number of local calibration records at the target site.
    calibration_fraction : int or float, optional
        Benchmark nominal calibration fraction, either as an integer percentage
        in ``{10, 20, ..., 80}`` or a decimal in ``{0.1, 0.2, ..., 0.8}``.
        When omitted, automatically selects the nearest historical count bin
        for ``n_cal`` (Table A.2 note).
    stack_weights : sequence of 3 floats, optional
        Explicit override for ``(w1, w2, w3)`` summing to 1.

    Returns
    -------
    weights : ndarray, shape (3,)
        Non-negative stacking weights summing to 1.
    selected_pct : int or None
        Matched nominal calibration percentage (10..80), or None if custom weights were given.
    """
    art = load_frozen_artifacts()
    if stack_weights is not None:
        w = np.asarray(stack_weights, dtype=np.float64).reshape(-1)
        if w.shape != (3,) or not np.isfinite(w).all() or np.any(w < 0.0) or abs(float(w.sum()) - 1.0) > 1e-8:
            raise ValueError("stack_weights must be 3 non-negative finite floats summing to 1.")
        return w / w.sum(), None

    fractions = art["loso_fractions"]
    table = art["loso_stack_weights"]
    if calibration_fraction is not None:
        val = float(calibration_fraction)
        pct = int(round(val * 100.0)) if 0.0 < val <= 1.0 else int(round(val))
        matches = np.flatnonzero(fractions == pct)
        if len(matches) == 0:
            raise ValueError(
                f"calibration_fraction={calibration_fraction!r} not in frozen Table A.2 grid {fractions.tolist()}."
            )
        idx = int(matches[0])
        return table[idx].copy(), int(fractions[idx])

    idx = int(np.argmin(np.abs(art["loso_mean_cal_n"] - float(n_cal))))
    return table[idx].copy(), int(fractions[idx])


def _normal_regression(
    z: np.ndarray,
    r: np.ndarray,
    prior_mean: np.ndarray,
    prior_cov: np.ndarray,
    query: np.ndarray,
    logx: np.ndarray,
    upper: float,
    nodes: int = 64,
) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], float]:
    """Exact prior-whitened SVD conjugate regression with Uniform(0, upper) noise quadrature."""
    mu = prior_mean[None, :]  # (1, 2)
    cov = prior_cov[None, :, :]  # (1, 2, 2)
    pw = np.ones(1, dtype=np.float64)
    d = z.shape[1]
    k_comp = 1
    chol_prior = np.linalg.cholesky(cov)

    q_mat, s0, _ = np.linalg.svd(z, full_matrices=False)
    rank = int(np.sum(s0 > s0[0] * 1e-12))
    q_mat = q_mat[:, :rank]
    rz = q_mat.T @ z
    yr = q_mat.T @ r
    outside = float(np.sum((r - q_mat @ yr) ** 2))

    a_mat = rz[None, :, :] @ chol_prior
    u_mat, s_vals, vh = np.linalg.svd(a_mat, full_matrices=True)
    v_mat = vh.transpose(0, 2, 1)
    pr = np.einsum("kji,kj->ki", u_mat, yr[None, :] - mu @ rz.T)
    lv = chol_prior @ v_mat

    def conditional(t: float):
        sig = np.exp(t)
        ss = sig * sig
        lm = -0.5 * (
            len(r) * np.log(2.0 * np.pi)
            + (len(r) - rank) * np.log(ss)
            + np.log(ss + s_vals * s_vals).sum(1)
            + outside / ss
            + (pr * pr / (ss + s_vals * s_vals)).sum(1)
        )
        mean = mu + np.einsum("kij,kj->ki", lv[:, :, :rank], s_vals * pr / (ss + s_vals * s_vals))
        vv = np.ones((k_comp, d), dtype=np.float64)
        vv[:, :rank] = ss / (ss + s_vals * s_vals)
        root = lv * np.sqrt(vv)[:, None, :]
        loc = logx[:, None] - query @ mean.T
        projected = np.einsum("ni,kij->nkj", query, root)
        scales = np.sqrt((projected * projected).sum(2) + ss)
        return lm, loc, scales

    log_upper = float(np.log(upper))

    def log_post(t: float) -> float:
        return float(logsumexp(conditional(t)[0] + np.log(pw)) + t - log_upper)

    lo, hi = -18.0, log_upper
    opt = minimize_scalar(lambda t: -log_post(t), bounds=(lo, hi), method="bounded")
    peak = log_post(float(opt.x))
    left = brentq(lambda t: log_post(t) - peak + 42.0, lo, float(opt.x)) if log_post(lo) < peak - 42.0 else lo
    right = brentq(lambda t: log_post(t) - peak + 42.0, float(opt.x), hi) if log_post(hi) < peak - 42.0 else hi

    g_nodes, g_weights = roots_legendre(nodes)
    ts = (right - left) / 2.0 * g_nodes + (right + left) / 2.0
    weights_list, locs_list, scales_list = [], [], []
    for t_val, gw in zip(ts, g_weights * (right - left) / 2.0):
        lm, m_loc, sd = conditional(float(t_val))
        weights_list.append(lm + np.log(pw) + float(t_val) - log_upper + np.log(float(gw)))
        locs_list.append(m_loc)
        scales_list.append(sd)

    lw = np.concatenate(weights_list)
    ev = float(logsumexp(lw))
    w_norm = np.exp(lw - ev)
    w_mat = np.broadcast_to(w_norm, (len(query), len(w_norm))).copy()
    return (w_mat, np.concatenate(locs_list, axis=1), np.concatenate(scales_list, axis=1)), ev


def _predictive_quadrature_diff(
    a: Tuple[np.ndarray, np.ndarray, np.ndarray],
    b: Tuple[np.ndarray, np.ndarray, np.ndarray],
) -> Dict[str, float]:
    wa, ma, sa = a
    wb, mb, sb = b
    mua = (wa * ma).sum(1)
    mub = (wb * mb).sum(1)
    va = (wa * ((ma - mua[:, None]) ** 2 + sa * sa)).sum(1)
    vb = (wb * ((mb - mub[:, None]) ** 2 + sb * sb)).sum(1)
    cdf = 0.0
    for i in range(len(mua)):
        sd_b = np.sqrt(vb[i])
        for k in (-3, -2, -1, 0, 1, 2, 3):
            x = mub[i] + k * sd_b
            cdf = max(cdf, abs(float(wa[i] @ ndtr((x - ma[i]) / sa[i]) - wb[i] @ ndtr((x - mb[i]) / sb[i]))))
    return {
        "mean_error": float(np.max(np.abs(mua - mub))),
        "relative_variance_error": float(np.max(np.abs(va / vb - 1.0))),
        "cdf_error": cdf,
    }


def predict_stack_branch(
    site: PreparedSite,
    stack_weights: np.ndarray,
    *,
    verify_quadrature: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the 192-component LOSO-stacked M1-M3 base mixture ``p_stack``."""
    art = load_frozen_artifacts()
    z_cal = np.column_stack((np.ones(len(site.cal_bq)), site.cal_bq))
    z_query = np.column_stack((np.ones(len(site.query_bq)), site.query_bq))

    w_parts, m_parts, s_parts = [], [], []
    for m_idx in range(3):
        r = site.cal_logx[:, m_idx] - site.cal_y
        a, _ = _normal_regression(
            z_cal,
            r,
            art["m_prior_means"][m_idx],
            art["m_prior_covs"][m_idx],
            z_query,
            site.query_logx[:, m_idx],
            float(art["m_sigma_upper"][m_idx]),
            nodes=64,
        )
        if verify_quadrature:
            b, _ = _normal_regression(
                z_cal,
                r,
                art["m_prior_means"][m_idx],
                art["m_prior_covs"][m_idx],
                z_query,
                site.query_logx[:, m_idx],
                float(art["m_sigma_upper"][m_idx]),
                nodes=128,
            )
            err = _predictive_quadrature_diff(a, b)
            if err["mean_error"] > 0.0002 or err["relative_variance_error"] > 0.002 or err["cdf_error"] > 0.0005:
                raise ValueError(f"Regression quadrature accuracy check failed: {err}")
        w_parts.append(a[0] * float(stack_weights[m_idx]))
        m_parts.append(a[1])
        s_parts.append(a[2])

    return (
        np.concatenate(w_parts, axis=1),
        np.concatenate(m_parts, axis=1),
        np.concatenate(s_parts, axis=1),
    )


def _dist2(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.maximum(np.sum((x[:, None, :] - z[None, :, :]) ** 2, axis=2), 0.0)


def _gp_target_mixture(
    cx_kernel: np.ndarray,
    qx_kernel: np.ndarray,
    cb_affine: np.ndarray,
    qb_affine: np.ndarray,
    cr: np.ndarray,
    qo: np.ndarray,
    hx_kernel: np.ndarray,
    hchol: Tuple[np.ndarray, bool],
    hinv_one: np.ndarray,
    hdenom: float,
    hmean: float,
    halpha: np.ndarray,
    theta: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact universal-kriging conditioning and 64-node half-normal target-noise mixture."""
    amp, ell, tau, sigma, slope_x, slope_bq = np.exp(theta)
    tx = np.vstack((cx_kernel, qx_kernel))
    tb = np.vstack((cb_affine, qb_affine))

    # Cross-covariance between target site and historical sites (distinct site groups => same == False)
    cross_h = (amp ** 2) * np.exp(-0.5 * _dist2(tx, hx_kernel) / (ell ** 2))
    target_mean = hmean + cross_h @ halpha

    # Target-site prior covariance (all target rows share one target site group => same == True)
    slope_sd = np.array([slope_x, slope_bq], dtype=np.float64)
    target_cov = (
        tau ** 2
        + (amp ** 2) * np.exp(-0.5 * _dist2(tx, tx) / (ell ** 2))
        + (tb * slope_sd) @ (tb * slope_sd).T
    )
    target_cov -= cross_h @ cho_solve(hchol, cross_h.T, check_finite=False)
    mean_uncertainty = 1.0 - cross_h @ hinv_one
    target_cov += np.outer(mean_uncertainty, mean_uncertainty) / hdenom
    target_cov = 0.5 * (target_cov + target_cov.T)

    ncal = len(cx_kernel)
    cc = target_cov[:ncal, :ncal]
    qc = target_cov[ncal:, :ncal]
    qdiag = np.diag(target_cov)[ncal:]
    residual = cr - target_mean[:ncal]

    nodes, weights = roots_legendre(64)
    prior_weights = weights / 2.0
    unit_sd = ndtri(0.5 + 0.5 * ((nodes + 1.0) / 2.0))
    unit_sd /= np.sqrt(float(prior_weights @ (unit_sd * unit_sd)))
    noise_nodes = float(sigma) * unit_sd

    locations, scales, log_weights = [], [], []
    eye_cal = np.eye(ncal, dtype=np.float64)
    for sd, pw in zip(noise_nodes, prior_weights):
        a_mat = cc + (sd * sd + 1e-10) * eye_cal
        chol = cho_factor(a_mat, lower=True, check_finite=False)
        alpha = cho_solve(chol, residual, check_finite=False)
        loc = qo + target_mean[ncal:] + qc @ alpha
        var = qdiag + sd * sd - np.einsum("ij,ji->i", qc, cho_solve(chol, qc.T, check_finite=False))
        if not np.isfinite(var).all() or np.min(var) < -1e-8:
            raise ValueError("Invalid GP noise-mixture predictive variance.")
        var = np.maximum(var, 1e-10)
        loglike = -0.5 * (
            ncal * np.log(2.0 * np.pi) + 2.0 * np.log(np.diag(chol[0])).sum() + float(residual @ alpha)
        )
        locations.append(loc)
        scales.append(np.sqrt(var))
        log_weights.append(np.log(float(pw)) + loglike)

    lw_arr = np.asarray(log_weights, dtype=np.float64)
    post_w = np.exp(lw_arr - logsumexp(lw_arr))
    return (
        np.broadcast_to(post_w, (len(qx_kernel), 64)).copy(),
        np.asarray(locations, dtype=np.float64).T,
        np.asarray(scales, dtype=np.float64).T,
    )


def predict_gp_branch(site: PreparedSite) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the 64-component local residual GP predictive mixture ``p_gp``."""
    art = load_frozen_artifacts()
    center, scale = art["gp_center"], art["gp_scale"]

    cx_raw = np.column_stack((site.cal_logx[:, 0], site.cal_bq))
    qx_raw = np.column_stack((site.query_logx[:, 0], site.query_bq))
    cx = (cx_raw - center) / scale
    qx = (qx_raw - center) / scale

    target_center = cx.mean(axis=0)
    cb, qb = cx - target_center, qx - target_center

    co = site.cal_logx[:, 0] - np.log(15.0)
    qo = site.query_logx[:, 0] - np.log(15.0)
    cr = site.cal_y - co

    return _gp_target_mixture(
        cx,
        qx,
        cb,
        qb,
        cr,
        qo,
        art["gp_hx_std"],
        art["gp_hchol"],
        art["gp_hinv_one"],
        art["gp_hdenom"],
        art["gp_hmean"],
        art["gp_halpha"],
        art["gp_theta"],
    )


def compute_support_gate(site: PreparedSite) -> np.ndarray:
    """Compute the label-free dual-radius support gate ``g = 0.5 * g_H * g_C``."""
    art = load_frozen_artifacts()
    center, scale = art["gp_center"], art["gp_scale"]
    hx = art["gp_hx_std"]
    cx = (np.column_stack((site.cal_logx[:, 0], site.cal_bq)) - center) / scale
    qx = (np.column_stack((site.query_logx[:, 0], site.query_bq)) - center) / scale

    query_history = np.min(_dist2(qx, hx), axis=1)
    query_local = np.min(_dist2(qx, cx), axis=1)
    g_h = np.exp(-0.5 * np.maximum(query_history / art["gate_support_scale"] - 1.0, 0.0))
    g_c = np.exp(-0.5 * query_local / art["gate_coverage_scale"])
    return 0.5 * g_h * g_c


def _combine_backbone(
    stack_branch: Tuple[np.ndarray, np.ndarray, np.ndarray],
    gp_branch: Tuple[np.ndarray, np.ndarray, np.ndarray],
    gp_weight: Union[float, np.ndarray],
    model_name: str,
    stack_weights: np.ndarray,
    selected_pct: Optional[int],
) -> MixturePrediction:
    n_q = stack_branch[0].shape[0]
    g = np.broadcast_to(np.asarray(gp_weight, dtype=np.float64), (n_q,))[:, None]
    w = np.concatenate(((1.0 - g) * stack_branch[0], g * gp_branch[0]), axis=1)
    m = np.concatenate((stack_branch[1], gp_branch[1]), axis=1)
    s = np.concatenate((stack_branch[2], gp_branch[2]), axis=1)
    return MixturePrediction(
        weights=w,
        locations=m,
        scales=s,
        model_name=model_name,
        metadata={
            "stack_weights": stack_weights.copy(),
            "calibration_fraction_pct": selected_pct,
            "gp_gate": g[:, 0].copy(),
        },
    )


def predict_sg_bgp(
    calibration: Mapping[str, Any],
    query: Mapping[str, Any],
    *,
    calibration_fraction: Optional[Union[int, float]] = None,
    stack_weights: Optional[Sequence[float]] = None,
    verify_quadrature: bool = True,
) -> MixturePrediction:
    """Predict undrained shear strength with Support-Gated Bayesian-GP (SG-BGP).

    Recommended compact three-formula default model combining frozen 25-site
    LOSO stacking across M1-M3 with a local residual GP weighted by the
    label-free dual-radius support gate ``g = 0.5 * g_H * g_C``.
    """
    site = prepare_site_inputs(calibration, query, need_formulas=False)
    sw, pct = resolve_stack_weights(
        len(site.cal_y),
        calibration_fraction=calibration_fraction,
        stack_weights=stack_weights,
    )
    stack_branch = predict_stack_branch(site, sw, verify_quadrature=verify_quadrature)
    gp_branch = predict_gp_branch(site)
    gate = compute_support_gate(site)
    return _combine_backbone(stack_branch, gp_branch, gate, "SG-BGP", sw, pct)


def predict_ew_bgp(
    calibration: Mapping[str, Any],
    query: Mapping[str, Any],
    *,
    calibration_fraction: Optional[Union[int, float]] = None,
    stack_weights: Optional[Sequence[float]] = None,
    verify_quadrature: bool = True,
) -> MixturePrediction:
    """Predict undrained shear strength with Equal-Weight Bayesian-GP (EW-BGP).

    Ungated compact three-formula Bayesian-GP model using fixed equal mixture
    weighting (``g = 0.5``) between LOSO stacking and the local residual GP.
    """
    site = prepare_site_inputs(calibration, query, need_formulas=False)
    sw, pct = resolve_stack_weights(
        len(site.cal_y),
        calibration_fraction=calibration_fraction,
        stack_weights=stack_weights,
    )
    stack_branch = predict_stack_branch(site, sw, verify_quadrature=verify_quadrature)
    gp_branch = predict_gp_branch(site)
    return _combine_backbone(stack_branch, gp_branch, 0.5, "EW-BGP", sw, pct)
