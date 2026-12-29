"""Finite Gaussian-mixture predictions, exact quantiles, physical Su conversion, and scoring."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple, Union

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr


@dataclass(frozen=True)
class MixturePrediction:
    """Finite Gaussian-mixture predictive distribution on y = ln(S_u / sigma_v').

    Attributes
    ----------
    weights : ndarray, shape (n_query, n_components)
        Non-negative mixture weights summing to 1 along axis 1.
    locations : ndarray, shape (n_query, n_components)
        Component Gaussian means on the normalized log-strength scale ``y``.
    scales : ndarray, shape (n_query, n_components)
        Strictly positive component Gaussian standard deviations on ``y``.
    model_name : str
        Canonical model identifier.
    metadata : dict
        Auxiliary diagnostic metadata (e.g., stacking weights, gate values, pooling mass).
    """

    weights: np.ndarray
    locations: np.ndarray
    scales: np.ndarray
    model_name: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        w, m, s = validate_mixture(self.weights, self.locations, self.scales)
        object.__setattr__(self, "weights", w)
        object.__setattr__(self, "locations", m)
        object.__setattr__(self, "scales", s)

    def __getitem__(self, key: str) -> np.ndarray:
        if key == "weights":
            return self.weights
        if key == "locations":
            return self.locations
        if key == "scales":
            return self.scales
        raise KeyError(key)

    @property
    def n_query(self) -> int:
        return int(self.weights.shape[0])

    @property
    def n_components(self) -> int:
        return int(self.weights.shape[1])

    def to_dict(self) -> Dict[str, list]:
        return {
            "weights": self.weights.tolist(),
            "locations": self.locations.tolist(),
            "scales": self.scales.tolist(),
        }

    def moments(self) -> Tuple[np.ndarray, np.ndarray]:
        return mixture_moments(self.weights, self.locations, self.scales)

    def quantiles(self, probs: Iterable[float] = (0.025, 0.5, 0.975)) -> np.ndarray:
        return mixture_quantiles(self.weights, self.locations, self.scales, probs=probs)

    def summary(
        self,
        sigma_v_eff: Optional[Any] = None,
        probs: Tuple[float, float, float] = (0.025, 0.5, 0.975),
    ) -> Dict[str, np.ndarray]:
        return mixture_summary(self, sigma_v_eff=sigma_v_eff, probs=probs)


PredictionLike = Union[MixturePrediction, Mapping[str, Any]]


def _unpack(prediction: PredictionLike) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(prediction, MixturePrediction):
        return prediction.weights, prediction.locations, prediction.scales
    return validate_mixture(
        prediction["weights"],
        prediction["locations"],
        prediction["scales"],
    )


def validate_mixture(
    weights: Any,
    locations: Any,
    scales: Any,
    max_components: int = 768,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate finite Gaussian-mixture arrays and return float64 copies."""
    w = np.asarray(weights, dtype=np.float64)
    m = np.asarray(locations, dtype=np.float64)
    s = np.asarray(scales, dtype=np.float64)
    if w.ndim != 2 or w.shape != m.shape or w.shape != s.shape or w.shape[0] < 1:
        raise ValueError("Mixture weights, locations, and scales must share 2D shape (n_query, K).")
    if not (1 <= w.shape[1] <= max_components):
        raise ValueError(f"Component count {w.shape[1]} outside [1, {max_components}].")
    if not (np.isfinite(w).all() and np.isfinite(m).all() and np.isfinite(s).all()):
        raise ValueError("Mixture contains non-finite values.")
    if np.any(w < 0.0) or np.any(s <= 0.0):
        raise ValueError("Mixture weights must be non-negative and scales strictly positive.")
    row_sums = w.sum(axis=1, keepdims=True)
    if not np.allclose(row_sums, 1.0, atol=1e-8, rtol=1e-8):
        raise ValueError("Mixture weights must sum to 1 for every query point.")
    return w, m, s


def mixture_moments(
    weights: Any,
    locations: Any,
    scales: Any,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact mean and total variance of each query's Gaussian mixture."""
    w, m, s = validate_mixture(weights, locations, scales)
    w = w / w.sum(axis=1, keepdims=True)
    mean = np.sum(w * m, axis=1)
    variance = np.sum(w * (s * s + (m - mean[:, None]) ** 2), axis=1)
    if not np.isfinite(variance).all() or np.any(variance <= 0.0):
        raise ValueError("Invalid mixture predictive variance.")
    return mean, variance


def mixture_cdf(prediction: PredictionLike, z: Any) -> np.ndarray:
    """Evaluate exact Gaussian-mixture CDF F_i(z_i) (or scalar z across all rows)."""
    w, m, s = _unpack(prediction)
    z_arr = np.asarray(z, dtype=np.float64)
    if z_arr.ndim == 0:
        z_arr = np.full(len(w), float(z_arr), dtype=np.float64)
    return np.sum(w * ndtr((z_arr[:, None] - m) / s), axis=1)


def mixture_quantiles(
    weights: Any,
    locations: Any,
    scales: Any,
    probs: Iterable[float] = (0.025, 0.5, 0.975),
) -> np.ndarray:
    """Compute exact predictive quantiles via monotonic root finding (brentq)."""
    w, m, s = validate_mixture(weights, locations, scales)
    p_list = [float(p) for p in probs]
    if any(not (0.0 < p < 1.0) for p in p_list):
        raise ValueError("Quantile probabilities must lie strictly in (0, 1).")

    out = np.empty((len(w), len(p_list)), dtype=np.float64)
    for i, (wi, mi, si) in enumerate(zip(w, m, s)):
        active = wi > 0.0
        wi_a, mi_a, si_a = wi[active], mi[active], si[active]
        lo = float(np.min(mi_a - 14.0 * si_a))
        hi = float(np.max(mi_a + 14.0 * si_a))
        for j, p in enumerate(p_list):
            out[i, j] = brentq(lambda z: float(wi_a @ ndtr((z - mi_a) / si_a)) - p, lo, hi)
    return out


def mixture_summary(
    prediction: PredictionLike,
    sigma_v_eff: Optional[Any] = None,
    probs: Tuple[float, float, float] = (0.025, 0.5, 0.975),
) -> Dict[str, np.ndarray]:
    """Summarize predictive moments, median, and central interval on log and physical Su scales."""
    w, m, s = _unpack(prediction)
    mean, var = mixture_moments(w, m, s)
    q = mixture_quantiles(w, m, s, probs=probs)
    result: Dict[str, np.ndarray] = {
        "y_mean": mean,
        "y_sd": np.sqrt(var),
        "y_lower": q[:, 0],
        "y_median": q[:, 1],
        "y_upper": q[:, 2],
    }
    if sigma_v_eff is not None:
        sve = np.asarray(sigma_v_eff, dtype=np.float64).reshape(-1)
        if len(sve) != len(w) or not np.isfinite(sve).all() or np.any(sve <= 0.0):
            raise ValueError("sigma_v_eff must be finite, strictly positive, and match query count.")
        result["su_lower"] = sve * np.exp(q[:, 0])
        result["su_median"] = sve * np.exp(q[:, 1])
        result["su_upper"] = sve * np.exp(q[:, 2])
    return result


def _abs_normal(d: np.ndarray, s: np.ndarray) -> np.ndarray:
    return 2.0 * s * np.exp(-0.5 * (d / s) ** 2) / np.sqrt(2.0 * np.pi) + d * (2.0 * ndtr(d / s) - 1.0)


def mixture_crps(prediction: PredictionLike, y_true: Any) -> np.ndarray:
    """Exact closed-form Continuous Ranked Probability Score (CRPS) for Gaussian mixtures."""
    w, m, s = _unpack(prediction)
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    if len(y) != len(w) or not np.isfinite(y).all():
        raise ValueError("y_true must be finite and aligned with query predictions.")
    scores = np.empty(len(w), dtype=np.float64)
    for i, (wi, mi, si, yi) in enumerate(zip(w, m, s, y)):
        active = wi > 0.0
        wi_a, mi_a, si_a = wi[active], mi[active], si[active]
        pair = float(
            wi_a
            @ _abs_normal(mi_a[:, None] - mi_a[None, :], np.sqrt(si_a[:, None] ** 2 + si_a[None, :] ** 2))
            @ wi_a
        )
        scores[i] = float(wi_a @ _abs_normal(mi_a - yi, si_a)) - 0.5 * pair
    return scores


def interval_score(
    lower: Any,
    upper: Any,
    y_true: Any,
    alpha: float = 0.05,
) -> np.ndarray:
    """Strictly proper interval score IS_alpha (Eq. B.1, Gneiting and Raftery 2007)."""
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    return (hi - lo) + (2.0 / alpha) * np.maximum(lo - y, 0.0) + (2.0 / alpha) * np.maximum(y - hi, 0.0)


def inverse_variance_pool(
    anchor: MixturePrediction,
    branch: MixturePrediction,
    model_name: str,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Tuple[MixturePrediction, np.ndarray]:
    """Exact inverse-predictive-variance linear pool of an anchor and auxiliary branch.

    The branch receives weight ``mass = var_anchor / (var_anchor + var_branch)`` at
    each query point, matching the frozen fusion pooling rule.
    """
    if anchor.n_query != branch.n_query:
        raise ValueError("Anchor and branch predictions must have matching query counts.")
    a_w = anchor.weights / anchor.weights.sum(axis=1, keepdims=True)
    b_w = branch.weights / branch.weights.sum(axis=1, keepdims=True)
    _, a_var = mixture_moments(a_w, anchor.locations, anchor.scales)
    _, b_var = mixture_moments(b_w, branch.locations, branch.scales)
    mass = a_var / (a_var + b_var)

    w = np.concatenate(((1.0 - mass[:, None]) * a_w, mass[:, None] * b_w), axis=1)
    m = np.concatenate((anchor.locations, branch.locations), axis=1)
    s = np.concatenate((anchor.scales, branch.scales), axis=1)
    meta = dict(extra_metadata or {})
    meta["branch_mass"] = mass
    return MixturePrediction(weights=w, locations=m, scales=s, model_name=model_name, metadata=meta), mass
