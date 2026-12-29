"""Input normalization and strict leakage validation for target-site records."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple

import numpy as np

from .formulas import check_qe_quarantine, compute_cptu_indices, evaluate_nine_formulas


@dataclass(frozen=True)
class PreparedSite:
    """Validated target-site arrays ready for deterministic inference."""

    cal_logx: np.ndarray
    cal_bq: np.ndarray
    cal_y: np.ndarray
    query_logx: np.ndarray
    query_bq: np.ndarray
    cal_formula_values: np.ndarray
    cal_formula_mask: np.ndarray
    query_formula_values: np.ndarray
    query_formula_mask: np.ndarray
    query_sigma_v_eff: Optional[np.ndarray] = None


def _extract_features(block: Mapping[str, Any], name: str) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    sigma_v_eff = None
    if "sigma_v_eff" in block and block["sigma_v_eff"] is not None:
        sigma_v_eff = np.asarray(block["sigma_v_eff"], dtype=float).reshape(-1)
        if not np.isfinite(sigma_v_eff).all() or np.any(sigma_v_eff <= 0.0):
            raise ValueError(f"{name}['sigma_v_eff'] must be finite and strictly positive.")

    if "logx" in block and "bq" in block:
        logx = np.asarray(block["logx"], dtype=float)
        bq = np.asarray(block["bq"], dtype=float).reshape(-1)
    elif all(k in block for k in ("X1", "X2", "X3")) and ("Bq" in block or "bq" in block):
        x1 = np.asarray(block["X1"], dtype=float).reshape(-1)
        x2 = np.asarray(block["X2"], dtype=float).reshape(-1)
        x3 = np.asarray(block["X3"], dtype=float).reshape(-1)
        bq = np.asarray(block["Bq"] if "Bq" in block else block["bq"], dtype=float).reshape(-1)
        if np.any(x1 <= 0.0) or np.any(x2 <= 0.0) or np.any(x3 <= 0.0):
            raise ValueError(f"{name} normalized indices X1, X2, X3 must be strictly positive.")
        logx = np.column_stack((np.log(x1), np.log(x2), np.log(x3)))
    elif all(k in block for k in ("qt", "u2", "sigma_v", "sigma_v_eff")):
        idx = compute_cptu_indices(
            block["qt"],
            block["u2"],
            block["sigma_v"],
            block["sigma_v_eff"],
            u0=block.get("u0"),
        )
        logx = idx["logx"]
        bq = idx["bq"]
    else:
        raise ValueError(
            f"{name} must supply either ('logx', 'bq'), ('X1', 'X2', 'X3', 'Bq'), "
            "or physical CPTu stresses ('qt', 'u2', 'sigma_v', 'sigma_v_eff')."
        )

    if logx.ndim != 2 or logx.shape[1] != 3 or len(logx) != len(bq) or len(logx) == 0:
        raise ValueError(f"{name} requires non-empty paired logx[n, 3] and bq[n].")
    if not np.isfinite(logx).all() or not np.isfinite(bq).all():
        raise ValueError(f"{name} contains non-finite CPTu features.")
    if sigma_v_eff is not None and len(sigma_v_eff) != len(bq):
        raise ValueError(f"{name}['sigma_v_eff'] length does not match CPTu rows.")
    return np.ascontiguousarray(logx, dtype=np.float64), np.ascontiguousarray(bq, dtype=np.float64), sigma_v_eff


def _extract_formula_arrays(block: Mapping[str, Any], n: int, name: str) -> Tuple[np.ndarray, np.ndarray]:
    raw_vals = block["formula_values"]
    vals = np.array(
        [[np.nan if v is None else float(v) for v in row] for row in raw_vals],
        dtype=np.float64,
    )
    mask = np.asarray(block["formula_mask"])
    if vals.ndim != 2 or vals.shape != (n, 9) or mask.shape != (n, 9):
        raise ValueError(f"{name} formula_values and formula_mask must have shape ({n}, 9).")
    if mask.dtype.kind != "b":
        raise ValueError(f"{name}['formula_mask'] must contain booleans.")
    if np.any(mask & (~np.isfinite(vals) | (vals <= 0.0))):
        raise ValueError(f"{name} available formula_values must be finite and positive.")
    return vals, mask.astype(bool)


def prepare_site_inputs(
    calibration: Mapping[str, Any],
    query: Mapping[str, Any],
    *,
    need_formulas: bool = True,
) -> PreparedSite:
    """Validate and standardize calibration and query blocks for one target site.

    Calibration labels may be provided either on the normalized log scale
    ``y = ln(S_u / sigma_v')`` or as physical ``su`` paired with ``sigma_v_eff``.
    Query blocks must never contain labels (``y`` or ``su``).
    """
    if "y" in query or "su" in query:
        raise ValueError("Query labels ('y' or 'su') must not be supplied at prediction time.")

    cal_logx, cal_bq, cal_sve = _extract_features(calibration, "calibration")
    query_logx, query_bq, query_sve = _extract_features(query, "query")

    if "y" in calibration and calibration["y"] is not None:
        cal_y = np.asarray(calibration["y"], dtype=float).reshape(-1)
    elif "su" in calibration and calibration["su"] is not None:
        if cal_sve is None:
            raise ValueError("Calibration 'su' requires 'sigma_v_eff' to compute y = ln(Su / sigma_v_eff).")
        su = np.asarray(calibration["su"], dtype=float).reshape(-1)
        if len(su) != len(cal_sve) or not np.isfinite(su).all() or np.any(su <= 0.0):
            raise ValueError("Calibration 'su' must be finite, strictly positive, and aligned with CPTu rows.")
        cal_y = np.log(su / cal_sve)
    else:
        raise ValueError("Calibration block must supply either 'y' (ln(Su / sigma_v_eff)) or ('su', 'sigma_v_eff').")

    if len(cal_y) != len(cal_bq) or not np.isfinite(cal_y).all():
        raise ValueError("Calibration labels must be finite and aligned with calibration CPTu rows.")

    if not need_formulas:
        empty_v = np.empty((0, 9), dtype=np.float64)
        empty_m = np.empty((0, 9), dtype=bool)
        return PreparedSite(
            cal_logx=cal_logx,
            cal_bq=cal_bq,
            cal_y=np.ascontiguousarray(cal_y, dtype=np.float64),
            query_logx=query_logx,
            query_bq=query_bq,
            cal_formula_values=empty_v,
            cal_formula_mask=empty_m,
            query_formula_values=empty_v,
            query_formula_mask=empty_m,
            query_sigma_v_eff=query_sve,
        )

    if (
        "formula_values" in calibration
        and "formula_mask" in calibration
        and "formula_values" in query
        and "formula_mask" in query
    ):
        cfv, cfm = _extract_formula_arrays(calibration, len(cal_bq), "calibration")
        qfv, qfm = _extract_formula_arrays(query, len(query_bq), "query")
    else:
        # Whole-site qe consistency check jointly across calibration and query rows.
        all_logx = np.vstack((cal_logx, query_logx))
        quarantined = check_qe_quarantine(all_logx)
        cfv, cfm = evaluate_nine_formulas(cal_logx, cal_bq, qe_quarantine=quarantined)
        qfv, qfm = evaluate_nine_formulas(query_logx, query_bq, qe_quarantine=quarantined)

    return PreparedSite(
        cal_logx=cal_logx,
        cal_bq=cal_bq,
        cal_y=np.ascontiguousarray(cal_y, dtype=np.float64),
        query_logx=query_logx,
        query_bq=query_bq,
        cal_formula_values=cfv,
        cal_formula_mask=cfm,
        query_formula_values=qfv,
        query_formula_mask=qfm,
        query_sigma_v_eff=query_sve,
    )
