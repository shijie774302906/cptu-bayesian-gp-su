"""Standard CPTu index normalization and the nine-formula empirical library.

Implements Eq. (1) and Table A.1 of the manuscript:
  X1 = (q_t - sigma_v) / sigma_v'
  X2 = (q_t - u_2) / sigma_v'
  X3 = (u_2 - u_0) / sigma_v'
  B_q = (u_2 - u_0) / (q_t - sigma_v)
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

QE_CONSISTENCY_TOL = 0.001500001

FORMULA_SPECS: List[Dict[str, Any]] = [
    {
        "index": 0,
        "id": "CT-NKT12",
        "expression": "X1 / 12",
        "qe_dependent": False,
        "op": "fixed_factor",
        "numerator": 0,
        "factor": 12.0,
        "source": "Mayne et al. (2023)",
    },
    {
        "index": 1,
        "id": "CT-NDU6",
        "expression": "X3 / 6",
        "qe_dependent": False,
        "op": "fixed_factor",
        "numerator": 2,
        "factor": 6.0,
        "source": "Mayne et al. (2023)",
    },
    {
        "index": 2,
        "id": "CT-NKE8",
        "expression": "X2 / 8",
        "qe_dependent": True,
        "op": "fixed_factor",
        "numerator": 1,
        "factor": 8.0,
        "source": "Mayne et al. (2023)",
    },
    {
        "index": 3,
        "id": "BUSAN-NKT-CK0U",
        "expression": "X1 / (24 - 19 * Bq)",
        "qe_dependent": False,
        "op": "factor_linear",
        "numerator": 0,
        "a": 24.0,
        "b": -19.0,
        "source": "Hong et al. (2010)",
    },
    {
        "index": 4,
        "id": "MP-BQ-2018",
        "expression": "X1 / [10.5 - 4.6 * ln(Bq + 0.1)]",
        "qe_dependent": False,
        "op": "factor_log",
        "numerator": 0,
        "a": 10.5,
        "b": -4.6,
        "offset": 0.1,
        "source": "Mayne and Peuchen (2018)",
    },
    {
        "index": 5,
        "id": "BUSAN-NKE-CK0U",
        "expression": "X2 / (22 - 22 * Bq)",
        "qe_dependent": True,
        "op": "factor_linear",
        "numerator": 1,
        "a": 22.0,
        "b": -22.0,
        "source": "Hong et al. (2010)",
    },
    {
        "index": 6,
        "id": "CT-NDU-BQ",
        "expression": "X3 / [7.9 + 6.5 * ln(Bq + 0.3)]",
        "qe_dependent": False,
        "op": "factor_log",
        "numerator": 2,
        "a": 7.9,
        "b": 6.5,
        "offset": 0.3,
        "min_bq": 0.2,
        "source": "Mayne et al. (2023)",
    },
    {
        "index": 7,
        "id": "CT-NKE-BQ",
        "expression": "X2 / [4.5 - 10.66 * ln(Bq + 0.2)]",
        "qe_dependent": True,
        "op": "factor_log",
        "numerator": 1,
        "a": 4.5,
        "b": -10.66,
        "offset": 0.2,
        "source": "Mayne et al. (2023)",
    },
    {
        "index": 8,
        "id": "MAYNE15-QU",
        "expression": "X1 / (8.2 * X2^0.3)",
        "qe_dependent": True,
        "op": "qu_factor",
        "a": 8.2,
        "b": 0.3,
        "source": "Mayne and Peuchen (2018); Quiros et al. (2023)",
    },
]

FORMULA_IDS: Tuple[str, ...] = tuple(spec["id"] for spec in FORMULA_SPECS)


def compute_cptu_indices(
    qt: Any,
    u2: Any,
    sigma_v: Any,
    sigma_v_eff: Any,
    u0: Optional[Any] = None,
) -> Dict[str, np.ndarray]:
    """Convert raw physical CPTu stresses to standard normalized indices.

    Parameters
    ----------
    qt : array_like
        Corrected cone tip resistance (consistent stress units, e.g. kPa).
    u2 : array_like
        Pore water pressure measured behind the cone shoulder (same units).
    sigma_v : array_like
        Total vertical overburden stress (same units).
    sigma_v_eff : array_like
        Effective vertical overburden stress (same units, strictly positive).
    u0 : array_like, optional
        Hydrostatic pore water pressure. Defaults to ``sigma_v - sigma_v_eff``.

    Returns
    -------
    dict
        Dictionary containing ``X1``, ``X2``, ``X3``, ``Bq``, ``logx`` (shape ``(n, 3)``),
        and ``bq`` (shape ``(n,)``).
    """
    qt_a = np.asarray(qt, dtype=float).reshape(-1)
    u2_a = np.asarray(u2, dtype=float).reshape(-1)
    sv_a = np.asarray(sigma_v, dtype=float).reshape(-1)
    sve_a = np.asarray(sigma_v_eff, dtype=float).reshape(-1)
    u0_a = (sv_a - sve_a) if u0 is None else np.asarray(u0, dtype=float).reshape(-1)

    if not (len(qt_a) == len(u2_a) == len(sv_a) == len(sve_a) == len(u0_a)):
        raise ValueError("All CPTu stress arrays must have identical length.")
    if len(qt_a) == 0:
        raise ValueError("At least one CPTu record is required.")
    if not all(np.isfinite(a).all() for a in (qt_a, u2_a, sv_a, sve_a, u0_a)):
        raise ValueError("All CPTu stress inputs must be finite.")
    if np.any(sve_a <= 0.0):
        raise ValueError("Effective vertical stress sigma_v_eff must be strictly positive.")

    qnet = qt_a - sv_a
    qe = qt_a - u2_a
    du = u2_a - u0_a
    if np.any(qnet <= 0.0) or np.any(qe <= 0.0) or np.any(du <= 0.0):
        raise ValueError(
            "Normalized CPTu ratios require q_t > sigma_v, q_t > u_2, and u_2 > u_0."
        )

    x1 = qnet / sve_a
    x2 = qe / sve_a
    x3 = du / sve_a
    bq = du / qnet
    logx = np.column_stack((np.log(x1), np.log(x2), np.log(x3)))
    return {
        "X1": x1,
        "X2": x2,
        "X3": x3,
        "Bq": bq,
        "logx": logx,
        "bq": bq,
    }


def check_qe_quarantine(logx: np.ndarray) -> bool:
    """Return True if any row departs from the identity X2 - X1 + X3 = 1 by > 0.0015."""
    x = np.exp(np.asarray(logx, dtype=float))
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValueError("logx must have shape (n, 3).")
    return bool(np.any(np.abs(x[:, 1] - x[:, 0] + x[:, 2] - 1.0) > QE_CONSISTENCY_TOL))


def evaluate_nine_formulas(
    logx: Any,
    bq: Any,
    *,
    qe_quarantine: Optional[bool] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate the nine empirical CPTu correlations and their domain validity masks.

    Parameters
    ----------
    logx : array_like, shape (n, 3)
        Natural logarithms ``[ln(X1), ln(X2), ln(X3)]``.
    bq : array_like, shape (n,)
        Pore pressure ratio ``B_q``.
    qe_quarantine : bool, optional
        If True, disables the four ``X2``-dependent formulas (#3, #6, #8, #9) for
        all rows. If None (default), inferred via whole-site consistency check
        ``|X2 - X1 + X3 - 1| > 0.001500001`` across the supplied rows.

    Returns
    -------
    values : ndarray, shape (n, 9)
        Predicted normalized strength ``S_u / sigma_v'`` (``np.nan`` where invalid).
    mask : ndarray of bool, shape (n, 9)
        Validity mask enforcing physical domain bounds and ``q_e`` consistency.
    """
    lx = np.asarray(logx, dtype=float)
    b_arr = np.asarray(bq, dtype=float).reshape(-1)
    if lx.ndim != 2 or lx.shape[1] != 3 or len(lx) != len(b_arr):
        raise ValueError("Expected paired logx[n, 3] and bq[n].")
    if not np.isfinite(lx).all() or not np.isfinite(b_arr).all():
        raise ValueError("logx and bq must be finite.")

    x = np.exp(lx)
    quarantined = check_qe_quarantine(lx) if qe_quarantine is None else bool(qe_quarantine)
    n = len(lx)
    values = np.full((n, 9), np.nan, dtype=np.float64)
    mask = np.zeros((n, 9), dtype=bool)

    for i in range(n):
        xi = x[i]
        bi = float(b_arr[i])
        for j, spec in enumerate(FORMULA_SPECS):
            valid = not (spec["qe_dependent"] and quarantined)
            val = math.nan
            if valid:
                try:
                    if "min_bq" in spec and bi < spec["min_bq"]:
                        valid = False
                    elif spec["op"] == "fixed_factor":
                        val = float(xi[spec["numerator"]]) / spec["factor"]
                    elif spec["op"] == "qu_factor":
                        val = float(xi[0]) / (spec["a"] * (float(xi[1]) ** spec["b"]))
                    elif spec["op"] == "factor_linear":
                        denom = spec["a"] + spec["b"] * bi
                        if denom <= 0.0:
                            valid = False
                        else:
                            val = float(xi[spec["numerator"]]) / denom
                    elif spec["op"] == "factor_log":
                        z = bi + spec["offset"]
                        if z <= 0.0:
                            valid = False
                        else:
                            denom = spec["a"] + spec["b"] * math.log(z)
                            if denom <= 0.0:
                                valid = False
                            else:
                                val = float(xi[spec["numerator"]]) / denom
                    else:
                        raise ValueError(f"Unknown formula op: {spec['op']}")
                    valid = valid and math.isfinite(val) and val > 0.0
                except (ValueError, ZeroDivisionError, OverflowError):
                    valid = False
            if valid:
                values[i, j] = val
                mask[i, j] = True
        if not np.any(mask[i]):
            raise ValueError(f"No empirical formula is valid for row {i}.")

    return values, mask
