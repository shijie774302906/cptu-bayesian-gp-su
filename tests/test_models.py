"""Unit tests for cptu_bayesian_gp."""
import numpy as np
import pytest

from cptu_bayesian_gp import (
    FORMULA_IDS,
    compute_cptu_indices,
    evaluate_nine_formulas,
    interval_score,
    mixture_cdf,
    mixture_crps,
    predict_all_models,
    predict_correlated_error_fusion,
    predict_ew_bgp,
    predict_expert_fusion,
    predict_formula_gp_fusion,
    predict_sg_bgp,
    resolve_stack_weights,
)


def _sample_site():
    calibration = {
        "qt": [410.0, 560.0, 725.0, 895.0],
        "u2": [285.0, 398.0, 522.0, 650.0],
        "sigma_v": [92.0, 132.0, 176.0, 224.0],
        "sigma_v_eff": [46.0, 66.0, 88.0, 112.0],
        "su": [17.8, 24.4, 31.8, 39.2],
    }
    query = {
        "qt": [485.0, 640.0, 810.0],
        "u2": [340.0, 460.0, 588.0],
        "sigma_v": [112.0, 154.0, 200.0],
        "sigma_v_eff": [56.0, 77.0, 100.0],
    }
    return calibration, query


def test_cptu_indices_and_nine_formulas():
    cal, _ = _sample_site()
    idx = compute_cptu_indices(cal["qt"], cal["u2"], cal["sigma_v"], cal["sigma_v_eff"])
    assert idx["logx"].shape == (4, 3)
    assert np.allclose(idx["X2"] - idx["X1"] + idx["X3"], 1.0, atol=1e-12)

    vals, mask = evaluate_nine_formulas(idx["logx"], idx["bq"])
    assert len(FORMULA_IDS) == 9
    assert vals.shape == (4, 9)
    assert mask.shape == (4, 9)
    assert mask.all()
    assert np.all(vals > 0.0)


def test_qe_quarantine_disables_x2_formulas():
    cal, _ = _sample_site()
    idx = compute_cptu_indices(cal["qt"], cal["u2"], cal["sigma_v"], cal["sigma_v_eff"])
    bad_logx = idx["logx"].copy()
    bad_logx[0, 1] += 0.05  # break X2 - X1 + X3 = 1 by > 0.0015
    _, mask = evaluate_nine_formulas(bad_logx, idx["bq"])
    # Indices 2, 5, 7, 8 are X2-dependent and must be disabled for the entire site
    assert not mask[:, [2, 5, 7, 8]].any()
    assert mask[:, [0, 1, 3, 4]].all()


def test_all_five_models_and_batch_consistency():
    cal, query = _sample_site()
    batch = predict_all_models(cal, query, calibration_fraction=20)
    expected_components = {
        "SG-BGP": 256,
        "EW-BGP": 256,
        "Formula-feature GP fusion": 320,
        "Expert fusion": 688,
        "Correlated-error fusion": 320,
    }
    standalone = {
        "SG-BGP": predict_sg_bgp(cal, query, calibration_fraction=20),
        "EW-BGP": predict_ew_bgp(cal, query, calibration_fraction=20),
        "Formula-feature GP fusion": predict_formula_gp_fusion(cal, query, calibration_fraction=20),
        "Expert fusion": predict_expert_fusion(cal, query, calibration_fraction=20),
        "Correlated-error fusion": predict_correlated_error_fusion(cal, query, calibration_fraction=20),
    }
    for name, expected_k in expected_components.items():
        p_b = batch[name]
        p_s = standalone[name]
        assert p_b.n_query == 3
        assert p_b.n_components == expected_k
        assert np.allclose(p_b.weights, p_s.weights, atol=1e-14)
        assert np.allclose(p_b.locations, p_s.locations, atol=1e-14)
        assert np.allclose(p_b.scales, p_s.scales, atol=1e-14)

        summary = p_b.summary(sigma_v_eff=query["sigma_v_eff"])
        assert np.all(summary["y_lower"] < summary["y_median"])
        assert np.all(summary["y_median"] < summary["y_upper"])
        assert np.all(summary["su_lower"] < summary["su_median"])
        assert np.all(summary["su_median"] < summary["su_upper"])

        # CDF evaluated at predictive median must equal 0.5
        assert np.allclose(mixture_cdf(p_b, summary["y_median"]), 0.5, atol=1e-8)

        # CRPS and interval score must be strictly positive and finite
        crps = mixture_crps(p_b, summary["y_median"])
        isc = interval_score(summary["y_lower"], summary["y_upper"], summary["y_median"])
        assert np.all(np.isfinite(crps)) and np.all(crps > 0.0)
        assert np.all(np.isfinite(isc)) and np.all(isc > 0.0)


def test_input_format_equivalence_physical_vs_normalized():
    cal, query = _sample_site()
    c_idx = compute_cptu_indices(cal["qt"], cal["u2"], cal["sigma_v"], cal["sigma_v_eff"])
    q_idx = compute_cptu_indices(query["qt"], query["u2"], query["sigma_v"], query["sigma_v_eff"])
    cal_norm = {
        "logx": c_idx["logx"],
        "bq": c_idx["bq"],
        "y": np.log(np.asarray(cal["su"]) / np.asarray(cal["sigma_v_eff"])),
    }
    query_norm = {"logx": q_idx["logx"], "bq": q_idx["bq"]}
    p_phys = predict_sg_bgp(cal, query)
    p_norm = predict_sg_bgp(cal_norm, query_norm)
    assert np.allclose(p_phys.weights, p_norm.weights, atol=1e-14)
    assert np.allclose(p_phys.locations, p_norm.locations, atol=1e-14)
    assert np.allclose(p_phys.scales, p_norm.scales, atol=1e-14)


def test_query_label_leakage_rejected():
    cal, query = _sample_site()
    bad_query = dict(query, y=[0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="Query labels"):
        predict_sg_bgp(cal, bad_query)


def test_stack_weight_resolution():
    w10, pct10 = resolve_stack_weights(n_cal=1)
    assert pct10 == 10
    assert np.allclose(w10, [0.4125, 0.5411, 0.0464], atol=1e-4)
    w_frac, pct_frac = resolve_stack_weights(n_cal=3, calibration_fraction=0.5)
    assert pct_frac == 50
    assert np.allclose(w_frac, [0.0802, 0.8175, 0.1023], atol=1e-4)


def test_formula_gp_fallback_when_bq_out_of_bounds():
    cal, query = _sample_site()
    # Set Bq > 24/19 (~1.263) on one row so BUSAN-NKT-CK0U (#3) becomes invalid,
    # triggering the precomputed 3-formula subset [0, 1, 4].
    c_idx = compute_cptu_indices(cal["qt"], cal["u2"], cal["sigma_v"], cal["sigma_v_eff"])
    q_idx = compute_cptu_indices(query["qt"], query["u2"], query["sigma_v"], query["sigma_v_eff"])
    cal_norm = {
        "logx": c_idx["logx"],
        "bq": c_idx["bq"],
        "y": np.log(np.asarray(cal["su"]) / np.asarray(cal["sigma_v_eff"])),
    }
    q_bq = q_idx["bq"].copy()
    q_bq[0] = 1.35
    query_norm = {"logx": q_idx["logx"], "bq": q_bq}
    pred = predict_formula_gp_fusion(cal_norm, query_norm)
    assert pred.metadata["retained_formula_indices"] == [0, 1, 4]
    assert pred.n_components == 320
