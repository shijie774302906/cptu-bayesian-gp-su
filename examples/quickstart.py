"""Illustrative quickstart comparing all five explicit Bayesian-GP CPTu models."""
import time
import numpy as np

from cptu_bayesian_gp import (
    compute_cptu_indices,
    predict_all_models,
    predict_correlated_error_fusion,
    predict_ew_bgp,
    predict_expert_fusion,
    predict_formula_gp_fusion,
    predict_sg_bgp,
)


def main() -> None:
    # Illustrative synthetic soft-clay CPTu sounding (units: kPa)
    # Four sparse local laboratory Su calibration points across depth
    calibration = {
        "qt": [410.0, 560.0, 725.0, 895.0],
        "u2": [285.0, 398.0, 522.0, 650.0],
        "sigma_v": [92.0, 132.0, 176.0, 224.0],
        "sigma_v_eff": [46.0, 66.0, 88.0, 112.0],
        "su": [17.8, 24.4, 31.8, 39.2],
    }

    # Six query depths along the same sounding (labels strictly withheld)
    query = {
        "qt": [345.0, 485.0, 640.0, 810.0, 975.0, 1120.0],
        "u2": [238.0, 340.0, 460.0, 588.0, 712.0, 822.0],
        "sigma_v": [76.0, 112.0, 154.0, 200.0, 246.0, 286.0],
        "sigma_v_eff": [38.0, 56.0, 77.0, 100.0, 123.0, 143.0],
    }

    idx = compute_cptu_indices(query["qt"], query["u2"], query["sigma_v"], query["sigma_v_eff"])
    print("Query normalized indices (X1, Bq):")
    for i in range(len(query["qt"])):
        print(f"  Depth #{i + 1}: sigma_v'={query['sigma_v_eff'][i]:5.1f} kPa, X1={idx['X1'][i]:5.2f}, Bq={idx['Bq'][i]:.3f}")

    print("\nSingle-model standalone runtimes and predictions at Depth #3 (sigma_v' = 77.0 kPa):")
    runners = [
        ("SG-BGP", predict_sg_bgp),
        ("EW-BGP", predict_ew_bgp),
        ("Formula-feature GP fusion", predict_formula_gp_fusion),
        ("Expert fusion", predict_expert_fusion),
        ("Correlated-error fusion", predict_correlated_error_fusion),
    ]
    # Warm up frozen artifact cache once
    _ = predict_sg_bgp(calibration, query)

    for name, fn in runners:
        t0 = time.perf_counter()
        pred = fn(calibration, query)
        summary = pred.summary(sigma_v_eff=query["sigma_v_eff"])
        elapsed = time.perf_counter() - t0
        med = summary["su_median"][2]
        lo = summary["su_lower"][2]
        hi = summary["su_upper"][2]
        print(
            f"  {name:26s} | K={pred.n_components:3d} | "
            f"Su = {med:5.2f} kPa (95% PI: [{lo:5.2f}, {hi:5.2f}]) | {elapsed * 1000:5.1f} ms"
        )

    # One-pass batch helper
    all_preds = predict_all_models(calibration, query)
    sg_sum = all_preds["SG-BGP"].summary(sigma_v_eff=query["sigma_v_eff"])
    print("\nSG-BGP full profile summary (kPa):")
    print("  sigma_v' :", np.round(query["sigma_v_eff"], 1))
    print("  Su median:", np.round(sg_sum["su_median"], 2))
    print("  Su 2.5%  :", np.round(sg_sum["su_lower"], 2))
    print("  Su 97.5% :", np.round(sg_sum["su_upper"], 2))


if __name__ == "__main__":
    main()
