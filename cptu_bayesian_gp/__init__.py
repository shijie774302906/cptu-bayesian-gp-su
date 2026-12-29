"""Explicit, LLM-free Bayesian-GP probabilistic models for CPTu undrained shear strength prediction."""
from .backbone import (
    load_frozen_artifacts,
    predict_ew_bgp,
    predict_sg_bgp,
    resolve_stack_weights,
)
from .formulas import (
    FORMULA_IDS,
    FORMULA_SPECS,
    compute_cptu_indices,
    evaluate_nine_formulas,
)
from .fusion import (
    predict_all_models,
    predict_correlated_error_fusion,
    predict_expert_fusion,
    predict_formula_gp_fusion,
)
from .mixture import (
    MixturePrediction,
    interval_score,
    mixture_cdf,
    mixture_crps,
    mixture_moments,
    mixture_quantiles,
    mixture_summary,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "FORMULA_IDS",
    "FORMULA_SPECS",
    "MixturePrediction",
    "compute_cptu_indices",
    "evaluate_nine_formulas",
    "interval_score",
    "load_frozen_artifacts",
    "mixture_cdf",
    "mixture_crps",
    "mixture_moments",
    "mixture_quantiles",
    "mixture_summary",
    "predict_all_models",
    "predict_correlated_error_fusion",
    "predict_ew_bgp",
    "predict_expert_fusion",
    "predict_formula_gp_fusion",
    "predict_sg_bgp",
    "resolve_stack_weights",
]
