from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

from openevolve.modular_utils.evaluation_controller import get_current_problem_config


PROBLEM_CONFIG = get_current_problem_config()

# Baseline / perfect metric values verbatim from
# TTT-discover/examples/denoising/env.py (BASELINES dict). The 'pancreas'
# entry drives the canonical training task; 'pbmc' and 'tabula' are carried
# through for the post-run benchmark flow in postrun_benchmarks.py and are
# NOT consumed by the current canonical training pipeline.
BASELINES = {
    "pancreas": {
        "baseline_mse": 0.304721,
        "baseline_poisson": 0.257575,
        "perfect_mse": 0.000000,
        "perfect_poisson": 0.031739,
    },
    # pbmc / tabula: post-run benchmark constants (TTT-discover upstream).
    "pbmc": {
        "baseline_mse": 0.270945,
        "baseline_poisson": 0.300447,
        "perfect_mse": 0.000000,
        "perfect_poisson": 0.043569,
    },
    "tabula": {
        "baseline_mse": 0.261763,
        "baseline_poisson": 0.206542,
        "perfect_mse": 0.000000,
        "perfect_poisson": 0.026961,
    },
}

# 0.97 threshold: upstream TTT-discover denoising env enforces that normalized
# poisson score stays within 3% of the baseline before counting the run as
# admissible. Keep in lock-step with upstream to preserve reward semantics.
POISSON_HARD_CONSTRAINT = 0.97


def _dataset_name() -> str:
    return PROBLEM_CONFIG["core_parameters"].get("dataset", "pancreas")


def _coerce_result(solution_data: Any) -> Tuple[Optional[float], Optional[float], str]:
    if isinstance(solution_data, dict):
        current = solution_data.get("current_solution")
        if isinstance(current, dict) and "data" in current:
            solution_data = current["data"]
        elif "data" in solution_data:
            solution_data = solution_data["data"]
        else:
            solution_data = (solution_data.get("mse"), solution_data.get("poisson"))

    if not isinstance(solution_data, (tuple, list)) or len(solution_data) < 2:
        return None, None, "Solution must contain (mse, poisson)"

    try:
        mse = float(solution_data[0])
        poisson = float(solution_data[1])
    except Exception as exc:
        return None, None, f"Could not parse denoising metrics: {exc}"
    return mse, poisson, ""


def validate_solution(solution_data: Any) -> Tuple[bool, str]:
    mse, poisson, err = _coerce_result(solution_data)
    if mse is None:
        return False, err
    if not np.isfinite(mse) or not np.isfinite(poisson):
        return False, "mse/poisson must be finite"
    baseline = BASELINES[_dataset_name()]
    if poisson < baseline["perfect_poisson"]:
        return False, "poisson cannot beat the oracle floor"
    poisson_range = baseline["baseline_poisson"] - baseline["perfect_poisson"]
    poisson_norm = (baseline["baseline_poisson"] - poisson) / poisson_range if poisson_range > 0 else 0.0
    if poisson_norm < POISSON_HARD_CONSTRAINT:
        return False, f"poisson hard constraint violated: poisson_norm={poisson_norm:.6f}"
    return True, "Valid denoising metrics"


def compute_objective_value(solution_data: Any) -> float:
    is_valid, _ = validate_solution(solution_data)
    if not is_valid:
        return 1e8
    mse, _, _ = _coerce_result(solution_data)
    return mse


def _clamp_unit(value: float) -> float:
    return max(0.0, min(1.0, value))


def denoising_success_metrics(solution_data: Any, objective_value: float) -> dict[str, float]:
    """Upstream DenoisingEnv VerifyResult.metrics fields for valid outputs."""
    mse, poisson, err = _coerce_result(solution_data)
    if mse is None:
        raise ValueError(err)

    current_mse = float(objective_value)
    baseline = BASELINES[_dataset_name()]
    mse_range = baseline["baseline_mse"] - baseline["perfect_mse"]
    poisson_range = baseline["baseline_poisson"] - baseline["perfect_poisson"]
    mse_normalized = None
    poisson_normalized = None
    if mse_range > 0:
        mse_normalized = _clamp_unit((baseline["baseline_mse"] - current_mse) / mse_range)
    if poisson_range > 0:
        poisson_normalized = _clamp_unit((baseline["baseline_poisson"] - poisson) / poisson_range)

    return {
        "mse": current_mse,
        "poisson": poisson,
        "mse_normalized": mse_normalized,
        "poisson_normalized": poisson_normalized,
    }


UPSTREAM_ERROR_METRIC_KWARGS = {
    "reward": 0.0,
    "raw_score": None,
}


def upstream_reward(objective_value: float) -> float:
    """TTT-discover denoising reward: 1 / mse (reciprocal on minimization).

    Upstream semantics: smaller mse -> larger reward. Keep the edge behavior
    identical to TTT-discover's direct reciprocal instead of clamping locally.
    """
    return 1.0 / float(objective_value)
