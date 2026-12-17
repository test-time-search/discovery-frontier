from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np


TARGET_TOL = 1e-4


def _validated_n_points(h_values: np.ndarray, n_points: Any) -> int:
    """Check the returned count before converting it for local serialization."""
    if h_values.ndim != 1 or h_values.size == 0:
        raise ValueError(f"h_values must be a non-empty 1D array, got {h_values.shape}")
    # Upstream compares the original count to the array length. Casting first
    # would silently accept, for example, four values with n_points=4.9.
    if h_values.shape[0] != n_points:
        raise ValueError(f"Expected n_points={n_points}, got {h_values.shape[0]}")
    return int(n_points)


def _coerce_result(solution_data: Any) -> Tuple[Optional[np.ndarray], Optional[float], Optional[int], str]:
    if isinstance(solution_data, dict):
        current = solution_data.get("current_solution")
        if isinstance(current, dict) and "data" in current:
            solution_data = current["data"]
        elif "data" in solution_data:
            solution_data = solution_data["data"]
        else:
            solution_data = (
                solution_data.get("h_values"),
                solution_data.get("c5_bound"),
                solution_data.get("n_points"),
            )

    if not isinstance(solution_data, (tuple, list)) or len(solution_data) != 3:
        return None, None, None, "Solution must be (h_values, c5_bound, n_points)"

    h_values, c5_bound, n_points = solution_data
    try:
        h_values = np.asarray(h_values, dtype=float)
        c5_bound = float(c5_bound)
        n_points = _validated_n_points(h_values, n_points)
    except Exception as exc:
        return None, None, None, f"Could not parse solution: {exc}"

    return h_values, c5_bound, n_points, ""


def _normalize_h_values(h_values: np.ndarray, n_points: int) -> np.ndarray:
    """Match upstream normalization on valid inputs.

    Upstream only rescales when current_sum != target_sum. Applying the same
    factor unconditionally is equivalent when current_sum already equals the
    target. The explicit current_sum > 0 guard only rejects invalid inputs
    earlier and is a no-op for valid Erdos constructions.
    """
    target_sum = n_points / 2.0
    current_sum = float(np.sum(h_values))
    if current_sum <= 0:
        raise ValueError("sum(h_values) must be positive")
    normalized = h_values * (target_sum / current_sum)
    if np.any(normalized < 0.0) or np.any(normalized > 1.0):
        raise ValueError("Normalized h_values must remain in [0, 1]")
    return normalized


def _compute_c5_bound(h_values: np.ndarray, n_points: int) -> float:
    n_points = _validated_n_points(h_values, n_points)
    normalized = _normalize_h_values(h_values, n_points)
    dx = 2.0 / n_points
    correlation = np.correlate(normalized, 1.0 - normalized, mode="full") * dx
    c5_bound = float(np.max(correlation))
    if not np.isfinite(c5_bound):
        raise ValueError("Computed c5_bound is not finite")
    return c5_bound


def evaluate_erdos_solution(h_values: np.ndarray, c5_bound: float, n_points: int) -> float:
    verified = _compute_c5_bound(np.asarray(h_values, dtype=float), n_points)
    c5_bound = float(c5_bound)
    if not np.isclose(verified, c5_bound, atol=TARGET_TOL):
        raise ValueError(f"c5_bound mismatch: reported {c5_bound:.6f}, computed {verified:.6f}")
    return verified


def validate_solution(solution_data: Any) -> Tuple[bool, str]:
    try:
        h_values, c5_bound, n_points, err = _coerce_result(solution_data)
        if h_values is None:
            return False, err
        if h_values.ndim != 1 or h_values.size == 0:
            return False, f"h_values must be a non-empty 1D array, got {h_values.shape}"
        if h_values.shape[0] != n_points:
            return False, f"Expected n_points={n_points}, got {h_values.shape[0]}"
        if not np.all(np.isfinite(h_values)):
            return False, "h_values contain NaN or inf"
        if np.any(h_values < 0.0) or np.any(h_values > 1.0):
            return False, "h_values must stay in [0, 1]"
        if not np.isfinite(c5_bound) or c5_bound <= 0.0:
            return False, f"c5_bound must be positive and finite, got {c5_bound}"
        evaluate_erdos_solution(h_values, c5_bound, n_points)
        return True, "Valid Erdos minimum overlap solution"
    except Exception as exc:
        return False, f"Validation error: {exc}"


def compute_objective_value(solution_data: Any) -> float:
    is_valid, _ = validate_solution(solution_data)
    if not is_valid:
        return 1e8
    h_values, _, n_points, _ = _coerce_result(solution_data)
    return _compute_c5_bound(h_values, n_points)


def upstream_reward(objective_value: float) -> float:
    """Erdos reward formula applied to the local verified c5 objective."""
    return 1.0 / (1e-8 + float(objective_value))
