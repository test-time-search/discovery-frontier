from __future__ import annotations

from typing import Any

import numpy as np

from openevolve.modular_utils.evaluation_controller import get_current_problem_config
from openevolve_adapted.examples.ac_inequalities import reference


PROBLEM_CONFIG = get_current_problem_config()

ACCEPTED_KEYS = ("heights", "step_heights", "height_sequence_3", "height_sequence_2", "height_sequence")


def _ac_mode() -> str:
    problem_type = str(
        getattr(PROBLEM_CONFIG, "problem_type", None)
        or PROBLEM_CONFIG.get("problem_type")
        or PROBLEM_CONFIG.get("PROBLEM_TYPE")
        or ""
    )
    mode = reference.mode_from_problem_type(problem_type)
    if mode is None:
        raise ValueError(f"Unsupported AC PROBLEM_TYPE: {problem_type}")
    return mode


def _extract_sequence(solution_data: Any) -> tuple[list[Any] | None, str]:
    value = solution_data
    if isinstance(solution_data, dict):
        value = None
        for key in ACCEPTED_KEYS:
            if key in solution_data:
                value = solution_data[key]
                break
        if value is None and isinstance(solution_data.get("current_solution"), dict):
            current_solution = solution_data["current_solution"]
            for key in ACCEPTED_KEYS + ("data",):
                if key in current_solution:
                    value = current_solution[key]
                    break
        if value is None:
            return None, (
                "Dictionary input must contain one of keys: "
                f"{', '.join(ACCEPTED_KEYS)} (optionally nested under 'current_solution')"
            )

    if not isinstance(value, list):
        return None, f"AC sequence must be a list, got {type(value).__name__}"
    if not value:
        return None, "AC sequence must be non-empty"
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None, f"Invalid AC sequence element type: {type(item).__name__}"
        if np.isnan(item) or np.isinf(item):
            return None, "AC sequence contains NaN or infinite values"
    return value, ""


def validate_solution(solution_data: Any) -> tuple[bool, str]:
    try:
        sequence, error = _extract_sequence(solution_data)
        if sequence is None:
            return False, error
        if not reference.validate_sequence_for_mode(_ac_mode(), sequence):
            return False, "Invalid AC sequence"
        return True, "Valid AC sequence"
    except Exception as exc:
        return False, f"Validation error: {exc}"


def compute_objective_value(solution_data: Any) -> float:
    sequence, error = _extract_sequence(solution_data)
    if sequence is None:
        mode = _ac_mode()
        if mode == "ac1":
            return float("inf")
        raise ValueError(error or "Invalid AC sequence")
    return reference.evaluate_sequence_for_mode(_ac_mode(), sequence)


def upstream_reward(objective_value: float) -> float:
    return reference.reward_for_mode(_ac_mode(), objective_value)


if __name__ == "__main__":
    import argparse
    import json
    import sys

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to JSON solution data")
    args = parser.parse_args()

    try:
        with open(args.input, "r", encoding="utf-8") as f:
            solution_data = json.load(f)
    except Exception as exc:
        print(f"INVALID: failed to load JSON: {exc}")
        sys.exit(0)

    is_valid, message = validate_solution(solution_data)
    if not is_valid:
        print(f"INVALID: {message}")
        sys.exit(0)

    try:
        value = compute_objective_value(solution_data)
    except ValueError as exc:
        print(f"INVALID: {exc}")
        sys.exit(0)
    print(f"{value}")
