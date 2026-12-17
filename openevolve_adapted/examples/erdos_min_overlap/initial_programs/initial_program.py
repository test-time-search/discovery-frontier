# EVOLVE-BLOCK-START
"""Deterministic baseline for the Erdos minimum overlap step-function search."""

import numpy as np


def _build_initial_h_values(n_points: int = 64, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 2.0, n_points, endpoint=False)
    baseline = 0.5 + 0.16 * np.sin(2.0 * np.pi * x) + 0.08 * np.cos(3.0 * np.pi * x)
    noise = rng.uniform(-0.03, 0.03, size=n_points)
    h_values = np.clip(baseline + noise, 0.05, 0.95)
    target_sum = n_points / 2.0
    h_values = h_values * (target_sum / np.sum(h_values))
    return np.clip(h_values, 0.0, 1.0)


initial_h_values = _build_initial_h_values()


def evaluate_erdos_solution(h_values: np.ndarray, n_points: int) -> float:
    target_sum = n_points / 2.0
    normalized = h_values * (target_sum / np.sum(h_values))
    dx = 2.0 / n_points
    correlation = np.correlate(normalized, 1.0 - normalized, mode="full") * dx
    return float(np.max(correlation))


def run(seed: int = 42, budget_s: int = 60, **kwargs):
    """Return a valid construction close to the classic balanced initialization."""
    del budget_s, kwargs
    candidate = _build_initial_h_values(len(initial_h_values), seed=seed)
    c5_bound = evaluate_erdos_solution(candidate, candidate.shape[0])
    return candidate, c5_bound, int(candidate.shape[0])


# EVOLVE-BLOCK-END


def run_erdos_search(seed: int = 42):
    from openevolve.modular_utils.file_io_controller import save_search_results

    h_values, c5_bound, n_points = run(seed=seed)
    current_solution = {"data": (h_values.tolist(), float(c5_bound), int(n_points))}
    save_search_results(
        best_perfect_solution=None,
        current_solution=current_solution,
        target_value=TARGET_VALUE,
    )
    return h_values, c5_bound, n_points


if __name__ == "__main__":
    from openevolve.modular_utils.evaluation_controller import get_current_problem_config

    PROBLEM_CONFIG = get_current_problem_config()
    TARGET_VALUE = PROBLEM_CONFIG["target_value"]
    PROBLEM_TYPE = PROBLEM_CONFIG["problem_type"]

    h_values, c5_bound, n_points = run_erdos_search()
    print(f"Generated {PROBLEM_TYPE} candidate with n={n_points}")
    print(f"C5 upper bound: {c5_bound:.6f}")
    print(f"Target: {TARGET_VALUE:.6f}")
