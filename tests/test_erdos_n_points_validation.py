"""The Erdos wrapper must not turn an invalid count into a valid candidate."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "openevolve_adapted") not in sys.path:
    sys.path.insert(0, str(ROOT / "openevolve_adapted"))

from openevolve.evolving_gym.single_task_gym import SingleTaskEvolvingGym
from openevolve_adapted.examples.erdos_min_overlap.evaluators import verify


H_VALUES = np.array([0.25, 0.5, 0.5, 0.75])
C5 = 0.5


@pytest.mark.parametrize("n_points", [4, np.int32(4), np.int64(4), 4.0, np.float64(4)])
def test_erdos_accepts_matching_integer_valued_count(n_points):
    result = (H_VALUES, C5, n_points)
    assert verify.validate_solution(result)[0] is True
    assert verify.compute_objective_value(result) == C5
    assert verify.evaluate_erdos_solution(*result) == C5


@pytest.mark.parametrize("n_points", [4.9, np.float64(4.9), 3, 5, "4", 0, np.nan, np.inf])
def test_erdos_rejects_count_before_cast_in_verifier_and_helper(n_points):
    result = (H_VALUES, C5, n_points)
    assert verify.validate_solution(result)[0] is False
    assert verify.compute_objective_value(result) == 1e8
    with pytest.raises(ValueError, match="Expected n_points"):
        verify.evaluate_erdos_solution(*result)
    with pytest.raises(ValueError, match="Expected n_points"):
        verify._compute_c5_bound(H_VALUES, n_points)


def test_erdos_keeps_verified_c5_objective_after_count_validation():
    result = (H_VALUES, C5 - 5e-5, np.float64(4.0))
    assert verify.validate_solution(result)[0] is True
    assert verify.compute_objective_value(result) == C5
    assert verify.evaluate_erdos_solution(*result) == C5
    assert verify.upstream_reward(verify.compute_objective_value(result)) == 1 / (1e-8 + C5)


def _wrapper(child_code):
    gym = object.__new__(SingleTaskEvolvingGym)
    gym.evolving_gym_mode = "tt_discover"
    gym.config = SimpleNamespace(
        template_variables={"PROBLEM_TYPE": "erdos_min_overlap"},
    )
    gym._tt_sampler = None
    return gym._build_erdos_evaluation_code(child_code, {"construction": H_VALUES.tolist()})


@pytest.mark.parametrize("count_source", ["4", "np.int64(4)", "4.0", "np.float64(4.0)"])
def test_generated_erdos_wrapper_serializes_valid_counts(tmp_path, monkeypatch, count_source):
    monkeypatch.chdir(tmp_path)
    code = f"""
def run():
    assert evaluate_erdos_solution(initial_h_values, 0.50005, {count_source}) == 0.5
    return initial_h_values, 0.50005, {count_source}
"""
    exec(_wrapper(code), {})
    result = json.loads((tmp_path / "erdos_min_overlap_search_data/search_info.json").read_text())
    data = result["current_solution"]["data"]
    assert data == [H_VALUES.tolist(), 0.50005, 4]
    assert type(data[2]) is int


@pytest.mark.parametrize("count_source", ["4.9", "np.float64(4.9)", "3", "'4'"])
@pytest.mark.parametrize("call_helper", [False, True])
def test_generated_erdos_wrapper_rejects_original_invalid_count(
    tmp_path, monkeypatch, count_source, call_helper
):
    monkeypatch.chdir(tmp_path)
    helper_call = (
        f"evaluate_erdos_solution(initial_h_values, 0.5, {count_source})"
        if call_helper else "pass"
    )
    code = f"""
def run():
    {helper_call}
    return initial_h_values, 0.5, {count_source}
"""
    with pytest.raises((ValueError, RuntimeError)):
        exec(_wrapper(code), {})
    assert not (tmp_path / "erdos_min_overlap_search_data/search_info.json").exists()
