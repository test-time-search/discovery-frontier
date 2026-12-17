from pathlib import Path

import numpy as np
import pytest

from tools.visualization.common import VisualizationError
from tools.visualization.plot_circle_packing import (
    CirclePackingSolution,
    parse_circle_solution,
    plot_circle_packing,
)


def test_circle_plot_uses_exported_raw_score_without_recomputing_sum(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    solution = CirclePackingSolution(
        centers=np.array([[0.5, 0.5]], dtype=float),
        radii=np.array([0.2], dtype=float),
    )

    def fail_sum(_self):
        raise AssertionError("plot should use exported raw_score when provided")

    monkeypatch.setattr(CirclePackingSolution, "sum_radii", property(fail_sum))
    output = plot_circle_packing(solution, tmp_path / "circle_packing.png", raw_score=0.123)

    assert output.exists()


def test_circle_validation_rejects_current_evaluator_edge_cases():
    with pytest.raises(VisualizationError, match="negative radius"):
        parse_circle_solution([[[0.5, 0.5]], [-0.1]], expected_n=1)
    with pytest.raises(VisualizationError, match="NaN|infinite"):
        parse_circle_solution([[[0.5, 0.5]], [float("nan")]], expected_n=1)
    with pytest.raises(VisualizationError, match="overlap"):
        parse_circle_solution([[[0.45, 0.5], [0.55, 0.5]], [0.1, 0.1]], expected_n=2)
    with pytest.raises(VisualizationError, match="boundary"):
        parse_circle_solution([[[0.05, 0.5]], [0.1]], expected_n=1)
