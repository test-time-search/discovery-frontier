import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.visualization.common import VisualizationError
from tools.visualization.math_result_inputs import CircleSeries, load_best_series, validate_circle_data


PACKING = [[[0.25, 0.5], [0.75, 0.5]], [0.2, 0.2]]


def write_json(root: Path, name: str, payload) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / name).write_text(json.dumps(payload), encoding="utf-8")


def solution(data=PACKING, **fields):
    return {"current_solution": {"data": data, "solution_id": "solution-id"}, **fields}


def test_state_priority_preserves_geometry_and_archived_score(tmp_path, monkeypatch):
    write_json(tmp_path, "best_state.json", {
        "construction": PACKING, "raw_score": 0.321,
        "id": "state-id", "program_id": "program-id", "value": 99,
        "metadata": {"problem_type": "circle_packing", "n_circles": 2},
    })
    (tmp_path / "best_solution.json").write_text("invalid JSON", encoding="utf-8")
    (tmp_path / "best_program.py").write_text("raise AssertionError('candidate executed')", encoding="utf-8")
    write_json(tmp_path, "best_metadata.json", {"id": "program-id", "metrics": {"raw_score": 0.321 + 1e-12}})
    write_json(tmp_path, "archive_metadata.json", {"program_id": "program-id", "raw_score": 0.321})
    read_text = Path.read_text

    def guarded_read(path, *args, **kwargs):
        assert path.name not in {"best_solution.json", "best_program.py"}
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", guarded_read)
    series = load_best_series("circle", "My packing", tmp_path)
    assert isinstance(series, CircleSeries)
    assert series.task == "circle" and series.label == "My packing"
    assert series.raw_score == 0.321  # Deliberately differs from sum(radii).
    assert series.source == str((tmp_path / "best_state.json").resolve())
    np.testing.assert_array_equal(series.solution.centers, PACKING[0])
    np.testing.assert_array_equal(series.solution.radii, PACKING[1])


@pytest.mark.parametrize("versioned", [False, True])
def test_solution_accepts_legacy_summary_score_without_executing_candidate(tmp_path, versioned):
    fields = {"schema_version": "tt_best_solution_v1"} if versioned else {}
    write_json(tmp_path, "best_solution.json", solution(task_path="circle_packing/n2", program_id="p", **fields))
    write_json(tmp_path, "best_summary.json", {
        "schema_version": "tt_batch_audit_best_result_v3", "task_path": "circle_packing/n2",
        "raw_score": 0.4, "program_id": "p", "best_solution_path": "/stale/path/best_solution.json",
    })
    (tmp_path / "best_program.py").write_text("raise AssertionError('candidate executed')", encoding="utf-8")
    series = load_best_series("circle", "legacy", tmp_path)
    assert series.raw_score == 0.4
    assert series.source.endswith("best_solution.json")


def test_circle_score_priority_with_tolerated_differences(tmp_path):
    write_json(tmp_path, "best_solution.json", solution())
    write_json(tmp_path, "best_metadata.json", {"metrics": {"raw_score": 0.4 + 1e-12}})
    write_json(tmp_path, "archive_metadata.json", {"raw_score": 0.4 + 2e-12})
    write_json(tmp_path, "best_summary.json", {"raw_score": 0.4 + 3e-12})
    assert load_best_series("circle", "result", tmp_path).raw_score == 0.4 + 1e-12
    write_json(tmp_path, "best_metadata.json", {"metrics": {"raw_score": None}})
    assert load_best_series("circle", "result", tmp_path).raw_score == 0.4 + 2e-12
    write_json(tmp_path, "archive_metadata.json", {"raw_score": None})
    assert load_best_series("circle", "result", tmp_path).raw_score == 0.4 + 3e-12


@pytest.mark.parametrize("filename,fields", [
    ("best_metadata.json", {"metrics": {"raw_score": 0.5}}),
    ("archive_metadata.json", {"raw_score": 0.5}),
    ("best_summary.json", {"raw_score": 0.5}),
])
def test_conflicting_archive_scores_are_rejected(tmp_path, filename, fields):
    write_json(tmp_path, "best_solution.json", solution(raw_score=0.4))
    write_json(tmp_path, filename, fields)
    with pytest.raises(VisualizationError, match="Conflicting raw_score"):
        load_best_series("circle", "result", tmp_path)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "0.4", True])
def test_invalid_summary_score_not_ignored(tmp_path, bad):
    write_json(tmp_path, "best_solution.json", solution(raw_score=0.4))
    write_json(tmp_path, "best_summary.json", {"raw_score": bad})
    with pytest.raises(VisualizationError, match="finite numeric raw_score"):
        load_best_series("circle", "result", tmp_path)


@pytest.mark.parametrize("fields", [{}, {"value": 0.4}, {"sum_radii": 0.4}])
def test_missing_archive_score_never_uses_sampler_or_geometry(tmp_path, fields):
    write_json(tmp_path, "best_solution.json", solution(**fields))
    with pytest.raises(VisualizationError, match="No finite raw_score"):
        load_best_series("circle", "result", tmp_path)


@pytest.mark.parametrize("filename,fields", [
    ("best_summary.json", {"program_id": "other"}),
    ("best_metadata.json", {"program_id": "other"}),
    ("archive_metadata.json", {"program_id": "other"}),
])
def test_program_ids_must_agree(tmp_path, filename, fields):
    write_json(tmp_path, "best_solution.json", solution(raw_score=0.4, program_id="selected"))
    write_json(tmp_path, filename, fields)
    with pytest.raises(VisualizationError, match="Conflicting program IDs"):
        load_best_series("circle", "result", tmp_path)


@pytest.mark.parametrize("task", ["circle", "circle_packing", "circle_packing/n2", "circle_packing_n2"])
def test_circle_task_names(task, tmp_path):
    write_json(tmp_path, "best_state.json", {"construction": PACKING, "raw_score": 0.4, "task_id": task})
    assert len(load_best_series("circle", "result", tmp_path).solution.radii) == 2


@pytest.mark.parametrize("filename,fields", [
    ("best_metadata.json", {"task_path": "ac_inequalities/ac1"}),
    ("archive_metadata.json", {"task_id": "erdos_min_overlap"}),
    ("best_summary.json", {"task_path": "circle_packing/n0"}),
])
def test_incompatible_task_metadata_rejected(tmp_path, filename, fields):
    write_json(tmp_path, "best_solution.json", solution(raw_score=0.4))
    write_json(tmp_path, filename, fields)
    with pytest.raises(VisualizationError, match="Task mismatch"):
        load_best_series("circle", "result", tmp_path)


@pytest.mark.parametrize("fields", [
    {"task_path": "circle_packing/n3"}, {"task_id": "circle_packing_n3"},
    {"n_circles": 3}, {"metadata": {"num_circles": "2"}}, {"num_circles": True},
])
def test_declared_circle_count_must_match_geometry(tmp_path, fields):
    write_json(tmp_path, "best_solution.json", solution(raw_score=0.4))
    write_json(tmp_path, "best_summary.json", fields)
    with pytest.raises(VisualizationError, match="Circle count mismatch"):
        load_best_series("circle", "result", tmp_path)


def test_path_circle_count_must_match(tmp_path):
    root = tmp_path / "circle_packing" / "n26" / "best"
    write_json(root, "best_solution.json", solution(raw_score=0.4))
    with pytest.raises(VisualizationError, match="expected 26, got 2"):
        load_best_series("circle", "result", root)


@pytest.mark.parametrize("data", [
    [[], []], [[[0.5, 0.5]], []], [[[0.5, 0.5]], [0.1, 0.2]],
    [[[0.5, 0.5]], [float("nan")]], [[[float("inf"), 0.5]], [0.1]],
    [[[0.5, 0.5]], ["0.1"]], [[[True, 0.5]], [0.1]],
    [[[0.5, 0.5]], [-0.1]], [[[0.05, 0.5]], [0.1]],
    [[[0.45, 0.5], [0.55, 0.5]], [0.1, 0.1]],
    [[[0.5], [0.5, 0.2]], [0.1, 0.1]],
])
def test_invalid_circle_geometry_is_rejected(data):
    with pytest.raises(VisualizationError):
        validate_circle_data(data)


def test_invalid_primary_state_never_falls_back(tmp_path):
    write_json(tmp_path, "best_state.json", {"construction": [[], []], "raw_score": 0.4})
    write_json(tmp_path, "best_solution.json", solution(raw_score=0.4))
    with pytest.raises(VisualizationError, match="at least one circle"):
        load_best_series("circle", "result", tmp_path)


def test_unknown_solution_schema_is_rejected(tmp_path):
    write_json(tmp_path, "best_solution.json", solution(raw_score=0.4, schema_version="future_v2"))
    with pytest.raises(VisualizationError, match="Unsupported schema"):
        load_best_series("circle", "result", tmp_path)


def test_missing_solution_fails_without_program_fallback(tmp_path):
    (tmp_path / "best_program.py").write_text("raise AssertionError('candidate executed')", encoding="utf-8")
    with pytest.raises(VisualizationError, match="Required artifact is missing"):
        load_best_series("circle", "result", tmp_path)
