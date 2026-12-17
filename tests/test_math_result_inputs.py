import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.visualization.common import VisualizationError
from tools.visualization.math_result_inputs import load_best_series, validate_sequence


def write_json(root: Path, name: str, payload) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / name).write_text(json.dumps(payload), encoding="utf-8")


def solution(data, **fields):
    return {"current_solution": {"data": data, "solution_id": "evaluator-output-id"}, **fields}


def test_state_has_priority_and_does_not_execute_or_read_candidate(tmp_path, monkeypatch):
    write_json(tmp_path, "best_state.json", {
        "construction": [0.2, 0.8], "raw_score": 0.38,
        "id": "state-id", "program_id": "program-id", "value": -123,
        "metadata": {"problem_type": "erdos_min_overlap"},
    })
    # The unused secondary artifact may be malformed; it must not override the state.
    (tmp_path / "best_solution.json").write_text("bad JSON", encoding="utf-8")
    (tmp_path / "best_program.py").write_text("raise AssertionError('candidate executed')", encoding="utf-8")
    write_json(tmp_path, "best_metadata.json", {"id": "program-id", "metrics": {"raw_score": 0.38 + 1e-12}})
    write_json(tmp_path, "archive_metadata.json", {"program_id": "program-id", "raw_score": 0.38, "task_id": "erdos_min_overlap"})
    original = Path.read_text

    def guarded_read(path, *args, **kwargs):
        if path.name in {"best_program.py", "best_solution.json"}:
            raise AssertionError(f"Unexpected file read: {path.name}")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", guarded_read)
    series = load_best_series("erdos", "DFT", tmp_path)
    assert series.raw_score == 0.38
    assert series.label == "DFT" and series.task == "erdos"
    assert series.source == str((tmp_path / "best_state.json").resolve())
    np.testing.assert_array_equal(series.sequence, [0.2, 0.8])


@pytest.mark.parametrize("primary", ["invalid json", {}, {"construction": []}, {"construction": [[0.5, 0.5]]}])
def test_existing_invalid_state_never_falls_back(tmp_path, primary):
    if isinstance(primary, str):
        (tmp_path / "best_state.json").write_text(primary, encoding="utf-8")
    else:
        write_json(tmp_path, "best_state.json", primary)
    write_json(tmp_path, "best_solution.json", solution([[0.2, 0.8], 0.4, 2], raw_score=0.38))
    with pytest.raises(VisualizationError):
        load_best_series("erdos", "bad primary", tmp_path)


@pytest.mark.parametrize("versioned", [False, True])
@pytest.mark.parametrize("task,data,score", [("erdos", [[0.25, 0.75], 123.0, 2], 0.381), ("ac1", [1, 2, 3], 1.51)])
def test_solution_formats_preserve_authoritative_score(tmp_path, versioned, task, data, score):
    fields = {"schema_version": "tt_best_solution_v1"} if versioned else {}
    write_json(tmp_path, "best_solution.json", solution(data, **fields))
    write_json(tmp_path, "best_metadata.json", {"id": "program-id", "metrics": {"raw_score": score}})
    write_json(tmp_path, "archive_metadata.json", {"program_id": "program-id", "raw_score": score})
    series = load_best_series(task, "result", tmp_path)
    assert series.raw_score == score
    np.testing.assert_array_equal(series.sequence, data[0] if task == "erdos" else data)


def test_best_metadata_score_precedes_archive_and_null_is_absent(tmp_path):
    write_json(tmp_path, "best_solution.json", solution([1, 2], raw_score=None))
    score = 1.5 + 1e-12
    write_json(tmp_path, "best_metadata.json", {"metrics": {"raw_score": score}})
    write_json(tmp_path, "archive_metadata.json", {"raw_score": 1.5})
    assert load_best_series("ac1", "result", tmp_path).raw_score == score
    write_json(tmp_path, "best_metadata.json", {"metrics": {"raw_score": None}})
    assert load_best_series("ac1", "result", tmp_path).raw_score == 1.5


@pytest.mark.parametrize("scores", [(1.5, 1.6, None), (None, 1.5, 1.6), (1.5, None, 1.6)])
def test_raw_score_conflicts_are_errors(tmp_path, scores):
    write_json(tmp_path, "best_solution.json", solution([1, 2], raw_score=scores[0]))
    write_json(tmp_path, "best_metadata.json", {"metrics": {"raw_score": scores[1]}})
    write_json(tmp_path, "archive_metadata.json", {"raw_score": scores[2]})
    with pytest.raises(VisualizationError, match="Conflicting raw_score"):
        load_best_series("ac1", "result", tmp_path)


@pytest.mark.parametrize("location", ["asset", "bestmeta", "archive"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, "1.5"])
def test_present_invalid_raw_score_is_not_hidden_by_other_metadata(tmp_path, location, bad):
    write_json(tmp_path, "best_solution.json", solution([1, 2], raw_score=bad if location == "asset" else 1.5))
    write_json(tmp_path, "best_metadata.json", {"metrics": {"raw_score": bad if location == "bestmeta" else 1.5}})
    write_json(tmp_path, "archive_metadata.json", {"raw_score": bad if location == "archive" else 1.5})
    with pytest.raises(VisualizationError, match="finite numeric raw_score"):
        load_best_series("ac1", "result", tmp_path)


@pytest.mark.parametrize("primary", ["best_state.json", "best_solution.json"])
def test_missing_raw_score_does_not_use_value_or_c5(tmp_path, primary):
    payload = {"construction": [0.25, 0.75], "value": -0.38} if primary == "best_state.json" else solution([[0.25, 0.75], 0.38, 2], value=-0.38)
    write_json(tmp_path, primary, payload)
    with pytest.raises(VisualizationError, match="No finite raw_score"):
        load_best_series("erdos", "result", tmp_path)


@pytest.mark.parametrize("identifiers", [("a", "b", "a"), (None, "a", "b"), ("a", None, "b")])
def test_program_id_conflicts_are_errors(tmp_path, identifiers):
    write_json(tmp_path, "best_solution.json", solution([1, 2], raw_score=1.5, program_id=identifiers[0]))
    write_json(tmp_path, "best_metadata.json", {"id": identifiers[1]})
    write_json(tmp_path, "archive_metadata.json", {"program_id": identifiers[2]})
    with pytest.raises(VisualizationError, match="Conflicting program IDs"):
        load_best_series("ac1", "result", tmp_path)


@pytest.mark.parametrize("metadata", [
    {"task_id": "first_autocorrelation_inequality"},
    {"task_id": "first_autocorr_inequality"},
    {"task_path": "ac_inequalities/ac1"},
    {"metadata": {"problem_type": "first_autocorrelation_inequality"}},
])
def test_ac1_task_metadata_accepts_real_archive_names(tmp_path, metadata):
    write_json(tmp_path, "best_state.json", {"construction": [1, 2], "raw_score": 1.5, **metadata})
    assert load_best_series("ac1", "result", tmp_path).raw_score == 1.5


@pytest.mark.parametrize("filename,payload", [
    ("best_state.json", {"construction": [1, 2], "raw_score": 1.5, "metadata": {"problem_type": "second_autocorrelation_inequality"}}),
    ("best_metadata.json", {"task_path": "ac_inequalities/ac2"}),
    ("archive_metadata.json", {"task_id": "erdos_min_overlap"}),
])
def test_wrong_task_metadata_rejected_in_each_asset(tmp_path, filename, payload):
    write_json(tmp_path, "best_state.json", {"construction": [1, 2], "raw_score": 1.5})
    write_json(tmp_path, filename, payload)
    with pytest.raises(VisualizationError, match="Task mismatch"):
        load_best_series("ac1", "result", tmp_path)


@pytest.mark.parametrize("filename", ["best_state.json", "best_solution.json"])
def test_unknown_declared_schema_is_explicit_error(tmp_path, filename):
    payload = {"construction": [1, 2], **solution([1, 2]), "raw_score": 1.5, "schema_version": "future_v99"}
    write_json(tmp_path, filename, payload)
    with pytest.raises(VisualizationError, match="Unsupported schema"):
        load_best_series("ac1", "result", tmp_path)


@pytest.mark.parametrize("data", [[], [[1, 2]], ["1", "2"], [True, 2], [1, float("nan")], [1, float("inf")], [1, 1], {"h": [1, 2]}])
def test_invalid_ac1_sequences_rejected(data):
    with pytest.raises(VisualizationError):
        validate_sequence("ac1", data)


@pytest.mark.parametrize("data", [[-0.1, 1.1], [0.2, 0.2], [0, float("inf")], [0, float("nan")]])
def test_erdos_constraints_rejected_without_repair(data):
    with pytest.raises(VisualizationError):
        validate_sequence("erdos", data)


def test_erdos_tolerance_preserves_values_and_numpy_input():
    data = np.array([0.25, 0.750000001])
    np.testing.assert_array_equal(validate_sequence("erdos", data), data)
    assert validate_sequence("erdos", [0.5, 0.5]).tolist() == [0.5, 0.5]


@pytest.mark.parametrize("data", [[0.25, 0.75], [[0.25, 0.75], 0.38, 3], [[0.25, 0.75], 0.38, True], [[0.25, 0.75], float("nan"), 2], [[0.25, 0.75], "0.38", 2]])
def test_invalid_erdos_solution_shape_or_metadata_rejected(tmp_path, data):
    write_json(tmp_path, "best_solution.json", solution(data, raw_score=0.38))
    with pytest.raises(VisualizationError):
        load_best_series("erdos", "result", tmp_path)


def test_optional_metadata_malformed_is_not_ignored(tmp_path):
    write_json(tmp_path, "best_solution.json", solution([1, 2], raw_score=1.5))
    write_json(tmp_path, "best_metadata.json", {"metrics": []})
    with pytest.raises(VisualizationError, match="metrics must be a JSON object"):
        load_best_series("ac1", "result", tmp_path)
