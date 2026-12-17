"""Read archived math constructions without executing candidate programs."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import re
from typing import Any

import numpy as np

from tools.visualization.common import VisualizationError, load_json
from tools.visualization.plot_circle_packing import (
    CirclePackingSolution, infer_n_circles, parse_circle_solution,
)


@dataclass(frozen=True)
class MathSeries:
    label: str
    task: str
    sequence: np.ndarray
    raw_score: float
    source: str


@dataclass(frozen=True)
class CircleSeries:
    label: str
    task: str
    solution: CirclePackingSolution
    raw_score: float
    source: str


_TASK_NAMES = {
    "ac1": frozenset({
        "ac1", "ac_inequalities/ac1", "first_autocorrelation_inequality",
        "first_autocorr_inequality",
    }),
    "erdos": frozenset({"erdos", "erdos_min_overlap", "erdos_min_overlap/erdos"}),
    "circle": frozenset({"circle", "circle_packing"}),
}
_TASK_FIELDS = ("task", "task_id", "task_path", "problem_type")
_CIRCLE_TASK = re.compile(r"circle_packing(?:/|_)n([1-9][0-9]*)\Z")


def _require_task(task: str) -> None:
    if task not in _TASK_NAMES:
        raise VisualizationError(f"Unsupported math task: {task!r}; expected ac1, erdos, or circle")


def validate_sequence(task: str, data: Any) -> np.ndarray:
    """Validate a one-dimensional height sequence without changing its values."""
    _require_task(task)
    if task == "circle":
        raise VisualizationError("circle: expected centers and radii, not a height sequence")
    try:
        values = np.asarray(data)
    except (TypeError, ValueError, OverflowError) as exc:
        raise VisualizationError(f"{task}: expected a non-empty numeric one-dimensional sequence") from exc
    if values.ndim != 1 or values.size == 0:
        raise VisualizationError(f"{task}: expected a non-empty numeric one-dimensional sequence")
    # Do not silently coerce strings, booleans, complex numbers, or ragged arrays.
    if values.dtype.kind not in "iuf" or (
        isinstance(data, (list, tuple)) and any(isinstance(v, (bool, np.bool_)) for v in data)
    ):
        raise VisualizationError(f"{task}: sequence must contain real numeric values, not strings or booleans")
    try:
        sequence = values.astype(float, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise VisualizationError(f"{task}: sequence cannot be represented as numeric values") from exc
    if not np.all(np.isfinite(sequence)):
        raise VisualizationError(f"{task}: sequence contains NaN or infinite values")
    if task == "erdos":
        if np.any(sequence < 0) or np.any(sequence > 1):
            raise VisualizationError("erdos: heights must lie in [0, 1]")
        if not np.isclose(sequence.sum(), len(sequence) / 2, rtol=1e-8, atol=1e-8):
            raise VisualizationError("erdos: heights must satisfy sum(h) = n/2; input is not renormalized")
    elif sequence.min() == sequence.max():
        raise VisualizationError("ac1: a constant sequence cannot be normalized for plotting")
    return sequence


def _validate_task_metadata(task: str, payload: dict[str, Any], source: Path) -> None:
    containers = [(str(source), payload)]
    metadata = payload.get("metadata")
    if isinstance(metadata, dict):
        containers.append((f"{source}:metadata", metadata))
    for location, container in containers:
        for key in _TASK_FIELDS:
            value = container.get(key)
            if value is None:
                continue
            valid = isinstance(value, str) and (
                value in _TASK_NAMES[task] or (task == "circle" and _CIRCLE_TASK.fullmatch(value))
            )
            if not valid:
                raise VisualizationError(
                    f"Task mismatch in {location}: {key}={value!r} does not identify {task}"
                )


def validate_circle_data(data: Any, *, expected_n: int | None = None) -> CirclePackingSolution:
    """Validate original packing geometry with the existing circle parser."""
    if not isinstance(data, (list, tuple)) or len(data) != 2:
        raise VisualizationError("Circle solution data must be [centers, radii]")

    def contains_bool(value: Any) -> bool:
        if isinstance(value, (list, tuple)):
            return any(contains_bool(item) for item in value)
        return isinstance(value, (bool, np.bool_))

    for values in data:
        try:
            array = np.asarray(values)
        except (TypeError, ValueError, OverflowError) as exc:
            raise VisualizationError("Circle centers and radii must contain real numeric values") from exc
        if array.dtype.kind not in "iuf" or contains_bool(values):
            raise VisualizationError("Circle centers and radii must contain real numeric values, not strings or booleans")
        if array.size == 0:
            raise VisualizationError("Circle packing must contain at least one circle")
    try:
        return parse_circle_solution(data, expected_n=expected_n)
    except (TypeError, ValueError, OverflowError) as exc:
        raise VisualizationError("Circle centers and radii cannot be represented as numeric values") from exc


def _validate_circle_counts(
    count: int, best_dir: Path, assets: list[tuple[Path, dict[str, Any]]],
) -> None:
    expected = infer_n_circles(best_dir)
    counts: list[tuple[str, Any]] = []
    if expected is not None:
        counts.append((str(best_dir), expected))
    for source, payload in assets:
        containers = [(str(source), payload)]
        if isinstance(payload.get("metadata"), dict):
            containers.append((f"{source}:metadata", payload["metadata"]))
        for location, container in containers:
            for field in _TASK_FIELDS:
                value = container.get(field)
                match = _CIRCLE_TASK.fullmatch(value) if isinstance(value, str) else None
                if match:
                    counts.append((f"{location}:{field}", int(match[1])))
            for field in ("n_circles", "num_circles"):
                if container.get(field) is not None:
                    counts.append((f"{location}:{field}", container[field]))
    for location, value in counts:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value != count:
            raise VisualizationError(f"Circle count mismatch at {location}: expected {value!r}, got {count}")


def _raw_score(value: Any, location: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise VisualizationError(f"{location} must be a finite numeric raw_score")
    try:
        score = float(value)
    except OverflowError as exc:
        raise VisualizationError(f"{location} must be a finite numeric raw_score") from exc
    if not np.isfinite(score):
        raise VisualizationError(f"{location} must be a finite numeric raw_score")
    return score


def _consistent_program_ids(identifiers: list[tuple[str, Any]]) -> None:
    present = []
    for location, value in identifiers:
        if value is None:
            continue
        if not isinstance(value, str) or not value.strip():
            raise VisualizationError(f"Invalid program ID at {location}: {value!r}")
        present.append((location, value))
    if len({value for _, value in present}) > 1:
        detail = ", ".join(f"{location}={value!r}" for location, value in present)
        raise VisualizationError(f"Conflicting program IDs: {detail}")


def _solution_sequence(task: str, payload: dict[str, Any], source: Path) -> np.ndarray:
    current = payload.get("current_solution")
    if not isinstance(current, dict) or "data" not in current:
        raise VisualizationError(f"{source} must contain current_solution.data")
    data = current["data"]
    if task == "ac1":
        return validate_sequence(task, data)
    if not isinstance(data, list) or len(data) != 3:
        raise VisualizationError(f"{source}: erdos current_solution.data must be [h, c5, n]")
    heights, reported_c5, n = data
    if isinstance(reported_c5, bool) or not isinstance(reported_c5, (int, float)):
        raise VisualizationError(f"{source}: erdos c5 must be numeric and finite")
    try:
        finite_c5 = np.isfinite(float(reported_c5))
    except OverflowError:
        finite_c5 = False
    if not finite_c5:
        raise VisualizationError(f"{source}: erdos c5 must be numeric and finite")
    sequence = validate_sequence(task, heights)
    if isinstance(n, bool) or not isinstance(n, (int, float)):
        raise VisualizationError(f"{source}: erdos n must be an integer matching the height count")
    try:
        valid_n = np.isfinite(float(n)) and n == len(sequence)
    except OverflowError:
        valid_n = False
    if not valid_n:
        raise VisualizationError(f"{source}: erdos n must be an integer matching the height count")
    return sequence


def load_best_series(task: str, label: str, best_dir: Path) -> MathSeries | CircleSeries:
    """Prefer an existing state; accept solution JSON only when no state exists.

    Scores come exclusively from raw_score fields and must agree wherever
    present. State IDs and evaluator solution IDs are separate namespaces from
    program IDs. Circle also accepts legacy best_summary scores and program IDs.
    """
    _require_task(task)
    best_dir = Path(best_dir)
    state_path = best_dir / "best_state.json"
    source = state_path if state_path.exists() else best_dir / "best_solution.json"
    payload = load_json(source)
    if "schema_version" in payload:
        allowed = source.name == "best_solution.json" and payload["schema_version"] == "tt_best_solution_v1"
        if not allowed:
            raise VisualizationError(f"Unsupported schema in {source}: {payload['schema_version']!r}")
    _validate_task_metadata(task, payload, source)
    if source == state_path:
        if "construction" not in payload:
            raise VisualizationError(f"{source} must contain construction")
        data = payload["construction"]
        if task != "circle":
            sequence = validate_sequence(task, data)
    elif task == "circle":
        current = payload.get("current_solution")
        if not isinstance(current, dict) or "data" not in current:
            raise VisualizationError(f"{source} must contain current_solution.data")
        data = current["data"]
    else:
        sequence = _solution_sequence(task, payload, source)
    if task == "circle":
        packing = validate_circle_data(data)

    bestmeta_path = best_dir / "best_metadata.json"
    archive_path = best_dir / "archive_metadata.json"
    bestmeta = load_json(bestmeta_path) if bestmeta_path.exists() else {}
    archive = load_json(archive_path) if archive_path.exists() else {}
    _validate_task_metadata(task, bestmeta, bestmeta_path)
    _validate_task_metadata(task, archive, archive_path)
    summary_path = best_dir / "best_summary.json"
    summary = load_json(summary_path) if task == "circle" and summary_path.exists() else {}
    if task == "circle":
        _validate_task_metadata(task, summary, summary_path)
        _validate_circle_counts(len(packing.radii), best_dir, [
            (source, payload), (bestmeta_path, bestmeta), (archive_path, archive), (summary_path, summary),
        ])
    metrics = bestmeta.get("metrics", {})
    if not isinstance(metrics, dict):
        raise VisualizationError(f"{bestmeta_path}: metrics must be a JSON object")
    identifiers = [
        (f"{source}:program_id", payload.get("program_id")),
        (f"{bestmeta_path}:id", bestmeta.get("id")),
        (f"{archive_path}:program_id", archive.get("program_id")),
    ]
    if task == "circle":
        identifiers.extend([
            (f"{bestmeta_path}:program_id", bestmeta.get("program_id")),
            (f"{summary_path}:program_id", summary.get("program_id")),
        ])
    _consistent_program_ids(identifiers)
    score_fields = [
        (f"{source}:raw_score", payload.get("raw_score")),
        (f"{bestmeta_path}:metrics.raw_score", metrics.get("raw_score")),
        (f"{archive_path}:raw_score", archive.get("raw_score")),
    ]
    if task == "circle":
        score_fields.append((f"{summary_path}:raw_score", summary.get("raw_score")))
    scores = [(location, _raw_score(value, location)) for location, value in score_fields]
    scores = [(location, score) for location, score in scores if score is not None]
    if not scores:
        raise VisualizationError(
            f"No finite raw_score for {source}; supply it in the selected asset, "
            "best_metadata.metrics, or archive_metadata"
            + (", or best_summary (sampler value and sum(radii) are not archived raw_score)"
               if task == "circle" else " (value and c5 are not raw_score)")
        )
    for (left_path, left), (right_path, right) in combinations(scores, 2):
        if not np.isclose(left, right, rtol=1e-10, atol=1e-12):
            raise VisualizationError(
                f"Conflicting raw_score: {left_path}={left!r}, {right_path}={right!r}"
            )
    if task == "circle":
        return CircleSeries(label, task, packing, scores[0][1], str(source.resolve()))
    return MathSeries(label, task, sequence, scores[0][1], str(source.resolve()))
