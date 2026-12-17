"""Optional frozen mathematical constructions for comparing local results."""

from __future__ import annotations

import math
from pathlib import Path

from tools.visualization.common import VisualizationError, load_json
from tools.visualization.math_result_inputs import MathSeries, validate_sequence


BASELINE_NAMES = {
    "erdos": ("human", "alphaevolve", "ttt-discover"),
    "ac1": ("human", "alphaevolve", "thetaevolve", "ttt-discover"),
}
_BASELINE_DIR = Path(__file__).resolve().with_suffix("")


def load_baseline_series(task: str, name: str) -> MathSeries:
    """Load one explicitly requested baseline using only bundled JSON data."""
    if task not in BASELINE_NAMES:
        raise VisualizationError(f"Unsupported baseline task {task!r}; choose erdos or ac1")
    if name not in BASELINE_NAMES[task]:
        choices = ", ".join(BASELINE_NAMES[task])
        raise VisualizationError(f"Unknown {task} baseline {name!r}; choose {choices}")

    path = _BASELINE_DIR / f"{task}_{name}.json"
    payload = load_json(path)
    if (
        payload.get("schema_version") != "math_baseline_v1"
        or payload.get("task") != task
        or payload.get("name") != name
    ):
        raise VisualizationError(f"Baseline identity mismatch in {path}")
    label = payload.get("label")
    score = payload.get("raw_score")
    if not isinstance(label, str) or not label.strip():
        raise VisualizationError(f"Baseline label is missing in {path}")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
        raise VisualizationError(f"Baseline raw_score must be finite in {path}")
    return MathSeries(
        label=label,
        task=task,
        sequence=validate_sequence(task, payload.get("sequence")),
        raw_score=float(score),
        source=str(path),
    )
