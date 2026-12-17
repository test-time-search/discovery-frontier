from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class VisualizationError(RuntimeError):
    """Raised when exported result artifacts cannot be visualized safely."""


def load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise VisualizationError(f"Required artifact is missing: {path}") from exc
    except json.JSONDecodeError as exc:
        raise VisualizationError(f"Invalid JSON artifact: {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise VisualizationError(f"Expected JSON object in {path}")
    return payload
