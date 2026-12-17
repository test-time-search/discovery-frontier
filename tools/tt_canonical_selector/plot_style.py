"""Publication-oriented plotting primitives for canonical analysis views.

This module deliberately contains no artifact loading.  Plot configuration is
kept separate from evidence and analysis identity so figures can be regenerated
locally without rebuilding an observed audit or replay evaluation.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_PALETTE = (
    "#1f4e79",
    "#c55a11",
    "#548235",
    "#7030a0",
    "#00a2a5",
    "#c00000",
    "#7f6000",
    "#44546a",
)


class StyleError(ValueError):
    """Invalid render-only configuration."""


@dataclass(frozen=True)
class ReferenceLine:
    label: str
    value: float
    color: str = "#c00000"


@dataclass(frozen=True)
class ReferenceBand:
    label: str
    low: float
    high: float
    color: str = "#c00000"


@dataclass(frozen=True)
class PlotConfig:
    formats: tuple[str, ...] = ("svg", "pdf")
    width: float = 9.4
    height: float = 6.0
    dpi: int = 180
    palette: tuple[str, ...] = DEFAULT_PALETTE
    smoothing_window: int = 5
    reference_lines: tuple[ReferenceLine, ...] = ()
    reference_bands: tuple[ReferenceBand, ...] = ()
    tail_inset_start: int | None = None
    tail_inset_end: int | None = None
    display_order: tuple[str, ...] = ()

    def semantic_object(self) -> dict[str, Any]:
        return {
            "display_order": list(self.display_order),
            "dpi": self.dpi,
            "formats": list(self.formats),
            "height": self.height,
            "palette": list(self.palette),
            "reference_bands": [
                {
                    "color": item.color,
                    "high": item.high,
                    "label": item.label,
                    "low": item.low,
                }
                for item in self.reference_bands
            ],
            "reference_lines": [
                {"color": item.color, "label": item.label, "value": item.value}
                for item in self.reference_lines
            ],
            "smoothing_window": self.smoothing_window,
            "tail_inset_end": self.tail_inset_end,
            "tail_inset_start": self.tail_inset_start,
            "width": self.width,
        }


def _finite(value: Any, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise StyleError(f"{field} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise StyleError(f"{field} must be finite")
    return result


def _string(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise StyleError(f"{field} must be a non-empty string")
    return value.strip()


def _reference_line(value: Any, *, field: str) -> ReferenceLine:
    if not isinstance(value, Mapping):
        raise StyleError(f"{field} must be an object")
    if not {"label", "value"}.issubset(value):
        raise StyleError(f"{field} requires label and value")
    return ReferenceLine(
        label=_string(value["label"], field=f"{field}.label"),
        value=_finite(value["value"], field=f"{field}.value"),
        color=_string(value.get("color", "#c00000"), field=f"{field}.color"),
    )


def _reference_band(value: Any, *, field: str) -> ReferenceBand:
    if not isinstance(value, Mapping):
        raise StyleError(f"{field} must be an object")
    if not {"label", "low", "high"}.issubset(value):
        raise StyleError(f"{field} requires label, low, and high")
    low = _finite(value["low"], field=f"{field}.low")
    high = _finite(value["high"], field=f"{field}.high")
    if high < low:
        low, high = high, low
    return ReferenceBand(
        label=_string(value["label"], field=f"{field}.label"),
        low=low,
        high=high,
        color=_string(value.get("color", "#c00000"), field=f"{field}.color"),
    )


def parse_config(raw: str | None) -> PlotConfig:
    """Parse an inline JSON object or a JSON file path."""

    if raw is None:
        return PlotConfig()
    # Do not stat a potentially long inline JSON document as a filesystem
    # path.  Besides being unnecessary, that can raise ENAMETOOLONG before the
    # JSON parser gets a chance to validate the actual config.
    stripped = raw.lstrip()
    if stripped.startswith("{"):
        text = raw
    else:
        candidate = Path(raw).expanduser()
        try:
            text = candidate.read_text(encoding="utf-8") if candidate.is_file() else raw
        except OSError as exc:
            raise StyleError(f"cannot read --config path: {candidate}: {exc}") from exc
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise StyleError(f"invalid --config JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise StyleError("--config must decode to an object")
    allowed = {
        "formats",
        "width",
        "height",
        "dpi",
        "palette",
        "smoothing_window",
        "reference_lines",
        "reference_bands",
        "tail_inset_start",
        "tail_inset_end",
        "display_order",
    }
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise StyleError(f"unknown render config keys: {unknown!r}")
    raw_formats = value.get("formats", ["svg", "pdf"])
    if not isinstance(raw_formats, list) or not raw_formats:
        raise StyleError("formats must be a non-empty list")
    formats = tuple(_string(item, field="formats[]").lower() for item in raw_formats)
    if len(set(formats)) != len(formats) or not set(formats) <= {"svg", "pdf", "png"}:
        raise StyleError("formats must be unique values drawn from svg,pdf,png")
    raw_palette = value.get("palette", list(DEFAULT_PALETTE))
    if not isinstance(raw_palette, list) or not raw_palette:
        raise StyleError("palette must be a non-empty list")
    palette = tuple(_string(item, field="palette[]") for item in raw_palette)
    smoothing = value.get("smoothing_window", 5)
    if type(smoothing) is not int or smoothing <= 0:
        raise StyleError("smoothing_window must be a positive integer")
    dpi = value.get("dpi", 180)
    if type(dpi) is not int or dpi <= 0:
        raise StyleError("dpi must be a positive integer")
    lines = value.get("reference_lines", [])
    bands = value.get("reference_bands", [])
    order = value.get("display_order", [])
    if not isinstance(lines, list) or not isinstance(bands, list):
        raise StyleError("reference_lines and reference_bands must be lists")
    if not isinstance(order, list) or any(
        not isinstance(item, str) or not item.strip() for item in order
    ):
        raise StyleError("display_order must be a list of non-empty strings")
    normalized_order = tuple(item.strip() for item in order)
    if len(set(normalized_order)) != len(normalized_order):
        raise StyleError("display_order entries must be unique")
    start = value.get("tail_inset_start")
    end = value.get("tail_inset_end")
    for field, item in (("tail_inset_start", start), ("tail_inset_end", end)):
        if item is not None and (type(item) is not int or item < 0):
            raise StyleError(f"{field} must be null or a non-negative integer")
    if start is None and end is not None:
        raise StyleError("tail_inset_end requires tail_inset_start")
    if start is not None and end is not None and end < start:
        raise StyleError("tail_inset_end must be >= tail_inset_start")
    width = _finite(value.get("width", 9.4), field="width")
    height = _finite(value.get("height", 6.0), field="height")
    if width <= 0 or height <= 0:
        raise StyleError("width and height must be positive")
    return PlotConfig(
        formats=formats,
        width=width,
        height=height,
        dpi=dpi,
        palette=palette,
        smoothing_window=smoothing,
        reference_lines=tuple(
            _reference_line(item, field=f"reference_lines[{index}]")
            for index, item in enumerate(lines)
        ),
        reference_bands=tuple(
            _reference_band(item, field=f"reference_bands[{index}]")
            for index, item in enumerate(bands)
        ),
        tail_inset_start=start,
        tail_inset_end=end,
        display_order=normalized_order,
    )


def matplotlib_modules() -> tuple[Any, Any]:
    """Load matplotlib with a writable, headless cache/backend."""

    os.environ.setdefault("MPLCONFIGDIR", "/tmp/tt-canonical-matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matplotlib.rcParams.update(
        {
            "axes.edgecolor": "#4b5563",
            "axes.labelcolor": "#1f2937",
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.titlelocation": "left",
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "grid.color": "#e5e7eb",
            "grid.linewidth": 0.7,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "savefig.bbox": "tight",
            "svg.fonttype": "none",
            # Matplotlib otherwise salts generated element IDs randomly, which
            # makes identical renders produce different payload hashes.
            "svg.hashsalt": "tt-canonical-selector",
        }
    )
    return matplotlib, plt


def integer_log_ticks(steps: Sequence[int]) -> tuple[list[float], list[str]]:
    """Return log2(step+1) positions labelled with integer rollout steps."""

    if not steps:
        return [], []
    lo, hi = min(steps), max(steps)
    candidates = [0, 1, 2, 4, 9, 19, 29, 49, 63, 99, 199, 399, 799]
    ticks = sorted({lo, hi, *(value for value in candidates if lo <= value <= hi)})
    return [math.log2(value + 1.0) for value in ticks], [str(value) for value in ticks]


def rolling_mean(values: Sequence[float | None], window: int) -> list[float | None]:
    output: list[float | None] = []
    for index in range(len(values)):
        bucket = [
            value
            for value in values[max(0, index - window + 1) : index + 1]
            if value is not None and math.isfinite(value)
        ]
        output.append(sum(bucket) / len(bucket) if bucket else None)
    return output


def set_log_step_axis(axis: Any, steps: Sequence[int]) -> list[float]:
    positions = [math.log2(step + 1.0) for step in steps]
    ticks, labels = integer_log_ticks(steps)
    axis.set_xticks(ticks, labels)
    axis.set_xlabel("Rollout step")
    axis.grid(True, alpha=0.9)
    return positions


def set_integer_rank_axis(axis: Any, ranks: Sequence[int]) -> None:
    """Use a base-2 rank axis while keeping human-readable integer labels."""

    positive = sorted({rank for rank in ranks if type(rank) is int and rank > 0})
    if not positive:
        return
    low, high = positive[0], positive[-1]
    powers: list[int] = []
    value = 1
    while value <= high:
        if value >= low:
            powers.append(value)
        value *= 2
    ticks = sorted({low, high, *powers})
    axis.set_xscale("log", base=2)
    axis.set_xticks(ticks, [str(value) for value in ticks])
    axis.minorticks_off()


def set_precise_numeric_y_axis(axis: Any, values: Sequence[float]) -> None:
    """Keep small raw-score differences visible without a misleading offset."""

    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return
    span = max(finite) - min(finite)
    if span <= 0:
        magnitude = max(abs(finite[0]), 1e-12)
        decimals = max(3, min(12, int(math.ceil(-math.log10(magnitude))) + 4))
    else:
        decimals = max(3, min(12, int(math.ceil(-math.log10(span))) + 2))
    from matplotlib.ticker import FuncFormatter

    axis.ticklabel_format(axis="y", style="plain", useOffset=False)
    axis.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _position: f"{value:.{decimals}f}")
    )


def not_available_figure(title: str, explanation: str, config: PlotConfig) -> Any:
    _matplotlib, plt = matplotlib_modules()
    figure, axis = plt.subplots(figsize=(config.width, config.height), constrained_layout=True)
    axis.set_axis_off()
    axis.text(0.5, 0.57, "not available", ha="center", va="center", fontsize=24, color="#9ca3af", weight="bold")
    axis.text(0.5, 0.46, explanation, ha="center", va="center", fontsize=10, color="#4b5563", wrap=True)
    figure.suptitle(title, x=0.03, ha="left", fontsize=14, weight="bold")
    return figure
