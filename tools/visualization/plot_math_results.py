"""Plot archived Erdős, AC1, and circle-packing best solutions.

Plotting conventions are adapted from test-time-training/discover Results.ipynb.
See math_baselines/README.md and LICENSE for source provenance and attribution.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, localcontext
from pathlib import Path
import sys
from typing import Sequence

import numpy as np

from tools.visualization.common import VisualizationError
from tools.visualization.math_baselines import BASELINE_NAMES, load_baseline_series
from tools.visualization.math_result_inputs import (
    CircleSeries, MathSeries, load_best_series, validate_circle_data, validate_sequence,
)


PLOT_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "cm",
    "text.usetex": False,
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 14,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#DDDDDD",
    "grid.linestyle": "-",
    "grid.alpha": 0.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
}
COLORS = ("#6495ED", "#E63946", "#222222", "#2CA02C", "#9467BD", "#FF7F0E", "#888888")
TASK_TITLES = {
    "erdos": "Erdős Minimum Overlap",
    "ac1": "First Autocorrelation Inequality",
    "circle": "Circle Packing",
}


@dataclass(frozen=True)
class _PreparedSeries:
    series: MathSeries
    step_x: np.ndarray
    step_y: np.ndarray
    convolution_x: np.ndarray | None = None
    convolution_y: np.ndarray | None = None


def _normalize(values: np.ndarray, *, label: str) -> np.ndarray:
    if not np.all(np.isfinite(values)):
        raise VisualizationError(f"{label}: cannot normalize non-finite values")
    low, high = float(np.min(values)), float(np.max(values))
    with np.errstate(over="ignore", invalid="ignore"):
        span = high - low
    if not np.isfinite(span) or span == 0:
        raise VisualizationError(f"{label}: min-max normalization requires a finite, nonzero range")
    return (values - low) / span


def format_upper_bound(task: str, raw_score: float) -> str:
    """Round the recorded bound upward without changing the underlying score."""
    if task not in {"erdos", "ac1"}:
        raise VisualizationError(f"Unsupported task: {task!r}")
    if isinstance(raw_score, bool) or not np.isfinite(raw_score):
        raise VisualizationError("raw_score must be finite and numeric")
    digits = 6 if task == "erdos" else 5
    value = Decimal(str(raw_score))
    with localcontext() as context:
        context.prec = max(28, value.adjusted() + digits + 2)
        rounded = value.quantize(Decimal(1).scaleb(-digits), rounding=ROUND_CEILING)
    return f"{rounded:.{digits}f}"


def _legend_label(series: MathSeries) -> str:
    symbol = "c" if series.task == "erdos" else "C_1"
    score = format_upper_bound(series.task, series.raw_score)
    return f"{series.label} ({len(series.sequence)}-piece): ${symbol} \\leq {score}$"


def _prepare_series(task: str, series: Sequence[MathSeries]) -> list[_PreparedSeries]:
    if task not in {"erdos", "ac1"}:
        raise VisualizationError(f"Unsupported task: {task!r}")
    if not series:
        raise VisualizationError("At least one series is required")
    labels: set[str] = set()
    prepared = []
    for item in series:
        if not isinstance(item, MathSeries):
            raise VisualizationError(f"{task}: expected a height-function series")
        if item.task != task:
            raise VisualizationError(f"{item.label}: expected task {task}, got {item.task}")
        if not isinstance(item.label, str) or not item.label.strip():
            raise VisualizationError("Series labels must be nonempty")
        if item.label in labels:
            raise VisualizationError(f"Duplicate series label: {item.label!r}")
        labels.add(item.label)
        format_upper_bound(task, item.raw_score)
        values = validate_sequence(task, item.sequence.tolist())
        # Include the right boundary so the last piece is drawn in full.
        step_x = np.linspace(-0.25, 0.25, len(values) + 1)
        if task == "erdos":
            prepared.append(_PreparedSeries(item, step_x, np.r_[values, values[-1]]))
        else:
            # Use the raw heights, independently of the archived score and label.
            # In particular, never mirror a convolution based on a method name.
            with np.errstate(over="ignore", invalid="ignore"):
                convolution = np.convolve(values, values)
            normalized = _normalize(values, label=item.label)
            normalized_convolution = _normalize(convolution, label=f"{item.label} autoconvolution")
            prepared.append(_PreparedSeries(
                item,
                step_x,
                np.r_[normalized, normalized[-1]],
                np.linspace(-0.5, 0.5, len(convolution) + 1),
                np.r_[normalized_convolution, normalized_convolution[-1]],
            ))
    return prepared


def _build_circle_figure(
    series: Sequence[CircleSeries], *, layout: str, title: str | None,
):
    """Compare complete packings without altering any center or radius."""
    if not series:
        raise VisualizationError("At least one series is required")
    labels: set[str] = set()
    prepared = []
    for item in series:
        if not isinstance(item, CircleSeries) or item.task != "circle":
            raise VisualizationError("circle: expected a circle-packing series")
        if not isinstance(item.label, str) or not item.label.strip():
            raise VisualizationError("Series labels must be nonempty")
        if item.label in labels:
            raise VisualizationError(f"Duplicate series label: {item.label!r}")
        labels.add(item.label)
        if isinstance(item.raw_score, bool) or not np.isfinite(item.raw_score):
            raise VisualizationError(f"{item.label}: raw_score must be finite and numeric")
        solution = validate_circle_data([item.solution.centers, item.solution.radii])
        prepared.append((item, solution))

    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle, Patch, Rectangle

    columns = len(prepared) if layout == "panels" else 1
    with matplotlib.rc_context(PLOT_STYLE):
        figure = Figure(figsize=(6 * columns, 6 + 0.22 * (len(prepared) if columns == 1 else 1)))
        FigureCanvasAgg(figure)
        axes = figure.subplots(1, columns, squeeze=False)[0]
        figure.suptitle(title if title is not None else TASK_TITLES["circle"])
        handles: list[list[Patch]] = [[] for _ in axes]
        filled = layout == "panels" or len(prepared) == 1
        for index, (item, solution) in enumerate(prepared):
            column = index if layout == "panels" else 0
            axis = axes[column]
            color = COLORS[index % len(COLORS)]
            for center, radius in zip(solution.centers, solution.radii):
                axis.add_patch(Circle(
                    (float(center[0]), float(center[1])), float(radius),
                    fill=filled, edgecolor=color, facecolor=color,
                    alpha=0.4 if filled else 0.85, linewidth=1.2,
                ))
            label = f"{item.label} (n={len(solution.radii)}): raw score={item.raw_score:.12g}"
            handles[column].append(Patch(facecolor=color if filled else "none", edgecolor=color, label=label))
            if layout == "panels":
                axis.set_title(item.label)
        for axis, legend_handles in zip(axes, handles):
            axis.add_patch(Rectangle((0, 0), 1, 1, fill=False, edgecolor="black", linewidth=1.5))
            axis.set_aspect("equal", adjustable="box")
            axis.set_xlim(-0.02, 1.02)
            axis.set_ylim(-0.02, 1.02)
            axis.set_xlabel("x")
            axis.set_ylabel("y")
            axis.grid(False)
            axis.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=9)
        figure.tight_layout()
    return figure


def build_figure(
    task: str,
    series: Sequence[MathSeries | CircleSeries],
    *,
    layout: str = "overlay",
    title: str | None = None,
):
    """Build a headless Figure without writing files or modifying global style."""
    if layout not in {"overlay", "panels"}:
        raise VisualizationError(f"Unsupported layout: {layout!r}")
    if task == "circle":
        return _build_circle_figure(series, layout=layout, title=title)
    prepared = _prepare_series(task, series)
    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    rows = 2 if task == "ac1" else 1
    columns = len(prepared) if layout == "panels" else 1
    width = max(6, 4.8 * columns) if layout == "panels" else 10
    with matplotlib.rc_context(PLOT_STYLE):
        figure = Figure(figsize=(width, 5 if rows == 2 else 3.3))
        FigureCanvasAgg(figure)
        axes = figure.subplots(rows, columns, squeeze=False, sharey="row")
        figure.suptitle(title if title is not None else TASK_TITLES[task])
        for index, item in enumerate(prepared):
            column = index if layout == "panels" else 0
            color = COLORS[index % len(COLORS)]
            axes[0, column].step(item.step_x, item.step_y, where="post",
                color=color, linewidth=1.5, alpha=0.85, label=_legend_label(item.series))
            if rows == 2:
                axes[1, column].step(item.convolution_x, item.convolution_y, where="post",
                    color=color, linewidth=1.5, alpha=0.85)
            if layout == "panels":
                axes[0, column].set_title(item.series.label)
        for column in range(columns):
            top = axes[0, column]
            top.set_xlim(-0.28, 0.28)
            top.set_ylim(-0.05, 1.15)
            top.set_xticks([])
            top.set_yticks([])
            top.legend(loc="upper left", fontsize=9)
            if rows == 2:
                bottom = axes[1, column]
                bottom.set_title("Autoconvolution")
                bottom.set_xlim(-0.52, 0.52)
                bottom.set_ylim(-0.02, 1.05)
                bottom.set_xticks([])
                bottom.set_yticks([])
        figure.tight_layout()
    return figure


def _formats(value: Sequence[str]) -> list[str]:
    clean = [item.strip().lower() for item in value]
    if not clean or any(item not in {"pdf", "png"} for item in clean):
        raise VisualizationError("Formats must be a nonempty list containing only pdf and/or png")
    return list(dict.fromkeys(clean))


def render_math_results(
    task: str,
    series: Sequence[MathSeries | CircleSeries],
    out_dir: Path,
    *,
    layout: str = "overlay",
    formats: Sequence[str] = ("pdf", "png"),
    title: str | None = None,
) -> list[Path]:
    """Render exactly the selected formats under the caller's output directory."""
    selected_formats = _formats(formats)
    figure = build_figure(task, series, layout=layout, title=title)
    import matplotlib

    out_dir = Path(out_dir)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        outputs = []
        with matplotlib.rc_context(PLOT_STYLE):
            for fmt in selected_formats:
                output = out_dir / f"{task}_{layout}.{fmt}"
                figure.savefig(output, format=fmt, dpi=200)
                outputs.append(output)
        return outputs
    finally:
        figure.clear()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(TASK_TITLES), required=True)
    parser.add_argument("--series", nargs=2, action="append", required=True,
                        metavar=("LABEL", "BEST_DIR"), help="Repeat for each local results/.../best directory")
    parser.add_argument("--baseline", action="append", default=[], metavar="NAME",
                        help="Erdos/AC1: human, alphaevolve, ttt-discover; AC1 also thetaevolve. Circle has no bundled baselines")
    parser.add_argument("--layout", choices=("overlay", "panels"), default="overlay")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--formats", default="pdf,png", help="Comma-separated pdf,png (default: both)")
    parser.add_argument("--title", default=None)
    args = parser.parse_args(argv)
    try:
        selected_formats = _formats(args.formats.split(","))
        if len(set(args.baseline)) != len(args.baseline):
            raise VisualizationError("Each baseline may be selected only once")
        available_baselines = BASELINE_NAMES.get(args.task, ())
        for name in args.baseline:
            if name not in available_baselines:
                raise VisualizationError(f"Baseline {name!r} is unavailable for {args.task}; available baselines: {available_baselines}")
        series = [load_best_series(args.task, label, Path(path)) for label, path in args.series]
        series.extend(load_baseline_series(args.task, name) for name in args.baseline)
        for output in render_math_results(args.task, series, args.out_dir, layout=args.layout,
                                          formats=selected_formats, title=args.title):
            print(output)
    except (VisualizationError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
