from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tools.visualization.common import VisualizationError

GEOMETRY_TOLERANCE = 1e-12


@dataclass(frozen=True)
class CirclePackingSolution:
    centers: np.ndarray
    radii: np.ndarray

    @property
    def sum_radii(self) -> float:
        return float(np.sum(self.radii))


def infer_n_circles(best_dir: Path) -> int | None:
    for part in Path(best_dir).parts:
        if part.startswith("n") and part[1:].isdigit():
            return int(part[1:])
    return None


def parse_circle_solution(data: Any, *, expected_n: int | None = None, tol: float = GEOMETRY_TOLERANCE) -> CirclePackingSolution:
    if not isinstance(data, (list, tuple)) or len(data) != 2:
        raise VisualizationError("Circle solution data must be [centers, radii]")

    centers = np.asarray(data[0], dtype=float)
    radii = np.asarray(data[1], dtype=float)
    if centers.ndim != 2 or centers.shape[1] != 2:
        raise VisualizationError(f"Circle centers must have shape (n, 2), got {centers.shape}")
    if radii.ndim != 1:
        raise VisualizationError(f"Circle radii must have shape (n,), got {radii.shape}")
    if len(centers) != len(radii):
        raise VisualizationError(f"Circle centers/radii length mismatch: {len(centers)} vs {len(radii)}")
    if expected_n is not None and len(radii) != expected_n:
        raise VisualizationError(f"Expected {expected_n} circles, got {len(radii)}")
    if not np.all(np.isfinite(centers)):
        raise VisualizationError("Circle centers contain NaN or infinite values")
    if not np.all(np.isfinite(radii)):
        raise VisualizationError("Circle radii contain NaN or infinite values")

    for i, (center, radius) in enumerate(zip(centers, radii)):
        if radius < 0:
            raise VisualizationError(f"Circle {i} has negative radius {radius}")
        x, y = center
        if x - radius < -tol or x + radius > 1 + tol:
            raise VisualizationError(f"Circle {i} x-boundary violation: center=({x}, {y}), radius={radius}")
        if y - radius < -tol or y + radius > 1 + tol:
            raise VisualizationError(f"Circle {i} y-boundary violation: center=({x}, {y}), radius={radius}")

    for i in range(len(radii)):
        for j in range(i + 1, len(radii)):
            dist = math.sqrt(float(np.sum((centers[i] - centers[j]) ** 2)))
            if dist < float(radii[i] + radii[j] - tol):
                raise VisualizationError(f"Circles {i} and {j} overlap: dist={dist}, r1+r2={radii[i] + radii[j]}")

    return CirclePackingSolution(centers=centers, radii=radii)


def plot_circle_packing(
    solution: CirclePackingSolution,
    output_path: Path,
    *,
    raw_score: float | None = None,
    title: str | None = None,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.add_patch(Rectangle((0, 0), 1, 1, fill=False, edgecolor="black", linewidth=1.5))
    for center, radius in zip(solution.centers, solution.radii):
        ax.add_patch(Circle((float(center[0]), float(center[1])), float(radius), alpha=0.45, linewidth=0.8, edgecolor="#1f4e79", facecolor="#8ecae6"))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    display_score = raw_score if raw_score is not None else solution.sum_radii
    ax.set_title(title or f"Circle packing n={len(solution.radii)}, raw score={display_score:.12g}")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path
