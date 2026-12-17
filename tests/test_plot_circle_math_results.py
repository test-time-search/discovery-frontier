from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import matplotlib
from matplotlib.colors import to_rgba
from matplotlib.patches import Circle, Rectangle
import numpy as np
import pytest

from tools.visualization.common import VisualizationError
from tools.visualization.math_result_inputs import CircleSeries, MathSeries
from tools.visualization.plot_circle_packing import CirclePackingSolution
from tools.visualization.plot_math_results import (
    COLORS, PLOT_STYLE, build_figure, main, render_math_results,
)


ROOT = Path(__file__).resolve().parents[1]


def _series(label, centers, radii, score):
    solution = CirclePackingSolution(np.asarray(centers, dtype=float), np.asarray(radii, dtype=float))
    return CircleSeries(label, "circle", solution, score, "test fixture")


def _comparison():
    # Each packing is valid; the two packings overlap when displayed together.
    return [
        _series("First", [[0.22, 0.2], [0.78, 0.75]], [0.12, 0.18], 4.1234567890123),
        _series("Second", [[0.2, 0.25], [0.5, 0.5], [0.8, 0.75]], [0.1, 0.1, 0.1], 5.2345678901234),
    ]


@pytest.mark.parametrize("layout", ["overlay", "panels"])
def test_circle_geometry_counts_order_and_archived_score_are_preserved(layout):
    series = _comparison()
    original = [(item.solution.centers.copy(), item.solution.radii.copy()) for item in series]
    original_style = {key: matplotlib.rcParams[key] for key in PLOT_STYLE}
    figure = build_figure("circle", series, layout=layout, title="Packing comparison")
    try:
        assert len(figure.axes) == (1 if layout == "overlay" else 2)
        assert figure._suptitle.get_text() == "Packing comparison"
        if layout == "overlay":
            patches = [patch for patch in figure.axes[0].patches if isinstance(patch, Circle)]
            patch_groups = [patches[:2], patches[2:]]
            labels = [text.get_text() for text in figure.axes[0].get_legend().get_texts()]
        else:
            patch_groups = [[patch for patch in axis.patches if isinstance(patch, Circle)] for axis in figure.axes]
            labels = [axis.get_legend().get_texts()[0].get_text() for axis in figure.axes]
            assert [axis.get_title() for axis in figure.axes] == ["First", "Second"]
        assert [len(group) for group in patch_groups] == [2, 3]
        assert len(labels) == 2
        for index, (item, patches, label) in enumerate(zip(series, patch_groups, labels)):
            np.testing.assert_array_equal([patch.center for patch in patches], item.solution.centers)
            np.testing.assert_array_equal([patch.radius for patch in patches], item.solution.radii)
            np.testing.assert_array_equal(item.solution.centers, original[index][0])
            np.testing.assert_array_equal(item.solution.radii, original[index][1])
            assert label.startswith(item.label)
            count = len(item.solution.radii)
            assert re.search(rf"(?:n\s*=\s*{count}\b|\b{count}[ -]circles?\b)", label)
            assert format(item.raw_score, ".12g") in label
            assert "\\leq" not in label and "≤" not in label
            assert "upper" not in label.lower()
            assert item.raw_score != pytest.approx(item.solution.sum_radii)
            for patch in patches:
                np.testing.assert_allclose(patch.get_edgecolor()[:3], to_rgba(COLORS[index])[:3])
        for axis in figure.axes:
            assert axis.get_aspect() == 1.0
            square = [patch for patch in axis.patches if isinstance(patch, Rectangle)]
            assert len(square) == 1
            assert square[0].get_xy() == (0, 0)
            assert (square[0].get_width(), square[0].get_height()) == (1, 1)
            assert axis.get_xlim()[0] <= 0 and axis.get_xlim()[1] >= 1
            assert axis.get_ylim()[0] <= 0 and axis.get_ylim()[1] >= 1
        assert {key: matplotlib.rcParams[key] for key in PLOT_STYLE} == original_style
    finally:
        figure.clear()


@pytest.mark.parametrize("layout", ["overlay", "panels"])
def test_circle_outputs_have_expected_names_and_formats(layout):
    with tempfile.TemporaryDirectory(prefix="circle-math-formats-") as scratch:
        output = Path(scratch) / "figures"
        paths = render_math_results("circle", _comparison(), output, layout=layout)
        assert [path.name for path in paths] == [f"circle_{layout}.pdf", f"circle_{layout}.png"]
        assert paths[0].read_bytes().startswith(b"%PDF-")
        assert paths[1].read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert set(output.iterdir()) == set(paths)
    assert not Path(scratch).exists()


def test_circle_rejects_mixed_tasks_and_duplicate_labels_before_creating_output():
    with tempfile.TemporaryDirectory(prefix="circle-math-invalid-") as scratch:
        output = Path(scratch) / "figures"
        with pytest.raises(VisualizationError, match="Duplicate"):
            render_math_results("circle", [_comparison()[0]] * 2, output)
        with pytest.raises(VisualizationError, match="task|Circle|circle"):
            render_math_results("circle", [MathSeries("Wrong", "ac1", np.asarray([1, 2]), 1.51, "fixture")], output)
        assert not output.exists()
    assert not Path(scratch).exists()


def test_circle_cli_rejects_baselines_before_reading_inputs(capsys):
    with tempfile.TemporaryDirectory(prefix="circle-math-baseline-") as scratch:
        output = Path(scratch) / "figures"
        rc = main(["--task", "circle", "--series", "Packing", str(Path(scratch) / "missing"),
                   "--baseline", "human", "--out-dir", str(output)])
        assert rc == 1
        error = capsys.readouterr().err.lower()
        assert "baseline" in error and "circle" in error
        assert not output.exists()
    assert not Path(scratch).exists()


def test_circle_cli_offline_from_other_directory_without_candidate_execution():
    with tempfile.TemporaryDirectory(prefix="circle-math-offline-") as scratch:
        temp = Path(scratch)
        best_dirs = []
        for index, item in enumerate(_comparison()):
            best = temp / f"run{index}" / "best"
            best.mkdir(parents=True)
            data = [item.solution.centers.tolist(), item.solution.radii.tolist()]
            if index == 0:
                name = "best_state.json"
                payload = {"construction": data, "raw_score": item.raw_score, "task_id": "circle_packing"}
            else:
                name = "best_solution.json"
                payload = {"schema_version": "tt_best_solution_v1", "current_solution": {"data": data},
                           "raw_score": item.raw_score, "task_id": "circle_packing"}
            (best / name).write_text(json.dumps(payload), encoding="utf-8")
            (best / "best_program.py").write_text("raise AssertionError('archived candidate was executed')", encoding="utf-8")
            best_dirs.append(best)
        snapshots = [{path.name: path.read_bytes() for path in best.iterdir()} for best in best_dirs]
        program = r'''
import errno, importlib.abc, os, pathlib, runpy, sys
root = pathlib.Path(sys.argv[1])
sys.path.insert(0, str(root))
forbidden = str(root / "TTT-discover")
attempts = []
def check(value):
    if isinstance(value, (str, bytes, os.PathLike)):
        path = os.path.abspath(os.fsdecode(value))
        if path == forbidden or path.startswith(forbidden + os.sep):
            attempts.append(path)
            raise FileNotFoundError(errno.ENOENT, "upstream disabled", path)
def audit(event, args):
    if event in ("open", "os.listdir", "os.scandir") and args:
        check(args[0])
    if event == "socket.connect":
        attempts.append("network")
        raise PermissionError("network disabled")
sys.addaudithook(audit)
for name in ("stat", "lstat", "access", "readlink"):
    original = getattr(os, name)
    def guarded(path, *args, _original=original, **kwargs):
        check(path)
        return _original(path, *args, **kwargs)
    setattr(os, name, guarded)
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "ttt_discover" or fullname.startswith("ttt_discover."):
            attempts.append(fullname)
            raise ModuleNotFoundError("upstream package disabled", name=fullname)
sys.meta_path.insert(0, Block())
sys.argv = ["tools.visualization.plot_math_results", *sys.argv[2:]]
try:
    runpy.run_module("tools.visualization.plot_math_results", run_name="__main__")
except SystemExit as exc:
    assert exc.code in (None, 0), exc.code
assert not attempts, attempts
print("NO_UPSTREAM_OR_NETWORK_ACCESS")
'''
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=str(temp / "mpl"),
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        for layout in ("overlay", "panels"):
            output = temp / "figures" / layout
            result = subprocess.run([sys.executable, "-c", program, str(ROOT),
                "--task", "circle", "--series", "First", str(best_dirs[0]),
                "--series", "Second", str(best_dirs[1]), "--layout", layout, "--out-dir", str(output)],
                cwd=temp, env=env, text=True, capture_output=True, timeout=60)
            assert result.returncode == 0, result.stdout + result.stderr
            assert "NO_UPSTREAM_OR_NETWORK_ACCESS" in result.stdout
            assert sorted(path.name for path in output.iterdir()) == [f"circle_{layout}.pdf", f"circle_{layout}.png"]
        assert [{path.name: path.read_bytes() for path in best.iterdir()} for best in best_dirs] == snapshots
    assert not Path(scratch).exists()
