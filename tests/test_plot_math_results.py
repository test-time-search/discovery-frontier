from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import matplotlib
import numpy as np
import pytest

from tools.visualization.common import VisualizationError
from tools.visualization.math_result_inputs import MathSeries
from tools.visualization.plot_math_results import (
    PLOT_STYLE, build_figure, format_upper_bound, main, render_math_results,
)


ROOT = Path(__file__).resolve().parents[1]


def _series(label, task, heights, score):
    return MathSeries(label, task, np.asarray(heights, dtype=float), score, "test fixture")


def test_ac1_normalization_orientation_and_recorded_score_are_independent():
    item = _series("TT-named local result", "ac1", [1, 2, 4], 1.50700001)
    original_style = {key: matplotlib.rcParams[key] for key in PLOT_STYLE}
    figure = build_figure("ac1", [item])
    try:
        top, bottom = figure.axes
        np.testing.assert_allclose(top.lines[0].get_ydata(), [0, 1 / 3, 1, 1])
        # Raw self-convolution is [1, 4, 12, 16, 16]; never reversed by label.
        np.testing.assert_allclose(bottom.lines[0].get_ydata(), [0, 3 / 15, 11 / 15, 1, 1, 1])
        assert top.lines[0].get_xdata()[[-1]].item() == 0.25
        assert bottom.lines[0].get_xdata()[[-1]].item() == 0.5
        assert "1.50701" in top.lines[0].get_label()
        assert "3-piece" in top.lines[0].get_label()
        assert "state-of-the-art" not in figure._suptitle.get_text().lower()
        assert item.raw_score == 1.50700001
        np.testing.assert_array_equal(item.sequence, [1, 2, 4])
        assert {key: matplotlib.rcParams[key] for key in PLOT_STYLE} == original_style
    finally:
        figure.clear()


@pytest.mark.parametrize("layout,axis_count", [("overlay", 1), ("panels", 2)])
def test_erdos_preserves_heights_lengths_and_input_order(layout, axis_count):
    series = [_series("DFT", "erdos", [0.1, 0.4, 0.6, 0.9], 0.38090001),
              _series("PUCT", "erdos", [0.25, 0.75], 0.38100001)]
    figure = build_figure("erdos", series, layout=layout, title="My comparison")
    try:
        assert len(figure.axes) == axis_count
        lines = figure.axes[0].lines if layout == "overlay" else [axis.lines[0] for axis in figure.axes]
        np.testing.assert_array_equal(lines[0].get_ydata(), [0.1, 0.4, 0.6, 0.9, 0.9])
        assert [len(line.get_xdata()) for line in lines] == [5, 3]
        assert [line.get_label().split()[0] for line in lines] == ["DFT", "PUCT"]
        assert figure._suptitle.get_text() == "My comparison"
    finally:
        figure.clear()


def test_ac1_panels_have_one_column_per_series():
    figure = build_figure("ac1", [_series("A", "ac1", [1, 2, 3], 1.51),
                                _series("B", "ac1", [2, 4], 1.52)], layout="panels")
    try:
        assert len(figure.axes) == 4
        assert all(len(axis.lines) == 1 for axis in figure.axes)
        assert figure.axes[0].get_title() == "A"
        assert figure.axes[1].get_title() == "B"
    finally:
        figure.clear()


@pytest.mark.parametrize("task,value,expected", [
    ("ac1", 1.50314, "1.50314"), ("ac1", 1.5031400001, "1.50315"),
    ("erdos", 0.3808760001, "0.380877"),
])
def test_upper_bound_rounding(task, value, expected):
    assert format_upper_bound(task, value) == expected


def test_render_formats_and_validation_do_not_write_into_inputs(tmp_path):
    series = [_series("A", "erdos", [0.25, 0.75], 0.5)]
    output = tmp_path / "figures"
    paths = render_math_results("erdos", series, output)
    assert [p.name for p in paths] == ["erdos_overlay.pdf", "erdos_overlay.png"]
    assert paths[0].read_bytes().startswith(b"%PDF-")
    assert paths[1].read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    invalid = tmp_path / "invalid"
    with pytest.raises(VisualizationError, match="Formats"):
        render_math_results("erdos", series, invalid, formats=["svg"])
    with pytest.raises(VisualizationError, match="Duplicate"):
        render_math_results("erdos", series + series, invalid)
    assert not invalid.exists()


def test_cli_rejects_inapplicable_baseline_before_creating_output(tmp_path, capsys):
    rc = main(["--task", "erdos", "--series", "A", str(tmp_path / "missing"),
               "--baseline", "thetaevolve", "--out-dir", str(tmp_path / "out")])
    assert rc == 1
    assert "unavailable for erdos" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_cli_offline_without_upstream_from_temporary_working_directory():
    # The entire workspace/output/cache is removed even if the subprocess fails.
    with tempfile.TemporaryDirectory(prefix="math-plot-offline-") as scratch:
        temp = Path(scratch)
        for task, data in [("erdos", [0.25, 0.75]), ("ac1", [1.0, 2.0, 4.0])]:
            best = temp / task / "best"
            best.mkdir(parents=True)
            (best / "best_state.json").write_text(json.dumps({"construction": data, "raw_score": 0.5 if task == "erdos" else 1.51}))
            (best / "best_program.py").write_text("raise AssertionError('must not execute archived candidate')")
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
try:
    (root / "TTT-discover/LICENSE").read_text()
except FileNotFoundError:
    pass
else:
    raise AssertionError("blocker inactive")
attempts.clear()
args = sys.argv[2:]
sys.argv = ["tools.visualization.plot_math_results", *args]
try:
    runpy.run_module("tools.visualization.plot_math_results", run_name="__main__")
except SystemExit as exc:
    assert exc.code in (None, 0), exc.code
assert not attempts, attempts
print("NO_UPSTREAM_OR_NETWORK_ACCESS")
'''
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=str(temp / "mpl"),
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        for task in ("erdos", "ac1"):
            for layout in ("overlay", "panels"):
                out = temp / "out" / task / layout
                result = subprocess.run([sys.executable, "-c", program, str(ROOT),
                    "--task", task, "--series", "My result", str(temp / task / "best"),
                    "--baseline", "ttt-discover", "--layout", layout, "--out-dir", str(out)],
                    cwd=temp, env=env, text=True, capture_output=True, timeout=60)
                assert result.returncode == 0, result.stdout + result.stderr
                assert "NO_UPSTREAM_OR_NETWORK_ACCESS" in result.stdout
                assert sorted(p.suffix for p in out.iterdir()) == [".pdf", ".png"]
        for task in ("erdos", "ac1"):
            assert sorted(p.name for p in (temp / task / "best").iterdir()) == ["best_program.py", "best_state.json"]
    assert not Path(scratch).exists()
