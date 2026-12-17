from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def test_repo_tools_coexists_with_dependency_regular_package(tmp_path: Path):
    dependency_root = tmp_path / "dependency"
    dependency_tools = dependency_root / "tools"
    dependency_tools.mkdir(parents=True)
    (dependency_tools / "__init__.py").write_text(
        'ORIGIN = "dependency"\n',
        encoding="utf-8",
    )
    dependency_checkpoint = dependency_tools / "checkpoint"
    dependency_checkpoint.mkdir()
    (dependency_checkpoint / "utils.py").write_text(
        'ORIGIN = "dependency-nested-submodule"\n',
        encoding="utf-8",
    )

    command = """
import importlib
from pathlib import Path

tools = importlib.import_module("tools")
launcher = importlib.import_module("tools.tt_launch")
provider = importlib.import_module("tools.qwen38_27b_bridge")
dependency = importlib.import_module("tools.checkpoint.utils")

root = Path(__import__("sys").argv[1]).resolve()
assert Path(tools.__file__).resolve() == root / "tools" / "__init__.py"
assert Path(launcher.__file__).resolve() == root / "tools" / "tt_launch" / "__init__.py"
assert Path(provider.__file__).resolve() == root / "tools" / "qwen38_27b_bridge.py"
assert dependency.ORIGIN == "dependency-nested-submodule"
"""
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        (str(ROOT), str(dependency_root))
    )
    subprocess.run(
        [sys.executable, "-c", command, str(ROOT)],
        check=True,
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
    )
