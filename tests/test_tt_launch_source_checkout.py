"""A source checkout must validate its own CPU backend on the public CLI."""

import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def test_cpu_dry_run_uses_checkout_even_with_another_openevolve_on_pythonpath(tmp_path):
    other = tmp_path / "openevolve"
    other.mkdir()
    (other / "__init__.py").write_text('raise AssertionError("used unrelated OpenEvolve")\n')
    command = [
        sys.executable, "-B", "-m", "tools.tt_launch", "dry-run",
        "--config", "configs/erdos_min_overlap/qwen3_8b/erdos.yaml",
        "--method", "configs/methods/dft.yaml", "--purpose", "full", "--replicate", "repA",
    ]
    result = subprocess.run(
        command, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(tmp_path)},
        capture_output=True, text=True, check=True,
    )
    payload = json.loads(result.stdout)["payload"]
    assert payload["repo_root_realpath"] == str(ROOT)
    assert payload["task"]["task"] == "erdos_min_overlap"
