"""Preserve the last trusted preparation stage without interpreting stderr."""

import json
import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "openevolve_adapted"))
from openevolve.modular_utils import slurm_bwrap_runner as runner


def test_last_flushed_preparation_stage_is_available_after_process_exit(tmp_path):
    progress = {"stage": "split", "completed_seconds": {"imports": 12.5, "load": 9.2}, "elapsed_seconds": 21.7}
    runner.write_json(tmp_path / "preparation_progress.json", progress)
    assert runner.preparation_progress({"name": "prepare", "working_directory": str(tmp_path)}) == progress
    # A model-created file cannot claim to be trusted preparation telemetry.
    assert runner.preparation_progress({"name": "candidate", "working_directory": str(tmp_path)}) is None


@pytest.mark.parametrize("kind", ["missing", "symlink", "fifo", "oversized", "malformed", "list"])
def test_missing_or_invalid_progress_never_masks_the_execution_failure(tmp_path, kind):
    path = tmp_path / "preparation_progress.json"
    if kind == "symlink":
        path.symlink_to("/etc/passwd")
    elif kind == "fifo":
        os.mkfifo(path)
    elif kind == "oversized":
        path.write_bytes(b" " * 16385)
    elif kind == "malformed":
        path.write_text("{")
    elif kind == "list":
        path.write_text("[]")
    result = runner.preparation_progress({"name": "prepare", "working_directory": str(tmp_path)})
    if kind == "missing":
        assert result is None
    else:
        assert "read_error" in result
