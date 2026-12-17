"""Real saver calls distinguish trusted output aliases from artifact links."""

import json
import logging
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "openevolve_adapted"))

from openevolve.controller import OpenEvolve
from openevolve.evolving_gym.gym_recorder import GymRecorder


def _save_case(tmp_path, saver):
    source = tmp_path / "pending-runtime"
    source.mkdir()
    search_info = b'{"current_solution": {"data": [1, 1]}}\n'
    nested_data = b"raw artifact\x00\xff\n"
    (source / "search_info.json").write_bytes(search_info)
    (source / "nested").mkdir()
    (source / "nested/data.bin").write_bytes(nested_data)

    outside = tmp_path / "outside-runtime"
    outside.mkdir()
    (outside / "canary.txt").write_bytes(b"keep outside content")
    (source / "file-link").symlink_to(outside / "canary.txt")
    (source / "nested/directory-link").symlink_to(outside, target_is_directory=True)

    actual_output = tmp_path / "actual-output"
    actual_output.mkdir()
    output_alias = tmp_path / "output-alias"
    output_alias.symlink_to(actual_output, target_is_directory=True)
    program = SimpleNamespace(
        id="save-path-program", code="print('saved program')\n", language="python",
        generation=3, iteration_found=7,
        metrics={"raw_score": 2.0, "combined_score": 0.5, "correctness": 1.0},
    )
    pending = {program.id: str(source)}
    evaluator = SimpleNamespace(
        _pending_runtime_environments=pending,
        list_pending_runtime_environments=lambda: dict(pending),
    )
    if saver == "gym":
        database = SimpleNamespace(get_best_program=lambda: program, tt_objective_mode=None)
        adapter = SimpleNamespace(evaluator=evaluator, database=database)
        recorder = GymRecorder(adapter, output_dir=str(output_alias))
        target = actual_output / "best_program/best_step_11"

        def save():
            recorder._save_best_program_adapted(adapter, training_step=11)
    else:
        controller = object.__new__(OpenEvolve)
        controller.evaluator = evaluator
        target = actual_output / "checkpoint"

        def save():
            controller._save_runtime_environment(str(output_alias / "checkpoint"), program.id)

    return SimpleNamespace(
        save=save, target=target, outside=outside, output_alias=output_alias,
        program=program, search_info=search_info, nested_data=nested_data,
    )


@pytest.mark.parametrize("saver", ["gym", "controller"])
def test_trusted_output_alias_saves_regular_runtime_files(tmp_path, caplog, saver):
    case = _save_case(tmp_path, saver)
    with caplog.at_level(logging.INFO):
        case.save()
    runtime = case.target / "runtime_environment"
    assert (runtime / "search_info.json").read_bytes() == case.search_info
    assert (runtime / "nested/data.bin").read_bytes() == case.nested_data
    assert not os.path.lexists(runtime / "file-link")
    assert not os.path.lexists(runtime / "nested/directory-link")
    assert case.output_alias.is_symlink()
    assert (case.outside / "canary.txt").read_bytes() == b"keep outside content"
    assert any("Saved runtime environment" in record.getMessage() for record in caplog.records)
    assert not any("Failed to save runtime environment" in record.getMessage() for record in caplog.records)
    if saver == "gym":
        assert (case.target / "best_program_step_11.py").read_bytes() == case.program.code.encode()
        metadata = json.loads((case.target / "best_metadata_step_11.json").read_bytes())
        assert metadata["id"] == case.program.id
        assert metadata["metrics"] == case.program.metrics
        assert metadata["training_step"] == 11


@pytest.mark.parametrize("saver,blocked_directory", [
    ("gym", "."), ("controller", "."), ("gym", "nested"),
])
def test_runtime_destination_link_is_refused_and_logged_as_failure(tmp_path, caplog, saver, blocked_directory):
    case = _save_case(tmp_path, saver)
    case.target.mkdir(parents=True)
    runtime = case.target / "runtime_environment"
    if blocked_directory != ".":
        runtime.mkdir()
    blocked = runtime / blocked_directory
    blocked.symlink_to(case.outside, target_is_directory=True)
    with caplog.at_level(logging.INFO):
        case.save()
    assert blocked.is_symlink()
    assert (case.outside / "canary.txt").read_bytes() == b"keep outside content"
    assert sorted(path.name for path in case.outside.iterdir()) == ["canary.txt"]
    assert any(
        record.levelno >= logging.WARNING and "Failed to save runtime environment" in record.getMessage()
        for record in caplog.records
    )
    assert not any("Saved runtime environment" in record.getMessage() for record in caplog.records)
