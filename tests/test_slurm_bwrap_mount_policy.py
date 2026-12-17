"""Mount-policy regressions without invoking Slurm or Bubblewrap."""
from pathlib import Path
import sys

import pytest

from openevolve.modular_utils import slurm_bwrap_runner as runner


SENSITIVE_NAMES = (".ssh", ".aws", ".git", "checkpoint_files", "resume")


@pytest.fixture
def pipeline(tmp_path):
    phases = []
    for name in ("prepare", "candidate", "score"):
        work = tmp_path / name
        work.mkdir()
        phases.append({"name": name, "working_directory": str(work),
                       "program_path": str(work / "program.py"), "readonly_paths": []})
    control = tmp_path / "control"
    control.mkdir()
    request = {"cfg": {"runtime_roots": [], "readonly_paths": [],
                       "python_executable": sys.executable, "env_vars": {}},
               "phases": phases, "verified_memory_max_bytes": 123456}
    return request, phases[-1], control


def assert_ro_bind(command, source, destination):
    assert any(command[i:i + 3] == ["--ro-bind", str(source), str(destination)]
               for i in range(len(command) - 2))


@pytest.mark.parametrize("phase_index", (0, 1), ids=("prepare", "candidate"))
@pytest.mark.parametrize("name", SENSITIVE_NAMES)
def test_private_phase_data_allows_candidate_chosen_directory_names(pipeline, phase_index, name):
    request, score, control = pipeline
    data = Path(request["phases"][phase_index]["working_directory"])
    (data / name).mkdir()
    score["readonly_paths"] = [str(data)]

    command = runner.bwrap_command(request, score, control, 9)

    assert_ro_bind(command, data, data)


def test_private_data_alias_does_not_probe_symlinked_entries(pipeline, tmp_path, monkeypatch):
    request, score, control = pipeline
    data = Path(request["phases"][1]["working_directory"])
    (data / ".git").symlink_to(tmp_path / "absent-host-state", target_is_directory=True)
    alias = tmp_path / "candidate-alias"
    alias.symlink_to(data, target_is_directory=True)
    score["readonly_paths"] = [str(alias)]
    original_stat = Path.stat

    def reject_marker_stat(path, *args, **kwargs):
        if path.name in SENSITIVE_NAMES:
            pytest.fail("private data entries must not be inspected for host state")
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", reject_marker_stat)
    command = runner.bwrap_command(request, score, control, 9)

    assert_ro_bind(command, data, alias)


@pytest.mark.parametrize("root_kind", ("runtime_roots", "readonly_paths"))
@pytest.mark.parametrize("name", SENSITIVE_NAMES)
def test_configured_roots_still_reject_sensitive_trees(pipeline, tmp_path, root_kind, name):
    request, score, control = pipeline
    root = tmp_path / "configured-root"
    root.mkdir()
    (root / name).mkdir()
    request["cfg"][root_kind] = [str(root)]
    score["readonly_paths"] = [str(root)] if root_kind == "readonly_paths" else []

    with pytest.raises(RuntimeError, match="control/credential/checkpoint tree"):
        runner.bwrap_command(request, score, control, 9)


@pytest.mark.parametrize("root_kind", ("runtime_roots", "readonly_paths"))
def test_phase_alias_cannot_exempt_configured_root(pipeline, tmp_path, root_kind):
    request, score, control = pipeline
    data = Path(request["phases"][1]["working_directory"])
    (data / ".git").mkdir()
    alias = tmp_path / "configured-alias"
    alias.symlink_to(data, target_is_directory=True)
    request["cfg"][root_kind] = [str(alias)]
    score["readonly_paths"] = [str(data)]

    with pytest.raises(RuntimeError, match="control/credential/checkpoint tree"):
        runner.bwrap_command(request, score, control, 9)


def test_static_sensitive_symlink_is_rejected_without_following_target(pipeline, tmp_path):
    request, score, control = pipeline
    root = tmp_path / "static-input"
    root.mkdir()
    (root / ".ssh").symlink_to(tmp_path / "absent-secret", target_is_directory=True)
    request["cfg"]["readonly_paths"] = score["readonly_paths"] = [str(root)]

    with pytest.raises(RuntimeError, match="control/credential/checkpoint tree"):
        runner.bwrap_command(request, score, control, 9)


@pytest.mark.parametrize("target", ("broad", "control", "ancestor", "current-work"))
def test_private_phase_identity_does_not_bypass_boundary_checks(pipeline, tmp_path, target):
    request, score, control = pipeline
    root = {"broad": Path("/tmp"), "control": control, "ancestor": tmp_path,
            "current-work": Path(score["working_directory"])}[target]
    alias = tmp_path / "boundary-alias"
    alias.symlink_to(root, target_is_directory=True)
    request["phases"][0]["working_directory"] = str(alias)
    score["readonly_paths"] = [str(alias)]

    with pytest.raises(RuntimeError, match="unsafe broad readonly mount"):
        runner.bwrap_command(request, score, control, 9)
