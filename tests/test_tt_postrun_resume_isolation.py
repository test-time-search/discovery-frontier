"""Publication-only regression cases; not executed during static resume review."""

import ast
import errno
import json
from pathlib import Path

import pytest

from slime.utils.tt_checkpoint import CheckpointError, exclusive_run
from slime.utils.tt_checkpoint_outputs import capture_postrun_publication, write_postrun_result
from slime.utils import tt_checkpoint_outputs


def _marker(run, invocation):
    path = run / "resume/active_invocation.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"invocation_id": invocation}), encoding="utf-8")


@pytest.mark.parametrize("invocation", [None, "resumed-current"])
def test_same_invocation_can_publish_without_holding_lock_during_evaluation(tmp_path, invocation):
    run = tmp_path / "run"
    output = run / "records/postrun/result.json"
    if invocation is not None:
        _marker(run, invocation)
    publication = capture_postrun_publication(output)
    # The expensive evaluation runs after this capture returns. No run lock
    # may remain held for that interval.
    with exclusive_run(run):
        pass
    write_postrun_result(output, '{"result": "current"}', publication)
    assert json.loads(output.read_text()) == {"result": "current"}


@pytest.mark.parametrize("invocation", [None, "resumed-old"])
def test_publication_rejects_takeover_even_before_any_output_was_moved(tmp_path, invocation):
    run = tmp_path / "run"
    output = run / "records/postrun/result.json"
    output.parent.mkdir(parents=True)
    output.write_text("existing result", encoding="utf-8")
    if invocation is not None:
        _marker(run, invocation)
    publication = capture_postrun_publication(output)
    # Also covers a takeover interrupted immediately after its durable marker:
    # no registry, checkpoint, model or output moves are simulated here.
    _marker(run, "resumed-new")
    with pytest.raises(CheckpointError, match="invocation changed"):
        write_postrun_result(output, "stale result", publication)
    assert output.read_text() == "existing result"


@pytest.mark.parametrize("resumed", [False, True])
def test_automatic_postrun_is_bound_to_its_submitted_invocation(tmp_path, resumed):
    run = tmp_path / "run"
    output = run / "records/postrun/result.json"
    payload = {"paths": {"run_dir": str(run)}, "launch_run_id": "submitted"}
    if resumed:
        payload["resume"] = {"rollout_id": 0}
        _marker(run, "submitted")
    payload_path = tmp_path / "payload.json"
    payload_path.write_text(json.dumps(payload), encoding="utf-8")
    assert capture_postrun_publication(output, payload_path) == (run, "submitted" if resumed else None)
    _marker(run, "superseding")
    with pytest.raises(CheckpointError, match="superseded"):
        capture_postrun_publication(output, payload_path)


def test_active_writer_excludes_capture_and_publication(tmp_path):
    run = tmp_path / "run"
    output = run / "records/postrun/result.json"
    publication = capture_postrun_publication(output)
    with exclusive_run(run):
        with pytest.raises(CheckpointError, match="another job is writing"):
            capture_postrun_publication(output)
        with pytest.raises(CheckpointError, match="another job is writing"):
            write_postrun_result(output, "stale", publication)
    assert not output.exists()


def test_standalone_result_keeps_existing_publication_behavior(tmp_path):
    output = tmp_path / "evidence/standalone.json"
    publication = capture_postrun_publication(output)
    assert publication is None
    write_postrun_result(output, "{}", publication)
    assert output.read_text() == "{}\n"


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("failure_at", ["fsync", "replace"])
def test_failed_publication_preserves_previous_result(tmp_path, monkeypatch, existing, failure_at):
    run = tmp_path / "run"
    output = run / "records/postrun/result.json"
    output.parent.mkdir(parents=True)
    if existing:
        output.write_text('{"result": "previous"}\n', encoding="utf-8")
    publication = capture_postrun_publication(output)

    def fail(*args, **kwargs):
        raise OSError(errno.ENOSPC, "publication failed")

    monkeypatch.setattr(tt_checkpoint_outputs.os, failure_at, fail)
    with pytest.raises(OSError, match="publication failed"):
        write_postrun_result(output, '{"result": "replacement"}', publication)
    if existing:
        assert output.read_text() == '{"result": "previous"}\n'
    else:
        assert not output.exists()
    assert not list(output.parent.glob(".result.json.*.tmp"))


def test_replacement_is_complete_before_previous_result_is_replaced(tmp_path, monkeypatch):
    run = tmp_path / "run"
    output = run / "records/postrun/result.json"
    output.parent.mkdir(parents=True)
    output.write_text("previous\n", encoding="utf-8")
    publication = capture_postrun_publication(output)
    rendered = '{\n  "result": "新结果"\n}'
    replace = tt_checkpoint_outputs.os.replace

    def observe_replace(source, destination):
        assert Path(source).parent == output.parent
        assert Path(destination) == output
        assert output.read_text() == "previous\n"
        assert Path(source).read_text(encoding="utf-8") == rendered + "\n"
        replace(source, destination)

    monkeypatch.setattr(tt_checkpoint_outputs.os, "replace", observe_replace)
    write_postrun_result(output, rendered, publication)
    assert output.read_text(encoding="utf-8") == rendered + "\n"
    assert not list(output.parent.glob(".result.json.*.tmp"))


def test_takeover_marker_precedes_rollback_output_mutations_in_source():
    source = Path(__file__).resolve().parents[1] / "slime/utils/tt_checkpoint_outputs.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    rollback = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "rollback_resume_outputs")
    marker_write = next(node for node in rollback.body if isinstance(node, ast.Expr)
                        and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
                        and node.value.func.id == "atomic_json")
    validate = next(node for node in ast.walk(rollback) if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name) and node.func.id == "_checkpoint_evidence")
    quarantines = [node for node in ast.walk(rollback) if isinstance(node, ast.Call)
                   and isinstance(node.func, ast.Name) and node.func.id == "quarantine"]
    assert validate.lineno < marker_write.lineno < min(node.lineno for node in quarantines)


def test_checkpoint_markers_are_withdrawn_before_referenced_files_in_source():
    root = Path(__file__).resolve().parents[1]
    tree = ast.parse((root / "slime/utils/tt_checkpoint_outputs.py").read_text())
    rollback = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "rollback_resume_outputs")
    withdrawal = next(node for node in rollback.body if isinstance(node, ast.For)
                      and any(isinstance(item, ast.Constant) and item.value == "resume/checkpoints/rollout_*"
                              for item in ast.walk(node.iter)))
    assert any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
               and node.func.id == "quarantine" for node in ast.walk(withdrawal))
    other_moves = [node for node in ast.walk(rollback) if isinstance(node, ast.Call)
                   and isinstance(node.func, ast.Name) and node.func.id == "quarantine"
                   and node.lineno > withdrawal.end_lineno]
    assert other_moves
    assert withdrawal.end_lineno < min(node.lineno for node in other_moves)
    prepare_source = (root / "slime/utils/tt_checkpoint.py").read_text()
    assert '("resume/checkpoints/rollout_*",' not in prepare_source


def test_best_root_selection_follows_invocation_capture_in_source():
    root = Path(__file__).resolve().parents[1]
    tree = ast.parse((root / "openevolve_adapted/examples/denoising/postrun_benchmarks.py").read_text())
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    calls = {node.func.id: node.lineno for node in ast.walk(main)
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    assert (calls["capture_postrun_publication"] < calls["select_best_program"]
            < calls["run_postrun_benchmarks"] < calls["write_postrun_result"])
    wrapper = (root / "hpc_bash/submit_denoising_openproblems_benchmark.slurm").read_text()
    assert 'PROGRAM_ARGS=(--best-root "${BEST_ROOT}"' in wrapper
    assert '"${PROGRAM_ARGS[@]}"' in wrapper
    assert "best_root.glob" not in wrapper
