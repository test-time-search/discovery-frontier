"""Bound ordinary TT runtime copies after their rollout consumers finish."""
from __future__ import annotations

import asyncio
import copy
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace

import pytest

from openevolve.config import DatabaseConfig, EvaluatorConfig
from openevolve.database import Program, ProgramDatabase
from openevolve.evaluator import Evaluator
from openevolve.evolving_gym.gym_recorder import GymRecorder
from openevolve.evolving_gym.single_task_gym import SingleTaskEvolvingGym
from openevolve.modular_utils.resource_containment import ResourceContainmentFatal
from openevolve.phased_verifier import ExternalEvaluationPayload


@pytest.fixture
def runtime_case(tmp_path, monkeypatch):
    monkeypatch.delenv("TT_CPU_POOL_CONFIG_JSON", raising=False)
    temporary = tmp_path / "temporary"
    temporary.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temporary))
    source = tmp_path / "evaluate.py"
    source.write_text("def evaluate(path, temp_dir=None): return {}\n")
    evaluator = Evaluator(
        EvaluatorConfig(
            timeout=30, max_retries=0, cascade_evaluation=False,
            collect_runtime_environments=True, runtime_environment_patterns=["*"],
        ),
        str(source),
        execution_backend_config={"type": "slurm_bwrap", "slurm_bwrap": {
            "python_executable": sys.executable, "runtime_roots": [],
            "step_cpus": 1, "logical_cpus": 2, "memory_mb": 0,
            "cleanup_timeout_seconds": .1,
        }},
    )
    database = ProgramDatabase(DatabaseConfig(
        num_islands=1, migration_enabled=False, disable_population_pruning=True,
        quality_filter_enabled=False,
    ))
    database.configure_tt_objective("minimize")
    gym = object.__new__(SingleTaskEvolvingGym)
    gym.evolving_gym_mode = "tt_discover"
    gym.tt_gpu_phased_verifier = False
    gym._tt_execution = SimpleNamespace(active=False)
    gym._tt_phased_execution_staged = False
    gym.database = database
    gym.evaluator = evaluator
    gym.config = SimpleNamespace(language="python", evaluator=evaluator.config)
    gym._recorder = GymRecorder(gym, str(tmp_path / "records"))
    monkeypatch.setattr(gym._recorder, "plot_performance_curve", lambda: None)
    case = SimpleNamespace(
        gym=gym, evaluator=evaluator, database=database, root=tmp_path,
    )
    yield case
    evaluator.shutdown(wait=True)


def _candidate(case, identifier, raw_score, *, correctness=1.0):
    source = case.root / f"candidate-{identifier}"
    source.mkdir()
    matrix = (identifier.encode() + b"\x00matrix") * 32
    (source / "denoised.npy").write_bytes(matrix)
    (source / "post_train.npy").write_bytes(matrix[::-1])
    (source / "program.py").write_text(f"answer = {raw_score!r}\n")
    case.evaluator._collect_runtime_environment(str(source), identifier)
    pending = Path(case.evaluator.get_pending_runtime_environment(identifier))
    artifact_dir = case.root / "database-artifacts" / identifier
    artifact_dir.mkdir(parents=True)
    (artifact_dir / "metrics.json").write_text(f'{{"raw_score": {raw_score}}}')
    program = Program(
        id=identifier, code=f"answer = {raw_score!r}\n", language="python",
        generation=1, metrics={"raw_score": raw_score, "correctness": correctness},
        artifact_dir=str(artifact_dir),
    )
    case.database.add_temp(program)
    return program, pending, matrix


def _finish_rollout(case, rollout, *, history=False):
    case.database.update_database_from_temp(verbose=False)
    if case.gym.recording_enabled:
        case.gym.record_progress(rollout, save_historical_records=history)
    case.gym.prune_tt_runtime_environments()


def _assert_best_snapshot(case, rollout, program, matrix):
    target = case.root / "records" / "best_program" / f"best_step_{rollout}"
    assert (target / f"best_program_step_{rollout}.py").read_text() == program.code
    assert (target / "runtime_environment" / "denoised.npy").read_bytes() == matrix


def test_repeated_rollouts_keep_best_and_release_replaced_best(runtime_case):
    case = runtime_case
    first, first_runtime, first_matrix = _candidate(case, "first", 2.0)
    loser, loser_runtime, _ = _candidate(case, "loser", 3.0)
    protected = {
        p.id: (p.code, copy.deepcopy(p.metrics), p.artifact_dir,
               (Path(p.artifact_dir) / "metrics.json").read_bytes())
        for p in (first, loser)
    }
    _finish_rollout(case, 0)
    assert case.evaluator.list_pending_runtime_environments() == {first.id: str(first_runtime)}
    assert first_runtime.is_dir() and not loser_runtime.exists()
    _assert_best_snapshot(case, 0, first, first_matrix)

    replacement, replacement_runtime, replacement_matrix = _candidate(case, "replacement", 1.0)
    second_loser, second_runtime, _ = _candidate(case, "second-loser", 4.0)
    _finish_rollout(case, 1)
    assert not first_runtime.exists() and not second_runtime.exists()
    assert case.evaluator.list_pending_runtime_environments() == {replacement.id: str(replacement_runtime)}
    _assert_best_snapshot(case, 1, replacement, replacement_matrix)

    _, final_loser, _ = _candidate(case, "final-loser", 5.0)
    _finish_rollout(case, 2)
    assert not final_loser.exists()
    assert case.evaluator.list_pending_runtime_environments() == {replacement.id: str(replacement_runtime)}
    _assert_best_snapshot(case, 2, replacement, replacement_matrix)
    _assert_best_snapshot(case, 0, first, first_matrix)
    assert len(case.database.programs) == 5
    for identifier, expected in protected.items():
        program = case.database.programs[identifier]
        assert (program.code, program.metrics, program.artifact_dir,
                (Path(program.artifact_dir) / "metrics.json").read_bytes()) == expected


def test_history_is_saved_before_losing_runtime_is_pruned(runtime_case):
    case = runtime_case
    _, _, _ = _candidate(case, "best", 1.0)
    loser, loser_runtime, loser_matrix = _candidate(case, "historical-loser", 2.0)
    _finish_rollout(case, 0, history=True)
    assert not loser_runtime.exists()
    saved = list((case.root / "records" / "historical_records").glob(
        f"*_id{loser.id[:8]}_*/runtime_environment/denoised.npy"
    ))
    assert len(saved) == 1
    assert saved[0].read_bytes() == loser_matrix


def test_recorder_disabled_still_prunes_and_invalid_scores_do_not_become_best(runtime_case):
    case = runtime_case
    case.gym._recorder = None
    _, invalid_runtime, _ = _candidate(case, "invalid", 0.0, correctness=0.0)
    _finish_rollout(case, 0)
    assert case.database.get_best_program() is None
    assert not invalid_runtime.exists()
    assert case.evaluator.list_pending_runtime_environments() == {}


@pytest.mark.parametrize("guard", ["classic", "active", "phased", "unmerged", "missing_execution"])
def test_non_tt_or_unfinished_rollout_does_not_prune(runtime_case, guard):
    case = runtime_case
    _, runtime, _ = _candidate(case, "not-ready", 3.0, correctness=0.0)
    if guard != "unmerged":
        case.database.update_database_from_temp(verbose=False)
    if guard == "classic":
        case.gym.evolving_gym_mode = "classic"
    elif guard == "active":
        case.gym._tt_execution.active = True
    elif guard == "phased":
        case.gym.tt_gpu_phased_verifier = True
    elif guard == "missing_execution":
        del case.gym._tt_execution
    case.gym.prune_tt_runtime_environments()
    assert runtime.exists()


@pytest.mark.parametrize("guard", ["cancelled", "fatal", "evidence", "debug"])
def test_evaluator_preserves_failure_and_debug_directories(runtime_case, guard):
    case = runtime_case
    _, runtime, _ = _candidate(case, "preserved", 3.0)
    if guard == "cancelled":
        case.evaluator._execution_scope.cancel()
    elif guard == "fatal":
        case.evaluator._execution_scope.first_failure = ResourceContainmentFatal("probe", "original error")
    elif guard == "evidence":
        case.evaluator._preserve_runtime_evidence = True
    else:
        case.evaluator.config.preserve_temp_directories = True
    case.evaluator.prune_runtime_environments(set())
    assert runtime.exists()
    assert case.evaluator.get_pending_runtime_environment("preserved") == str(runtime)


def test_prune_does_not_touch_a_running_evaluation(runtime_case):
    case = runtime_case
    _, runtime, _ = _candidate(case, "running", 3.0)
    entered, release = threading.Event(), threading.Event()

    def work():
        entered.set()
        assert release.wait(2)

    async def exercise():
        task = asyncio.create_task(case.evaluator._run_on_executor(work))
        try:
            async def wait_for_start():
                while not entered.is_set():
                    if task.done():
                        await task
                    await asyncio.sleep(.005)

            await asyncio.wait_for(wait_for_start(), timeout=2)
            case.evaluator.prune_runtime_environments(set())
            assert runtime.is_dir()
        finally:
            release.set()
            async def wait_for_completion():
                # As in the CPU supervision tests, keep the restricted local
                # runtime's selector awake while its worker thread finishes.
                while not task.done():
                    await asyncio.sleep(.005)
                await task

            await asyncio.wait_for(wait_for_completion(), timeout=2)

    asyncio.run(exercise())
    case.evaluator.prune_runtime_environments(set())
    assert not runtime.exists()


@pytest.mark.parametrize("consume", [False, True])
def test_ordinary_prune_preserves_external_adoption_ownership(runtime_case, consume):
    case = runtime_case
    source_root = case.root / "external-owner"
    runtime = source_root / "owned-token"
    runtime.mkdir(parents=True)
    (runtime / "kernel.ptx").write_bytes(b"external kernel")
    handle = case.evaluator.adopt_external_evaluation(ExternalEvaluationPayload(
        result_id="external-result", preparation_id="external-preparation",
        child_program_id="external-child", metrics={"correctness": 1.0, "raw_score": 1.0},
        artifacts={}, runtime_environment_path=str(runtime),
        source_runtime_root=str(source_root), ownership_token="owned-token",
    ))
    if consume:
        case.evaluator.consume_external_evaluation(handle)
    _, ordinary, _ = _candidate(case, "ordinary", 3.0)
    case.evaluator.prune_runtime_environments(set())
    assert not ordinary.exists()
    owned = Path(handle.runtime_environment_path)
    assert (owned / "kernel.ptx").read_bytes() == b"external kernel"
    assert case.evaluator.get_pending_runtime_environment("external-child") == str(owned)
    if consume:
        assert case.evaluator.release_external_evaluation(handle) is False
        assert owned.is_dir()
    else:
        assert case.evaluator.release_external_evaluation(handle) is True
        assert not owned.exists()
