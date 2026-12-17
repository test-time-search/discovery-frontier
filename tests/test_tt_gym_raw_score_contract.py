"""Integration boundaries separating TT objectives from generic fitness."""

import json
from types import SimpleNamespace

import pytest

from openevolve.config import DatabaseConfig
from openevolve.database import Program, ProgramDatabase
from openevolve.evolving_gym.single_task_gym import SingleTaskEvolvingGym
from openevolve.evolving_gym.gym_recorder import GymRecorder
from openevolve.utils.plot_utils import scan_best_metadata_files
from slime.rollout.rm_hub.evolving_gym_rm import _process_reward


def gym_for_metrics(mode="tt_discover"):
    gym = object.__new__(SingleTaskEvolvingGym)
    gym.evolving_gym_mode = mode
    gym._active_tt_discover_family = lambda: None
    return gym


@pytest.mark.parametrize("reward_mode", ["original_reward", "rl_normalized_reward", "improve_reward"])
def test_tt_rejects_other_reward_modes_before_loading_resources(reward_mode):
    with pytest.raises(ValueError, match="requires reward_process_type='task_reward'"):
        SingleTaskEvolvingGym(
            initial_program_path="does-not-exist.py", evaluation_file="does-not-exist.py",
            evolving_gym_mode="tt_discover", reward_process_type=reward_mode,
        )


@pytest.mark.parametrize("raw", [None, float("nan"), float("inf"), True])
def test_tt_never_uses_combined_or_objective_fallback(raw):
    gym = gym_for_metrics()
    metrics = {"raw_score": raw, "combined_score": 1000, "objective_value": 2000}
    assert gym._extract_tt_child_raw_score(metrics) is None
    with pytest.raises(ValueError, match="finite explicit raw_score"):
        gym._extract_raw_score(metrics)


@pytest.mark.parametrize("direction,expected", [("minimize", "a"), ("maximize", "b")])
def test_finalizer_to_database_and_training_have_independent_scores(direction, expected):
    gym = gym_for_metrics()
    db = ProgramDatabase(DatabaseConfig(num_islands=1))
    db.configure_tt_objective(direction)
    for name, raw, reward, combined in [("a", 3500, 0.4, 1e20), ("b", 4000, 0.3, -1e20)]:
        original = {"correctness": 1.0, "raw_score": raw, "reward": reward,
                    "combined_score": combined, "rl_normalized_reward": -999}
        metrics = gym._finalize_tt_child_metrics(original)
        assert "combined_score" not in metrics
        assert original["combined_score"] == combined  # Never rewrite source facts.
        assert _process_reward(metrics, None, "task_reward", -1) == reward
        db.add(Program(id=name, code="pass", metrics=metrics))

    failure = gym._finalize_tt_child_metrics({"combined_score": -0.4, "program_exit_code": 1})
    assert failure["raw_score"] is None
    assert failure["program_exit_code"] == 1
    assert _process_reward(failure, None, "task_reward", -1) == 0
    db.add(Program(id="failed", code="", metrics=failure))
    assert db.get_best_program().id == expected


def test_classic_metric_contract_is_unchanged():
    gym = gym_for_metrics("classic")
    metrics = {"combined_score": -0.4, "validity": 0}
    assert gym._finalize_tt_child_metrics(metrics) == metrics
    assert gym._extract_raw_score(metrics) == -0.4


@pytest.mark.parametrize("correctness", [True, False])
def test_boolean_correctness_remains_a_valid_gate(correctness):
    metrics = gym_for_metrics()._finalize_tt_child_metrics({
        "correctness": correctness, "raw_score": 0.3, "reward": 2.0,
    })
    assert metrics["correctness"] == float(correctness)
    assert metrics["raw_score"] == (0.3 if correctness else None)
    assert metrics["reward"] == (2.0 if correctness else 0.0)


def test_old_reference_flags_are_not_ranked_as_measured_results():
    gym = gym_for_metrics()
    db = ProgramDatabase(DatabaseConfig(num_islands=1))
    seed = Program(id="seed", code="seed", metrics={"correctness": 1, "raw_score": 0.1,
                   "combined_score": -0.1}, metadata={"tt_discover_denoising_initial": True})
    child = Program(id="child", code="child", metrics={"correctness": 1, "raw_score": 0.3,
                    "combined_score": 1 / 0.3})
    db.programs = {p.id: p for p in (seed, child)}
    db.configure_tt_objective("minimize")
    gym.database = db
    gym._tt_sampler = SimpleNamespace(iter_states=lambda: [
        SimpleNamespace(id="state", program_id="seed", parent_state_id=None)
    ])
    gym._validate_tt_sampler_ledger_linkage()
    assert seed.metadata["tt_bootstrap"] is True
    assert "combined_score" not in seed.metrics
    assert "combined_score" not in child.metrics
    assert db.get_best_program().id == "child"


def test_tt_existing_progress_curve_reads_raw_without_generic_fallback(tmp_path, monkeypatch):
    db = ProgramDatabase(DatabaseConfig(num_islands=1))
    db.configure_tt_objective("minimize")
    recorder = GymRecorder(SimpleNamespace(database=db), str(tmp_path))
    db.add(Program(id="a", code="pass", metrics={"correctness": 1, "raw_score": 4000}))
    recorder._save_best_program_adapted(SimpleNamespace(database=db), 0, False)
    db.add(Program(id="b", code="pass", metrics={"correctness": 1, "raw_score": 3500}))
    recorder._save_best_program_adapted(SimpleNamespace(database=db), 1, False)
    points = scan_best_metadata_files(str(tmp_path), save_cache=False, score_metric="raw_score")
    assert points == [(0, 4000), (1, 3500)]
    captured = []
    monkeypatch.setattr("openevolve.evolving_gym.gym_recorder.plot_single_run_curve",
                        lambda *args, **kwargs: captured.append((args, kwargs)))
    recorder.plot_performance_curve()
    assert captured[0][0][0] == points
    assert captured[0][1]["ylabel"] == "Best raw score (minimize)"
    assert captured[0][1]["annotate_peak"] is False
    cache = json.loads((tmp_path / "visualizations/performance_data.json").read_text())
    assert cache["data_points"] == [[0, 4000], [1, 3500]]


def test_generic_progress_scanner_keeps_combined_score(tmp_path):
    export = tmp_path / "best_program"
    export.mkdir()
    (export / "best_metadata_step_0.json").write_text(json.dumps({
        "training_step": 0, "metrics": {"raw_score": 3500, "combined_score": -0.4}
    }))
    assert scan_best_metadata_files(str(tmp_path), save_cache=False) == [(0, -0.4)]
    assert scan_best_metadata_files(str(tmp_path), save_cache=False, score_metric="raw_score") == []
