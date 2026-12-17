"""Exercise task reward boundaries without a model, GPU, or live evaluator."""

import asyncio
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def rm(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "openevolve_adapted"))
    spec = importlib.util.spec_from_file_location(
        "task_reward_contract_rm", ROOT / "slime/rollout/rm_hub/evolving_gym_rm.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _setup(rm, metrics=None, *, mode="task_reward", result_missing=False, error=None):
    args = SimpleNamespace(
        reward_key="reward",
        reward_process_type=mode,
        evolving_gym_mode="tt_discover" if mode == "task_reward" else "classic",
    )
    parent = SimpleNamespace(id="parent", metrics={"combined_score": -4000.0})
    sample = SimpleNamespace(response="candidate", metadata={"parent_program": parent})
    result = None if result_missing else SimpleNamespace(
        child_metrics=metrics,
        parent=parent,
        child_program=SimpleNamespace(id="child"),
    )
    added = []

    async def scorer(response, parent_program, *, tt_context, sampler_save=True):
        assert sampler_save is False
        if error is not None:
            raise error
        return result

    gym = SimpleNamespace(
        reward_process_type=mode,
        evolving_gym_mode=args.evolving_gym_mode,
        response_scorer=scorer,
        database=SimpleNamespace(
            programs={}, add_temp=lambda program, iteration: added.append(program)
        ),
    )
    rm.set_gym(gym)
    return args, sample, result, added


@pytest.mark.parametrize(
    "metrics,expected",
    [
        ({"combined_score": -0.4, "rl_normalized_reward": -0.4, "correctness": 0.0, "reward": 0.0}, 0.0),
        ({"combined_score": -1e15, "rl_normalized_reward": -1.0, "correctness": 0.0, "reward": 0.0}, 0.0),
        ({"combined_score": -3549.65, "rl_normalized_reward": -0.2, "correctness": 1.0, "raw_score": 3549.65, "reward": 1.4086}, 1.4086),
        # AHC partial correctness is not a license to discard its task reward.
        ({"combined_score": -1e15, "correctness": 0.0, "raw_score": None, "ahc_executed_raw_score": 6250.0, "reward": 1.25}, 1.25),
        ({"correctness": 1.0, "reward": 5000.0}, 5000.0),
    ],
)
def test_completed_task_result_uses_only_explicit_reward(rm, metrics, expected):
    args, sample, result, added = _setup(rm, metrics)
    output = rm.apply_evolving_gym_result(args, sample, result)
    assert output["reward"] == expected
    assert output["metrics"] is metrics
    assert output["child_id"] == "child"
    assert added == [result.child_program]


@pytest.mark.parametrize("reward", [0.0, 1.25])
def test_explicit_infrastructure_failure_is_upstream_zero_reward(rm, reward):
    args, sample, result, added = _setup(rm, {
        "correctness": 1.0, "raw_score": 7.0, "reward": reward,
        "combined_score": 7.0, "rl_normalized_reward": 1.0,
    })
    audit = {"tt_update_status": "rejected_recorded", "error_type": "ahc_worker_thread_resource_exhausted"}
    result.artifacts = {
        "infrastructure_status": "failed",
        "error_type": "ahc_worker_thread_resource_exhausted",
        rm.AUDIT_METADATA_KEY: audit,
    }
    output = asyncio.run(rm.evolving_gym_rm(args, sample))
    assert output["reward"] == 0.0
    assert output["metrics"]["correctness"] == output["metrics"]["validity"] == 0.0
    assert output["metrics"]["raw_score"] is None
    assert "combined_score" not in output["metrics"]
    assert "rl_normalized_reward" not in output["metrics"]
    assert result.child_program.metrics == output["metrics"]
    assert output["artifacts"]["infrastructure_status"] == "failed"
    assert sample.metadata[rm.AUDIT_RESULT_METADATA_KEY] == audit
    assert result.artifacts[rm.AUDIT_METADATA_KEY] == audit
    assert added == [result.child_program]


@pytest.mark.parametrize(
    "metrics,artifacts",
    [
        ({"correctness": 1.0, "raw_score": 0.0, "reward": 0.0}, {"infrastructure_status": "ok"}),
        ({"correctness": 0.0, "raw_score": None, "reward": 0.0}, {"timeout": True}),
        ({"correctness": 0.0, "raw_score": None, "reward": 1.25}, {"infrastructure_status": "ok"}),
    ],
)
def test_observed_zero_timeout_and_partial_outcomes_keep_their_task_rewards(rm, metrics, artifacts):
    args, sample, result, added = _setup(rm, metrics)
    result.artifacts = artifacts
    output = asyncio.run(rm.evolving_gym_rm(args, sample))
    assert output["reward"] == metrics["reward"]
    assert added == [result.child_program]


def test_non_tt_infrastructure_result_keeps_legacy_reward_behavior(rm):
    args, sample, result, added = _setup(rm, {"combined_score": -0.4}, mode="original_reward")
    result.artifacts = {"infrastructure_status": "failed"}
    assert asyncio.run(rm.evolving_gym_rm(args, sample))["reward"] == -0.4
    assert added == [result.child_program]


@pytest.mark.parametrize("invalid", [None, float("nan"), float("inf"), -float("inf"), "1.0", True, {}, []])
def test_successful_metrics_with_invalid_reward_fail_before_database_mutation(rm, invalid):
    metrics = {"correctness": 1.0, "raw_score": 3500.0, "combined_score": -3500.0,
               "rl_normalized_reward": 1.0, "reward": invalid}
    args, sample, result, added = _setup(rm, metrics)
    with pytest.raises(rm.TaskRewardContractError, match="finite numeric metrics.reward"):
        rm.apply_evolving_gym_result(args, sample, result)
    assert added == []


@pytest.mark.parametrize("combined", [-0.4, -0.2, -1e15, -3500.0])
def test_missing_reward_is_a_contract_error_not_a_ranking_fallback(rm, combined):
    metrics = {"correctness": 1.0, "raw_score": 3500.0, "combined_score": combined,
               "rl_normalized_reward": 2.0}
    with pytest.raises(rm.TaskRewardContractError, match="metrics.reward"):
        rm._process_reward(metrics, None, "task_reward", default_low_score=-1.0)


@pytest.mark.parametrize("metrics", [[], [1], "bad", 1.0])
def test_unexpected_non_mapping_metrics_fail_closed(rm, metrics):
    args, sample, result, added = _setup(rm, metrics)
    with pytest.raises(rm.TaskRewardContractError, match="metrics.reward"):
        rm.apply_evolving_gym_result(args, sample, result)
    assert added == []


@pytest.mark.parametrize("metrics,result_missing", [(None, True), (None, False), ({}, False)])
def test_async_missing_result_or_metrics_is_zero_with_infra_audit(rm, metrics, result_missing):
    args, sample, _, added = _setup(rm, metrics, result_missing=result_missing)
    output = asyncio.run(rm.evolving_gym_rm(args, sample))
    assert output == {"reward": 0.0}
    assert sample.metadata[rm.AUDIT_RESULT_METADATA_KEY]["error_type"] == "missing_child_metrics"
    assert added == []


@pytest.mark.parametrize("error", [RuntimeError("evaluator unavailable"), TimeoutError("timeout")])
def test_async_recoverable_exception_is_zero_with_infra_audit(rm, error):
    args, sample, _, added = _setup(rm, error=error)
    output = asyncio.run(rm.evolving_gym_rm(args, sample))
    assert output["reward"] == 0.0
    assert output["error"].startswith("exception:")
    assert sample.metadata[rm.AUDIT_RESULT_METADATA_KEY]["infra_error_phase"] == "post_resolve"
    assert added == []


@pytest.mark.parametrize("metrics", [{"correctness": 1.0}, {"correctness": 1.0, "reward": float("nan")}])
def test_async_bad_successful_metrics_are_not_downgraded_to_failure_reward(rm, metrics):
    args, sample, _, added = _setup(rm, metrics)
    with pytest.raises(rm.TaskRewardContractError):
        asyncio.run(rm.evolving_gym_rm(args, sample))
    assert added == []


def test_async_evaluator_reward_contract_error_propagates(rm):
    error = rm.TaskRewardContractError("missing evaluator reward")
    args, sample, _, _ = _setup(rm, error=error)
    with pytest.raises(rm.TaskRewardContractError) as caught:
        asyncio.run(rm.evolving_gym_rm(args, sample))
    assert caught.value is error


@pytest.mark.parametrize("phase", ["scorer", "database"])
def test_resource_containment_fatal_is_never_converted_to_reward(rm, phase):
    fatal = rm.ResourceContainmentFatal("unclosed_process", "candidate remains alive")
    args, sample, _, _ = _setup(rm, {"reward": 0.0}, error=fatal if phase == "scorer" else None)
    if phase == "database":
        def add_temp(*args, **kwargs):
            raise fatal
        rm._GYM.database.add_temp = add_temp
    with pytest.raises(rm.ResourceContainmentFatal) as caught:
        asyncio.run(rm.evolving_gym_rm(args, sample))
    assert caught.value is fatal


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_task_reward_sanitizer_does_not_fall_back_to_minus_one(rm, invalid):
    with pytest.raises(rm.TaskRewardContractError):
        rm._sanitize_reward(invalid, -1.0, clip_finite=False)
    assert rm._sanitize_reward(invalid, -1.0) == -1.0
    assert rm._sanitize_reward(5000.0, -1.0, clip_finite=False) == 5000.0
    assert rm._sanitize_reward(5000.0, -1.0) == 10.0


@pytest.mark.parametrize("missing", ["gym", "parent"])
def test_async_task_reward_setup_failures_are_zero(rm, missing):
    args, sample, _, _ = _setup(rm)
    if missing == "gym":
        rm.set_gym(None)
    else:
        sample.metadata.clear()
    output = asyncio.run(rm.evolving_gym_rm(args, sample))
    assert output["reward"] == 0.0
    assert output["error"] == ("gym_not_initialized" if missing == "gym" else "missing_parent_program")


@pytest.mark.parametrize(
    "mode,metrics,expected",
    [
        ("original_reward", {"combined_score": -0.4, "reward": 0.0}, -0.4),
        ("original_reward", {"combined_score": -3500.0, "reward": 1.4}, -10.0),
        ("rl_normalized_reward", {"rl_normalized_reward": -0.2, "reward": 0.0}, -0.2),
        ("rl_normalized_reward", {"combined_score": -0.2}, -1.0),
        ("improve_reward", {"combined_score": -0.4, "reward": 0.0}, -0.4),
    ],
)
def test_non_tt_legacy_reward_modes_are_unchanged(rm, mode, metrics, expected):
    args, sample, _, _ = _setup(rm, metrics, mode=mode)
    assert asyncio.run(rm.evolving_gym_rm(args, sample))["reward"] == expected


@pytest.mark.parametrize("case", ["missing_result", "exception", "missing_parent", "missing_gym"])
def test_non_tt_legacy_failure_fallback_remains_minus_one(rm, case):
    args, sample, _, _ = _setup(
        rm, mode="original_reward", result_missing=True,
        error=RuntimeError("unavailable") if case == "exception" else None,
    )
    if case == "missing_parent":
        sample.metadata.clear()
    elif case == "missing_gym":
        rm.set_gym(None)
    assert asyncio.run(rm.evolving_gym_rm(args, sample))["reward"] == -1.0
