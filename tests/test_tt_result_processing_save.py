"""Exercise the real Slime scorer without executing candidate programs."""

import asyncio
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import test_tt_execution_evidence_v2_runtime as runtime
from test_tt_task_reward_contract import rm  # noqa: F401


def _scoring_gym(tmp_path):
    gym = runtime._make_gym(
        tmp_path, label="save-boundary", allocation_type="max", evidence_enabled=False,
    )
    gym.config.language = "python"
    gym.config.max_code_length = 10000
    gym.config.evaluator = SimpleNamespace(timeout=5)
    gym._evaluation_semaphore = asyncio.Semaphore(1)
    gym._full_codeblock_task = lambda: "python"
    gym.log_prompts = False
    gym.reward_process_type = "task_reward"
    gym.database = SimpleNamespace(programs={}, add_temp=Mock())

    async def evaluate(code, program_id):
        return {"correctness": 1.0, "reward": 2.0, "raw_score": 2.0}

    gym.evaluator = SimpleNamespace(
        evaluate_program=evaluate, get_pending_artifacts=lambda program_id: {},
    )
    return gym


def test_slime_512_results_save_only_at_flush_and_restore(tmp_path, rm):
    gym = _scoring_gym(tmp_path)
    rm.set_gym(gym)
    parent_state = gym._tt_sampler._states[0]
    parent = runtime.Program(id=parent_state.program_id, code="parent")
    save = Mock(wraps=gym._tt_sampler._save)
    gym._tt_sampler._save = save
    args = SimpleNamespace(reward_key="reward", reward_process_type="task_reward")

    async def run():
        for index in range(512):
            sample = SimpleNamespace(
                response=f"```python\nvalue = {index}\n```",
                metadata={"parent_program": parent, "tt_context": {"state_id": parent_state.id}},
            )
            result = await rm.evolving_gym_rm(args, sample)
            assert result["reward"] == 2.0
            assert result["artifacts"]["tt_update_status"] == "update_attempted:added"

    asyncio.run(run())
    assert gym.database.add_temp.call_count == 512
    save.assert_not_called()
    assert len(gym._tt_sampler._states) == 515
    gym.flush_tt_sampler_execution(0)
    save.assert_called_once_with()
    before = gym._tt_sampler.resume_state_sha256()
    checkpoint = tmp_path / "resume.json"
    gym._tt_sampler.save_resume_snapshot(str(checkpoint))
    restored = runtime.TTStateSampler(
        replace(gym._tt_sampler.cfg, file_path=str(tmp_path / "restored.json")),
        resume_snapshot_path=str(checkpoint),
    )
    assert restored.resume_state_sha256() == before


@pytest.mark.parametrize("save_arg,expected_calls", [({}, 1), ({"sampler_save": False}, 0)])
def test_direct_scorer_keeps_default_save_and_forwards_opt_out(tmp_path, save_arg, expected_calls):
    gym = _scoring_gym(tmp_path)
    save = Mock(wraps=gym._tt_sampler._save)
    gym._tt_sampler._save = save
    parent_state = gym._tt_sampler._states[0]
    result = asyncio.run(gym.response_scorer(
        "```python\nvalue = 42\n```",
        runtime.Program(id=parent_state.program_id, code="parent"),
        tt_context={"state_id": parent_state.id}, **save_arg,
    ))
    assert result.child_metrics["reward"] == 2.0
    assert result.artifacts["tt_update_status"] == "update_attempted:added"
    assert save.call_count == expected_calls
