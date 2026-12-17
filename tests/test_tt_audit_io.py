import asyncio
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
OPENEVOLVE_ROOT = ROOT / "openevolve_adapted"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(OPENEVOLVE_ROOT) not in sys.path:
    sys.path.insert(0, str(OPENEVOLVE_ROOT))

from openevolve.evolving_gym.single_task_gym import SingleTaskEvolvingGym  # noqa: E402
from openevolve.evolving_gym.tt_sampler import TTSamplerConfig, TTStateSampler  # noqa: E402
from openevolve.evolving_gym.tt_state import TTState  # noqa: E402
from tools.tt_audit_io import read_json, read_jsonl  # noqa: E402

_RM_SPEC = importlib.util.spec_from_file_location(
    "evolving_gym_rm_under_test",
    ROOT / "slime" / "rollout" / "rm_hub" / "evolving_gym_rm.py",
)
rm_module = importlib.util.module_from_spec(_RM_SPEC)
assert _RM_SPEC and _RM_SPEC.loader
_RM_SPEC.loader.exec_module(rm_module)


def _state(state_id, value, *, parent=None, construction=None, code=None):
    return TTState(
        id=state_id,
        program_id=f"program_{state_id}",
        parent_state_id=parent,
        timestep=0 if parent is None else 1,
        value=float(value),
        raw_score=float(value),
        code=code if code is not None else f"code_{state_id}",
        construction=construction,
    )


def _make_sampler(tmp_path, name="sampler.json", *, topk_children=0):
    return TTStateSampler(
        TTSamplerConfig(
            file_path=str(tmp_path / name),
            topk_children=topk_children,
            batch_size=2,
        )
    )


def test_sampler_events_cover_stats_failed_rollout_and_topk(tmp_path):
    sampler = _make_sampler(tmp_path, "events.json", topk_children=1)
    root = _state("root", 1.0, construction=["root"])
    sampler.add_initial_state(root, save=False)

    ctx = {
        "run_id": "run",
        "rollout_id": 1,
        "audit_attempt_uuid": "attempt",
        "selection_batch_id": "1:attempt:0",
        "parent_selection_id": "1:attempt:0:slot_0",
    }
    first = _state("child_low", 2.0, parent="root", construction=["low"])
    first.metadata["parent_selection_id"] = ctx["parent_selection_id"]
    first.metadata["selection_batch_id"] = ctx["selection_batch_id"]
    first_result = sampler.update_with_context(first, "root", save=False, execution_context=ctx)
    assert first_result["outcome"] == "added"
    stats_events = [event for event in first_result["events"] if event["event_category"] == "puct_stats_updated"]
    assert stats_events
    assert stats_events[0]["event_reason"] == "valued_child_stats_update"
    assert stats_events[0]["event_stage"] == "update"
    assert stats_events[0]["stats_update_source"] == "update_states"
    assert stats_events[0]["stats_update_applies_before_buffer_filter"] is True
    inserted = [event for event in first_result["events"] if event["event_category"] == "inserted"]
    assert inserted
    assert inserted[0]["subject_parent_selection_id"] == ctx["parent_selection_id"]
    assert inserted[0]["event_stage"] == "update"
    assert inserted[0]["topk_update_semantics"] is None

    second = _state("child_high", 3.0, parent="root", construction=["high"])
    second.metadata["parent_selection_id"] = ctx["parent_selection_id"]
    second.metadata["selection_batch_id"] = ctx["selection_batch_id"]
    second_result = sampler.update_with_context(second, "root", save=False, execution_context=ctx)
    assert second_result["outcome"] == "added"
    assert not [
        event
        for event in second_result["events"]
        if event["event_reason"] == "topk_per_parent_update"
    ]
    flush_events = sampler.flush_with_context(execution_context=ctx)
    dropped = [
        event
        for event in flush_events
        if event["event_category"] == "dropped" and event["event_reason"] == "topk_per_parent_flush"
    ]
    assert dropped and dropped[0]["subject_state_id"] == "child_low"
    assert dropped[0]["subject_parent_selection_id"] == ctx["parent_selection_id"]
    assert dropped[0]["topk_update_semantics"] is None

    failed_events = sampler.record_failed_rollout_with_context("root", execution_context=ctx)
    assert failed_events[0]["event_category"] == "puct_stats_updated"
    assert failed_events[0]["event_reason"] == "failed_rollout_recorded"
    assert failed_events[0]["event_stage"] == "failed_rollout"
    assert failed_events[0]["stats_update_source"] == "record_failed_rollout"
    assert failed_events[0]["puct_T_after"] == failed_events[0]["puct_T_before"] + 1


def test_valued_child_stats_event_precedes_filter_and_flag_is_true(tmp_path):
    sampler = _make_sampler(tmp_path, "stats_order.json", topk_children=0)
    root = _state("root", 1.0, construction=["root"])
    sampler.add_initial_state(root, save=False)

    ctx = {
        "run_id": "run",
        "rollout_id": 2,
        "audit_attempt_uuid": "attempt",
        "selection_batch_id": "2:attempt:0",
        "parent_selection_id": "2:attempt:0:slot_0",
    }
    child = _state("child", 2.0, parent="root", construction=["dup"])
    sampler.update_with_context(child, "root", save=False, execution_context=ctx)
    duplicate = _state("child", 3.0, parent="root", construction=["dup2"])
    result = sampler.update_with_context(duplicate, "root", save=False, execution_context=ctx)

    reasons = [event["event_reason"] for event in result["events"]]
    stats_index = reasons.index("valued_child_stats_update")
    reject_index = reasons.index("duplicate_reject")
    stats_event = result["events"][stats_index]
    assert stats_index < reject_index
    assert stats_event["event_category"] == "puct_stats_updated"
    assert stats_event["stats_update_source"] == "update_states"
    assert stats_event["stats_update_applies_before_buffer_filter"] is True


def test_effective_lineage_blocking_uses_parent_selector_override():
    gym = SimpleNamespace(tt_parent_selector="lc_puct", tt_lineage_blocking=True)
    assert SingleTaskEvolvingGym._effective_tt_lineage_blocking(gym) is False

    gym.tt_parent_selector = "puct_no_lineage"
    assert SingleTaskEvolvingGym._effective_tt_lineage_blocking(gym) is False

    gym.tt_parent_selector = "dft"
    assert SingleTaskEvolvingGym._effective_tt_lineage_blocking(gym) is False

    gym.tt_parent_selector = "puct_hard_lineage"
    assert SingleTaskEvolvingGym._effective_tt_lineage_blocking(gym) is True

    gym.tt_parent_selector = None
    gym.tt_lineage_blocking = True
    assert SingleTaskEvolvingGym._effective_tt_lineage_blocking(gym) is True


def test_rm_writes_audit_metadata_when_sample_metadata_is_none():
    rm_module.set_gym(None)
    sample = SimpleNamespace(metadata=None, response="")
    result = asyncio.run(rm_module.evolving_gym_rm(SimpleNamespace(reward_key="reward"), sample))
    assert result["error"] == "gym_not_initialized"
    assert isinstance(sample.metadata, dict)
    assert sample.metadata["tt_batch_audit_result"]["tt_update_status"] == "infra_error"
    assert sample.metadata["tt_batch_audit_result"]["infra_error_phase"] == "pre_selection"


@pytest.mark.parametrize(
    ("reader", "filename"), [(read_json, "manifest.json"), (read_jsonl, "rows.jsonl")]
)
def test_audit_io_rejects_duplicate_json_keys(tmp_path, reader, filename):
    path = tmp_path / filename
    path.write_text('{"state_id":"a","state_id":"b"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key 'state_id'"):
        reader(path)
