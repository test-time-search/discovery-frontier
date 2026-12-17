import json
import ast
import hashlib
from dataclasses import replace
import sys
from pathlib import Path

import pytest
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OPENEVOLVE_ROOT = ROOT / "openevolve_adapted"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(OPENEVOLVE_ROOT) not in sys.path:
    sys.path.insert(0, str(OPENEVOLVE_ROOT))

from openevolve.evolving_gym.tt_sampler import TTSamplerConfig, TTStateSampler
from openevolve.evolving_gym.tt_state import TTState


@pytest.mark.parametrize("selector", ["lc_ftba", "lc_ftba_dist", "dft_rvb", "lc_dft_rvb"])
def test_retired_selectors_are_rejected(tmp_path, selector):
    with pytest.raises(ValueError, match="parent selector must be one of"):
        _sampler(tmp_path, parent_selector=selector)
    sampler = _sampler(tmp_path)
    with pytest.raises(ValueError, match="Unsupported TT parent selector"):
        sampler.sample_batch(1, parent_selector=selector)


def test_training_parser_exposes_only_current_selector_options():
    parser = ast.parse((ROOT / "slime/utils/arguments.py").read_text())
    flags = {
        node.args[0].value
        for node in ast.walk(parser)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and node.func.attr == "add_argument" and node.args
        and isinstance(node.args[0], ast.Constant)
    }
    assert {"--tt-parent-selector", "--tt-puct-c", "--tt-dft-r-target",
            "--tt-allocation-lambda-policy-json"} <= flags
    assert not any(flag.startswith(("--tt-ftba-", "--tt-clc-", "--tt-lc-dft-rvb-"))
                   for flag in flags)
    assert "--tt-lc-coverage-objective" not in flags


def test_current_checkpoint_preserves_inert_metadata_without_reactivating_options(tmp_path):
    sampler = _sampler(tmp_path, parent_selector="puct_no_lineage")
    _add_roots(sampler, [1.0])
    checkpoint = tmp_path / "resume.json"
    sampler.save_resume_snapshot(str(checkpoint))
    payload = json.loads(checkpoint.read_text())
    payload["configuration"]["ftba_n_min"] = 4
    payload["configuration"]["lc_coverage_objective"] = "discrete_max"
    checkpoint.write_text(json.dumps(payload))
    restored = TTStateSampler(
        replace(sampler.cfg, file_path=str(tmp_path / "restored.json")),
        resume_snapshot_path=str(checkpoint),
    )
    expected_digest = hashlib.sha256(json.dumps(
        payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"),
    ).encode()).hexdigest()
    assert restored.resume_state_sha256() == expected_digest
    assert not hasattr(restored.cfg, "ftba_n_min")
    assert restored.sample_batch(1)[0].id == sampler.sample_batch(1)[0].id
    payload["configuration"]["puct_c"] = 99.0
    checkpoint.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="selector configuration does not match"):
        TTStateSampler(sampler.cfg, resume_snapshot_path=str(checkpoint))


def _state(state_id: str, value: float, parent: str | None = None, timestep: int = 0) -> TTState:
    return TTState(
        id=state_id,
        program_id=f"p_{state_id}",
        parent_state_id=parent,
        timestep=timestep,
        value=value,
        raw_score=-value,
        code=f"code_{state_id}",
        construction=[state_id],
        metadata={"state_id": state_id},
    )


def _sampler(tmp_path: Path, **overrides) -> TTStateSampler:
    config = overrides
    cfg = TTSamplerConfig(
        file_path=str(tmp_path / "puct_sampler.json"),
        puct_c=0.0,
        topk_children=100,
        max_buffer_size=1000,
        **config,
    )
    return TTStateSampler(cfg)


def _add_roots(sampler: TTStateSampler, values: list[float]) -> list[TTState]:
    states = [_state(f"s{i}", value) for i, value in enumerate(values)]
    sampler.add_initial_states(states, save=False)
    return states


def _add_child(sampler: TTStateSampler, state_id: str, parent: str, value: float) -> TTState:
    child = _state(state_id, value, parent=parent)
    sampler.update(child, parent, save=False)
    return child



def test_current_sampler_preserves_historical_lineage_before_load_topk(tmp_path: Path):
    sampler_path = tmp_path / "current_sampler.json"
    states = [
        _state("root", 0.0),
        _state("p_low", 1.0, parent="root", timestep=1),
        _state("p_high", 2.0, parent="root", timestep=1),
        _state("child", 3.0, parent="p_low", timestep=2),
    ]
    state_payloads = []
    for state in states:
        payload = state.to_dict()
        ancestors = {"root": [], "p_low": ["root"], "p_high": ["root"], "child": ["root", "p_low"]}
        payload["historical_lineage_path_ids_root_to_self"] = ancestors[state.id] + [state.id]
        payload["lineage_path_source"] = "historical_snapshot"
        state_payloads.append(payload)
    sampler_path.write_text(
        json.dumps(
            {
                "schema_version": 4,
                "tt_initial_state_code_source": "local_program",
                "states": state_payloads,
                "initial_states": [state_payloads[0]],
                "n": {},
                "m": {},
                "T": 0,
                "last_scale": 1.0,
                "last_sampled_id": None,
            }
        ),
        encoding="utf-8",
    )

    sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(sampler_path),
            batch_size=1,
            topk_children=1,
            max_buffer_size=1000,
        )
    )

    assert sampler.get_state("p_low") is None
    child = sampler.get_state("child")
    assert child is not None
    assert child.historical_lineage_path_ids_root_to_self == ["root", "p_low", "child"]
    assert child.lineage_path_source == "historical_snapshot"
    snapshot = sampler.execution_evidence_fresh_only_manifest_fields()
    assert snapshot["load_time_topk_drop_count"] == 1
    assert snapshot["load_time_topk_dropped_state_ids_top50"] == ["p_low"]
    assert snapshot["load_time_global_trim_drop_count"] == 0
    assert snapshot["sampler_lineage_truncated_by_retention_count"] >= 1


def test_child_update_uses_parent_snapshot_after_parent_dropped(tmp_path: Path):
    sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(tmp_path / "puct_sampler.json"),
            puct_c=0.0,
            topk_children=1,
            max_buffer_size=1000,
        )
    )
    _add_roots(sampler, [0.0])
    parent = _add_child(sampler, "p_low", "s0", 1.0)
    snapshot = sampler.parent_snapshot_for_state(parent.id)
    assert snapshot is not None
    _add_child(sampler, "p_high", "s0", 2.0)
    with sampler._lock:
        sampler._apply_topk_children_locked()
    assert sampler.get_state("p_low") is None

    child = _state("child", 0.5, parent="p_low", timestep=2)
    sampler.update(child, "p_low", save=False, parent_snapshot=snapshot)

    retained_child = sampler.get_state("child")
    assert retained_child is not None
    assert retained_child.historical_lineage_path_ids_root_to_self == ["s0", "p_low", "child"]
    assert retained_child.lineage_path_source == "historical_snapshot"
    assert sampler.get_visit_count("s0") >= 2
    assert sampler.get_visit_count("p_low") >= 1


def test_hard_lineage_blocking_uses_historical_descendants_after_parent_pruned(tmp_path: Path):
    sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(tmp_path / "puct_sampler.json"),
            puct_c=0.0,
            topk_children=1,
            max_buffer_size=1000,
        )
    )
    sampler.add_initial_states([_state("root", 0.0), _state("other", 80.0)], save=False)
    _add_child(sampler, "anchor", "root", 100.0)
    _add_child(sampler, "p_low", "anchor", 1.0)
    _add_child(sampler, "grandchild", "p_low", 90.0)
    _add_child(sampler, "p_high", "anchor", 70.0)
    with sampler._lock:
        sampler._apply_topk_children_locked()

    assert sampler.get_state("p_low") is None
    assert sampler.get_state("grandchild") is not None

    picked = sampler.sample_batch(2, parent_selector="puct_hard_lineage")

    assert [state.id for state in picked] == ["root", "other"]
    assert "grandchild" not in [state.id for state in picked]


def test_child_update_inherits_non_clean_lineage_source(tmp_path: Path):
    sampler = _sampler(tmp_path)
    _add_roots(sampler, [0.0])
    parent = _add_child(sampler, "legacy_parent", "s0", 1.0)
    parent.historical_lineage_path_ids_root_to_self = ["s0", "legacy_parent"]
    parent.lineage_path_source = "legacy_retained_fallback"

    child = _state("child", 2.0, parent="legacy_parent", timestep=2)
    sampler.update(child, "legacy_parent", save=False)

    retained_child = sampler.get_state("child")
    assert retained_child is not None
    assert retained_child.historical_lineage_path_ids_root_to_self == ["s0", "legacy_parent", "child"]
    assert retained_child.lineage_path_source == "legacy_retained_fallback"


def test_failed_rollout_uses_parent_snapshot_for_pruned_ancestor_visits(tmp_path: Path):
    sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(tmp_path / "puct_sampler.json"),
            puct_c=0.0,
            topk_children=1,
            max_buffer_size=1000,
        )
    )
    _add_roots(sampler, [0.0])
    parent = _add_child(sampler, "p_low", "s0", 1.0)
    snapshot = sampler.parent_snapshot_for_state(parent.id)
    assert snapshot is not None
    _add_child(sampler, "p_high", "s0", 2.0)
    with sampler._lock:
        sampler._apply_topk_children_locked()
    assert sampler.get_state("p_low") is None
    before_root = sampler.get_visit_count("s0")
    before_parent = sampler.get_visit_count("p_low")

    sampler.record_failed_rollout("p_low", parent_snapshot=snapshot)

    assert sampler.get_visit_count("s0") == before_root + 1
    assert sampler.get_visit_count("p_low") == before_parent + 1


def test_execution_state_facts_expose_historical_and_retained_lineage_truncation(tmp_path: Path):
    sampler_path = tmp_path / "current_sampler.json"
    states = [
        _state("root", 0.0),
        _state("p_low", 1.0, parent="root", timestep=1),
        _state("p_high", 2.0, parent="root", timestep=1),
        _state("child", 3.0, parent="p_low", timestep=2),
    ]
    payloads = []
    for state in states:
        payload = state.to_dict()
        ancestors = {"root": [], "p_low": ["root"], "p_high": ["root"], "child": ["root", "p_low"]}
        payload["historical_lineage_path_ids_root_to_self"] = ancestors[state.id] + [state.id]
        payload["lineage_path_source"] = "historical_snapshot"
        payloads.append(payload)
    sampler_path.write_text(
        json.dumps(
            {
                "schema_version": 4,
                "tt_initial_state_code_source": "local_program",
                "states": payloads,
                "initial_states": [payloads[0]],
                "n": {},
                "m": {},
                "T": 0,
                "last_scale": 1.0,
                "last_sampled_id": None,
            }
        ),
        encoding="utf-8",
    )
    sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(sampler_path),
            batch_size=1,
            topk_children=1,
            max_buffer_size=1000,
        )
    )

    _picked, snapshot = sampler.sample_batch_with_context(
        1,
        lineage_blocking=False,
        parent_selector="puct_no_lineage",
        execution_context=_audit_context(),
    )
    rows = {row["state_id"]: row for row in sampler.execution_state_snapshot()}

    assert sampler.get_state("child").historical_lineage_path_ids_root_to_self == ["root", "p_low", "child"]
    assert rows["child"]["historical_parent_state_id"] == "p_low"
    assert rows["child"]["retained_parent_state_id"] is None
    assert rows["child"]["historical_depth"] == 2
    assert rows["child"]["retained_depth"] == 0
    assert rows["child"]["retention_truncated"] is True


def _audit_context() -> dict:
    return {
        "run_id": "run0",
        "rollout_id": 0,
        "audit_attempt_uuid": "attempt0",
        "selection_call_index": 0,
        "selection_batch_id": "rollout_0:attempt0:0",
    }


def _upstream_global_trim_expected_ids(states: list[TTState], initial_ids: set[str], max_buffer_size: int) -> list[str]:
    initial_indices = {i for i, state in enumerate(states) if state.id in initial_ids}
    keep_indices = set(initial_indices)
    if len(keep_indices) < max_buffer_size:
        actual_values = [state.value if state.value is not None else float("-inf") for state in states]
        for index in list(np.argsort(actual_values)[::-1]):
            if len(keep_indices) >= max_buffer_size:
                break
            keep_indices.add(int(index))
    return [state.id for i, state in enumerate(states) if i in keep_indices]


def test_update_save_true_allows_transient_overfull_until_flush(tmp_path: Path):
    sampler_path = tmp_path / "puct_sampler.json"
    sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(sampler_path),
            puct_c=0.0,
            topk_children=1,
            max_buffer_size=3,
        )
    )
    sampler.add_initial_state(_state("root", 0.0), save=True)
    sampler.update(_state("child_low", 1.0, parent="root"), "root", save=True)
    sampler.update(_state("child_high", 2.0, parent="root"), "root", save=True)

    result = sampler.update_with_context(
        _state("transient", 1.5, parent="missing_parent"),
        "missing_parent",
        save=True,
        execution_context=_audit_context(),
    )

    assert result["outcome"] == "added"
    assert not [
        event
        for event in result["events"]
        if event["event_reason"] in {"topk_per_parent_flush", "topk_per_parent_update", "global_buffer_trim"}
    ]
    persisted = json.loads(sampler_path.read_text(encoding="utf-8"))
    assert [state["id"] for state in persisted["states"]] == [
        "root",
        "child_low",
        "child_high",
        "transient",
    ]

    flush_events = sampler.flush_with_context(execution_context=_audit_context())
    dropped = [
        event
        for event in flush_events
        if event["event_category"] == "dropped" and event["event_reason"] == "topk_per_parent_flush"
    ]
    assert [event["subject_state_id"] for event in dropped] == ["child_low"]
    assert not [event for event in flush_events if event["event_reason"] == "global_buffer_trim"]
    assert [state.id for state in sampler.iter_states()] == ["root", "child_high", "transient"]
    persisted_after_flush = json.loads(sampler_path.read_text(encoding="utf-8"))
    assert [state["id"] for state in persisted_after_flush["states"]] == ["root", "child_high", "transient"]


def test_flush_global_trim_matches_upstream_argsort_and_keeps_initials(tmp_path: Path):
    sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(tmp_path / "trim_sampler.json"),
            puct_c=0.0,
            topk_children=100,
            max_buffer_size=3,
        )
    )
    sampler.add_initial_state(_state("root", 0.0), save=False)
    sampler.update(_state("tie_old", 2.0, parent="p_old"), "p_old", save=False)
    sampler.update(_state("tie_new", 2.0, parent="p_new"), "p_new", save=False)
    sampler.update(_state("high", 3.0, parent="p_high"), "p_high", save=False)
    sampler.update(_state("low", 1.0, parent="p_low"), "p_low", save=False)
    before_ids = [state.id for state in sampler.iter_states()]
    expected_ids = _upstream_global_trim_expected_ids(
        sampler.iter_states(),
        {"root"},
        max_buffer_size=3,
    )

    flush_events = sampler.flush_with_context(execution_context=_audit_context())

    assert before_ids == ["root", "tie_old", "tie_new", "high", "low"]
    assert [state.id for state in sampler.iter_states()] == expected_ids
    trim_events = [event for event in flush_events if event["event_reason"] == "global_buffer_trim"]
    assert [event["subject_state_id"] for event in trim_events] == [
        state_id for state_id in before_ids if state_id not in set(expected_ids)
    ]
    assert trim_events[0]["event_stage"] == "flush"
    assert trim_events[0]["buffer_entry_phase"] == "flush"

    initials_over_limit = TTStateSampler(
        TTSamplerConfig(
            file_path=str(tmp_path / "initials_sampler.json"),
            puct_c=0.0,
            topk_children=100,
            max_buffer_size=2,
        )
    )
    initials_over_limit.add_initial_states(
        [_state("i0", 0.0), _state("i1", 1.0), _state("i2", 2.0)],
        save=False,
    )
    initial_flush_events = initials_over_limit.flush_with_context(execution_context=_audit_context())
    assert [state.id for state in initials_over_limit.iter_states()] == ["i0", "i1", "i2"]
    assert not [event for event in initial_flush_events if event["event_reason"] == "global_buffer_trim"]


@pytest.mark.parametrize("schema_version", [2, 3])
def test_retired_sampler_schema_is_rejected_without_rewriting(tmp_path, schema_version):
    sampler = _sampler(tmp_path)
    _add_roots(sampler, [1.0])
    sampler.flush()
    path = Path(sampler.cfg.file_path)
    payload = json.loads(path.read_text())
    payload["schema_version"] = schema_version
    path.write_text(json.dumps(payload))
    before = path.read_bytes()
    with pytest.raises(ValueError, match="Incompatible TT sampler state"):
        TTStateSampler(sampler.cfg)
    assert path.read_bytes() == before
    assert not list(tmp_path.glob("*.bak*"))
