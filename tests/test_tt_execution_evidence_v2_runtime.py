from __future__ import annotations

import asyncio
import json
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
OPENEVOLVE_ROOT = ROOT / "openevolve_adapted"
if str(OPENEVOLVE_ROOT) not in sys.path:
    sys.path.insert(0, str(OPENEVOLVE_ROOT))

from openevolve.evolving_gym.execution_evidence import (  # noqa: E402
    EvidenceContractError,
    EvidenceStatus,
    ExecutionEvidenceReader,
    TypedExtension,
)
from openevolve.database import Program  # noqa: E402
from openevolve.evolving_gym.single_task_gym import SingleTaskEvolvingGym  # noqa: E402
from openevolve.evolving_gym.tt_sampler import (  # noqa: E402
    TTExecutionContext,
    TTSamplerConfig,
    TTStateSampler,
)
from openevolve.evolving_gym.tt_state import TTState  # noqa: E402


def _initial_state(state_id: str, value: float) -> TTState:
    return TTState(
        id=state_id,
        program_id=f"program_{state_id}",
        value=value,
        raw_score=value,
        code=f"code_{state_id}",
        construction=[state_id],
        metadata={"source": "synthetic_canary"},
    )


def _make_gym(
    tmp_path: Path,
    *,
    label: str,
    allocation_type: str,
    evidence_enabled: bool,
    lambda_policy: dict | None = None,
) -> SimpleNamespace:
    if allocation_type == "max" and lambda_policy is None:
        lambda_policy = {"type": "constant", "value": 0.5}
    sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(tmp_path / label / "tt_state_sampler.json"),
            parent_selector="dft",
            allocation_type=allocation_type,
            lc_lambda=None,
            allocation_lambda_policy=lambda_policy,
            total_rollouts=3,
            dft_r_target=2,
            dft_frontier_prior_c=0.5,
            topk_children=1,
            max_buffer_size=4,
            batch_size=3,
        )
    )
    sampler.add_initial_states(
        [
            _initial_state("initial_a", 1.0),
            _initial_state("initial_b", 2.0),
            _initial_state("initial_c", 3.0),
        ],
        save=False,
    )
    attributes = SimpleNamespace(
        _tt_sampler=sampler,
        _tt_execution=TTExecutionContext(),
        _tt_execution_evidence_v2=None,
        _tt_execution_evidence_v2_state_ledger={},
        _tt_execution_evidence_v2_insertion_indices={},
        _tt_evidence_status={"state": "idle", "attempt_uuid": None, "reasons": []},
        tt_execution_evidence_v2_enabled=evidence_enabled,
        tt_execution_evidence_model="synthetic-model",
        tt_parent_selector="dft",
        tt_allocation_type=allocation_type,
        tt_lc_lambda=None,
        tt_allocation_lambda_policy_json=json.dumps(lambda_policy, separators=(",", ":")) if lambda_policy else None,
        tt_total_rollouts=3,
        tt_dft_r_target=2,


        tt_batch_size=2,
        tt_target_metric="raw_score",
        tt_optimize_mode="maximize",
        evolving_gym_mode="tt_discover",
        config=SimpleNamespace(
            template_variables={"PROBLEM_TYPE": "synthetic_canary"},
            prompt=SimpleNamespace(builder_ref=None),
        ),
    )
    gym = object.__new__(SingleTaskEvolvingGym)
    gym.__dict__.update(vars(attributes))
    original = sampler.sample_batch_with_context

    def capture_snapshot(*args, **kwargs):
        picked, snapshot = original(*args, **kwargs)
        gym.last_execution_snapshot = snapshot
        return picked, snapshot

    sampler.sample_batch_with_context = capture_snapshot
    return gym


def _make_puct_gym(
    tmp_path: Path,
    *,
    label: str,
    parent_selector: str,
    puct_c: float = 1.0,
) -> SimpleNamespace:
    gym = _make_gym(
        tmp_path,
        label=label,
        allocation_type="ranked_topk",
        evidence_enabled=True,
    )
    gym.tt_parent_selector = parent_selector
    gym.tt_allocation_type = None
    gym.tt_puct_c = puct_c
    gym._tt_sampler.cfg.parent_selector = parent_selector
    gym._tt_sampler.cfg.puct_c = puct_c
    return gym


@pytest.mark.parametrize("puct_c", [-1.0, float("nan"), float("inf"), True, "1.0"])
def test_sampler_config_rejects_invalid_puct_c(tmp_path, puct_c):
    with pytest.raises(ValueError, match="puct_c must be finite and non-negative"):
        TTStateSampler(
            TTSamplerConfig(
                file_path=str(tmp_path / "invalid-puct-c" / "sampler.json"),
                puct_c=puct_c,
            )
        )


@pytest.mark.parametrize(
    "parent_selector", ("puct_no_lineage", "puct_hard_lineage")
)
def test_puct_non_builder_shortfall_never_uses_database_fallback(
    tmp_path, parent_selector
):
    gym = _make_puct_gym(
        tmp_path,
        label=f"{parent_selector}-non-builder-shortfall",
        parent_selector=parent_selector,
    )
    picked = list(gym._tt_sampler._states[:2])
    gym._sample_tt_states = lambda *_args, **_kwargs: picked
    gym._resolve_parent_from_tt_state = lambda state: (
        Program(id=state.program_id, code=state.code),
        [],
    )
    gym._build_problem_from_parent = (
        lambda parent, inspirations, state: ({}, parent, {"state_id": state.id})
    )

    class _NoFallbackDatabase:
        def sample(self, _count):
            raise AssertionError("baseline PUCT must not use database fallback")

    gym.database = _NoFallbackDatabase()

    outputs = SingleTaskEvolvingGym.problem_generator_batch(
        gym,
        4,
        lineage_blocking=parent_selector == "puct_hard_lineage",
    )

    assert len(outputs) == len(picked) == 2
    assert [row[2]["state_id"] for row in outputs] == [state.id for state in picked]


def _begin(
    gym: SimpleNamespace,
    output_root: Path,
    rollout_id: int,
    attempt_id: str,
    *,
    run_id: str = "synthetic-run",
    expected_rollouts_per_parent: int = 2,
    requested_parent_batch_size: int = 2,
) -> None:
    SingleTaskEvolvingGym.begin_tt_execution_rollout(
        gym,
        rollout_id=rollout_id,
        run_id=run_id,
        expected_rollouts_per_parent=expected_rollouts_per_parent,
        requested_parent_batch_size=requested_parent_batch_size,
        evidence_output_root=str(output_root),
        execution_attempt_uuid=attempt_id,
    )


def _selected_context(gym: SimpleNamespace, state: TTState) -> dict:
    selection = gym._tt_execution.selected_context_for_state(state.id)
    assert selection is not None
    parent_snapshot = gym._tt_sampler.parent_snapshot_for_state(state.id) or {}
    return {
        "state_id": state.id,
        "program_id": state.program_id,
        "value": state.value,
        "raw_score": state.raw_score,
        "timestep": state.timestep,
        "parent_values": list(state.parent_values),
        **parent_snapshot,
        **selection,
    }


def _install_refresh_probe(gym: SimpleNamespace) -> None:
    def refresh(state: TTState) -> None:
        state.value += 100.0
        state.raw_score += 100.0
        state.code = f"{state.code}_refreshed"
        state.construction = [*list(state.construction or []), "refreshed"]

    gym._tt_sampler.cfg.refresh_initial_hook = refresh


def test_phased_selection_abort_leaves_sampler_and_v2_tree_unchanged(tmp_path):
    gym = _make_puct_gym(
        tmp_path,
        label="phased-selection-abort",
        parent_selector="puct_no_lineage",
    )
    _install_refresh_probe(gym)
    before_states = [state.to_dict() for state in gym._tt_sampler._states]
    before_cursor = gym._tt_sampler._last_sampled_id
    before_scale = gym._tt_sampler._last_scale
    output_root = tmp_path / "phased-abort-output"

    SingleTaskEvolvingGym.begin_tt_execution_rollout(
        gym,
        rollout_id=0,
        run_id="phased-abort",
        expected_rollouts_per_parent=1,
        requested_parent_batch_size=1,
        evidence_output_root=str(output_root),
        execution_attempt_uuid="phased-abort-attempt",
        staged=True,
    )
    selected = SingleTaskEvolvingGym._sample_tt_states(
        gym,
        1,
        lineage_blocking=False,
    )

    assert selected[0].value >= 100.0
    assert [state.to_dict() for state in gym._tt_sampler._states] == before_states
    assert gym._tt_sampler._last_sampled_id == before_cursor
    assert gym._tt_sampler._last_scale == before_scale
    assert not output_root.exists()

    SingleTaskEvolvingGym.abort_phased_tt_execution(
        gym,
        rollout_id=0,
        reason="precommit_probe",
    )

    assert [state.to_dict() for state in gym._tt_sampler._states] == before_states
    assert gym._tt_sampler._last_sampled_id == before_cursor
    assert gym._tt_sampler._last_scale == before_scale
    assert not output_root.exists()
    assert gym._tt_execution.active is False


def test_phased_selection_publishes_sampler_and_v2_only_at_commit(tmp_path):
    gym = _make_puct_gym(
        tmp_path,
        label="phased-selection-commit",
        parent_selector="puct_no_lineage",
    )
    _install_refresh_probe(gym)
    before_states = [state.to_dict() for state in gym._tt_sampler._states]
    output_root = tmp_path / "phased-commit-output"

    SingleTaskEvolvingGym.begin_tt_execution_rollout(
        gym,
        rollout_id=0,
        run_id="phased-commit",
        expected_rollouts_per_parent=1,
        requested_parent_batch_size=1,
        evidence_output_root=str(output_root),
        execution_attempt_uuid="phased-commit-attempt",
        staged=True,
    )
    selected = SingleTaskEvolvingGym._sample_tt_states(
        gym,
        1,
        lineage_blocking=False,
    )
    assert [state.to_dict() for state in gym._tt_sampler._states] == before_states
    assert not output_root.exists()

    SingleTaskEvolvingGym.activate_phased_tt_execution_commit(gym, 0)

    live = gym._tt_sampler.get_state(selected[0].id)
    assert live is not None
    assert live.value == selected[0].value
    assert live.code == selected[0].code
    assert gym._tt_sampler._last_sampled_id == selected[0].id
    assert gym._tt_execution_evidence_v2 is not None
    assert output_root.exists()

    SingleTaskEvolvingGym.abort_phased_tt_execution(
        gym,
        rollout_id=0,
        reason="postcommit_probe",
    )


def test_phased_dft_preview_defers_profile_refresh_scale_and_cursor(tmp_path):
    gym = _make_gym(
        tmp_path,
        label="phased-dft-preview",
        allocation_type="ranked_topk",
        evidence_enabled=False,
    )
    gym.tt_gpu_phased_verifier = True
    _install_refresh_probe(gym)
    sampler = gym._tt_sampler
    before_states = [state.to_dict() for state in sampler._states]
    before_profile = sampler._canonical_dft_profile
    before_scale = sampler._last_scale
    before_cursor = sampler._last_sampled_id

    SingleTaskEvolvingGym.begin_tt_execution_rollout(
        gym,
        rollout_id=0,
        run_id="phased-dft",
        expected_rollouts_per_parent=2,
        requested_parent_batch_size=1,
        evidence_output_root=str(tmp_path / "phased-dft-output"),
        execution_attempt_uuid="phased-dft-attempt",
        staged=True,
    )
    selected = SingleTaskEvolvingGym._sample_tt_states(
        gym,
        1,
        lineage_blocking=False,
    )

    assert selected[0].value >= 100.0
    assert [state.to_dict() for state in sampler._states] == before_states
    assert sampler._canonical_dft_profile == before_profile
    assert sampler._last_scale == before_scale
    assert sampler._last_sampled_id == before_cursor

    SingleTaskEvolvingGym.activate_phased_tt_execution_commit(gym, 0)

    assert sampler._canonical_dft_profile is not None
    assert sampler._last_sampled_id == selected[0].id
    live = sampler.get_state(selected[0].id)
    assert live is not None and live.value == selected[0].value


def _record_children(
    gym: SimpleNamespace,
    selected: list[TTState],
    *,
    rollout_id: int,
    children_per_parent: int,
) -> None:
    for parent_slot, parent in enumerate(selected):
        base_context = _selected_context(gym, parent)
        parent_selection_id = base_context["parent_selection_id"]
        gym._tt_execution.mark_selection(parent_selection_id, "realized")
        SingleTaskEvolvingGym._record_tt_execution_evidence_v2_selection_status(
            gym,
            parent_selection_id,
            "realized",
        )
        for child_index in range(children_per_parent):
            identity = gym._tt_execution.build_sample_metadata(
                base_context,
                child_index,
            )
            assert identity is not None
            tt_context = {**base_context, **identity}
            reward = float(10 * (rollout_id + 1) + parent_slot + child_index / 10.0)
            child_id = f"r{rollout_id}_p{parent_slot}_child_{child_index}"
            child = TTState(
                id=child_id,
                program_id=f"program_{child_id}",
                parent_state_id=parent.id,
                timestep=parent.timestep + 1,
                value=reward,
                raw_score=reward,
                code=f"code_{child_id}",
                construction=[child_id],
                parent_values=[parent.value, *parent.parent_values],
                metadata={
                    "sampler_reward": reward,
                    "selection_batch_id": identity["selection_batch_id"],
                    "parent_selection_id": identity["parent_selection_id"],
                    "child_attempt_id": identity["child_attempt_id"],
                },
            )
            update = gym._tt_sampler.update_with_context(
                child,
                parent.id,
                save=False,
                execution_context={
                    **(SingleTaskEvolvingGym._tt_execution_context(gym, tt_context) or {}),
                    "child_state_id": child.id,
                    "child_program_id": child.program_id,
                },
                parent_snapshot=tt_context,
            )
            events = list(update["events"])
            SingleTaskEvolvingGym._record_tt_sampler_events(gym, events)
            SingleTaskEvolvingGym._record_tt_execution_evidence_v2_child(
                gym,
                tt_context=tt_context,
                child_program_id=child.program_id,
                child_metrics={
                    "raw_score": reward,
                    "combined_score": reward,
                    "reward": reward,
                    "objective_value": reward,
                    "correctness": 1.0,
                    "paper_analysis_eligibility": True,
                    "legacy_coverage_ratio": 1.0,
                },
                outcome=update["outcome"],
                generated_state_id=child.id if update["outcome"] == "added" else None,
                generated_state=child if update["outcome"] == "added" else None,
                evaluation_status="completed",
                infrastructure_status="ok",
                error_type=None,
            )


def _record_failed_children(
    gym: SimpleNamespace,
    selected: list[TTState],
    *,
    skip: set[tuple[int, int]] | None = None,
) -> None:
    skipped = skip or set()
    sampling_count = int(gym._tt_execution.expected_rollouts_per_parent or 0)
    for parent_slot, parent in enumerate(selected):
        base_context = _selected_context(gym, parent)
        parent_selection_id = base_context["parent_selection_id"]
        gym._tt_execution.mark_selection(parent_selection_id, "realized")
        SingleTaskEvolvingGym._record_tt_execution_evidence_v2_selection_status(
            gym,
            parent_selection_id,
            "realized",
        )
        for child_index in range(sampling_count):
            if (parent_slot, child_index) in skipped:
                continue
            identity = gym._tt_execution.build_sample_metadata(
                base_context,
                child_index,
            )
            assert identity is not None
            SingleTaskEvolvingGym._record_tt_execution_evidence_v2_child(
                gym,
                tt_context={**base_context, **identity},
                child_program_id=None,
                child_metrics={},
                outcome="generation_failed",
                generated_state_id=None,
                evaluation_status="not_completed",
                infrastructure_status="generation_failed",
                error_type="SyntheticGenerationFailure",
            )


def _history_semantics(gym: SimpleNamespace) -> list[tuple]:
    return [
        (
            row["parent_state_id"],
            row["rollout_id"],
            row["Y_bundle_max"],
            tuple(row["finite_child_rewards"]),
            row["include_in_qhat_evidence"],
        )
        for row in gym._tt_sampler._ftba_bundle_records
    ]


def _extension_payload(extension) -> dict:
    return dict(extension.payload)


def test_memory_limit_is_noninfra_negative_evidence_with_consistent_reason(
    tmp_path,
):
    output_root = tmp_path / "recorded"
    gym = _make_puct_gym(
        tmp_path,
        label="memory_limit_evidence",
        parent_selector="puct_hard_lineage",
    )
    # Historical backend metadata remains readable in V2. This fixture injects
    # an already completed outcome; it never constructs the retired executor.
    gym.config.execution_backend = {
        "type": "local",
        "local": {
            "resource_policy": "bounded_python_v1",
            "max_tree_rss_mb": 8192,
        },
    }
    _begin(
        gym,
        output_root,
        0,
        "memory-limit-attempt",
        expected_rollouts_per_parent=1,
        requested_parent_batch_size=1,
    )
    parent = SingleTaskEvolvingGym._sample_tt_states(
        gym,
        1,
        lineage_blocking=True,
    )[0]
    base_context = _selected_context(gym, parent)
    identity = gym._tt_execution.build_sample_metadata(base_context, 0)
    assert identity is not None
    tt_context = {**base_context, **identity}
    child = Program(
        id="memory-limited-child",
        code="candidate code",
        language="python",
    )
    metrics = {
        "correctness": 0.0,
        "validity": 0.0,
        "reward": 0.0,
        "raw_score": None,
        "execution_telemetry_v1_max_tree_rss_mb": 8192.0,
        "execution_telemetry_v1_peak_tree_rss_mb": 8201.0,
        "execution_telemetry_v1_terminal_status_memory_limit_exceeded": 1.0,
    }
    artifacts = {"error_type": "execution_failed"}
    state_count_before = len(gym._tt_sampler._states)
    t_before = gym._tt_sampler._T
    n_before = gym._tt_sampler.get_visit_count(parent.id)

    update_status = SingleTaskEvolvingGym._tt_update_from_result(
        gym,
        tt_context,
        child,
        metrics,
        artifacts,
    )

    assert update_status == "rejected_recorded"
    assert len(gym._tt_sampler._states) == state_count_before
    assert gym._tt_sampler._T == t_before + 1
    assert gym._tt_sampler.get_visit_count(parent.id) == n_before + 1
    audit_payload = artifacts["tt_batch_audit"]
    assert audit_payload["rejection_reason"] == "correctness_nonpositive"
    assert audit_payload["error_type"] == "memory_limit_exceeded"
    ftba_record = gym._tt_sampler._ftba_bundle_records[-1]
    assert ftba_record["include_in_qhat_evidence"] is True
    assert ftba_record["infra_excluded"] is False

    sample = SimpleNamespace(
        metadata={"tt_context": tt_context},
        response="candidate response",
        response_length=2,
        reward={
            "reward": 0.0,
            "metrics": metrics,
            "artifacts": artifacts,
        },
    )
    artifact_root = gym._tt_execution_evidence_v2.artifact_root
    SingleTaskEvolvingGym.flush_tt_sampler_execution(
        gym,
        0,
        defer_evidence_completion=True,
    )
    assert SingleTaskEvolvingGym.write_tt_execution_evidence_v2_rollout(gym, all_data=[[sample]], train_data=[]) == str(artifact_root)

    reader = ExecutionEvidenceReader(artifact_root)
    outcome = next(reader.iter_child_attempts()).extensions[0].payload
    assert outcome["evaluation_metrics"][
        "execution_telemetry_v1_max_tree_rss_mb"
    ] == {"state": "finite", "value": 8192.0}
    assert outcome["evaluation_metrics"][
        "execution_telemetry_v1_peak_tree_rss_mb"
    ] == {"state": "finite", "value": 8201.0}
    assert outcome["operational"]["evaluation_status"] == "completed"
    assert outcome["operational"]["infrastructure_status"] == "ok"
    assert outcome["operational"]["error_type"] == {
        "state": "value",
        "value": "memory_limit_exceeded",
    }
    assert outcome["sampler_update"]["rejection_reason"] == (
        "correctness_nonpositive"
    )
    disposition = next(
        event
        for event in reader.iter_runtime_events()
        if event.event_type == "child_disposition"
    ).extensions[0].payload
    assert disposition["operational"]["error_type"] == {
        "state": "value",
        "value": "memory_limit_exceeded",
    }
    assert reader.manifest.run.provenance["evaluation_execution_backend"] == (
        gym.config.execution_backend
    )


@pytest.mark.parametrize("allocation_type", ["ranked_topk", "max"])
def test_v2_canary_is_noncausal_complete_and_preserves_full_actual_trace(
    tmp_path,
    allocation_type,
    monkeypatch,
):
    monkeypatch.setenv("TT_RUN_GIT_HASH", "b" * 40)
    monkeypatch.setenv("TT_LAUNCH_REPO_REVISION", "a" * 40)
    output_root = tmp_path / "recorded"
    sink_on = _make_gym(
        tmp_path,
        label=f"on_{allocation_type}",
        allocation_type=allocation_type,
        evidence_enabled=True,
    )
    sink_off = _make_gym(
        tmp_path,
        label=f"off_{allocation_type}",
        allocation_type=allocation_type,
        evidence_enabled=False,
    )
    first_attempt_id = f"{allocation_type}-attempt-0"
    for gym in (sink_on, sink_off):
        _begin(gym, output_root, 0, first_attempt_id)
    selected_on = SingleTaskEvolvingGym._sample_tt_states(
        sink_on,
        2,
        lineage_blocking=False,
    )
    selected_off = SingleTaskEvolvingGym._sample_tt_states(
        sink_off,
        2,
        lineage_blocking=False,
    )
    assert [state.id for state in selected_on] == [state.id for state in selected_off]
    assert sink_on.last_execution_snapshot == sink_off.last_execution_snapshot
    first_artifact = sink_on._tt_execution_evidence_v2.artifact_root
    assert all(
        "residual_before" not in row and "residual_after" not in row
        for row in sink_on.last_execution_snapshot["allocation_steps"]
    )

    _record_children(sink_on, selected_on, rollout_id=0, children_per_parent=2)
    _record_children(sink_off, selected_off, rollout_id=0, children_per_parent=2)
    assert _history_semantics(sink_on) == _history_semantics(sink_off)
    for gym in (sink_on, sink_off):
        SingleTaskEvolvingGym.flush_tt_sampler_execution(gym, 0)
    assert SingleTaskEvolvingGym.tt_evidence_status(sink_on)["state"] == "complete"

    reader = ExecutionEvidenceReader(first_artifact)
    assert reader.manifest.status is EvidenceStatus.COMPLETE
    from tools.tt_canonical_selector.verify import verify_artifact

    assert verify_artifact(first_artifact)["payload_count"] == 9
    assert reader.manifest.run.started_at_unix_s is None
    assert {
        "task",
        "family",
        "profile",
        "target_metric",
        "raw_score_source",
        "optimize_direction",
        "baseline_semantics",
        "model",
        "repo_git_hash",
        "launch_run_id",
        "launch_family",
        "launch_repo_revision",
        "launch_spec_hash",
        "launch_payload_hash",
        "launch_train_argv_hash",
        "evaluation_execution_backend",
        "schema_source",
    } == set(reader.manifest.run.provenance)
    assert reader.manifest.run.provenance["repo_git_hash"] == "b" * 40
    assert reader.manifest.run.provenance["launch_repo_revision"] == "a" * 40
    assert reader.manifest.run.provenance["evaluation_execution_backend"] is None
    assert next(reader.iter_attempts()).extensions[0].payload["started_at_unix_s"] > 0
    allocation_rows = list(reader.iter_allocation_steps())
    assert all(row.residual_before == () and row.residual_after == () for row in allocation_rows)
    import gzip

    with gzip.open(first_artifact / "allocation_steps.jsonl.gz", "rt") as stream:
        stored_steps = [json.loads(line)["record"] for line in stream]
    assert all(row["residual_before"] == [] and row["residual_after"] == [] for row in stored_steps)
    rows_by_slot = defaultdict(list)
    for row in allocation_rows:
        rows_by_slot[row.slot].append(row)
    assert sorted(rows_by_slot) == [0, 1]
    assert [row.slot_rank for row in rows_by_slot[0]] == ([1] if allocation_type == "ranked_topk" else [1, 2, 3])
    assert [row.slot_rank for row in rows_by_slot[1]] == ([1] if allocation_type == "ranked_topk" else [1, 2])
    assert len(list(reader.iter_parent_selections())) == 2
    for candidate in reader.iter_candidate_snapshots():
        assert len(candidate.attestations) == 1
        attestation = candidate.attestations[0]
        assert attestation.extension_type == "canonical_dft.candidate"
        assert attestation.schema_version == "v2"
        assert {
            "raw_score",
            "value_is_finite",
            "construction_hash",
            "code_hash",
            "dedup_key_type",
            "dedup_key_hash",
        }.isdisjoint(attestation.payload)
    event_payloads = [
        _extension_payload(event.extensions[0])
        for event in reader.iter_runtime_events()
    ]
    assert any(payload["event_category"] == "dropped" for payload in event_payloads)
    assert any(payload["event_category"] == "trimmed" for payload in event_payloads)
    for event in reader.iter_runtime_events():
        payload = event.extensions[0].payload
        if payload["subject_origin_child_attempt_scope"] == "local_attempt":
            assert any(
                reference.record_kind.value == "child_attempt"
                and reference.record_id
                == payload["subject_origin_child_attempt_id"]
                for reference in event.subject_references
            )
    generated_states = [state for state in reader.iter_states() if state.role.value == "generated"]
    assert len(generated_states) == 4
    assert len(
        [state for state in sink_on._tt_sampler.iter_states() if state.parent_state_id]
    ) == 1
    assert all(state.origin_child_attempt_scope == "local_attempt" for state in generated_states)
    first_final_memberships = {
        row.state_id: row
        for row in reader.iter_archive_memberships()
        if row.snapshot_phase == "attempt_final"
    }
    assert set(first_final_memberships) == {
        state.state_id for state in reader.iter_states()
    }
    assert sum(
        membership.present
        for state_id, membership in first_final_memberships.items()
        if state_id in {state.state_id for state in generated_states}
    ) == 1
    assert all(
        membership.archive_index_current is None
        for membership in first_final_memberships.values()
        if not membership.present
    )

    forbidden = {
        "audit_attempt_uuid",
        "candidate_state_id",
        "dft_source_rank",
        "q_dft",
        "selector_experiment_eligible",
        "selector_experiment_exclusion_reasons",
        "selected_state_id",
        "selector_slot",
        "paper_analysis_eligibility",
        "legacy_coverage_ratio",
    }
    for stream in (
        reader.iter_selection_batches(),
        reader.iter_candidate_snapshots(),
        reader.iter_allocation_steps(),
        reader.iter_parent_selections(),
        reader.iter_child_attempts(),
        reader.iter_runtime_events(),
    ):
        for record in stream:
            for extension in (
                getattr(record, "attestations", ())
                or getattr(record, "extensions", ())
            ):
                assert forbidden.isdisjoint(extension.payload)

    first_max_ordinal = max(sink_on._tt_execution_evidence_v2_insertion_indices.values())
    second_attempt_id = f"{allocation_type}-attempt-1"
    for gym in (sink_on, sink_off):
        _begin(gym, output_root, 1, second_attempt_id)
    second_on = SingleTaskEvolvingGym._sample_tt_states(
        sink_on,
        2,
        lineage_blocking=False,
    )
    second_off = SingleTaskEvolvingGym._sample_tt_states(
        sink_off,
        2,
        lineage_blocking=False,
    )
    assert [state.id for state in second_on] == [state.id for state in second_off]
    assert sink_on.last_execution_snapshot == sink_off.last_execution_snapshot
    assert any(
        row["quality_branch"] == "observed_reuse"
        for row in sink_on.last_execution_snapshot["candidate_snapshots"]
    )
    second_artifact = sink_on._tt_execution_evidence_v2.artifact_root
    _record_children(sink_on, second_on, rollout_id=1, children_per_parent=2)
    _record_children(sink_off, second_off, rollout_id=1, children_per_parent=2)
    later_ordinals = {
        state_id: ordinal
        for state_id, ordinal in sink_on._tt_execution_evidence_v2_insertion_indices.items()
        if state_id.startswith("r1_")
    }
    assert later_ordinals
    assert min(later_ordinals.values()) > first_max_ordinal
    assert _history_semantics(sink_on) == _history_semantics(sink_off)
    for gym in (sink_on, sink_off):
        SingleTaskEvolvingGym.flush_tt_sampler_execution(gym, 1)
    second_reader = ExecutionEvidenceReader(second_artifact)
    assert second_reader.manifest.status is EvidenceStatus.COMPLETE
    later_states = [
        state for state in second_reader.iter_states() if state.state_id.startswith("r1_")
    ]
    assert later_states
    later_memberships = {
        row.state_id: row
        for row in second_reader.iter_archive_memberships()
        if row.snapshot_phase == "attempt_final" and row.state_id.startswith("r1_")
    }
    assert set(later_memberships) == {state.state_id for state in later_states}
    assert all(
        "archive_index_current" not in state.extensions[0].payload
        for state in later_states
    )
    assert any(
        membership.present
        and state.insertion_ordinal > membership.archive_index_current
        for state in later_states
        for membership in (later_memberships[state.state_id],)
    )
    second_final_memberships = {
        row.state_id: row
        for row in second_reader.iter_archive_memberships()
        if row.snapshot_phase == "attempt_final"
    }
    r0_absent_state_ids = {
        state_id
        for state_id, membership in first_final_memberships.items()
        if not membership.present
    }
    assert r0_absent_state_ids
    assert all(
        not second_final_memberships[state_id].present
        and second_final_memberships[state_id].archive_index_current is None
        for state_id in r0_absent_state_ids
    )
    second_events = list(second_reader.iter_runtime_events())
    assert any(
        event.extensions[0].payload["subject_origin_child_attempt_scope"]
        == "prior_attempt"
        for event in second_events
    )
    for event in second_events:
        payload = event.extensions[0].payload
        if payload["subject_origin_child_attempt_scope"] == "prior_attempt":
            assert all(
                not (
                    reference.record_kind.value == "child_attempt"
                    and reference.record_id
                    == payload["subject_origin_child_attempt_id"]
                )
                for reference in event.subject_references
            )


def test_v2_full_source_pool_identity_and_trace_cover_all_candidates(
    tmp_path,
    monkeypatch,
):
    output_root = tmp_path / "recorded-full-source"
    gym = _make_gym(
        tmp_path,
        label="full_source_max",
        allocation_type="max",
        evidence_enabled=True,
    )
    gym.tt_total_rollouts = gym._tt_sampler.cfg.total_rollouts = 1
    gym.config.template_variables["PROBLEM_TYPE"] = "erdos_min_overlap"
    _begin(gym, output_root, 0, "full-source-attempt")
    selected = SingleTaskEvolvingGym._sample_tt_states(
        gym,
        2,
        lineage_blocking=False,
    )
    artifact_root = gym._tt_execution_evidence_v2.artifact_root
    _record_children(gym, selected, rollout_id=0, children_per_parent=2)
    session = gym._tt_execution_evidence_v2
    assert session is not None
    child_attempt_ids = sorted(session._child_attempt_ids)
    SingleTaskEvolvingGym.flush_tt_sampler_execution(
        gym, 0, defer_evidence_completion=True
    )
    samples = [
        SimpleNamespace(
            metadata={"tt_context": {"child_attempt_id": child_attempt_id}},
            response="",
            response_length=0,
            reward={"reward": 0.0, "metrics": {}, "artifacts": {}},
        )
        for child_attempt_id in child_attempt_ids
    ]
    assert SingleTaskEvolvingGym.write_tt_execution_evidence_v2_rollout(gym, all_data=[samples], train_data=[samples]) == str(artifact_root)

    reader = ExecutionEvidenceReader(artifact_root)
    reader.verify()
    reader.validate_semantics()
    pool = next(
        component
        for component in reader.manifest.run.components
        if component.kind.value == "pool_policy"
    )
    assert pool.component_id == "canonical_dft.full_source"
    assert dict(pool.configuration) == {
        "candidate_pool_policy": "full_source",
    }
    candidates = list(reader.iter_candidate_snapshots())
    assert len(candidates) == 3
    assert sorted(row.pool_rank for row in candidates) == [1, 2, 3]
    rows_by_slot = defaultdict(list)
    allocation_rows = list(reader.iter_allocation_steps())
    for row in allocation_rows:
        rows_by_slot[row.slot].append(row)
    assert {slot: len(rows) for slot, rows in rows_by_slot.items()} == {0: 3, 1: 2}

    from tools.tt_canonical_selector.derive import main as derive_main
    from tools.tt_canonical_selector.replay import main as replay_main

    source_dir = tmp_path / "portable-source"
    replay_main(
        [
            "pack",
            "--run",
            f"rep={artifact_root}",
            "--total-rollouts",
            "1",
            "--out-dir",
            str(source_dir),
        ]
    )
    audit_dir = tmp_path / "replay-audit"
    derive_main(
        [
            "replay",
            "--source-dir",
            str(source_dir),
            "--max-lambda-policy",
            'fixed={"type":"constant","value":1.0}',
            "--out-dir",
            str(audit_dir),
        ]
    )
    registry = json.loads((audit_dir / "run_registry.json").read_text())
    policy_by_profile = {
        row["profile_id"]: row["canonical_profile"]["candidate_pool_policy"]
        for row in registry["profiles"]
    }
    selection_sets = [
        json.loads(line)
        for line in (audit_dir / "selection_sets.jsonl").read_text().splitlines()
    ]
    assert {
        (policy_by_profile[row["evaluated_profile_id"]], row["candidate_pool_count"])
        for row in selection_sets
    } == {("full_source", 3)}
    trace_rows = [
        json.loads(line)
        for line in (audit_dir / "allocation_trace.jsonl").read_text().splitlines()
    ]
    trace_counts = defaultdict(int)
    for row in trace_rows:
        trace_counts[policy_by_profile[row["evaluated_profile_id"]]] += 1
    assert dict(trace_counts) == {"full_source": 7}

    incomplete_rows = [
        row
        for row in allocation_rows
        if not (row.slot == 0 and row.slot_rank == 3)
    ]
    monkeypatch.setattr(
        reader,
        "iter_allocation_steps",
        lambda: iter(incomplete_rows),
    )
    with pytest.raises(
        EvidenceContractError,
        match="dense remaining pool|row count disagrees",
    ):
        reader.validate_semantics()


@pytest.mark.parametrize(
    ("policy", "expected_weights"),
    [
        ({"type": "constant", "value": 0.5}, [0.5, 0.5]),
        ({"type": "reverse_centered_sigmoid_v1"}, [1.0, 0.0]),
    ],
    ids=["constant", "reverse-centered-sigmoid"],
)
def test_v2_writer_registry_online_v3_public_verify_end_to_end(tmp_path, policy, expected_weights):
    output_root = tmp_path / "recorded"
    gym = _make_gym(
        tmp_path,
        label="online_v3_end_to_end",
        allocation_type="max",
        evidence_enabled=True,
        lambda_policy=policy,
    )
    gym.tt_total_rollouts = 2
    gym._tt_sampler.cfg.total_rollouts = 2
    gym.config.template_variables["PROBLEM_TYPE"] = "erdos_min_overlap"
    attempt_roots: list[Path] = []

    for rollout_id in range(2):
        _begin(gym, output_root, rollout_id, f"e2e-attempt-{rollout_id}")
        selected = SingleTaskEvolvingGym._sample_tt_states(
            gym,
            2,
            lineage_blocking=False,
        )
        _record_children(gym, selected, rollout_id=rollout_id, children_per_parent=2)
        session = gym._tt_execution_evidence_v2
        assert session is not None
        attempt_root = session.artifact_root
        child_attempt_ids = sorted(session._child_attempt_ids)
        assert len(child_attempt_ids) == 4
        SingleTaskEvolvingGym.flush_tt_sampler_execution(
            gym,
            rollout_id,
            defer_evidence_completion=True,
        )
        samples = [
            SimpleNamespace(
                metadata={"tt_context": {"child_attempt_id": child_attempt_id}},
                response="",
                response_length=0,
                reward={"reward": 0.0, "metrics": {}, "artifacts": {}},
            )
            for child_attempt_id in child_attempt_ids
        ]
        assert SingleTaskEvolvingGym.write_tt_execution_evidence_v2_rollout(gym, all_data=[samples], train_data=[samples]) == str(attempt_root)
        attempt_roots.append(attempt_root)

    from openevolve.evolving_gym.execution_evidence_registry import (
        verify_execution_evidence_run,
    )
    from tools.tt_canonical_selector.derive import main as derive_main
    from tools.tt_canonical_selector.evidence import find_observed_attempt_dirs
    from tools.tt_canonical_selector.verify import verify_artifact

    run_root = output_root / "records" / "execution_evidence_v2"
    registry = verify_execution_evidence_run(run_root)
    assert registry.status == "complete"
    assert [row.rollout_id for row in registry.chosen_attempts] == [0, 1]
    assert find_observed_attempt_dirs(run_root, total_rollouts=2) == attempt_roots
    assert verify_artifact(run_root)["status"] == "verified"
    assert all(verify_artifact(path)["payload_count"] == 9 for path in attempt_roots)
    for path, expected_weight in zip(attempt_roots, expected_weights, strict=True):
        batch = next(ExecutionEvidenceReader(path).iter_selection_batches())
        attestation = next(
            ext.payload for ext in batch.attestations if ext.extension_type == "canonical_dft.selection_batch"
        )
        assert attestation["lambda_policy"] == policy
        assert attestation["effective_lambda"] == expected_weight

    derived = tmp_path / "online-v3"
    derive_main(
        [
            "online",
            "--run",
            f"v2={run_root}",
            "--total-rollouts",
            "2",
            "--raw-score-direction",
            "minimize",
            "--raw-score-thresholds",
            "10,9",
            "--out-dir",
            str(derived),
        ]
    )
    verified = verify_artifact(derived)
    assert verified["schema_version"] == "canonical_online_audit_v3"
    assert verified["status"] == "verified"
    rollout_summaries = [
        json.loads(line)
        for line in (derived / "online_rollout_summary.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(rollout_summaries) == 2
    assert all(
        row["source"][scope] == "full_attempt_ledger"
        for row in rollout_summaries
        for scope in (
            "attempt_fact_scope",
            "state_ledger_scope",
            "child_disposition_scope",
            "sampler_event_scope",
        )
    )
    assert all(
        result["eligible"] is True
        for row in rollout_summaries
        for result in row["offline_eligibility"].values()
    )


@pytest.mark.parametrize("field", ["residual_before", "residual_after"])
def test_puct_v2_rejects_nonempty_compact_residual_state(tmp_path, monkeypatch, field):
    gym = _make_puct_gym(tmp_path, label=field, parent_selector="puct_no_lineage")
    _begin(gym, tmp_path / "evidence", 0, "residual-attempt")
    session = gym._tt_execution_evidence_v2
    record = session.record_selection

    def record_corrupted(**kwargs):
        snapshot = kwargs["snapshot"]
        steps = [dict(row) for row in snapshot["allocation_steps"]]
        assert all("residual_before" not in row and "residual_after" not in row for row in steps)
        steps[0][field] = [{"feature_id": "retired", "residual": 0.5}]
        record(**{**kwargs, "snapshot": {**snapshot, "allocation_steps": steps}})

    monkeypatch.setattr(session, "record_selection", record_corrupted)
    assert len(gym._sample_tt_states(2, lineage_blocking=False)) == 2
    assert gym.tt_evidence_status() == {
        "state": "incomplete", "attempt_uuid": "residual-attempt",
        "reasons": ["selection_recording_failed"],
    }
    assert gym._tt_execution.active is True


def test_v2_sink_failure_marks_incomplete_without_changing_selection(tmp_path, monkeypatch):
    output_root = tmp_path / "recorded"
    sink_on = _make_gym(
        tmp_path,
        label="broken_sink",
        allocation_type="ranked_topk",
        evidence_enabled=True,
    )
    sink_off = _make_gym(
        tmp_path,
        label="no_sink",
        allocation_type="ranked_topk",
        evidence_enabled=False,
    )
    for gym in (sink_on, sink_off):
        _begin(gym, output_root, 0, "fixed-runtime-attempt")

    def fail_selection(**_kwargs):
        raise OSError("synthetic v2 sink failure")

    monkeypatch.setattr(sink_on._tt_execution_evidence_v2, "record_selection", fail_selection)
    selected_on = SingleTaskEvolvingGym._sample_tt_states(
        sink_on,
        2,
        lineage_blocking=False,
    )
    selected_off = SingleTaskEvolvingGym._sample_tt_states(
        sink_off,
        2,
        lineage_blocking=False,
    )
    assert [state.id for state in selected_on] == [state.id for state in selected_off]
    assert sink_on.last_execution_snapshot == sink_off.last_execution_snapshot
    assert SingleTaskEvolvingGym.tt_evidence_status(sink_on) == {
        "state": "incomplete",
        "attempt_uuid": "fixed-runtime-attempt",
        "reasons": ["selection_recording_failed"],
    }
    run_registry = json.loads(
        (
            output_root
            / "records"
            / "execution_evidence_v2"
            / "run_registry.json"
        ).read_text(encoding="utf-8")
    )
    assert run_registry["status"] == "incomplete"
    assert run_registry["attempts"][0]["status"] == "incomplete"
    assert run_registry["attempts"][0]["incomplete_reason"] == (
        "selection_recording_failed"
    )
    _record_children(sink_on, selected_on, rollout_id=0, children_per_parent=2)
    _record_children(sink_off, selected_off, rollout_id=0, children_per_parent=2)
    assert _history_semantics(sink_on) == _history_semantics(sink_off)


def test_v2_runtime_completion_publishes_complete_run_registry(tmp_path):
    output_root = tmp_path / "recorded"
    gym = _make_gym(
        tmp_path,
        label="complete_run_registry",
        allocation_type="ranked_topk",
        evidence_enabled=True,
    )
    gym.tt_total_rollouts = 1
    _begin(gym, output_root, 0, "complete-runtime-attempt")
    selected = SingleTaskEvolvingGym._sample_tt_states(
        gym,
        2,
        lineage_blocking=False,
    )
    _record_children(gym, selected, rollout_id=0, children_per_parent=2)
    SingleTaskEvolvingGym.flush_tt_sampler_execution(gym, 0)

    run_registry = json.loads(
        (
            output_root
            / "records"
            / "execution_evidence_v2"
            / "run_registry.json"
        ).read_text(encoding="utf-8")
    )
    assert run_registry["status"] == "complete"
    assert run_registry["completed_at_unix_s"] is not None
    assert run_registry["rollouts"] == [
        {
            "attempt_ids": ["complete-runtime-attempt"],
            "chosen_attempt_id": "complete-runtime-attempt",
            "latest_attempt_id": "complete-runtime-attempt",
            "rollout_id": 0,
            "status": "complete",
        }
    ]
    assert run_registry["attempts"][0]["attempt_index"] == 0
    assert run_registry["attempts"][0]["manifest_sha256"].startswith("sha256:")


def test_response_scorer_fallback_records_one_idempotent_infra_failed_child(
    tmp_path,
):
    output_root = tmp_path / "recorded"
    gym = _make_gym(
        tmp_path,
        label="response_scorer_fallback",
        allocation_type="ranked_topk",
        evidence_enabled=True,
    )
    gym._evaluation_semaphore = asyncio.Semaphore(1)
    _begin(gym, output_root, 0, "response-scorer-attempt")
    selected = SingleTaskEvolvingGym._sample_tt_states(
        gym,
        2,
        lineage_blocking=False,
    )
    base_context = _selected_context(gym, selected[0])
    first_identity = gym._tt_execution.build_sample_metadata(base_context, 0)
    assert first_identity is not None
    first_context = {**base_context, **first_identity}
    artifact_root = gym._tt_execution_evidence_v2.artifact_root

    def fail_before_scoring():
        raise RuntimeError("synthetic response_scorer failure")

    gym._full_codeblock_task = fail_before_scoring
    parent = Program(
        id=selected[0].program_id,
        code="parent code",
        language="python",
    )
    assert (
        asyncio.run(
            SingleTaskEvolvingGym.response_scorer(
                gym,
                "response",
                parent,
                first_context,
            )
        )
        is None
    )
    first_history = _history_semantics(gym)
    assert (
        asyncio.run(
            SingleTaskEvolvingGym.response_scorer(
                gym,
                "response",
                parent,
                first_context,
            )
        )
        is None
    )
    assert _history_semantics(gym) == first_history

    second_identity = gym._tt_execution.build_sample_metadata(base_context, 1)
    assert second_identity is not None
    second_context = {**base_context, **second_identity}
    SingleTaskEvolvingGym._record_tt_execution_evidence_v2_child(
        gym,
        tt_context=second_context,
        child_program_id="already-recorded-child",
        child_metrics={"reward": 1.0, "raw_score": 1.0},
        outcome="added",
        generated_state_id=None,
        evaluation_status="completed",
        infrastructure_status="ok",
        error_type=None,
    )
    before_existing_history = _history_semantics(gym)
    assert (
        asyncio.run(
            SingleTaskEvolvingGym.response_scorer(
                gym,
                "response",
                parent,
                second_context,
            )
        )
        is None
    )
    assert _history_semantics(gym) == before_existing_history

    SingleTaskEvolvingGym.abort_tt_execution_rollout(
        gym,
        rollout_id=0,
        reason="synthetic_test_complete",
    )
    reader = ExecutionEvidenceReader(artifact_root, require_complete=False)
    children = {
        child.child_attempt_id: child for child in reader.iter_child_attempts()
    }
    assert set(children) == {
        first_identity["child_attempt_id"],
        second_identity["child_attempt_id"],
    }
    assert children[first_identity["child_attempt_id"]].infrastructure_status == "failed"
    failed_extension = children[first_identity["child_attempt_id"]].extensions[0]
    assert failed_extension.extension_type == "tt.child_outcome"
    assert failed_extension.schema_version == "v3"
    assert failed_extension.payload["operational"]["error_type"] == {
        "state": "value",
        "value": "response_scorer_exception",
    }
    assert children[second_identity["child_attempt_id"]].infrastructure_status == "ok"
    failed_events = [
        event
        for event in reader.iter_runtime_events()
        if event.extensions[0].payload["event_reason"]
        == "failed_rollout_recorded"
    ]
    assert len(failed_events) == 1
    assert {
        reference.record_id for reference in failed_events[0].causal_references
    } >= {first_identity["child_attempt_id"]}


def test_v2_abort_finalizes_incomplete_without_aborting_runtime(tmp_path):
    output_root = tmp_path / "recorded"
    gym = _make_gym(
        tmp_path,
        label="aborted_attempt",
        allocation_type="ranked_topk",
        evidence_enabled=True,
    )
    _begin(gym, output_root, 0, "aborted-runtime-attempt")
    artifact_root = gym._tt_execution_evidence_v2.artifact_root

    assert (
        SingleTaskEvolvingGym.abort_tt_execution_rollout(
            gym,
            rollout_id=0,
            reason="synthetic_rollout_abort",
        )
        is None
    )

    assert gym._tt_execution.active is False
    assert gym._tt_execution_evidence_v2 is None
    assert SingleTaskEvolvingGym.tt_evidence_status(gym) == {
        "state": "incomplete",
        "attempt_uuid": "aborted-runtime-attempt",
        "reasons": ["synthetic_rollout_abort"],
    }
    reader = ExecutionEvidenceReader(
        artifact_root,
        require_complete=False,
    )
    assert reader.manifest.status is EvidenceStatus.INCOMPLETE
    assert reader.manifest.incomplete_reason == "synthetic_rollout_abort"


def test_v2_abort_records_resource_terminal_event_before_incomplete_seal(tmp_path):
    output_root = tmp_path / "recorded-terminal"
    gym = _make_gym(
        tmp_path,
        label="terminal_resource_event",
        allocation_type="ranked_topk",
        evidence_enabled=True,
    )
    _begin(gym, output_root, 0, "terminal-resource-attempt")
    artifact_root = gym._tt_execution_evidence_v2.artifact_root

    SingleTaskEvolvingGym.abort_tt_execution_rollout(
        gym,
        rollout_id=0,
        reason="resource_containment_fatal",
        terminal_event={
            "reason_code": "closure_unverified",
            "rollout_id": 0,
            "outer_tasks_drained": True,
            "pending_group_count": 0,
            "execution_scope_drained": True,
            "evaluation_executor_drained": True,
            "sglang_abort_succeeded": True,
            "sglang_abort_error": None,
            "drain_failure_reason": None,
            "scope_snapshot": {"active_supervisor_count": 0, "poisoned": True},
        },
    )

    reader = ExecutionEvidenceReader(artifact_root, require_complete=False)
    assert reader.manifest.status is EvidenceStatus.INCOMPLETE
    events = list(reader.iter_runtime_events())
    assert len(events) == 1
    assert events[0].event_type == "resource_containment_terminal"
    extensions = {extension.extension_type: extension for extension in events[0].extensions}
    terminal = extensions["tt.resource_containment"]
    assert terminal.schema_version == "v1"
    assert terminal.payload["reason_code"] == "closure_unverified"
    assert terminal.payload["outer_tasks_drained"] is True
    assert terminal.payload["pending_group_count"] == 0
    assert terminal.payload["evaluation_executor_drained"] is True
    assert terminal.payload["scope_snapshot"]["active_supervisor_count"] == 0


def test_v2_maps_all_seven_production_event_semantics_without_row_passthrough(tmp_path):
    output_root = tmp_path / "recorded"
    gym = _make_gym(
        tmp_path,
        label="event_mapping",
        allocation_type="ranked_topk",
        evidence_enabled=True,
    )
    _begin(gym, output_root, 0, "event-mapping-attempt")
    selected = SingleTaskEvolvingGym._sample_tt_states(
        gym,
        2,
        lineage_blocking=False,
    )
    _record_failed_children(gym, selected)
    session = gym._tt_execution_evidence_v2
    assert session is not None
    artifact_root = session.artifact_root
    event_specs = (
        ("puct_stats_updated", "valued_child_stats_update", "update"),
        ("puct_stats_updated", "failed_rollout_recorded", "failed_rollout"),
        ("inserted", "inserted", "update"),
        ("rejected", "duplicate_reject", "update"),
        ("rejected", "task_filter_reject", "update"),
        ("dropped", "topk_per_parent_flush", "flush"),
        ("trimmed", "global_buffer_trim", "flush"),
    )
    session.record_events(
        [
            {
                "event_category": category,
                "event_reason": reason,
                "event_stage": stage,
                "subject_state_id": "initial_a",
                "subject_program_id": "program_initial_a",
                "buffer_entry_phase": "flush" if stage == "flush" else "post_insert",
                "topk_update_semantics": None,
                "paper_analysis_eligibility": True,
                "legacy_coverage_ratio": 1.0,
            }
            for category, reason, stage in event_specs
        ]
    )
    assert SingleTaskEvolvingGym._complete_tt_execution_evidence_v2(gym) is not None
    gym._tt_execution.complete()

    reader = ExecutionEvidenceReader(artifact_root)
    events = list(reader.iter_runtime_events())
    assert [event.event_type for event in events] == [spec[0] for spec in event_specs]
    assert [event.extensions[0].payload["event_reason"] for event in events] == [
        spec[1] for spec in event_specs
    ]
    for event in events:
        payload = event.extensions[0].payload
        assert "paper_analysis_eligibility" not in payload
        assert "legacy_coverage_ratio" not in payload
        assert event.causal_references == ()
        assert {reference.record_kind.value for reference in event.subject_references} == {
            "state"
        }


def test_v2_keeps_generated_fact_when_state_is_removed_before_sink_snapshot(tmp_path):
    output_root = tmp_path / "recorded"
    gym = _make_gym(
        tmp_path,
        label="immediate_trim",
        allocation_type="ranked_topk",
        evidence_enabled=True,
    )
    _begin(gym, output_root, 0, "immediate-trim-attempt")
    selected = SingleTaskEvolvingGym._sample_tt_states(
        gym,
        2,
        lineage_blocking=False,
    )
    parent = selected[0]
    base_context = _selected_context(gym, parent)
    parent_selection_id = base_context["parent_selection_id"]
    gym._tt_execution.mark_selection(parent_selection_id, "realized")
    SingleTaskEvolvingGym._record_tt_execution_evidence_v2_selection_status(
        gym,
        parent_selection_id,
        "realized",
    )
    identity = gym._tt_execution.build_sample_metadata(base_context, 0)
    assert identity is not None
    tt_context = {**base_context, **identity}
    child = TTState(
        id="immediately_trimmed_child",
        program_id="program_immediately_trimmed_child",
        parent_state_id=parent.id,
        timestep=parent.timestep + 1,
        value=9.0,
        raw_score=9.0,
        code="child code",
        construction=["immediately_trimmed_child"],
        parent_values=[parent.value],
        metadata={
            "sampler_reward": 9.0,
            "selection_batch_id": identity["selection_batch_id"],
            "parent_selection_id": identity["parent_selection_id"],
            "child_attempt_id": identity["child_attempt_id"],
        },
    )
    update = gym._tt_sampler.update_with_context(
        child,
        parent.id,
        save=False,
        execution_context={
            **(SingleTaskEvolvingGym._tt_execution_context(gym, tt_context) or {}),
            "child_state_id": child.id,
        },
        parent_snapshot=tt_context,
    )
    assert update["outcome"] == "added"
    SingleTaskEvolvingGym._record_tt_sampler_events(gym, list(update["events"]))
    assert child.id in gym._tt_execution_evidence_v2_insertion_indices
    inserted_ordinal = gym._tt_execution_evidence_v2_insertion_indices[child.id]
    assert inserted_ordinal >= 0
    with gym._tt_sampler._lock:
        gym._tt_sampler._states = [
            state for state in gym._tt_sampler._states if state.id != child.id
        ]
    assert all(
        row["state_id"] != child.id
        for row in gym._tt_sampler.execution_state_snapshot()
    )
    SingleTaskEvolvingGym._record_tt_execution_evidence_v2_child(
        gym,
        tt_context=tt_context,
        child_program_id=child.program_id,
        child_metrics={
            "raw_score": 9.0,
            "reward": 9.0,
            "objective_value": 9.0,
            "correctness": 1.0,
        },
        outcome="added",
        generated_state_id=child.id,
        evaluation_status="completed",
        infrastructure_status="ok",
        error_type=None,
        generated_state=child,
    )
    _record_failed_children(gym, selected, skip={(0, 0)})
    artifact_root = gym._tt_execution_evidence_v2.artifact_root
    assert SingleTaskEvolvingGym._complete_tt_execution_evidence_v2(gym) is not None
    reader = ExecutionEvidenceReader(artifact_root)
    generated = {state.state_id: state for state in reader.iter_states()}
    assert generated[child.id].origin_child_attempt_id == identity["child_attempt_id"]
    assert "archive_index_current" not in generated[child.id].extensions[0].payload
    final_membership = next(
        membership
        for membership in reader.iter_archive_memberships()
        if membership.snapshot_phase == "attempt_final"
        and membership.state_id == child.id
    )
    assert final_membership.present is False
    assert final_membership.archive_index_current is None
    from tools.tt_canonical_selector.execution_evidence_adapter import (
        ExecutionEvidenceV2Adapter,
    )

    canonical_adapter = ExecutionEvidenceV2Adapter.from_path(artifact_root)
    canonical_state = next(
        row
        for row in canonical_adapter.iter_state_facts()
        if row.state_id == child.id
    )
    canonical_membership = next(
        row
        for row in canonical_adapter.iter_archive_membership_facts()
        if row.snapshot_phase == "attempt_final" and row.state_id == child.id
    )
    assert canonical_state.insertion_ordinal >= 0
    assert canonical_state.insertion_ordinal == inserted_ordinal
    assert canonical_state.state_contract_version == "immutable_v2"
    assert canonical_membership.present is False
    assert canonical_membership.archive_index_current is None
    child_rows = list(reader.iter_child_attempts())
    assert child_rows[0].generated_state_id == child.id


def test_v2_generated_state_without_inserted_ordinal_fails_closed(tmp_path):
    gym = _make_gym(
        tmp_path,
        label="missing_insert_ordinal",
        allocation_type="ranked_topk",
        evidence_enabled=True,
    )
    _begin(gym, tmp_path / "recorded", 0, "missing-insert-ordinal-attempt")
    parent = SingleTaskEvolvingGym._sample_tt_states(
        gym,
        1,
        lineage_blocking=False,
    )[0]
    uninserted = TTState(
        id="uninserted_generated_state",
        program_id="uninserted_generated_program",
        parent_state_id=parent.id,
        timestep=parent.timestep + 1,
        value=1.0,
        raw_score=1.0,
        code="uninserted code",
        construction=["uninserted"],
        parent_values=[parent.value],
    )
    row = gym._tt_sampler.execution_state_fact(uninserted)
    assert row["archive_index_current"] is None
    with pytest.raises(
        EvidenceContractError,
        match="lacks exact insertion provenance",
    ):
        gym._tt_execution_evidence_v2.sync_states([row])


def test_v2_child_outcome_preserves_typed_metric_and_transient_proposal_facts(
    tmp_path,
):
    output_root = tmp_path / "recorded"
    gym = _make_gym(
        tmp_path,
        label="typed_child",
        allocation_type="ranked_topk",
        evidence_enabled=True,
    )
    _begin(
        gym,
        output_root,
        0,
        "typed-child-attempt",
    )
    parent = SingleTaskEvolvingGym._sample_tt_states(
        gym,
        1,
        lineage_blocking=False,
    )[0]
    base_context = _selected_context(gym, parent)
    identity = gym._tt_execution.build_sample_metadata(base_context, 0)
    assert identity is not None
    proposed = TTState(
        id="transient-proposal",
        program_id="program-transient-proposal",
        parent_state_id=parent.id,
        timestep=parent.timestep + 1,
        value=2.5,
        raw_score=2.5,
        code="transient code",
        construction=["transient"],
        parent_values=[parent.value],
    )
    artifact_root = gym._tt_execution_evidence_v2.artifact_root
    SingleTaskEvolvingGym._record_tt_execution_evidence_v2_child(
        gym,
        tt_context={**base_context, **identity},
        child_program_id=proposed.program_id,
        child_metrics={
            "correctness": 0.25,
            "raw_score": None,
            "combined_score": float("inf"),
            "program_exit_code": 17,
            "task_specific_metric": float("-inf"),
            "paper_analysis_eligibility": True,
        },
        outcome="not_added_duplicate",
        generated_state_id=None,
        evaluation_status="completed",
        infrastructure_status="ok",
        error_type=None,
        proposed_state=proposed,
        timeout=False,
        update_status="update_attempted:not_added_duplicate",
        rejection_reason="not_added_duplicate",
        entered_parent_buffer=False,
    )
    second_identity = gym._tt_execution.build_sample_metadata(base_context, 1)
    assert second_identity is not None
    SingleTaskEvolvingGym._record_tt_execution_evidence_v2_child(
        gym,
        tt_context={**base_context, **second_identity},
        child_program_id=None,
        child_metrics={},
        outcome="generation_failed",
        generated_state_id=None,
        evaluation_status="not_completed",
        infrastructure_status="generation_failed",
        error_type="SyntheticGenerationFailure",
    )
    assert SingleTaskEvolvingGym._complete_tt_execution_evidence_v2(gym) is not None

    child = next(ExecutionEvidenceReader(artifact_root).iter_child_attempts())
    assert len(child.extensions) == 1
    typed = child.extensions[0]
    assert typed.extension_type == "tt.child_outcome"
    assert typed.schema_version == "v3"
    assert child.correctness is True
    assert typed.payload["numeric_correctness"] == {
        "state": "finite",
        "value": 0.25,
    }
    metrics = typed.payload["evaluation_metrics"]
    assert metrics["raw_score"] == {"state": "null", "value": None}
    assert metrics["combined_score"] == {
        "state": "nonfinite",
        "value": "nonfinite:positive_infinity",
    }
    assert metrics["task_specific_metric"] == {
        "state": "nonfinite",
        "value": "nonfinite:negative_infinity",
    }
    assert "reward" not in metrics
    assert "paper_analysis_eligibility" not in metrics
    proposal = typed.payload["sampler_update"]["proposed_state"]
    assert proposal["state_id"] == proposed.id
    assert proposal["dedup_key_type"] == "construction"
    assert proposal["dedup_key_hash"].startswith("sha256:")
    assert all(
        state.state_id != proposed.id
        for state in ExecutionEvidenceReader(artifact_root).iter_states()
    )


def test_v2_run_contract_records_runtime_update_configuration_mutations(tmp_path):
    output_root = tmp_path / "recorded"
    gym = _make_gym(
        tmp_path,
        label="runtime_config",
        allocation_type="ranked_topk",
        evidence_enabled=True,
    )
    sampler = gym._tt_sampler
    sampler.cfg.topk_children = 0
    sampler.cfg.max_buffer_size = 100
    for parent_index, parent in enumerate(sampler._initial_states[:2]):
        for index in range(9):
            child_id = f"load-child-{parent_index}-{index}"
            child = TTState(
                id=child_id, program_id=child_id, parent_state_id=parent.id,
                timestep=1, value=float(10 * parent_index + index),
                raw_score=float(10 * parent_index + index), code=child_id,
                construction=[child_id],
            )
            sampler.update(child, parent.id, save=False)
    sampler.flush()
    gym._tt_sampler = TTStateSampler(
        replace(sampler.cfg, topk_children=7, max_buffer_size=11)
    )
    loaded = gym._tt_sampler.execution_evidence_fresh_only_manifest_fields()
    assert loaded["load_time_topk_drop_count"] == 4
    assert loaded["load_time_global_trim_drop_count"] == 6
    gym.config.database = SimpleNamespace(
        migration_enabled=False,
        migration_rate=0.25,
        migration_interval=13,
        num_islands=4,
    )
    _begin(gym, output_root, 0, "runtime-config-attempt")
    session = gym._tt_execution_evidence_v2
    assert session is not None
    manifest = json.loads((session.artifact_root / "manifest.json").read_text())
    run = manifest["run"]
    assert run["configuration"]["topk_children"] == 7
    assert run["configuration"]["max_buffer_size"] == 11
    assert run["configuration"]["resume_sampler_state_loaded"] is True
    runtime = next(
        component
        for component in run["components"]
        if component["kind"] == "runtime_update_policy"
    )
    config = runtime["configuration"]
    assert runtime["version"] == "v2"
    assert config["database_migration_enabled"] is False
    assert config["database_migration_rate"] == 0.25
    assert config["database_migration_interval"] == 13
    assert config["database_num_islands"] == 4
    assert config["load_time_topk_drop_count"] == 4
    assert config["load_time_global_trim_drop_count"] == 6
    assert (
        config["failure_raw_score_semantics"]
        == "correctness_nonpositive_raw_score_null"
    )
    assert (
        config["state_code_storage_semantics"]
        == "unfenced_tt_state_code_executable_program_code"
    )
    assert config["timestep_semantics"] == "parent_timestep_plus_one_depth_counter"
    assert (
        config["sampler_value_semantics"]
        == "raw_score_if_maximize_else_negated_raw_score"
    )
    for key in (
        "dedup_semantics_id",
        "lineage_semantics_id",
        "metric_semantics_id",
        "state_semantics_id",
        "timestep_semantics_id",
        "topk_semantics_id",
        "trim_semantics_id",
        "value_semantics_id",
    ):
        assert isinstance(config[key], str) and config[key]
    SingleTaskEvolvingGym.abort_tt_execution_rollout(
        gym,
        rollout_id=0,
        reason="runtime_config_contract_inspected",
    )
    # Loading predates this execution attempt; its pruning is provenance,
    # not a runtime event generated by the new attempt.
    reader = ExecutionEvidenceReader(session.artifact_root, require_complete=False)
    assert list(reader.iter_runtime_events()) == []


def test_v2_caught_evaluator_failure_can_complete_with_zero_training_reward(tmp_path):
    output_root = tmp_path / "recorded"
    gym = _make_puct_gym(tmp_path, label="infra-zero", parent_selector="puct_hard_lineage")
    _begin(gym, output_root, 0, "infra-zero-attempt", expected_rollouts_per_parent=1,
           requested_parent_batch_size=1)
    parent = gym._sample_tt_states(1, lineage_blocking=True)[0]
    context = _selected_context(gym, parent)
    identity = gym._tt_execution.build_sample_metadata(context, 0)
    assert identity is not None
    context.update(identity)
    child = Program(id="infra-child", code="candidate code", metrics={"reward": 3.0})
    metrics = {"correctness": 1.0, "validity": 1.0, "reward": 3.0, "raw_score": 3.0,
               "combined_score": 3.0, "rl_normalized_reward": 3.0}
    artifacts = {"infrastructure_status": "failed", "error_type": "ahc_worker_unavailable"}
    t_before = gym._tt_sampler._T
    n_before = gym._tt_sampler.get_visit_count(parent.id)
    states_before = [state.id for state in gym._tt_sampler._states]

    assert gym._tt_update_from_result(context, child, metrics, artifacts) == "rejected_recorded"
    assert metrics == {"correctness": 0.0, "validity": 0.0, "reward": 0.0, "raw_score": None}
    assert child.metrics == metrics
    assert gym._tt_sampler._T == t_before + 1
    assert gym._tt_sampler.get_visit_count(parent.id) == n_before + 1
    assert [state.id for state in gym._tt_sampler._states] == states_before
    sample = SimpleNamespace(
        metadata={"tt_context": context}, response="candidate response", response_length=2,
        reward={"reward": 0.0, "metrics": metrics, "artifacts": artifacts},
    )
    artifact_root = gym._tt_execution_evidence_v2.artifact_root
    gym.flush_tt_sampler_execution(0, defer_evidence_completion=True)
    assert gym.write_tt_execution_evidence_v2_rollout(all_data=[[sample]], train_data=[[sample]]) == str(artifact_root)

    # The evidence contract must allow an operational failure to be a completed
    # failed rollout and a zero-reward training sample without inventing raw=0.
    reader = ExecutionEvidenceReader(artifact_root)
    outcome = next(reader.iter_child_attempts())
    assert outcome.infrastructure_status == "failed"
    assert outcome.evaluation_status == "not_completed"
    payload = outcome.extensions[0].payload
    assert payload["evaluation_metrics"]["raw_score"] == {"state": "null", "value": None}
    assert payload["sampler_update"]["entered_parent_buffer"] is False
    disposition = next(event for event in reader.iter_runtime_events() if event.event_type == "child_disposition")
    payload = disposition.extensions[0].payload
    assert payload["entered_train_batch"] is True
    assert payload["train_reward"] == {"state": "finite", "value": 0.0}
    assert payload["operational"]["error_type"] == {"state": "value", "value": "ahc_worker_unavailable"}


@pytest.mark.parametrize(
    "scenario",
    ["all_wrong", "mixed", "valid_zero", "duplicate", "filtered", "infra", "pruned",
     "partial_valid", "partial_invalid", "partial_zero", "partial_mixed"],
)
def test_v2_adapter_matches_live_dft_rewards_across_two_rollouts(tmp_path, scenario):
    from tools.tt_canonical_selector.common import profile_id
    from tools.tt_canonical_selector.derive import (
        _bundle_history, _online_fingerprint_source_contract, _online_profile,
        main as derive_main,
    )
    from tools.tt_canonical_selector.evidence import load_observed_attempt

    gym = _make_gym(tmp_path, label=scenario, allocation_type="max", evidence_enabled=True)
    gym.tt_total_rollouts = gym._tt_sampler.cfg.total_rollouts = 2
    gym._tt_sampler.cfg.max_buffer_size = 3 if scenario == "pruned" else 100
    gym._tt_sampler.cfg.topk_children = 0
    gym.config.template_variables["PROBLEM_TYPE"] = "erdos_min_overlap"
    sampling_count = 4 if scenario == "partial_mixed" else 2
    gym.tt_dft_r_target = gym._tt_sampler.cfg.dft_r_target = sampling_count
    output_root = tmp_path / "recorded"
    attempts = []
    statuses = []
    for rollout_id in range(2):
        _begin(
            gym, output_root, rollout_id, f"reward-contract-{rollout_id}",
            expected_rollouts_per_parent=sampling_count,
        )
        parents = gym._sample_tt_states(2, lineage_blocking=False)
        groups = []
        for slot, parent in enumerate(parents):
            base = _selected_context(gym, parent)
            group = []
            for index in range(sampling_count):
                context = {**base, **gym._tt_execution.build_sample_metadata(base, index)}
                wrong = (
                    scenario == "all_wrong" or (scenario == "mixed" and index == 1)
                    or (scenario == "partial_invalid" and index == 0)
                    or (scenario == "partial_mixed" and index == 2)
                )
                valid_zero = scenario in {"valid_zero", "partial_zero"} or (
                    scenario == "partial_mixed" and index == 1
                )
                reward = 0.0 if wrong or valid_zero else float(slot + index + 1)
                metrics = {
                    "correctness": 0.0 if wrong else 1.0,
                    "validity": 0.0 if wrong else 1.0,
                    "reward": reward,
                    "raw_score": None if wrong else reward,
                }
                construction = (
                    list(parent.construction) if scenario == "duplicate" else
                    [0.0] * 1001 if scenario == "filtered" else
                    [rollout_id, slot, index, reward]
                )
                artifacts = {"current_solution": {"data": [construction]}}
                infrastructure_failed = (
                    scenario == "infra"
                    or (scenario in {"partial_valid", "partial_invalid", "partial_zero"} and index == 1)
                    or (scenario == "partial_mixed" and index == 3)
                )
                if infrastructure_failed:
                    artifacts.update(infrastructure_status="failed", error_type="worker_unavailable")
                status = gym._tt_update_from_result(
                    context,
                    Program(id=f"program-{rollout_id}-{slot}-{index}", code="candidate"),
                    metrics, artifacts, sampler_save=False,
                )
                statuses.append(status)
                group.append(SimpleNamespace(
                    metadata={"tt_context": context}, response="candidate", response_length=1,
                    reward={"reward": metrics["reward"], "metrics": metrics, "artifacts": artifacts},
                ))
            groups.append(group)
        leaf = gym._tt_execution_evidence_v2.artifact_root
        gym.flush_tt_sampler_execution(rollout_id, defer_evidence_completion=True)
        assert gym.write_tt_execution_evidence_v2_rollout(all_data=groups, train_data=groups) == str(leaf)
        attempt = load_observed_attempt(leaf)
        attempts.append(attempt)
        assert attempt.manifest["history_observation_policy"] == "retain_completed_observations_v1"
        assert attempt.manifest["r_target"] == sampling_count
        old_attempt = replace(
            attempt,
            manifest={**attempt.manifest, "history_observation_policy": "exclude_any_infra_v1"},
        )
        old_profile = _online_profile(old_attempt, total_rollouts=2)
        new_profile = _online_profile(attempt, total_rollouts=2)
        assert "history_observation_policy" not in old_profile
        assert new_profile["history_observation_policy"] == "retain_completed_observations_v1"
        assert profile_id(old_profile) != profile_id(new_profile)
        old_contract = _online_fingerprint_source_contract(old_attempt, total_rollouts=2)
        new_contract = _online_fingerprint_source_contract(attempt, total_rollouts=2)
        assert "history_observation_policy" not in old_contract
        assert new_contract["history_observation_policy"] == "retain_completed_observations_v1"
        assert old_contract != new_contract
        for child in attempt.children:
            live = gym._tt_sampler._ftba_child_outcome_by_id[child["child_attempt_id"]]
            assert child["sampler_reward"] == live["sampler_reward"]
            assert child["sampler_reward_is_finite"] == live["sampler_reward_is_finite"]
            assert child["infra_excluded"] == live["infra_dominated"]
            # Training disposition remains independent of sampler eligibility.
            assert child["train_reward_observation"]["value"] == child["archived_sampler_reward"]
            if scenario in {"all_wrong", "infra"}:
                assert child["sampler_reward"] is None
                assert child["train_reward_observation"]["value"] == 0.0
            elif scenario == "valid_zero":
                assert child["sampler_reward"] == 0.0
            elif scenario in {"duplicate", "filtered"}:
                assert child["child_outcome_sampler_update"]["entered_parent_buffer"] is False
                assert child["sampler_reward"] is not None
        reasons = {event["event_reason"] for event in attempt.events}
        if scenario == "duplicate":
            assert "duplicate_reject" in reasons
            assert "task_filter_reject" not in reasons
        elif scenario == "filtered":
            assert "task_filter_reject" in reasons
            assert "duplicate_reject" not in reasons
        reconstructed = {
            (bundle.rollout_id, bundle.parent_state_id): (bundle.finite_child_rewards, bundle.infra_excluded)
            for bundle in _bundle_history(attempts)
        }
        live_bundles = {
            (bundle["rollout_id"], bundle["parent_state_id"]):
            (tuple(bundle["finite_child_rewards"]), bundle["infra_excluded"])
            for bundle in gym._tt_sampler._ftba_bundle_records
        }
        assert reconstructed == live_bundles
        for bundle in gym._tt_sampler._ftba_bundle_records:
            assert bundle["expected_rollouts_per_parent"] == sampling_count
            if scenario.startswith("partial_"):
                assert bundle["infra_excluded"] is False
                assert bundle["infra_child_count"] == 1
                assert bundle["completed_child_count"] == sampling_count - 1
                assert bundle["partial_observed_bundle"] is True
                assert len(bundle["finite_child_rewards"]) == (
                    0 if scenario == "partial_invalid" else
                    2 if scenario == "partial_mixed" else 1
                )
            elif scenario == "infra":
                assert bundle["infra_excluded"] is True
    if scenario in {"duplicate", "filtered"}:
        assert set(statuses) == {"update_attempted:not_added_filter"}
    elif scenario == "pruned":
        assert set(statuses) == {"update_attempted:added"}
        assert {state.id for state in gym._tt_sampler._states} == {"initial_a", "initial_b", "initial_c"}
    # Recompute the next selection from public evidence, including quality and
    # allocation traces; the all-wrong regression previously changed its winner.
    derive_main([
        "online", "--run", f"observed={output_root / 'records' / 'execution_evidence_v2'}",
        "--total-rollouts", "2", "--raw-score-direction", "maximize",
        "--raw-score-thresholds", "0,10", "--out-dir", str(tmp_path / "derived"),
    ])
    parent_bundles = [
        json.loads(line)
        for line in (tmp_path / "derived" / "parent_bundles.jsonl").read_text().splitlines()
    ]
    calibration = [
        json.loads(line)
        for line in (tmp_path / "derived" / "quality_outcome_calibration.jsonl").read_text().splitlines()
    ]
    if scenario.startswith("partial_"):
        assert all(row["infra_error_count"] == 1 for row in parent_bundles)
        assert all(row["infra_excluded"] is False for row in parent_bundles + calibration)
        assert all(row["expected_child_count"] == sampling_count for row in parent_bundles + calibration)
        expected_reference_count = (
            0 if scenario == "partial_invalid" else
            4 if scenario == "partial_mixed" else 2
        )
        assert {
            row["reference_child_reward_count"] for row in calibration if row["rollout_id"] == 1
        } == {expected_reference_count}
        if scenario == "partial_invalid":
            assert all(row["outcome_status"] == "negative_no_finite" for row in calibration)
            assert all(row["u_next"] == 0.0 for row in calibration)
    elif scenario == "infra":
        assert all(row["infra_error_count"] == sampling_count for row in parent_bundles)
        assert all(row["infra_excluded"] is True for row in parent_bundles + calibration)


@pytest.mark.parametrize("policy", [None, "exclude_any_infra_v1", "retain_completed_observations_v1"])
@pytest.mark.parametrize("observed_reward", [None, 0.0, 2.0])
def test_bundle_history_preserves_recorded_observation_policy(policy, observed_reward):
    from tools.tt_canonical_selector.derive import _bundle_history

    manifest = {"run_id": "policy-run", "rollout_id": 0, "r_target": 2}
    if policy is not None:
        manifest["history_observation_policy"] = policy
    children = tuple(
        {
            "child_attempt_id": f"child-{index}", "parent_selection_id": "selection",
            "parent_state_id": "parent", "rollout_idx_within_parent": index,
            "sampler_reward": observed_reward if index == 0 else None,
            "sampler_reward_is_finite": observed_reward is not None and index == 0,
            "evaluation_completed": index == 0, "infra_excluded": index == 1,
        }
        for index in range(2)
    )
    attempt = SimpleNamespace(
        path=Path("policy-fixture"), manifest=manifest, children=children,
        selectors=({"parent_selection_id": "selection", "selected_state_id": "parent"},),
    )
    bundle, = _bundle_history([attempt])
    assert bundle.expected_rollouts_per_parent == 2
    assert bundle.finite_child_rewards == (() if observed_reward is None else (observed_reward,))
    assert bundle.infra_excluded is (policy != "retain_completed_observations_v1")


def test_bundle_history_rejects_unknown_and_changing_policies():
    from tools.tt_canonical_selector.common import CanonicalSelectorError
    from tools.tt_canonical_selector.derive import _bundle_history

    def attempt(policy):
        return SimpleNamespace(
            path=Path("policy-fixture"), children=(), selectors=(),
            manifest={"run_id": "same-run", "rollout_id": 0, "history_observation_policy": policy},
        )

    with pytest.raises(CanonicalSelectorError, match="unsupported history observation policy"):
        _bundle_history([attempt("unknown-policy")])
    with pytest.raises(CanonicalSelectorError, match="changes within run"):
        _bundle_history([attempt("exclude_any_infra_v1"), attempt("retain_completed_observations_v1")])


def test_v2_deferred_finalize_records_response_training_and_operational_disposition(
    tmp_path,
):
    output_root = tmp_path / "recorded"
    gym = _make_gym(
        tmp_path,
        label="deferred_disposition",
        allocation_type="ranked_topk",
        evidence_enabled=True,
    )
    _begin(
        gym,
        output_root,
        0,
        "deferred-disposition-attempt",
        requested_parent_batch_size=1,
    )
    parent = SingleTaskEvolvingGym._sample_tt_states(
        gym,
        1,
        lineage_blocking=False,
    )[0]
    base_context = _selected_context(gym, parent)
    identity = gym._tt_execution.build_sample_metadata(base_context, 0)
    assert identity is not None
    tt_context = {**base_context, **identity}
    SingleTaskEvolvingGym._record_tt_execution_evidence_v2_child(
        gym,
        tt_context=tt_context,
        child_program_id="disposition-child",
        child_metrics={"reward": 1.0, "raw_score": 1.0, "correctness": 1.0},
        outcome="added",
        generated_state_id=None,
        evaluation_status="completed",
        infrastructure_status="ok",
        error_type=None,
        update_status="update_attempted:added",
        entered_parent_buffer=True,
    )
    second_identity = gym._tt_execution.build_sample_metadata(base_context, 1)
    assert second_identity is not None
    second_context = {**base_context, **second_identity}
    SingleTaskEvolvingGym._record_tt_execution_evidence_v2_child(
        gym,
        tt_context=second_context,
        child_program_id=None,
        child_metrics={},
        outcome="generation_failed",
        generated_state_id=None,
        evaluation_status="not_completed",
        infrastructure_status="generation_failed",
        error_type="SyntheticGenerationFailure",
    )
    artifact_root = gym._tt_execution_evidence_v2.artifact_root
    SingleTaskEvolvingGym.flush_tt_sampler_execution(
        gym,
        0,
        defer_evidence_completion=True,
    )
    assert gym._tt_execution_evidence_v2 is not None
    sample = SimpleNamespace(
        metadata={
            "tt_context": tt_context,
            "tt_response_cap_truncated": True,
            "tt_batch_audit_result": {
                "tt_update_status": "update_attempted:added",
                "sampler_outcome_immediate": "added",
                "entered_parent_buffer_immediate": True,
                "child_state_id": "generated-child",
                "infra_error_phase": None,
            },
        },
        response="candidate response",
        response_length=23,
        reward={
            "reward": 0.75,
            "metrics": {"program_exit_code": 9},
            "artifacts": {"timeout": True, "error_type": "worker_timeout"},
        },
    )
    dropped_sample = SimpleNamespace(
        metadata={"tt_context": second_context},
        response="dropped response",
        response_length=4,
        reward=None,
    )
    assert SingleTaskEvolvingGym.write_tt_execution_evidence_v2_rollout(gym, all_data=[[sample, dropped_sample]], train_data=[[sample]]) == str(artifact_root)

    reader = ExecutionEvidenceReader(artifact_root)
    dispositions = {
        event.causal_references[0].record_id: event
        for event in reader.iter_runtime_events()
        if event.event_type == "child_disposition"
    }
    assert set(dispositions) == {
        identity["child_attempt_id"],
        second_identity["child_attempt_id"],
    }
    disposition = dispositions[identity["child_attempt_id"]]
    payload = disposition.extensions[0].payload
    assert disposition.extensions[0].extension_type == "tt.child_disposition"
    assert disposition.extensions[0].schema_version == "v2"
    assert set(payload) == {
        "entered_train_batch",
        "train_reward",
        "train_reward_source_key",
        "response",
        "operational",
    }
    assert payload["entered_train_batch"] is True
    assert payload["train_reward"] == {"state": "finite", "value": 0.75}
    assert payload["train_reward_source_key"] == "reward"
    assert payload["response"]["character_length"] == len("candidate response")
    assert payload["response"]["reported_token_length"] == 23
    assert payload["response"]["cap_truncated"] is True
    assert set(payload["response"]) == {
        "character_length",
        "reported_token_length",
        "cap_truncated",
    }
    assert payload["operational"] == {
        "infra_error_phase": {"state": "null", "value": None},
        "error_type": {"state": "value", "value": "worker_timeout"},
        "timeout": {"state": "boolean", "value": True},
        "exit_code": {"state": "finite", "value": 9.0},
    }
    assert disposition.causal_references[0].record_id == identity["child_attempt_id"]
    dropped_payload = dispositions[second_identity["child_attempt_id"]].extensions[
        0
    ].payload
    assert dropped_payload["entered_train_batch"] is False
    assert dropped_payload["train_reward"] == {"state": "null", "value": None}

    from tools.tt_canonical_selector.evidence import (
        adapt_execution_evidence_v2_attempt,
    )
    from tools.tt_canonical_selector.execution_evidence_adapter import (
        ExecutionEvidenceV2Adapter,
    )

    observed = adapt_execution_evidence_v2_attempt(
        ExecutionEvidenceV2Adapter.from_path(artifact_root),
        run_label="deferred-disposition",
    )
    assert observed.selectors
    assert all(
        type(row["selected_retained_depth"]) is int
        and row["retained_lineage_path"][-1] == row["selected_state_id"]
        and isinstance(row["retained_path_source"], str)
        and isinstance(row["lineage_truncated_by_retention"], bool)
        for row in observed.selectors
    )
    assert observed.runtime.state_facts
    assert all(
        row["state_contract_version"] == "immutable_v2"
        and row["archive_membership_scope"] == "attempt_final_snapshot"
        and isinstance(row["archive_membership_present"], bool)
        for row in observed.runtime.state_facts
    )
    canonical_children = {
        child["child_attempt_id"]: child for child in observed.children
    }
    canonical = canonical_children[identity["child_attempt_id"]]
    assert canonical["entered_train_batch"] is True
    assert canonical["train_reward_observation"] == {
        "state": "finite",
        "value": 0.75,
    }
    assert canonical["response_attestation"]["character_length"] == len(
        "candidate response"
    )
    assert canonical["operational_disposition"]["timeout"] == {
        "state": "boolean",
        "value": True,
    }
    assert canonical["operational_disposition"]["exit_code"] == {
        "state": "finite",
        "value": 9.0,
    }
    assert canonical["sampler_update_disposition"] is None
    assert canonical["tt_update_status"] == "update_attempted:added"
    assert canonical["child_outcome_sampler_update"]["update_status"] == (
        "update_attempted:added"
    )
    assert canonical_children[second_identity["child_attempt_id"]][
        "entered_train_batch"
    ] is False
    assert all(
        event["event_category"] != "child_disposition"
        for event in observed.events
    )


def test_puct_v2_no_lineage_records_exact_formula_and_rejects_tampering(
    tmp_path,
    monkeypatch,
):
    output_root = tmp_path / "puct-no-lineage"
    gym = _make_puct_gym(
        tmp_path,
        label="puct_no_lineage",
        parent_selector="puct_no_lineage",
    )
    # Equal state values intentionally leave their ordinal-prior assignment
    # unspecified; only the legal prior multiset and resulting score order are
    # part of the evidence contract.
    initial_b = next(
        state for state in gym._tt_sampler._states if state.id == "initial_b"
    )
    initial_b.value = 3.0
    initial_b.raw_score = 3.0
    # A visited ancestor can legitimately lack a direct-parent m statistic.
    gym._tt_sampler._n["initial_a"] = 2
    gym._tt_sampler._T = 2
    _begin(
        gym,
        output_root,
        0,
        "puct-no-lineage-attempt",
        expected_rollouts_per_parent=1,
        requested_parent_batch_size=4,
    )
    selected = SingleTaskEvolvingGym._sample_tt_states(
        gym,
        4,
        lineage_blocking=False,
    )
    snapshot = gym.last_execution_snapshot
    assert snapshot["snapshot_schema_version"] == "canonical_puct_execution_snapshot_v1"
    assert len(snapshot["candidate_snapshots"]) == 3
    assert len(snapshot["allocation_steps"]) == len(selected) == 3
    assert snapshot["strategy_attestation"]["selection_shortfall_reason"] == (
        "candidate_pool_exhausted"
    )
    tied_priors = sorted(
        row["prior_score"]
        for row in snapshot["candidate_snapshots"]
        if row["state_value"] == 3.0
    )
    assert len(tied_priors) == 2
    assert set(row["prior_score"] for row in snapshot["candidate_snapshots"]) == {
        1 / 6,
        2 / 6,
        3 / 6,
    }
    fallback = next(
        row for row in snapshot["candidate_snapshots"] if row["state_id"] == "initial_a"
    )
    assert fallback["puct_visit_count"] == 2
    assert fallback["puct_m"] is None
    assert fallback["q_source"] == "state_value_fallback"
    assert fallback["puct_q"] == fallback["state_value"]
    selected_context = gym._tt_execution.selected_context_for_state(selected[0].id)
    assert selected_context is not None
    assert {
        "selection_score",
        "selection_rank",
        "rank_prior",
        "puct_q",
        "puct_m",
        "puct_bonus",
        "puct_visit_count",
        "puct_T",
        "puct_scale_scope",
        "puct_scale_value",
    }.issubset(selected_context)
    assert not {
        "selected_q_dft",
        "selected_dft_source_rank",
        "selected_dft_candidate_pool_rank",
        "ftba_quality_semantics",
    }.intersection(selected_context)
    artifact_root = gym._tt_execution_evidence_v2.artifact_root
    _record_children(gym, selected, rollout_id=0, children_per_parent=1)
    SingleTaskEvolvingGym.flush_tt_sampler_execution(gym, 0)

    reader = ExecutionEvidenceReader(artifact_root)
    reader.verify()
    reader.validate_semantics()
    components = {
        component.kind.value: component for component in reader.manifest.run.components
    }
    assert components["quality_model"].component_id == (
        "canonical_puct.rank_prior_visit_bonus"
    )
    assert components["allocator"].component_id == "canonical_puct.no_lineage_topk"
    assert dict(components["allocator"].configuration)["trace_scope"] == "winner_only"
    assert len(list(reader.iter_child_attempts())) == 3
    assert all(
        row.extensions[0].extension_type == "tt.parent_prompt_snapshot"
        for row in reader.iter_parent_selections()
    )
    assert all(
        set(row.attestations[0].payload)
        == {"puct_q", "q_source", "puct_bonus", "puct_visit_count", "puct_m"}
        for row in reader.iter_candidate_snapshots()
    )
    valued_child_updates = [
        event.extensions[0].payload
        for event in reader.iter_runtime_events()
        if event.extensions[0].payload["event_reason"]
        == "valued_child_stats_update"
    ]
    assert valued_child_updates
    assert all(row["m_before"] is None for row in valued_child_updates)
    assert all(row["m_after"] is not None for row in valued_child_updates)

    candidates = list(reader.iter_candidate_snapshots())
    first = candidates[0]
    payload = dict(first.attestations[0].payload)
    payload["puct_q"] = float(payload["puct_q"]) + 1.0
    tampered = replace(
        first,
        attestations=(TypedExtension("canonical_puct.candidate", "v1", payload),),
    )
    monkeypatch.setattr(
        reader,
        "iter_candidate_snapshots",
        lambda: iter([tampered, *candidates[1:]]),
    )
    with pytest.raises(EvidenceContractError, match="score decomposition"):
        reader.validate_semantics()

    invalid_m_reader = ExecutionEvidenceReader(artifact_root)
    invalid_m_candidates = list(invalid_m_reader.iter_candidate_snapshots())
    invalid_m_index = next(
        index
        for index, candidate in enumerate(invalid_m_candidates)
        if candidate.attestations[0].payload["puct_visit_count"] == 0
        and candidate.attestations[0].payload["puct_m"] is None
    )
    invalid_m_payload = dict(
        invalid_m_candidates[invalid_m_index].attestations[0].payload
    )
    invalid_m_payload["puct_m"] = invalid_m_candidates[invalid_m_index].state_value
    invalid_m_candidates[invalid_m_index] = replace(
        invalid_m_candidates[invalid_m_index],
        attestations=(
            TypedExtension("canonical_puct.candidate", "v1", invalid_m_payload),
        ),
    )
    monkeypatch.setattr(
        invalid_m_reader,
        "iter_candidate_snapshots",
        lambda: iter(invalid_m_candidates),
    )
    with pytest.raises(EvidenceContractError, match="positive visit count"):
        invalid_m_reader.validate_semantics()

    invalid_count_reader = ExecutionEvidenceReader(artifact_root)
    invalid_count_batches = list(invalid_count_reader.iter_selection_batches())
    invalid_count_payload = dict(invalid_count_batches[0].attestations[0].payload)
    invalid_count_payload["resolved_k"] = float(invalid_count_payload["resolved_k"])
    invalid_count_batches[0] = replace(
        invalid_count_batches[0],
        attestations=(
            TypedExtension(
                "canonical_puct.selection_batch",
                "v1",
                invalid_count_payload,
            ),
        ),
    )
    monkeypatch.setattr(
        invalid_count_reader,
        "iter_selection_batches",
        lambda: iter(invalid_count_batches),
    )
    with pytest.raises(EvidenceContractError, match="positive integer"):
        invalid_count_reader.validate_semantics()

    archive_index_reader = ExecutionEvidenceReader(artifact_root)
    archive_index_candidates = list(
        archive_index_reader.iter_candidate_snapshots()
    )
    archive_index_candidates[0] = replace(
        archive_index_candidates[0],
        archive_index=archive_index_candidates[1].archive_index,
    )
    monkeypatch.setattr(
        archive_index_reader,
        "iter_candidate_snapshots",
        lambda: iter(archive_index_candidates),
    )
    with pytest.raises(
        EvidenceContractError,
        match="selection-input archive",
    ):
        archive_index_reader.validate_semantics()

    winner_reader = ExecutionEvidenceReader(artifact_root)
    selections = list(winner_reader.iter_parent_selections())
    wrong_first = replace(
        selections[0],
        candidate_snapshot_id=selections[1].candidate_snapshot_id,
    )
    monkeypatch.setattr(
        winner_reader,
        "iter_parent_selections",
        lambda: iter([wrong_first, *selections[1:]]),
    )
    with pytest.raises(EvidenceContractError, match="recomputed winners"):
        winner_reader.validate_semantics()

    membership_reader = ExecutionEvidenceReader(artifact_root)
    memberships = list(membership_reader.iter_archive_memberships())
    selection_input_index = next(
        index
        for index, membership in enumerate(memberships)
        if membership.snapshot_phase == "selection_input"
    )
    memberships[selection_input_index] = replace(
        memberships[selection_input_index],
        present=False,
        archive_index_current=None,
        retained_parent_state_id=None,
        retained_depth=None,
        retained_path_source=None,
        retention_truncated=None,
    )
    monkeypatch.setattr(
        membership_reader,
        "iter_archive_memberships",
        lambda: iter(memberships),
    )
    with pytest.raises(
        EvidenceContractError,
        match="selection-input membership cannot be absent",
    ):
        membership_reader.validate_semantics()


def test_puct_v2_no_lineage_rejects_non_topk_and_cardinality_tampering(
    tmp_path,
    monkeypatch,
):
    output_root = tmp_path / "puct-no-lineage-negative"
    gym = _make_puct_gym(
        tmp_path,
        label="puct_no_lineage_negative",
        parent_selector="puct_no_lineage",
    )
    _begin(
        gym,
        output_root,
        0,
        "puct-no-lineage-negative-attempt",
        expected_rollouts_per_parent=1,
        requested_parent_batch_size=2,
    )
    selected = SingleTaskEvolvingGym._sample_tt_states(
        gym,
        2,
        lineage_blocking=False,
    )
    assert len(selected) == 2
    artifact_root = gym._tt_execution_evidence_v2.artifact_root
    _record_failed_children(gym, selected)
    SingleTaskEvolvingGym.flush_tt_sampler_execution(gym, 0)

    reader = ExecutionEvidenceReader(artifact_root)
    reader.verify()
    reader.validate_semantics()
    candidates = sorted(
        reader.iter_candidate_snapshots(),
        key=lambda candidate: candidate.quality_rank,
    )
    selections = sorted(
        reader.iter_parent_selections(),
        key=lambda selection: selection.slot,
    )
    assert len(candidates) == 3 > len(selections) == 2

    non_topk_reader = ExecutionEvidenceReader(artifact_root)
    wrong_second = replace(
        selections[1],
        candidate_snapshot_id=candidates[2].candidate_snapshot_id,
    )
    monkeypatch.setattr(
        non_topk_reader,
        "iter_parent_selections",
        lambda: iter([selections[0], wrong_second]),
    )
    with pytest.raises(EvidenceContractError, match="recomputed winners"):
        non_topk_reader.validate_semantics()

    missing_allocation_reader = ExecutionEvidenceReader(artifact_root)
    allocations = list(missing_allocation_reader.iter_allocation_steps())
    assert len(allocations) == 2
    monkeypatch.setattr(
        missing_allocation_reader,
        "iter_allocation_steps",
        lambda: iter(allocations[:-1]),
    )
    with pytest.raises(EvidenceContractError, match="winner-only allocation count"):
        missing_allocation_reader.validate_semantics()

    missing_child_reader = ExecutionEvidenceReader(artifact_root)
    children = list(missing_child_reader.iter_child_attempts())
    assert len(children) == 2
    monkeypatch.setattr(
        missing_child_reader,
        "iter_child_attempts",
        lambda: iter(children[:-1]),
    )
    with pytest.raises(EvidenceContractError, match="dense complete child bundle"):
        missing_child_reader.validate_semantics()


def test_puct_v2_hard_lineage_records_legitimate_shortfall(tmp_path, monkeypatch):
    output_root = tmp_path / "puct-hard-lineage"
    gym = _make_puct_gym(
        tmp_path,
        label="puct_hard_lineage",
        parent_selector="puct_hard_lineage",
    )
    sampler = gym._tt_sampler
    sampler._states = []
    sampler._initial_states = []
    sampler._n = {}
    sampler._m = {}
    sampler._T = 0
    root = _initial_state("lineage_root", 1.0)
    sampler.add_initial_state(root, save=False)
    child = TTState(
        id="lineage_child",
        program_id="program_lineage_child",
        parent_state_id=root.id,
        timestep=1,
        value=5.0,
        raw_score=5.0,
        code="code_lineage_child",
        construction=["lineage_child"],
    )
    sampler.update(child, root.id, save=False)
    grandchild = TTState(
        id="lineage_grandchild",
        program_id="program_lineage_grandchild",
        parent_state_id=child.id,
        timestep=2,
        value=4.0,
        raw_score=4.0,
        code="code_lineage_grandchild",
        construction=["lineage_grandchild"],
    )
    sampler.update(grandchild, child.id, save=False)
    gym._tt_execution_evidence_v2_insertion_indices.update(
        {root.id: 0, child.id: 1, grandchild.id: 2}
    )
    _begin(
        gym,
        output_root,
        0,
        "puct-hard-lineage-attempt",
        expected_rollouts_per_parent=1,
        requested_parent_batch_size=2,
    )
    selected = SingleTaskEvolvingGym._sample_tt_states(
        gym,
        2,
        lineage_blocking=True,
    )
    snapshot = gym.last_execution_snapshot
    assert len(snapshot["candidate_snapshots"]) == 3
    assert len(selected) == len(snapshot["allocation_steps"]) == 1
    assert snapshot["strategy_attestation"]["selection_shortfall_reason"] == (
        "lineage_exhausted"
    )
    artifact_root = gym._tt_execution_evidence_v2.artifact_root
    _record_children(gym, selected, rollout_id=0, children_per_parent=1)
    SingleTaskEvolvingGym.flush_tt_sampler_execution(gym, 0)

    reader = ExecutionEvidenceReader(artifact_root)
    reader.verify()
    reader.validate_semantics()
    assert len(list(reader.iter_parent_selections())) == 1
    assert len(list(reader.iter_child_attempts())) == 1
    allocator = next(
        component
        for component in reader.manifest.run.components
        if component.kind.value == "allocator"
    )
    assert allocator.component_id == "canonical_puct.hard_lineage_greedy"
    assert dict(allocator.configuration) == {
        "allocation_type": "ranked_greedy_hard_lineage",
        "lineage_policy": "historical_self_ancestor_descendant_exclusion_v1",
        "trace_scope": "winner_only",
    }

    blocked_reader = ExecutionEvidenceReader(artifact_root)
    selections = list(blocked_reader.iter_parent_selections())
    assert len(selections) == 1
    selected_candidate_id = selections[0].candidate_snapshot_id
    blocked_candidate = next(
        candidate
        for candidate in blocked_reader.iter_candidate_snapshots()
        if candidate.candidate_snapshot_id != selected_candidate_id
    )
    blocked_selection = replace(
        selections[0],
        candidate_snapshot_id=blocked_candidate.candidate_snapshot_id,
    )
    monkeypatch.setattr(
        blocked_reader,
        "iter_parent_selections",
        lambda: iter([blocked_selection]),
    )
    with pytest.raises(EvidenceContractError, match="recomputed winners"):
        blocked_reader.validate_semantics()
