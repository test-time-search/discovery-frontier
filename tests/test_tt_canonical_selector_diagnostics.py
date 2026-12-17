from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from openevolve.evolving_gym.parent_selection import (
    PROBLEM_ROOT_ID,
)
from tools.tt_audit_io import (
    read_json,
    read_jsonl,
    write_json,
    write_jsonl,
)
from tools.tt_canonical_selector.common import (
    DERIVED_PAYLOAD_SCHEMAS,
    DERIVED_SCHEMA_VERSION,
    MANIFEST_FILE,
    MAX_ROLLOUT_FILE,
    ONLINE_ROLLOUT_SUMMARY_FILE,
    ONLINE_RUN_SUMMARY_FILE,
    REPLAY_CORE_PAYLOAD_SCHEMAS,
    REPLAY_AUDIT_SCHEMA_VERSION,
    ArtifactPublisher,
    CanonicalSelectorError,
    atomic_write_jsonl,
    canonical_json_bytes,
    canonical_profile,
    profile_id,
    pure_relative_close,
    read_verified_jsonl,
    semantic_artifact_id,
    sha256_file,
    verify_complete_artifact,
)
from tools.tt_canonical_selector.derive import (
    ANALYSIS_GEOMETRY_ID,
    RunSpec,
    _DiskRowSpool,
    _bundle_history,
    _candidate_fate_rows,
    _geometry_population_means,
    _legacy_first_exact_reselection_rows,
    _online_run_fingerprint_payload,
    _replay_quality_candidates,
    _resolve_online_runs,
    _replay_critical_retention_fields,
    _replay_generation_chain,
    _replay_generation_index,
    _validate_replay_candidate_batch,
    _validate_replay_candidate_groups,
    _validate_explicit_scratch,
    _validate_replay_pair_grid,
    build_parser,
    main,
)
from tools.tt_canonical_selector import derive as derive_module
from tools.tt_canonical_selector.evidence import (
    ActualExecutionAttestation,
    AttemptIdentity,
    CanonicalAttemptEvidence,
    CanonicalObservedAttempt,
    CanonicalRuntimeLedgers,
    CanonicalSourceFacts,
    SourceContract,
    load_observed_attempt,
)
from tools.tt_canonical_selector.inspect import (
    _filtered_rows,
    inspect_location,
    inspect_rollout,
    inspect_run,
)
from tools.tt_canonical_selector.verify import (
    _verify_online_state_fact_group,
    verify_artifact,
)
from tools.tt_canonical_selector.replay import (
    main as replay_main,
)
from tests.test_tt_canonical_replay_source import _record_rollouts
from tests.test_tt_execution_evidence_adapter import _canonical_dft_v2_fixture


def _profile(**updates):
    value = {
        "dataset_scope": "online_execution",
        "profile_kind": "source_and_evaluated",
        "formula_id": "dft_two_branch_exact_mean_v1",
        "selector_schema_version": "max_selector_v1",
        "allocation_type": "max",
        "k": 2,
        "pool_multiplier": 1,
        "candidate_pool_policy": "quality_top_m",
        "frontier_prior_c": 0.5,
        "total_rollouts": 1,
        "actual_topology": "shared_problem_root_generated_ancestors",
        "normalized_lambda_policy": {"type": "constant", "value": 0.5},
        "analysis_geometry_id": ANALYSIS_GEOMETRY_ID,
    }
    value.update(updates)
    return value


@pytest.mark.parametrize(
    "policy",
    (
        {"type": "linear_progress", "start": 0.0, "end": 1.0},
        {"type": "centered_sigmoid_v1"},
    ),
)
def test_online_max_dynamic_policy_fingerprint_separates_contract_and_execution(
    tmp_path: Path, policy: dict[str, object]
) -> None:
    base_manifest = {
            "allocation_type": "max",
            "quality_component_id": "dft_two_branch_exact_mean_v1",
            "quality_formula_id": "dft_two_branch_exact_mean_v1",
            "candidate_pool_policy": "quality_ranked_topM",
        "candidate_source_policy": "all_retained_archive_states",
        "allocation_topology_policy": "shared_problem_root_generated_ancestors",
        "problem_root_id": PROBLEM_ROOT_ID,
        "lambda_policy_attestation": policy,
        "lambda_total_rollouts": 2,
        "write_completion_status": "complete",
        "pending_state": "drained_clean",
        "selection_batch_count": 1,
        "selection_call_indices_seen": [0],
        "run_id": "dynamic-policy-run",
        "family": "synthetic",
        "task_profile": "synthetic_task",
        "model": "synthetic_model",
        "baseline_semantics": "tt_discover_sampler_equivalent",
        "raw_score_provenance": "synthetic_objective",
        "failure_raw_score_semantics": "failed_scores_are_null",
    }

    contract = SourceContract(
        adapter_id="execution_evidence_v2_canonical_dft",
        raw_schema_version="execution_evidence_v2",
        selector_schema_version="max_selector_v1",
        allocation_type="max",
        k=2,
        r_target=2,
        pool_multiplier=1,
        frontier_prior_c=0.5,
        quality_component_id="dft_two_branch_exact_mean_v1",
        allocation_component_id="max",
        runtime_update_component_id=None,
    )

    def attempt(rollout_id: int) -> CanonicalObservedAttempt:
        identity = AttemptIdentity(
            run_id="dynamic-policy-run",
            rollout_id=rollout_id,
            attempt_uuid=f"attempt-{rollout_id}",
            selection_batch_id=f"batch-{rollout_id}",
        )
        canonical = CanonicalAttemptEvidence(
            source=CanonicalSourceFacts(
                identity=identity,
                contract=contract,
                candidates=(),
            ),
            actual=ActualExecutionAttestation(
                identity=identity,
                candidates=(),
                parent_selections=(),
                allocation_steps=(),
            ),
        )
        runtime = CanonicalRuntimeLedgers(
            identity=identity,
            parent_selections=(),
            child_attempts=(),
            sampler_events=(),
            generation_edges=(),
        )
        return CanonicalObservedAttempt(
            path=tmp_path / f"attempt-{rollout_id}",
            manifest={
                **base_manifest,
                "rollout_id": rollout_id,
                "attempt_uuid": f"attempt-{rollout_id}",
                "effective_lambda": float(rollout_id),
                "lambda_progress": float(rollout_id),
            },
            candidates=(),
            selectors=(),
            children=(),
            events=(),
            allocation_slot_trace=(),
            canonical=canonical,
            runtime=runtime,
            source_kind="canonical_test_fixture",
        )

    payload = _online_run_fingerprint_payload(
        attempts=(attempt(1), attempt(0)),
        source_profile_id="sha256:" + "1" * 64,
        total_rollouts=2,
    )
    contract = payload["source_contract"]
    assert contract["normalized_lambda_policy"] == policy
    assert contract["lambda_policy_horizon"] == 2
    assert "lc_lambda" not in contract
    assert "lc_lambda_progress" not in contract
    projection = payload["lambda_execution_projection"]
    assert projection["ordered_rows"] == [
        {
            "attempt_uuid": "attempt-0",
            "effective_lambda": 0.0,
            "lambda_progress": 0.0,
            "rollout_id": 0,
        },
        {
            "attempt_uuid": "attempt-1",
            "effective_lambda": 1.0,
            "lambda_progress": 1.0,
            "rollout_id": 1,
        },
    ]
    import hashlib

    assert projection["evidence_sha256"] == "sha256:" + hashlib.sha256(
        canonical_json_bytes(projection["ordered_rows"])
    ).hexdigest()
    tampered_rows = [dict(row) for row in projection["ordered_rows"]]
    tampered_rows[1]["effective_lambda"] = 0.75
    tampered_digest = "sha256:" + hashlib.sha256(
        canonical_json_bytes(tampered_rows)
    ).hexdigest()
    assert projection["evidence_sha256"] != tampered_digest
    tampered_payload = json.loads(json.dumps(payload))
    tampered_payload["lambda_execution_projection"]["ordered_rows"] = tampered_rows
    tampered_payload["lambda_execution_projection"][
        "evidence_sha256"
    ] = tampered_digest
    assert hashlib.sha256(canonical_json_bytes(payload)).hexdigest() != hashlib.sha256(
        canonical_json_bytes(tampered_payload)
    ).hexdigest()


def test_profile_id_is_exact_current_field_prefixed_hash():
    profile = canonical_profile(_profile())
    assert list(profile) == [
        "dataset_scope",
        "profile_kind",
        "formula_id",
        "selector_schema_version",
        "allocation_type",
        "k",
        "pool_multiplier",
        "candidate_pool_policy",
        "frontier_prior_c",
        "total_rollouts",
        "actual_topology",
        "normalized_lambda_policy",
        "analysis_geometry_id",
    ]
    assert profile_id(profile).startswith("sha256:")
    assert len(profile_id(profile)) == len("sha256:") + 64
    with pytest.raises(CanonicalSelectorError):
        canonical_profile({**profile, "display_label": "not-semantic"})


def test_semantic_artifact_id_excludes_lifecycle_but_binds_payload_metadata() -> None:
    base = {
        "schema_version": "canonical_replay_source_v3",
        "status": "complete",
        "phase": "complete",
        "owned_files": ["payload.json"],
        "cleanup_owned_files": ["payload.json"],
        "optional_source_paths": ["/remote/a"],
        "payloads": [{"basename": "payload.json", "sha256": "1" * 64}],
    }
    first = semantic_artifact_id(base, excluded_fields={"optional_source_paths"})
    lifecycle_and_path_changed = {
        **base,
        "status": "in_progress",
        "phase": "writing:payload.json",
        "owned_files": [],
        "cleanup_owned_files": ["different-journal.json"],
        "optional_source_paths": ["/remote/b"],
    }
    assert semantic_artifact_id(
        lifecycle_and_path_changed,
        excluded_fields={"optional_source_paths"},
    ) == first
    payload_changed = {
        **base,
        "payloads": [{"basename": "payload.json", "sha256": "2" * 64}],
    }
    assert semantic_artifact_id(
        payload_changed,
        excluded_fields={"optional_source_paths"},
    ) != first


def test_profile_contract_allows_replay_evaluated_null_selector_schema():
    profile = canonical_profile(
        _profile(
            dataset_scope="observed_archive_replay",
            profile_kind="evaluated_allocation",
            selector_schema_version=None,
        )
    )
    assert profile["selector_schema_version"] is None
    with pytest.raises(CanonicalSelectorError):
        canonical_profile(
            _profile(
                dataset_scope="observed_archive_replay",
                profile_kind="evaluated_allocation",
                selector_schema_version="max_selector_v1",
            )
        )


def test_candidate_pool_policy_is_profile_identity_and_ranked_full_source_is_valid():
    top_m = canonical_profile(_profile(candidate_pool_policy="quality_top_m"))
    full_source = canonical_profile(_profile(candidate_pool_policy="full_source"))
    assert profile_id(top_m) != profile_id(full_source)
    ranked = canonical_profile(
        _profile(
            allocation_type="ranked_topk",
            candidate_pool_policy="full_source",
            pool_multiplier=None,
            actual_topology=None,
            normalized_lambda_policy=None,
        )
    )
    assert ranked["candidate_pool_policy"] == "full_source"
    assert ranked["pool_multiplier"] is None


def test_generated_mass_is_defined_as_one_minus_root_mass() -> None:
    root, generated, support = _geometry_population_means(
        ["candidate"],
        {"candidate": ((PROBLEM_ROOT_ID, 0.2), ("feature", 0.7))},
    )
    assert root == 0.2
    assert generated == 0.8
    assert support == pytest.approx(1.0 / (0.2**2 + 0.7**2))


def test_pure_relative_tolerance_has_no_absolute_floor():
    assert pure_relative_close(0.0, 0.0)
    assert pure_relative_close(1.0, 1.0 + 5e-13)
    assert not pure_relative_close(0.0, 1e-300)
    assert not pure_relative_close(float("nan"), float("nan"))


def _portable_candidate(root_index: int) -> dict[str, object]:
    state_id = f"root-{root_index}"
    return {
        "candidate_state_id": state_id,
        "archive_index": root_index,
        "historical_lineage_path": [state_id],
        "historical_depth": 0,
        "rank_state_value": float(root_index),
        "value_is_finite": True,
        "finite_value": float(root_index),
        "parent_prior": 0.5,
        "parent_prior_source": "finite_value_midrank",
        "parent_prior_fallback_used": False,
        "q_dft": 0.25,
        "exact_evidence_count": 0,
        "exact_tail_mean": None,
    }


def test_replay_candidate_contract_and_stable_bootstrap_cohort():
    first = [_portable_candidate(index) for index in range(8)]
    assert _validate_replay_candidate_batch(first) == tuple(
        f"root-{index}" for index in range(8)
    )
    second = [_portable_candidate(index) for index in range(1, 9)]
    groups = {
        ("run", 0, "attempt-0", "batch-0"): first,
        ("run", 1, "attempt-1", "batch-1"): second,
    }
    with pytest.raises(CanonicalSelectorError, match="not stable"):
        _validate_replay_candidate_groups(groups)

    # Bootstrap cardinality is source evidence, not a coverage contract.
    one_bootstrap = [_portable_candidate(0)]
    assert _validate_replay_candidate_batch(one_bootstrap) == ("root-0",)


def test_replay_quality_accepts_production_nonfinite_floor_candidate():
    finite = _portable_candidate(0)
    finite.update(
        parent_prior=1.0,
        q_dft=0.5,
        frontier_prior_reason="no_exact_history",
        quality_branch="frontier_prior",
    )
    nonfinite = _portable_candidate(1)
    nonfinite.update(
        rank_state_value=None,
        value_is_finite=False,
        finite_value=None,
        parent_prior=0.0,
        parent_prior_source="nonfinite_floor",
        parent_prior_fallback_used=True,
        q_dft=0.0,
        frontier_prior_reason="no_exact_history",
        quality_branch="frontier_prior",
    )
    quality, roots = _replay_quality_candidates(
        [finite, nonfinite], frontier_prior_c=0.5
    )
    by_id = {row.candidate.state_id: row for row in quality}
    assert roots == ("root-0", "root-1")
    assert by_id["root-0"].parent_prior == 1.0
    assert by_id["root-1"].parent_prior == 0.0
    assert by_id["root-1"].value_is_finite is False
    assert by_id["root-1"].value_sort_key == float("-inf")


def test_replay_candidate_contract_rejects_identity_lineage_and_probability_errors():
    def rows():
        return [_portable_candidate(index) for index in range(8)]

    malformed = []
    duplicate_archive = rows()
    duplicate_archive[1]["archive_index"] = 0
    malformed.append(duplicate_archive)
    wrong_tail = rows()
    wrong_tail[0]["historical_lineage_path"] = ["not-the-candidate"]
    malformed.append(wrong_tail)
    cyclic = rows()
    cyclic[0]["historical_lineage_path"] = ["root-0", "middle", "root-0"]
    cyclic[0]["historical_depth"] = 2
    malformed.append(cyclic)
    wrong_depth = rows()
    wrong_depth[0]["historical_depth"] = 1
    malformed.append(wrong_depth)
    reserved_root = rows()
    reserved_root[0]["historical_lineage_path"] = [PROBLEM_ROOT_ID, "root-0"]
    reserved_root[0]["historical_depth"] = 1
    malformed.append(reserved_root)
    for field, value in (
        ("parent_prior", -0.1),
        ("q_dft", 1.1),
        ("exact_tail_mean", 1.1),
    ):
        invalid_probability = rows()
        invalid_probability[0][field] = value
        malformed.append(invalid_probability)

    for candidate_rows in malformed:
        with pytest.raises(CanonicalSelectorError):
            _validate_replay_candidate_batch(candidate_rows)


def test_replay_pair_grid_is_dense_and_slot_bounded():
    batch = ("run", 0, "attempt", "batch")

    def pair(left: int, right: int) -> dict[str, object]:
        return {
            "run_id": batch[0],
            "rollout_id": batch[1],
            "attempt_uuid": batch[2],
            "selection_batch_id": batch[3],
            "left_slot": left,
            "right_slot": right,
        }

    dense = [pair(0, 1), pair(0, 2), pair(1, 2)]
    _validate_replay_pair_grid(dense, batch_keys={batch}, k=3)
    with pytest.raises(CanonicalSelectorError, match="not dense"):
        _validate_replay_pair_grid(dense[:-1], batch_keys={batch}, k=3)
    with pytest.raises(CanonicalSelectorError, match="bounds/order"):
        _validate_replay_pair_grid([*dense[:-1], pair(2, 2)], batch_keys={batch}, k=3)


def test_candidate_fate_production_helper_covers_realized_complete_and_censored():
    candidate_rows_by_rollout: dict[int, list[dict[str, object]]] = {}
    selection_rows_by_rollout: dict[int, list[dict[str, object]]] = {}
    attempt_identity_by_rollout: dict[int, tuple[str, str]] = {}
    for rollout_id in range(11):
        order = ("a", "b", "c", "d") if rollout_id == 0 else ("c", "a", "b", "d")
        candidate_rows_by_rollout[rollout_id] = [
                {
                    "candidate_state_id": state_id,
                    "in_candidate_pool": True,
                    "source_rank": rank,
                    "pool_rank": rank,
                "rank_state_value": float(5 - rank),
            }
            for rank, state_id in enumerate(order, start=1)
        ]
        selected = ("a", "b") if rollout_id == 0 else ("c", "a")
        selection_rows_by_rollout[rollout_id] = [
            {
                "selected_state_id": state_id,
                "selector_slot": slot,
                "parent_selection_id": f"selection-{rollout_id}-{state_id}",
            }
            for slot, state_id in enumerate(selected)
        ]
        attempt_identity_by_rollout[rollout_id] = (
            f"attempt-{rollout_id}",
            f"batch-{rollout_id}",
        )

    rows = _candidate_fate_rows(
        run_id="run",
        source_profile_id="sha256:" + "1" * 64,
        total_rollouts=11,
        k=2,
        raw_score_direction="minimize",
        candidate_rows_by_rollout=candidate_rows_by_rollout,
        selection_rows_by_rollout=selection_rows_by_rollout,
        attempt_identity_by_rollout=attempt_identity_by_rollout,
        bundle_by_selection={
            "selection-1-c": {
                "finite_reward_count": 1,
                "sampler_reward_max": 0.8,
                "raw_score_min": 0.25,
                "raw_score_max": 0.25,
            }
        },
    )
    realized = next(
        row
        for row in rows
        if row["rollout_id"] == 0 and row["candidate_state_id"] == "c"
    )
    assert realized["later_selection_status"] == "realized"
    assert realized["first_later_selected_rollout_id"] == 1
    assert realized["selection_delay_rollouts"] == 1
    assert realized["later_bundle_sampler_reward_max"] == 0.8
    assert realized["later_bundle_direction_best_raw"] == 0.25

    complete = next(
        row
        for row in rows
        if row["rollout_id"] == 0 and row["candidate_state_id"] == "d"
    )
    assert complete["later_selection_status"] == "not_selected_within_complete_window"
    assert complete["followup_complete"] is True
    assert complete["lookahead_censored"] is False

    censored = next(
        row
        for row in rows
        if row["rollout_id"] == 10 and row["candidate_state_id"] == "d"
    )
    assert censored["later_selection_status"] == "right_censored"
    assert censored["observed_lookahead_rollouts"] == 0
    assert censored["lookahead_censored"] is True


def test_replay_critical_retention_reports_prefix_fraction_and_first_missing() -> None:
    generation = _replay_generation_index(
        [
            {
                "run_id": "run-a",
                "child_state_id": "winner",
                "parent_state_id": "middle",
                "generation_rollout_id": 4,
            },
            {
                "run_id": "run-a",
                "child_state_id": "middle",
                "parent_state_id": "seed",
                "generation_rollout_id": 2,
            },
            # The same state ID in another run must remain independent.
            {
                "run_id": "run-b",
                "child_state_id": "winner",
                "parent_state_id": "other-seed",
                "generation_rollout_id": 4,
            },
        ],
        total_rollouts=5,
    )
    chain, status, terminal, unresolved = _replay_generation_chain(
        run_id="run-a",
        child_state_id="winner",
        event_parent_state_id="middle",
        event_rollout_id=4,
        generation_by_child=generation,
        initial_state_ids={"seed"},
    )
    assert status == "complete_to_initial"
    assert terminal == "seed"
    assert unresolved is None
    metrics = _replay_critical_retention_fields(
        event_found=True,
        event_parent_state_id="middle",
        event_rollout_id=4,
        source_chain_status=status,
        chain=chain,
        selected_by_rollout={4: {"middle"}, 2: set()},
    )
    assert metrics["immediate_generator_selected"] is True
    assert metrics["retained_prefix_count"] == 1
    assert metrics["retained_prefix_fraction"] == 0.5
    assert metrics["retained_edge_fraction"] == 0.5
    assert metrics["complete_chain_recall"] == 0.0
    assert metrics["complete_generation_chain_preserved"] is False
    assert metrics["first_missing_generation_rollout_id"] == 2
    assert metrics["first_missing_state_id"] == "seed"

    no_event = _replay_critical_retention_fields(
        event_found=False,
        event_parent_state_id=None,
        event_rollout_id=None,
        source_chain_status=None,
        chain=(),
        selected_by_rollout={},
    )
    assert all(value is None for value in no_event.values())


def test_replay_generation_chain_rejects_non_decreasing_rollouts() -> None:
    generation = _replay_generation_index(
        [
            {
                "run_id": "run",
                "child_state_id": "winner",
                "parent_state_id": "middle",
                "generation_rollout_id": 3,
            },
            {
                "run_id": "run",
                "child_state_id": "middle",
                "parent_state_id": "seed",
                "generation_rollout_id": 3,
            },
        ],
        total_rollouts=4,
    )
    with pytest.raises(CanonicalSelectorError, match="strictly decrease"):
        _replay_generation_chain(
            run_id="run",
            child_state_id="winner",
            event_parent_state_id="middle",
            event_rollout_id=3,
            generation_by_child=generation,
            initial_state_ids={"seed"},
        )


def test_replay_generation_chain_never_treats_winning_child_as_bootstrap() -> None:
    chain, status, terminal, unresolved = _replay_generation_chain(
        run_id="run",
        child_state_id="seed",
        event_parent_state_id="seed",
        event_rollout_id=0,
        generation_by_child={},
        initial_state_ids={"seed"},
    )
    assert chain == []
    assert status == "missing_generation_record"
    assert terminal is None
    assert unresolved == "seed"


def test_first_exact_reselection_has_stable_candidate_event_key(tmp_path: Path) -> None:
    common = {
        "dataset_scope": "online_observed_execution",
        "run_id": "run-id",
        "source_profile_id": "sha256:" + "1" * 64,
        "evaluated_profile_id": None,
        "parent_state_id": "state-a",
        "selector_slot": 0,
        "exact_tail_mean": None,
        "sampler_reward_mean": 0.5,
        "outcome_status": "observed",
    }
    rows = _legacy_first_exact_reselection_rows(
        [
            {
                **common,
                "rollout_id": 0,
                "attempt_uuid": "attempt-0",
                "selection_batch_id": "batch-0",
                "parent_selection_id": "selection-0",
                "quality_branch": "frontier_prior",
                "exact_evidence_count": 0,
                "q_dft": 0.4,
                "u_next": 0.9,
            },
            {
                **common,
                "rollout_id": 1,
                "attempt_uuid": "attempt-1",
                "selection_batch_id": "batch-1",
                "parent_selection_id": "selection-1",
                "quality_branch": "observed_reuse",
                "exact_evidence_count": 1,
                "exact_tail_mean": 0.9,
                "q_dft": 0.9,
                "u_next": 0.5,
            },
        ]
    )
    assert len(rows) == 1
    assert rows[0]["rollout_id"] == 0
    assert rows[0]["candidate_state_id"] == "state-a"
    assert rows[0]["first_exact_count"] == 0
    assert rows[0]["winner_curse_outcome_field"] == "u_next"
    assert rows[0]["first_to_next_reselection_outcome_delta"] == pytest.approx(-0.4)


def _publisher(path: Path, payloads=None):
    return ArtifactPublisher(
        path,
        schema_version="test_artifact_v1",
        tool_version="test_tool_v1",
        payload_schemas=payloads or {"payload.json": "payload_v1"},
        manifest_fields={"source_kind": "synthetic"},
    )


def _rehash_replay_source_payload(root: Path, basename: str) -> None:
    """Re-sign a deliberately tampered fixture so derive must detect semantics."""

    manifest = read_json(root / MANIFEST_FILE)
    content = (root / basename).read_bytes()
    entry = next(row for row in manifest["payloads"] if row["basename"] == basename)
    entry["byte_count"] = len(content)
    entry["record_count"] = sum(bool(line.strip()) for line in content.splitlines())
    entry["sha256"] = hashlib.sha256(content).hexdigest()
    manifest["artifact_id"] = semantic_artifact_id(
        manifest, excluded_fields={"optional_source_paths"}
    )
    write_json(root / MANIFEST_FILE, manifest)


def test_publisher_complete_and_hash_verification(tmp_path):
    publisher = _publisher(tmp_path / "artifact")
    publisher.start()
    publisher.write_json("payload.json", {"value": 1})
    publisher.complete()
    artifact = verify_complete_artifact(
        tmp_path / "artifact",
        expected_schema="test_artifact_v1",
        expected_payloads={"payload.json": "payload_v1"},
    )
    assert artifact.manifest["status"] == "complete"
    assert artifact.payloads["payload.json"].record_count == 1


@pytest.mark.parametrize(
    "schema", ("canonical_online_audit_v2", "canonical_replay_audit_v2")
)
def test_unified_verify_rejects_retired_derived_audit_schema(
    tmp_path: Path, schema: str
) -> None:
    root = tmp_path / "retired-audit"
    root.mkdir()
    write_json(
        root / MANIFEST_FILE,
        {"schema_version": schema, "status": "complete"},
    )
    with pytest.raises(CanonicalSelectorError, match="unsupported artifact schema"):
        verify_artifact(root)


def test_atomic_jsonl_streams_one_shot_iterable_with_canonical_bytes(
    tmp_path: Path,
) -> None:
    class OneShotRows:
        def __init__(self) -> None:
            self.iteration_count = 0

        def __iter__(self):
            self.iteration_count += 1
            if self.iteration_count != 1:
                raise AssertionError("JSONL iterable was consumed more than once")
            yield {"z": 2, "a": "ascii"}
            yield {"unicode": "λ", "value": 1.25}

    first_rows = OneShotRows()
    first = tmp_path / "first.jsonl"
    assert atomic_write_jsonl(first, first_rows) == 2
    assert first_rows.iteration_count == 1
    expected = (
        canonical_json_bytes({"z": 2, "a": "ascii"})
        + b"\n"
        + canonical_json_bytes({"unicode": "λ", "value": 1.25})
        + b"\n"
    )
    assert first.read_bytes() == expected

    second_rows = OneShotRows()
    second = tmp_path / "second.jsonl"
    assert atomic_write_jsonl(second, second_rows) == 2
    assert second_rows.iteration_count == 1
    assert second.read_bytes() == first.read_bytes()
    assert sha256_file(second) == sha256_file(first)


def test_derive_disk_spool_sorts_on_output_parent_and_cleans_up(
    tmp_path: Path,
) -> None:
    spool = _DiskRowSpool(parent=tmp_path, name_hint="audit")
    root = spool.root
    assert root.parent == tmp_path.resolve()
    assert root.name.startswith(".audit.derive-spool-")
    table = spool.table("allocation_trace.jsonl")
    consumed: list[int] = []

    def rows():
        for rollout_id in (2, 0, 1):
            consumed.append(rollout_id)
            yield {
                "dataset_scope": "observed_archive_replay",
                "evidence_kind": "replay_allocation_trace",
                "run_id": "run",
                "rollout_id": rollout_id,
                "selector_slot": 0,
                "candidate_state_id": f"candidate-{rollout_id}",
                "payload": "x" * 4096,
            }

    table.extend(rows())
    assert consumed == [2, 0, 1]
    assert len(table) == 3
    plan = spool.order_query_plan("allocation_trace.jsonl")
    assert any("rows_order_unique" in detail for detail in plan)
    assert all("TEMP B-TREE" not in detail for detail in plan)
    assert [row["rollout_id"] for row in table] == [0, 1, 2]
    with pytest.raises(CanonicalSelectorError, match="duplicate derived row"):
        table.append(
            {
                "dataset_scope": "observed_archive_replay",
                "evidence_kind": "replay_allocation_trace",
                "run_id": "run",
                "rollout_id": 2,
                "selector_slot": 0,
                "candidate_state_id": "candidate-2",
                "payload": "different non-key value",
            }
        )
    assert root.is_dir()
    spool.close()
    assert not root.exists()


def test_replay_derive_failure_removes_temporary_spool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    roots: list[Path] = []

    def fail(_args, *, spool, preflight):
        assert preflight == ("verified", {"status": "complete"})
        roots.append(spool.root)
        raise CanonicalSelectorError("synthetic derive failure")

    monkeypatch.setattr(
        derive_module,
        "_replay_preflight",
        lambda _args: ("verified", {"status": "complete"}),
    )
    monkeypatch.setattr(derive_module, "_derive_replay_with_spool", fail)
    with pytest.raises(CanonicalSelectorError, match="synthetic derive failure"):
        derive_module._derive_replay(
            argparse.Namespace(
                out_dir=tmp_path / "audit", source_dir=tmp_path / "source"
            )
        )
    assert len(roots) == 1
    assert roots[0].parent == tmp_path.resolve()
    assert not roots[0].exists()


def test_replay_preflight_failure_does_not_create_spool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_preflight(_args):
        raise CanonicalSelectorError("source rejected")

    monkeypatch.setattr(derive_module, "_replay_preflight", fail_preflight)
    with pytest.raises(CanonicalSelectorError, match="source rejected"):
        derive_module._derive_replay(
            argparse.Namespace(
                out_dir=tmp_path / "audit", source_dir=tmp_path / "source"
            )
        )
    assert list(tmp_path.glob(".*.derive-spool-*")) == []


def test_explicit_scratch_overlap_is_rejected_before_mkdir(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    output = tmp_path / "output"
    scratch = output / "scratch"
    with pytest.raises(CanonicalSelectorError, match="scratch overlaps"):
        _validate_explicit_scratch(
            scratch, output_dir=output, sources=[source]
        )
    assert not output.exists()


def test_online_cohort_preflight_reads_manifests_without_loading_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_run = _canonical_dft_v2_fixture(tmp_path / "raw")

    def unexpected_load(*_args, **_kwargs):
        raise AssertionError("preflight decoded a complete attempt")

    monkeypatch.setattr(derive_module, "load_observed_attempt", unexpected_load)
    resolved = _resolve_online_runs(
        [RunSpec(label="run", path=raw_run)], total_rollouts=1
    )
    assert len(resolved) == 1
    assert resolved[0][0].label == "run"
    assert len(resolved[0][2]) == 1


def test_observed_derive_has_no_raw_attempt_or_schema_dependency() -> None:
    source = Path(derive_module.__file__).read_text(encoding="utf-8")

    for forbidden in (
        "tools.tt_audit_io",
        "AttemptData",
        "load_attempt(",
        "find_latest_attempt_dirs",
        "read_observed_attempt_identity",
        "resolve_audit_root(",
        "read_json(",
        "read_jsonl(",
        "batch_audit_v1.",
        '"audit_attempt_uuid"',
        '"audit_schema_version"',
    ):
        assert forbidden not in source


@pytest.mark.parametrize(
    ("field", "value", "error"),
    (
        ("owned_files", [], "identical basename sets"),
        (
            "cleanup_owned_files",
            ["optional.jsonl", "payload.json"],
            "identical basename sets",
        ),
        ("cleanup_owned_files", ["../escape.json"], "safe basename"),
        (
            "cleanup_owned_files",
            ["payload.json", "payload.json"],
            "sorted and unique",
        ),
    ),
)
def test_verifier_rejects_nonconverged_complete_owned_files(
    tmp_path: Path,
    field: str,
    value: list[str],
    error: str,
) -> None:
    root = tmp_path / "artifact"
    publisher = _publisher(root)
    publisher.start()
    publisher.write_json("payload.json", {"value": 1})
    publisher.complete()
    manifest = read_json(root / MANIFEST_FILE)
    manifest[field] = value
    write_json(root / MANIFEST_FILE, manifest)

    with pytest.raises(CanonicalSelectorError, match=error):
        verify_complete_artifact(
            root,
            expected_schema="test_artifact_v1",
            expected_payloads={"payload.json": "payload_v1"},
        )


def test_publisher_cleans_optional_payload_that_becomes_unavailable(tmp_path):
    root = tmp_path / "artifact"
    universe = {
        "payload.json": "payload_v1",
        "optional.jsonl": "optional_v1",
    }
    first = ArtifactPublisher(
        root,
        schema_version="test_artifact_v1",
        tool_version="test_tool_v1",
        payload_schemas=universe,
        cleanup_payload_schemas=universe,
        manifest_fields={"source_kind": "synthetic"},
    )
    first.start()
    first.write_json("payload.json", {"value": 1})
    first.write_jsonl("optional.jsonl", [{"optional": True}])
    first_manifest = first.complete()
    assert (root / "optional.jsonl").is_file()
    assert first_manifest["owned_files"] == sorted(universe)
    assert first_manifest["cleanup_owned_files"] == sorted(universe)

    second = ArtifactPublisher(
        root,
        schema_version="test_artifact_v1",
        tool_version="test_tool_v1",
        payload_schemas={"payload.json": "payload_v1"},
        cleanup_payload_schemas=universe,
        manifest_fields={"source_kind": "synthetic"},
    )
    second.start()
    second.write_json("payload.json", {"value": 2})
    manifest = second.complete()
    assert not (root / "optional.jsonl").exists()
    assert manifest["owned_files"] == ["payload.json"]
    assert manifest["cleanup_owned_files"] == ["payload.json"]


@pytest.mark.parametrize("existing", ("manifest", "payload", "temporary"))
def test_publisher_fails_closed_without_trusted_manifest(tmp_path, existing):
    root = tmp_path / "artifact"
    root.mkdir()
    if existing == "manifest":
        write_json(root / MANIFEST_FILE, {"schema_version": "foreign"})
    elif existing == "payload":
        write_json(root / "payload.json", {"user": True})
    else:
        write_json(root / ".payload.json.tmp-stale", {"partial": True})
    with pytest.raises(CanonicalSelectorError):
        _publisher(root).start()


def test_publisher_rejects_empty_same_version_cleanup_journal(tmp_path):
    root = tmp_path / "artifact"
    root.mkdir()
    write_json(
        root / MANIFEST_FILE,
        {
            "schema_version": "test_artifact_v1",
            "tool_version": "test_tool_v1",
            "status": "in_progress",
            "cleanup_owned_files": [],
            "owned_files": [],
        },
    )
    with pytest.raises(CanonicalSelectorError, match="untrusted manifest"):
        _publisher(root).start()


def test_publisher_rejects_symlink_boundaries(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(real, target_is_directory=True)
    with pytest.raises(CanonicalSelectorError):
        _publisher(alias).start()
    write_json(real / MANIFEST_FILE, {"schema_version": "x", "status": "complete"})
    with pytest.raises(CanonicalSelectorError):
        verify_complete_artifact(alias, expected_schema="x")


def test_publisher_exception_failed_but_baseexception_keeps_in_progress(tmp_path):
    normal_root = tmp_path / "normal"
    publisher = _publisher(normal_root)
    try:
        publisher.start()
        publisher.write_json("payload.json", {"value": 1})
        raise ValueError("boom")
    except Exception as exc:
        publisher.fail(exc)
    manifest = read_json(normal_root / MANIFEST_FILE)
    assert manifest["status"] == "failed"
    assert not (normal_root / "payload.json").exists()

    interrupted_root = tmp_path / "interrupted"
    publisher = _publisher(interrupted_root)
    publisher.start()
    publisher.write_json("payload.json", {"value": 1})
    try:
        raise KeyboardInterrupt
    except BaseException:
        pass
    assert read_json(interrupted_root / MANIFEST_FILE)["status"] == "in_progress"
    with pytest.raises(CanonicalSelectorError):
        verify_complete_artifact(interrupted_root, expected_schema="test_artifact_v1")


def test_verified_payload_rejects_hash_protected_nan(tmp_path):
    root = tmp_path / "artifact"
    publisher = _publisher(root, {"rows.jsonl": "rows_v1"})
    publisher.start()
    publisher.write_jsonl("rows.jsonl", [{"value": 1.0}])
    publisher.complete()
    path = root / "rows.jsonl"
    path.write_text('{"value":NaN}\n', encoding="utf-8")
    manifest = read_json(root / MANIFEST_FILE)
    content = path.read_bytes()
    import hashlib

    manifest["payloads"][0]["byte_count"] = len(content)
    manifest["payloads"][0]["sha256"] = hashlib.sha256(content).hexdigest()
    write_json(root / MANIFEST_FILE, manifest)
    artifact = verify_complete_artifact(
        root,
        expected_schema="test_artifact_v1",
        expected_payloads={"rows.jsonl": "rows_v1"},
    )
    with pytest.raises(CanonicalSelectorError):
        read_verified_jsonl(artifact, "rows.jsonl")


def test_inspect_stream_filter_retains_only_exact_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "artifact"
    publisher = _publisher(root, {"rows.jsonl": "rows_v1"})
    publisher.start()
    publisher.write_jsonl(
        "rows.jsonl",
        (
            {"payload": "x" * 4096, "run_id": "irrelevant"}
            for _ in range(100)
        ),
    )
    publisher.complete()
    artifact = verify_complete_artifact(
        root,
        expected_schema="test_artifact_v1",
        expected_payloads={"rows.jsonl": "rows_v1"},
    )
    yielded: list[int] = []

    def tracking_iterator(_artifact, basename):
        assert basename == "rows.jsonl"
        for index in range(100):
            yielded.append(index)
            yield {
                "attempt_uuid": "wanted-attempt" if index == 73 else "other-attempt",
                "ordinal": index,
                "rollout_id": 7 if index in {2, 73} else 8,
                "run_id": "target" if index in {2, 73} else "irrelevant",
                "selection_batch_id": "wanted-batch" if index == 73 else "other-batch",
            }

    monkeypatch.setattr(
        "tools.tt_canonical_selector.inspect.artifact_common.iter_verified_jsonl",
        tracking_iterator,
    )
    selected = _filtered_rows(
        artifact,
        ("rows.jsonl",),
        lambda row: row.get("run_id") == "target"
        and row.get("rollout_id") == 7
        and row.get("attempt_uuid") == "wanted-attempt"
        and row.get("selection_batch_id") == "wanted-batch",
        limit=1,
    )

    assert selected == [
        {
            "attempt_uuid": "wanted-attempt",
            "ordinal": 73,
            "rollout_id": 7,
            "run_id": "target",
            "selection_batch_id": "wanted-batch",
        }
    ]
    # The preview limit bounds retained decoded rows, but strict validation
    # still exhausts the complete JSONL stream.
    assert len(yielded) == 100


def test_synthetic_online_cli_validate_and_write(tmp_path):
    run = _canonical_dft_v2_fixture(tmp_path / "run")
    main(
        [
            "online",
            "--run",
            f"rep={run}",
            "--total-rollouts",
            "1",
            "--raw-score-direction",
            "minimize",
            "--raw-score-thresholds",
            "10,9",
            "--validate-only",
        ]
    )
    out = tmp_path / "derived"
    main(
        [
            "online",
            "--run",
            f"rep={run}",
            "--total-rollouts",
            "1",
            "--raw-score-direction",
            "minimize",
            "--raw-score-thresholds",
            "10,9",
            "--out-dir",
            str(out),
        ]
    )
    artifact = verify_complete_artifact(
        out,
        expected_schema=DERIVED_SCHEMA_VERSION,
        expected_payloads=DERIVED_PAYLOAD_SCHEMAS,
    )
    max_rows = read_verified_jsonl(artifact, MAX_ROLLOUT_FILE)
    slot_rows = read_verified_jsonl(artifact, "allocation_trace.jsonl")
    assert len(max_rows) == 1
    assert max_rows[0]["actual_max_gain"] is not None
    assert "actual_coverage_gain" not in max_rows[0]
    assert all(
        (row["actual_covered_best_before"] is not None) is row["selected_at_slot"]
        for row in slot_rows
    )
    assert all(row["geometry_allocation_type"] == "max" for row in slot_rows)
    assert all(
        (row["geometry_covered_best_before"] is not None) is row["selected_at_slot"]
        for row in slot_rows
    )
    tree_rollout = read_verified_jsonl(
        artifact, "source_tree_rollout_metrics.jsonl"
    )
    assert tree_rollout == [
        {
            **tree_rollout[0],
            "archive_node_count": 2,
            "archive_edge_count": 0,
            "leaf_count": 2,
            "internal_node_count": 0,
            "mean_historical_depth": 0,
            "max_historical_depth": 0,
            "mean_branching_factor": 0.0,
            "max_branching_factor": 0,
            "virtual_root_bootstrap_edges_excluded": True,
        }
    ]
    tree_candidates = read_verified_jsonl(
        artifact, "source_tree_candidate_metrics.jsonl"
    )
    assert {row["historical_lineage_path"][0] for row in tree_candidates} == {"seed-a", "seed-b"}
    assert all("canonical_genealogy_path" not in row for row in tree_candidates)
    assert all(row["is_initial_state"] for row in tree_candidates)
    assert all("q_dft" in row and "parent_prior" in row for row in tree_candidates)
    assert all("exact_evidence_count" in row for row in tree_candidates)
    assert all("rank_state_value" in row and "archive_index" in row for row in tree_candidates)
    assert len(read_verified_jsonl(artifact, "source_genealogy_pairs.jsonl")) == 1
    selected_genealogy_rows = read_verified_jsonl(
        artifact, "selected_genealogy_pairs.jsonl"
    )
    assert len(selected_genealogy_rows) == 2
    assert {row["evidence_kind"] for row in selected_genealogy_rows} == {
        "online_evaluated_genealogy",
        "online_quality_topk_genealogy_baseline",
    }
    pair = next(
        row
        for row in selected_genealogy_rows
        if row["evidence_kind"] == "online_evaluated_genealogy"
    )
    assert pair["genealogy_lca_state_id"] == PROBLEM_ROOT_ID
    assert pair["genealogy_relation"] == "cross_virtual_root"
    assert pair["genealogy_distance"] == 2
    selection_sets = read_verified_jsonl(artifact, "selection_sets.jsonl")
    assert selection_sets[0]["selected_state_ids"] == ["seed-a", "seed-b"]
    selection_members = read_verified_jsonl(artifact, "selection_members.jsonl")
    assert all(row["parent_selection_id"] for row in selection_members)
    bundles = read_verified_jsonl(artifact, "parent_bundles.jsonl")
    assert all(row["bundle_complete"] is True for row in bundles)
    assert all(row["observed_child_count"] == row["expected_child_count"] for row in bundles)
    assert all(row["sampler_reward_min"] <= row["sampler_reward_mean"] <= row["sampler_reward_max"] for row in bundles)
    assert all("sampler_reward_q90" in row and "raw_score_mean" in row for row in bundles)
    source_selections = read_verified_jsonl(
        artifact, "source_parent_selections.jsonl"
    )
    assert len(source_selections) == 2
    assert all(row["selection_status"] == "realized" for row in source_selections)
    source_attempts = read_verified_jsonl(artifact, "source_attempt_facts.jsonl")
    assert len(source_attempts) == 1
    assert source_attempts[0]["source_fact_scope"] == "full_attempt_ledger"
    assert source_attempts[0]["attempt_index"] == 0
    source_states = read_verified_jsonl(artifact, "source_state_facts.jsonl")
    assert {row["state_id"] for row in source_states} == {"seed-a", "seed-b", "child-state"}
    assert {row["source_fact_scope"] for row in source_states} == {
        "full_attempt_ledger"
    }
    assert verify_artifact(out)["schema_version"] == DERIVED_SCHEMA_VERSION
    source_children = read_verified_jsonl(artifact, "source_child_attempts.jsonl")
    assert len(source_children) == 4
    assert all(row["evidence_source"] == "execution_evidence_v2" for row in source_children)
    assert len(read_verified_jsonl(artifact, "source_sampler_events.jsonl")) == 2
    assert len(read_verified_jsonl(artifact, "source_generation_edges.jsonl")) == 1
    summary = read_json(out / "summary.json")
    assert summary["generation_evidence"] == {
        "child_attempt_count": 4,
        "generation_edge_completeness": "inserted_event_only",
        "identified_child_identity_count": 2,
        "identified_not_inserted_count": 1,
        "inserted_generation_edge_count": 1,
        "unresolved_child_identity_count": 2,
    }
    genealogy_pairs = read_verified_jsonl(artifact, "selected_genealogy_pairs.jsonl")
    assert all("sibling_pair" in row and "ancestor_descendant_pair" in row for row in genealogy_pairs)
    sensitivity = read_verified_jsonl(artifact, "frontier_prior_sensitivity.jsonl")
    assert [row["frontier_prior_c_test"] for row in sensitivity] == [
        0.25,
        0.5,
        0.75,
        1.0,
    ]
    candidate_sensitivity = read_verified_jsonl(
        artifact, "frontier_prior_candidate_sensitivity.jsonl"
    )
    assert len(candidate_sensitivity) == 4 * len(tree_candidates)
    assert all(
        row["rank_delta"]
        == row["variant_quality_rank"] - row["current_quality_rank"]
        for row in candidate_sensitivity
    )
    future_best = read_verified_jsonl(artifact, "future_best_ancestor_recall.jsonl")
    assert len(future_best) == 1
    assert future_best[0]["retrospective_observed_only"] is True
    decay = read_verified_jsonl(artifact, "subtree_outcome_decay.jsonl")
    assert decay
    assert all(row["selection_conditioned"] is True for row in decay)
    assert all(row["causal_decay_supported"] is False for row in decay)
    assert {row["outcome_field"] for row in decay} == {"sampler_reward_max"}
    assert {row["subtree_depth"] for row in decay} == {
        4, 8, 12, 16, 20, 24, 28, 32, 36, 40
    }
    assert all(row["position_in_subtree"] >= 1 for row in decay)
    assert {row["threshold_source"] for row in decay} == {
        "pre_rollout_sampler_reward_frontier"
    }
    assert all(isinstance(row["new_subtree_best"], bool) for row in decay)
    assert all(row["new_crossing"] is None for row in decay)
    raw_decay = read_verified_jsonl(artifact, "subtree_raw_score_decay.jsonl")
    assert {row["threshold_index"] for row in raw_decay} == {0, 1}
    assert {row["threshold_source"] for row in raw_decay} == {
        "configured_raw_score_threshold"
    }
    assert all(row["threshold_basis_available"] is True for row in raw_decay)
    assert all(isinstance(row["new_crossing"], bool) for row in raw_decay)
    assert any(row["new_crossing"] is True for row in raw_decay)
    tree_positions = read_verified_jsonl(
        artifact, "source_tree_candidate_metrics.jsonl"
    )
    assert {row["archive_position_ordinal"] for row in tree_positions} == {0, 1}
    assert {row["archive_position_percentile"] for row in tree_positions} == {
        0.0,
        1.0,
    }
    # K=M in this compact fixture, so there is no K+1..M fate cohort and the
    # optional capability is omitted rather than represented by fabricated rows.
    assert "candidate_fate.jsonl" not in artifact.payloads
    fingerprints = read_verified_jsonl(artifact, "run_fingerprint.jsonl")
    assert len(fingerprints) == 1 and fingerprints[0]["fingerprint"].startswith("sha256:")
    assert fingerprints[0]["source_contract"]["dft_resolved_k"] == 2
    assert (
        fingerprints[0]["source_contract"]["dft_formula_id"]
        == "dft_two_branch_exact_mean_v1"
    )
    crossings = read_verified_jsonl(artifact, "parent_outcome_joint_crossing.jsonl")
    assert len(crossings) == 2
    assert {row["outcome_field"] for row in crossings} == {"sampler_reward_max"}
    assert all(row["crossing_pair_count"] == 0 for row in crossings)
    assert all(
        row["joint_crossing_lift_skipped_reason"] == "missing_crossing_rate"
        for row in crossings
    )
    raw_crossings = read_verified_jsonl(
        artifact, "parent_raw_score_joint_crossing.jsonl"
    )
    nonzero = next(row for row in raw_crossings if row["independent_baseline"] > 0)
    assert nonzero["joint_crossing_lift"] == (
        nonzero["joint_crossing_rate"] / nonzero["independent_baseline"]
    )
    assert "conditional_cross_given_one_cross" in nonzero
    assert "unique_endpoint_crossing_rate" in nonzero
    distributions = read_verified_jsonl(artifact, "quality_distribution.jsonl")
    assert {row["scope"] for row in distributions} == {
        "source",
        "candidate_pool",
        "selected",
    }
    assert all(row["q_min"] <= row["q_median"] <= row["q_max"] for row in distributions)
    calibration_summary = read_verified_jsonl(
        artifact, "quality_calibration_summary.jsonl"
    )
    branch_summary = [
        row
        for row in calibration_summary
        if row["calibration_group"] == "quality_branch"
    ]
    exact_count_summary = [
        row
        for row in calibration_summary
        if row["calibration_group"] == "exact_evidence_count"
    ]
    assert {row["quality_branch"] for row in branch_summary} >= {"all"}
    assert {row["exact_evidence_count"] for row in exact_count_summary} == {0}
    assert all(row["quality_branch"] is None for row in exact_count_summary)
    assert all(row["selection_conditioned"] is True for row in calibration_summary)
    assert {row["outcome_field"] for row in calibration_summary} == {"u_next"}
    sampler_association_summary = read_verified_jsonl(
        artifact, "quality_sampler_reward_mean_association_summary.jsonl"
    )
    assert {
        row["outcome_field"] for row in sampler_association_summary
    } == {"sampler_reward_mean"}
    frontier = read_verified_jsonl(artifact, "frontier_curves.jsonl")
    assert frontier[0]["step_reward_count"] == 3
    assert frontier[0]["max_reward_up_to_step"] == frontier[0]["step_reward_max"]
    assert "retention_events.jsonl" in artifact.payloads


def test_portable_replay_pack_accepts_canonical_max_source(tmp_path: Path) -> None:
    run = _canonical_dft_v2_fixture(tmp_path / "max")
    source = tmp_path / "max-source"
    replay_main(
        [
            "pack",
            "--run",
            f"rep={run}",
            "--total-rollouts",
            "1",
            "--raw-score-direction",
            "minimize",
            "--raw-score-thresholds",
            "10,9",
            "--out-dir",
            str(source),
        ]
    )
    registry = read_json(source / "run_registry.json")
    assert registry["runs"][0]["adapter_id"] == "execution_evidence_v2_canonical_dft"
    assert registry["runs"][0]["source_allocation_type"] == "max"
    trace = read_jsonl(source / "source_selector_trace.jsonl")
    assert trace
    assert all(row["residual_before"] == [] for row in trace)
    assert all(
        bool(row["covered_best_before"]) is row["selected_at_slot"]
        for row in trace
    )
    replay_out = tmp_path / "max-source-replay"
    main(
        [
            "replay",
            "--source-dir",
            str(source),
            "--max-lambda-policy",
            'maximum={"type":"constant","value":0.5}',
            "--out-dir",
            str(replay_out),
        ]
    )
    replay_artifact = verify_complete_artifact(
        replay_out,
        expected_schema=REPLAY_AUDIT_SCHEMA_VERSION,
        expected_payloads=REPLAY_CORE_PAYLOAD_SCHEMAS,
    )
    assert len(read_verified_jsonl(replay_artifact, MAX_ROLLOUT_FILE)) == 1


def test_portable_online_state_facts_recheck_membership_and_ordinal_semantics():
    rows = [
        {
            "state_id": "root",
            "state_role": "bootstrap",
            "historical_parent_state_id": None,
            "historical_depth": 0,
            "state_contract_version": "immutable_v2",
            "insertion_ordinal": 0,
            "archive_membership_present": True,
            "archive_index_current": 0,
            "retained_parent_state_id": None,
            "retained_depth": 0,
            "retention_truncated": False,
        },
        {
            "state_id": "child",
            "state_role": "generated",
            "historical_parent_state_id": "root",
            "historical_depth": 1,
            "state_contract_version": "immutable_v2",
            "insertion_ordinal": 1,
            "archive_membership_present": True,
            "archive_index_current": 1,
            "retained_parent_state_id": "root",
            "retained_depth": 1,
            "retention_truncated": False,
        },
    ]
    _verify_online_state_fact_group(
        ("run", 0, "attempt"), rows, scope="full_attempt_ledger"
    )

    for index, field, value, message in (
        (1, "insertion_ordinal", 0, "insertion ordinals"),
        (1, "archive_index_current", 0, "membership indices"),
        (1, "retained_parent_state_id", None, "retained root"),
        (1, "retention_truncated", True, "retention_truncated"),
    ):
        tampered = [dict(row) for row in rows]
        tampered[index][field] = value
        with pytest.raises(CanonicalSelectorError, match=message):
            _verify_online_state_fact_group(
                ("run", 0, "attempt"),
                tampered,
                scope="full_attempt_ledger",
            )

    for contract in ("legacy_combined_v1", None):
        tampered = [{**row, "state_contract_version": contract} for row in rows]
        with pytest.raises(CanonicalSelectorError, match="requires immutable_v2"):
            _verify_online_state_fact_group(
                ("run", 0, "attempt"), tampered, scope="full_attempt_ledger",
            )


def test_online_structured_summary_matches_golden_and_inspect_aggregates(
    tmp_path: Path,
) -> None:
    golden = json.loads(
        (
            Path(__file__).parent
            / "fixtures"
            / "canonical_selector_diagnostics"
            / "online_structured_summary_golden_v1.json"
        ).read_text(encoding="utf-8")
    )
    run = _canonical_dft_v2_fixture(tmp_path / "run")
    out = tmp_path / "derived"
    main(
        [
            "online",
            "--run",
            f"oracle={run}",
            "--total-rollouts",
            "1",
            "--raw-score-direction",
            "minimize",
            "--raw-score-thresholds",
            "10,9",
            "--out-dir",
            str(out),
        ]
    )
    artifact = verify_complete_artifact(
        out,
        expected_schema=DERIVED_SCHEMA_VERSION,
        expected_payloads=DERIVED_PAYLOAD_SCHEMAS,
    )
    rollout_rows = read_verified_jsonl(artifact, ONLINE_ROLLOUT_SUMMARY_FILE)
    run_rows = read_verified_jsonl(artifact, ONLINE_RUN_SUMMARY_FILE)
    assert len(rollout_rows) == len(run_rows) == 1
    rollout_summary = rollout_rows[0]
    run_summary = run_rows[0]
    for field, expected in golden["expected_rollout"].items():
        assert rollout_summary[field] == expected
    for field, expected in golden["expected_run"].items():
        assert run_summary[field] == expected
    assert rollout_summary["source"] == golden["expected_source"]
    assert run_summary["source"] == {
        field: [value] for field, value in rollout_summary["source"].items()
    }

    def all_mapping_keys(value):
        if isinstance(value, dict):
            for key, child in value.items():
                yield key
                yield from all_mapping_keys(child)
        elif isinstance(value, list):
            for child in value:
                yield from all_mapping_keys(child)

    forbidden = set(golden["forbidden_canonical_summary_fields"])
    assert forbidden.isdisjoint(all_mapping_keys(rollout_summary))
    assert forbidden.isdisjoint(all_mapping_keys(run_summary))

    run_id = str(run_summary["run_id"])
    run_view = inspect_run(argparse.Namespace(input_dir=out, run_id=run_id))
    rollout_view = inspect_rollout(
        argparse.Namespace(
            input_dir=out,
            run_id=run_id,
            rollout_id=0,
            preview_limit=1,
        )
    )
    assert run_view["structured_run_summary"] == run_summary
    assert run_view["offline_eligibility"] == run_summary["offline_eligibility"]
    assert rollout_view["structured_rollout_summary"] == rollout_summary
    assert rollout_view["offline_eligibility"] == rollout_summary[
        "offline_eligibility"
    ]
    artifact_summary = read_json(out / "summary.json")
    assert artifact_summary["structured_online_summary"] == {
        "run_summary_count": 1,
        "rollout_summary_count": 1,
        "offline_statistics_eligible_run_count": 0,
        "offline_statistics_not_eligible_run_count": 1,
        "offline_statistics_reason_counts": {"child_disposition_evidence_not_available": 1},
    }


def test_online_eligibility_uses_explicit_event_and_bundle_evidence(
    tmp_path: Path,
) -> None:
    base = {
        "parity_status": "passed",
        "selected_parent_count": 2,
        "realized_parent_count": 2,
        "child_attempt_count": 4,
        "child_disposition_scope": "full_attempt_ledger",
        "incomplete_parent_bundle_count": 0,
        "missing_parent_bundle_count": 0,
        "mismatched_parent_bundle_count": 0,
        "sampler_event_scope": "full_attempt_ledger",
        "state_ledger_scope": "full_attempt_ledger",
    }
    complete_zero_event = derive_module._offline_rollout_eligibility(**base)
    assert complete_zero_event["runtime_dynamics"] == {
        "status": "eligible",
        "eligible": True,
        "reasons": [],
    }

    unavailable = derive_module._offline_rollout_eligibility(
        **{**base, "sampler_event_scope": "unavailable"}
    )
    assert unavailable["runtime_dynamics"] == {
        "status": "not_available",
        "eligible": False,
        "reasons": ["sampler_event_evidence_not_available"],
    }

    missing_bundle = derive_module._offline_rollout_eligibility(
        **{**base, "missing_parent_bundle_count": 1}
    )
    assert missing_bundle["observed_outcome_statistics"] == {
        "status": "ineligible",
        "eligible": False,
        "reasons": ["parent_bundle_missing"],
    }
    mismatched_bundle = derive_module._offline_rollout_eligibility(
        **{**base, "mismatched_parent_bundle_count": 1}
    )
    assert mismatched_bundle["observed_outcome_statistics"] == {
        "status": "ineligible",
        "eligible": False,
        "reasons": ["parent_bundle_identity_mismatch"],
    }


def test_online_derive_publishes_production_retention_and_puct_events(
    tmp_path: Path,
) -> None:
    run = _record_rollouts(tmp_path / "events", 1)
    out = tmp_path / "audit-with-events"
    main(
        [
            "online",
            "--run",
            f"events={run}",
            "--total-rollouts",
            "1",
            "--raw-score-direction",
            "minimize",
            "--raw-score-thresholds",
            "10",
            "--out-dir",
            str(out),
        ]
    )
    artifact = verify_complete_artifact(
        out,
        expected_schema=DERIVED_SCHEMA_VERSION,
        expected_payloads=DERIVED_PAYLOAD_SCHEMAS,
        optional_payloads=None,
    )
    retention = read_verified_jsonl(artifact, "retention_events.jsonl")
    inserted = [row for row in retention if row["retention_action"] == "inserted"]
    assert inserted and all(row["entered_buffer"] for row in inserted)
    puct = read_verified_jsonl(artifact, "puct_dynamics.jsonl")
    assert puct and all(row["stats_update_kind"] == "valued_child_stats_update" for row in puct)
    assert all(row["puct_T_delta"] == 1 for row in puct)


def test_online_candidate_fate_is_published_from_multistep_k_lt_m_run(
    tmp_path: Path,
) -> None:
    run = _record_rollouts(tmp_path / "candidate-fate-run", 11)
    out = tmp_path / "candidate-fate-audit"
    main(
        [
            "online",
            "--run",
            f"fate={run}",
            "--total-rollouts",
            "11",
            "--raw-score-direction",
            "minimize",
            "--raw-score-thresholds",
            "1",
            "--out-dir",
            str(out),
        ]
    )
    artifact = verify_complete_artifact(
        out,
        expected_schema=DERIVED_SCHEMA_VERSION,
        expected_payloads=DERIVED_PAYLOAD_SCHEMAS,
    )
    assert "candidate_fate.jsonl" in artifact.payloads
    rows = read_verified_jsonl(artifact, "candidate_fate.jsonl")
    first = next(
        row for row in rows
        if row["rollout_id"] == 0 and row["candidate_state_id"] == "initial_a"
    )
    assert first["later_selection_status"] == "not_selected_within_complete_window"
    assert first["followup_complete"] is True
    assert any(row["lookahead_censored"] for row in rows if row["rollout_id"] == 10)
    reselections = read_verified_jsonl(artifact, "first_exact_reselection.jsonl")
    assert {row["winner_curse_outcome_field"] for row in reselections} == {"u_next"}
    calibration = read_verified_jsonl(artifact, "quality_outcome_calibration.jsonl")
    assert any(row["outcome_status"] == "observed" for row in calibration)
    assert {row["calibration_outcome_field"] for row in calibration} == {"u_next"}


def test_online_mixed_profiles_receive_unique_stable_display_labels(tmp_path: Path) -> None:
    ranked = _record_rollouts(tmp_path / "ranked", 1, "ranked_topk", run_id="ranked")
    maximum = _record_rollouts(tmp_path / "maximum", 1, "max", run_id="maximum")
    out = tmp_path / "derived"
    main(
        [
            "online",
            "--run",
            f"ranked={ranked}",
            "--run",
            f"maximum={maximum}",
            "--total-rollouts",
            "1",
            "--raw-score-direction",
            "minimize",
            "--raw-score-thresholds",
            "10",
            "--out-dir",
            str(out),
        ]
    )
    registry = read_json(out / "run_registry.json")
    labels = [row["display_label"] for row in registry["profiles"]]
    assert len(labels) == len(set(labels)) == 2
    assert all(label.rsplit("_", 1)[-1].isalnum() for label in labels)
    artifact = verify_complete_artifact(
        out,
        expected_schema=DERIVED_SCHEMA_VERSION,
        expected_payloads=DERIVED_PAYLOAD_SCHEMAS,
    )
    trace = read_verified_jsonl(artifact, "allocation_trace.jsonl")
    assert {(row["run_id"], row["actual_phi"] is None) for row in trace} == {
        ("maximum", False),
        ("ranked", True),
    }
    assert all(row["geometry_phi"] for row in trace)
    max_metrics = read_verified_jsonl(artifact, "max_rollout_metrics.jsonl")
    assert [row["run_id"] for row in max_metrics] == ["maximum"]


def test_online_full_trace_tamper_fails(tmp_path, capsys):
    run = _canonical_dft_v2_fixture(tmp_path / "run", first_allocation_score=0.61)
    with pytest.raises(SystemExit):
        main(
            [
                "online",
                "--run",
                f"rep={run}",
                "--total-rollouts",
                "1",
                "--raw-score-direction",
                "minimize",
                "--raw-score-thresholds",
                "10",
                "--validate-only",
            ]
        )
    assert "trace allocation_score parity failed" in capsys.readouterr().err


def test_online_frontier_sensitivity_preserves_nonfinite_ranking_fallback(
    tmp_path: Path,
) -> None:
    run = _canonical_dft_v2_fixture(tmp_path / "nonfinite")
    out = tmp_path / "audit"
    main(
        [
            "online",
            "--run",
            f"nonfinite={run}",
            "--total-rollouts",
            "1",
            "--raw-score-direction",
            "minimize",
            "--raw-score-thresholds",
            "10",
            "--out-dir",
            str(out),
        ]
    )
    artifact = verify_complete_artifact(
        out,
        expected_schema=DERIVED_SCHEMA_VERSION,
        expected_payloads=DERIVED_PAYLOAD_SCHEMAS,
    )
    rows = read_verified_jsonl(artifact, "frontier_prior_sensitivity.jsonl")
    assert [row["frontier_prior_c_test"] for row in rows] == [0.25, 0.5, 0.75, 1.0]
    assert all(
        row["hypothetical_quality_topk_state_ids"] == ["seed-a", "seed-b"]
        for row in rows
    )


def test_bundle_history_consumes_canonical_fused_child_reward(tmp_path: Path):
    attempt_path = _canonical_dft_v2_fixture(tmp_path / "run")
    attempt = load_observed_attempt(attempt_path)
    first_child = {
        **attempt.children[0],
        "sampler_reward": 0.25,
        "sampler_reward_is_finite": True,
        "infra_excluded": False,
        "evidence_source": "failed_rollout_recorded_event",
    }
    attempt = replace(attempt, children=(first_child, *attempt.children[1:]))

    bundles = _bundle_history([attempt])

    assert 0.25 in bundles[0].finite_child_rewards
    assert bundles[0].infra_excluded is False


def test_cli_contract_requires_online_output_xor_and_replay_output():
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "online",
                "--run",
                "r=/tmp/x",
                "--total-rollouts",
                "1",
                "--raw-score-direction",
                "minimize",
                "--raw-score-thresholds",
                "1",
            ]
        )
    with pytest.raises(SystemExit):
        parser.parse_args(["replay", "--source-dir", "/tmp/x"])
    replay = parser.parse_args(
        [
            "replay",
            "--source-dir",
            "/tmp/source",
            "--max-lambda-policy",
            'fixed={"type":"constant","value":0.5}',
            "--out-dir",
            "/tmp/out",
        ]
    )
    assert replay.max_lambda_policy[0][0] == "fixed"


def test_dynamic_replay_source_policy_audit_and_inspection(tmp_path: Path) -> None:
    raw_run = _canonical_dft_v2_fixture(tmp_path / "raw")
    source = tmp_path / "source"
    replay_main(
        [
            "pack",
            "--run",
            f"custom={raw_run}",
            "--total-rollouts",
            "1",
            "--raw-score-direction",
            "minimize",
            "--raw-score-thresholds",
            "3,0",
            "--out-dir",
            str(source),
        ]
    )
    out = tmp_path / "audit"
    scratch = tmp_path / "scratch"
    main(
        [
            "replay",
            "--source-dir",
            str(source),
            "--max-lambda-policy",
            'fixed={"type":"constant","value":0.5}',
            "--scratch-dir",
            str(scratch),
            "--out-dir",
            str(out),
        ]
    )
    assert scratch.is_dir()
    assert list(scratch.iterdir()) == []
    artifact = verify_complete_artifact(
        out,
        expected_schema=REPLAY_AUDIT_SCHEMA_VERSION,
        expected_payloads=REPLAY_CORE_PAYLOAD_SCHEMAS,
    )
    assert artifact.manifest["artifact_kind"] == "canonical_replay_audit"
    assert artifact.manifest["compatibility_signature_id"] == read_json(
        source / "diagnostic_manifest.json"
    )["compatibility_signature_id"]
    assert artifact.manifest["source_manifest_sha256"] == sha256_file(
        source / "diagnostic_manifest.json"
    )
    rollouts = read_verified_jsonl(artifact, MAX_ROLLOUT_FILE)
    assert len(rollouts) == 1
    maximum = rollouts[0]
    assert maximum["actual_effective_lambda"] == 0.5
    assert maximum["actual_lambda_progress"] is None
    assert maximum["actual_max_gain"] is not None
    trace = read_verified_jsonl(artifact, "allocation_trace.jsonl")
    registry = read_json(out / "run_registry.json")
    ranked_id = next(
        row["profile_id"]
        for row in registry["profiles"]
        if row["canonical_profile"]["allocation_type"] == "ranked_topk"
    )
    assert all(
        row["actual_phi"] is None
        for row in trace
        if row["evaluated_profile_id"] == ranked_id
    )
    assert all(
        "actual_novelty" not in row
        for row in trace
        if row["evaluated_profile_id"] == ranked_id
    )
    assert all(row["geometry_allocation_type"] == "max" for row in trace)
    replay_genealogy = read_verified_jsonl(
        artifact, "selected_genealogy_pairs.jsonl"
    )
    assert {row["evidence_kind"] for row in replay_genealogy} == {
        "replay_evaluated_genealogy",
        "replay_quality_topk_genealogy_baseline",
    }
    critical = read_verified_jsonl(artifact, "critical_path_recall.jsonl")
    found = [row for row in critical if row["event_found"]]
    assert found
    complete = [row for row in found if row["source_chain_status"] == "complete_to_initial"]
    assert complete
    assert all(row["immediate_generator_selected"] for row in complete)
    assert all(row["retained_prefix_fraction"] == 1.0 for row in complete)
    assert all(row["complete_chain_recall"] == 1.0 for row in complete)
    audit_fingerprints = read_verified_jsonl(artifact, "run_fingerprint.jsonl")
    assert len(audit_fingerprints) == 1
    assert audit_fingerprints[0]["fingerprint"].startswith("sha256:")
    assert audit_fingerprints[0]["source_fingerprint"].startswith("sha256:")
    audit_summary = read_json(out / "summary.json")
    assert len(audit_summary["run_first_metrics"]["per_run"]) == 1
    assert audit_summary["source_run_summaries"][0]["run_id"] == (
        audit_fingerprints[0]["run_id"]
    )
    registry = read_json(source / "run_registry.json")
    run_id = registry["runs"][0]["run_id"]
    audit_registry = read_json(out / "run_registry.json")
    audit_run = audit_registry["runs"][0]
    source_profile = next(
        entry["canonical_profile"]
        for entry in audit_registry["profiles"]
        if entry["profile_id"] == audit_run["source_profile_id"]
    )
    assert source_profile["formula_id"] == "dft_two_branch_exact_mean_v1"
    assert all(
        entry["canonical_profile"]["formula_id"]
        == "dft_two_branch_exact_mean_v1"
        for entry in audit_registry["profiles"]
        if entry["profile_id"] in audit_run["evaluated_profile_ids"]
    )


    run_view = inspect_run(
        argparse.Namespace(input_dir=source, run_id=run_id)
    )
    assert run_view["run"]["label"] == "custom"
    rollout_view = inspect_rollout(
        argparse.Namespace(
            input_dir=source,
            run_id=run_id,
            rollout_id=0,
            preview_limit=2,
        )
    )
    assert rollout_view["source_batch"]["selection_batch_id"] == "batch-0"
    assert len(rollout_view["candidate_preview"]) == 2
    audit_run_view = inspect_run(
        argparse.Namespace(input_dir=out, source_dir=source, run_id=run_id)
    )
    assert audit_run_view["source_binding"]["status"] == "verified"
    assert audit_run_view["bound_source_evidence"]["run"]["run_id"] == run_id
    exact = rollouts[0]
    exact_view = inspect_location(
        argparse.Namespace(
            input_dir=out,
            source_dir=source,
            run_id=run_id,
            rollout_id=exact["rollout_id"],
            attempt_uuid=exact["attempt_uuid"],
            selection_batch_id=exact["selection_batch_id"],
            evaluated_profile_id=exact["evaluated_profile_id"],
            selector_slot=None,
            preview_limit=2,
        )
    )
    assert exact_view["source_binding"]["status"] == "verified"
    assert exact_view["bound_source_batch"]["run_id"] == run_id
    assert exact_view["source_tree_rollout"]["run_id"] == run_id
    assert exact_view["source_tree_rollout"]["rollout_id"] == exact["rollout_id"]
    assert exact_view["observed_source_outcome"] is not None
    unbound = inspect_run(argparse.Namespace(input_dir=out, run_id=run_id))
    assert unbound["source_binding"]["status"] == "not_loaded"
    assert unbound["bound_source_evidence"] is None

    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    repo_root = Path(__file__).resolve().parents[1]
    inspect_process = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.tt_canonical_selector.inspect",
            "--input-dir",
            str(source),
            "--mode",
            "rollout",
            "--run-id",
            run_id,
            "--rollout-id",
            "0",
        ],
        cwd=repo_root,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(inspect_process.stdout)["location"]["rollout_id"] == 0


def test_replay_routes_max_to_allocator_specific_metric_table(
    tmp_path: Path,
) -> None:
    raw_run = _canonical_dft_v2_fixture(tmp_path / "raw-mixed")
    source = tmp_path / "source-mixed"
    replay_main(
        [
            "pack",
            "--run",
            f"rep={raw_run}",
            "--total-rollouts",
            "1",
            "--out-dir",
            str(source),
        ]
    )
    out = tmp_path / "audit-mixed"
    main(
        [
            "replay",
            "--source-dir",
            str(source),
            "--max-lambda-policy",
            'maximum={"type":"constant","value":0.5}',
            "--out-dir",
            str(out),
        ]
    )
    artifact = verify_complete_artifact(
        out,
        expected_schema=REPLAY_AUDIT_SCHEMA_VERSION,
        expected_payloads=REPLAY_CORE_PAYLOAD_SCHEMAS,
    )
    max_rows = read_verified_jsonl(artifact, MAX_ROLLOUT_FILE)
    assert len(max_rows) == 1
    assert max_rows[0]["actual_max_gain"] is not None
    assert "actual_coverage_gain" not in max_rows[0]
    assert "actual_mean_novelty" not in max_rows[0]
    assert max_rows[0]["actual_quality_regret"] is not None

    registry = read_json(out / "run_registry.json")
    allocation_types = {
        row["canonical_profile"]["allocation_type"]
        for row in registry["profiles"]
        if row["canonical_profile"]["profile_kind"] == "evaluated_allocation"
    }
    assert allocation_types == {"ranked_topk", "max"}
    trace = read_verified_jsonl(artifact, "allocation_trace.jsonl")
    max_profile_id = max_rows[0]["evaluated_profile_id"]
    max_trace = [row for row in trace if row["evaluated_profile_id"] == max_profile_id]
    assert max_trace
    assert all("actual_residual_before" not in row for row in max_trace)
    assert all(
        (row["actual_covered_best_before"] is not None)
        is row["selected_at_slot"]
        for row in max_trace
    )

    duplicate_out = tmp_path / "duplicate-label"
    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "replay",
                "--source-dir",
                str(source),
                "--max-lambda-policy",
                'same={"type":"constant","value":0.5}',
                "--max-lambda-policy",
                'same={"type":"constant","value":0.5}',
                "--out-dir",
                str(duplicate_out),
            ]
        )
    assert exc_info.value.code == 1
    assert not duplicate_out.exists()


def test_replay_derive_rejects_rehashed_nondense_source_pair_grid(
    tmp_path: Path,
) -> None:
    raw_run = _canonical_dft_v2_fixture(tmp_path / "raw-pair")
    source = tmp_path / "source-pair"
    replay_main(
        [
            "pack",
            "--run",
            f"pair={raw_run}",
            "--total-rollouts",
            "1",
            "--out-dir",
            str(source),
        ]
    )
    pair_path = source / "source_genealogy_pairs.jsonl"
    pair_rows = read_jsonl(pair_path)
    assert len(pair_rows) == 1
    pair_rows[0]["right_slot"] = pair_rows[0]["left_slot"]
    write_jsonl(pair_path, pair_rows)
    _rehash_replay_source_payload(source, pair_path.name)

    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "replay",
                "--source-dir",
                str(source),
                "--out-dir",
                str(tmp_path / "rejected-pair-audit"),
            ]
        )
    assert exc_info.value.code == 1


def test_replay_derive_rejects_rehashed_unordered_candidate_primary_key(
    tmp_path: Path,
) -> None:
    raw_run = _canonical_dft_v2_fixture(tmp_path / "raw-order")
    source = tmp_path / "source-order"
    replay_main(
        [
            "pack",
            "--run",
            f"ordered={raw_run}",
            "--total-rollouts",
            "1",
            "--out-dir",
            str(source),
        ]
    )
    candidate_path = source / "source_candidates.jsonl"
    rows = read_jsonl(candidate_path)
    assert len(rows) >= 2
    rows[0], rows[1] = rows[1], rows[0]
    write_jsonl(candidate_path, rows)
    _rehash_replay_source_payload(source, candidate_path.name)

    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "replay",
                "--source-dir",
                str(source),
                "--out-dir",
                str(tmp_path / "rejected-order-audit"),
            ]
        )
    assert exc_info.value.code == 1
    assert list(tmp_path.glob(".*.derive-spool-*")) == []


def test_replay_derive_rejects_rehashed_unstable_initial_group(
    tmp_path: Path,
) -> None:
    raw_run = _record_rollouts(tmp_path / "raw", 2)
    source = tmp_path / "source-root"
    replay_main(
        [
            "pack",
            "--run",
            f"root={raw_run}",
            "--total-rollouts",
            "2",
            "--out-dir",
            str(source),
        ]
    )
    candidate_path = source / "source_candidates.jsonl"
    candidates = read_jsonl(candidate_path)
    second_root = sorted(
        (
            row
            for row in candidates
            if row["rollout_id"] == 1 and row["historical_depth"] == 0
        ),
        key=lambda row: str(row["candidate_state_id"]),
    )[-1]
    second_root["candidate_state_id"] = "replacement-bootstrap"
    second_root["historical_lineage_path"] = ["replacement-bootstrap"]
    second_root["retained_lineage_path"] = ["replacement-bootstrap"]
    write_jsonl(candidate_path, candidates)
    _rehash_replay_source_payload(source, candidate_path.name)

    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "replay",
                "--source-dir",
                str(source),
                "--out-dir",
                str(tmp_path / "rejected-root-audit"),
            ]
        )
    assert exc_info.value.code == 1


def test_replay_source_profile_preserves_observed_selector_identity(tmp_path: Path) -> None:
    raw_run = _canonical_dft_v2_fixture(tmp_path / "raw")
    source = tmp_path / "source"
    replay_main(
        [
            "pack",
            "--run",
            f"observed={raw_run}",
            "--total-rollouts",
            "1",
            "--out-dir",
            str(source),
        ]
    )
    audit = tmp_path / "audit"
    main(
        [
            "replay",
            "--source-dir",
            str(source),
            "--out-dir",
            str(audit),
        ]
    )
    registry = read_json(audit / "run_registry.json")
    run = registry["runs"][0]
    source_profile = next(
        entry["canonical_profile"]
        for entry in registry["profiles"]
        if entry["profile_id"] == run["source_profile_id"]
    )
    assert source_profile["profile_kind"] == "portable_source_archive"
    assert source_profile["selector_schema_version"] == "max_selector_v1"
    assert source_profile["allocation_type"] == "max"
    assert source_profile["actual_topology"] == (
        "shared_problem_root_generated_ancestors"
    )
    assert source_profile["normalized_lambda_policy"] == {
        "type": "constant",
        "value": 0.5,
    }
    assert source_profile["formula_id"] == "dft_two_branch_exact_mean_v1"


def test_replay_accepts_centered_sigmoid_policy_from_production_parser(
    tmp_path: Path,
) -> None:
    raw_run = _record_rollouts(tmp_path / "raw", 2)
    source = tmp_path / "source"
    replay_main(
        [
            "pack",
            "--run",
            f"renamed={raw_run}",
            "--total-rollouts",
            "2",
            "--out-dir",
            str(source),
        ]
    )
    out = tmp_path / "audit"
    main(
        [
            "replay",
            "--source-dir",
            str(source),
            "--max-lambda-policy",
            'sigmoid={"type":"centered_sigmoid_v1"}',
            "--out-dir",
            str(out),
        ]
    )
    artifact = verify_complete_artifact(
        out,
        expected_schema=REPLAY_AUDIT_SCHEMA_VERSION,
        expected_payloads=REPLAY_CORE_PAYLOAD_SCHEMAS,
    )
    rows = read_verified_jsonl(artifact, MAX_ROLLOUT_FILE)
    sigmoid = [row for row in rows if row["actual_effective_lambda"] is not None]
    assert [row["actual_effective_lambda"] for row in sigmoid] == [0.0, 1.0]
    assert [row["actual_lambda_progress"] for row in sigmoid] == [0.0, 1.0]
    repo_root = Path(__file__).resolve().parents[1]
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    verify_process = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.tt_canonical_selector.verify",
            "--input-dir",
            str(out),
        ],
        cwd=repo_root,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(verify_process.stdout)["status"] == "verified"
