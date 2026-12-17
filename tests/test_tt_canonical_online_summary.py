from __future__ import annotations

import math
from statistics import mean

import pytest

from tools.tt_canonical_selector.common import (
    ALL_AUDIT_PAYLOAD_SCHEMAS,
    ARTIFACT_ID_EXCLUDED_FIELDS_BY_SCHEMA,
    ONLINE_AUDIT_SCHEMA_VERSION,
    ONLINE_ROLLOUT_SUMMARY_FILE,
    ONLINE_RUN_SUMMARY_FILE,
    ArtifactPublisher,
    verify_complete_artifact,
)
from tools.tt_canonical_selector.derive import (
    CanonicalSelectorError,
    _canonical_child_outcome_summary,
    _run_child_outcome_summary,
)


def _legacy_reference(children: list[dict[str, object]]) -> dict[str, object]:
    def finite(field: str) -> list[float]:
        return [
            float(row[field])
            for row in children
            if isinstance(row.get(field), (int, float))
            and not isinstance(row.get(field), bool)
            and math.isfinite(float(row[field]))
        ]

    rewards = finite("sampler_reward")
    raw_scores = finite("raw_score")
    scored = [
        (float(row["sampler_reward"]), row)
        for row in children
        if isinstance(row.get("sampler_reward"), (int, float))
        and not isinstance(row.get("sampler_reward"), bool)
        and math.isfinite(float(row["sampler_reward"]))
    ]
    best = max(scored, key=lambda item: item[0])[1] if scored else None

    def stats(values: list[float]) -> dict[str, object]:
        return {
            "count": len(values),
            "mean": mean(values) if values else None,
            "min": min(values) if values else None,
            "max": max(values) if values else None,
        }

    return {
        "num_child_rows": len(children),
        "num_entered_train_batch": sum(
            row.get("entered_train_batch") is True for row in children
        ),
        "num_entered_parent_buffer_immediate": sum(
            row.get("entered_parent_buffer_immediate") is True for row in children
        ),
        "reward": stats(rewards),
        "raw_score": stats(raw_scores),
        "best_child_attempt_id": best.get("child_attempt_id") if best else None,
        "best_child_state_id": best.get("child_state_id") if best else None,
        "best_sampler_reward": (
            float(best["sampler_reward"]) if best is not None else None
        ),
        "best_raw_score": (
            float(best["raw_score"])
            if best is not None
            and isinstance(best.get("raw_score"), (int, float))
            and math.isfinite(float(best["raw_score"]))
            else None
        ),
    }


def _child(
    child_attempt_id: str,
    *,
    reward: float | None,
    raw_score: float | None,
    child_state_id: str,
    parent_selection_id: str,
    parent_state_id: str,
    entered_train: bool = False,
    entered_buffer: bool = False,
) -> dict[str, object]:
    return {
        "child_attempt_id": child_attempt_id,
        "child_state_id": child_state_id,
        "parent_selection_id": parent_selection_id,
        "parent_state_id": parent_state_id,
        "sampler_reward": reward,
        "sampler_reward_is_finite": reward is not None,
        "raw_score": raw_score,
        "raw_score_is_finite": raw_score is not None,
        "entered_train_batch": entered_train,
        "entered_parent_buffer_immediate": entered_buffer,
    }


def test_rollout_child_summary_is_numeric_legacy_equivalent() -> None:
    children = [
        _child(
            "child-a",
            reward=0.2,
            raw_score=8.0,
            child_state_id="state-a",
            parent_selection_id="selection-a",
            parent_state_id="parent-a",
            entered_train=True,
        ),
        _child(
            "child-b",
            reward=0.9,
            raw_score=11.0,
            child_state_id="state-b",
            parent_selection_id="selection-b",
            parent_state_id="parent-b",
            entered_buffer=True,
        ),
        _child(
            "child-c",
            reward=None,
            raw_score=None,
            child_state_id="state-c",
            parent_selection_id="selection-c",
            parent_state_id="parent-c",
        ),
    ]
    legacy = _legacy_reference(children)
    actual = _canonical_child_outcome_summary(children, context="fixture")

    assert actual["child_row_count"] == legacy["num_child_rows"]
    assert actual["entered_train_batch_count"] == legacy["num_entered_train_batch"]
    assert (
        actual["entered_parent_buffer_immediate_count"]
        == legacy["num_entered_parent_buffer_immediate"]
    )
    for canonical_name, legacy_name in (
        ("sampler_reward_distribution", "reward"),
        ("raw_score_distribution", "raw_score"),
    ):
        distribution = actual[canonical_name]
        assert distribution["finite_count"] == legacy[legacy_name]["count"]
        assert distribution["mean"] == legacy[legacy_name]["mean"]
        assert distribution["min"] == legacy[legacy_name]["min"]
        assert distribution["max"] == legacy[legacy_name]["max"]
        assert distribution["null_or_non_finite_count"] == 1
    best = actual["best_by_sampler_reward"]
    assert best["sampler_reward"] == legacy["best_sampler_reward"] == 0.9
    assert best["raw_score"] == legacy["best_raw_score"] == 11.0
    assert best["child_attempt_id"] == legacy["best_child_attempt_id"] == "child-b"
    assert best["child_state_id"] == legacy["best_child_state_id"] == "state-b"
    assert best["parent_selection_id"] == "selection-b"
    assert best["parent_state_id"] == "parent-b"


def test_run_summary_binds_every_global_best_field_to_reward_winner() -> None:
    rollout_rows = []
    for rollout_id, attempt_uuid, reward, raw, child_id, state_id, parent_id in (
        (0, "attempt-0", 0.7, 1.0, "child-0", "state-0", "parent-0"),
        (1, "attempt-1", 0.9, 50.0, "child-1", "state-1", "parent-1"),
        (2, "attempt-2", None, None, None, None, None),
    ):
        children = (
            []
            if child_id is None
            else [
                _child(
                    child_id,
                    reward=reward,
                    raw_score=raw,
                    child_state_id=state_id,
                    parent_selection_id=f"selection-{rollout_id}",
                    parent_state_id=parent_id,
                )
            ]
        )
        rollout_rows.append(
            {
                "rollout_id": rollout_id,
                "attempt_uuid": attempt_uuid,
                "selection_batch_id": f"batch-{rollout_id}",
                "child_outcome": _canonical_child_outcome_summary(
                    children, context=f"rollout-{rollout_id}"
                ),
            }
        )

    summary = _run_child_outcome_summary(rollout_rows)
    assert summary["rollout_with_finite_best_reward_count"] == 2
    assert summary["mean_step_best_sampler_reward"] == pytest.approx(0.8)
    assert summary["global_best_by_sampler_reward"] == {
        "rollout_id": 1,
        "attempt_uuid": "attempt-1",
        "selection_batch_id": "batch-1",
        "sampler_reward": 0.9,
        "raw_score": 50.0,
        "child_attempt_id": "child-1",
        "child_state_id": "state-1",
        "parent_selection_id": "selection-1",
        "parent_state_id": "parent-1",
        "source_child_row_index": 0,
    }


def test_child_summary_rejects_finite_flag_drift() -> None:
    child = _child(
        "child",
        reward=0.5,
        raw_score=1.0,
        child_state_id="state",
        parent_selection_id="selection",
        parent_state_id="parent",
    )
    child["sampler_reward_is_finite"] = False
    with pytest.raises(CanonicalSelectorError, match="finite flag mismatch"):
        _canonical_child_outcome_summary([child], context="fixture")


def test_structured_summary_payload_schemas_are_versioned_for_new_contract() -> None:
    assert (
        ALL_AUDIT_PAYLOAD_SCHEMAS["online_rollout_summary.jsonl"]
        == "canonical_selector_online_rollout_summary_v2"
    )
    assert (
        ALL_AUDIT_PAYLOAD_SCHEMAS["online_run_summary.jsonl"]
        == "canonical_selector_online_run_summary_v2"
    )


def test_online_v3_verifier_rejects_retired_summary_v1(
    tmp_path,
) -> None:
    required_file = "required.jsonl"
    legacy_schemas = {
        required_file: "required_v1",
        ONLINE_ROLLOUT_SUMMARY_FILE: "canonical_selector_online_rollout_summary_v1",
        ONLINE_RUN_SUMMARY_FILE: "canonical_selector_online_run_summary_v1",
    }
    publisher = ArtifactPublisher(
        tmp_path / "legacy-online-v3",
        schema_version=ONLINE_AUDIT_SCHEMA_VERSION,
        tool_version="summary-schema-test",
        payload_schemas=legacy_schemas,
        manifest_fields={"artifact_kind": "canonical_online_audit"},
    )
    publisher.start()
    publisher.write_jsonl(required_file, [{"value": 1}])
    publisher.write_jsonl(ONLINE_ROLLOUT_SUMMARY_FILE, [{"rollout_id": 0}])
    publisher.write_jsonl(ONLINE_RUN_SUMMARY_FILE, [{"run_id": "run-0"}])
    publisher.complete(
        artifact_id_excluded_fields=ARTIFACT_ID_EXCLUDED_FIELDS_BY_SCHEMA[
            ONLINE_AUDIT_SCHEMA_VERSION
        ]
    )

    current_required_schemas = {
        required_file: "required_v1",
        ONLINE_ROLLOUT_SUMMARY_FILE: ALL_AUDIT_PAYLOAD_SCHEMAS[
            ONLINE_ROLLOUT_SUMMARY_FILE
        ],
        ONLINE_RUN_SUMMARY_FILE: ALL_AUDIT_PAYLOAD_SCHEMAS[ONLINE_RUN_SUMMARY_FILE],
    }
    with pytest.raises(CanonicalSelectorError, match="payload schema mismatch"):
        verify_complete_artifact(
            publisher.out_dir,
            expected_schema=ONLINE_AUDIT_SCHEMA_VERSION,
            expected_payloads=current_required_schemas,
            optional_payloads={},
        )
