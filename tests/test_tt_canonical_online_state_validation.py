from __future__ import annotations

import pytest

from tools.tt_canonical_selector.evidence import (
    EvidenceAdapterError,
    validate_run_state_evidence,
)


def _state(
    *,
    rollout_id: int,
    attempt_uuid: str,
    scope: str,
    origin_id: str | None,
) -> dict[str, object]:
    return {
        "run_id": "run-a",
        "rollout_id": rollout_id,
        "attempt_uuid": attempt_uuid,
        "state_id": "state-a",
        "state_role": "generated",
        "historical_parent_state_id": "root",
        "historical_depth": 1,
        "historical_path_source": "historical_snapshot",
        "origin_child_attempt_id": origin_id,
        "origin_child_attempt_scope": scope,
        "insertion_ordinal": 1,
        "state_contract_version": "immutable_v2",
        "source_fact_scope": "full_attempt_ledger",
        "typed_extensions": [
            {
                "extension_type": "tt.state",
                "schema_version": "v2",
                "payload": {"program_id": "program-a"},
            }
        ],
    }


def _child(
    *,
    rollout_id: int = 0,
    attempt_uuid: str = "attempt-0",
    child_id: str = "child-0",
) -> dict[str, object]:
    return {
        "run_id": "run-a",
        "rollout_id": rollout_id,
        "attempt_uuid": attempt_uuid,
        "child_attempt_id": child_id,
        "child_state_id": "state-a",
    }


def test_run_state_validator_accepts_local_then_prior_origin() -> None:
    validate_run_state_evidence(
        state_facts=(
            _state(
                rollout_id=0,
                attempt_uuid="attempt-0",
                scope="local_attempt",
                origin_id="child-0",
            ),
            _state(
                rollout_id=1,
                attempt_uuid="attempt-1",
                scope="prior_attempt",
                origin_id="child-0",
            ),
        ),
        child_attempts=(_child(),),
    )


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        ("immutable", "changes immutable fields"),
        ("missing_origin", "origin child FK does not resolve"),
        ("wrong_local_scope", "local origin child is not local"),
        ("wrong_prior_order", "prior origin child is not prior"),
    ),
)
def test_run_state_validator_rejects_inconsistent_or_unresolved_origin(
    mutation: str,
    message: str,
) -> None:
    first = _state(
        rollout_id=0,
        attempt_uuid="attempt-0",
        scope="local_attempt",
        origin_id="child-0",
    )
    second = _state(
        rollout_id=1,
        attempt_uuid="attempt-1",
        scope="prior_attempt",
        origin_id="child-0",
    )
    children = [_child()]
    states = [first, second]
    if mutation == "immutable":
        second["historical_parent_state_id"] = "different-parent"
    elif mutation == "missing_origin":
        second["origin_child_attempt_id"] = "missing-child"
        states = [second]
    elif mutation == "wrong_local_scope":
        second["origin_child_attempt_scope"] = "local_attempt"
    elif mutation == "wrong_prior_order":
        children = [
            _child(
                rollout_id=1,
                attempt_uuid="attempt-1",
            )
        ]
        states = [second]

    with pytest.raises(EvidenceAdapterError, match=message):
        validate_run_state_evidence(
            state_facts=states,
            child_attempts=children,
        )
