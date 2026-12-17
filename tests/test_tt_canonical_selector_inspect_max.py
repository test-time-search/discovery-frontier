from __future__ import annotations

import argparse
from pathlib import Path

from tools.tt_canonical_selector import common as artifact_common
from tools.tt_canonical_selector.derive import main as derive_main
from tools.tt_canonical_selector.inspect import inspect_location, inspect_rollout
from tools.tt_canonical_selector.replay import main as replay_main
from tests.test_tt_execution_evidence_adapter import _canonical_dft_v2_fixture


def _write_replay_audit(
    tmp_path: Path,
    *,
    name: str,
    policy_args: list[str],
) -> Path:
    raw_run = _canonical_dft_v2_fixture(tmp_path / f"raw-{name}")
    source = tmp_path / f"source-{name}"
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
    audit = tmp_path / f"audit-{name}"
    derive_main(
        [
            "replay",
            "--source-dir",
            str(source),
            *policy_args,
            "--out-dir",
            str(audit),
        ]
    )
    return audit


def _selection_sets(root: Path) -> list[dict[str, object]]:
    artifact = artifact_common.verify_complete_artifact(
        root,
        expected_schema=artifact_common.REPLAY_AUDIT_SCHEMA_VERSION,
        expected_payloads=artifact_common.REPLAY_CORE_PAYLOAD_SCHEMAS,
    )
    return artifact_common.read_verified_jsonl(
        artifact, artifact_common.SELECTION_SETS_FILE
    )


def _inspect_selection(root: Path, selection: dict[str, object]) -> dict[str, object]:
    return inspect_location(
        argparse.Namespace(
            input_dir=root,
            run_id=selection["run_id"],
            rollout_id=selection["rollout_id"],
            attempt_uuid=selection["attempt_uuid"],
            selection_batch_id=selection["selection_batch_id"],
            evaluated_profile_id=selection["evaluated_profile_id"],
            selector_slot=None,
            preview_limit=2,
        )
    )


def _by_allocation_type(root: Path) -> dict[str, dict[str, object]]:
    return {
        str(row["allocation_type"]): row
        for row in _selection_sets(root)
    }


def test_inspect_current_v3_max_only_routes_max_metrics(tmp_path: Path) -> None:
    audit = _write_replay_audit(
        tmp_path,
        name="max-only",
        policy_args=[
            "--max-lambda-policy",
            'maximum={"type":"constant","value":0.5}',
        ],
    )
    selections = _by_allocation_type(audit)
    assert set(selections) == {"ranked_topk", "max"}

    view = _inspect_selection(audit, selections["max"])
    assert view["selection_set"] == selections["max"]
    assert view["rollout_metrics"]["actual_max_gain"] is not None
    assert "actual_coverage_gain" not in view["rollout_metrics"]

    rollout = inspect_rollout(
        argparse.Namespace(
            input_dir=audit,
            run_id=selections["max"]["run_id"],
            rollout_id=0,
            preview_limit=2,
        )
    )
    assert rollout["location"]["selection_batch_id"] == "batch-0"


def test_inspect_current_v3_routes_max_and_ranked_profiles(tmp_path: Path) -> None:
    audit = _write_replay_audit(
        tmp_path,
        name="max-and-ranked",
        policy_args=[
            "--max-lambda-policy",
            'maximum={"type":"constant","value":0.5}',
        ],
    )
    selections = _by_allocation_type(audit)
    assert set(selections) == {"ranked_topk", "max"}

    ranked_view = _inspect_selection(audit, selections["ranked_topk"])
    max_view = _inspect_selection(audit, selections["max"])
    assert ranked_view["selection_set"] == selections["ranked_topk"]
    assert ranked_view["rollout_metrics"] is None
    assert max_view["rollout_metrics"]["actual_max_gain"] is not None
    assert "actual_coverage_gain" not in max_view["rollout_metrics"]


def test_inspect_current_v3_quality_only_uses_general_selection_evidence(
    tmp_path: Path,
) -> None:
    audit = _write_replay_audit(
        tmp_path,
        name="quality-only",
        policy_args=[],
    )
    selections = _by_allocation_type(audit)
    assert set(selections) == {"ranked_topk"}

    view = _inspect_selection(audit, selections["ranked_topk"])
    assert view["selection_set"] == selections["ranked_topk"]
    assert view["rollout_metrics"] is None

    rollout = inspect_rollout(
        argparse.Namespace(
            input_dir=audit,
            run_id=selections["ranked_topk"]["run_id"],
            rollout_id=0,
            preview_limit=2,
        )
    )
    assert rollout["location"]["selection_batch_id"] == "batch-0"
