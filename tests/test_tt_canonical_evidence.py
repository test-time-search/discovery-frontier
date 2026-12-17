from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

from tests.test_tt_execution_evidence_adapter import _canonical_dft_v2_fixture
from tools.tt_canonical_selector.evidence import (
    DERIVED_ONLY_FIELD_FAMILIES,
    EXECUTION_EVIDENCE_V2_ONLINE_ADAPTERS,
    FIELD_OWNERSHIP_CONTRACT,
    ActualExecutionAttestation,
    CanonicalSourceFacts,
    EvidenceAdapterError,
    FieldOwner,
    field_ownership_contract,
    find_observed_attempt_dirs,
    load_observed_attempt,
    raw_adapter_registry,
)


def test_field_ownership_contract_separates_persisted_evidence_from_analysis() -> None:
    rendered = field_ownership_contract()
    assert rendered["schema_version"] == "canonical_evidence_field_ownership_v1"
    assert set(rendered["field_families"]) == set(FIELD_OWNERSHIP_CONTRACT)
    assert DERIVED_ONLY_FIELD_FAMILIES == {
        "tree_or_genealogy_aggregate",
        "selector_analysis",
        "outcome_analysis",
        "analysis_eligibility",
    }
    for name, rule in FIELD_OWNERSHIP_CONTRACT.items():
        if rule.owner is FieldOwner.DERIVED_ANALYSIS:
            assert rule.producer_persisted is False, name
            assert rule.canonical_source_persisted is False, name
        else:
            assert rule.producer_persisted is True, name
            assert rule.canonical_source_persisted is True, name
    registry = raw_adapter_registry()
    assert registry["schema_version"] == "canonical_raw_adapter_registry_v1"
    assert {
        (row["raw_schema_version"], row["selector_schema_version"])
        for row in registry["adapters"]
    } == {
        ("execution_evidence_v2", "canonical_dft.ranked_topk"),
        ("execution_evidence_v2", "canonical_dft.hard_lineage_greedy"),
        ("execution_evidence_v2", "max_selector_v1"),
    }


def test_v2_max_registry_uses_selector_schema_identity() -> None:
    registry = raw_adapter_registry()
    max_rows = [
        row
        for row in registry["adapters"]
        if row["raw_schema_version"] == "execution_evidence_v2"
        and row["allocation_type"] == "max"
    ]
    assert len(max_rows) == 1
    assert max_rows[0]["selector_schema_version"] == "max_selector_v1"
    assert (
        "execution_evidence_v2",
        "max_selector_v1",
    ) in EXECUTION_EVIDENCE_V2_ONLINE_ADAPTERS
    assert (
        "execution_evidence_v2",
        "canonical_dft.shared_root_max",
    ) not in EXECUTION_EVIDENCE_V2_ONLINE_ADAPTERS


def test_canonical_adapter_exposes_source_and_actual_as_distinct_objects(tmp_path: Path) -> None:
    root = _canonical_dft_v2_fixture(tmp_path / "v2")
    evidence = load_observed_attempt(root).canonical

    assert isinstance(evidence.source, CanonicalSourceFacts)
    assert isinstance(evidence.actual, ActualExecutionAttestation)
    assert evidence.source.contract.adapter_id == "execution_evidence_v2_canonical_dft"
    assert evidence.source.contract.allocation_type == "max"
    assert evidence.source.identity == evidence.actual.identity
    assert evidence.actual.selected_state_ids == ("seed-a", "seed-b")
    assert {row.state_id for row in evidence.source.candidates} == {"seed-a", "seed-b"}
    assert {row.state_id for row in evidence.actual.candidates} == {"seed-a", "seed-b"}
    assert len(evidence.actual.allocation_steps) == 3


def test_observed_input_requires_execution_evidence_v2(tmp_path: Path) -> None:
    (tmp_path / "manifest.json").write_text('{"schema_version":"unknown"}', encoding="utf-8")
    with pytest.raises(EvidenceAdapterError, match="expected an execution_evidence_v2 root or attempt"):
        find_observed_attempt_dirs(tmp_path)


def test_replay_business_layer_has_no_raw_schema_dependency() -> None:
    replay_source = (
        Path(__file__).resolve().parents[1]
        / "tools"
        / "tt_canonical_selector"
        / "replay.py"
    ).read_text(encoding="utf-8")
    forbidden = (
        "tools.tt_audit_io",
        "AttemptData",
        "RAW_FILE_NAMES",
        "batch_audit_v1.",
        "audit_attempt_uuid",
        "candidate_rank_table",
        "selector_decision_trace",
        "rollout_child_table",
        "sampler_event_log",
        "normalize_evidence_sampler_events",
    )
    assert [name for name in forbidden if name in replay_source] == []


def test_online_derive_import_does_not_load_replay_packer() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import tools.tt_canonical_selector.derive; "
                "assert 'tools.tt_canonical_selector.replay' not in sys.modules"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
