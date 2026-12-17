from __future__ import annotations

import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
OPENEVOLVE_ROOT = ROOT / "openevolve_adapted"
if str(OPENEVOLVE_ROOT) not in sys.path:
    sys.path.insert(0, str(OPENEVOLVE_ROOT))

from openevolve.evolving_gym.execution_evidence import (  # noqa: E402
    AttemptEvidence,
    EvidenceContractError,
    EvidenceStatus,
    ExecutionEvidenceReader,
    ExecutionEvidenceWriter,
)
from openevolve.evolving_gym.execution_evidence_registry import (  # noqa: E402
    ExecutionEvidenceRunRegistryWriter,
    RUN_REGISTRY_FILENAME,
    load_execution_evidence_run_registry,
    verify_execution_evidence_run,
)
from tests.test_tt_execution_evidence_v2 import _run  # noqa: E402
from tools.tt_canonical_selector.common import CanonicalSelectorError  # noqa: E402
from tools.tt_canonical_selector.evidence import (  # noqa: E402
    find_observed_attempt_dirs,
)
from tools.tt_canonical_selector.verify import verify_artifact  # noqa: E402


def _write_attempt(
    root: Path,
    run,
    *,
    rollout_id: int,
    attempt_id: str,
    status: EvidenceStatus,
):
    registry_writer = ExecutionEvidenceRunRegistryWriter(root, run)
    invocation_id = f"invocation:{attempt_id}"
    registered = registry_writer.begin_attempt(
        rollout_id=rollout_id,
        attempt_id=attempt_id,
        invocation_id=invocation_id,
    )
    leaf = root / registered.leaf_path
    writer = ExecutionEvidenceWriter(leaf, run)
    writer.write(
        AttemptEvidence(
            attempt_id=attempt_id,
            rollout_id=rollout_id,
            attempt_index=registered.attempt_index,
            invocation_id=invocation_id,
        )
    )
    if status is EvidenceStatus.COMPLETE:
        writer.complete()
        registry_writer.finalize_attempt(
            attempt_id,
            status=status,
        )
    else:
        writer.mark_incomplete("synthetic_sink_failure")
        registry_writer.finalize_attempt(
            attempt_id,
            status=status,
            incomplete_reason="synthetic_sink_failure",
        )
    return registered, leaf


def _complete_two_rollout_run(root: Path):
    run = replace(_run(), total_rollouts=2)
    first, first_leaf = _write_attempt(
        root,
        run,
        rollout_id=0,
        attempt_id="attempt-r0",
        status=EvidenceStatus.COMPLETE,
    )
    second, second_leaf = _write_attempt(
        root,
        run,
        rollout_id=1,
        attempt_id="attempt-r1",
        status=EvidenceStatus.COMPLETE,
    )
    return run, (first, second), (first_leaf, second_leaf)


def test_registry_tracks_retry_indices_latest_chosen_and_run_lifecycle(tmp_path):
    root = tmp_path / "records" / "execution_evidence_v2"
    run = replace(_run(), total_rollouts=2)

    failed, _failed_leaf = _write_attempt(
        root,
        run,
        rollout_id=0,
        attempt_id="attempt-r0-failed",
        status=EvidenceStatus.INCOMPLETE,
    )
    assert failed.attempt_index == 0
    failed_registry = load_execution_evidence_run_registry(root)
    assert failed_registry.status == EvidenceStatus.INCOMPLETE.value
    assert failed_registry.rollouts[0].latest_attempt_id == failed.attempt_id
    assert failed_registry.rollouts[0].chosen_attempt_id is None
    assert failed_registry.rollouts[1].status == "pending"

    retry, _retry_leaf = _write_attempt(
        root,
        run,
        rollout_id=0,
        attempt_id="attempt-r0-retry",
        status=EvidenceStatus.COMPLETE,
    )
    assert retry.attempt_index == 1
    retry_registry = load_execution_evidence_run_registry(root)
    assert retry_registry.status == EvidenceStatus.IN_PROGRESS.value
    assert retry_registry.rollouts[0].latest_attempt_id == retry.attempt_id
    assert retry_registry.rollouts[0].chosen_attempt_id == retry.attempt_id

    final, _final_leaf = _write_attempt(
        root,
        run,
        rollout_id=1,
        attempt_id="attempt-r1",
        status=EvidenceStatus.COMPLETE,
    )
    assert final.attempt_index == 0
    registry = verify_execution_evidence_run(root)
    assert registry.status == EvidenceStatus.COMPLETE.value
    assert registry.completed_at_unix_s is not None
    assert [row.attempt_index for row in registry.attempts] == [0, 1, 0]
    assert [row.attempt_id for row in registry.chosen_attempts] == [
        "attempt-r0-retry",
        "attempt-r1",
    ]
    assert all(row.manifest_sha256 for row in registry.attempts)
    assert find_observed_attempt_dirs(root, total_rollouts=2) == [
        (root / registry.chosen_attempts[0].leaf_path).resolve(),
        (root / registry.chosen_attempts[1].leaf_path).resolve(),
    ]


def test_registry_rejects_duplicate_attempt_identity_without_overwriting(tmp_path):
    root = tmp_path / "execution_evidence_v2"
    run = replace(_run(), total_rollouts=2)
    registry_writer = ExecutionEvidenceRunRegistryWriter(root, run)
    registry_writer.begin_attempt(
        rollout_id=0,
        attempt_id="duplicate-attempt",
        invocation_id="first-invocation",
    )

    with pytest.raises(EvidenceContractError, match="duplicate run attempt_id"):
        registry_writer.begin_attempt(
            rollout_id=1,
            attempt_id="duplicate-attempt",
            invocation_id="second-invocation",
        )

    registry = load_execution_evidence_run_registry(root)
    assert [(row.rollout_id, row.attempt_index) for row in registry.attempts] == [(0, 0)]


@pytest.mark.parametrize("mutation", ["missing", "tampered", "duplicate", "unknown"])
def test_complete_registry_fails_closed_on_missing_tampered_or_duplicate_binding(
    tmp_path,
    mutation,
):
    root = tmp_path / "execution_evidence_v2"
    _run_value, _attempts, leaves = _complete_two_rollout_run(root)

    if mutation == "missing":
        shutil.rmtree(leaves[0])
        expected = "file set mismatch"
    elif mutation == "tampered":
        manifest = leaves[0] / "manifest.json"
        manifest.write_bytes(manifest.read_bytes() + b" ")
        expected = "manifest digest mismatch"
    elif mutation == "duplicate":
        registry_path = root / RUN_REGISTRY_FILENAME
        payload = json.loads(registry_path.read_text(encoding="utf-8"))
        payload["attempts"].append(dict(payload["attempts"][0]))
        registry_path.write_text(json.dumps(payload), encoding="utf-8")
        expected = "duplicate attempt_id|attempt_index values are not contiguous"
    else:
        (root / "unexpected").mkdir()
        expected = "file set mismatch"

    with pytest.raises(EvidenceContractError, match=expected):
        verify_execution_evidence_run(root)


def test_registry_and_leaf_verification_are_relocation_safe(tmp_path):
    source = tmp_path / "source" / "execution_evidence_v2"
    _complete_two_rollout_run(source)
    moved = tmp_path / "moved" / "nested" / "execution_evidence_v2"
    shutil.copytree(source, moved)

    registry = verify_execution_evidence_run(moved)
    assert registry.root == moved.resolve()
    assert all(not Path(row.leaf_path).is_absolute() for row in registry.attempts)
    public_result = verify_artifact(moved)
    assert public_result["schema_version"] == "execution_evidence_run_registry_v1"
    assert public_result["attempt_count"] == 2
    assert public_result["rollout_count"] == 2


def test_public_verify_rejects_dual_authoritative_manifests(tmp_path):
    root = tmp_path / "execution_evidence_v2"
    _complete_two_rollout_run(root)
    (root / "manifest.json").write_text("{}", encoding="utf-8")

    with pytest.raises(CanonicalSelectorError, match="ambiguous authoritative manifests"):
        verify_artifact(root)


def test_registry_writer_rejects_symlinked_ancestor_before_touch(tmp_path):
    actual = tmp_path / "actual"
    actual.mkdir()
    linked = tmp_path / "linked"
    linked.symlink_to(actual, target_is_directory=True)
    root = linked / "records" / "execution_evidence_v2"
    registry_writer = ExecutionEvidenceRunRegistryWriter(
        root,
        replace(_run(), total_rollouts=1),
    )

    with pytest.raises(EvidenceContractError, match="must not traverse a symlink"):
        registry_writer.begin_attempt(
            rollout_id=0,
            attempt_id="unsafe-attempt",
            invocation_id="unsafe-invocation",
        )
    assert not (actual / "records").exists()


def test_legacy_root_without_registry_remains_leaf_readable_not_run_complete(tmp_path):
    run = replace(_run(), total_rollouts=1)
    root = tmp_path / "execution_evidence_v2"
    leaf = root / "rollout_0000000_attempt_legacy-attempt"
    writer = ExecutionEvidenceWriter(leaf, run)
    writer.write(
        AttemptEvidence(
            attempt_id="legacy-attempt",
            rollout_id=0,
            attempt_index=0,
            invocation_id="legacy-invocation",
        )
    )
    writer.complete()

    assert next(ExecutionEvidenceReader(leaf).iter_attempts()).attempt_id == "legacy-attempt"
    assert verify_artifact(leaf)["schema_version"] == "execution_evidence_v2"
    with pytest.raises(EvidenceContractError, match="run registry"):
        verify_execution_evidence_run(root)


def test_extend_completed_registry_and_verify_immutable_prefix(tmp_path):
    from openevolve.evolving_gym.execution_evidence_registry import run_identity_sha256
    root = tmp_path / "evidence"
    original, _, leaves = _complete_two_rollout_run(root)
    frozen = [(leaf / "manifest.json").read_bytes() for leaf in leaves]
    continuation = replace(original, total_rollouts=4, provenance={
        **original.provenance, "checkpoint_prefixes": [[2, run_identity_sha256(original)]],
    })
    for r in (2, 3):
        _write_attempt(root, continuation, rollout_id=r, attempt_id=f"attempt-r{r}", status=EvidenceStatus.COMPLETE)
    registry = verify_execution_evidence_run(root, require_complete=True)
    assert registry.total_rollouts == 4
    assert [registry.identity_at(i) for i in range(4)] == [run_identity_sha256(original)] * 2 + [run_identity_sha256(continuation)] * 2
    assert [(leaf / "manifest.json").read_bytes() for leaf in leaves] == frozen
