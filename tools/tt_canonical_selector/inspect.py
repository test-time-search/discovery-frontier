#!/usr/bin/env python3
"""Read one exact location from a complete canonical selector artifact."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
ADAPTED_ROOT = REPO_ROOT / "openevolve_adapted"
for import_root in (REPO_ROOT, ADAPTED_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from tools.tt_canonical_selector import common as artifact_common  # noqa: E402
from tools.tt_canonical_selector import replay_contract  # noqa: E402


SUPPORTED_AUDIT_SCHEMAS = frozenset(
    {
        artifact_common.ONLINE_AUDIT_SCHEMA_VERSION,
        artifact_common.PUCT_ONLINE_AUDIT_SCHEMA_VERSION,
        artifact_common.REPLAY_AUDIT_SCHEMA_VERSION,
    }
)
REPLAY_SOURCE_SCHEMA = replay_contract.REPLAY_SOURCE_SCHEMA_VERSION
ONLINE_INSPECTION_SCHEMAS = frozenset(
    {
        artifact_common.ONLINE_AUDIT_SCHEMA_VERSION,
        artifact_common.PUCT_ONLINE_AUDIT_SCHEMA_VERSION,
    }
)
ONLINE_RUN_INSPECTION_SCHEMA = "canonical_selector_online_run_inspection_v1"
ONLINE_ROLLOUT_INSPECTION_SCHEMA = (
    "canonical_selector_online_rollout_inspection_v1"
)


class InspectError(RuntimeError):
    """The requested exact artifact location is absent or ambiguous."""


ArtifactView = tuple[Any, dict[str, Any]]
RowPredicate = Callable[[Mapping[str, Any]], bool]


def _read_artifact(input_dir: Path) -> ArtifactView:
    verifier = getattr(artifact_common, "verify_complete_artifact", None)
    read_json_payload = getattr(artifact_common, "read_verified_json", None)
    iter_jsonl_payload = getattr(artifact_common, "iter_verified_jsonl", None)
    if verifier is None or read_json_payload is None or iter_jsonl_payload is None:
        raise InspectError("canonical verified artifact APIs are unavailable")
    manifest = artifact_common.read_json(input_dir.expanduser() / artifact_common.MANIFEST_FILE)
    schema = manifest.get("schema_version")
    if schema == REPLAY_SOURCE_SCHEMA:
        required = replay_contract.REPLAY_SOURCE_CORE_PAYLOAD_SCHEMAS
        optional = replay_contract.REPLAY_SOURCE_PAYLOAD_SCHEMAS
    elif schema not in SUPPORTED_AUDIT_SCHEMAS:
        raise InspectError(f"unsupported canonical audit schema: {schema!r}")
    else:
        optional = None
        if schema == artifact_common.PUCT_ONLINE_AUDIT_SCHEMA_VERSION:
            required = artifact_common.PUCT_ONLINE_V4_PAYLOAD_SCHEMAS
            optional = artifact_common.PUCT_ONLINE_V4_PAYLOAD_SCHEMAS
        elif schema == artifact_common.ONLINE_AUDIT_SCHEMA_VERSION:
            required = artifact_common.ONLINE_CORE_PAYLOAD_SCHEMAS
        else:
            required = artifact_common.REPLAY_CORE_PAYLOAD_SCHEMAS
    artifact = verifier(
        input_dir.expanduser(),
        expected_schema=schema,
        expected_payloads=required,
        optional_payloads=optional,
    )
    registry = read_json_payload(artifact, "run_registry.json")
    return artifact, registry


def _table_name(artifact: Any, current: str) -> str | None:
    if current in artifact.payloads:
        return current
    return None


def _filtered_rows(
    artifact: Any,
    basenames: Sequence[str | None],
    predicate: RowPredicate,
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Stream complete tables while retaining only requested matching rows.

    Even after ``limit`` rows have been retained, the iterator is exhausted so
    strict JSON validation still covers the entire authenticated payload.
    """

    selected: list[dict[str, Any]] = []
    for basename in basenames:
        if basename is None or basename not in artifact.payloads:
            continue
        for row in artifact_common.iter_verified_jsonl(artifact, basename):
            if predicate(row) and (limit is None or len(selected) < limit):
                selected.append(row)
    return selected


def _matching_count(artifact: Any, basename: str, predicate: RowPredicate) -> int:
    return sum(
        1
        for row in artifact_common.iter_verified_jsonl(artifact, basename)
        if predicate(row)
    )


def _categorical_counts(
    artifact: Any,
    basename: str,
    predicate: RowPredicate,
    *,
    fields: Sequence[str],
) -> dict[str, Any]:
    counts = {field: {} for field in fields}
    total = 0
    if basename not in artifact.payloads:
        return {**{f"by_{field}": {} for field in fields}, "total": 0}
    for row in artifact_common.iter_verified_jsonl(artifact, basename):
        if not predicate(row):
            continue
        total += 1
        for field in fields:
            value = str(row.get(field))
            field_counts = counts[field]
            field_counts[value] = field_counts.get(value, 0) + 1
    return {
        **{
            f"by_{field}": dict(sorted(field_counts.items()))
            for field, field_counts in counts.items()
        },
        "total": total,
    }


def _read_bound_source(
    args: argparse.Namespace,
    audit_artifact: Any,
    audit_registry: Mapping[str, Any],
) -> ArtifactView | None:
    source_dir = getattr(args, "source_dir", None)
    if source_dir is None:
        return None
    if audit_artifact.manifest.get("schema_version") not in {
        artifact_common.REPLAY_AUDIT_SCHEMA_VERSION,
    }:
        raise InspectError("--source-dir is only valid for a replay audit input")
    source = _read_artifact(Path(source_dir))
    source_artifact, source_registry = source
    if source_artifact.manifest.get("schema_version") != REPLAY_SOURCE_SCHEMA:
        raise InspectError("--source-dir is not a canonical replay source")
    expected_digest = audit_artifact.manifest.get("source_manifest_sha256")
    actual_digest = artifact_common.sha256_file(
        source_artifact.root / artifact_common.MANIFEST_FILE
    )
    if expected_digest != actual_digest:
        raise InspectError("replay audit/source manifest binding mismatch")
    source_artifact_id = source_artifact.manifest.get("artifact_id")
    if (
        not isinstance(source_artifact_id, str)
        or audit_artifact.manifest.get("source_artifact_id") != source_artifact_id
    ):
        raise InspectError("replay audit/source semantic artifact binding mismatch")
    if audit_artifact.manifest.get("compatibility_signature_id") != (
        source_artifact.manifest.get("compatibility_signature_id")
    ):
        raise InspectError("replay audit/source compatibility signature mismatch")
    audit_runs = audit_registry.get("runs")
    source_runs = source_registry.get("runs")
    if not isinstance(audit_runs, list) or not isinstance(source_runs, list):
        raise InspectError("bound replay registries must contain runs")
    audit_by_id = {
        row.get("run_id"): row for row in audit_runs if isinstance(row, dict)
    }
    source_by_id = {
        row.get("run_id"): row for row in source_runs if isinstance(row, dict)
    }
    if set(audit_by_id) != set(source_by_id):
        raise InspectError("replay audit/source run grid mismatch")
    source_fingerprints = {
        row.get("run_id"): row.get("fingerprint")
        for row in artifact_common.iter_verified_jsonl(
            source_artifact, "run_fingerprint.jsonl"
        )
    }
    if set(source_fingerprints) != set(source_by_id) or any(
        audit_by_id[run_id].get("source_fingerprint") != fingerprint
        for run_id, fingerprint in source_fingerprints.items()
    ):
        raise InspectError("replay audit/source run fingerprint binding mismatch")
    return source


def _source_binding_state(
    artifact: Any,
    source: ArtifactView | None,
) -> dict[str, Any]:
    if artifact.manifest.get("schema_version") not in {
        artifact_common.REPLAY_AUDIT_SCHEMA_VERSION,
    }:
        return {"status": "not_applicable", "reason": None}
    if source is None:
        return {
            "status": "not_loaded",
            "reason": "supply --source-dir to inspect bound observed-source evidence",
        }
    return {
        "status": "verified",
        "reason": None,
        "source_artifact_id": source[0].manifest.get("artifact_id"),
        "source_manifest_sha256": artifact.manifest.get("source_manifest_sha256"),
    }


def inspect_run(args: argparse.Namespace) -> dict[str, Any]:
    artifact, registry = _read_artifact(args.input_dir)
    source = _read_bound_source(args, artifact, registry)
    online_inspection = (
        artifact.manifest.get("schema_version") in ONLINE_INSPECTION_SCHEMAS
    )
    runs = registry.get("runs")
    if not isinstance(runs, list):
        raise InspectError("run_registry.runs must be a list")
    run = _unique(
        [row for row in runs if isinstance(row, dict) and row.get("run_id") == args.run_id],
        description="run_id",
    )
    def run_match(row: Mapping[str, Any]) -> bool:
        return row.get("run_id") == args.run_id

    jsonl_basenames = sorted(
        basename for basename in artifact.payloads if basename.endswith(".jsonl")
    )
    table_counts = {
        basename: _matching_count(artifact, basename, run_match)
        for basename in jsonl_basenames
    }
    fingerprints = _filtered_rows(
        artifact, ("run_fingerprint.jsonl",), run_match
    )
    if len(fingerprints) > 1:
        raise InspectError("run fingerprint is not unique")
    summary = artifact_common.read_verified_json(artifact, "summary.json")
    structured_summaries = _filtered_rows(
        artifact,
        (artifact_common.ONLINE_RUN_SUMMARY_FILE,),
        run_match,
    )
    if len(structured_summaries) > 1:
        raise InspectError("online run summary is not unique")
    structured_summary = structured_summaries[0] if structured_summaries else None
    structured_rollout_summaries = (
        sorted(
            _filtered_rows(
                artifact,
                (artifact_common.ONLINE_ROLLOUT_SUMMARY_FILE,),
                run_match,
            ),
            key=lambda row: (
                int(row["rollout_id"]),
                str(row.get("attempt_uuid")),
                str(row.get("selection_batch_id")),
            ),
        )
        if online_inspection
        else []
    )
    rollout_summary_keys = [
        (
            row.get("rollout_id"),
            row.get("attempt_uuid"),
            row.get("selection_batch_id"),
        )
        for row in structured_rollout_summaries
    ]
    if len(rollout_summary_keys) != len(set(rollout_summary_keys)):
        raise InspectError("online rollout summary identity is not unique")
    if (
        structured_summary is not None
        and structured_summary.get("rollout_count") is not None
        and structured_summary.get("rollout_count")
        != len(structured_rollout_summaries)
    ):
        raise InspectError("online run/rollout summary count mismatch")
    source_attempt_facts = (
        sorted(
            _filtered_rows(
                artifact,
                ("source_attempt_facts.jsonl",),
                run_match,
            ),
            key=lambda row: (
                int(row["rollout_id"]),
                int(row.get("attempt_index") or 0),
                str(row.get("attempt_uuid")),
            ),
        )
        if online_inspection
        else []
    )
    source_run_evidence = None
    if source is not None:
        source_artifact, source_registry = source
        source_run = _unique(
            [
                row
                for row in source_registry.get("runs", [])
                if isinstance(row, dict) and row.get("run_id") == args.run_id
            ],
            description="bound source run_id",
        )
        source_fingerprint = _unique(
            _filtered_rows(
                source_artifact,
                ("run_fingerprint.jsonl",),
                run_match,
            ),
            description="bound source run fingerprint",
        )
        source_jsonl_basenames = sorted(
            basename
            for basename in source_artifact.payloads
            if basename.endswith(".jsonl")
        )
        source_run_evidence = {
            "run": source_run,
            "run_fingerprint": source_fingerprint,
            "table_record_counts": {
                basename: _matching_count(source_artifact, basename, run_match)
                for basename in source_jsonl_basenames
            },
            "artifact_summary": artifact_common.read_verified_json(
                source_artifact, "summary.json"
            ),
        }
    return {
        "schema_version": (
            ONLINE_RUN_INSPECTION_SCHEMA
            if online_inspection
            else "canonical_selector_run_inspection_v2"
        ),
        "artifact_kind": artifact.manifest.get("artifact_kind"),
        "run": run,
        "run_fingerprint": fingerprints[0] if fingerprints else None,
        "table_record_counts": table_counts,
        "artifact_capabilities": artifact.manifest.get("capabilities", {}),
        "artifact_summary": summary,
        "structured_run_summary": structured_summary,
        **(
            {
                "structured_rollout_summaries": structured_rollout_summaries,
                "source_attempt_facts": source_attempt_facts,
            }
            if online_inspection
            else {}
        ),
        "offline_eligibility": (
            structured_summary.get("offline_eligibility")
            if structured_summary is not None
            else None
        ),
        "source_binding": _source_binding_state(artifact, source),
        "bound_source_evidence": source_run_evidence,
    }


def inspect_rollout(args: argparse.Namespace) -> dict[str, Any]:
    artifact, registry = _read_artifact(args.input_dir)
    source = _read_bound_source(args, artifact, registry)
    online_inspection = (
        artifact.manifest.get("schema_version") in ONLINE_INSPECTION_SCHEMAS
    )
    runs = registry.get("runs")
    if not isinstance(runs, list):
        raise InspectError("run_registry.runs must be a list")
    run = _unique(
        [row for row in runs if isinstance(row, dict) and row.get("run_id") == args.run_id],
        description="run_id",
    )
    def rollout_match(row: Mapping[str, Any]) -> bool:
        return (
            row.get("run_id") == args.run_id
            and row.get("rollout_id") == args.rollout_id
        )

    identity_rows: list[dict[str, Any]] = []
    identity_basenames = (
        (
            "source_tree_rollout_metrics.jsonl",
            "selection_sets.jsonl",
            "max_rollout_metrics.jsonl",
            "source_attempt_facts.jsonl",
        )
        if online_inspection
        else (
            "source_attempt_facts.jsonl",
            "source_batches.jsonl",
            "source_tree_rollout_metrics.jsonl",
            "selection_sets.jsonl",
            "max_rollout_metrics.jsonl",
        )
    )
    for basename in identity_basenames:
        identity_rows = _filtered_rows(artifact, (basename,), rollout_match)
        if identity_rows:
            break
    if not identity_rows:
        raise InspectError("run/rollout matched no source or audit batch")
    batches = sorted(
        {
            (
                row.get("attempt_uuid"),
                row.get("selection_batch_id"),
            )
            for row in identity_rows
        },
        key=lambda item: (str(item[0]), str(item[1])),
    )
    if len(batches) != 1:
        raise InspectError(f"run/rollout matched {len(batches)} batch identities")
    attempt_uuid, batch_id = batches[0]

    def attempt_match(row: Mapping[str, Any]) -> bool:
        return rollout_match(row) and row.get("attempt_uuid") == attempt_uuid

    source_artifact = source[0] if source is not None else artifact

    def preview(*basenames: str, source_evidence: bool = False) -> list[dict[str, Any]]:
        row_artifact = source_artifact if source_evidence else artifact
        return _filtered_rows(
            row_artifact,
            basenames,
            rollout_match,
            limit=args.preview_limit,
        )

    tree_rollout = preview("source_tree_rollout_metrics.jsonl", source_evidence=True)
    source_batch = preview(
        artifact_common.SOURCE_SELECTION_BATCHES_FILE,
        "source_batches.jsonl",
        source_evidence=True,
    )
    source_attempt_facts = _filtered_rows(
        source_artifact,
        ("source_attempt_facts.jsonl",),
        attempt_match,
    )
    if len(source_attempt_facts) > 1:
        raise InspectError("online source attempt fact is not unique")
    structured_summaries = _filtered_rows(
        artifact,
        (artifact_common.ONLINE_ROLLOUT_SUMMARY_FILE,),
        rollout_match,
    )
    if len(structured_summaries) > 1:
        raise InspectError("online rollout summary is not unique")
    structured_summary = structured_summaries[0] if structured_summaries else None
    if structured_summary is not None and any(
        structured_summary.get(field) is not None
        and structured_summary.get(field) != expected
        for field, expected in (
            ("attempt_uuid", attempt_uuid),
            ("selection_batch_id", batch_id),
        )
    ):
        raise InspectError("online rollout summary identity mismatch")
    source_parent_selections = (
        _filtered_rows(
            source_artifact,
            ("source_parent_selections.jsonl",),
            attempt_match,
        )
        if online_inspection
        else []
    )
    parent_bundles = (
        _filtered_rows(
            source_artifact,
            ("parent_bundles.jsonl",),
            attempt_match,
        )
        if online_inspection
        else []
    )
    selected_genealogy_pairs = (
        _filtered_rows(
            artifact,
            ("selected_genealogy_pairs.jsonl",),
            attempt_match,
        )
        if online_inspection
        else []
    )
    selection_members = (
        _filtered_rows(
            artifact,
            ("selection_members.jsonl",),
            attempt_match,
        )
        if online_inspection
        else []
    )
    selected_tree_metrics = (
        _filtered_rows(
            artifact,
            ("tree_selected_metrics.jsonl",),
            attempt_match,
        )
        if online_inspection
        else []
    )
    selected_candidate_facts = (
        sorted(
            _filtered_rows(
                source_artifact,
                ("source_tree_candidate_metrics.jsonl",),
                lambda row: attempt_match(row)
                and row.get("selected_slot") is not None,
            ),
            key=lambda row: int(row["selected_slot"]),
        )
        if online_inspection
        else []
    )
    sampler_event_counts = (
        _categorical_counts(
            source_artifact,
            "source_sampler_events.jsonl",
            attempt_match,
            fields=(
                "event_category",
                "event_reason",
                "event_stage",
                "topk_update_semantics",
                "stats_update_source",
                "stats_update_applies_before_buffer_filter",
            ),
        )
        if online_inspection
        else {}
    )
    return {
        "schema_version": (
            ONLINE_ROLLOUT_INSPECTION_SCHEMA
            if online_inspection
            else "canonical_selector_rollout_inspection_v2"
        ),
        "artifact_kind": artifact.manifest.get("artifact_kind"),
        "run": run,
        "location": {
            "run_id": args.run_id,
            "rollout_id": args.rollout_id,
            "attempt_uuid": attempt_uuid,
            "selection_batch_id": batch_id,
        },
        "source_batch": source_batch[0] if source_batch else None,
        "source_attempt_fact": source_attempt_facts[0] if source_attempt_facts else None,
        "source_state_preview": preview(
            "source_state_facts.jsonl", source_evidence=True
        ),
        "source_tree_rollout": tree_rollout[0] if tree_rollout else None,
        "structured_rollout_summary": structured_summary,
        **(
            {
                "source_parent_selections": source_parent_selections,
                "selection_members": selection_members,
                "selected_tree_metrics": selected_tree_metrics,
                "selected_candidate_facts": selected_candidate_facts,
                "source_child_attempt_preview": preview(
                    "source_child_attempts.jsonl", source_evidence=True
                ),
                "source_generation_edge_preview": preview(
                    "source_generation_edges.jsonl", source_evidence=True
                ),
                "source_sampler_event_counts": sampler_event_counts,
                "parent_bundles": parent_bundles,
                "selected_genealogy_pairs": selected_genealogy_pairs,
            }
            if online_inspection
            else {}
        ),
        "offline_eligibility": (
            structured_summary.get("offline_eligibility")
            if structured_summary is not None
            else None
        ),
        "candidate_preview": preview(
            artifact_common.SOURCE_CANDIDATE_SNAPSHOTS_FILE,
            "source_candidates.jsonl",
            "source_tree_candidate_metrics.jsonl",
            source_evidence=True,
        ),
        "selection_preview": preview(
            "source_parent_selections.jsonl",
            source_evidence=True,
        ),
        "evaluated_selection_preview": preview("selection_members.jsonl"),
        "bundle_preview": preview("parent_bundles.jsonl", source_evidence=True),
        "event_preview": preview("source_sampler_events.jsonl", source_evidence=True),
        "allocation_preview": preview("allocation_trace.jsonl"),
        "critical_preview": preview("critical_path_recall.jsonl"),
        "matching_record_counts": {
            basename: count
            for basename in sorted(artifact.payloads)
            if basename.endswith(".jsonl")
            and (count := _matching_count(artifact, basename, rollout_match))
        },
        "source_binding": _source_binding_state(artifact, source),
    }


def _unique(rows: list[dict[str, Any]], *, description: str) -> dict[str, Any]:
    if len(rows) != 1:
        raise InspectError(f"{description} matched {len(rows)} records; expected exactly one")
    return rows[0]


def _batch_match(row: Mapping[str, Any], args: argparse.Namespace) -> bool:
    return (
        row.get("run_id") == args.run_id
        and row.get("rollout_id") == args.rollout_id
        and row.get("attempt_uuid") == args.attempt_uuid
        and row.get("selection_batch_id") == args.selection_batch_id
    )


def _profile_applicable(run: Mapping[str, Any], profile_id: str) -> bool:
    values: list[Any] = []
    for name in (
        "profile_id",
        "source_profile_id",
        "evaluated_profile_id",
        "source_profile_ids",
        "evaluated_profile_ids",
    ):
        value = run.get(name)
        if isinstance(value, list):
            values.extend(value)
        elif value is not None:
            values.append(value)
    return profile_id in values


def _inspect_puct_location(
    args: argparse.Namespace,
    artifact: Any,
    registry: Mapping[str, Any],
) -> dict[str, Any]:
    profiles = registry.get("profiles")
    runs = registry.get("runs")
    if not isinstance(profiles, list) or not isinstance(runs, list):
        raise InspectError("PUCT run registry must contain profiles and runs")
    run = _unique(
        [
            row
            for row in runs
            if isinstance(row, dict) and row.get("run_id") == args.run_id
        ],
        description="PUCT run_id",
    )
    profile = _unique(
        [
            row
            for row in profiles
            if isinstance(row, dict)
            and row.get("profile_id") == args.evaluated_profile_id
        ],
        description="PUCT profile_id",
    )
    if run.get("profile_id") != args.evaluated_profile_id:
        raise InspectError("PUCT profile is not registered for the requested run")

    def exact_match(row: Mapping[str, Any]) -> bool:
        return (
            _batch_match(row, args)
            and row.get("profile_id") == args.evaluated_profile_id
        )

    source_batch = _unique(
        _filtered_rows(
            artifact,
            (artifact_common.SOURCE_SELECTION_BATCHES_FILE,),
            exact_match,
        ),
        description="PUCT source selection batch",
    )
    parity = _unique(
        _filtered_rows(
            artifact,
            (artifact_common.SELECTION_PARITY_FILE,),
            exact_match,
        ),
        description="PUCT selection parity",
    )
    selection_set = _unique(
        _filtered_rows(
            artifact,
            (artifact_common.SELECTION_SETS_FILE,),
            exact_match,
        ),
        description="PUCT selection set",
    )
    all_candidates = _filtered_rows(
        artifact,
        (artifact_common.SOURCE_CANDIDATE_SNAPSHOTS_FILE,),
        exact_match,
    )
    if not all_candidates:
        raise InspectError("PUCT source candidate snapshot is empty")
    candidates_by_id = {
        str(row["candidate_state_id"]): row for row in all_candidates
    }
    if len(candidates_by_id) != len(all_candidates):
        raise InspectError("PUCT source candidate identities are not unique")
    ranked_candidates = sorted(
        all_candidates, key=lambda row: int(row["selection_rank"])
    )
    requested = int(source_batch["requested_parent_count"])
    from .genealogy import ranked_lineage_decisions
    candidate_decisions = ranked_lineage_decisions(
        ranked_candidates, requested,
        hard_lineage=source_batch["allocation_type"] != "ranked_topk",
    )
    reconstructed = [row["candidate_state_id"] for row in candidate_decisions if row["decision"] == "selected"]
    blocked_count = sum(row["decision"] == "hard_lineage_blocked" for row in candidate_decisions)
    actual_selected = selection_set.get("actual_selected_state_ids")
    if actual_selected != reconstructed:
        raise InspectError("PUCT inspection reconstruction disagrees with winners")
    winner_details = []
    for slot, state_id in enumerate(reconstructed):
        candidate = candidates_by_id[state_id]
        winner_details.append(
            {
                "selector_slot": slot,
                "candidate_state_id": state_id,
                "selection_rank": candidate["selection_rank"],
                "selection_score": candidate["selection_score"],
                "puct_q": candidate["puct_q"],
                "q_source": candidate["q_source"],
                "rank_prior": candidate["rank_prior"],
                "puct_bonus": candidate["puct_bonus"],
                "visit_count_n": candidate["visit_count_n"],
                "puct_m": candidate["puct_m"],
                "historical_lineage_path": candidate[
                    "historical_lineage_path"
                ],
            }
        )
    allocation_rows = _filtered_rows(
        artifact,
        (artifact_common.ALLOCATION_TRACE_FILE,),
        exact_match,
    )
    if args.selector_slot is not None:
        allocation_rows = [
            row
            for row in allocation_rows
            if row.get("selector_slot") == args.selector_slot
        ]
        if len(allocation_rows) != 1:
            raise InspectError("PUCT selector slot did not match one winner")
    def attempt_match(row: Mapping[str, Any]) -> bool:
        return _batch_match(row, args)

    return {
        "schema_version": "canonical_selector_puct_inspection_v1",
        "artifact_kind": artifact.manifest.get("artifact_kind"),
        "location": {
            "run_id": args.run_id,
            "rollout_id": args.rollout_id,
            "attempt_uuid": args.attempt_uuid,
            "selection_batch_id": args.selection_batch_id,
            "profile_id": args.evaluated_profile_id,
            "selector_slot": args.selector_slot,
        },
        "run": run,
        "profile": profile,
        "source_selection_batch": source_batch,
        "selection_parity": parity,
        "selection_set": selection_set,
        "winner_details": winner_details,
        "selection_reconstruction": {
            "allocation_type": source_batch["allocation_type"],
            "lineage_policy": source_batch["lineage_policy"],
            "candidate_count": len(all_candidates),
            "requested_parent_count": requested,
            "reconstructed_selected_state_ids": reconstructed,
            "blocked_candidate_count_before_completion": blocked_count,
            "candidate_decisions": candidate_decisions,
            "decision_match": True,
        },
        "allocation_winners": allocation_rows,
        "candidate_preview": all_candidates[: args.preview_limit],
        "selection_members": _filtered_rows(
            artifact,
            (artifact_common.SELECTION_MEMBERS_FILE,),
            exact_match,
        ),
        "source_parent_selections": _filtered_rows(
            artifact,
            (artifact_common.SOURCE_PARENT_SELECTIONS_FILE,),
            attempt_match,
        ),
        "source_child_attempt_preview": _filtered_rows(
            artifact,
            (artifact_common.SOURCE_CHILD_ATTEMPTS_FILE,),
            attempt_match,
            limit=args.preview_limit,
        ),
        "source_sampler_event_preview": _filtered_rows(
            artifact,
            (artifact_common.SOURCE_SAMPLER_EVENTS_FILE,),
            attempt_match,
            limit=args.preview_limit,
        ),
        "source_tree_rollout": _unique(
            _filtered_rows(
                artifact,
                (artifact_common.SOURCE_TREE_ROLLOUT_FILE,),
                exact_match,
            ),
            description="PUCT source tree rollout",
        ),
        "outcome_preview": _filtered_rows(
            artifact,
            (artifact_common.OUTCOME_FILE,),
            attempt_match,
            limit=args.preview_limit,
        ),
        "source_binding": {"status": "not_applicable", "reason": None},
    }


def inspect_location(args: argparse.Namespace) -> dict[str, Any]:
    artifact, registry = _read_artifact(args.input_dir)
    if (
        artifact.manifest.get("schema_version")
        == artifact_common.PUCT_ONLINE_AUDIT_SCHEMA_VERSION
    ):
        return _inspect_puct_location(args, artifact, registry)
    source = _read_bound_source(args, artifact, registry)
    source_artifact = source[0] if source is not None else artifact
    profiles = registry.get("profiles")
    runs = registry.get("runs")
    if not isinstance(profiles, list) or not isinstance(runs, list):
        raise InspectError("run_registry must contain profile and run lists")
    run = _unique(
        [row for row in runs if isinstance(row, dict) and row.get("run_id") == args.run_id],
        description="run_id",
    )
    profile = _unique(
        [
            row
            for row in profiles
            if isinstance(row, dict) and row.get("profile_id") == args.evaluated_profile_id
        ],
        description="evaluated_profile_id",
    )
    if not _profile_applicable(run, args.evaluated_profile_id):
        raise InspectError("evaluated profile is not registered for the requested run")

    def table_rows(
        current: str,
        predicate: RowPredicate,
        *,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        return _filtered_rows(
            artifact,
            (_table_name(artifact, current),),
            predicate,
            limit=limit,
        )

    def exact_profile_match(row: Mapping[str, Any]) -> bool:
        return (
            _batch_match(row, args)
            and row.get("evaluated_profile_id") == args.evaluated_profile_id
        )

    selection_set_name = _table_name(artifact, "selection_sets.jsonl")
    selection_set_rows = (
        _filtered_rows(
            artifact,
            (selection_set_name,),
            exact_profile_match,
        )
        if selection_set_name is not None
        else []
    )
    selection_set = _unique(
        selection_set_rows,
        description="selection set",
    )
    canonical = profile.get("canonical_profile")
    allocation_type = (
        canonical.get("allocation_type")
        if isinstance(canonical, Mapping)
        else None
    )
    if allocation_type not in {"ranked_topk", "max"}:
        raise InspectError(
            "current profile has no supported canonical allocation_type"
        )
    if selection_set.get("allocation_type") != allocation_type:
        raise InspectError("profile and selection-set allocation types disagree")
    max_rows = table_rows(
        "max_rollout_metrics.jsonl",
        exact_profile_match,
    )
    if allocation_type == "max":
        rollout = _unique(
            max_rows,
            description="Max batch/evaluated-profile location",
        )
    else:
        if max_rows:
            raise InspectError(
                "ranked_topk profile must not appear in allocator-specific metrics"
            )
        rollout = None

    parity_candidates = table_rows(
        "quality_parity.jsonl",
        lambda row: _batch_match(row, args)
        and row.get("evaluated_profile_id")
        in (None, args.evaluated_profile_id),
    )
    exact_profile_rows = [
        row
        for row in parity_candidates
        if row.get("evaluated_profile_id") == args.evaluated_profile_id
    ]
    parity = _unique(
        exact_profile_rows or parity_candidates,
        description="parity batch location",
    )

    slot_rows = table_rows(
        "allocation_trace.jsonl",
        exact_profile_match,
    )
    if args.selector_slot is not None:
        slot_rows = [
            row
            for row in slot_rows
            if row.get("selector_slot", row.get("slot")) == args.selector_slot
        ]
        if not slot_rows:
            raise InspectError("selector slot did not match any candidate rows")
        candidate_keys: set[str] = set()
        for row in slot_rows:
            candidate_id = row.get("candidate_state_id")
            if not isinstance(candidate_id, str) or not candidate_id:
                raise InspectError("selector slot row has no candidate_state_id")
            if candidate_id in candidate_keys:
                raise InspectError(
                    f"selector slot contains duplicate candidate_state_id {candidate_id!r}"
                )
            candidate_keys.add(candidate_id)
        winners = [
            row
            for row in slot_rows
            if row.get("actual_winner") is True
            or row.get("is_winner") is True
            or row.get("selected_at_slot") is True
            or row.get("slot_rank") == 0
        ]
        if len(winners) != 1:
            raise InspectError(
                f"selector slot contains {len(winners)} winner rows; expected exactly one"
            )
    elif not slot_rows:
        # Ranked rows still persist selection-quality traces.  An entirely empty
        # group means the exact location is incomplete.
        raise InspectError("batch/evaluated-profile location has no slot rows")

    outcome_candidates = _filtered_rows(
        source_artifact,
        ("outcome_trajectory.jsonl",),
        lambda row: row.get("run_id") == args.run_id
        and row.get("rollout_id") == args.rollout_id
        and row.get("attempt_uuid") == args.attempt_uuid
        and row.get("evaluated_profile_id") is None,
    )
    outcome = (
        _unique(outcome_candidates, description="observed source outcome location")
        if outcome_candidates
        else None
    )
    allocation_reference = rollout if rollout is not None else selection_set
    if outcome is not None and outcome.get("source_profile_id") is not None:
        expected_source_profile_id = (
            allocation_reference.get("source_profile_id")
            if allocation_reference is not None
            else None
        )
        if outcome.get("source_profile_id") != expected_source_profile_id:
            raise InspectError("outcome and allocation source profiles disagree")

    pairs = table_rows(
        "parent_outcome_pairs.jsonl",
        lambda row: _batch_match(row, args)
        and row.get("evaluated_profile_id") is None,
    )
    critical = _filtered_rows(
        artifact,
        ("critical_path_recall.jsonl",),
        lambda row: row.get("run_id") == args.run_id
        and row.get("evaluated_profile_id") == args.evaluated_profile_id,
    )
    bound_source_batch_rows = (
        _filtered_rows(
            source_artifact,
            ("source_batches.jsonl",),
            lambda row: _batch_match(row, args),
        )
        if source is not None
        else []
    )
    source_tree_rows = _filtered_rows(
        source_artifact,
        ("source_tree_rollout_metrics.jsonl",),
        lambda row: _batch_match(row, args),
    )
    source_attempt_fact_rows = _filtered_rows(
        source_artifact,
        ("source_attempt_facts.jsonl",),
        lambda row: row.get("run_id") == args.run_id
        and row.get("rollout_id") == args.rollout_id
        and row.get("attempt_uuid") == args.attempt_uuid,
    )
    source_state_fact_rows = _filtered_rows(
        source_artifact,
        ("source_state_facts.jsonl",),
        lambda row: row.get("run_id") == args.run_id
        and row.get("rollout_id") == args.rollout_id
        and row.get("attempt_uuid") == args.attempt_uuid,
        limit=args.preview_limit,
    )
    return {
        "schema_version": "canonical_selector_inspection_v1",
        "location": {
            "attempt_uuid": args.attempt_uuid,
            "evaluated_profile_id": args.evaluated_profile_id,
            "rollout_id": args.rollout_id,
            "run_id": args.run_id,
            "selection_batch_id": args.selection_batch_id,
            "selector_slot": args.selector_slot,
        },
        "run": run,
        "profile": profile,
        "parity": parity,
        "rollout_metrics": rollout,
        "slot_metrics": slot_rows,
        "observed_source_outcome": outcome,
        "observed_source_offspring_pairs": pairs,
        "source_binding": _source_binding_state(artifact, source),
        "bound_source_batch": (
            _unique(
                bound_source_batch_rows,
                description="bound source batch",
            )
            if source is not None
            else None
        ),
        "bound_source_candidate_preview": (
            _filtered_rows(
                source_artifact,
                ("source_candidates.jsonl",),
                lambda row: _batch_match(row, args),
                limit=args.preview_limit,
            )
            if source is not None
            else []
        ),
        "bound_source_parent_selections": (
            _filtered_rows(
                source_artifact,
                ("source_parent_selections.jsonl",),
                lambda row: _batch_match(row, args),
            )
            if source is not None
            else []
        ),
        "bound_source_genealogy_pairs": (
            _filtered_rows(
                source_artifact,
                ("source_genealogy_pairs.jsonl",),
                lambda row: _batch_match(row, args),
            )
            if source is not None
            else []
        ),
        "critical_path_recall": critical,
        "selection_set": selection_set,
        "selection_members": table_rows(
            "selection_members.jsonl",
            exact_profile_match,
        ),
        "source_tree_rollout": (
            _unique(
                source_tree_rows,
                description="source tree rollout",
            )
            if source_tree_rows
            else None
        ),
        "source_attempt_fact": (
            _unique(source_attempt_fact_rows, description="source attempt fact")
            if source_attempt_fact_rows
            else None
        ),
        "source_state_fact_preview": source_state_fact_rows,
        "selected_tree_metrics": table_rows(
            "tree_selected_metrics.jsonl",
            exact_profile_match,
        ),
        "selected_genealogy_pairs": table_rows(
            "selected_genealogy_pairs.jsonl",
            exact_profile_match,
        ),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect one exact canonical selector batch/profile location."
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument(
        "--source-dir",
        type=Path,
        help="bound portable replay source for source-evidence inspection",
    )
    parser.add_argument("--mode", choices=("run", "rollout", "exact"), default="exact")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--rollout-id", type=int)
    parser.add_argument("--attempt-uuid")
    parser.add_argument("--selection-batch-id")
    parser.add_argument("--evaluated-profile-id")
    parser.add_argument("--selector-slot", type=int)
    parser.add_argument("--preview-limit", type=int, default=8)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.rollout_id is not None and args.rollout_id < 0:
        parser.error("--rollout-id must be non-negative")
    if args.selector_slot is not None and args.selector_slot < 0:
        parser.error("--selector-slot must be non-negative")
    if args.preview_limit <= 0:
        parser.error("--preview-limit must be positive")
    if args.mode in {"rollout", "exact"} and args.rollout_id is None:
        parser.error(f"--mode {args.mode} requires --rollout-id")
    if args.mode == "exact" and any(
        getattr(args, field) is None
        for field in (
            "attempt_uuid",
            "selection_batch_id",
            "evaluated_profile_id",
        )
    ):
        parser.error(
            "--mode exact requires --attempt-uuid, --selection-batch-id, "
            "and --evaluated-profile-id"
        )
    if args.mode != "exact" and args.selector_slot is not None:
        parser.error("--selector-slot is only valid with --mode exact")
    try:
        if args.mode == "run":
            payload = inspect_run(args)
        elif args.mode == "rollout":
            payload = inspect_rollout(args)
        else:
            payload = inspect_location(args)
    except Exception as exc:
        parser.exit(1, f"error: {exc}\n")
    sys.stdout.write(
        json.dumps(
            payload,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
