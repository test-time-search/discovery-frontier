#!/usr/bin/env python3
"""Derive canonical online and observed-archive selector audits."""

from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
import hashlib
import json
import math
import re
import shutil
import sqlite3
import sys
import uuid
import weakref
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path
from statistics import mean
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
ADAPTED_ROOT = REPO_ROOT / "openevolve_adapted"
for import_root in (REPO_ROOT, ADAPTED_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from openevolve.evolving_gym.parent_selection import (  # noqa: E402
    BundleEvidence,
    CandidateSnapshot,
    DFTSelectionRequest,
    LambdaContext,
    PROBLEM_ROOT_ID,
    PROBLEM_ROOT_TOPOLOGY_POLICY,
    parse_lambda_policy,
    resolve_lambda,
    select_dft_parents,
)
from openevolve.evolving_gym.parent_selection.allocation import (  # noqa: E402
    allocate_top_k,
    build_allocation_candidates,
    lineage_weighting_fields,
)
from openevolve.evolving_gym.parent_selection.contracts import (  # noqa: E402
    DFT_HISTORY_OBSERVATION_POLICY,
)
from openevolve.evolving_gym.parent_selection.quality.dft import (  # noqa: E402
    DFT_FORMULA_ID,
    FRONTIER_PRIOR,
    NO_EXACT_HISTORY,
    OBSERVED_REUSE,
    REFERENCE_UNAVAILABLE,
    QualityCandidate,
)
from tools.tt_canonical_selector.history_observations import (
    _strict_finite, _fused_child_reward, _history_observation_policy,
    _bundle_reward_observations,
)

from tools.tt_canonical_selector.common import (  # noqa: E402
    ranked_top_m_top_k,
    select_recorded_dft_parents,
    ALLOCATION_TRACE_FILE,
    ALL_AUDIT_PAYLOAD_SCHEMAS,
    BREAKTHROUGH_EVENTS_FILE,
    CANDIDATE_EXACT_EVIDENCE_TRAJECTORY_FILE,
    CANDIDATE_FATE_FILE,
    CRITICAL_FILE,
    FRONTIER_CURVES_FILE,
    FRONTIER_PRIOR_CANDIDATE_SENSITIVITY_FILE,
    FRONTIER_PRIOR_SENSITIVITY_FILE,
    FIRST_EXACT_RESELECTION_FILE,
    FULL_SOURCE_POOL_POLICY,
    FUTURE_BEST_ANCESTOR_FILE,
    MAX_ROLLOUT_FILE,
    ONLINE_AUDIT_SCHEMA_VERSION,
    ONLINE_ATTEMPT_FACT_SCOPES,
    ONLINE_CHILD_DISPOSITION_SCOPES,
    ONLINE_CORE_PAYLOAD_SCHEMAS,
    ONLINE_ROLLOUT_SUMMARY_FILE,
    ONLINE_RUN_SUMMARY_FILE,
    ONLINE_SAMPLER_EVENT_SCOPES,
    ONLINE_SOURCE_ATTEMPT_FACT_FIELDS,
    ONLINE_SOURCE_STATE_FACT_FIELDS,
    ONLINE_STATE_LEDGER_SCOPES,
    OUTCOME_FILE,
    PARENT_BUNDLES_FILE,
    PARENT_OUTCOME_CROSSING_FILE,
    PARENT_OUTCOME_PAIRS_FILE,
    PARENT_RAW_SCORE_CROSSING_FILE,
    PAIR_FILE,
    PARITY_FILE,
    PUCT_DYNAMICS_FILE,
    PUCT_ONLINE_AUDIT_SCHEMA_VERSION,
    PUCT_ONLINE_PAYLOAD_CONTRACT_ID,
    PUCT_ONLINE_V4_PAYLOAD_SCHEMAS,
    QUALITY_BOUNDARY_FILE,
    QUALITY_CALIBRATION_FILE,
    QUALITY_CALIBRATION_SUMMARY_FILE,
    QUALITY_DISTRIBUTION_FILE,
    QUALITY_SAMPLER_REWARD_ASSOCIATION_FILE,
    QUALITY_SAMPLER_REWARD_ASSOCIATION_SUMMARY_FILE,
    QUALITY_PARITY_FILE,
    QUALITY_TOP_M_POOL_POLICY,
    REPLAY_AUDIT_SCHEMA_VERSION,
    REPLAY_CORE_PAYLOAD_SCHEMAS,
    RETENTION_EVENTS_FILE,
    RUN_FINGERPRINT_FILE,
    RUN_REGISTRY_FILE,
    SELECTION_PARITY_FILE,
    SELECTED_LINEAGE_CREDIT_FILE,
    SELECTED_GENEALOGY_PAIRS_FILE,
    SELECTION_MEMBERS_FILE,
    SELECTION_SETS_FILE,
    SEMANTIC_FEATURE_VECTORS_FILE,
    SLOT_FILE,
    SOURCE_GENEALOGY_PAIRS_FILE,
    SOURCE_ATTEMPT_FACTS_FILE,
    SOURCE_CANDIDATE_SNAPSHOTS_FILE,
    SOURCE_CHILD_ATTEMPTS_FILE,
    SOURCE_GENERATION_EDGES_FILE,
    SOURCE_PARENT_SELECTIONS_FILE,
    SOURCE_SELECTION_BATCHES_FILE,
    SOURCE_SAMPLER_EVENTS_FILE,
    SOURCE_STATE_FACTS_FILE,
    SOURCE_TREE_CANDIDATE_FILE,
    SOURCE_TREE_ROLLOUT_FILE,
    SUMMARY_FILE,
    SUBTREE_OUTCOME_DECAY_FILE,
    SUBTREE_RAW_SCORE_DECAY_FILE,
    TREE_SELECTED_FILE,
    ArtifactPublisher,
    CanonicalSelectorError,
    canonical_json_bytes,
    canonical_profile,
    canonical_puct_profile,
    profile_id,
    puct_profile_id,
    pure_relative_close,
    read_verified_json,
    iter_verified_jsonl,
    validate_disjoint_paths,
    verify_complete_artifact,
    sha256_file,
)
from tools.tt_canonical_selector.genealogy import (  # noqa: E402
    GenealogyError,
    build_tree_snapshot,
    genealogy_pair,
    genealogy_pair_formula_projection,
)
from tools.tt_canonical_selector.evidence import (  # noqa: E402
    CanonicalAttemptEvidence,
    CanonicalObservedAttempt,
    EvidenceAdapterError,
    PuctObservedAttempt,
    assert_online_adapter,
    find_observed_attempt_dirs,
    load_observed_attempt,
    read_observed_attempt_header,
    resolve_observed_root,
    run_lambda_policy,
    validate_run_state_evidence,
    validate_run_subject_foreign_keys,
)
TOOL_VERSION = "tt_canonical_selector_derive_v3"
PUCT_TOOL_VERSION = "tt_canonical_selector_derive_v4"
REPLAY_SCHEMA_VERSION = "canonical_replay_source_v3"
ONLINE_DATASET_SCOPE = "online_execution"
REPLAY_DATASET_SCOPE = "observed_archive_replay"
ANALYSIS_GEOMETRY_ID = "shared_problem_root_generated_ancestors_phi_inside_v1"
LABEL_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
DEFAULT_OUTCOME_SUBTREE_DEPTHS = (4, 8, 12, 16, 20, 24, 28, 32, 36, 40)
DEFAULT_OUTCOME_PEARSON_MIN_PAIRS = 8
LEGACY_DFT_PHASE_BINS = (
    (0, 4, "r0_4"),
    (5, 9, "r5_9"),
    (10, 19, "r10_19"),
    (20, 49, "r20_49"),
)
LEGACY_DFT_PHASE_POLICY_ID = "dft_mechanism_default_phase_bins_v1"


def _replay_source_module() -> Any:
    """Load replay-only contracts lazily.

    Importing the observed-online audit must not initialize the portable replay
    packer. Replay-only call sites opt into that dependency explicitly at
    execution time.
    """

    from tools.tt_canonical_selector import replay

    return replay


@dataclass(frozen=True)
class RunSpec:
    label: str
    path: Path


@dataclass
class DerivedData:
    registry: dict[str, Any]
    parity: list[dict[str, Any]]
    max_rollout: list[dict[str, Any]]
    slot: list[dict[str, Any]]
    outcome: list[dict[str, Any]]
    pairs: list[dict[str, Any]]
    critical: list[dict[str, Any]]
    summary: dict[str, Any]
    manifest_fields: dict[str, Any]
    schema_version: str = ONLINE_AUDIT_SCHEMA_VERSION
    extra_jsonl: dict[str, Any] | None = None
    spool: _DiskRowSpool | None = None

    def close(self) -> None:
        if self.spool is not None:
            self.spool.close()


def _parse_run(value: str) -> RunSpec:
    if "=" not in value:
        raise argparse.ArgumentTypeError("--run must use LABEL=PATH")
    label, raw_path = value.split("=", 1)
    label = label.strip()
    raw_path = raw_path.strip()
    if not LABEL_PATTERN.fullmatch(label) or not raw_path:
        raise argparse.ArgumentTypeError("--run must use a valid non-empty LABEL=PATH")
    return RunSpec(label=label, path=Path(raw_path))


def _positive_int(value: str) -> int:
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a positive integer") from exc
    if result <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def _thresholds(value: str) -> tuple[float, ...]:
    try:
        result = tuple(float(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("thresholds must be finite CSV") from exc
    if not result or any(not math.isfinite(item) for item in result):
        raise argparse.ArgumentTypeError("thresholds must be non-empty finite CSV")
    if len(set(result)) != len(result):
        raise argparse.ArgumentTypeError("thresholds must be unique")
    return result


def _finite_number(value: str) -> float:
    try:
        result = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a finite number") from exc
    if not math.isfinite(result):
        raise argparse.ArgumentTypeError("expected a finite number")
    return result


def _nonnegative_unique_ints(value: str) -> tuple[int, ...]:
    try:
        result = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "expected non-empty CSV of non-negative unique integers"
        ) from exc
    if not result or any(item < 0 for item in result) or len(set(result)) != len(result):
        raise argparse.ArgumentTypeError(
            "expected non-empty CSV of non-negative unique integers"
        )
    return result


def _outcome_redundancy_config(args: argparse.Namespace) -> dict[str, Any]:
    threshold = args.sampler_reward_threshold
    fixed = threshold is not None
    return {
        "sampler_reward_threshold": threshold,
        "sampler_reward_threshold_source": (
            "fixed_sampler_reward_threshold"
            if fixed
            else "pre_rollout_sampler_reward_frontier"
        ),
        "sampler_reward_threshold_varies_by_rollout": not fixed,
        "subtree_depths": list(args.subtree_depths),
        "pearson_min_pairs": args.pearson_min_pairs,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="source_kind", required=True)
    online = subparsers.add_parser("online")
    online.add_argument("--run", action="append", type=_parse_run, required=True)
    online.add_argument("--total-rollouts", type=_positive_int, required=True)
    online.add_argument(
        "--raw-score-direction", choices=("minimize", "maximize"), required=True
    )
    online.add_argument("--raw-score-thresholds", type=_thresholds, required=True)
    online.add_argument(
        "--sampler-reward-threshold",
        type=_finite_number,
        default=None,
        help=(
            "Fixed sampler-reward crossing threshold for outcome-redundancy "
            "analysis; default uses the pre-rollout sampler-reward frontier."
        ),
    )
    online.add_argument(
        "--subtree-depths",
        type=_nonnegative_unique_ints,
        default=DEFAULT_OUTCOME_SUBTREE_DEPTHS,
        help="Non-negative unique CSV depths for sampler-reward subtree decay.",
    )
    online.add_argument(
        "--pearson-min-pairs",
        type=_positive_int,
        default=DEFAULT_OUTCOME_PEARSON_MIN_PAIRS,
        help="Minimum scored parent pairs required for the Pearson diagnostic.",
    )
    online.add_argument(
        "--scratch-dir",
        type=Path,
        help="Persistent parent directory for the bounded derive spool.",
    )
    online_output = online.add_mutually_exclusive_group(required=True)
    online_output.add_argument("--out-dir", type=Path)
    online_output.add_argument("--validate-only", action="store_true")
    replay = subparsers.add_parser("replay")
    replay.add_argument("--source-dir", type=Path, required=True)
    replay.add_argument(
        "--max-lambda-policy",
        action="append",
        type=_parse_policy,
        default=[],
        metavar="LABEL=JSON",
        help="Optional canonical Max policy evaluated on the frozen observed archive.",
    )
    replay.add_argument("--out-dir", type=Path, required=True)
    replay.add_argument(
        "--scratch-dir",
        type=Path,
        help="Persistent parent directory for the bounded derive spool.",
    )
    return parser


def _parse_policy(value: str) -> tuple[str, dict[str, Any]]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("--max-lambda-policy must use LABEL=JSON")
    label, raw_json = value.split("=", 1)
    label = label.strip()
    if not LABEL_PATTERN.fullmatch(label) or label == "quality_only":
        raise argparse.ArgumentTypeError(
            "policy label must be valid and must not be quality_only"
        )
    try:
        import json

        raw = json.loads(raw_json)
        spec = parse_lambda_policy(raw)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(f"invalid lambda policy: {exc}") from exc
    return label, spec.semantic_object()


def _exact_int(value: Any, *, field: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise CanonicalSelectorError(f"{field} must be integer >= {minimum}")
    return value


def _nonempty(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise CanonicalSelectorError(f"{field} must be a non-empty string")
    return value


def _common_row(
    *,
    dataset_scope: str,
    evidence_kind: str,
    run_id: str | None,
    source_profile_id: str,
    evaluated_profile_id: str | None,
) -> dict[str, Any]:
    return {
        "dataset_scope": dataset_scope,
        "evidence_kind": evidence_kind,
        "run_id": run_id,
        "source_profile_id": source_profile_id,
        "evaluated_profile_id": evaluated_profile_id,
    }


def _make_profile(
    *,
    dataset_scope: str,
    profile_kind: str,
    selector_schema_version: str | None,
    allocation_type: str,
    k: int,
    pool_multiplier: int,
    candidate_pool_policy: str,
    frontier_prior_c: float,
    total_rollouts: int,
    actual_topology: str | None,
    normalized_lambda_policy: Mapping[str, Any] | None,
    analysis_geometry_id: str | None,
    formula_id: str = DFT_FORMULA_ID,
    history_observation_policy: str | None = None,
    lineage_weighting: str = "inverse_depth",
) -> dict[str, Any]:
    return canonical_profile(
        {
            "dataset_scope": dataset_scope,
            "profile_kind": profile_kind,
            "formula_id": formula_id,
            "selector_schema_version": selector_schema_version,
            "allocation_type": allocation_type,
            "k": k,
            "pool_multiplier": pool_multiplier,
            "candidate_pool_policy": candidate_pool_policy,
            "frontier_prior_c": frontier_prior_c,
            "total_rollouts": total_rollouts,
            "actual_topology": actual_topology,
            "normalized_lambda_policy": (
                dict(normalized_lambda_policy)
                if normalized_lambda_policy is not None
                else None
            ),
            "analysis_geometry_id": analysis_geometry_id,
            **lineage_weighting_fields(lineage_weighting),
            **(
                {"history_observation_policy": history_observation_policy}
                if history_observation_policy is not None else {}
            ),
        }
    )


def _registry(
    profiles: Sequence[tuple[str, Mapping[str, Any]]],
    runs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    seen_ids: dict[str, str] = {}
    seen_labels: dict[str, str] = {}
    for label, raw_profile in profiles:
        label = _nonempty(label, field="profile display label")
        profile = canonical_profile(raw_profile)
        identifier = profile_id(profile)
        previous = seen_ids.get(identifier)
        if previous is not None:
            # Replicate runs may intentionally share one semantic profile.
            if previous == label:
                continue
            raise CanonicalSelectorError(
                f"profile labels {previous!r} and {label!r} have identical semantics"
            )
        previous_identifier = seen_labels.get(label)
        if previous_identifier is not None and previous_identifier != identifier:
            raise CanonicalSelectorError(
                f"profile display label {label!r} maps to multiple semantic profiles"
            )
        seen_ids[identifier] = label
        seen_labels[label] = identifier
        entries.append(
            {
                "profile_id": identifier,
                "canonical_profile": profile,
                "display_label": label,
            }
        )
    return {
        "schema_version": "canonical_selector_run_registry_v1",
        "profiles": sorted(entries, key=lambda row: str(row["profile_id"])),
        "runs": sorted((dict(row) for row in runs), key=lambda row: str(row["run_id"])),
    }


_ROW_ORDER_FIELDS = (
    "dataset_scope",
    "evidence_kind",
    "run_id",
    "rollout_id",
    "attempt_uuid",
    "selection_batch_id",
    "source_profile_id",
    "evaluated_profile_id",
    "profile_id",
    "threshold_index",
    "selector_slot",
    "candidate_state_id",
    "state_id",
    "parent_selection_id",
    "child_attempt_id",
    "event_index",
    "sampler_event_id",
    "left_slot",
    "right_slot",
    "subtree_depth",
    "frontier_prior_c_test",
    "calibration_group",
    "calibration_group_value",
    "scope",
)


def _row_order_value(value: Any) -> tuple[int, Any]:
    """Return a total-order token without serialising the complete row."""

    if value is None:
        return (0, "")
    if isinstance(value, bool):
        return (1, int(value))
    if isinstance(value, int):
        return (2, value)
    if isinstance(value, float):
        return (3, value)
    if isinstance(value, str):
        return (4, value)
    # Primary-key fields are scalar by contract.  Retaining a deterministic
    # fallback makes diagnostics fail consistently if a malformed row reaches
    # publication, while avoiding the large nested phi/covered-best fields.
    return (5, canonical_json_bytes(value))


def _row_order_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    # Flatten tag/value pairs into one tuple.  Retaining 2N scalar references
    # during Timsort is materially smaller than retaining N nested 2-tuples for
    # every allocation-trace row.
    values: list[Any] = []
    for field in _ROW_ORDER_FIELDS:
        tag, value = _row_order_value(row.get(field))
        values.extend((tag, value))
    return tuple(values)


class _SpoolTable:
    """Append-only disk-backed row collection owned by one derive invocation."""

    def __init__(self, owner: _DiskRowSpool, basename: str) -> None:
        self._owner = owner
        self.basename = basename

    def append(self, row: Mapping[str, Any]) -> None:
        self._owner.append(self.basename, row)

    def extend(self, rows: Iterable[Mapping[str, Any]]) -> None:
        for row in rows:
            self.append(row)

    def __len__(self) -> int:
        return self._owner.count(self.basename)

    def __bool__(self) -> bool:
        return len(self) != 0

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return self._owner.iter_sorted(self.basename)


class _DiskRowSpool:
    """Bound decoded memory while retaining deterministic audit publication.

    Rows are canonicalised as they are produced and stored in a temporary
    SQLite database.  A unique ordered index contains only the scalar audit
    primary-key projection, so publication scans the persistent database
    without building a temporary B-tree.  Iteration decodes one canonical row
    at a time and never recreates the full ``list[dict]`` or a second full JSON
    byte buffer.
    """

    def __init__(
        self,
        *,
        parent: Path,
        name_hint: str = "audit",
        forbidden_paths: Sequence[Path] = (),
    ) -> None:
        raw_parent = parent.expanduser()
        if raw_parent.exists() and raw_parent.is_symlink():
            raise CanonicalSelectorError(
                f"derive scratch parent may not be a symlink: {raw_parent}"
            )
        parent = raw_parent.resolve(strict=False)
        safe_hint = re.sub(r"[^A-Za-z0-9._-]+", "_", name_hint).strip("._")
        if not safe_hint:
            safe_hint = "audit"
        self.root = parent / (
            f".{safe_hint}.derive-spool-{uuid.uuid4().hex}"
        )
        for forbidden in forbidden_paths:
            resolved = forbidden.expanduser().resolve(strict=False)
            if (
                self.root == resolved
                or self.root.is_relative_to(resolved)
                or resolved.is_relative_to(self.root)
            ):
                raise CanonicalSelectorError(
                    f"derive scratch overlaps source/output: {self.root} vs {resolved}"
                )
        # Every overlap and symlink check above is read-only.  Only now may the
        # persistent scratch parent and unique hidden leaf be created.
        parent.mkdir(parents=True, exist_ok=True)
        self.root.mkdir(mode=0o700)
        self._finalizer = weakref.finalize(
            self, shutil.rmtree, self.root, True
        )
        try:
            self.path = self.root / "rows.sqlite3"
            self._connection = sqlite3.connect(self.path)
            self._connection.execute("PRAGMA journal_mode=OFF")
            self._connection.execute("PRAGMA synchronous=OFF")
            self._connection.execute("PRAGMA temp_store=FILE")
            self._connection.execute("PRAGMA cache_size=-8192")
            order_columns = ", ".join(
                f"k{index}_tag INTEGER NOT NULL, k{index}_value"
                for index, _field in enumerate(_ROW_ORDER_FIELDS)
            )
            self._connection.execute(
                "CREATE TABLE rows ("
                "table_name TEXT NOT NULL, sequence INTEGER PRIMARY KEY, "
                f"row_json BLOB NOT NULL, {order_columns})"
            )
            index_columns = ", ".join(
                ["table_name"]
                + [
                    value
                    for index, _field in enumerate(_ROW_ORDER_FIELDS)
                    for value in (f"k{index}_tag", f"k{index}_value")
                ]
            )
            self._connection.execute(
                f"CREATE UNIQUE INDEX rows_order_unique ON rows ({index_columns})"
            )
        except BaseException:
            connection = getattr(self, "_connection", None)
            if connection is not None:
                connection.close()
            self._finalizer()
            raise
        self._sequence = 0
        self._counts: dict[str, int] = defaultdict(int)
        self._closed = False

    def table(self, basename: str) -> _SpoolTable:
        if self._closed:
            raise CanonicalSelectorError("derive spool is closed")
        return _SpoolTable(self, basename)

    def append(self, basename: str, row: Mapping[str, Any]) -> None:
        if self._closed:
            raise CanonicalSelectorError("derive spool is closed")
        order_values: list[Any] = []
        for field in _ROW_ORDER_FIELDS:
            tag, value = _row_order_value(row.get(field))
            order_values.extend((tag, value))
        placeholders = ",".join("?" for _ in range(3 + len(order_values)))
        try:
            self._connection.execute(
                f"INSERT INTO rows VALUES ({placeholders})",
                (
                    basename,
                    self._sequence,
                    canonical_json_bytes(row),
                    *order_values,
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise CanonicalSelectorError(
                f"duplicate derived row primary key in {basename}"
            ) from exc
        self._sequence += 1
        self._counts[basename] += 1
        if self._sequence % 1024 == 0:
            self._connection.commit()

    def count(self, basename: str) -> int:
        return self._counts.get(basename, 0)

    def iter_sorted(self, basename: str) -> Iterator[dict[str, Any]]:
        if self._closed:
            raise CanonicalSelectorError("derive spool is closed")
        self._connection.commit()
        order = ", ".join(
            value
            for index, _field in enumerate(_ROW_ORDER_FIELDS)
            for value in (f"k{index}_tag", f"k{index}_value")
        )
        cursor = self._connection.execute(
            f"SELECT row_json FROM rows WHERE table_name = ? "
            f"ORDER BY {order}",
            (basename,),
        )
        try:
            for (payload,) in cursor:
                row = json.loads(bytes(payload))
                if not isinstance(row, dict):  # pragma: no cover - internal invariant
                    raise CanonicalSelectorError("derive spool row is not an object")
                yield row
        finally:
            cursor.close()

    def order_query_plan(self, basename: str) -> tuple[str, ...]:
        """Expose the tiny SQLite plan for a deterministic regression test."""

        order = ", ".join(
            value
            for index, _field in enumerate(_ROW_ORDER_FIELDS)
            for value in (f"k{index}_tag", f"k{index}_value")
        )
        rows = self._connection.execute(
            f"EXPLAIN QUERY PLAN SELECT row_json FROM rows "
            f"WHERE table_name = ? ORDER BY {order}",
            (basename,),
        ).fetchall()
        return tuple(str(row[-1]) for row in rows)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._connection.close()
        finally:
            if self._finalizer.alive:
                self._finalizer()


def _sort_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Python's key sort retains every key until sorting completes.  The old key
    # was a complete JSON encoding of each row, which duplicated the largest
    # allocation-trace payload in memory.  Audit primary keys are scalar, so a
    # compact fixed projection gives deterministic order without that byte
    # copy.  Only the normally tiny groups that collide on the declared key
    # need canonical-byte tie-breaking, so shuffled inputs remain byte-stable
    # without retaining an encoding of the complete table.
    rows.sort(key=_row_order_key)
    start = 0
    while start < len(rows):
        key = _row_order_key(rows[start])
        end = start + 1
        while end < len(rows) and _row_order_key(rows[end]) == key:
            end += 1
        if end - start > 1:
            rows[start:end] = sorted(rows[start:end], key=canonical_json_bytes)
        start = end
    return rows


def _resolve_online_runs(
    specs: Sequence[RunSpec], total_rollouts: int
) -> list[tuple[RunSpec, Path, tuple[Path, ...]]]:
    """Preflight an online cohort without decoding every attempt table.

    The lightweight header adapter resolves the authoritative rollout grid
    without decoding candidate, child, or event ledgers. Heavy canonical
    attempts are decoded one run at a time by ``_derive_online``.
    """

    labels: set[str] = set()
    roots: set[Path] = set()
    run_ids: set[str] = set()
    result: list[tuple[RunSpec, Path, tuple[Path, ...]]] = []
    for spec in specs:
        if spec.label in labels:
            raise CanonicalSelectorError(f"duplicate run label: {spec.label}")
        labels.add(spec.label)
        root = resolve_observed_root(spec.path).expanduser().resolve(strict=True)
        if root in roots:
            raise CanonicalSelectorError(f"duplicate canonical audit root: {root}")
        roots.add(root)
        try:
            attempt_paths = find_observed_attempt_dirs(root, total_rollouts=total_rollouts)
        except (EvidenceAdapterError, FileNotFoundError, OSError, ValueError) as exc:
            raise CanonicalSelectorError(
                f"run {spec.label} has invalid latest attempts: {exc}"
            ) from exc
        logical_ids: set[str] = set()
        for rollout_id, attempt_path in enumerate(attempt_paths):
            try:
                header = read_observed_attempt_header(attempt_path)
            except EvidenceAdapterError as exc:
                raise CanonicalSelectorError(str(exc)) from exc
            if header.rollout_id != rollout_id:
                raise CanonicalSelectorError(
                    f"observed rollout mismatch: expected {rollout_id}, "
                    f"got {header.rollout_id} at {attempt_path}"
                )
            logical_ids.add(header.run_id)
        if len(logical_ids) != 1:
            raise CanonicalSelectorError(f"run {spec.label} changes logical run_id")
        logical_id = next(iter(logical_ids))
        if logical_id in run_ids:
            raise CanonicalSelectorError(f"duplicate logical run_id: {logical_id}")
        run_ids.add(logical_id)
        result.append((spec, root, tuple(attempt_paths)))
    return result


def _replay_preflight(args: argparse.Namespace) -> tuple[Any, dict[str, Any]]:
    replay_source = _replay_source_module()
    artifact = verify_complete_artifact(
        args.source_dir,
        expected_schema=REPLAY_SCHEMA_VERSION,
        expected_payloads=replay_source.REPLAY_SOURCE_CORE_PAYLOAD_SCHEMAS,
        optional_payloads=replay_source.REPLAY_SOURCE_PAYLOAD_SCHEMAS,
    )
    manifest = artifact.manifest
    required = {
        "artifact_kind": "canonical_replay_source",
        "dataset_scope": REPLAY_DATASET_SCOPE,
        "evidence_basis": "portable_raw_run_attested",
        "observed_archive_only": True,
        "counterfactual_tree_growth_supported": False,
        "counterfactual_final_score_supported": False,
    }
    for field, expected in required.items():
        if manifest.get(field) != expected:
            raise CanonicalSelectorError(f"replay source manifest {field} mismatch")
    signature = manifest.get("compatibility_signature")
    if not isinstance(signature, dict):
        raise CanonicalSelectorError("replay source compatibility signature missing")
    for field in (
        "formula_id", "k", "pool_multiplier", "candidate_pool_policy",
        "frontier_prior_c",
        "total_rollouts", "analysis_geometry_id",
    ):
        if field not in signature:
            raise CanonicalSelectorError(f"compatibility signature lacks {field}")
    if signature["formula_id"] != DFT_FORMULA_ID or signature[
        "analysis_geometry_id"
    ] != ANALYSIS_GEOMETRY_ID:
        raise CanonicalSelectorError("replay source formula/geometry mismatch")
    if manifest.get("total_rollouts") != signature["total_rollouts"]:
        raise CanonicalSelectorError("replay source horizon mismatch")
    policy_groups = (
        ("max", args.max_lambda_policy),
    )
    labels: set[str] = set()
    semantics: set[tuple[str, bytes]] = set()
    for allocation_type, policies in policy_groups:
        for label, policy in policies:
            if label in labels:
                raise CanonicalSelectorError(f"duplicate replay policy label: {label}")
            semantic_key = (allocation_type, canonical_json_bytes(policy))
            if semantic_key in semantics:
                raise CanonicalSelectorError(
                    f"replay {allocation_type} policy labels duplicate semantics"
                )
            labels.add(label)
            semantics.add(semantic_key)
    resolved_runs = manifest.get("resolved_runs")
    if not isinstance(resolved_runs, list) or len(resolved_runs) != manifest.get("run_count"):
        raise CanonicalSelectorError("replay manifest resolved run cohort mismatch")
    resolved_ids: set[str] = set()
    resolved_labels: set[str] = set()
    for index, row in enumerate(resolved_runs):
        if not isinstance(row, dict) or set(row) != {"label", "run_id"}:
            raise CanonicalSelectorError("replay resolved run shape mismatch")
        run_id = _nonempty(row.get("run_id"), field=f"resolved_runs[{index}].run_id")
        label = _nonempty(row.get("label"), field=f"resolved_runs[{index}].label")
        if not LABEL_PATTERN.fullmatch(label) or run_id in resolved_ids or label in resolved_labels:
            raise CanonicalSelectorError("replay resolved runs contain duplicate/invalid metadata")
        resolved_ids.add(run_id)
        resolved_labels.add(label)
    _exact_int(manifest["total_rollouts"], field="total_rollouts", minimum=1)
    direction = manifest["raw_score_direction"]
    if direction is not None and direction not in {"minimize", "maximize"}:
        raise CanonicalSelectorError("replay raw_score_direction invalid")
    thresholds = manifest["raw_score_thresholds"]
    if not isinstance(thresholds, list):
        raise CanonicalSelectorError("replay thresholds invalid")
    normalized_thresholds = [
        _strict_finite(item, field="raw_score_threshold") for item in thresholds
    ]
    if len(set(normalized_thresholds)) != len(normalized_thresholds):
        raise CanonicalSelectorError("replay thresholds must be unique")
    return artifact, manifest


def _online_profile(attempt: CanonicalObservedAttempt, *, total_rollouts: int) -> dict[str, Any]:
    manifest = attempt.manifest
    context = str(attempt.path)
    try:
        assert_online_adapter(attempt.canonical)
        source_contract = attempt.canonical.source.contract
    except EvidenceAdapterError as exc:
        raise CanonicalSelectorError(str(exc)) from exc
    allocation_type = source_contract.allocation_type
    expected_schema = source_contract.selector_schema_version
    required = {
        "quality_formula_id": DFT_FORMULA_ID,
        "candidate_source_policy": "all_retained_archive_states",
        "write_completion_status": "complete",
        "pending_state": "drained_clean",
        "selection_batch_count": 1,
        "selection_call_indices_seen": [0],
    }
    for field, expected in required.items():
        if manifest.get(field) != expected:
            raise CanonicalSelectorError(
                f"{context}:{field} mismatch: expected {expected!r}, "
                f"got {manifest.get(field)!r}"
            )
    pool_policy = source_contract.candidate_pool_policy
    archived_pool_policy = manifest.get("candidate_pool_policy")
    normalized_archived_pool_policy = (
        QUALITY_TOP_M_POOL_POLICY
        if archived_pool_policy
        in {QUALITY_TOP_M_POOL_POLICY, "quality_ranked_topM"}
        else archived_pool_policy
    )
    if normalized_archived_pool_policy != pool_policy:
        raise CanonicalSelectorError(
            f"{context}:candidate_pool_policy mismatch: expected "
            f"{pool_policy!r}, got {manifest.get('candidate_pool_policy')!r}"
        )
    k = source_contract.k
    pool_multiplier = source_contract.pool_multiplier
    frontier = source_contract.frontier_prior_c
    policy: Mapping[str, Any] | None = None
    topology: str | None = None
    if allocation_type in {"max"}:
        topology = manifest.get("allocation_topology_policy")
        if topology != PROBLEM_ROOT_TOPOLOGY_POLICY:
            raise CanonicalSelectorError(f"{context}: topology mismatch")
        if manifest.get("problem_root_id") != PROBLEM_ROOT_ID:
            raise CanonicalSelectorError(f"{context}: problem root mismatch")
        value = _strict_finite(
            manifest.get("effective_lambda"), field=f"{context}:effective_lambda"
        )
        assert value is not None
        if not 0.0 <= value <= 1.0:
            raise CanonicalSelectorError(f"{context}: effective lambda invalid")
        archived_policy = manifest.get("lambda_policy_attestation")
        if allocation_type == "max" and not isinstance(
            archived_policy, Mapping
        ):
            raise CanonicalSelectorError(
                f"{context}: canonical Max requires a lambda policy attestation"
            )
        if archived_policy is not None and not isinstance(
            archived_policy, Mapping
        ):
            raise CanonicalSelectorError(
                f"{context}: lambda policy attestation must be an object or null"
            )
        spec = parse_lambda_policy(
            archived_policy
            if isinstance(archived_policy, Mapping)
            else {"type": "constant", "value": value}
        )
        horizon = _exact_int(
            manifest.get("lambda_total_rollouts"), field="lambda_total_rollouts", minimum=1
        )
        if horizon > total_rollouts:
            raise CanonicalSelectorError(f"{context}: policy horizon mismatch")
        resolution = resolve_lambda(
            spec,
            LambdaContext(
                rollout_id=_exact_int(manifest.get("rollout_id"), field="rollout_id"),
                total_rollouts=horizon,
            ),
        )
        archived_progress = manifest.get("lambda_progress")
        if resolution.progress is None:
            if archived_progress is not None:
                raise CanonicalSelectorError(f"{context}: policy progress mismatch")
        elif not pure_relative_close(archived_progress, resolution.progress):
            raise CanonicalSelectorError(f"{context}: policy progress mismatch")
        if not pure_relative_close(value, resolution.value):
            raise CanonicalSelectorError(f"{context}: effective lambda mismatch")
        policy = run_lambda_policy(
            spec.semantic_object(), segment_rollouts=horizon, total_rollouts=total_rollouts
        )
    elif any(
        manifest.get(field) is not None
        for field in (
            "effective_lambda",
            "lambda_policy_attestation",
            "lambda_total_rollouts",
            "lambda_progress",
            "allocation_topology_policy",
            "problem_root_id",
        )
    ):
        raise CanonicalSelectorError(f"{context}: ranked profile claims coverage fields")
    return _make_profile(
        dataset_scope=ONLINE_DATASET_SCOPE,
        profile_kind="source_and_evaluated",
        selector_schema_version=str(expected_schema),
        allocation_type=str(allocation_type),
        k=k,
        pool_multiplier=pool_multiplier,
        candidate_pool_policy=pool_policy,
        frontier_prior_c=frontier,
        total_rollouts=total_rollouts,
        actual_topology=topology,
        normalized_lambda_policy=policy,
        analysis_geometry_id=ANALYSIS_GEOMETRY_ID,
        lineage_weighting=manifest.get("lineage_weighting", "inverse_depth"),
        history_observation_policy=(
            DFT_HISTORY_OBSERVATION_POLICY
            if _history_observation_policy(attempt) == DFT_HISTORY_OBSERVATION_POLICY
            else None
        ),
    )


def _validate_attempt_rows(attempt: CanonicalObservedAttempt, profile: Mapping[str, Any]) -> None:
    manifest = attempt.manifest
    context = str(attempt.path)
    row_counts = manifest.get("row_counts")
    if not isinstance(row_counts, dict):
        raise CanonicalSelectorError(f"{context}: row_counts must be an object")
    observed = {
        "candidates": len(attempt.candidates),
        "parent_selections": len(attempt.selectors),
        "child_attempts": len(attempt.children),
        "sampler_events": len(attempt.events),
        "allocation_steps": len(attempt.allocation_slot_trace),
    }
    for field, count in observed.items():
        if row_counts.get(field) != count:
            raise CanonicalSelectorError(f"{context}: row count mismatch for {field}")
    k = int(profile["k"])
    r_target = _exact_int(
        manifest.get("r_target"), field=f"{context}:r_target", minimum=1
    )
    selected_count = len(attempt.selectors)
    valid_count = (
        0 < selected_count <= k
        if profile["allocation_type"] == "ranked_greedy_hard_lineage"
        else selected_count == k
    )
    if not valid_count or len(attempt.children) != selected_count * r_target:
        raise CanonicalSelectorError(f"{context}: selector/child cardinality mismatch")
    for index, row in enumerate(attempt.selectors):
        if row.get("selection_status") != "realized":
            raise CanonicalSelectorError(
                f"{context}: selector[{index}] is not a realized observed selection"
            )
        if row.get("selection_status_reason") is not None:
            raise CanonicalSelectorError(
                f"{context}: realized selector[{index}] carries a status reason"
            )
    if not attempt.candidates or not attempt.allocation_slot_trace:
        raise CanonicalSelectorError(f"{context}: candidate or allocation trace is empty")
    run_id = manifest.get("run_id")
    rollout_id = manifest.get("rollout_id")
    attempt_uuid = manifest.get("attempt_uuid")
    batch_values = {
        row.get("selection_batch_id")
        for rows in (
            attempt.candidates,
            attempt.selectors,
            attempt.children,
            attempt.allocation_slot_trace,
        )
        for row in rows
    }
    expected_batch_id = manifest.get("selection_batch_id")
    if batch_values != {expected_batch_id} or not isinstance(
        expected_batch_id, str
    ):
        raise CanonicalSelectorError(f"{context}: row selection_batch_id mismatch")
    batch_id = expected_batch_id
    tables = (
        ("candidate", attempt.candidates, ("candidate_state_id",)),
        ("selector", attempt.selectors, ("selector_slot",)),
        ("child", attempt.children, ("child_attempt_id",)),
        ("event", attempt.events, ("sampler_event_id",)),
        (
            "allocation",
            attempt.allocation_slot_trace,
            ("slot", "candidate_state_id"),
        ),
    )
    for table, rows, key_fields in tables:
        keys: set[tuple[Any, ...]] = set()
        for index, row in enumerate(rows):
            for field, expected in (
                ("run_id", run_id),
                ("rollout_id", rollout_id),
                ("attempt_uuid", attempt_uuid),
                ("selection_batch_id", batch_id),
            ):
                if (
                    table == "event"
                    and field == "selection_batch_id"
                    and row.get("event_reason") != "failed_rollout_recorded"
                ):
                    continue
                observed = row.get(field)
                if observed != expected:
                    raise CanonicalSelectorError(
                        f"{context}:{table}[{index}].{field} identity mismatch"
                    )
            key = tuple(row.get(field) for field in key_fields)
            if any(value is None for value in key) or key in keys:
                raise CanonicalSelectorError(f"{context}: duplicate/invalid {table} key")
            keys.add(key)
    archive_indices: set[int] = set()
    for row in attempt.candidates:
        state_id = _nonempty(row.get("candidate_state_id"), field="candidate_state_id")
        archive_index = _exact_int(row.get("archive_index"), field="archive_index")
        if archive_index in archive_indices:
            raise CanonicalSelectorError(f"{context}: duplicate archive_index")
        archive_indices.add(archive_index)
        path = row.get("historical_lineage_path")
        if (
            not isinstance(path, list)
            or not path
            or path[-1] != state_id
            or len(path) != len(set(path))
        ):
            raise CanonicalSelectorError(f"{context}: invalid candidate lineage path")


def _validate_online_event_ledgers(attempts: Sequence[CanonicalObservedAttempt]) -> None:
    """Apply the portable-source event contract to the online audit as well.

    Causal identifiers are local to an attempt.  Subject-origin identifiers
    may refer to an entity created in an earlier rollout, so they are checked
    only after every attempt in the run has been normalized.
    """

    parent_ids: set[str] = set()
    child_ids: set[str] = set()
    normalized_events: list[dict[str, Any]] = []
    for attempt in attempts:
        current_parent_ids = {
            _nonempty(row.get("parent_selection_id"), field="parent_selection_id")
            for row in attempt.selectors
        }
        current_child_ids = {
            _nonempty(row.get("child_attempt_id"), field="child_attempt_id")
            for row in attempt.children
        }
        parent_ids.update(current_parent_ids)
        child_ids.update(current_child_ids)
        if {
            str(row["parent_selection_id"])
            for row in attempt.runtime.parent_selections
        } != current_parent_ids:
            raise CanonicalSelectorError(
                f"{attempt.path}: canonical parent-selection projection mismatch"
            )
        if {
            str(row["child_attempt_id"])
            for row in attempt.runtime.child_attempts
        } != current_child_ids:
            raise CanonicalSelectorError(
                f"{attempt.path}: canonical child-attempt projection mismatch"
            )
        normalized_events.extend(attempt.runtime.sampler_events)
    for event in normalized_events:
        for field, valid_ids in (
            ("subject_parent_selection_id", parent_ids),
            ("subject_child_attempt_id", child_ids),
        ):
            value = event.get(field)
            if value is not None and value not in valid_ids:
                raise CanonicalSelectorError(
                    f"online sampler event {field} does not resolve within the run"
                )


def _candidate_snapshots(
    evidence: CanonicalAttemptEvidence,
) -> tuple[CandidateSnapshot, ...]:
    snapshots: list[CandidateSnapshot] = []
    for row in evidence.source.candidates:
        snapshots.append(
            CandidateSnapshot(
                state_id=row.state_id,
                archive_index=row.archive_index,
                state_value=row.rank_state_value,
                ranking_depth=row.historical_depth,
                lineage_path_ids_root_to_self=row.historical_lineage_path,
            )
        )
    return tuple(snapshots)


def _validate_history_observation_policies(
    attempts: Sequence[CanonicalObservedAttempt],
) -> None:
    policy_by_run: dict[str, str] = {}
    for attempt in attempts:
        run_id = str(attempt.manifest.get("run_id"))
        policy = _history_observation_policy(attempt)
        if policy_by_run.setdefault(run_id, policy) != policy:
            raise CanonicalSelectorError(
                f"{attempt.path}: history observation policy changes within run {run_id!r}"
            )


def _bundle_history(attempts: Sequence[CanonicalObservedAttempt]) -> tuple[BundleEvidence, ...]:
    _validate_history_observation_policies(attempts)
    bundles: list[BundleEvidence] = []
    seen_child_attempts: set[str] = set()
    for attempt in attempts:
        rollout_id = _exact_int(attempt.manifest.get("rollout_id"), field="rollout_id")
        grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for child in attempt.children:
            child_id = _nonempty(child.get("child_attempt_id"), field="child_attempt_id")
            if child_id in seen_child_attempts:
                raise CanonicalSelectorError(f"duplicate child attempt: {child_id}")
            seen_child_attempts.add(child_id)
            selection_id = _nonempty(
                child.get("parent_selection_id"), field="parent_selection_id"
            )
            grouped[selection_id].append(child)
        selector_by_selection = {
            _nonempty(row.get("parent_selection_id"), field="selector.parent_selection_id"): row
            for row in attempt.selectors
        }
        if set(selector_by_selection) != set(grouped):
            raise CanonicalSelectorError(f"{attempt.path}: selector/bundle set mismatch")
        for selection_id, children in grouped.items():
            children.sort(
                key=lambda row: (
                    _exact_int(row.get("rollout_idx_within_parent"), field="within"),
                    str(row.get("child_attempt_id")),
                )
            )
            expected = _exact_int(
                attempt.manifest.get("r_target"),
                field="r_target",
                minimum=1,
            )
            if len(children) != expected:
                raise CanonicalSelectorError(f"{attempt.path}: incomplete bundle {selection_id}")
            within_indices = [
                _exact_int(row.get("rollout_idx_within_parent"), field="within")
                for row in children
            ]
            if within_indices != list(range(expected)):
                raise CanonicalSelectorError(f"{attempt.path}: bundle indices are not dense")
            parent_ids = {row.get("parent_state_id") for row in children}
            if len(parent_ids) != 1:
                raise CanonicalSelectorError(f"{attempt.path}: bundle parent mismatch")
            parent_id = _nonempty(next(iter(parent_ids)), field="parent_state_id")
            if selector_by_selection[selection_id].get("selected_state_id") != parent_id:
                raise CanonicalSelectorError(f"{attempt.path}: selector/bundle parent mismatch")
            rewards, infra_excluded = _bundle_reward_observations(attempt, children)
            bundles.append(
                BundleEvidence(
                    parent_state_id=parent_id,
                    rollout_id=rollout_id,
                    expected_rollouts_per_parent=expected,
                    finite_child_rewards=tuple(rewards),
                    infra_excluded=infra_excluded,
                )
            )
    return tuple(sorted(bundles, key=lambda item: (item.rollout_id, item.parent_state_id)))


def _phi_pairs(value: Any, *, field: str) -> tuple[tuple[str, float], ...]:
    if value in (None, []):
        return ()
    if not isinstance(value, list):
        raise CanonicalSelectorError(f"{field} must be a list")
    output: list[tuple[str, float]] = []
    for item in value:
        if not isinstance(item, dict):
            raise CanonicalSelectorError(f"{field} entry must be an object")
        feature_id = _nonempty(item.get("feature_id"), field=f"{field}.feature_id")
        weight = _strict_finite(item.get("weight"), field=f"{field}.weight")
        assert weight is not None
        output.append((feature_id, weight))
    return tuple(output)


def _pair_objects(value: Sequence[tuple[str, float]], value_field: str) -> list[dict[str, Any]]:
    return [
        {"feature_id": feature_id, value_field: amount}
        for feature_id, amount in value
    ]


def _pairs_close(
    left: Sequence[tuple[str, float]], right: Sequence[tuple[str, float]]
) -> bool:
    return len(left) == len(right) and all(
        left_id == right_id and pure_relative_close(left_value, right_value)
        for (left_id, left_value), (right_id, right_value) in zip(left, right, strict=True)
    )


def _selected_phi_overlap(
    selected: Sequence[str], geometry_by_id: Mapping[str, Sequence[tuple[str, float]]]
) -> float | None:
    values: list[float] = []
    for index, left in enumerate(selected):
        left_phi = dict(geometry_by_id.get(left, ()))
        for right in selected[index + 1 :]:
            right_phi = dict(geometry_by_id.get(right, ()))
            values.append(
                sum(min(weight, right_phi.get(feature_id, 0.0)) for feature_id, weight in left_phi.items())
            )
    return mean(values) if values else None


def _percentile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def _legacy_dft_phase(rollout_id: int) -> str:
    """Map a rollout to the pinned DFT mechanism audit's default phase."""

    for start, end, label in LEGACY_DFT_PHASE_BINS:
        if start <= rollout_id <= end:
            return label
    return "out_of_phase_range"


def _legacy_exact_count_bucket(value: Any) -> str:
    """Preserve the pinned DFT mechanism exact-count grouping."""

    count = int(value or 0)
    if count <= 0:
        return "none"
    if count == 1:
        return "n1"
    if count <= 3:
        return "n2_3"
    if count <= 7:
        return "n4_7"
    return "n8_plus"


def _reward_quantile_w1(left: Sequence[float], right: Sequence[float]) -> float | None:
    if not left or not right:
        return None
    return mean(
        abs(_percentile(left, index / 64) - _percentile(right, index / 64))
        for index in range(65)
    )


def _pearson(left: Sequence[float], right: Sequence[float]) -> float | None:
    if len(left) != len(right) or len(left) < 2:
        return None
    left_mean, right_mean = mean(left), mean(right)
    left_centered = [value - left_mean for value in left]
    right_centered = [value - right_mean for value in right]
    denominator = math.sqrt(
        sum(value * value for value in left_centered)
        * sum(value * value for value in right_centered)
    )
    if denominator == 0.0:
        return None
    return sum(
        left_value * right_value
        for left_value, right_value in zip(left_centered, right_centered, strict=True)
    ) / denominator


def _midranks(values: Sequence[float]) -> list[float]:
    ordered = sorted(enumerate(values), key=lambda item: (item[1], item[0]))
    result = [0.0] * len(values)
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][1] == ordered[index][1]:
            end += 1
        rank = (index + 1 + end) / 2.0
        for original_index, _value in ordered[index:end]:
            result[original_index] = rank
        index = end
    return result


def _calibration_statistics(
    predictions: Sequence[float], outcomes: Sequence[float]
) -> dict[str, Any]:
    if len(predictions) != len(outcomes) or not predictions:
        return {
            "record_count": len(predictions),
            "mean_prediction": None,
            "mean_outcome": None,
            "mean_error": None,
            "mean_absolute_error": None,
            "root_mean_squared_error": None,
            "pearson_correlation": None,
            "spearman_correlation": None,
        }
    errors = [outcome - prediction for prediction, outcome in zip(predictions, outcomes, strict=True)]
    return {
        "record_count": len(predictions),
        "mean_prediction": mean(predictions),
        "mean_outcome": mean(outcomes),
        "mean_error": mean(errors),
        "mean_absolute_error": mean(abs(value) for value in errors),
        "root_mean_squared_error": math.sqrt(mean(value * value for value in errors)),
        "pearson_correlation": _pearson(predictions, outcomes),
        "spearman_correlation": _pearson(_midranks(predictions), _midranks(outcomes)),
    }


def _legacy_quality_calibration_statistics(
    rows: Sequence[Mapping[str, Any]],
    *,
    prediction_field: str,
) -> dict[str, Any]:
    """Project the pinned single-run calibration formula with explicit sign.

    The historical ``bias`` was ``prediction - outcome``.  The general
    canonical association summary publishes ``outcome - prediction`` as
    ``mean_error``; keeping the sign in this field name avoids treating those
    two differently oriented quantities as aliases.
    """

    pairs = [
        (float(prediction), float(outcome))
        for row in rows
        if isinstance((prediction := row.get(prediction_field)), (int, float))
        and not isinstance(prediction, bool)
        and math.isfinite(float(prediction))
        and isinstance((outcome := row.get("u_next")), (int, float))
        and not isinstance(outcome, bool)
        and math.isfinite(float(outcome))
    ]
    if not pairs:
        return {
            "record_count": 0,
            "mean_prediction": None,
            "mean_outcome": None,
            "prediction_minus_outcome_bias": None,
            "mean_absolute_error": None,
            "root_mean_squared_error": None,
            "spearman_correlation": None,
            "calibration_bins": [],
        }
    predictions = [pair[0] for pair in pairs]
    outcomes = [pair[1] for pair in pairs]
    errors = [prediction - outcome for prediction, outcome in pairs]
    bins: list[dict[str, Any]] = []
    for index in range(5):
        lower = index / 5.0
        upper = (index + 1) / 5.0
        members = [
            (prediction, outcome)
            for prediction, outcome in pairs
            if (
                lower <= prediction <= upper
                if index == 4
                else lower <= prediction < upper
            )
        ]
        bins.append(
            {
                "lower": lower,
                "upper": upper,
                "record_count": len(members),
                "mean_prediction": (
                    mean(item[0] for item in members) if members else None
                ),
                "mean_outcome": (
                    mean(item[1] for item in members) if members else None
                ),
            }
        )
    return {
        "record_count": len(pairs),
        "mean_prediction": mean(predictions),
        "mean_outcome": mean(outcomes),
        "prediction_minus_outcome_bias": mean(errors),
        "mean_absolute_error": mean(abs(value) for value in errors),
        "root_mean_squared_error": math.sqrt(
            mean(value * value for value in errors)
        ),
        "spearman_correlation": _pearson(
            _midranks(predictions), _midranks(outcomes)
        ),
        "calibration_bins": bins,
    }


def _legacy_frontier_prior_rank_statistics(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Project the pinned frontier-prior rank diagnostic for one run."""

    pairs = [
        (float(prior), float(outcome))
        for row in rows
        if isinstance((prior := row.get("parent_prior")), (int, float))
        and not isinstance(prior, bool)
        and math.isfinite(float(prior))
        and isinstance((outcome := row.get("u_next")), (int, float))
        and not isinstance(outcome, bool)
        and math.isfinite(float(outcome))
    ]
    if not pairs:
        return {
            "record_count": 0,
            "spearman_correlation": None,
            "top_quartile_threshold": None,
            "top_quartile_mean_outcome": None,
            "other_mean_outcome": None,
            "top_quartile_uplift": None,
        }
    priors = [item[0] for item in pairs]
    outcomes = [item[1] for item in pairs]
    threshold = _percentile(priors, 0.75)
    top = [outcome for prior, outcome in pairs if prior >= threshold]
    rest = [outcome for prior, outcome in pairs if prior < threshold]
    return {
        "record_count": len(pairs),
        "spearman_correlation": _pearson(_midranks(priors), _midranks(outcomes)),
        "top_quartile_threshold": threshold,
        "top_quartile_mean_outcome": mean(top) if top else None,
        "other_mean_outcome": mean(rest) if rest else None,
        "top_quartile_uplift": (
            mean(top) - mean(rest) if top and rest else None
        ),
    }


def _legacy_quality_calibration_summary_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    run_id: str,
    source_profile_id: str,
) -> list[dict[str, Any]]:
    """Preserve pinned single-run calibration and prior-rank projections."""

    common = _common_row(
        dataset_scope=ONLINE_DATASET_SCOPE,
        evidence_kind="online_legacy_quality_calibration_projection",
        run_id=run_id,
        source_profile_id=source_profile_id,
        evaluated_profile_id=None,
    )
    observed = [row for row in rows if row.get("quality_branch") == OBSERVED_REUSE]
    grouped: list[tuple[tuple[str, ...], tuple[str, ...], list[Mapping[str, Any]]]] = [
        (("quality_branch",), (OBSERVED_REUSE,), observed)
    ]
    for fields in (
        ("phase",),
        ("exact_evidence_count_bucket",),
        ("phase", "exact_evidence_count_bucket"),
    ):
        values: dict[tuple[str, ...], list[Mapping[str, Any]]] = defaultdict(list)
        for row in observed:
            values[tuple(str(row.get(field) or "unknown") for field in fields)].append(
                row
            )
        grouped.extend((fields, key, group) for key, group in sorted(values.items()))
    output = [
        {
            **common,
            "analysis_kind": "legacy_observed_reuse_q_utility_calibration",
            "legacy_formula_id": "dft_mechanism_calibration_stats_v1",
            "group_fields": list(fields),
            "group_values": list(values),
            "calibration_group": "legacy_" + "__".join(fields),
            "calibration_group_value": "__".join(values),
            "quality_branch": (
                values[fields.index("quality_branch")]
                if "quality_branch" in fields
                else None
            ),
            "exact_evidence_count": None,
            "prediction_field": "q_dft",
            "outcome_field": "u_next",
            "selection_conditioned": True,
            "unselected_outcome_available": False,
            "causal_calibration_supported": False,
            "causal_contribution_supported": False,
            **_legacy_quality_calibration_statistics(
                group,
                prediction_field="q_dft",
            ),
        }
        for fields, values, group in grouped
    ]
    frontier = [
        row for row in rows if row.get("quality_branch") == FRONTIER_PRIOR
    ]
    output.append(
        {
            **common,
            "analysis_kind": "legacy_frontier_prior_rank_utility",
            "legacy_formula_id": "dft_mechanism_prior_rank_stats_v1",
            "group_fields": ["quality_branch"],
            "group_values": [FRONTIER_PRIOR],
            "calibration_group": "legacy_quality_branch",
            "calibration_group_value": FRONTIER_PRIOR,
            "quality_branch": FRONTIER_PRIOR,
            "exact_evidence_count": None,
            "prediction_field": "parent_prior",
            "outcome_field": "u_next",
            "selection_conditioned": True,
            "unselected_outcome_available": False,
            "causal_calibration_supported": False,
            "causal_contribution_supported": False,
            **_legacy_frontier_prior_rank_statistics(frontier),
        }
    )
    return output


def _legacy_quality_run_first_cohort_rows(
    *,
    calibration_rows: Sequence[Mapping[str, Any]],
    run_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Restore the pinned multi-run quality summaries without row pooling.

    Runs are grouped by their complete comparison identity and canonical source
    profile.  Every published cohort metric first computes a statistic within
    one run and then gives each contributing run one equal vote.  The pooled
    selected-row calculation is retained only as explicitly labelled
    descriptive evidence for the grouped calibration rows.
    """

    run_by_id: dict[str, Mapping[str, Any]] = {}
    for row in run_rows:
        run_id = _nonempty(row.get("run_id"), field="run_id")
        if run_id in run_by_id:
            raise CanonicalSelectorError(
                f"duplicate run identity in quality cohort: {run_id}"
            )
        run_by_id[run_id] = row
    for row in calibration_rows:
        run_id = _nonempty(row.get("run_id"), field="calibration run_id")
        run = run_by_id.get(run_id)
        if run is None:
            raise CanonicalSelectorError(
                f"quality calibration row references unknown run: {run_id}"
            )
        if row.get("source_profile_id") != run.get("source_profile_id"):
            raise CanonicalSelectorError(
                f"quality calibration source profile mismatch for run {run_id}"
            )

    identity_fields = (
        "source_profile_id",
        "family",
        "task_profile",
        "model",
        "baseline_semantics",
    )
    cohorts: dict[tuple[str, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in run_rows:
        identity = tuple(
            _nonempty(row.get(field), field=f"quality cohort {field}")
            for field in identity_fields
        )
        cohorts[identity].append(row)

    def finite_mean(rows: Sequence[Mapping[str, Any]], field: str) -> float | None:
        values = [
            float(value)
            for row in rows
            if isinstance((value := row.get(field)), (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        ]
        return mean(values) if values else None

    output: list[dict[str, Any]] = []
    for identity, members in sorted(cohorts.items()):
        member_rows = sorted(members, key=lambda row: str(row["run_id"]))
        member_ids = [str(row["run_id"]) for row in member_rows]
        member_id_set = set(member_ids)
        member_calibration = [
            row for row in calibration_rows if str(row["run_id"]) in member_id_set
        ]
        source_profile_id = identity[0]
        cohort_identity = dict(zip(identity_fields, identity, strict=True))
        base = {
            **_common_row(
                dataset_scope=ONLINE_DATASET_SCOPE,
                evidence_kind="online_legacy_quality_run_first_cohort",
                run_id=None,
                source_profile_id=source_profile_id,
                evaluated_profile_id=None,
            ),
            "aggregation_level": "cohort",
            "aggregation_order": "run_first_equal_weight",
            "cohort_identity": cohort_identity,
            "member_run_ids": member_ids,
            "member_run_labels": [str(row["label"]) for row in member_rows],
            "outcome_field": "u_next",
            "selection_conditioned": True,
            "unselected_outcome_available": False,
            "causal_calibration_supported": False,
            "causal_contribution_supported": False,
        }

        for branch in (OBSERVED_REUSE, FRONTIER_PRIOR):
            per_run: list[dict[str, Any]] = []
            for run in member_rows:
                run_id = str(run["run_id"])
                rows = [
                    row
                    for row in member_calibration
                    if row.get("run_id") == run_id
                    and row.get("quality_branch") == branch
                ]
                stats = (
                    _legacy_quality_calibration_statistics(
                        rows, prediction_field="q_dft"
                    )
                    if branch == OBSERVED_REUSE
                    else _legacy_frontier_prior_rank_statistics(rows)
                )
                per_run.append(
                    {
                        "run_id": run_id,
                        "run_label": str(run["label"]),
                        **stats,
                    }
                )
            output.append(
                {
                    **base,
                    "analysis_kind": "legacy_quality_branch_run_first_cohort",
                    "legacy_formula_id": "dft_mechanism_canonical_run_calibration_v1",
                    "group_fields": ["quality_branch"],
                    "group_values": [branch],
                    "calibration_group": "cohort_quality_branch",
                    "calibration_group_value": branch,
                    "quality_branch": branch,
                    "prediction_field": (
                        "q_dft" if branch == OBSERVED_REUSE else "parent_prior"
                    ),
                    "selected_row_count": sum(
                        int(row["record_count"]) for row in per_run
                    ),
                    "run_count": len(per_run),
                    "run_count_with_outcome": sum(
                        int(row["record_count"]) > 0 for row in per_run
                    ),
                    "run_first_spearman_correlation": finite_mean(
                        per_run, "spearman_correlation"
                    ),
                    "run_first_mean_absolute_error": finite_mean(
                        per_run, "mean_absolute_error"
                    ),
                    "run_first_prediction_minus_outcome_bias": finite_mean(
                        per_run, "prediction_minus_outcome_bias"
                    ),
                    "run_first_top_quartile_uplift": finite_mean(
                        per_run, "top_quartile_uplift"
                    ),
                    "per_run": per_run,
                }
            )

        observed = [
            row
            for row in member_calibration
            if row.get("quality_branch") == OBSERVED_REUSE
        ]
        for fields in (
            ("phase",),
            ("exact_evidence_count_bucket",),
            ("phase", "exact_evidence_count_bucket"),
        ):
            grouped: dict[tuple[str, ...], list[Mapping[str, Any]]] = defaultdict(list)
            for row in observed:
                key = tuple(str(row.get(field) or "unknown") for field in fields)
                grouped[key].append(row)
            for values, group in sorted(grouped.items()):
                rows_by_run: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
                for row in group:
                    rows_by_run[str(row["run_id"])].append(row)
                per_run = [
                    {
                        "run_id": run_id,
                        "run_label": str(run_by_id[run_id]["label"]),
                        **_legacy_quality_calibration_statistics(
                            rows, prediction_field="q_dft"
                        ),
                    }
                    for run_id, rows in sorted(rows_by_run.items())
                ]
                pooled = _legacy_quality_calibration_statistics(
                    group, prediction_field="q_dft"
                )
                bins: list[dict[str, Any]] = []
                for index in range(5):
                    contributing = [
                        row["calibration_bins"][index]
                        for row in per_run
                        if len(row["calibration_bins"]) > index
                        and int(row["calibration_bins"][index]["record_count"]) > 0
                    ]
                    bins.append(
                        {
                            "lower": index / 5.0,
                            "upper": (index + 1) / 5.0,
                            "selected_row_count": sum(
                                int(row["record_count"]) for row in contributing
                            ),
                            "run_count": len(contributing),
                            "run_first_mean_prediction": finite_mean(
                                contributing, "mean_prediction"
                            ),
                            "run_first_mean_outcome": finite_mean(
                                contributing, "mean_outcome"
                            ),
                        }
                    )
                output.append(
                    {
                        **base,
                        "analysis_kind": (
                            "legacy_observed_reuse_run_first_grouped_calibration"
                        ),
                        "legacy_formula_id": (
                            "dft_mechanism_run_first_calibration_v1"
                        ),
                        "group_fields": list(fields),
                        "group_values": list(values),
                        "calibration_group": "cohort_" + "__".join(fields),
                        "calibration_group_value": "__".join(values),
                        "quality_branch": OBSERVED_REUSE,
                        "prediction_field": "q_dft",
                        "selected_row_count": int(pooled["record_count"]),
                        "run_count": len(per_run),
                        "run_count_with_outcome": sum(
                            int(row["record_count"]) > 0 for row in per_run
                        ),
                        "run_first_mean_prediction": finite_mean(
                            per_run, "mean_prediction"
                        ),
                        "run_first_mean_outcome": finite_mean(
                            per_run, "mean_outcome"
                        ),
                        "run_first_prediction_minus_outcome_bias": finite_mean(
                            per_run, "prediction_minus_outcome_bias"
                        ),
                        "run_first_mean_absolute_error": finite_mean(
                            per_run, "mean_absolute_error"
                        ),
                        "run_first_root_mean_squared_error": finite_mean(
                            per_run, "root_mean_squared_error"
                        ),
                        "run_first_spearman_correlation": finite_mean(
                            per_run, "spearman_correlation"
                        ),
                        "calibration_bins": bins,
                        "per_run": per_run,
                        "pooled_selected_rows_descriptive": pooled,
                    }
                )
    return output


def _legacy_phase_quality_distribution_rows(
    *,
    attempts: Sequence[CanonicalObservedAttempt],
    source_profile_id: str,
) -> list[dict[str, Any]]:
    """Aggregate canonical q values by the pinned phase/scope/branch grid."""

    if not attempts:
        return []
    run_id = str(attempts[0].manifest["run_id"])
    values: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    legacy_scope = {
        "source": "source",
        "candidate_pool": "topM_pool",
        "selected": "selected_topK",
    }
    for attempt in attempts:
        if attempt.manifest.get("run_id") != run_id:
            raise CanonicalSelectorError(
                "legacy phase quality projection contains multiple run IDs"
            )
        rollout_id = _exact_int(
            attempt.manifest.get("rollout_id"), field="rollout_id"
        )
        _batch_id, selected_ids = _selector_actual(attempt)
        selected = set(selected_ids)
        source_rows = list(attempt.candidates)
        scopes = {
            "source": source_rows,
            "candidate_pool": [
                row
                for row in source_rows
                if row.get("in_candidate_pool") is True
            ],
            "selected": [
                row
                for row in source_rows
                if str(row.get("candidate_state_id")) in selected
            ],
        }
        phase = _legacy_dft_phase(rollout_id)
        for scope, rows in scopes.items():
            for row in rows:
                branch = str(row.get("quality_branch"))
                if branch not in {OBSERVED_REUSE, FRONTIER_PRIOR}:
                    raise CanonicalSelectorError(
                        f"{attempt.path}: unsupported quality branch {branch!r}"
                    )
                quality = _strict_finite(
                    row.get("quality_score"), field="quality_score"
                )
                assert quality is not None
                values[(scope, phase, branch)].append(quality)
    common = _common_row(
        dataset_scope=ONLINE_DATASET_SCOPE,
        evidence_kind="online_legacy_phase_quality_distribution",
        run_id=run_id,
        source_profile_id=source_profile_id,
        evaluated_profile_id=source_profile_id,
    )
    return [
        {
            **common,
            "aggregation_level": "phase",
            "phase_policy_id": LEGACY_DFT_PHASE_POLICY_ID,
            "rollout_id": None,
            "attempt_uuid": None,
            "selection_batch_id": None,
            "scope": scope,
            "legacy_scope_id": legacy_scope[scope],
            "phase": phase,
            "quality_branch": branch,
            "candidate_count": len(group),
            "q_min": min(group),
            "q_mean": mean(group),
            "q_p25": _percentile(group, 0.25),
            "q_median": _percentile(group, 0.5),
            "q_p75": _percentile(group, 0.75),
            "q_p90": _percentile(group, 0.9),
            "q_max": max(group),
        }
        for (scope, phase, branch), group in sorted(values.items())
    ]


def _quality_association_summary_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    run_id: str,
    source_profile_id: str,
    outcome_field: str,
    evidence_kind: str,
    analysis_kind: str,
) -> list[dict[str, Any]]:
    """Summarize one explicitly named selected-parent quality association."""

    groups: list[tuple[str, str, list[Mapping[str, Any]]]] = []
    for branch in (None, "observed_reuse", "frontier_prior"):
        groups.append(
            (
                "quality_branch",
                branch or "all",
                [
                    row
                    for row in rows
                    if branch is None or row.get("quality_branch") == branch
                ],
            )
        )
    exact_counts = sorted(
        {
            int(row["exact_evidence_count"])
            for row in rows
            if type(row.get("exact_evidence_count")) is int
            and int(row["exact_evidence_count"]) >= 0
        }
    )
    for exact_count in exact_counts:
        groups.append(
            (
                "exact_evidence_count",
                str(exact_count),
                [
                    row
                    for row in rows
                    if row.get("exact_evidence_count") == exact_count
                ],
            )
        )
    output: list[dict[str, Any]] = []
    for group_field, group_value, grouped in groups:
        pairs = [
            (float(prediction), float(outcome))
            for row in grouped
            if isinstance((prediction := row.get("q_dft")), (int, float))
            and not isinstance(prediction, bool)
            and isinstance((outcome := row.get(outcome_field)), (int, float))
            and not isinstance(outcome, bool)
        ]
        output.append(
            {
                **_common_row(
                    dataset_scope=ONLINE_DATASET_SCOPE,
                    evidence_kind=evidence_kind,
                    run_id=run_id,
                    source_profile_id=source_profile_id,
                    evaluated_profile_id=None,
                ),
                "analysis_kind": analysis_kind,
                "calibration_group": group_field,
                "calibration_group_value": group_value,
                "quality_branch": (
                    group_value if group_field == "quality_branch" else None
                ),
                "exact_evidence_count": (
                    int(group_value)
                    if group_field == "exact_evidence_count"
                    else None
                ),
                "prediction_field": "q_dft",
                "outcome_field": outcome_field,
                "selection_conditioned": True,
                "causal_calibration_supported": False,
                **_calibration_statistics(
                    [pair[0] for pair in pairs],
                    [pair[1] for pair in pairs],
                ),
            }
        )
    return output


def _max_value(
    selected: Sequence[str],
    quality_by_id: Mapping[str, Any],
    phi_by_id: Mapping[str, Sequence[tuple[str, float]]],
) -> float:
    covered_best: dict[str, float] = {}
    for state_id in selected:
        q_value = float(quality_by_id[state_id].q_dft)
        for feature_id, weight in phi_by_id.get(state_id, ()):
            covered_best[feature_id] = max(
                covered_best.get(feature_id, 0.0), q_value * weight
            )
    return sum(covered_best.values())


def _branch_fractions(rows: Sequence[Any]) -> dict[str, float]:
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        counts[str(row.quality_branch)] += 1
    total = len(rows)
    return {key: value / total for key, value in sorted(counts.items())} if total else {}


def _geometry_population_means(
    state_ids: Sequence[str], phi_by_id: Mapping[str, Sequence[tuple[str, float]]]
) -> tuple[float | None, float | None, float | None]:
    if not state_ids:
        return None, None, None
    root_mass: list[float] = []
    generated_mass: list[float] = []
    support: list[float] = []
    for state_id in state_ids:
        phi = tuple(phi_by_id.get(state_id, ()))
        root = next((weight for feature_id, weight in phi if feature_id == "__tt_problem_root__"), 0.0)
        root_mass.append(root)
        generated_mass.append(1.0 - root)
        denominator = sum(weight * weight for _feature_id, weight in phi)
        support.append(1.0 / denominator if denominator > 0.0 else 0.0)
    return mean(root_mass), mean(generated_mass), mean(support)


def _geometry_aggregates(
    pool: Sequence[str],
    selected: Sequence[str],
    phi_by_id: Mapping[str, Sequence[tuple[str, float]]],
) -> dict[str, float | None]:
    pool_values = _geometry_population_means(pool, phi_by_id)
    selected_values = _geometry_population_means(selected, phi_by_id)
    return {
        "geometry_pool_root_mass_mean": pool_values[0],
        "geometry_pool_generated_mass_mean": pool_values[1],
        "geometry_pool_effective_support_mean": pool_values[2],
        "geometry_pool_pair_overlap_mean": _selected_phi_overlap(pool, phi_by_id),
        "geometry_selected_root_mass_mean": selected_values[0],
        "geometry_selected_generated_mass_mean": selected_values[1],
        "geometry_selected_effective_support_mean": selected_values[2],
        "geometry_selected_pair_overlap_mean": _selected_phi_overlap(selected, phi_by_id),
    }


def _quality_regret(baseline: float, selected: float) -> float:
    delta = baseline - selected
    if pure_relative_close(baseline, selected):
        return 0.0
    if delta < 0.0:
        raise CanonicalSelectorError("selected quality exceeds canonical quality Top-K")
    return delta


def _run_first_summary(
    *,
    run_ids: Sequence[str],
    profiles: Sequence[str],
    rollout_rows: Sequence[Mapping[str, Any]],
    outcome_rows: Sequence[Mapping[str, Any]],
    pair_rows: Sequence[Mapping[str, Any]],
    critical_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    per_run: list[dict[str, Any]] = []
    for run_id in sorted(run_ids):
        run_outcomes = [row for row in outcome_rows if row["run_id"] == run_id]
        run_pairs = [row for row in pair_rows if row["run_id"] == run_id]
        run_profiles: list[dict[str, Any]] = []
        for evaluated_profile_id in sorted(profiles):
            profile_rollouts = [
                row
                for row in rollout_rows
                if row["run_id"] == run_id
                and row["evaluated_profile_id"] == evaluated_profile_id
            ]
            profile_critical = [
                row
                for row in critical_rows
                if row["run_id"] == run_id
                and row["evaluated_profile_id"] == evaluated_profile_id
            ]
            def numeric_mean(
                field: str,
                rows: tuple[Mapping[str, Any], ...] = tuple(profile_rollouts),
            ) -> float | None:
                values = [
                    float(row[field]) for row in rows if row.get(field) is not None
                ]
                return mean(values) if values else None

            run_profiles.append(
                {
                    "evaluated_profile_id": evaluated_profile_id,
                    "rollout_count": len(profile_rollouts),
                    "mean_actual_max_gain": numeric_mean("actual_max_gain"),
                    "mean_actual_quality_regret": numeric_mean("actual_quality_regret"),
                    "mean_actual_entry_count": numeric_mean("actual_entry_count"),
                    "mean_geometry_pool_pair_overlap": numeric_mean(
                        "geometry_pool_pair_overlap_mean"
                    ),
                    "mean_geometry_selected_pair_overlap": numeric_mean(
                        "geometry_selected_pair_overlap_mean"
                    ),
                    "critical_event_count": sum(
                        row.get("event_found") is True for row in profile_critical
                    ),
                    "critical_complete_preserved_count": sum(
                        row.get("complete_generation_chain_preserved") is True
                        for row in profile_critical
                    ),
                }
            )
        final_running = (
            sorted(run_outcomes, key=lambda row: int(row["rollout_id"]))[-1].get(
                "running_best_raw_score"
            )
            if run_outcomes
            else None
        )
        eligible_pairs = [row for row in run_pairs if row.get("eligible_outcome_pair") is True]
        per_run.append(
            {
                "run_id": run_id,
                "outcome_rollout_count": len(run_outcomes),
                "final_running_best_raw_score": final_running,
                "pair_count": len(run_pairs),
                "eligible_outcome_pair_count": len(eligible_pairs),
                "mean_geometry_pair_overlap": (
                    mean(float(row["geometry_pair_overlap"]) for row in run_pairs)
                    if run_pairs
                    else None
                ),
                "profiles": run_profiles,
            }
        )
    profile_metric_fields = (
        "mean_actual_max_gain",
        "mean_actual_quality_regret",
        "mean_actual_entry_count",
        "mean_geometry_pool_pair_overlap",
        "mean_geometry_selected_pair_overlap",
    )
    cohort_by_profile: list[dict[str, Any]] = []
    for evaluated_profile_id in sorted(profiles):
        run_profile_rows = [
            profile_row
            for run_row in per_run
            for profile_row in run_row["profiles"]
            if profile_row["evaluated_profile_id"] == evaluated_profile_id
        ]
        aggregated: dict[str, Any] = {
            "evaluated_profile_id": evaluated_profile_id,
            "run_count": len(run_profile_rows),
        }
        for field in profile_metric_fields:
            values = [float(row[field]) for row in run_profile_rows if row[field] is not None]
            aggregated[field] = mean(values) if values else None
        aggregated["mean_critical_event_count"] = mean(
            float(row["critical_event_count"]) for row in run_profile_rows
        )
        aggregated["mean_critical_complete_preserved_count"] = mean(
            float(row["critical_complete_preserved_count"]) for row in run_profile_rows
        )
        cohort_by_profile.append(aggregated)
    return {
        "aggregation_order": "per_run_then_equal_weight_across_runs",
        "per_run": per_run,
        "cohort": {
            "run_count": len(per_run),
            "mean_final_running_best_raw_score": (
                mean(
                    float(row["final_running_best_raw_score"])
                    for row in per_run
                    if row["final_running_best_raw_score"] is not None
                )
                if any(row["final_running_best_raw_score"] is not None for row in per_run)
                else None
            ),
            "mean_eligible_outcome_pair_fraction": (
                mean(
                    row["eligible_outcome_pair_count"] / row["pair_count"]
                    for row in per_run
                    if row["pair_count"]
                )
                if any(row["pair_count"] for row in per_run)
                else None
            ),
            "by_profile": cohort_by_profile,
        },
    }


_OFFLINE_ELIGIBILITY_SCOPES = (
    "core_selector_audit",
    "observed_outcome_statistics",
    "runtime_dynamics",
    "full_state_ledger",
)


def _eligibility_result(
    status: str,
    reasons: Sequence[str],
) -> dict[str, Any]:
    if status not in {"eligible", "ineligible", "not_available"}:
        raise CanonicalSelectorError(f"invalid offline eligibility status: {status}")
    normalized = sorted(set(reasons))
    if (status == "eligible") is bool(normalized):
        raise CanonicalSelectorError(
            "eligible scope must have no reasons and unavailable/ineligible scope "
            "must explain itself"
        )
    return {
        "status": status,
        "eligible": status == "eligible",
        "reasons": normalized,
    }


def _offline_rollout_eligibility(
    *,
    parity_status: Any,
    selected_parent_count: int,
    realized_parent_count: int,
    child_attempt_count: int,
    child_disposition_scope: str,
    incomplete_parent_bundle_count: int,
    missing_parent_bundle_count: int,
    mismatched_parent_bundle_count: int,
    sampler_event_scope: str,
    state_ledger_scope: str,
) -> dict[str, dict[str, Any]]:
    """Classify evidence per offline analysis scope with explicit reasons."""

    if sampler_event_scope not in ONLINE_SAMPLER_EVENT_SCOPES:
        raise CanonicalSelectorError(
            f"invalid sampler-event evidence scope: {sampler_event_scope!r}"
        )

    core_reasons: list[str] = []
    if parity_status != "passed":
        core_reasons.append("quality_or_selection_parity_not_passed")
    if realized_parent_count != selected_parent_count:
        core_reasons.append("selection_batch_not_fully_realized")
    core = _eligibility_result(
        "ineligible" if core_reasons else "eligible",
        core_reasons,
    )

    outcome_reasons = list(core_reasons)
    outcome_unavailable = False
    if child_attempt_count == 0:
        outcome_reasons.append("child_attempt_evidence_not_available")
        outcome_unavailable = True
    if child_disposition_scope != "full_attempt_ledger":
        outcome_reasons.append("child_disposition_evidence_not_available")
        outcome_unavailable = True
    if incomplete_parent_bundle_count:
        outcome_reasons.append("parent_bundle_incomplete")
    if missing_parent_bundle_count:
        outcome_reasons.append("parent_bundle_missing")
    if mismatched_parent_bundle_count:
        outcome_reasons.append("parent_bundle_identity_mismatch")
    parent_bundle_invalid = bool(
        incomplete_parent_bundle_count
        or missing_parent_bundle_count
        or mismatched_parent_bundle_count
    )
    outcome_status = (
        "ineligible"
        if core_reasons or parent_bundle_invalid
        else "not_available"
        if outcome_unavailable
        else "eligible"
    )

    runtime_reasons = list(core_reasons)
    if sampler_event_scope != "full_attempt_ledger":
        runtime_reasons.append("sampler_event_evidence_not_available")
    runtime_status = (
        "ineligible"
        if core_reasons
        else "not_available"
        if sampler_event_scope != "full_attempt_ledger"
        else "eligible"
    )

    state_reasons = list(core_reasons)
    if state_ledger_scope != "full_attempt_ledger":
        state_reasons.append("full_attempt_state_ledger_not_available")
    state_status = (
        "ineligible"
        if core_reasons
        else "not_available"
        if state_ledger_scope != "full_attempt_ledger"
        else "eligible"
    )
    return {
        "core_selector_audit": core,
        "observed_outcome_statistics": _eligibility_result(
            outcome_status,
            outcome_reasons,
        ),
        "runtime_dynamics": _eligibility_result(
            runtime_status,
            runtime_reasons,
        ),
        "full_state_ledger": _eligibility_result(
            state_status,
            state_reasons,
        ),
    }


def _sampler_event_scope(attempt: CanonicalObservedAttempt) -> str:
    """Read the adapter-attested event capability, never a raw filename."""

    scope = attempt.runtime.sampler_event_scope
    if scope not in ONLINE_SAMPLER_EVENT_SCOPES:
        raise CanonicalSelectorError(
            f"{attempt.path}: invalid canonical sampler-event scope {scope!r}"
        )
    return scope


def _finite_distribution(values: Sequence[float], *, row_count: int) -> dict[str, Any]:
    """Summarize one child measure and make unavailable values explicit."""

    return {
        "row_count": row_count,
        "finite_count": len(values),
        "null_or_non_finite_count": row_count - len(values),
        "mean": mean(values) if values else None,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }


def _canonical_child_outcome_summary(
    children: Sequence[Mapping[str, Any]],
    *,
    context: str,
) -> dict[str, Any]:
    """Project the legacy child-reward summary from canonical child facts.

    The legacy summary selected its best child by finite sampler reward and
    then read every identity and measure from that same child.  Raw-score best
    is a different statistic and must never be used to populate this record.
    Ties retain source-row order, matching ``max(..., key=reward)`` in the
    legacy oracle.
    """

    reward_rows: list[tuple[int, Mapping[str, Any], float]] = []
    rewards: list[float] = []
    raw_scores: list[float] = []
    for index, child in enumerate(children):
        reward = _strict_finite(
            child.get("sampler_reward"),
            field=f"{context}.sampler_reward",
            nullable=True,
        )
        if child.get("sampler_reward_is_finite") is not (reward is not None):
            raise CanonicalSelectorError(
                f"{context}: sampler reward finite flag mismatch"
            )
        raw_score = _strict_finite(
            child.get("raw_score"),
            field=f"{context}.raw_score",
            nullable=True,
        )
        if child.get("raw_score_is_finite") is not (raw_score is not None):
            raise CanonicalSelectorError(f"{context}: raw-score finite flag mismatch")
        if reward is not None:
            rewards.append(reward)
            reward_rows.append((index, child, reward))
        if raw_score is not None:
            raw_scores.append(raw_score)

    winner = max(reward_rows, key=lambda item: item[2]) if reward_rows else None
    winning_child = winner[1] if winner is not None else None
    winning_raw_score = (
        _strict_finite(
            winning_child.get("raw_score"),
            field=f"{context}.winning_child.raw_score",
            nullable=True,
        )
        if winning_child is not None
        else None
    )
    return {
        "formula_id": "legacy_child_reward_summary_from_canonical_facts_v1",
        "child_row_count": len(children),
        "entered_train_batch_count": sum(
            child.get("entered_train_batch") is True for child in children
        ),
        "entered_parent_buffer_immediate_count": sum(
            child.get("entered_parent_buffer_immediate") is True
            for child in children
        ),
        "sampler_reward_distribution": _finite_distribution(
            rewards,
            row_count=len(children),
        ),
        "raw_score_distribution": _finite_distribution(
            raw_scores,
            row_count=len(children),
        ),
        "best_by_sampler_reward": {
            "sampler_reward": winner[2] if winner is not None else None,
            "raw_score": winning_raw_score,
            "child_attempt_id": (
                winning_child.get("child_attempt_id")
                if winning_child is not None
                else None
            ),
            "child_state_id": (
                winning_child.get("child_state_id")
                if winning_child is not None
                else None
            ),
            "parent_selection_id": (
                winning_child.get("parent_selection_id")
                if winning_child is not None
                else None
            ),
            "parent_state_id": (
                winning_child.get("parent_state_id")
                if winning_child is not None
                else None
            ),
            "source_child_row_index": winner[0] if winner is not None else None,
        },
    }


def _run_child_outcome_summary(
    rollout_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate legacy-equivalent child outcomes without breaking identity."""

    eligible: list[tuple[int, Mapping[str, Any], Mapping[str, Any], float]] = []
    step_bests: list[float] = []
    for index, row in enumerate(rollout_rows):
        child_summary = row["child_outcome"]
        best = child_summary["best_by_sampler_reward"]
        reward = best.get("sampler_reward")
        if reward is None:
            continue
        finite_reward = _strict_finite(
            reward,
            field="child_outcome.best_by_sampler_reward.sampler_reward",
        )
        assert finite_reward is not None
        step_bests.append(finite_reward)
        eligible.append((index, row, best, finite_reward))
    winner = max(eligible, key=lambda item: item[3]) if eligible else None
    if winner is None:
        global_best = {
            key: None
            for key in (
                "rollout_id",
                "attempt_uuid",
                "selection_batch_id",
                "sampler_reward",
                "raw_score",
                "child_attempt_id",
                "child_state_id",
                "parent_selection_id",
                "parent_state_id",
                "source_child_row_index",
            )
        }
    else:
        _index, row, best, _reward = winner
        global_best = {
            "rollout_id": row.get("rollout_id"),
            "attempt_uuid": row.get("attempt_uuid"),
            "selection_batch_id": row.get("selection_batch_id"),
            **{
                key: best.get(key)
                for key in (
                    "sampler_reward",
                    "raw_score",
                    "child_attempt_id",
                    "child_state_id",
                    "parent_selection_id",
                    "parent_state_id",
                    "source_child_row_index",
                )
            },
        }
    return {
        "formula_id": "legacy_run_child_reward_summary_from_rollouts_v1",
        "rollout_with_finite_best_reward_count": len(step_bests),
        "mean_step_best_sampler_reward": mean(step_bests) if step_bests else None,
        "global_best_by_sampler_reward": global_best,
    }


def _online_rollout_summary_row(
    *,
    attempt: CanonicalObservedAttempt,
    source_profile_id: str,
    attempt_fact_scope: str,
    state_ledger_scope: str,
    child_disposition_scope: str,
    sampler_event_scope: str,
    parity_row: Mapping[str, Any],
    rollout_row: Mapping[str, Any],
    outcome_row: Mapping[str, Any],
    tree_rollout_row: Mapping[str, Any],
    parent_bundles: Sequence[Mapping[str, Any]],
    selected_genealogy_pairs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build one compact, formula-attributed online rollout summary.

    This deliberately excludes the legacy raw-PUCT proxy rank, lineage-block
    counters, and all initial-identity coverage summaries.  Those values are
    method-specific historical attestations, not canonical DFT semantics.
    """

    run_id = str(attempt.manifest["run_id"])
    rollout_id = int(attempt.manifest["rollout_id"])
    attempt_uuid = str(attempt.manifest["attempt_uuid"])
    source_contract = attempt.canonical.source.contract
    batch_id, selected_state_ids = _selector_actual(attempt)
    candidate_rows = list(attempt.candidates)
    selected_candidates = [
        row for row in candidate_rows if row.get("selected_slot") is not None
    ]
    selected_ranks = [
        _exact_int(row.get("source_rank"), field="source_rank", minimum=1)
        for row in selected_candidates
    ]
    realized_count = sum(
        row.get("selection_status") == "realized" for row in attempt.selectors
    )
    child_rows = list(attempt.runtime.child_attempts)
    event_rows = list(attempt.runtime.sampler_events)
    generation_rows = list(attempt.runtime.generation_edges)
    incomplete_bundle_count = sum(
        row.get("bundle_complete") is not True for row in parent_bundles
    )
    expected_bundle_keys = {
        (
            _nonempty(row.get("parent_selection_id"), field="parent_selection_id"),
            _exact_int(row.get("selector_slot"), field="selector_slot", minimum=0),
        )
        for row in attempt.selectors
    }
    observed_bundle_keys = [
        (
            _nonempty(row.get("parent_selection_id"), field="parent_selection_id"),
            _exact_int(row.get("selector_slot"), field="selector_slot", minimum=0),
        )
        for row in parent_bundles
    ]
    observed_bundle_key_set = set(observed_bundle_keys)
    missing_bundle_count = len(expected_bundle_keys - observed_bundle_key_set)
    mismatched_bundle_count = (
        len(observed_bundle_keys) - len(observed_bundle_key_set)
        + len(observed_bundle_key_set - expected_bundle_keys)
    )
    actual_pairs = [
        row
        for row in selected_genealogy_pairs
        if row.get("evidence_kind") == "online_evaluated_genealogy"
        and row.get("evaluated_profile_id") == source_profile_id
    ]
    lca_depths = [
        float(row["genealogy_lca_depth"])
        for row in actual_pairs
        if row.get("genealogy_lca_depth") is not None
    ]
    distances = [
        float(row["genealogy_distance"])
        for row in actual_pairs
        if row.get("genealogy_distance") is not None
    ]
    relation_counts: dict[str, int] = defaultdict(int)
    for row in actual_pairs:
        relation_counts[str(row.get("genealogy_relation"))] += 1
    event_reason_counts: dict[str, int] = defaultdict(int)
    for row in event_rows:
        event_reason_counts[str(row.get("event_reason"))] += 1

    eligibility = _offline_rollout_eligibility(
        parity_status=parity_row.get("status"),
        selected_parent_count=len(selected_state_ids),
        realized_parent_count=realized_count,
        child_attempt_count=len(child_rows),
        child_disposition_scope=child_disposition_scope,
        incomplete_parent_bundle_count=incomplete_bundle_count,
        missing_parent_bundle_count=missing_bundle_count,
        mismatched_parent_bundle_count=mismatched_bundle_count,
        sampler_event_scope=sampler_event_scope,
        state_ledger_scope=state_ledger_scope,
    )
    quality_branch_counts: dict[str, int] = defaultdict(int)
    selected_quality_branch_counts: dict[str, int] = defaultdict(int)
    for row in candidate_rows:
        quality_branch_counts[str(row.get("quality_branch"))] += 1
    for row in selected_candidates:
        selected_quality_branch_counts[str(row.get("quality_branch"))] += 1

    puct_update_reasons = {
        "valued_child_stats_update",
        "failed_rollout_recorded",
    }
    retention_reasons = {
        "inserted",
        "duplicate_reject",
        "task_filter_reject",
        "topk_per_parent_flush",
        "global_buffer_trim",
    }
    outcome_eligibility = eligibility["observed_outcome_statistics"]
    child_outcome = _canonical_child_outcome_summary(
        child_rows,
        context=f"{attempt.path}: canonical child outcome summary",
    )
    return {
        **_common_row(
            dataset_scope=ONLINE_DATASET_SCOPE,
            evidence_kind="online_rollout_summary",
            run_id=run_id,
            source_profile_id=source_profile_id,
            evaluated_profile_id=source_profile_id,
        ),
        "rollout_id": rollout_id,
        "attempt_uuid": attempt_uuid,
        "selection_batch_id": batch_id,
        "source": {
            "raw_schema_version": source_contract.raw_schema_version,
            "selector_schema_version": source_contract.selector_schema_version,
            "allocation_type": source_contract.allocation_type,
            "quality_formula_id": attempt.manifest.get("quality_formula_id"),
            "attempt_fact_scope": attempt_fact_scope,
            "state_ledger_scope": state_ledger_scope,
            "child_disposition_scope": child_disposition_scope,
            "sampler_event_scope": sampler_event_scope,
        },
        "counts": {
            "candidate_source_count": len(candidate_rows),
            "candidate_pool_count": sum(
                row.get("in_candidate_pool") is True for row in candidate_rows
            ),
            "selected_parent_count": len(selected_state_ids),
            "realized_parent_count": realized_count,
            "child_attempt_count": len(child_rows),
            "sampler_event_count": len(event_rows),
            "generation_edge_count": len(generation_rows),
            "parent_bundle_count": len(parent_bundles),
            "expected_parent_bundle_count": len(expected_bundle_keys),
            "complete_parent_bundle_count": len(parent_bundles)
            - incomplete_bundle_count,
            "incomplete_parent_bundle_count": incomplete_bundle_count,
            "missing_parent_bundle_count": missing_bundle_count,
            "mismatched_parent_bundle_count": mismatched_bundle_count,
        },
        "parity": {
            "status": parity_row.get("status"),
            "formula_match_count": parity_row.get("formula_match_count"),
            "source_rank_match_count": parity_row.get("source_rank_match_count"),
            "pool_membership_match_count": parity_row.get(
                "pool_membership_match_count"
            ),
            "selected_order_match": parity_row.get("selected_order_match"),
            "trace_key_match": parity_row.get("trace_key_match"),
            "trace_value_match": parity_row.get("trace_value_match"),
        },
        "quality": {
            "formula_id": attempt.manifest.get("quality_formula_id"),
            "candidate_branch_counts": dict(sorted(quality_branch_counts.items())),
            "selected_branch_counts": dict(
                sorted(selected_quality_branch_counts.items())
            ),
            "selected_canonical_source_rank_mean": (
                mean(selected_ranks) if selected_ranks else None
            ),
            "selected_canonical_source_rank_min": (
                min(selected_ranks) if selected_ranks else None
            ),
            "selected_canonical_source_rank_max": (
                max(selected_ranks) if selected_ranks else None
            ),
        },
        "tree": {
            key: tree_rollout_row.get(key)
            for key in (
                "archive_node_count",
                "archive_edge_count",
                "genealogy_node_count",
                "genealogy_edge_count",
                "new_node_count",
                "reentered_node_count",
                "cumulative_node_count",
                "leaf_count",
                "internal_node_count",
                "mean_historical_depth",
                "max_historical_depth",
                "mean_branching_factor",
                "max_branching_factor",
                "virtual_root_bootstrap_edges_excluded",
            )
        },
        "selected_genealogy": {
            "pair_count": len(actual_pairs),
            "relation_counts": dict(sorted(relation_counts.items())),
            "mean_lca_depth": mean(lca_depths) if lca_depths else None,
            "mean_tree_distance": mean(distances) if distances else None,
        },
        "observed_outcome": {
            "raw_score_direction": outcome_row.get("raw_score_direction"),
            "finite_child_count": outcome_row.get("observed_finite_child_count"),
            "step_best_raw_score": outcome_row.get("observed_best_raw_score"),
            "running_best_raw_score": outcome_row.get("running_best_raw_score"),
            "step_sampler_reward_max": outcome_row.get(
                "observed_sampler_reward_max"
            ),
            "running_sampler_reward_max": outcome_row.get(
                "running_sampler_reward_max"
            ),
            "winning_child_attempt_id": outcome_row.get(
                "winning_child_attempt_id"
            ),
        },
        "child_outcome": child_outcome,
        "runtime": {
            "event_reason_counts": dict(sorted(event_reason_counts.items())),
            "retention_event_count": sum(
                event_reason_counts.get(reason, 0) for reason in retention_reasons
            ),
            "puct_update_event_count": sum(
                event_reason_counts.get(reason, 0) for reason in puct_update_reasons
            ),
            "stats_update_formula_id": attempt.manifest.get(
                "puct_stats_update_semantics"
            ),
            "stats_update_formula_source": "execution_attestation",
            "stats_update_formula_is_canonical_selector_formula": False,
        },
        "offline_statistics_eligible": outcome_eligibility["eligible"],
        "offline_statistics_reasons": outcome_eligibility["reasons"],
        "offline_eligibility": eligibility,
    }


def _online_run_summary_row(
    *,
    run_id: str,
    label: str,
    source_profile_id: str,
    rollout_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate online summaries within one run, never across candidates."""

    rows = sorted(rollout_rows, key=lambda row: int(row["rollout_id"]))
    if not rows:
        raise CanonicalSelectorError(f"run {run_id} has no rollout summaries")
    if {row.get("run_id") for row in rows} != {run_id}:
        raise CanonicalSelectorError("run summary received rows from another run")
    if {row.get("source_profile_id") for row in rows} != {source_profile_id}:
        raise CanonicalSelectorError("run summary profile grid mismatch")

    def numeric_mean(path: tuple[str, str]) -> float | None:
        values = [
            float(row[path[0]][path[1]])
            for row in rows
            if row[path[0]].get(path[1]) is not None
        ]
        return mean(values) if values else None

    count_keys = tuple(rows[0]["counts"])
    if any(tuple(row["counts"]) != count_keys for row in rows):
        raise CanonicalSelectorError("rollout summary count schema changed within run")
    event_reason_counts: dict[str, int] = defaultdict(int)
    for row in rows:
        for reason, count in row["runtime"]["event_reason_counts"].items():
            event_reason_counts[str(reason)] += int(count)
    eligibility: dict[str, Any] = {}
    for scope in _OFFLINE_ELIGIBILITY_SCOPES:
        scope_rows = [row["offline_eligibility"][scope] for row in rows]
        reason_counts: dict[str, int] = defaultdict(int)
        status_counts = {
            status: sum(row["status"] == status for row in scope_rows)
            for status in ("eligible", "not_available", "ineligible")
        }
        for scope_row in scope_rows:
            for reason in scope_row["reasons"]:
                reason_counts[str(reason)] += 1
        status = (
            "ineligible"
            if status_counts["ineligible"]
            else "not_available"
            if status_counts["not_available"]
            else "eligible"
        )
        eligibility[scope] = {
            "status": status,
            "eligible": status == "eligible",
            "eligible_rollout_count": status_counts["eligible"],
            "not_available_rollout_count": status_counts["not_available"],
            "ineligible_rollout_count": status_counts["ineligible"],
            "reason_counts": dict(sorted(reason_counts.items())),
        }
    source_rows = [row["source"] for row in rows]
    stable_source = {
        key: sorted({row.get(key) for row in source_rows}, key=lambda value: str(value))
        for key in (
            "raw_schema_version",
            "selector_schema_version",
            "allocation_type",
            "quality_formula_id",
            "attempt_fact_scope",
            "state_ledger_scope",
            "child_disposition_scope",
            "sampler_event_scope",
        )
    }
    outcome_eligibility = eligibility["observed_outcome_statistics"]
    return {
        **_common_row(
            dataset_scope=ONLINE_DATASET_SCOPE,
            evidence_kind="online_run_summary",
            run_id=run_id,
            source_profile_id=source_profile_id,
            evaluated_profile_id=source_profile_id,
        ),
        "label": label,
        "aggregation_order": "within_run_by_rollout",
        "rollout_id_min": int(rows[0]["rollout_id"]),
        "rollout_id_max": int(rows[-1]["rollout_id"]),
        "rollout_count": len(rows),
        "source": stable_source,
        "counts": {
            key: sum(int(row["counts"][key]) for row in rows) for key in count_keys
        },
        "parity": {
            "passed_rollout_count": sum(
                row["parity"]["status"] == "passed" for row in rows
            ),
            "failed_rollout_count": sum(
                row["parity"]["status"] != "passed" for row in rows
            ),
        },
        "quality": {
            "formula_ids": stable_source["quality_formula_id"],
            "mean_selected_canonical_source_rank_per_rollout": numeric_mean(
                ("quality", "selected_canonical_source_rank_mean")
            ),
        },
        "tree": {
            "mean_archive_node_count_per_rollout": numeric_mean(
                ("tree", "archive_node_count")
            ),
            "mean_historical_depth_per_rollout": numeric_mean(
                ("tree", "mean_historical_depth")
            ),
            "max_historical_depth": max(
                int(row["tree"]["max_historical_depth"]) for row in rows
            ),
        },
        "selected_genealogy": {
            "pair_count": sum(
                int(row["selected_genealogy"]["pair_count"]) for row in rows
            ),
            "mean_lca_depth_per_rollout": numeric_mean(
                ("selected_genealogy", "mean_lca_depth")
            ),
            "mean_tree_distance_per_rollout": numeric_mean(
                ("selected_genealogy", "mean_tree_distance")
            ),
        },
        "observed_outcome": {
            "raw_score_direction": rows[-1]["observed_outcome"][
                "raw_score_direction"
            ],
            "final_running_best_raw_score": rows[-1]["observed_outcome"][
                "running_best_raw_score"
            ],
            "final_running_sampler_reward_max": rows[-1]["observed_outcome"][
                "running_sampler_reward_max"
            ],
        },
        "child_outcome": _run_child_outcome_summary(rows),
        "runtime": {
            "event_reason_counts": dict(sorted(event_reason_counts.items())),
            "retention_event_count": sum(
                int(row["runtime"]["retention_event_count"]) for row in rows
            ),
            "puct_update_event_count": sum(
                int(row["runtime"]["puct_update_event_count"]) for row in rows
            ),
            "stats_update_formula_ids": sorted(
                {
                    row["runtime"]["stats_update_formula_id"]
                    for row in rows
                    if row["runtime"]["stats_update_formula_id"] is not None
                }
            ),
            "stats_update_formula_source": "execution_attestation",
            "stats_update_formula_is_canonical_selector_formula": False,
        },
        "offline_statistics_eligible": outcome_eligibility["eligible"],
        "offline_statistics_reasons": sorted(
            outcome_eligibility["reason_counts"]
        ),
        "offline_eligibility": eligibility,
    }


def _selector_actual(attempt: CanonicalObservedAttempt) -> tuple[str, tuple[str, ...]]:
    rows = sorted(
        attempt.selectors,
        key=lambda row: _exact_int(row.get("selector_slot"), field="selector_slot"),
    )
    if [row.get("selector_slot") for row in rows] != list(range(len(rows))):
        raise CanonicalSelectorError(f"{attempt.path}: selector slots are not contiguous")
    batch_ids = {row.get("selection_batch_id") for row in rows}
    if len(batch_ids) != 1:
        raise CanonicalSelectorError(f"{attempt.path}: selector batch id mismatch")
    batch_id = _nonempty(next(iter(batch_ids)), field="selection_batch_id")
    selected = tuple(
        _nonempty(row.get("selected_state_id"), field="selected_state_id") for row in rows
    )
    if len(set(selected)) != len(selected):
        raise CanonicalSelectorError(f"{attempt.path}: duplicate selected state")
    return batch_id, selected


def _initial_state_ids(attempt: CanonicalObservedAttempt) -> tuple[str, ...]:
    result = sorted(
        _nonempty(row.get("candidate_state_id"), field="initial candidate state")
        for row in attempt.candidates
        if row.get("is_initial_state") is True
    )
    if not result:
        raise CanonicalSelectorError(f"{attempt.path}: no initial state candidates")
    return tuple(result)


def _historical_path(row: Mapping[str, Any], *, context: str) -> tuple[str, ...]:
    value = row.get("historical_lineage_path")
    if not isinstance(value, list) or not value or any(
        not isinstance(item, str) or not item for item in value
    ):
        raise CanonicalSelectorError(f"{context}: invalid historical lineage")
    path = tuple(value)
    state_id = _nonempty(row.get("candidate_state_id"), field=f"{context}.state_id")
    if path[-1] != state_id or len(path) != len(set(path)) or PROBLEM_ROOT_ID in path:
        raise CanonicalSelectorError(f"{context}: malformed historical lineage")
    depth_value = row.get("historical_depth")
    depth = _exact_int(depth_value, field=f"{context}.historical_depth")
    if depth != len(path) - 1:
        raise CanonicalSelectorError(f"{context}: historical depth mismatch")
    archived_root = row.get("root_state_id")
    if archived_root is not None and archived_root != path[0]:
        raise CanonicalSelectorError(f"{context}: historical root mismatch")
    return path


def _retained_path(row: Mapping[str, Any], historical: tuple[str, ...]) -> tuple[str, ...]:
    raw = row.get("retained_lineage_path")
    if raw is None:
        return historical
    if not isinstance(raw, list) or not raw or any(
        not isinstance(item, str) or not item for item in raw
    ):
        raise CanonicalSelectorError("invalid retained lineage")
    path = tuple(raw)
    if path[-1] != historical[-1] or len(path) != len(set(path)) or PROBLEM_ROOT_ID in path:
        raise CanonicalSelectorError("malformed retained lineage")
    archived_depth = row.get("retained_depth")
    if archived_depth is not None and _exact_int(
        archived_depth, field="retained_depth"
    ) != len(path) - 1:
        raise CanonicalSelectorError("retained depth mismatch")
    if len(path) > len(historical) or historical[-len(path) :] != path:
        raise CanonicalSelectorError("retained lineage is not a historical suffix")
    truncated = row.get("lineage_truncated_by_retention")
    if not isinstance(truncated, bool) or truncated is not (path != historical):
        raise CanonicalSelectorError("retained lineage truncation marker mismatch")
    return path


def _canonical_genealogy(path: Sequence[str]) -> tuple[str, ...]:
    """Derive the analysis genealogy; it is never persisted as source evidence."""

    return (PROBLEM_ROOT_ID, *path)


def _genealogy_pair(
    left_path: Sequence[str], right_path: Sequence[str]
) -> tuple[str, int, int, str]:
    try:
        pair = genealogy_pair(left_path, right_path)
    except GenealogyError as exc:
        raise CanonicalSelectorError(str(exc)) from exc
    return (
        str(pair["genealogy_lca_state_id"]),
        int(pair["genealogy_lca_depth"]),
        int(pair["genealogy_distance"]),
        str(pair["genealogy_relation"]),
    )


def _tree_tables_for_attempt(
    *,
    attempt: CanonicalObservedAttempt,
    source_profile_id: str,
    selected_by_profile: Mapping[str, Sequence[str]],
    prior_state_ids: set[str],
    cumulative_state_ids: set[str],
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    try:
        evidence = attempt.canonical
        assert_online_adapter(evidence)
    except EvidenceAdapterError as exc:
        raise CanonicalSelectorError(str(exc)) from exc
    identity = evidence.source.identity
    run_id = identity.run_id
    rollout_id = identity.rollout_id
    attempt_uuid = identity.attempt_uuid
    batch_id = identity.selection_batch_id
    source_selected = evidence.actual.selected_state_ids
    candidates = {row.state_id: row for row in evidence.source.candidates}
    actual_by_id = {row.state_id: row for row in evidence.actual.candidates}
    selection_by_state = {
        row.selected_state_id: row for row in evidence.actual.parent_selections
    }
    paths = {
        state_id: row.historical_lineage_path
        for state_id, row in candidates.items()
    }
    initial_ids = {
        row.state_id for row in evidence.source.candidates if row.is_initial_state
    }
    observed_roots = {path[0] for path in paths.values()}
    if observed_roots != initial_ids:
        raise CanonicalSelectorError(
            f"{attempt.path}: initial states do not equal historical lineage roots"
        )
    for root in initial_ids:
        if paths.get(root) != (root,):
            raise CanonicalSelectorError(f"{attempt.path}: initial node is not depth zero")
    archive_order = sorted(
        candidates,
        key=lambda state_id: (
            candidates[state_id].archive_index,
            state_id,
        ),
    )
    archive_position_by_state = {
        state_id: (
            ordinal,
            ordinal / (len(archive_order) - 1) if len(archive_order) > 1 else 0.0,
        )
        for ordinal, state_id in enumerate(archive_order)
    }
    normalized_tree_candidates: list[dict[str, Any]] = []
    for state_id, row in candidates.items():
        historical = row.historical_lineage_path
        retained = row.retained_lineage_path
        normalized_tree_candidates.append(
            {
                "candidate_state_id": state_id,
                "historical_lineage_path": list(historical),
                "retained_lineage_path": list(retained),
                "historical_depth": len(historical) - 1,
                "retained_depth": len(retained) - 1,
                "lineage_path_source": row.lineage_path_source
                or "historical_snapshot",
                "lineage_truncated_by_retention": row.lineage_truncated_by_retention,
                "is_initial_state": row.is_initial_state,
            }
        )
    try:
        tree_snapshot = build_tree_snapshot(normalized_tree_candidates)
    except GenealogyError as exc:
        raise CanonicalSelectorError(f"{attempt.path}: {exc}") from exc
    snapshot_metrics_by_id = {
        str(row["candidate_state_id"]): row
        for row in tree_snapshot.candidate_metrics
    }
    child_ids: dict[str, set[str]] = defaultdict(set)
    archive_child_ids: dict[str, set[str]] = defaultdict(set)
    edges: set[tuple[str, str]] = set()
    genealogy_nodes: set[str] = set()
    for path in paths.values():
        genealogy_nodes.update(path)
        for parent, child in zip(path, path[1:], strict=False):
            edges.add((parent, child))
            child_ids[parent].add(child)
            if parent in candidates and child in candidates:
                archive_child_ids[parent].add(child)
    state_ids = set(candidates)
    # Newness is an all-time property. A state trimmed from one archive
    # snapshot and later retained again is a re-entry, not a second new node.
    new_nodes = state_ids - cumulative_state_ids
    reentered_nodes = (state_ids & cumulative_state_ids) - prior_state_ids
    cumulative_state_ids.update(state_ids)
    archive_edges = {
        (parent, child)
        for parent, child in edges
        if parent in state_ids and child in state_ids
    }
    base = _common_row(
        dataset_scope=ONLINE_DATASET_SCOPE,
        evidence_kind="online_source_tree",
        run_id=run_id,
        source_profile_id=source_profile_id,
        evaluated_profile_id=None,
    )
    tree_rollout = {
        **base,
        "rollout_id": rollout_id,
        "attempt_uuid": attempt_uuid,
        "selection_batch_id": batch_id,
        "archive_node_count": len(state_ids),
        "archive_edge_count": len(archive_edges),
        "genealogy_node_count": tree_snapshot.rollout_metrics["tree_node_count"],
        "genealogy_edge_count": tree_snapshot.rollout_metrics["tree_edge_count"],
        "lineage_only_node_count": tree_snapshot.rollout_metrics[
            "lineage_only_ancestor_count"
        ],
        "new_node_count": len(new_nodes),
        "reentered_node_count": len(reentered_nodes),
        "cumulative_node_count": len(cumulative_state_ids),
        "leaf_count": sum(not archive_child_ids[state_id] for state_id in state_ids),
        "internal_node_count": sum(bool(archive_child_ids[state_id]) for state_id in state_ids),
        "archive_snapshot_leaf_count": tree_snapshot.rollout_metrics[
            "archive_snapshot_leaf_count"
        ],
        "archive_snapshot_internal_node_count": tree_snapshot.rollout_metrics[
            "archive_snapshot_internal_count"
        ],
        "observed_genealogy_leaf_count": tree_snapshot.rollout_metrics[
            "genealogy_leaf_count"
        ],
        "observed_genealogy_internal_node_count": tree_snapshot.rollout_metrics[
            "genealogy_internal_count"
        ],
        "mean_historical_depth": mean(len(path) - 1 for path in paths.values()),
        "max_historical_depth": max(len(path) - 1 for path in paths.values()),
        # The virtual-root bootstrap edges are deliberately absent from this graph.
        "mean_branching_factor": tree_snapshot.rollout_metrics[
            "mean_branching_factor_excluding_bootstrap"
        ],
        "max_branching_factor": tree_snapshot.rollout_metrics[
            "max_branching_factor_excluding_bootstrap"
        ],
        "virtual_root_bootstrap_edges_excluded": True,
    }
    candidate_rows: list[dict[str, Any]] = []
    for state_id, row in candidates.items():
        actual = actual_by_id[state_id]
        historical = row.historical_lineage_path
        retained = row.retained_lineage_path
        snapshot_candidate = snapshot_metrics_by_id[state_id]
        archive_position_ordinal, archive_position_percentile = (
            archive_position_by_state[state_id]
        )
        candidate_rows.append(
            {
                **base,
                "rollout_id": rollout_id,
                "attempt_uuid": attempt_uuid,
                "selection_batch_id": batch_id,
                "candidate_state_id": state_id,
                "archive_index": row.archive_index,
                "archive_position_ordinal": archive_position_ordinal,
                "archive_position_percentile": archive_position_percentile,
                "archive_position_population_count": len(archive_order),
                "candidate_program_id": row.program_id,
                "parent_selection_id": (
                    selection_by_state[state_id].parent_selection_id
                    if state_id in selection_by_state
                    else None
                ),
                "rank_state_value": row.rank_state_value,
                "q_dft": actual.q,
                "parent_prior": actual.parent_prior,
                "quality_branch": actual.quality_branch,
                "exact_evidence_count": row.exact_evidence_count,
                "exact_tail_mean": row.exact_tail_mean,
                "frontier_prior_reason": actual.frontier_prior_reason,
                "q_tie_group_size": actual.q_tie_group_size,
                "canonical_source_rank": actual.source_rank,
                "canonical_pool_rank": actual.pool_rank,
                "in_candidate_pool": actual.in_candidate_pool is True,
                "selected_slot": actual.selected_slot,
                "historical_depth": len(historical) - 1,
                "historical_lineage_path": list(historical),
                "retained_depth": len(retained) - 1,
                "retained_lineage_path": list(retained),
                "lineage_path_source": row.lineage_path_source,
                "retention_truncated": row.lineage_truncated_by_retention,
                "is_initial_state": row.is_initial_state,
                "is_leaf": not archive_child_ids[state_id],
                "child_count": len(archive_child_ids[state_id]),
                "archive_snapshot_is_leaf": snapshot_candidate[
                    "archive_snapshot_is_leaf"
                ],
                "archive_snapshot_child_count": snapshot_candidate[
                    "archive_child_count"
                ],
                "observed_genealogy_is_leaf": snapshot_candidate[
                    "genealogy_is_leaf"
                ],
                "observed_genealogy_child_count": snapshot_candidate[
                    "genealogy_child_count"
                ],
                "is_new_archive_node": state_id in new_nodes,
                "is_reentered_archive_node": state_id in reentered_nodes,
            }
        )

    def pair_rows(ids: Sequence[str], profile_id: str | None, kind: str) -> list[dict[str, Any]]:
        output: list[dict[str, Any]] = []
        for left_index, left_id in enumerate(ids):
            for right_index in range(left_index + 1, len(ids)):
                right_id = ids[right_index]
                if left_id not in paths or right_id not in paths:
                    raise CanonicalSelectorError("selected state is absent from archive tree")
                try:
                    formula_projection = genealogy_pair_formula_projection(
                        paths[left_id], paths[right_id]
                    )
                except GenealogyError as exc:
                    raise CanonicalSelectorError(str(exc)) from exc
                lca_id = str(
                    formula_projection["canonical_genealogy_lca_state_id"]
                )
                lca_depth = int(
                    formula_projection["canonical_genealogy_lca_depth"]
                )
                distance = int(
                    formula_projection["canonical_genealogy_distance"]
                )
                relation = str(
                    formula_projection["canonical_genealogy_relation"]
                )
                output.append(
                    {
                        **_common_row(
                            dataset_scope=ONLINE_DATASET_SCOPE,
                            evidence_kind=kind,
                            run_id=run_id,
                            source_profile_id=source_profile_id,
                            evaluated_profile_id=profile_id,
                        ),
                        "rollout_id": rollout_id,
                        "attempt_uuid": attempt_uuid,
                        "selection_batch_id": batch_id,
                        "left_slot": left_index,
                        "right_slot": right_index,
                        "left_candidate_state_id": left_id,
                        "right_candidate_state_id": right_id,
                        "genealogy_lca_state_id": lca_id,
                        "genealogy_lca_depth": lca_depth,
                        "genealogy_distance": distance,
                        "genealogy_relation": relation,
                        "genealogy_pair_formula_id": formula_projection[
                            "canonical_pair_formula_id"
                        ],
                        "same_parent": (
                            len(paths[left_id]) > 1
                            and len(paths[right_id]) > 1
                            and paths[left_id][-2] == paths[right_id][-2]
                        ),
                        "sibling_pair": relation == "siblings",
                        "ancestor_descendant_pair": relation
                        in {"left_ancestor", "right_ancestor"},
                        # Keep the historical field as a compatibility alias,
                        # but make its exact canonical formula explicit.  The
                        # two legacy cousin formulas are independently named
                        # because neither is an alias for this relation.
                        "cousin_pair": formula_projection[
                            "canonical_relation_cousin_pair"
                        ],
                        "cousin_pair_formula_id": formula_projection[
                            "canonical_relation_cousin_formula_id"
                        ],
                        "canonical_relation_cousin_pair": formula_projection[
                            "canonical_relation_cousin_pair"
                        ],
                        "canonical_relation_cousin_formula_id": (
                            formula_projection[
                                "canonical_relation_cousin_formula_id"
                            ]
                        ),
                        "legacy_pair_table_cousin_pair": formula_projection[
                            "legacy_pair_table_cousin_pair"
                        ],
                        "legacy_pair_table_cousin_formula_id": (
                            formula_projection[
                                "legacy_pair_table_cousin_formula_id"
                            ]
                        ),
                        "legacy_strict_cousin_pair": formula_projection[
                            "legacy_strict_cousin_pair"
                        ],
                        "legacy_strict_cousin_formula_id": formula_projection[
                            "legacy_strict_cousin_formula_id"
                        ],
                        "cross_virtual_root_pair": relation
                        == "cross_virtual_root",
                    }
                )
        return output

    source_pairs = pair_rows(
        source_selected, None, "online_source_selected_genealogy"
    )
    selected_metrics: list[dict[str, Any]] = []
    selected_pairs: list[dict[str, Any]] = []
    for evaluated_profile_id, selected in selected_by_profile.items():
        for slot_index, state_id in enumerate(selected):
            if state_id not in candidates:
                raise CanonicalSelectorError("evaluated selection absent from source archive")
            row = candidates[state_id]
            archive_position_ordinal, archive_position_percentile = (
                archive_position_by_state[state_id]
            )
            selected_metrics.append(
                {
                    **_common_row(
                        dataset_scope=ONLINE_DATASET_SCOPE,
                        evidence_kind="online_selected_tree_position",
                        run_id=run_id,
                        source_profile_id=source_profile_id,
                        evaluated_profile_id=evaluated_profile_id,
                    ),
                    "rollout_id": rollout_id,
                    "attempt_uuid": attempt_uuid,
                    "selection_batch_id": batch_id,
                    "selector_slot": slot_index,
                    "candidate_state_id": state_id,
                    "archive_index": row.archive_index,
                    "archive_position_ordinal": archive_position_ordinal,
                    "archive_position_percentile": archive_position_percentile,
                    "archive_position_population_count": len(archive_order),
                    "canonical_source_rank": actual_by_id[state_id].source_rank,
                    "canonical_pool_rank": actual_by_id[state_id].pool_rank,
                    "historical_depth": len(paths[state_id]) - 1,
                    "is_leaf": not archive_child_ids[state_id],
                    "child_count": len(archive_child_ids[state_id]),
                    "archive_snapshot_is_leaf": not archive_child_ids[state_id],
                    "archive_snapshot_child_count": len(archive_child_ids[state_id]),
                    "observed_genealogy_is_leaf": not child_ids[state_id],
                    "observed_genealogy_child_count": len(child_ids[state_id]),
                }
            )
        selected_pairs.extend(
            pair_rows(selected, evaluated_profile_id, "online_evaluated_genealogy")
        )
        quality_top_ids = tuple(
            row.state_id
            for row in sorted(
                evidence.actual.candidates,
                key=lambda row: _exact_int(
                    row.source_rank, field="source_rank", minimum=1
                ),
            )[: len(selected)]
        )
        selected_pairs.extend(
            pair_rows(
                quality_top_ids,
                evaluated_profile_id,
                "online_quality_topk_genealogy_baseline",
            )
        )
    return tree_rollout, candidate_rows, source_pairs, selected_metrics, selected_pairs


def _actual_lambda(manifest: Mapping[str, Any]) -> tuple[float | None, float | None]:
    if manifest.get("allocation_type") not in {"max"}:
        return None, None
    value = _strict_finite(
        manifest.get("effective_lambda"), field="effective_lambda"
    )
    assert value is not None
    progress = manifest.get("lambda_progress")
    if progress is not None:
        progress = _strict_finite(progress, field="lambda_progress")
    return value, progress


def _online_fingerprint_source_contract(
    attempt: CanonicalObservedAttempt, *, total_rollouts: int
) -> dict[str, Any]:
    """Return rollout-invariant online execution semantics.

    Effective lambda and progress are per-rollout resolved
    observations.  They belong to the execution projection, not to this stable
    contract.  Policy identity is normalized through the production parser so
    semantically equivalent mappings have one fingerprint representation.
    """

    profile = _online_profile(attempt, total_rollouts=total_rollouts)
    normalized_policy = profile.get("normalized_lambda_policy")
    contract = attempt.canonical.source.contract
    manifest = attempt.manifest
    return {
        "adapter_id": contract.adapter_id,
        "source_schema_version": contract.raw_schema_version,
        "source_selector_schema_version": contract.selector_schema_version,
        "allocation_type": contract.allocation_type,
        "dft_formula_id": manifest.get("quality_formula_id"),
        "dft_resolved_k": contract.k,
        "dft_resolved_r_target": contract.r_target,
        "dft_candidate_pool_multiplier": contract.pool_multiplier,
        "dft_candidate_pool_policy": contract.candidate_pool_policy,
        "dft_frontier_prior_c": contract.frontier_prior_c,
        "allocation_topology_policy": manifest.get("allocation_topology_policy"),
        "problem_root_id": manifest.get("problem_root_id"),
        "family": manifest.get("family"),
        "task_profile": manifest.get("task_profile"),
        "model": manifest.get("model"),
        "baseline_semantics": manifest.get("baseline_semantics"),
        "raw_score_provenance": manifest.get("raw_score_provenance"),
        "failure_raw_score_semantics": manifest.get(
            "failure_raw_score_semantics"
        ),
        "normalized_lambda_policy": (
            dict(normalized_policy)
            if isinstance(normalized_policy, Mapping)
            else None
        ),
        "lambda_policy_horizon": (
            total_rollouts if normalized_policy is not None else None
        ),
        **(
            {"history_observation_policy": profile["history_observation_policy"]}
            if "history_observation_policy" in profile else {}
        ),
    }


def _online_lambda_execution_projection(
    attempts: Sequence[CanonicalObservedAttempt],
) -> list[dict[str, Any]]:
    """Project ordered archived lambda observations for fingerprint evidence."""

    projection: list[dict[str, Any]] = []
    for attempt in sorted(
        attempts,
        key=lambda item: _exact_int(
            item.manifest.get("rollout_id"), field="rollout_id"
        ),
    ):
        effective_lambda, progress = _actual_lambda(attempt.manifest)
        projection.append(
            {
                "rollout_id": _exact_int(
                    attempt.manifest.get("rollout_id"), field="rollout_id"
                ),
                "attempt_uuid": _nonempty(
                    attempt.manifest.get("attempt_uuid"),
                    field="attempt_uuid",
                ),
                "effective_lambda": effective_lambda,
                "lambda_progress": progress,
            }
        )
    return projection


def _online_run_fingerprint_payload(
    *,
    attempts: Sequence[CanonicalObservedAttempt],
    source_profile_id: str,
    total_rollouts: int,
) -> dict[str, Any]:
    """Build one canonical stable-contract plus observed-execution payload.

    The resulting SHA identity is a new canonical audit capability.  The
    historical DFT mechanism audit had no SHA fingerprint: its independently
    preservable semantics are a constant configuration projection and an
    ordered rollout/attempt identity guard.  Callers must not claim whole-row
    legacy parity for this richer payload.
    """

    if not attempts:
        raise CanonicalSelectorError("online fingerprint requires at least one attempt")
    ordered_attempts = sorted(
        attempts,
        key=lambda item: _exact_int(
            item.manifest.get("rollout_id"), field="rollout_id"
        ),
    )
    run_id = _nonempty(ordered_attempts[0].manifest.get("run_id"), field="run_id")
    source_contract = _online_fingerprint_source_contract(
        ordered_attempts[0], total_rollouts=total_rollouts
    )
    for attempt in ordered_attempts[1:]:
        if attempt.manifest.get("run_id") != run_id:
            raise CanonicalSelectorError(
                f"{attempt.path}: run fingerprint contains multiple run IDs"
            )
        current_contract = _online_fingerprint_source_contract(
            attempt, total_rollouts=total_rollouts
        )
        if current_contract != source_contract:
            raise CanonicalSelectorError(
                f"{attempt.path}: run fingerprint contract changes across rollouts"
            )
    lambda_projection_rows = _online_lambda_execution_projection(ordered_attempts)
    lambda_projection = {
        "schema_version": "online_lambda_execution_projection_v1",
        "ordered_rows": lambda_projection_rows,
        "evidence_sha256": "sha256:"
        + __import__("hashlib").sha256(
            canonical_json_bytes(lambda_projection_rows)
        ).hexdigest(),
    }
    return {
        "run_id": run_id,
        "source_profile_id": source_profile_id,
        "total_rollouts": total_rollouts,
        "source_contract": source_contract,
        "lambda_execution_projection": lambda_projection,
        "attempt_uuids": [
            attempt.manifest["attempt_uuid"] for attempt in ordered_attempts
        ],
        "candidate_counts": [len(attempt.candidates) for attempt in ordered_attempts],
        "child_counts": [len(attempt.children) for attempt in ordered_attempts],
    }


def _online_attempt_rows(
    *,
    attempt: CanonicalObservedAttempt,
    profile: Mapping[str, Any],
    source_profile_id: str,
    history: Sequence[BundleEvidence],
    total_rollouts: int,
    raw_score_direction: str,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    manifest = attempt.manifest
    try:
        evidence = attempt.canonical
        assert_online_adapter(evidence)
    except EvidenceAdapterError as exc:
        raise CanonicalSelectorError(str(exc)) from exc
    identity = evidence.source.identity
    run_id = identity.run_id
    rollout_id = identity.rollout_id
    attempt_uuid = identity.attempt_uuid
    batch_id = identity.selection_batch_id
    allocation_type = str(profile["allocation_type"])
    is_max = allocation_type == "max"
    is_coverage = allocation_type in {"max"}
    actual_selected = evidence.actual.selected_state_ids
    snapshots = _candidate_snapshots(evidence)
    r_target = evidence.source.contract.r_target
    request_fields = {
        "candidates": snapshots,
        "history": tuple(history),
        "current_rollout_id": rollout_id,
        "r_target": r_target,
        "k": int(profile["k"]),
        "frontier_prior_c": float(profile["frontier_prior_c"]),
        "initial_state_ids": _initial_state_ids(attempt),
        "lineage_weighting": profile.get("lineage_weighting", "inverse_depth"),
    }
    result = select_recorded_dft_parents(
        DFTSelectionRequest(**request_fields, allocation_type=allocation_type, lc_lambda=_actual_lambda(manifest)[0]),
        candidate_pool_policy=profile["candidate_pool_policy"], pool_multiplier=profile["pool_multiplier"],
        dense_ranked_trace=any(row.slot_rank > 1 for row in evidence.actual.allocation_steps),
    )
    if result.selected_state_ids != actual_selected:
        raise CanonicalSelectorError(f"{attempt.path}: production selected order parity failed")
    ranked_by_id = {row.state_id: row for row in result.ranked_candidates}
    archived_by_id = {row.state_id: row for row in evidence.actual.candidates}
    source_by_id = {row.state_id: row for row in evidence.source.candidates}
    if set(ranked_by_id) != set(archived_by_id):
        raise CanonicalSelectorError(f"{attempt.path}: production candidate set mismatch")
    geometry_result = (
        result
        if is_coverage
        else select_recorded_dft_parents(
            DFTSelectionRequest(**request_fields, allocation_type="max", lc_lambda=0.0),
            candidate_pool_policy=profile["candidate_pool_policy"], pool_multiplier=profile["pool_multiplier"],
        )
    )
    if (
        tuple(row.state_id for row in geometry_result.ranked_candidates)
        != tuple(row.state_id for row in result.ranked_candidates)
        or (allocation_type != "ranked_greedy_hard_lineage" and geometry_result.selected_state_ids != result.selected_state_ids)
    ):
        raise CanonicalSelectorError(f"{attempt.path}: geometry projection changed quality selection")
    geometry_ranked_by_id = {row.state_id: row for row in geometry_result.ranked_candidates}
    formula_match = 0
    rank_match = 0
    pool_match = 0
    for state_id, production in ranked_by_id.items():
        archived = archived_by_id[state_id]
        if not pure_relative_close(production.q_dft, archived.q):
            raise CanonicalSelectorError(f"{attempt.path}: q_dft parity failed for {state_id}")
        formula_match += 1
        comparisons = (
            ("parent_prior", archived.parent_prior, production.parent_prior),
            (
                "exact_tail_mean",
                source_by_id[state_id].exact_tail_mean,
                production.exact_tail_mean,
            ),
        )
        for field, archived_value, value in comparisons:
            if value is None:
                if archived_value is not None:
                    raise CanonicalSelectorError(f"{attempt.path}: {field} parity failed")
            elif not pure_relative_close(archived_value, value):
                raise CanonicalSelectorError(f"{attempt.path}: {field} parity failed")
        exact_fields = (
            ("quality_branch", archived.quality_branch, production.quality_branch),
            (
                "frontier_prior_reason",
                archived.frontier_prior_reason,
                production.frontier_prior_reason,
            ),
            (
                "exact_evidence_count",
                source_by_id[state_id].exact_evidence_count,
                production.exact_evidence_count,
            ),
            ("pool_rank", archived.pool_rank, production.pool_rank),
            ("quality_tie_group_size", archived.q_tie_group_size, production.q_tie_group_size),
            ("selected_slot", archived.selected_slot, production.selected_slot),
        )
        for field, archived_value, value in exact_fields:
            if archived_value != value:
                raise CanonicalSelectorError(f"{attempt.path}: {field} parity failed")
        if production.source_rank != archived.source_rank:
            raise CanonicalSelectorError(f"{attempt.path}: source rank parity failed")
        rank_match += 1
        if production.in_candidate_pool is not (archived.in_candidate_pool is True):
            raise CanonicalSelectorError(f"{attempt.path}: pool parity failed")
        pool_match += 1
        actual_path = archived.allocation_feature_path
        actual_phi = archived.allocation_phi
        if is_coverage:
            if actual_path != production.allocation_feature_path or not _pairs_close(
                actual_phi, production.allocation_phi
            ):
                raise CanonicalSelectorError(f"{attempt.path}: allocation geometry parity failed")
        elif actual_path or actual_phi:
            raise CanonicalSelectorError(f"{attempt.path}: ranked actual geometry must be empty")
    archived_trace = {
        (row.selector_slot, row.candidate_state_id): row
        for row in evidence.actual.allocation_steps
    }
    production_trace = {(row.slot, row.state_id): row for row in result.allocation_trace_rows}
    if set(archived_trace) != set(production_trace):
        raise CanonicalSelectorError(f"{attempt.path}: allocation trace key parity failed")
    slot_rows: list[dict[str, Any]] = []
    actual_pool_phi = {
        state_id: row.allocation_phi
        for state_id, row in ranked_by_id.items()
        if row.in_candidate_pool
    }
    geometry_pool_phi = {
        state_id: row.allocation_phi
        for state_id, row in geometry_ranked_by_id.items()
        if row.in_candidate_pool
    }
    geometry_by_id: dict[str, tuple[tuple[str, float], ...]] = dict(geometry_pool_phi)
    geometry_trace_by_key = {
        (row.slot, row.state_id): row for row in geometry_result.allocation_trace_rows
    }
    if allocation_type == "ranked_greedy_hard_lineage":
        # Project coverage along the actual hard-lineage selection order.
        covered_best = {
            feature: 0.0 for phi in geometry_pool_phi.values() for feature, _ in phi
        }
        geometry_trace_by_key = {}
        for row in result.allocation_trace_rows:
            phi = geometry_pool_phi[row.state_id]
            quality = ranked_by_id[row.state_id].q_dft
            before = tuple((feature, covered_best[feature]) for feature, _ in phi)
            marginal = sum(max(quality * weight - covered_best[feature], 0.0) for feature, weight in phi)
            for feature, weight in phi:
                covered_best[feature] = max(covered_best[feature], quality * weight)
            geometry_trace_by_key[(row.slot, row.state_id)] = replace(
                row,
                marginal=marginal,
                covered_best_before=before,
                covered_best_after=tuple((feature, covered_best[feature]) for feature, _ in phi),
            )
    if not set(production_trace).issubset(geometry_trace_by_key):
        raise CanonicalSelectorError(f"{attempt.path}: geometry trace key mismatch")
    slots = sorted({key[0] for key in production_trace})
    for selector_slot in slots:
        slot_keys = sorted(key for key in production_trace if key[0] == selector_slot)
        actual_winner: Any | None = None
        geometry_winner: Any | None = None
        for key in slot_keys:
            production = production_trace[key]
            archived = archived_trace[key]
            for field, archived_value, value in (
                ("marginal", archived.marginal, production.marginal),
                (
                    "allocation_score",
                    archived.allocation_score,
                    production.allocation_score,
                ),
            ):
                if not pure_relative_close(archived_value, value):
                    raise CanonicalSelectorError(f"{attempt.path}: trace {field} parity failed")
            if (
                archived.slot_rank != production.slot_rank
                or archived.selected_at_slot is not production.selected
            ):
                raise CanonicalSelectorError(f"{attempt.path}: trace rank/selection parity failed")
            quality = ranked_by_id[production.state_id]
            archived_candidate = archived_by_id[production.state_id]
            actual_path = list(archived_candidate.allocation_feature_path)
            actual_phi = _pair_objects(archived_candidate.allocation_phi, "weight")
            geometry_quality = geometry_ranked_by_id[production.state_id]
            geometry_path = list(geometry_quality.allocation_feature_path)
            geometry_phi = _pair_objects(geometry_quality.allocation_phi, "weight")
            geometry_trace = geometry_trace_by_key[key]
            if production.selected:
                if actual_winner is not None:
                    raise CanonicalSelectorError(f"{attempt.path}: multiple winners in slot")
                actual_winner = production
                for field, parsed, expected_pairs in (
                    (
                        "residual_before",
                        archived.residual_before,
                        (),
                    ),
                    (
                        "residual_after",
                        archived.residual_after,
                        (),
                    ),
                    (
                        "covered_best_before",
                        archived.covered_best_before,
                        production.covered_best_before,
                    ),
                    (
                        "covered_best_after",
                        archived.covered_best_after,
                        production.covered_best_after,
                    ),
                ):
                    if not _pairs_close(parsed, expected_pairs):
                        raise CanonicalSelectorError(f"{attempt.path}: {field} parity failed")
            elif (
                archived.residual_before
                or archived.residual_after
                or archived.covered_best_before
                or archived.covered_best_after
            ):
                raise CanonicalSelectorError(f"{attempt.path}: nonwinner carries allocator state")
            if geometry_trace.selected:
                if geometry_winner is not None:
                    raise CanonicalSelectorError(f"{attempt.path}: multiple geometry winners")
                geometry_winner = geometry_trace
            if is_coverage and not pure_relative_close(
                archived.effective_lambda, _actual_lambda(manifest)[0]
            ):
                raise CanonicalSelectorError(f"{attempt.path}: trace lambda parity failed")
            slot_rows.append(
                {
                    **_common_row(
                        dataset_scope=ONLINE_DATASET_SCOPE,
                        evidence_kind="online_selector_trace",
                        run_id=run_id,
                        source_profile_id=source_profile_id,
                        evaluated_profile_id=source_profile_id,
                    ),
                    "rollout_id": rollout_id,
                    "attempt_uuid": attempt_uuid,
                    "selection_batch_id": batch_id,
                    "selector_slot": production.slot,
                    "candidate_state_id": production.state_id,
                    "q_dft": quality.q_dft,
                    "parent_prior": quality.parent_prior,
                    "quality_branch": quality.quality_branch,
                    "source_rank": quality.source_rank,
                    "actual_feature_path": actual_path if is_coverage else None,
                    "actual_phi": actual_phi if is_coverage else None,
                    "geometry_feature_path": geometry_path,
                    "geometry_phi": geometry_phi,
                    "actual_marginal": archived.marginal if is_coverage else None,
                    "actual_allocation_score": archived.allocation_score if is_coverage else None,
                    "selection_score_quality": quality.q_dft,
                    "geometry_marginal": geometry_trace.marginal,
                    "geometry_allocation_score": geometry_trace.allocation_score,
                    "slot_rank": production.slot_rank,
                    "selected_at_slot": production.selected,
                    "actual_covered_best_before": (
                        _pair_objects(archived.covered_best_before, "covered_best")
                        if is_max and production.selected
                        else None
                    ),
                    "actual_covered_best_after": (
                        _pair_objects(archived.covered_best_after, "covered_best")
                        if is_max and production.selected
                        else None
                    ),
                    "geometry_covered_best_before": (
                        _pair_objects(
                            geometry_trace.covered_best_before, "covered_best"
                        )
                        if geometry_trace.selected
                        else None
                    ),
                    "geometry_covered_best_after": (
                        _pair_objects(
                            geometry_trace.covered_best_after, "covered_best"
                        )
                        if geometry_trace.selected
                        else None
                    ),
                    "geometry_allocation_type": "max",
                    "geometry_is_projection": not is_coverage,
                }
            )
        if actual_winner is None or geometry_winner is None:
            raise CanonicalSelectorError(f"{attempt.path}: slot lacks a winner")
    effective_lambda, lambda_progress = _actual_lambda(manifest)
    q_sum = sum(ranked_by_id[state_id].q_dft for state_id in actual_selected)
    quality_only = tuple(row.state_id for row in result.ranked_candidates[: int(profile["k"])])
    baseline_sum = sum(ranked_by_id[state_id].q_dft for state_id in quality_only)
    actual_max_value = _max_value(actual_selected, ranked_by_id, geometry_by_id)
    topk_max_value = _max_value(quality_only, ranked_by_id, geometry_by_id)
    actual_set_overlap = len(set(actual_selected) & set(quality_only)) / len(quality_only)
    ranked_source = list(result.ranked_candidates)
    candidate_pool_rows = [row for row in ranked_source if row.in_candidate_pool]
    selected_rows = [ranked_by_id[state_id] for state_id in actual_selected]
    rollout_row = {
        **_common_row(
            dataset_scope=ONLINE_DATASET_SCOPE,
            evidence_kind="online_selector_execution",
            run_id=run_id,
            source_profile_id=source_profile_id,
            evaluated_profile_id=source_profile_id,
        ),
        "rollout_id": rollout_id,
        "attempt_uuid": attempt_uuid,
        "selection_batch_id": batch_id,
        "actual_selected_state_ids": list(actual_selected),
        "geometry_selected_state_ids": list(result.selected_state_ids),
        "actual_effective_lambda": effective_lambda,
        "actual_lambda_progress": lambda_progress,
        "source_quality_branch_fractions": _branch_fractions(ranked_source),
        "candidate_pool_quality_branch_fractions": _branch_fractions(
            candidate_pool_rows
        ),
        "selected_quality_branch_fractions": _branch_fractions(selected_rows),
        **(
            {
                "actual_max_value_selected": actual_max_value,
                "actual_max_value_quality_topk": topk_max_value,
                "actual_max_gain": actual_max_value - topk_max_value,
                "actual_quality_regret": _quality_regret(baseline_sum, q_sum),
                "actual_entry_count": len(set(actual_selected) - set(quality_only)),
                "actual_exit_count": len(set(quality_only) - set(actual_selected)),
                "actual_set_overlap": actual_set_overlap,
                "actual_slot_changes": sum(
                    left != right
                    for left, right in zip(actual_selected, quality_only, strict=True)
                ),
            }
            if is_max
            else {}
        ),
        **_geometry_aggregates(
            [row.state_id for row in candidate_pool_rows],
            actual_selected,
            geometry_by_id,
        ),
        "candidate_source_count": len(result.ranked_candidates),
        "candidate_pool_count": result.diagnostics.candidate_pool_count,
    }
    parity_row = {
        **_common_row(
            dataset_scope=ONLINE_DATASET_SCOPE,
            evidence_kind="online_public_api_parity",
            run_id=run_id,
            source_profile_id=source_profile_id,
            evaluated_profile_id=source_profile_id,
        ),
        "rollout_id": rollout_id,
        "attempt_uuid": attempt_uuid,
        "selection_batch_id": batch_id,
        "formula_match_count": formula_match,
        "source_rank_match_count": rank_match,
        "pool_membership_match_count": pool_match,
        "selected_order_match": True,
        "trace_key_match": True,
        "trace_value_match": True,
        "status": "passed",
    }
    scored_children: list[tuple[int, Mapping[str, Any], float]] = []
    sampler_rewards: list[float] = []
    for index, child in enumerate(attempt.children):
        score = _strict_finite(child.get("raw_score"), field="raw_score", nullable=True)
        if child.get("raw_score_is_finite") is not (score is not None):
            raise CanonicalSelectorError(f"{attempt.path}: raw_score finite flag mismatch")
        if score is not None:
            scored_children.append((index, child, score))
        reward, _infra_excluded = _fused_child_reward(attempt, child)
        if reward is not None:
            sampler_rewards.append(reward)
    winner = (
        min(
            scored_children,
            key=lambda item: (
                item[2] if raw_score_direction == "minimize" else -item[2],
                item[0],
            ),
        )
        if scored_children
        else None
    )
    finite_scores = [item[2] for item in scored_children]
    best = winner[2] if winner else None
    outcome_row = {
        **_common_row(
            dataset_scope=ONLINE_DATASET_SCOPE,
            evidence_kind="online_observed_outcome",
            run_id=run_id,
            source_profile_id=source_profile_id,
            evaluated_profile_id=None,
        ),
        "rollout_id": rollout_id,
        "attempt_uuid": attempt_uuid,
        "raw_score_direction": raw_score_direction,
        "observed_finite_child_count": len(finite_scores),
        "observed_raw_min": min(finite_scores) if finite_scores else None,
        "observed_raw_max": max(finite_scores) if finite_scores else None,
        "observed_best_raw_score": best,
        "running_best_raw_score": None,
        "observed_sampler_reward_max": max(sampler_rewards) if sampler_rewards else None,
        "running_sampler_reward_max": None,
        "winning_child_attempt_id": winner[1].get("child_attempt_id") if winner else None,
        "source_child_row_index": winner[0] if winner else None,
        "child_state_id": winner[1].get("child_state_id") if winner else None,
        "parent_state_id": winner[1].get("parent_state_id") if winner else None,
    }
    return parity_row, rollout_row, slot_rows, outcome_row


def _selection_tables(
    *,
    attempt: CanonicalObservedAttempt,
    source_profile_id: str,
    rollout_row: Mapping[str, Any],
    slot_rows: Sequence[Mapping[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Normalize selection facts without conflating genealogy and phi geometry."""

    try:
        evidence = attempt.canonical
        assert_online_adapter(evidence)
    except EvidenceAdapterError as exc:
        raise CanonicalSelectorError(str(exc)) from exc
    identity = evidence.source.identity
    run_id = identity.run_id
    rollout_id = identity.rollout_id
    attempt_uuid = identity.attempt_uuid
    batch_id = identity.selection_batch_id
    selected = evidence.actual.selected_state_ids
    source_by_id = {row.state_id: row for row in evidence.source.candidates}
    actual_by_id = {row.state_id: row for row in evidence.actual.candidates}
    ranked = sorted(
        evidence.actual.candidates,
        key=lambda row: _exact_int(
            row.source_rank, field="source_rank", minimum=1
        ),
    )
    # The pinned DFT mechanism audit called this ``target_count`` and derived
    # qK/qK+1 from the actual quality-ranking cutoff.  Keep K tied to the
    # recorded source contract rather than to an allocator's selected set: a
    # coverage allocator may select a different set while the quality boundary
    # remains the same observed-execution diagnostic.
    k = evidence.source.contract.k
    valid_count = (
        0 < len(selected) <= k
        if evidence.source.contract.allocation_type == "ranked_greedy_hard_lineage"
        else len(selected) == k
    )
    if not valid_count:
        raise CanonicalSelectorError(
            f"{attempt.path}: quality boundary selection count disagrees with K"
        )
    if len(ranked) < k:
        raise CanonicalSelectorError(
            f"{attempt.path}: quality boundary candidate source is below K"
        )
    source_ranks = [
        _exact_int(row.source_rank, field="source_rank", minimum=1)
        for row in ranked
    ]
    if source_ranks != list(range(1, len(ranked) + 1)):
        raise CanonicalSelectorError(
            f"{attempt.path}: quality boundary source ranks are not dense"
        )
    pool_ranked = sorted(
        (row for row in evidence.actual.candidates if row.pool_rank is not None),
        key=lambda row: _exact_int(
            row.pool_rank, field="pool_rank", minimum=1
        ),
    )
    pool_ranks = [
        _exact_int(row.pool_rank, field="pool_rank", minimum=1)
        for row in pool_ranked
    ]
    if pool_ranks != list(range(1, len(pool_ranked) + 1)):
        raise CanonicalSelectorError(
            f"{attempt.path}: quality boundary pool ranks are not dense"
        )
    if len(pool_ranked) < k:
        raise CanonicalSelectorError(
            f"{attempt.path}: quality boundary candidate pool is below K"
        )
    quality_top_rows = pool_ranked[:k]
    quality_top = tuple(row.state_id for row in quality_top_rows)
    common = _common_row(
        dataset_scope=ONLINE_DATASET_SCOPE,
        evidence_kind="online_selection",
        run_id=run_id,
        source_profile_id=source_profile_id,
        evaluated_profile_id=source_profile_id,
    )
    selection_sets = [
        {
            **common,
            "rollout_id": rollout_id,
            "attempt_uuid": attempt_uuid,
            "selection_batch_id": batch_id,
            "allocation_type": evidence.source.contract.allocation_type,
            "quality_topk_state_ids": list(quality_top),
            "selected_state_ids": list(selected),
            "candidate_source_count": rollout_row["candidate_source_count"],
            "candidate_pool_count": rollout_row["candidate_pool_count"],
        }
    ]
    selection_members: list[dict[str, Any]] = []
    selector_by_state = {
        row.selected_state_id: row for row in evidence.actual.parent_selections
    }
    for slot_index, state_id in enumerate(selected):
        source = source_by_id[state_id]
        candidate = actual_by_id[state_id]
        selector = selector_by_state[state_id]
        selection_members.append(
            {
                **common,
                "rollout_id": rollout_id,
                "attempt_uuid": attempt_uuid,
                "selection_batch_id": batch_id,
                "selector_slot": slot_index,
                "parent_selection_id": selector.parent_selection_id,
                "candidate_state_id": state_id,
                "q_dft": candidate.q,
                "parent_prior": candidate.parent_prior,
                "quality_branch": candidate.quality_branch,
                "frontier_prior_reason": candidate.frontier_prior_reason,
                "exact_evidence_count": source.exact_evidence_count,
                "exact_evidence_count_bucket": _legacy_exact_count_bucket(
                    source.exact_evidence_count
                ),
                "exact_tail_mean": source.exact_tail_mean,
                "canonical_source_rank": candidate.source_rank,
                "canonical_pool_rank": candidate.pool_rank,
                "archive_index": source.archive_index,
                "phase": _legacy_dft_phase(rollout_id),
                "historical_depth": source.historical_depth,
                "historical_lineage_path": list(source.historical_lineage_path),
                "in_quality_topk": state_id in quality_top,
            }
        )
    first_slot_by_candidate: dict[str, Mapping[str, Any]] = {}
    for row in slot_rows:
        first_slot_by_candidate.setdefault(str(row["candidate_state_id"]), row)
    semantic_vectors = [
        {
            **common,
            "evidence_kind": "online_semantic_geometry",
            "rollout_id": rollout_id,
            "attempt_uuid": attempt_uuid,
            "selection_batch_id": batch_id,
            "candidate_state_id": state_id,
            "geometry_feature_path": row.get("geometry_feature_path"),
            "geometry_phi": row.get("geometry_phi"),
            "actual_feature_path": row.get("actual_feature_path"),
            "actual_phi": row.get("actual_phi"),
            "geometry_is_projection": row.get("geometry_is_projection"),
        }
        for state_id, row in first_slot_by_candidate.items()
    ]
    qk_row = quality_top_rows[-1]
    qk1_row = pool_ranked[k] if len(pool_ranked) > k else None
    if qk_row.q is None or (qk1_row is not None and qk1_row.q is None):
        raise CanonicalSelectorError(f"{attempt.path}: quality boundary has null q")
    qk = float(qk_row.q)
    qk1 = float(qk1_row.q) if qk1_row is not None else None
    cutoff_state_ids = [qk_row.state_id]
    if qk1_row is not None:
        cutoff_state_ids.append(qk1_row.state_id)
    boundary = [
        {
            **common,
            "evidence_kind": "online_quality_boundary",
            "rollout_id": rollout_id,
            "attempt_uuid": attempt_uuid,
            "selection_batch_id": batch_id,
            "k": k,
            "candidate_source_count": len(ranked),
            "candidate_pool_count": len(pool_ranked),
            "boundary_rank_identity": "actual_canonical_pool_rank",
            "q_k": qk,
            "q_k_plus_1": qk1,
            "q_boundary_margin": qk - qk1 if qk1 is not None else None,
            "q_k_candidate_state_id": qk_row.state_id,
            "q_k_source_rank": qk_row.source_rank,
            "q_k_pool_rank": qk_row.pool_rank,
            "q_k_plus_1_candidate_state_id": (
                qk1_row.state_id if qk1_row is not None else None
            ),
            "q_k_plus_1_source_rank": (
                qk1_row.source_rank if qk1_row is not None else None
            ),
            "q_k_plus_1_pool_rank": (
                qk1_row.pool_rank if qk1_row is not None else None
            ),
            "cutoff_candidate_state_ids": cutoff_state_ids,
            "quality_topk_state_ids": list(quality_top),
        }
    ]
    return {
        SELECTION_SETS_FILE: selection_sets,
        SELECTION_MEMBERS_FILE: selection_members,
        SEMANTIC_FEATURE_VECTORS_FILE: semantic_vectors,
        QUALITY_BOUNDARY_FILE: boundary,
    }


def _bundle_outcome_pairs(
    *,
    attempt: CanonicalObservedAttempt,
    source_profile_id: str,
    geometry_phi_by_state: Mapping[str, Sequence[tuple[str, float]]],
    raw_score_direction: str,
    pre_rollout_sampler_reward_frontier: float | None,
    sampler_reward_threshold: float | None = None,
) -> list[dict[str, Any]]:
    if raw_score_direction not in {"minimize", "maximize"}:
        raise CanonicalSelectorError(
            "parent outcome pair raw_score_direction must be minimize or maximize"
        )
    run_id = str(attempt.manifest["run_id"])
    rollout_id = int(attempt.manifest["rollout_id"])
    attempt_uuid = str(attempt.manifest["attempt_uuid"])
    batch_id, _selected = _selector_actual(attempt)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for child in attempt.children:
        grouped[str(child["parent_selection_id"])].append(child)
    selectors = sorted(attempt.selectors, key=lambda row: int(row["selector_slot"]))
    selector_ids = {
        _nonempty(row.get("parent_selection_id"), field="parent_selection_id")
        for row in selectors
    }
    if selector_ids != set(grouped):
        raise CanonicalSelectorError(
            f"{attempt.path}: selector/child bundle identity mismatch"
        )
    candidate_by_id = {
        str(row["candidate_state_id"]): row for row in attempt.candidates
    }
    manifest_expected = attempt.manifest.get("r_target")

    def bundle_cardinality(
        selection_id: str,
        rows: Sequence[Mapping[str, Any]],
    ) -> tuple[int, int, bool]:
        expected: int | None = None
        if manifest_expected is not None:
            expected = _exact_int(
                manifest_expected,
                field=f"{attempt.path}:r_target",
                minimum=1,
            )
        archived_expected = {
            _exact_int(
                value,
                field=f"{attempt.path}:{selection_id}.expected_rollouts_per_parent",
                minimum=1,
            )
            for row in rows
            if (value := row.get("expected_rollouts_per_parent")) is not None
        }
        if len(archived_expected) > 1:
            raise CanonicalSelectorError(
                f"{attempt.path}: bundle {selection_id} changes expected child count"
            )
        if archived_expected:
            archived_value = next(iter(archived_expected))
            if expected is not None and archived_value != expected:
                raise CanonicalSelectorError(
                    f"{attempt.path}: bundle {selection_id} child count contract mismatch"
                )
            expected = archived_value if expected is None else expected
        if expected is None:
            raise CanonicalSelectorError(
                f"{attempt.path}: bundle {selection_id} lacks expected child count"
            )
        observed = len(rows)
        if observed != expected:
            raise CanonicalSelectorError(
                f"{attempt.path}: bundle {selection_id} is incomplete"
            )
        return observed, expected, observed == expected

    bundle_cardinality_by_id = {
        selection_id: bundle_cardinality(selection_id, rows)
        for selection_id, rows in grouped.items()
    }
    threshold = (
        sampler_reward_threshold
        if sampler_reward_threshold is not None
        else pre_rollout_sampler_reward_frontier
    )
    threshold_source = (
        "fixed_sampler_reward_threshold"
        if sampler_reward_threshold is not None
        else "pre_rollout_sampler_reward_frontier"
    )
    threshold_varies_by_rollout = sampler_reward_threshold is None
    output: list[dict[str, Any]] = []
    for index, left in enumerate(selectors):
        left_rows = grouped[str(left["parent_selection_id"])]
        left_rewards, left_infra = _bundle_reward_observations(attempt, left_rows)
        left_raws = [
            float(row["raw_score"])
            for row in left_rows
            if row.get("raw_score_is_finite") is True
            and _strict_finite(row.get("raw_score"), field="raw_score", nullable=True)
            is not None
        ]
        left_state_id = _nonempty(left.get("selected_state_id"), field="selected_state_id")
        left_path = _historical_path(
            candidate_by_id[left_state_id], context=left_state_id
        )
        left_phi = dict(geometry_phi_by_state[left_state_id])
        left_observed, left_expected, left_complete = bundle_cardinality_by_id[
            str(left["parent_selection_id"])
        ]
        for right in selectors[index + 1 :]:
            right_rows = grouped[str(right["parent_selection_id"])]
            right_rewards, right_infra = _bundle_reward_observations(attempt, right_rows)
            right_raws = [
                float(row["raw_score"])
                for row in right_rows
                if row.get("raw_score_is_finite") is True
                and _strict_finite(row.get("raw_score"), field="raw_score", nullable=True)
                is not None
            ]
            eligible = not left_infra and not right_infra
            right_state_id = _nonempty(
                right.get("selected_state_id"), field="selected_state_id"
            )
            right_path = _historical_path(
                candidate_by_id[right_state_id], context=right_state_id
            )
            right_phi = dict(geometry_phi_by_state[right_state_id])
            right_observed, right_expected, right_complete = bundle_cardinality_by_id[
                str(right["parent_selection_id"])
            ]
            left_reward_max = max(left_rewards) if left_rewards else None
            right_reward_max = max(right_rewards) if right_rewards else None
            left_reward_cross = (
                left_reward_max >= threshold
                if left_reward_max is not None
                and threshold is not None
                else None
            )
            right_reward_cross = (
                right_reward_max >= threshold
                if right_reward_max is not None
                and threshold is not None
                else None
            )
            pair_geometry = genealogy_pair(
                left_path,
                right_path,
            )
            genealogy_bucket = _genealogy_redundancy_bucket(pair_geometry)
            output.append(
                {
                    **_common_row(
                        dataset_scope=ONLINE_DATASET_SCOPE,
                        evidence_kind="online_observed_selected_pair",
                        run_id=run_id,
                        source_profile_id=source_profile_id,
                        evaluated_profile_id=None,
                    ),
                    "rollout_id": rollout_id,
                    "attempt_uuid": attempt_uuid,
                    "selection_batch_id": batch_id,
                    "left_slot": int(left["selector_slot"]),
                    "right_slot": int(right["selector_slot"]),
                    "left_state_id": str(left["selected_state_id"]),
                    "right_state_id": str(right["selected_state_id"]),
                    "left_parent_selection_id": left.get("parent_selection_id"),
                    "right_parent_selection_id": right.get("parent_selection_id"),
                    **pair_geometry,
                    "genealogy_bucket": genealogy_bucket,
                    "left_historical_depth": len(left_path) - 1,
                    "right_historical_depth": len(right_path) - 1,
                    "geometry_pair_overlap": sum(
                        min(weight, right_phi.get(feature_id, 0.0))
                        for feature_id, weight in left_phi.items()
                    ),
                    "left_finite_reward_count": len(left_rewards),
                    "right_finite_reward_count": len(right_rewards),
                    "left_observed_child_count": left_observed,
                    "right_observed_child_count": right_observed,
                    "left_expected_child_count": left_expected,
                    "right_expected_child_count": right_expected,
                    "left_bundle_complete": left_complete,
                    "right_bundle_complete": right_complete,
                    "eligible_outcome_pair": eligible,
                    "bundle_max_abs_diff": (
                        abs(max(left_rewards) - max(right_rewards))
                        if left_rewards and right_rewards
                        else None
                    ),
                    "top8_mean_abs_diff": (
                        abs(
                            mean(sorted(left_rewards, reverse=True)[:8])
                            - mean(sorted(right_rewards, reverse=True)[:8])
                        )
                        if eligible and left_rewards and right_rewards
                        else None
                    ),
                    "reward_quantile_w1": (
                        _reward_quantile_w1(left_rewards, right_rewards)
                        if eligible
                        else None
                    ),
                    "raw_score_direction": raw_score_direction,
                    "left_direction_best_raw": (
                        (min(left_raws) if raw_score_direction == "minimize" else max(left_raws))
                        if left_raws else None
                    ),
                    "right_direction_best_raw": (
                        (min(right_raws) if raw_score_direction == "minimize" else max(right_raws))
                        if right_raws else None
                    ),
                    "left_sampler_reward_max": left_reward_max,
                    "right_sampler_reward_max": right_reward_max,
                    "sampler_reward_pair_scored": (
                        left_reward_max is not None and right_reward_max is not None
                    ),
                    "sampler_reward_threshold": threshold,
                    "sampler_reward_threshold_source": threshold_source,
                    "sampler_reward_threshold_varies_by_rollout": (
                        threshold_varies_by_rollout
                    ),
                    "left_sampler_reward_cross": left_reward_cross,
                    "right_sampler_reward_cross": right_reward_cross,
                    "both_sampler_reward_cross": (
                        left_reward_cross and right_reward_cross
                        if left_reward_cross is not None
                        and right_reward_cross is not None
                        else None
                    ),
                    "at_least_one_sampler_reward_cross": (
                        left_reward_cross or right_reward_cross
                        if left_reward_cross is not None
                        and right_reward_cross is not None
                        else None
                    ),
                    "selection_conditioned": True,
                    "pair_rows_are_iid": False,
                    "causal_redundancy_supported": False,
                }
            )
    return output


def _genealogy_redundancy_bucket(row: Mapping[str, Any]) -> str:
    """Return neutral structural buckets for the legacy redundancy formulas.

    The pinned audit's ``different_root`` bucket treated the eight initial
    states as semantic basins.  Canonical genealogy instead exposes the
    neutral shared problem root, so that historical bucket is deliberately
    represented as ``cross_virtual_root`` and is not claimed as parity.
    """

    relation = row.get("genealogy_relation")
    if relation in {"same", "same_state"}:
        return "duplicate_state"
    if relation == "cross_virtual_root":
        return "cross_virtual_root"
    if relation in {"left_ancestor", "right_ancestor"}:
        return "ancestor_descendant"
    distance = row.get("genealogy_distance")
    if type(distance) is not int:
        return "unknown"
    if 2 <= distance <= 6:
        return "near"
    if 7 <= distance <= 14:
        return "mid"
    if distance >= 15:
        return "far"
    return "unknown"


def _sampler_reward_redundancy_summary(
    rows: Sequence[Mapping[str, Any]],
    *,
    run_id: str,
    source_profile_id: str,
    genealogy_bucket: str,
    pearson_min_pairs: int = DEFAULT_OUTCOME_PEARSON_MIN_PAIRS,
    threshold_source: str = "pre_rollout_sampler_reward_frontier",
    threshold_varies_by_rollout: bool = True,
) -> dict[str, Any]:
    """Summarize pinned sampler-reward parent redundancy semantics."""

    scored = [
        row
        for row in rows
        if row.get("left_sampler_reward_max") is not None
        and row.get("right_sampler_reward_max") is not None
    ]
    differences = [
        abs(
            float(row["left_sampler_reward_max"])
            - float(row["right_sampler_reward_max"])
        )
        for row in scored
    ]
    by_batch: dict[str, list[float]] = defaultdict(list)
    for row, difference in zip(scored, differences, strict=True):
        by_batch[str(row["selection_batch_id"])].append(difference)
    batch_means = [mean(values) for values in by_batch.values() if values]
    crossing = [
        row for row in scored if row.get("sampler_reward_threshold") is not None
    ]
    left_crosses = [bool(row["left_sampler_reward_cross"]) for row in crossing]
    right_crosses = [bool(row["right_sampler_reward_cross"]) for row in crossing]
    both_count = sum(
        left and right
        for left, right in zip(left_crosses, right_crosses, strict=True)
    )
    either_count = sum(
        left or right
        for left, right in zip(left_crosses, right_crosses, strict=True)
    )
    endpoint_rate = (
        (sum(left_crosses) + sum(right_crosses)) / (2 * len(crossing))
        if crossing
        else None
    )
    endpoint_identity: dict[str, bool] = {}
    for row, left, right in zip(
        crossing, left_crosses, right_crosses, strict=True
    ):
        endpoint_identity[str(row["left_parent_selection_id"])] = left
        endpoint_identity[str(row["right_parent_selection_id"])] = right
    unique_endpoint_rate = (
        sum(endpoint_identity.values()) / len(endpoint_identity)
        if endpoint_identity
        else None
    )
    joint_rate = both_count / len(crossing) if crossing else None
    either_rate = either_count / len(crossing) if crossing else None
    conditional = both_count / either_count if either_count else None
    independent = endpoint_rate**2 if endpoint_rate is not None else None
    lift = (
        joint_rate / independent
        if joint_rate is not None and independent not in (None, 0.0)
        else None
    )
    left_values = [float(row["left_sampler_reward_max"]) for row in scored]
    right_values = [float(row["right_sampler_reward_max"]) for row in scored]
    pearson = (
        _pearson(left_values, right_values)
        if len(scored) >= pearson_min_pairs
        else None
    )
    return {
        **_common_row(
            dataset_scope=ONLINE_DATASET_SCOPE,
            evidence_kind="online_parent_sampler_reward_redundancy",
            run_id=run_id,
            source_profile_id=source_profile_id,
            evaluated_profile_id=None,
        ),
        "genealogy_bucket": genealogy_bucket,
        "outcome_field": "sampler_reward_max",
        "threshold_source": threshold_source,
        "threshold_varies_by_rollout": threshold_varies_by_rollout,
        "pair_count": len(scored),
        "crossing_pair_count": len(crossing),
        "mean_sampler_reward_max_abs_diff": (
            mean(differences) if differences else None
        ),
        "median_sampler_reward_max_abs_diff": (
            _percentile(differences, 0.5) if differences else None
        ),
        "mean_sampler_reward_max_abs_diff_batch_equal_weighted": (
            mean(batch_means) if batch_means else None
        ),
        "both_cross_pair_count": both_count,
        "at_least_one_cross_pair_count": either_count,
        "joint_crossing_rate": joint_rate,
        "at_least_one_crossing_rate": either_rate,
        "conditional_cross_given_one_cross": conditional,
        "pair_weighted_endpoint_crossing_rate": endpoint_rate,
        "unique_endpoint_crossing_rate": unique_endpoint_rate,
        "independent_baseline": independent,
        "joint_crossing_lift": lift,
        "joint_crossing_lift_skipped_reason": (
            "zero_independent_baseline"
            if independent == 0.0
            else "missing_crossing_rate"
            if lift is None
            else None
        ),
        "pearson_corr_sampler_reward_max_slot_ordered": pearson,
        "pearson_is_pair_weighted_diagnostic": True,
        "pearson_min_pairs": pearson_min_pairs,
        "pearson_skipped_reason": (
            "insufficient_pairs"
            if len(scored) < pearson_min_pairs
            else "zero_variance"
            if pearson is None
            else None
        ),
        "pair_rows_are_iid": False,
        "causal_redundancy_supported": False,
    }


def _sampler_reward_redundancy_summaries(
    rows: Sequence[Mapping[str, Any]],
    *,
    run_id: str,
    source_profile_id: str,
    pearson_min_pairs: int = DEFAULT_OUTCOME_PEARSON_MIN_PAIRS,
    threshold_source: str = "pre_rollout_sampler_reward_frontier",
    threshold_varies_by_rollout: bool = True,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        derived_bucket = _genealogy_redundancy_bucket(row)
        published_bucket = row.get("genealogy_bucket")
        if published_bucket is not None and published_bucket != derived_bucket:
            raise CanonicalSelectorError(
                "parent outcome pair genealogy bucket disagrees with geometry"
            )
        grouped[derived_bucket].append(row)
    return [
        _sampler_reward_redundancy_summary(
            rows,
            run_id=run_id,
            source_profile_id=source_profile_id,
            genealogy_bucket="all",
            pearson_min_pairs=pearson_min_pairs,
            threshold_source=threshold_source,
            threshold_varies_by_rollout=threshold_varies_by_rollout,
        ),
        *[
            _sampler_reward_redundancy_summary(
                group,
                run_id=run_id,
                source_profile_id=source_profile_id,
                genealogy_bucket=bucket,
                pearson_min_pairs=pearson_min_pairs,
                threshold_source=threshold_source,
                threshold_varies_by_rollout=threshold_varies_by_rollout,
            )
            for bucket, group in sorted(grouped.items())
        ],
    ]


def _runtime_event_analysis_views(
    events: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Derive retention and PUCT views from canonical source event facts."""

    retention: list[dict[str, Any]] = []
    puct: list[dict[str, Any]] = []
    for event in events:
        reason = event.get("event_reason")
        causal_selection_batch_id = event.get("selection_batch_id")
        subject_selection_batch_id = event.get("subject_selection_batch_id")
        selection_batch_id = (
            causal_selection_batch_id or subject_selection_batch_id
        )
        causal_parent_selection_id = event.get("parent_selection_id")
        subject_parent_selection_id = event.get("subject_parent_selection_id")
        retention_parent_selection_id = (
            subject_parent_selection_id or causal_parent_selection_id or "unknown"
        )
        puct_parent_selection_id = (
            causal_parent_selection_id or subject_parent_selection_id
        )
        if reason in {
            "inserted",
            "duplicate_reject",
            "task_filter_reject",
            "topk_per_parent_flush",
            "global_buffer_trim",
        }:
            before = event.get("buffer_size_before")
            after = event.get("buffer_size_after")
            retention.append(
                {
                    "run_label": event.get("run_label"),
                    "run_id": event.get("run_id"),
                    "rollout_id": event.get("rollout_id"),
                    "attempt_uuid": event.get("attempt_uuid"),
                    "event_index": event.get("event_index"),
                    "sampler_event_id": event.get("sampler_event_id"),
                    "selection_batch_id": selection_batch_id,
                    "causal_selection_batch_id": causal_selection_batch_id,
                    "subject_selection_batch_id": subject_selection_batch_id,
                    "parent_selection_id": retention_parent_selection_id,
                    "causal_parent_selection_id": causal_parent_selection_id,
                    "subject_parent_selection_id": subject_parent_selection_id,
                    "causal_child_attempt_id": event.get("child_attempt_id"),
                    "event_category": event.get("event_category"),
                    "event_stage": event.get("event_stage"),
                    "event_reason": reason,
                    "retention_action": reason,
                    "subject_state_id": event.get("subject_state_id"),
                    "subject_parent_state_id": event.get("subject_parent_state_id"),
                    "subject_child_attempt_id": event.get("subject_child_attempt_id"),
                    "buffer_entry_phase": event.get("buffer_entry_phase"),
                    "buffer_size_before": before,
                    "buffer_size_after": after,
                    "buffer_size_delta": (
                        after - before
                        if type(before) is int and type(after) is int
                        else None
                    ),
                    "entered_buffer": reason == "inserted",
                    "removed_from_buffer": reason
                    in {"topk_per_parent_flush", "global_buffer_trim"},
                    "rejected_before_insert": reason
                    in {"duplicate_reject", "task_filter_reject"},
                }
            )
        if reason in {"valued_child_stats_update", "failed_rollout_recorded"}:
            before_t = event.get("puct_T_before")
            after_t = event.get("puct_T_after")
            before_m = event.get("m_before")
            after_m = event.get("m_after")
            puct.append(
                {
                    "run_label": event.get("run_label"),
                    "run_id": event.get("run_id"),
                    "rollout_id": event.get("rollout_id"),
                    "attempt_uuid": event.get("attempt_uuid"),
                    "event_index": event.get("event_index"),
                    "sampler_event_id": event.get("sampler_event_id"),
                    "selection_batch_id": selection_batch_id,
                    "causal_selection_batch_id": causal_selection_batch_id,
                    "subject_selection_batch_id": subject_selection_batch_id,
                    "parent_selection_id": puct_parent_selection_id,
                    "causal_parent_selection_id": causal_parent_selection_id,
                    "subject_parent_selection_id": subject_parent_selection_id,
                    "causal_child_attempt_id": event.get("child_attempt_id"),
                    "event_category": event.get("event_category"),
                    "event_stage": event.get("event_stage"),
                    "event_reason": reason,
                    "stats_update_kind": reason,
                    "subject_state_id": event.get("subject_state_id"),
                    "subject_child_attempt_id": event.get("subject_child_attempt_id"),
                    "stats_update_source": event.get("stats_update_source"),
                    "stats_update_applies_before_buffer_filter": event.get(
                        "stats_update_applies_before_buffer_filter"
                    ),
                    "puct_T_before": before_t,
                    "puct_T_after": after_t,
                    "puct_T_delta": (
                        after_t - before_t
                        if type(before_t) is int and type(after_t) is int
                        else None
                    ),
                    "m_before": before_m,
                    "m_after": after_m,
                    "m_delta": (
                        after_m - before_m
                        if before_m is not None and after_m is not None
                        else None
                    ),
                    "affected_visit_state_count": len(
                        event.get("affected_visit_state_ids") or []
                    ),
                    "affected_visit_state_ids": event.get(
                        "affected_visit_state_ids"
                    ),
                    "affected_visit_n_before_after": event.get(
                        "affected_visit_n_before_after"
                    ),
                    "affected_m_state_id": event.get("affected_m_state_id"),
                    "ftba_evaluation_completed": event.get(
                        "ftba_evaluation_completed"
                    ),
                    "ftba_infra_error_phase": event.get(
                        "ftba_infra_error_phase"
                    ),
                    "infra_excluded": bool(event.get("ftba_infra_error_phase"))
                    or event.get("ftba_evaluation_completed") is False,
                }
            )
    return retention, puct


def _online_source_fact_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    common: Mapping[str, Any],
    evidence_kind: str,
    source_profile_id: str,
    expected_fields: frozenset[str],
) -> list[dict[str, Any]]:
    published: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        result = {
            **common,
            **row,
            "evidence_kind": evidence_kind,
            "source_profile_id": source_profile_id,
            "evaluated_profile_id": None,
        }
        if set(result) != expected_fields:
            raise CanonicalSelectorError(
                f"{evidence_kind}[{index}] canonical field set mismatch: "
                f"missing={sorted(expected_fields - set(result))!r}, "
                f"extra={sorted(set(result) - expected_fields)!r}"
            )
        published.append(result)
    return published


def _online_enrichment_tables(
    *,
    attempt: CanonicalObservedAttempt,
    source_profile_id: str,
) -> dict[str, list[dict[str, Any]]]:
    """Derive outcome/runtime diagnostics from canonical observed evidence."""

    run_id = str(attempt.manifest["run_id"])
    rollout_id = int(attempt.manifest["rollout_id"])
    attempt_uuid = str(attempt.manifest["attempt_uuid"])
    batch_id, _selected = _selector_actual(attempt)
    source_ledgers = attempt.runtime
    common = _common_row(
        dataset_scope=ONLINE_DATASET_SCOPE,
        evidence_kind="online_observed_runtime",
        run_id=run_id,
        source_profile_id=source_profile_id,
        evaluated_profile_id=None,
    )
    candidate_by_id = {
        str(row["candidate_state_id"]): row for row in attempt.candidates
    }
    historical_by_state = {
        state_id: _historical_path(row, context=state_id)
        for state_id, row in candidate_by_id.items()
    }
    children_by_selection: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for child in attempt.children:
        children_by_selection[str(child["parent_selection_id"])].append(child)
    parent_bundles: list[dict[str, Any]] = []
    sampler_reward_association: list[dict[str, Any]] = []
    for selector in sorted(attempt.selectors, key=lambda row: int(row["selector_slot"])):
        selection_id = str(selector["parent_selection_id"])
        parent_id = str(selector["selected_state_id"])
        children = children_by_selection[selection_id]
        fused = [_fused_child_reward(attempt, child) for child in children]
        rewards, infra_excluded = _bundle_reward_observations(attempt, children)
        if _history_observation_policy(attempt) == "exclude_any_infra_v1":
            # Preserve the historical descriptive reward summary even though
            # any infrastructure failure excludes this whole bundle from DFT.
            rewards = [float(value) for value, infra in fused if value is not None and not infra]
        raw_scores = [
            float(child["raw_score"])
            for child in children
            if child.get("raw_score_is_finite") is True
            and _strict_finite(child.get("raw_score"), field="raw_score", nullable=True)
            is not None
        ]
        infra_error_count = sum(infra for _reward, infra in fused)
        expected_child_count = _exact_int(
            attempt.manifest.get("r_target"), field="r_target",
            minimum=1,
        )
        if len(children) != expected_child_count:
            raise CanonicalSelectorError(
                f"{attempt.path}: parent bundle {selection_id} is incomplete"
            )
        entered_train_count = sum(
            child.get("entered_train_batch") is True for child in children
        )
        entered_buffer_count = sum(
            child.get("entered_parent_buffer_immediate") is True
            for child in children
        )
        candidate = candidate_by_id[parent_id]
        row = {
            **common,
            "evidence_kind": "online_parent_bundle",
            "rollout_id": rollout_id,
            "attempt_uuid": attempt_uuid,
            "selection_batch_id": batch_id,
            "selector_slot": selector["selector_slot"],
            "parent_selection_id": selection_id,
            "parent_state_id": parent_id,
            "expected_child_count": expected_child_count,
            "observed_child_count": len(children),
            "bundle_complete": len(children) == expected_child_count,
            "infra_error_count": infra_error_count,
            "finite_reward_count": len(rewards),
            "infra_excluded": infra_excluded,
            "entered_train_batch_count": entered_train_count,
            "entered_parent_buffer_immediate_count": entered_buffer_count,
            "sampler_reward_min": min(rewards) if rewards else None,
            "sampler_reward_mean": mean(rewards) if rewards else None,
            "sampler_reward_max": max(rewards) if rewards else None,
            "sampler_reward_q90": _percentile(rewards, 0.90) if rewards else None,
            "sampler_reward_q99": _percentile(rewards, 0.99) if rewards else None,
            "finite_raw_count": len(raw_scores),
            "raw_score_min": min(raw_scores) if raw_scores else None,
            "raw_score_mean": mean(raw_scores) if raw_scores else None,
            "raw_score_max": max(raw_scores) if raw_scores else None,
            "all_same_reward": len(set(rewards)) <= 1 if rewards else None,
            "mixed_reward": len(set(rewards)) > 1 if rewards else None,
            "q_dft": candidate.get("quality_score"),
            "parent_prior": candidate.get("parent_prior"),
            "quality_branch": candidate.get("quality_branch"),
            "exact_evidence_count": candidate.get("exact_evidence_count"),
            "exact_tail_mean": candidate.get("exact_tail_mean"),
            "historical_lineage_path": list(historical_by_state[parent_id]),
        }
        parent_bundles.append(row)
        sampler_reward_association.append(
            {
                **row,
                "evidence_kind": "online_quality_sampler_reward_mean_association",
                "association_prediction_field": "q_dft",
                "association_outcome_field": "sampler_reward_mean",
                "outcome_is_observed_after_selection": True,
                "causal_calibration_supported": False,
            }
        )

    # Reuse the same seven-triple event normalization as the portable replay
    # source.  The former implementation filtered invented category names
    # (for example ``duplicate_rejected``) and silently lost valid
    # rejected/flush/trim events whose production category is respectively
    # ``rejected``, ``dropped`` or ``trimmed``.
    normalized_retention, normalized_puct = _runtime_event_analysis_views(
        source_ledgers.sampler_events
    )
    retention_events = [
        {
            **common,
            **row,
            "evidence_kind": "online_retention_event",
        }
        for row in normalized_retention
    ]
    puct_dynamics = [
        {
            **common,
            **row,
            "evidence_kind": "online_puct_dynamics",
        }
        for row in normalized_puct
    ]

    # The maintained frontier curve is the observed sampler-reward trajectory
    # from the event-fused child ledger.  It is direction-independent and does
    # not guess a task raw-score frontier from an event field that production
    # does not persist.
    all_rewards = [
        float(value)
        for value, infra in (
            _fused_child_reward(attempt, child) for child in attempt.children
        )
        if value is not None and not infra
    ]
    frontier_curves = [
        {
            **common,
            "evidence_kind": "online_frontier_curve",
            "rollout_id": rollout_id,
            "attempt_uuid": attempt_uuid,
            "selection_batch_id": batch_id,
            "step_reward_count": len(all_rewards),
            "step_reward_mean": mean(all_rewards) if all_rewards else None,
            "step_reward_max": max(all_rewards) if all_rewards else None,
            "max_reward_up_to_step": None,
            "dft_frontier_prior_c": attempt.manifest.get("frontier_prior_c"),
            "history_cutoff_policy": attempt.manifest.get("history_cutoff_policy"),
        }
    ]
    return {
        SOURCE_ATTEMPT_FACTS_FILE: _online_source_fact_rows(
            source_ledgers.attempt_facts,
            common=common,
            evidence_kind="online_source_attempt_fact",
            source_profile_id=source_profile_id,
            expected_fields=ONLINE_SOURCE_ATTEMPT_FACT_FIELDS,
        ),
        SOURCE_STATE_FACTS_FILE: _online_source_fact_rows(
            source_ledgers.state_facts,
            common=common,
            evidence_kind="online_source_state_fact",
            source_profile_id=source_profile_id,
            expected_fields=ONLINE_SOURCE_STATE_FACT_FIELDS,
        ),
        SOURCE_PARENT_SELECTIONS_FILE: [
            {
                **common,
                **row,
                "evidence_kind": "online_source_parent_selection",
                "source_profile_id": source_profile_id,
                "evaluated_profile_id": None,
            }
            for row in source_ledgers.parent_selections
        ],
        SOURCE_CHILD_ATTEMPTS_FILE: [
            {
                **common,
                **row,
                "evidence_kind": "online_source_child_attempt",
                "source_profile_id": source_profile_id,
                "evaluated_profile_id": None,
            }
            for row in source_ledgers.child_attempts
        ],
        SOURCE_SAMPLER_EVENTS_FILE: [
            {
                **common,
                **row,
                "evidence_kind": "online_source_sampler_event",
                "source_profile_id": source_profile_id,
                "evaluated_profile_id": None,
            }
            for row in source_ledgers.sampler_events
        ],
        SOURCE_GENERATION_EDGES_FILE: [
            {
                **common,
                **row,
                "evidence_kind": "online_inserted_generation_edge",
                "source_profile_id": source_profile_id,
                "evaluated_profile_id": None,
            }
            for row in source_ledgers.generation_edges
        ],
        PARENT_BUNDLES_FILE: parent_bundles,
        QUALITY_SAMPLER_REWARD_ASSOCIATION_FILE: sampler_reward_association,
        RETENTION_EVENTS_FILE: retention_events,
        PUCT_DYNAMICS_FILE: puct_dynamics,
        FRONTIER_CURVES_FILE: frontier_curves,
    }


def _fill_sampler_reward_frontier(rows: Sequence[dict[str, Any]]) -> None:
    """Accumulate finite rollout sampler-reward maxima in rollout order within one run."""

    running_frontier: float | None = None
    seen_rollouts: set[int] = set()
    for row in sorted(rows, key=lambda item: int(item["rollout_id"])):
        rollout_id = int(row["rollout_id"])
        if rollout_id in seen_rollouts:
            raise CanonicalSelectorError(
                "sampler-reward frontier contains duplicate rollout identity"
            )
        seen_rollouts.add(rollout_id)
        step_max = row.get("step_reward_max")
        if step_max is not None:
            finite_step_max = _strict_finite(
                step_max, field="frontier.step_reward_max"
            )
            assert finite_step_max is not None
            running_frontier = (
                finite_step_max
                if running_frontier is None
                else max(running_frontier, finite_step_max)
            )
        row["max_reward_up_to_step"] = running_frontier


def _corrected_empirical_cdf(
    sorted_values: Sequence[float], value: float
) -> float:
    """Canonical finite-sample CDF used by the production DFT utility."""

    if not sorted_values:
        raise CanonicalSelectorError("corrected empirical CDF needs reference values")
    left = bisect_left(sorted_values, value)
    right = bisect_right(sorted_values, value)
    return float((left + 0.5 * (right - left)) / (len(sorted_values) + 1.0))


def _quality_utility_outcome(
    *,
    reference_rewards: Sequence[float],
    r_target: int,
    bundle_rewards: Sequence[float],
    infra_excluded: bool,
) -> dict[str, Any]:
    """Label one selected bundle with the production DFT next-use utility."""

    y_bundle_max = max(bundle_rewards) if bundle_rewards else None
    if infra_excluded:
        return {
            "outcome_status": "infra_excluded",
            "y_bundle_max": y_bundle_max,
            "phi_t_y_next": None,
            "u_next": None,
        }
    if not bundle_rewards:
        return {
            "outcome_status": "negative_no_finite",
            "y_bundle_max": None,
            "phi_t_y_next": None,
            "u_next": 0.0,
        }
    if len(reference_rewards) < r_target:
        return {
            "outcome_status": "reference_unavailable_for_label",
            "y_bundle_max": y_bundle_max,
            "phi_t_y_next": None,
            "u_next": None,
        }
    assert y_bundle_max is not None
    phi = _corrected_empirical_cdf(sorted(reference_rewards), y_bundle_max)
    return {
        "outcome_status": "observed",
        "y_bundle_max": y_bundle_max,
        "phi_t_y_next": phi,
        "u_next": float(phi**r_target),
    }


def _quality_utility_calibration_rows(
    *,
    attempts: Sequence[CanonicalObservedAttempt],
    source_profile_id: str,
    parent_bundles: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Reconstruct the recorded-policy canonical ``q_dft -> u_next`` calibration.

    ``q_dft`` predicts the next bundle utility, not the arithmetic mean of the
    bundle's sampler rewards.  Earlier rollouts enter its reference population
    according to their recorded history-observation policy: old evidence drops
    any-infra bundles, while the new policy retains completed observations.
    """

    if not attempts:
        return []
    _validate_history_observation_policies(attempts)
    run_id = str(attempts[0].manifest["run_id"])
    bundle_by_selection = {
        str(row["parent_selection_id"]): row for row in parent_bundles
    }
    reference_rewards: list[float] = []
    rows: list[dict[str, Any]] = []
    for attempt in sorted(
        attempts, key=lambda item: int(item.manifest["rollout_id"])
    ):
        rollout_id = int(attempt.manifest["rollout_id"])
        attempt_uuid = str(attempt.manifest["attempt_uuid"])
        selection_batch_id, _selected = _selector_actual(attempt)
        r_target = _exact_int(
            attempt.manifest.get("r_target"), field="r_target", minimum=1
        )
        sorted_reference = sorted(reference_rewards)
        reference_ready = len(sorted_reference) >= r_target
        candidate_by_id = {
            str(row["candidate_state_id"]): row for row in attempt.candidates
        }
        current_bundle_rewards: list[tuple[bool, list[float]]] = []
        children_by_selection: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for child in attempt.children:
            children_by_selection[str(child["parent_selection_id"])].append(child)
        for selector in sorted(
            attempt.selectors, key=lambda row: int(row["selector_slot"])
        ):
            selection_id = str(selector["parent_selection_id"])
            parent_id = str(selector["selected_state_id"])
            candidate = candidate_by_id[parent_id]
            bundle = bundle_by_selection.get(selection_id)
            if bundle is None:
                raise CanonicalSelectorError(
                    f"{attempt.path}: missing parent bundle {selection_id}"
                )
            children = children_by_selection[selection_id]
            rewards, infra_excluded = _bundle_reward_observations(attempt, children)
            current_bundle_rewards.append((infra_excluded, rewards))
            utility = _quality_utility_outcome(
                reference_rewards=sorted_reference,
                r_target=r_target,
                bundle_rewards=rewards,
                infra_excluded=infra_excluded,
            )
            rows.append(
                {
                    **_common_row(
                        dataset_scope=ONLINE_DATASET_SCOPE,
                        evidence_kind="online_quality_utility_calibration",
                        run_id=run_id,
                        source_profile_id=source_profile_id,
                        evaluated_profile_id=None,
                    ),
                    "rollout_id": rollout_id,
                    "attempt_uuid": attempt_uuid,
                    "selection_batch_id": selection_batch_id,
                    "selector_slot": selector["selector_slot"],
                    "parent_selection_id": selection_id,
                    "parent_state_id": parent_id,
                    "q_dft": candidate.get("quality_score"),
                    "parent_prior": candidate.get("parent_prior"),
                    "quality_branch": candidate.get("quality_branch"),
                    "frontier_prior_reason": candidate.get(
                        "frontier_prior_reason"
                    ),
                    "exact_evidence_count": candidate.get("exact_evidence_count"),
                    "exact_evidence_count_bucket": _legacy_exact_count_bucket(
                        candidate.get("exact_evidence_count")
                    ),
                    "exact_tail_mean": candidate.get("exact_tail_mean"),
                    "phase": _legacy_dft_phase(rollout_id),
                    "historical_depth": candidate.get("historical_depth"),
                    "historical_lineage_path": list(
                        candidate.get("historical_lineage_path") or []
                    ),
                    "reference_child_reward_count": len(sorted_reference),
                    "reference_ready": reference_ready,
                    "expected_child_count": r_target,
                    "observed_child_count": len(children),
                    "infra_excluded": infra_excluded,
                    "finite_reward_count": len(rewards),
                    "sampler_reward_mean": mean(rewards) if rewards else None,
                    "bundle_raw_score_min": bundle.get("raw_score_min"),
                    "bundle_raw_score_max": bundle.get("raw_score_max"),
                    "y_bundle_max": utility["y_bundle_max"],
                    "phi_t_y_next": utility["phi_t_y_next"],
                    "u_next": utility["u_next"],
                    "outcome_status": utility["outcome_status"],
                    "calibration_prediction_field": "q_dft",
                    "calibration_outcome_field": "u_next",
                    "selection_conditioned": True,
                    "outcome_is_observed_after_selection": True,
                    "unselected_outcome_available": False,
                    "causal_calibration_supported": False,
                    "causal_contribution_supported": False,
                }
            )
        # All parents selected in one batch share the same pre-rollout
        # reference population.  Publish the current bundles only after every
        # current-batch outcome has been labelled.
        for infra_excluded, rewards in current_bundle_rewards:
            if not infra_excluded:
                reference_rewards.extend(rewards)
    return rows


def _legacy_first_exact_reselection_rows(
    calibration_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Return the pinned selection-conditioned first-exact events.

    The first eligible selection creates the candidate's first exact record;
    the comparison target is the first later selection whose archived quality
    branch can consume exact evidence.  This is intentionally different from
    first observing ``exact_evidence_count > 0`` in a candidate snapshot.
    """

    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in calibration_rows:
        grouped[(str(row["run_id"]), str(row["parent_state_id"]))].append(row)
    output: list[dict[str, Any]] = []
    for (_run_id, state_id), group in sorted(grouped.items()):
        ordered = sorted(
            group,
            key=lambda row: (
                int(row["rollout_id"]),
                int(row["selector_slot"]),
                str(row["parent_selection_id"]),
            ),
        )
        eligible = [
            row
            for row in ordered
            if row.get("u_next") is not None
            and row.get("outcome_status") in {"observed", "negative_no_finite"}
        ]
        if not eligible:
            continue
        seed = eligible[0]
        seed_key = (
            int(seed["rollout_id"]),
            int(seed["selector_slot"]),
            str(seed["parent_selection_id"]),
        )
        later_selection = next(
            (
                row
                for row in ordered
                if (
                    int(row["rollout_id"]),
                    int(row["selector_slot"]),
                    str(row["parent_selection_id"]),
                )
                > seed_key
            ),
            None,
        )
        later_exact = next(
            (
                row
                for row in ordered
                if row.get("quality_branch") == OBSERVED_REUSE
                and row.get("u_next") is not None
                and (
                    int(row["rollout_id"]),
                    int(row["selector_slot"]),
                    str(row["parent_selection_id"]),
                )
                > seed_key
            ),
            None,
        )
        first_tail = seed.get("exact_tail_mean")
        next_tail = later_exact.get("exact_tail_mean") if later_exact else None
        first_u = float(seed["u_next"])
        next_u = float(later_exact["u_next"]) if later_exact else None
        output.append(
            {
                **{
                    key: seed[key]
                    for key in (
                        "dataset_scope",
                        "run_id",
                        "source_profile_id",
                        "evaluated_profile_id",
                    )
                },
                "evidence_kind": "online_first_exact_reselection",
                "rollout_id": seed["rollout_id"],
                "attempt_uuid": seed["attempt_uuid"],
                "selection_batch_id": seed["selection_batch_id"],
                "candidate_state_id": state_id,
                "first_selector_slot": seed.get("selector_slot"),
                "first_parent_selection_id": seed["parent_selection_id"],
                "first_phase": seed.get("phase"),
                "first_observation_quality_branch": seed.get("quality_branch"),
                "first_frontier_prior_reason": seed.get(
                    "frontier_prior_reason"
                ),
                "first_exact_count": seed.get("exact_evidence_count"),
                "first_exact_count_bucket": seed.get(
                    "exact_evidence_count_bucket"
                ),
                "first_exact_tail_mean": first_tail,
                "first_exact_q_dft": seed.get("q_dft"),
                "first_outcome_status": seed.get("outcome_status"),
                "selected_at_first_exact": True,
                "ever_selected_at_or_after_first_exact": True,
                "first_reselection_rollout_id": (
                    later_selection.get("rollout_id")
                    if later_selection
                    else None
                ),
                "reselection_delay": (
                    int(later_selection["rollout_id"])
                    - int(seed["rollout_id"])
                    if later_selection
                    else None
                ),
                "has_next_exact_observation": later_exact is not None,
                "next_exact_observation_rollout_id": (
                    later_exact.get("rollout_id") if later_exact else None
                ),
                "next_exact_attempt_uuid": (
                    later_exact.get("attempt_uuid") if later_exact else None
                ),
                "next_exact_selection_batch_id": (
                    later_exact.get("selection_batch_id") if later_exact else None
                ),
                "next_exact_selector_slot": (
                    later_exact.get("selector_slot") if later_exact else None
                ),
                "next_exact_parent_selection_id": (
                    later_exact.get("parent_selection_id") if later_exact else None
                ),
                "next_exact_phase": (
                    later_exact.get("phase") if later_exact else None
                ),
                "next_exact_count": (
                    later_exact.get("exact_evidence_count") if later_exact else None
                ),
                "next_exact_count_bucket": (
                    later_exact.get("exact_evidence_count_bucket")
                    if later_exact
                    else None
                ),
                "next_exact_tail_mean": next_tail,
                "next_exact_q_dft": later_exact.get("q_dft") if later_exact else None,
                "next_exact_outcome_status": (
                    later_exact.get("outcome_status") if later_exact else None
                ),
                "first_to_next_exact_delta": (
                    float(next_tail) - float(first_tail)
                    if first_tail is not None and next_tail is not None
                    else None
                ),
                "next_exact_observation_censored": later_exact is None,
                "has_later_exact_reselection": later_exact is not None,
                "next_exact_reselection_rollout_id": (
                    later_exact.get("rollout_id") if later_exact else None
                ),
                "exact_reselection_censored": later_exact is None,
                "first_exact_selected_outcome": first_u,
                "next_exact_reselection_outcome": next_u,
                "first_to_next_reselection_outcome_delta": (
                    next_u - first_u if next_u is not None else None
                ),
                "winner_curse_outcome_field": "u_next",
                "first_exact_selected_sampler_reward_mean": seed.get(
                    "sampler_reward_mean"
                ),
                "next_exact_reselection_sampler_reward_mean": (
                    later_exact.get("sampler_reward_mean") if later_exact else None
                ),
                "selection_conditioned": True,
                "winner_curse_is_causal": False,
            }
        )
    return output


def _sampler_reward_subtree_decay_rows(
    parent_bundles: Sequence[Mapping[str, Any]],
    *,
    source_profile_id: str,
    subtree_depths: Sequence[int] = DEFAULT_OUTCOME_SUBTREE_DEPTHS,
    sampler_reward_threshold: float | None = None,
) -> list[dict[str, Any]]:
    """Restore per-batch sampler-reward subtree decay from the legacy audit."""

    if not parent_bundles:
        return []
    run_ids = {str(row["run_id"]) for row in parent_bundles}
    if len(run_ids) != 1:
        raise CanonicalSelectorError("subtree decay rows must belong to one run")
    run_id = next(iter(run_ids))
    rows_by_batch: dict[
        tuple[int, str, str], list[Mapping[str, Any]]
    ] = defaultdict(list)
    seen_parent_selections: set[str] = set()
    for row in parent_bundles:
        rollout_id = _exact_int(row.get("rollout_id"), field="rollout_id")
        attempt_uuid = _nonempty(row.get("attempt_uuid"), field="attempt_uuid")
        selection_batch_id = _nonempty(
            row.get("selection_batch_id"), field="selection_batch_id"
        )
        parent_selection_id = _nonempty(
            row.get("parent_selection_id"), field="parent_selection_id"
        )
        if parent_selection_id in seen_parent_selections:
            raise CanonicalSelectorError(
                "subtree decay parent selection identity is not unique"
            )
        seen_parent_selections.add(parent_selection_id)
        _nonempty(row.get("parent_state_id"), field="parent_state_id")
        path = row.get("historical_lineage_path")
        if (
            not isinstance(path, list)
            or not path
            or any(not isinstance(item, str) or not item for item in path)
        ):
            raise CanonicalSelectorError(
                "subtree decay parent lineage is malformed"
            )
        rows_by_batch[(rollout_id, attempt_uuid, selection_batch_id)].append(row)
    batches_by_rollout: dict[int, list[tuple[int, str, str]]] = defaultdict(list)
    for batch_key in rows_by_batch:
        batches_by_rollout[batch_key[0]].append(batch_key)
    if any(len(keys) != 1 for keys in batches_by_rollout.values()):
        raise CanonicalSelectorError(
            "subtree decay requires exactly one observed selection batch per rollout"
        )
    rows_by_rollout = {
        rollout_id: rows_by_batch[keys[0]]
        for rollout_id, keys in batches_by_rollout.items()
    }
    pre_rollout_frontier: dict[int, float | None] = {}
    running: float | None = None
    for rollout_id in sorted(rows_by_rollout):
        pre_rollout_frontier[rollout_id] = running
        values = [
            float(row["sampler_reward_max"])
            for row in rows_by_rollout[rollout_id]
            if row.get("sampler_reward_max") is not None
        ]
        if values:
            step_max = max(values)
            running = step_max if running is None else max(running, step_max)

    threshold_source = (
        "fixed_sampler_reward_threshold"
        if sampler_reward_threshold is not None
        else "pre_rollout_sampler_reward_frontier"
    )
    threshold_varies_by_rollout = sampler_reward_threshold is None

    output: list[dict[str, Any]] = []
    for rollout_id in sorted(rows_by_rollout):
        ordered = sorted(
            rows_by_rollout[rollout_id],
            key=lambda row: (
                int(row["selector_slot"]),
                str(row["parent_selection_id"]),
            ),
        )
        slots = [
            _exact_int(row.get("selector_slot"), field="selector_slot", minimum=0)
            for row in ordered
        ]
        if slots != list(range(len(ordered))):
            raise CanonicalSelectorError(
                "subtree decay selector slots are not a contiguous batch order"
            )
        threshold = (
            sampler_reward_threshold
            if sampler_reward_threshold is not None
            else pre_rollout_frontier[rollout_id]
        )
        for depth in subtree_depths:
            state: dict[tuple[str, ...], dict[str, Any]] = {}
            for row in ordered:
                path = tuple(str(item) for item in row["historical_lineage_path"])
                subtree_key = path[: min(depth + 1, len(path))]
                previous = state.setdefault(
                    subtree_key, {"count": 0, "best": None, "crossed": False}
                )
                reward = row.get("sampler_reward_max")
                reward_value = float(reward) if reward is not None else None
                previous_best = previous["best"]
                crosses = (
                    reward_value >= threshold
                    if reward_value is not None and threshold is not None
                    else None
                )
                new_best = reward_value is not None and (
                    previous_best is None or reward_value > previous_best
                )
                delta = (
                    reward_value - float(previous_best)
                    if reward_value is not None and previous_best is not None
                    else None
                )
                output.append(
                    {
                        **_common_row(
                            dataset_scope=ONLINE_DATASET_SCOPE,
                            evidence_kind="online_subtree_sampler_reward_decay",
                            run_id=run_id,
                            source_profile_id=source_profile_id,
                            evaluated_profile_id=None,
                        ),
                        "rollout_id": rollout_id,
                        "attempt_uuid": row["attempt_uuid"],
                        "selection_batch_id": row["selection_batch_id"],
                        "parent_selection_id": row["parent_selection_id"],
                        "parent_state_id": row["parent_state_id"],
                        "selector_slot": row["selector_slot"],
                        "subtree_depth": depth,
                        "subtree_key": list(subtree_key),
                        "position_in_subtree": int(previous["count"]) + 1,
                        "outcome_field": "sampler_reward_max",
                        "sampler_reward_max": reward_value,
                        "threshold": threshold,
                        "threshold_source": threshold_source,
                        "threshold_varies_by_rollout": threshold_varies_by_rollout,
                        "crosses_threshold": crosses,
                        "new_crossing": (
                            bool(crosses) and not bool(previous["crossed"])
                            if crosses is not None
                            else None
                        ),
                        "previous_subtree_best_sampler_reward": previous_best,
                        "new_subtree_best": new_best,
                        "delta_subtree_best": delta,
                        "selection_conditioned": True,
                        "causal_decay_supported": False,
                    }
                )
                previous["count"] = int(previous["count"]) + 1
                if reward_value is not None:
                    previous["best"] = (
                        reward_value
                        if previous_best is None
                        else max(float(previous_best), reward_value)
                    )
                if crosses:
                    previous["crossed"] = True
    return output


FRONTIER_PRIOR_C_GRID = (0.25, 0.5, 0.75, 1.0)
LINEAGE_DEAD_END_HORIZONS = (3, 5, 10)


def _frontier_prior_sensitivity_rows(
    *,
    candidates: Sequence[Mapping[str, Any]],
    k: int,
    actual_selected_state_ids: Sequence[str],
    common: Mapping[str, Any],
    rollout_id: int,
    attempt_uuid: str,
    selection_batch_id: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return set summaries and per-candidate canonical frontier-c ranks."""

    if k <= 0 or k > len(candidates):
        raise CanonicalSelectorError("frontier sensitivity k is invalid")
    by_id = {
        _nonempty(row.get("candidate_state_id"), field="candidate_state_id"): row
        for row in candidates
    }
    if len(by_id) != len(candidates):
        raise CanonicalSelectorError("frontier sensitivity candidate IDs repeat")
    source_ranks = [
        _exact_int(row.get("source_rank"), field="source_rank", minimum=1)
        for row in candidates
    ]
    if set(source_ranks) != set(range(1, len(candidates) + 1)):
        raise CanonicalSelectorError(
            "frontier sensitivity source ranks must be unique and dense"
        )
    current_order = sorted(
        candidates,
        key=lambda row: _exact_int(
            row.get("source_rank"), field="source_rank", minimum=1
        ),
    )
    current_ids = tuple(str(row["candidate_state_id"]) for row in current_order)
    current_rank = {state_id: index + 1 for index, state_id in enumerate(current_ids)}
    current_topk = current_ids[:k]
    actual_selected = tuple(
        _nonempty(state_id, field="actual_selected_state_id")
        for state_id in actual_selected_state_ids
    )
    if not 0 < len(actual_selected) <= k or len(set(actual_selected)) != len(actual_selected):
        raise CanonicalSelectorError(
            "frontier sensitivity actual selection must contain between 1 and k unique states"
        )
    unknown_actual = set(actual_selected) - set(current_ids)
    if unknown_actual:
        raise CanonicalSelectorError(
            "frontier sensitivity actual selection references an unknown candidate"
        )
    actual_selected_set = set(actual_selected)

    def variant_q(row: Mapping[str, Any], prior_c: float) -> float:
        exact_count = _exact_int(
            row.get("exact_evidence_count"),
            field="exact_evidence_count",
            minimum=0,
        )
        if exact_count > 0:
            value = _strict_finite(row.get("exact_tail_mean"), field="exact_tail_mean")
        else:
            prior = _strict_finite(row.get("parent_prior"), field="parent_prior")
            assert prior is not None
            value = prior_c * prior
        assert value is not None
        return value

    def ranking_key(row: Mapping[str, Any], prior_c: float) -> tuple[Any, ...]:
        finite_marker = row.get("value_is_finite")
        archived_value = row.get("rank_state_value")
        if not isinstance(finite_marker, bool):
            raise CanonicalSelectorError(
                "frontier sensitivity value_is_finite must be boolean"
            )
        if finite_marker:
            value_sort_key = _strict_finite(
                archived_value, field="rank_state_value"
            )
            assert value_sort_key is not None
        else:
            if archived_value is not None:
                raise CanonicalSelectorError(
                    "nonfinite frontier-sensitivity candidate carries rank_state_value"
                )
            value_sort_key = float("-inf")
        parent_prior = _strict_finite(
            row.get("parent_prior"), field="parent_prior"
        )
        assert parent_prior is not None
        return (
            -variant_q(row, prior_c),
            -parent_prior,
            -value_sort_key,
            -_exact_int(
                row.get("historical_depth"), field="historical_depth", minimum=0
            ),
            _exact_int(row.get("archive_index"), field="archive_index", minimum=0),
            str(row["candidate_state_id"]),
        )

    summaries: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    for test_prior in FRONTIER_PRIOR_C_GRID:
        variant_order = sorted(
            candidates,
            key=lambda row, prior=test_prior: ranking_key(row, prior),
        )
        variant_ids = tuple(
            str(row["candidate_state_id"]) for row in variant_order
        )
        variant_rank = {
            state_id: index + 1 for index, state_id in enumerate(variant_ids)
        }
        variant_topk = variant_ids[:k]
        entry_ids = [state_id for state_id in variant_topk if state_id not in current_topk]
        exit_ids = [state_id for state_id in current_topk if state_id not in variant_topk]
        summaries.append(
            {
                **common,
                "evidence_kind": "online_frontier_prior_sensitivity",
                "rollout_id": rollout_id,
                "attempt_uuid": attempt_uuid,
                "selection_batch_id": selection_batch_id,
                "frontier_prior_c_test": test_prior,
                "hypothetical_quality_topk_state_ids": list(variant_topk),
                "current_quality_topk_state_ids": list(current_topk),
                "actual_selected_state_ids": list(actual_selected),
                "set_overlap_count": len(
                    set(variant_topk) & actual_selected_set
                ),
                "quality_topk_set_overlap_count": len(
                    set(variant_topk) & set(current_topk)
                ),
                "quality_topk_entry_state_ids": entry_ids,
                "quality_topk_exit_state_ids": exit_ids,
                "quality_topk_entry_count": len(entry_ids),
                "quality_topk_exit_count": len(exit_ids),
                "observed_archive_only": True,
                "counterfactual_allocation_supported": False,
                "counterfactual_tree_growth_supported": False,
            }
        )
        for state_id in current_ids:
            row = by_id[state_id]
            current = current_rank[state_id]
            varied = variant_rank[state_id]
            selected_current_quality = current <= k
            selected_variant_quality = varied <= k
            selected_actual = state_id in actual_selected_set
            q_current = _strict_finite(
                row.get("quality_score"), field="quality_score"
            )
            assert q_current is not None
            candidate_rows.append(
                {
                    **common,
                    "evidence_kind": (
                        "online_frontier_prior_candidate_sensitivity"
                    ),
                    "rollout_id": rollout_id,
                    "attempt_uuid": attempt_uuid,
                    "selection_batch_id": selection_batch_id,
                    "frontier_prior_c_test": test_prior,
                    "candidate_state_id": state_id,
                    "quality_branch": row.get("quality_branch"),
                    "q_current": q_current,
                    "q_under_variant": variant_q(row, test_prior),
                    "current_quality_rank": current,
                    "variant_quality_rank": varied,
                    "rank_delta": varied - current,
                    "selected_under_current_quality": selected_current_quality,
                    "selected_under_variant_quality": selected_variant_quality,
                    # The pinned DFT mechanism audit defined entry/exit against
                    # the parents that were actually selected.  Keep that
                    # execution-relative meaning separate from the newer
                    # quality-top-k baseline below: diversity-aware allocation
                    # can make those two sets differ.
                    "actual_selected": selected_actual,
                    "actual_selection_entry": (
                        not selected_actual and selected_variant_quality
                    ),
                    "actual_selection_exit": (
                        selected_actual and not selected_variant_quality
                    ),
                    "quality_topk_entry": (
                        not selected_current_quality and selected_variant_quality
                    ),
                    "quality_topk_exit": (
                        selected_current_quality and not selected_variant_quality
                    ),
                    "observed_archive_only": True,
                    "counterfactual_allocation_supported": False,
                    "counterfactual_tree_growth_supported": False,
                }
            )
    return summaries, candidate_rows


def _observed_new_best_events(
    child_rows: Sequence[Mapping[str, Any]],
    *,
    raw_score_direction: str,
    initial_candidate_rows: Sequence[Mapping[str, Any]] = (),
) -> tuple[list[dict[str, Any]], tuple[str, ...]]:
    """Derive direction-aware new-best events from eligible observed children.

    The legacy mechanism trajectory compared each observed child against the
    best finite raw score already present in the first candidate snapshot.  A
    missing baseline remains explicit for old fixtures/artifacts that cannot
    attest it; it must not be replaced by a configured threshold.  Threshold
    crossings belong to the independent critical-event projection.
    """

    if raw_score_direction not in {"minimize", "maximize"}:
        raise CanonicalSelectorError("raw score direction is invalid")
    grouped: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for row in child_rows:
        grouped[int(row["rollout_id"])].append(row)
    initial: list[tuple[float, tuple[str, ...], str]] = []
    for row in initial_candidate_rows:
        value = _strict_finite(
            row.get("rank_raw_score"), field="initial.rank_raw_score", nullable=True
        )
        if value is None:
            continue
        state_id = _nonempty(
            row.get("candidate_state_id"), field="initial.candidate_state_id"
        )
        path = tuple(_historical_path(row, context=state_id))
        initial.append((value, path, state_id))
    initial_winner = (
        min(initial, key=lambda item: item[0])
        if initial and raw_score_direction == "minimize"
        else max(initial, key=lambda item: item[0])
        if initial
        else None
    )
    initial_best = initial_winner[0] if initial_winner is not None else None
    initial_state_id = initial_winner[2] if initial_winner is not None else None
    events: list[dict[str, Any]] = []
    running_best: float | None = initial_best
    final_path: tuple[str, ...] = (
        initial_winner[1] if initial_winner is not None else ()
    )
    for rollout_id in sorted(grouped):
        ordered = sorted(
            grouped[rollout_id],
            key=lambda row: int(row["source_child_row_index"]),
        )
        winner = (
            min(
                ordered,
                key=lambda row: (
                    float(row["raw_score"]),
                    int(row["source_child_row_index"]),
                ),
            )
            if raw_score_direction == "minimize"
            else max(
                ordered,
                key=lambda row: (
                    float(row["raw_score"]),
                    -int(row["source_child_row_index"]),
                ),
            )
        )
        value = float(winner["raw_score"])
        improved = running_best is None or (
            value < running_best
            if raw_score_direction == "minimize"
            else value > running_best
        )
        if not improved:
            continue
        previous = running_best
        path = tuple(str(item) for item in winner["historical_generation_path"])
        events.append(
            {
                **winner,
                "evidence_kind": "online_observed_new_best_event",
                "event_found": True,
                "event_index": len(events),
                "event_kind": "observed_new_best",
                "event_raw_score": value,
                "previous_best_raw_score": previous,
                "improvement_magnitude": (
                    previous - value
                    if previous is not None and raw_score_direction == "minimize"
                    else value - previous
                    if previous is not None
                    else None
                ),
                "raw_score_direction": raw_score_direction,
                "historical_generation_path": list(path),
                "canonical_genealogy_path": [PROBLEM_ROOT_ID, *path],
                "trajectory_baseline_scope": (
                    "initial_archive_then_observed_eligible_child_stream"
                    if initial_winner is not None
                    else "observed_eligible_child_stream"
                ),
                "initial_archive_baseline_available": initial_winner is not None,
                "initial_archive_best_raw_score": initial_best,
                "initial_archive_best_state_id": initial_state_id,
                "retrospective_observed_only": True,
                "causal_contribution_supported": False,
            }
        )
        running_best = value
        final_path = path
    return events, final_path


def _selected_lineage_credit_rows(
    selected_rows: Sequence[Mapping[str, Any]],
    *,
    breakthrough_events: Sequence[Mapping[str, Any]],
    final_historical_path: Sequence[str],
    max_rollout_id: int,
    horizons: Sequence[int] = LINEAGE_DEAD_END_HORIZONS,
) -> list[dict[str, Any]]:
    """Restore per-selection retrospective lineage credit without basin labels."""

    final_path = tuple(str(item) for item in final_historical_path)
    selected_by_rollout: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for row in selected_rows:
        selected_by_rollout[int(row["rollout_id"])].append(row)
    output: list[dict[str, Any]] = []
    for row in selected_rows:
        rollout_id = int(row["rollout_id"])
        path = tuple(str(item) for item in row["historical_lineage_path"])
        state_id = str(row["selected_state_id"])
        generated_children = {
            str(item) for item in row.get("generated_child_state_ids", [])
        }
        pair = (
            genealogy_pair(path, final_path)
            if final_path
            else {
                "genealogy_relation": None,
                "genealogy_lca_state_id": None,
                "genealogy_lca_depth": None,
                "genealogy_distance": None,
            }
        )
        legacy_shared = 0
        for left_id, right_id in zip(path, final_path, strict=False):
            if left_id != right_id:
                break
            legacy_shared += 1
        next_final_id = (
            final_path[len(path)]
            if final_path[: len(path)] == path and len(path) < len(final_path)
            else None
        )
        future_events = [
            event
            for event in breakthrough_events
            if int(event["rollout_id"]) >= rollout_id
        ]
        credit = {
            **row,
            "evidence_kind": "online_selected_lineage_credit",
            "final_observed_winner_state_id": (
                final_path[-1] if final_path else None
            ),
            "final_historical_generation_path": list(final_path),
            "final_path_available": bool(final_path),
            "on_final_best_path": state_id in set(final_path),
            **pair,
            # Preserve the useful legacy number in its original forest
            # coordinates.  ``genealogy_lca_depth`` above is the canonical
            # shared-problem-root coordinate and is intentionally not passed
            # off as numeric parity with the old field.
            "legacy_forest_lca_depth_with_final_best": (
                legacy_shared - 1 if legacy_shared else None
            ),
            "legacy_forest_lca_formula_id": (
                "legacy_forest_common_prefix_depth_v1"
            ),
            "on_final_spine_generation_step": bool(
                next_final_id is not None and next_final_id in generated_children
            ),
            "future_best_ancestor": any(
                tuple(event["historical_generation_path"][: len(path)]) == path
                for event in future_events
            ),
            "direct_observed_new_best_parent": any(
                int(event["rollout_id"]) == rollout_id
                and event.get("parent_selection_id")
                == row.get("parent_selection_id")
                for event in breakthrough_events
            ),
            "retrospective_observed_only": True,
            "causal_contribution_supported": False,
        }
        for horizon in horizons:
            field = f"dead_end_within_{horizon}_rollouts"
            if rollout_id + horizon > max_rollout_id:
                credit[field] = None
                credit[f"{field}_right_censored"] = True
                continue
            descendants_selected = any(
                rollout_id < later_rollout <= rollout_id + horizon
                and any(
                    tuple(later["historical_lineage_path"][: len(path)]) == path
                    for later in later_rows
                )
                for later_rollout, later_rows in selected_by_rollout.items()
            )
            descendant_breakthrough = any(
                rollout_id <= int(event["rollout_id"]) <= rollout_id + horizon
                and tuple(event["historical_generation_path"][: len(path)]) == path
                for event in breakthrough_events
            )
            credit[field] = not descendants_selected and not descendant_breakthrough
            credit[f"{field}_right_censored"] = False
        output.append(credit)
    return output


def _online_breakthrough_lineage_tables(
    *,
    attempts: Sequence[CanonicalObservedAttempt],
    source_profile_id: str,
    raw_score_direction: str,
) -> dict[str, list[dict[str, Any]]]:
    """Project the complete observed trajectory and retrospective lineage rows."""

    common = {
        "dataset_scope": ONLINE_DATASET_SCOPE,
        "run_id": str(attempts[0].manifest["run_id"]),
        "source_profile_id": source_profile_id,
        "evaluated_profile_id": source_profile_id,
    }
    observed_children: list[dict[str, Any]] = []
    selected_lineage_inputs: list[dict[str, Any]] = []
    for attempt in attempts:
        rollout_id = int(attempt.manifest["rollout_id"])
        batch_id, _selected = _selector_actual(attempt)
        candidate_by_id = {
            str(row["candidate_state_id"]): row for row in attempt.candidates
        }
        children_by_selection: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for ordinal, child in enumerate(attempt.children):
            value = _strict_finite(
                child.get("raw_score"), field="raw_score", nullable=True
            )
            if child.get("raw_score_is_finite") is not (value is not None):
                raise CanonicalSelectorError("raw score finite flag mismatch")
            selection_id = str(child["parent_selection_id"])
            children_by_selection[selection_id].append(child)
            reward, infra_excluded = _fused_child_reward(attempt, child)
            raw_correctness = child.get("correctness")
            correctness = (
                float(raw_correctness)
                if not isinstance(raw_correctness, bool)
                and isinstance(raw_correctness, (int, float))
                and math.isfinite(float(raw_correctness))
                else None
            )
            if correctness is None:
                observation = child.get("numeric_correctness_observation")
                if (
                    isinstance(observation, Mapping)
                    and observation.get("state") == "finite"
                ):
                    raw_observed_correctness = observation.get("value")
                    correctness = (
                        float(raw_observed_correctness)
                        if not isinstance(raw_observed_correctness, bool)
                        and isinstance(raw_observed_correctness, (int, float))
                        and math.isfinite(float(raw_observed_correctness))
                        else None
                    )
            if (
                value is None
                or reward is None
                or reward <= 0.0
                or (correctness is not None and correctness <= 0.0)
                or infra_excluded
            ):
                continue
            parent_id = str(child["parent_state_id"])
            candidate = candidate_by_id.get(parent_id)
            if candidate is None:
                raise CanonicalSelectorError(
                    f"{attempt.path}: observed child parent is absent from candidates"
                )
            path = list(_historical_path(candidate, context=parent_id))
            child_state_id = child.get("child_state_id")
            if (
                isinstance(child_state_id, str)
                and child_state_id
                and child_state_id != path[-1]
            ):
                path.append(child_state_id)
            observed_children.append(
                {
                    **common,
                    "rollout_id": rollout_id,
                    "attempt_uuid": attempt.manifest["attempt_uuid"],
                    "selection_batch_id": batch_id,
                    "source_child_row_index": ordinal,
                    "child_attempt_id": child.get("child_attempt_id"),
                    "parent_selection_id": selection_id,
                    "parent_state_id": parent_id,
                    "child_state_id": child_state_id,
                    "raw_score": value,
                    "sampler_reward": reward,
                    "correctness": correctness,
                    "historical_generation_path": path,
                    "trajectory_eligibility": (
                        "finite_raw_positive_sampler_reward_"
                        "positive_correctness_if_observed_noninfra"
                    ),
                }
            )
        for selector in sorted(
            attempt.selectors, key=lambda row: int(row["selector_slot"])
        ):
            state_id = str(selector["selected_state_id"])
            selection_id = str(selector["parent_selection_id"])
            candidate = candidate_by_id[state_id]
            selected_lineage_inputs.append(
                {
                    **common,
                    "rollout_id": rollout_id,
                    "attempt_uuid": attempt.manifest["attempt_uuid"],
                    "selection_batch_id": batch_id,
                    "selector_slot": int(selector["selector_slot"]),
                    "parent_selection_id": selection_id,
                    "selected_state_id": state_id,
                    "historical_lineage_path": list(
                        _historical_path(candidate, context=state_id)
                    ),
                    "historical_depth": candidate.get("historical_depth"),
                    "quality_branch": candidate.get("quality_branch"),
                    "q_dft": candidate.get("quality_score"),
                    "generated_child_state_ids": [
                        str(child["child_state_id"])
                        for child in children_by_selection[selection_id]
                        if isinstance(child.get("child_state_id"), str)
                        and child.get("child_state_id")
                    ],
                }
            )
    breakthrough_events, final_path = _observed_new_best_events(
        observed_children,
        raw_score_direction=raw_score_direction,
        initial_candidate_rows=attempts[0].candidates,
    )
    lineage_credit = _selected_lineage_credit_rows(
        selected_lineage_inputs,
        breakthrough_events=breakthrough_events,
        final_historical_path=final_path,
        max_rollout_id=max(int(attempt.manifest["rollout_id"]) for attempt in attempts),
    )
    winner_lineage = set(final_path)
    ancestor_recall: list[dict[str, Any]] = []
    for attempt in attempts:
        rollout_id = int(attempt.manifest["rollout_id"])
        batch_id, selected = _selector_actual(attempt)
        retained = [state_id for state_id in selected if state_id in winner_lineage]
        ancestor_recall.append(
            {
                **common,
                "evidence_kind": "online_future_best_ancestor_recall",
                "rollout_id": rollout_id,
                "attempt_uuid": attempt.manifest["attempt_uuid"],
                "selection_batch_id": batch_id,
                "final_observed_winner_state_id": (
                    final_path[-1] if final_path else None
                ),
                "selected_count": len(selected),
                "selected_final_lineage_count": len(retained),
                "selected_final_lineage_fraction": len(retained) / len(selected),
                "selected_final_lineage_state_ids": retained,
                "selected_future_best_ancestor_count": sum(
                    row["future_best_ancestor"] is True
                    for row in lineage_credit
                    if int(row["rollout_id"]) == rollout_id
                ),
                "retrospective_observed_only": True,
            }
        )
    return {
        BREAKTHROUGH_EVENTS_FILE: breakthrough_events,
        SELECTED_LINEAGE_CREDIT_FILE: lineage_credit,
        FUTURE_BEST_ANCESTOR_FILE: ancestor_recall,
    }


def _online_longitudinal_tables(
    *,
    attempts: Sequence[CanonicalObservedAttempt],
    source_profile_id: str,
    total_rollouts: int,
    raw_score_direction: str,
    raw_score_thresholds: Sequence[float],
) -> dict[str, list[dict[str, Any]]]:
    run_id = str(attempts[0].manifest["run_id"])
    selected_by_rollout = {
        int(attempt.manifest["rollout_id"]): set(_selector_actual(attempt)[1])
        for attempt in attempts
    }
    candidate_by_rollout: dict[int, dict[str, Mapping[str, Any]]] = {
        int(attempt.manifest["rollout_id"]): {
            str(row["candidate_state_id"]): row for row in attempt.candidates
        }
        for attempt in attempts
    }
    common = {
        "dataset_scope": ONLINE_DATASET_SCOPE,
        "run_id": run_id,
        "source_profile_id": source_profile_id,
        "evaluated_profile_id": source_profile_id,
    }
    candidate_exact: list[dict[str, Any]] = []
    seen_exact: set[str] = set()
    bundle_by_selection = {
        str(row["parent_selection_id"]): row
        for attempt in attempts
        for row in _online_enrichment_tables(
            attempt=attempt,
            source_profile_id=source_profile_id,
        )[PARENT_BUNDLES_FILE]
    }
    selected_detail_by_rollout = {
        int(attempt.manifest["rollout_id"]): {
            str(row["selected_state_id"]): row for row in attempt.selectors
        }
        for attempt in attempts
    }
    for rollout_id in range(total_rollouts):
        for state_id, row in candidate_by_rollout[rollout_id].items():
            count = row.get("exact_evidence_count")
            if type(count) is not int or count <= 0 or state_id in seen_exact:
                continue
            seen_exact.add(state_id)
            future_selected = next(
                (
                    future
                    for future in range(rollout_id, total_rollouts)
                    if state_id in selected_by_rollout[future]
                ),
                None,
            )
            next_exact_rollout = next(
                (
                    future
                    for future in range(rollout_id + 1, total_rollouts)
                    if (
                        state_id in candidate_by_rollout[future]
                        and type(
                            candidate_by_rollout[future][state_id].get(
                                "exact_evidence_count"
                            )
                        ) is int
                        and int(
                            candidate_by_rollout[future][state_id][
                                "exact_evidence_count"
                            ]
                        ) > count
                    )
                ),
                None,
            )
            next_exact_row = (
                candidate_by_rollout[next_exact_rollout][state_id]
                if next_exact_rollout is not None
                else None
            )
            exact_reselections = [
                future
                for future in range(rollout_id + 1, total_rollouts)
                if state_id in selected_by_rollout[future]
                and (
                    candidate_by_rollout[future].get(state_id, {}).get(
                        "quality_branch"
                    )
                    == OBSERVED_REUSE
                )
            ]
            next_exact_reselection_rollout = (
                exact_reselections[0] if exact_reselections else None
            )
            next_exact_selector = (
                selected_detail_by_rollout[next_exact_reselection_rollout][state_id]
                if next_exact_reselection_rollout is not None
                else None
            )
            first_selector = selected_detail_by_rollout[rollout_id].get(state_id)
            first_bundle = (
                bundle_by_selection.get(str(first_selector["parent_selection_id"]))
                if first_selector is not None
                else None
            )
            next_bundle = (
                bundle_by_selection.get(str(next_exact_selector["parent_selection_id"]))
                if next_exact_selector is not None
                else None
            )
            first_outcome = (
                first_bundle.get("sampler_reward_mean")
                if first_bundle is not None
                else None
            )
            next_outcome = (
                next_bundle.get("sampler_reward_mean")
                if next_bundle is not None
                else None
            )
            candidate_exact.append(
                {
                    **common,
                    "evidence_kind": "online_candidate_exact_evidence_trajectory",
                    "rollout_id": rollout_id,
                    "candidate_state_id": state_id,
                    "first_exact_count": count,
                    "first_exact_tail_mean": row.get("exact_tail_mean"),
                    "first_exact_q_dft": row.get("quality_score"),
                    "selected_at_first_exact": state_id in selected_by_rollout[rollout_id],
                    "ever_selected_at_or_after_first_exact": future_selected is not None,
                    "first_reselection_rollout_id": future_selected,
                    "reselection_delay": (
                        future_selected - rollout_id if future_selected is not None else None
                    ),
                    "has_next_exact_observation": next_exact_row is not None,
                    "next_exact_observation_rollout_id": next_exact_rollout,
                    "next_exact_count": (
                        next_exact_row.get("exact_evidence_count")
                        if next_exact_row is not None
                        else None
                    ),
                    "next_exact_tail_mean": (
                        next_exact_row.get("exact_tail_mean")
                        if next_exact_row is not None
                        else None
                    ),
                    "next_exact_q_dft": (
                        next_exact_row.get("quality_score")
                        if next_exact_row is not None
                        else None
                    ),
                    "first_to_next_exact_delta": (
                        float(next_exact_row["exact_tail_mean"])
                        - float(row["exact_tail_mean"])
                        if next_exact_row is not None
                        else None
                    ),
                    "next_exact_observation_censored": next_exact_row is None,
                    "has_later_exact_reselection": (
                        next_exact_reselection_rollout is not None
                    ),
                    "next_exact_reselection_rollout_id": (
                        next_exact_reselection_rollout
                    ),
                    "exact_reselection_censored": (
                        next_exact_reselection_rollout is None
                    ),
                    "first_exact_selected_outcome": first_outcome,
                    "next_exact_reselection_outcome": next_outcome,
                    "first_to_next_reselection_outcome_delta": (
                        float(next_outcome) - float(first_outcome)
                        if first_outcome is not None and next_outcome is not None
                        else None
                    ),
                    "candidate_association_outcome_field": "sampler_reward_mean",
                    "selection_conditioned": True,
                    "winner_curse_is_causal": False,
                }
            )

    sensitivity: list[dict[str, Any]] = []
    sensitivity_candidates: list[dict[str, Any]] = []
    for attempt in attempts:
        rollout_id = int(attempt.manifest["rollout_id"])
        batch_id, actual_selected = _selector_actual(attempt)
        summary_rows, candidate_rows = _frontier_prior_sensitivity_rows(
            candidates=attempt.candidates,
            k=int(attempt.manifest["k"]),
            actual_selected_state_ids=actual_selected,
            common=common,
            rollout_id=rollout_id,
            attempt_uuid=str(attempt.manifest["attempt_uuid"]),
            selection_batch_id=batch_id,
        )
        sensitivity.extend(summary_rows)
        sensitivity_candidates.extend(candidate_rows)

    breakthrough_lineage = _online_breakthrough_lineage_tables(
        attempts=attempts,
        source_profile_id=source_profile_id,
        raw_score_direction=raw_score_direction,
    )

    normalized_thresholds = tuple(
        _strict_finite(value, field="raw_score_threshold")
        for value in raw_score_thresholds
    )
    if not normalized_thresholds or any(value is None for value in normalized_thresholds):
        raise CanonicalSelectorError(
            "subtree raw-score decay requires at least one finite raw-score threshold"
        )
    raw_decay: list[dict[str, Any]] = []
    bundle_rows = [
        row
        for attempt in attempts
        for row in _online_enrichment_tables(
            attempt=attempt,
            source_profile_id=source_profile_id,
        )[PARENT_BUNDLES_FILE]
    ]
    for depth in (4, 8, 12, 16, 20, 24, 28, 32, 36, 40):
        subtree_state: dict[tuple[str, ...], dict[str, Any]] = {}
        crossed_by_threshold: dict[tuple[tuple[str, ...], int], bool] = {}
        for row in sorted(
            bundle_rows,
            key=lambda item: (
                int(item["rollout_id"]),
                int(item["selector_slot"]),
                str(item["parent_selection_id"]),
            ),
        ):
            path = tuple(row["historical_lineage_path"])
            canonical_path = (PROBLEM_ROOT_ID, *path)
            subtree_key = canonical_path[: min(depth + 1, len(canonical_path))]
            state = subtree_state.setdefault(
                subtree_key, {"count": 0, "best": None}
            )
            raw_outcome = (
                row.get("raw_score_min")
                if raw_score_direction == "minimize"
                else row.get("raw_score_max")
            )
            outcome = _strict_finite(
                raw_outcome,
                field=(
                    "parent_bundle.raw_score_min"
                    if raw_score_direction == "minimize"
                    else "parent_bundle.raw_score_max"
                ),
                nullable=True,
            )
            previous_best = state["best"]
            new_best = (
                (
                    previous_best is None
                    or outcome < previous_best
                    if raw_score_direction == "minimize"
                    else previous_best is None or outcome > previous_best
                )
                if outcome is not None
                else None
            )
            delta = (
                (
                    (previous_best - outcome)
                    if raw_score_direction == "minimize"
                    else (outcome - previous_best)
                )
                if new_best and previous_best is not None
                else None
            )
            state["count"] += 1
            for threshold_index, threshold_value in enumerate(normalized_thresholds):
                assert threshold_value is not None
                crosses = (
                    outcome <= threshold_value
                    if outcome is not None and raw_score_direction == "minimize"
                    else outcome >= threshold_value
                    if outcome is not None
                    else None
                )
                crossing_key = (subtree_key, threshold_index)
                previously_crossed = crossed_by_threshold.get(crossing_key, False)
                raw_decay.append(
                    {
                        **common,
                        "evidence_kind": "online_subtree_raw_score_decay",
                        "rollout_id": row["rollout_id"],
                        "parent_selection_id": row["parent_selection_id"],
                        "parent_state_id": row["parent_state_id"],
                        "subtree_depth": depth,
                        "subtree_key": list(subtree_key),
                        "position_in_subtree": state["count"],
                        "raw_score_direction": raw_score_direction,
                        "direction_best_raw": outcome,
                        "threshold_index": threshold_index,
                        "threshold_source": "configured_raw_score_threshold",
                        "threshold_basis_available": True,
                        "threshold": threshold_value,
                        "crosses_threshold": crosses,
                        "new_crossing": (
                            crosses and not previously_crossed
                            if crosses is not None
                            else None
                        ),
                        "previous_subtree_best_raw": previous_best,
                        "new_subtree_best": new_best,
                        "delta_subtree_best_improvement": delta,
                        "selection_conditioned": True,
                        "causal_decay_supported": False,
                    }
                )
                if crosses:
                    crossed_by_threshold[crossing_key] = True
            if outcome is not None and new_best:
                state["best"] = outcome
    fingerprint_payload = _online_run_fingerprint_payload(
        attempts=attempts,
        source_profile_id=source_profile_id,
        total_rollouts=total_rollouts,
    )
    fingerprint = [{
        **common,
        "evidence_kind": "online_run_fingerprint",
        "fingerprint": "sha256:" + __import__("hashlib").sha256(
            canonical_json_bytes(fingerprint_payload)
        ).hexdigest(),
        **fingerprint_payload,
    }]
    return {
        CANDIDATE_EXACT_EVIDENCE_TRAJECTORY_FILE: candidate_exact,
        FRONTIER_PRIOR_SENSITIVITY_FILE: sensitivity,
        FRONTIER_PRIOR_CANDIDATE_SENSITIVITY_FILE: sensitivity_candidates,
        FUTURE_BEST_ANCESTOR_FILE: breakthrough_lineage[FUTURE_BEST_ANCESTOR_FILE],
        SELECTED_LINEAGE_CREDIT_FILE: breakthrough_lineage[SELECTED_LINEAGE_CREDIT_FILE],
        BREAKTHROUGH_EVENTS_FILE: breakthrough_lineage[BREAKTHROUGH_EVENTS_FILE],
        SUBTREE_RAW_SCORE_DECAY_FILE: raw_decay,
        RUN_FINGERPRINT_FILE: fingerprint,
    }


def _candidate_fate_rows(
    *,
    run_id: str,
    source_profile_id: str,
    total_rollouts: int,
    k: int,
    raw_score_direction: str,
    candidate_rows_by_rollout: Mapping[int, Sequence[Mapping[str, Any]]],
    selection_rows_by_rollout: Mapping[int, Sequence[Mapping[str, Any]]],
    attempt_identity_by_rollout: Mapping[int, tuple[str, str]],
    bundle_by_selection: Mapping[str, Mapping[str, Any]],
    lookahead_rollouts: int = 10,
) -> list[dict[str, Any]]:
    """Return observed K+1..M candidate fates from normalized projections.

    The helper is deliberately policy-agnostic and side-effect free.  It
    measures only later selections in the observed execution and explicitly
    distinguishes a complete no-event window from right-censoring at the run
    horizon.
    """

    if raw_score_direction not in {"minimize", "maximize"}:
        raise CanonicalSelectorError("candidate fate raw-score direction invalid")
    if total_rollouts <= 0 or k <= 0 or lookahead_rollouts <= 0:
        raise CanonicalSelectorError("candidate fate horizon/K/lookahead must be positive")
    expected_rollouts = set(range(total_rollouts))
    if (
        set(candidate_rows_by_rollout) != expected_rollouts
        or set(selection_rows_by_rollout) != expected_rollouts
        or set(attempt_identity_by_rollout) != expected_rollouts
    ):
        raise CanonicalSelectorError("candidate fate rollout grid is incomplete")

    candidates_by_rollout: dict[int, dict[str, Mapping[str, Any]]] = {}
    selections_by_rollout: dict[int, dict[str, Mapping[str, Any]]] = {}
    for rollout_id in range(total_rollouts):
        candidate_index: dict[str, Mapping[str, Any]] = {}
        for row in candidate_rows_by_rollout[rollout_id]:
            state_id = _nonempty(
                row.get("candidate_state_id"), field="candidate_state_id"
            )
            if state_id in candidate_index:
                raise CanonicalSelectorError("candidate fate candidate identity duplicated")
            candidate_index[state_id] = row
        selection_index: dict[str, Mapping[str, Any]] = {}
        slots: set[int] = set()
        for row in selection_rows_by_rollout[rollout_id]:
            state_id = _nonempty(
                row.get("selected_state_id"), field="selected_state_id"
            )
            slot = _exact_int(row.get("selector_slot"), field="selector_slot")
            if state_id in selection_index or slot in slots:
                raise CanonicalSelectorError("candidate fate selection identity duplicated")
            if state_id not in candidate_index:
                raise CanonicalSelectorError(
                    "candidate fate selection references unknown candidate"
                )
            slots.add(slot)
            selection_index[state_id] = row
        candidates_by_rollout[rollout_id] = candidate_index
        selections_by_rollout[rollout_id] = selection_index

    result: list[dict[str, Any]] = []
    for rollout_id in range(total_rollouts):
        attempt_uuid, batch_id = attempt_identity_by_rollout[rollout_id]
        for state_id, row in candidates_by_rollout[rollout_id].items():
            if row.get("in_candidate_pool") is not True:
                continue
            rank = row.get("source_rank")
            if type(rank) is not int or rank <= k:
                continue
            observed_stop = min(
                total_rollouts, rollout_id + lookahead_rollouts + 1
            )
            observed_future_rollouts = list(range(rollout_id + 1, observed_stop))
            realized = [
                future
                for future in observed_future_rollouts
                if state_id in selections_by_rollout[future]
            ]
            later = realized[0] if realized else None
            followup_complete = len(observed_future_rollouts) == lookahead_rollouts
            lookahead_censored = later is None and not followup_complete
            later_selector = (
                selections_by_rollout[later][state_id]
                if later is not None
                else None
            )
            later_bundle = (
                bundle_by_selection.get(str(later_selector["parent_selection_id"]))
                if later_selector is not None
                else None
            )
            result.append(
                {
                    **_common_row(
                        dataset_scope=ONLINE_DATASET_SCOPE,
                        evidence_kind="online_candidate_fate",
                        run_id=run_id,
                        source_profile_id=source_profile_id,
                        evaluated_profile_id=source_profile_id,
                    ),
                    "rollout_id": rollout_id,
                    "attempt_uuid": attempt_uuid,
                    "selection_batch_id": batch_id,
                    "candidate_state_id": state_id,
                    "source_rank": rank,
                    "canonical_pool_rank": row.get("pool_rank"),
                    "candidate_program_id": row.get("candidate_program_id"),
                    "candidate_rank_state_value": row.get("rank_state_value"),
                    "candidate_selected_at_same_rollout": (
                        state_id in selections_by_rollout[rollout_id]
                    ),
                    "fate_cohort": "source_rank_k_plus_1_through_pool",
                    "lookahead_rollouts": lookahead_rollouts,
                    "observed_lookahead_rollouts": len(observed_future_rollouts),
                    "followup_complete": followup_complete,
                    "lookahead_censored": lookahead_censored,
                    "later_selected": later is not None,
                    "later_selection_status": (
                        "realized"
                        if later is not None
                        else "right_censored"
                        if lookahead_censored
                        else "not_selected_within_complete_window"
                    ),
                    "first_later_selected_rollout_id": later,
                    "selection_delay_rollouts": (
                        later - rollout_id if later is not None else None
                    ),
                    "first_later_selected_slot": (
                        later_selector.get("selector_slot")
                        if later_selector is not None
                        else None
                    ),
                    "first_later_parent_selection_id": (
                        later_selector.get("parent_selection_id")
                        if later_selector is not None
                        else None
                    ),
                    "num_later_selections_within_lookahead": len(realized),
                    "candidate_present_in_later_candidate_table": (
                        state_id in candidates_by_rollout[later]
                        if later is not None
                        else None
                    ),
                    "candidate_present_through_observed_lookahead": all(
                        state_id in candidates_by_rollout[future]
                        for future in observed_future_rollouts
                    ),
                    "last_observed_candidate_rollout_id": next(
                        (
                            future
                            for future in reversed(observed_future_rollouts)
                            if state_id in candidates_by_rollout[future]
                        ),
                        None,
                    ),
                    "later_bundle_finite_reward_count": (
                        later_bundle.get("finite_reward_count")
                        if later_bundle is not None
                        else None
                    ),
                    "later_bundle_sampler_reward_max": (
                        later_bundle.get("sampler_reward_max")
                        if later_bundle is not None
                        else None
                    ),
                    "later_bundle_direction_best_raw": (
                        (
                            later_bundle.get("raw_score_min")
                            if raw_score_direction == "minimize"
                            else later_bundle.get("raw_score_max")
                        )
                        if later_bundle is not None
                        else None
                    ),
                    "earliest_later_selection_rule": "earliest_within_lookahead",
                    "selection_bias_warning": True,
                    "time_shift_warning": True,
                }
            )
    return result


def _critical_online_rows(
    *,
    run_id: str,
    source_profile_id: str,
    thresholds: Sequence[float],
    direction: str,
    outcomes: Sequence[dict[str, Any]],
    attempts: Sequence[CanonicalObservedAttempt],
) -> list[dict[str, Any]]:
    generation_by_child: dict[str, dict[str, Any]] = {}
    selected_by_rollout: dict[int, set[str]] = {}
    batch_by_rollout: dict[int, str] = {}
    initial_ids: tuple[str, ...] | None = None
    for attempt in attempts:
        rollout_id = int(attempt.manifest["rollout_id"])
        batch_id, selected = _selector_actual(attempt)
        selected_by_rollout[rollout_id] = set(selected)
        batch_by_rollout[rollout_id] = batch_id
        current_initial_ids = _initial_state_ids(attempt)
        if initial_ids is None:
            initial_ids = current_initial_ids
        elif current_initial_ids != initial_ids:
            raise CanonicalSelectorError(f"{attempt.path}: initial roots changed within run")
        parent_selection_ids = {
            _nonempty(row.get("parent_selection_id"), field="parent_selection_id")
            for row in attempt.selectors
        }
        child_attempt_ids = {
            _nonempty(row.get("child_attempt_id"), field="child_attempt_id")
            for row in attempt.children
        }
        if {
            str(row["parent_selection_id"])
            for row in attempt.runtime.parent_selections
        } != parent_selection_ids:
            raise CanonicalSelectorError(
                f"{attempt.path}: canonical parent-selection projection mismatch"
            )
        if {
            str(row["child_attempt_id"])
            for row in attempt.runtime.child_attempts
        } != child_attempt_ids:
            raise CanonicalSelectorError(
                f"{attempt.path}: canonical child-attempt projection mismatch"
            )
        for canonical_edge in attempt.runtime.generation_edges:
            child_id = _nonempty(
                canonical_edge.get("child_state_id"),
                field="generation child_state_id",
            )
            parent_id = _nonempty(
                canonical_edge.get("parent_state_id"),
                field="generation parent_state_id",
            )
            edge = {
                "child_state_id": child_id,
                "parent_state_id": parent_id,
                "generation_rollout_id": rollout_id,
            }
            if child_id in generation_by_child:
                raise CanonicalSelectorError(f"duplicate generation identity: {child_id}")
            generation_by_child[child_id] = edge
    assert initial_ids is not None
    initial_id_set = set(initial_ids)
    output: list[dict[str, Any]] = []
    for threshold_index, threshold in enumerate(thresholds):
        qualifying = [
            row
            for row in outcomes
            if row["observed_best_raw_score"] is not None
            and (
                row["observed_best_raw_score"] <= threshold
                if direction == "minimize"
                else row["observed_best_raw_score"] >= threshold
            )
        ]
        event = min(qualifying, key=lambda row: int(row["rollout_id"])) if qualifying else None
        chain: list[dict[str, Any]] = []
        chain_status: str | None = None
        terminal_state_id: str | None = None
        unresolved_state_id: str | None = None
        unavailable_reason: str | None = "no_threshold_event" if event is None else None
        if event is not None and (
            not isinstance(event.get("child_state_id"), str)
            or not event.get("child_state_id")
        ):
            chain_status = "missing_event_identity"
            unavailable_reason = "missing_child_state_id"
        elif event is not None and (
            not isinstance(event.get("parent_state_id"), str)
            or not event.get("parent_state_id")
        ):
            chain_status = "missing_event_identity"
            unavailable_reason = "missing_parent_state_id"
            unresolved_state_id = str(event.get("child_state_id"))
        elif event is not None:
            cursor = str(event["child_state_id"])
            seen: set[str] = set()
            previous_rollout: int | None = None
            while cursor:
                if cursor in seen:
                    chain_status = "cycle"
                    unresolved_state_id = cursor
                    break
                seen.add(cursor)
                edge = generation_by_child.get(cursor)
                if edge is None:
                    chain_status = "missing_generation_record"
                    unresolved_state_id = cursor
                    break
                generation_rollout = int(edge["generation_rollout_id"])
                if previous_rollout is None and generation_rollout != int(
                    event["rollout_id"]
                ):
                    raise CanonicalSelectorError(
                        "winning child generation rollout disagrees with outcome event"
                    )
                if previous_rollout is not None and generation_rollout >= previous_rollout:
                    raise CanonicalSelectorError("generation chain rollout order is not decreasing")
                chain.append(dict(edge))
                previous_rollout = generation_rollout
                parent_id = str(edge["parent_state_id"])
                if parent_id in initial_id_set:
                    chain_status = "complete_to_initial"
                    terminal_state_id = parent_id
                    break
                cursor = parent_id
            if chain and chain[0]["parent_state_id"] != event["parent_state_id"]:
                raise CanonicalSelectorError("threshold event parent identity mismatch")
            if chain_status != "complete_to_initial":
                unavailable_reason = chain_status
        retained = 0
        first_missing: dict[str, Any] | None = None
        if chain_status == "complete_to_initial":
            for edge in chain:
                generation_rollout = int(edge["generation_rollout_id"])
                if edge["parent_state_id"] in selected_by_rollout.get(generation_rollout, set()) and first_missing is None:
                    retained += 1
                elif first_missing is None:
                    first_missing = edge
        output.append(
            {
                **_common_row(
                    dataset_scope=ONLINE_DATASET_SCOPE,
                    evidence_kind="online_threshold_event",
                    run_id=run_id,
                    source_profile_id=source_profile_id,
                    evaluated_profile_id=source_profile_id,
                ),
                "threshold_index": threshold_index,
                "threshold": threshold,
                "raw_score_direction": direction,
                "event_found": event is not None,
                "event_rollout_id": event.get("rollout_id") if event else None,
                "event_raw_score": event.get("observed_best_raw_score") if event else None,
                "event_attempt_uuid": event.get("attempt_uuid") if event else None,
                "event_selection_batch_id": (
                    batch_by_rollout.get(int(event["rollout_id"])) if event else None
                ),
                "event_child_attempt_id": event.get("winning_child_attempt_id") if event else None,
                "source_child_row_index": event.get("source_child_row_index") if event else None,
                "event_child_state_id": event.get("child_state_id") if event else None,
                "event_parent_state_id": event.get("parent_state_id") if event else None,
                "generation_chain_edges": chain,
                "lineage_auditable": chain_status == "complete_to_initial",
                "unavailable_reason": unavailable_reason,
                "source_chain_status": chain_status,
                "terminal_state_id": terminal_state_id,
                "first_unresolved_state_id": unresolved_state_id,
                "generation_edge_count": len(chain),
                "prefix_retained_edge_count": retained,
                "complete_generation_chain_preserved": (
                    first_missing is None if chain_status == "complete_to_initial" else None
                ),
                "first_missing_rollout_id": (
                    first_missing.get("generation_rollout_id") if first_missing else None
                ),
                "first_missing_parent_state_id": first_missing.get("parent_state_id") if first_missing else None,
                "parity_basis": "online_public_api_recompute",
                "counterfactual_tree_growth_supported": False,
            }
        )
    return output


def _puct_online_profile(
    attempt: PuctObservedAttempt, *, total_rollouts: int
) -> dict[str, Any]:
    if attempt.manifest.get("parent_selector") == "lc_puct":
        raise CanonicalSelectorError("LC-PUCT uses shared Max allocation; use the V2 search-tree view for observed selection. Baseline PUCT audit is not applicable.")

    contract = attempt.canonical.contract
    manifest = attempt.manifest
    required = {
        "selector_family": "canonical_puct",
        "write_completion_status": "complete",
        "pending_state": "drained_clean",
        "selection_batch_count": 1,
        "candidate_pool_policy": "full_source",
        "allocation_trace_scope": "winner_only",
    }
    for field, expected in required.items():
        if manifest.get(field) != expected:
            raise CanonicalSelectorError(
                f"{attempt.path}: PUCT manifest {field} mismatch"
            )
    return canonical_puct_profile(
        {
            "dataset_scope": ONLINE_DATASET_SCOPE,
            "profile_kind": "puct_observed_source_and_evaluated",
            "selector_family": contract.selector_family,
            "selector_schema_version": contract.selector_schema_version,
            "allocation_type": contract.allocation_type,
            "lineage_policy": contract.lineage_policy,
            "allocation_trace_scope": contract.allocation_trace_scope,
            "requested_parent_count": contract.requested_parent_count,
            "sampling_count": contract.sampling_count,
            "candidate_pool_policy": contract.candidate_pool_policy,
            "puct_c": contract.puct_c,
            "q_formula_id": contract.q_formula_id,
            "prior_formula_id": contract.prior_formula_id,
            "scale_formula_id": contract.scale_formula_id,
            "score_formula_id": contract.score_formula_id,
            "sort_formula_id": contract.sort_formula_id,
            "value_span_floor": contract.value_span_floor,
            "runtime_update_component_id": contract.runtime_update_component_id,
            "total_rollouts": total_rollouts,
        }
    )


def _puct_registry(
    profiles: Mapping[str, tuple[str, Mapping[str, Any]]],
    runs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    return {
        "schema_version": "canonical_selector_puct_run_registry_v1",
        "payload_contract_id": PUCT_ONLINE_PAYLOAD_CONTRACT_ID,
        "profiles": [
            {
                "profile_id": identifier,
                "display_label": label,
                "canonical_profile": canonical_puct_profile(profile),
            }
            for identifier, (label, profile) in sorted(profiles.items())
        ],
        "runs": sorted(
            (dict(row) for row in runs), key=lambda row: str(row["run_id"])
        ),
    }


def _puct_decision_oracle(attempt: PuctObservedAttempt) -> dict[str, Any]:
    """Recompute one PUCT decision from generic source facts only."""

    evidence = attempt.canonical
    candidates = sorted(evidence.candidates, key=lambda row: row.archive_index)
    if not candidates:
        raise CanonicalSelectorError(f"{attempt.path}: empty PUCT candidate source")
    if [row.archive_index for row in candidates] != list(range(len(candidates))):
        raise CanonicalSelectorError(
            f"{attempt.path}: PUCT archive indices are not contiguous"
        )
    prior_denominator = len(candidates) * (len(candidates) + 1) / 2.0
    expected_prior_multiset = sorted(
        rank / prior_denominator for rank in range(1, len(candidates) + 1)
    )
    observed_prior_multiset = sorted(row.rank_prior for row in candidates)
    prior_multiset_pass = all(
        pure_relative_close(observed, expected)
        for observed, expected in zip(
            observed_prior_multiset, expected_prior_multiset, strict=True
        )
    )
    priors_by_value: dict[float, list[float]] = defaultdict(list)
    for row in candidates:
        priors_by_value[row.state_value].append(row.rank_prior)
    prior_order_pass = all(
        min(priors_by_value[higher]) > max(priors_by_value[lower])
        for higher, lower in zip(
            sorted(priors_by_value, reverse=True),
            sorted(priors_by_value, reverse=True)[1:],
            strict=False,
        )
    )
    prior_pass = prior_multiset_pass and prior_order_pass
    scale_candidates = [row.state_value for row in candidates if not row.is_initial_state]
    scale_scope = "non_initial_if_available"
    if not scale_candidates:
        scale_candidates = [row.state_value for row in candidates]
        scale_scope = "all_states"
    scale = max(max(scale_candidates) - min(scale_candidates), 1e-6)
    sqrt_total = math.sqrt(1.0 + evidence.batch.puct_total_count)
    expected: dict[str, dict[str, Any]] = {}
    for row in candidates:
        prior = row.rank_prior
        q = row.puct_m if row.puct_m is not None else row.state_value
        q_source = (
            "parent_best_child"
            if row.puct_m is not None
            else "state_value_fallback"
        )
        bonus = (
            evidence.contract.puct_c
            * scale
            * float(prior)
            * sqrt_total
            / (1.0 + row.visit_count)
        )
        expected[row.state_id] = {
            "candidate_snapshot_id": row.candidate_snapshot_id,
            "archive_index": row.archive_index,
            "state_value": row.state_value,
            "puct_q": q,
            "q_source": q_source,
            "rank_prior": float(prior),
            "puct_bonus": bonus,
            "selection_score": q + bonus,
        }
    expected_order = sorted(
        expected,
        key=lambda state_id: (
            -float(expected[state_id]["selection_score"]),
            -float(expected[state_id]["state_value"]),
            int(expected[state_id]["archive_index"]),
        ),
    )
    expected_ranks = {
        state_id: rank for rank, state_id in enumerate(expected_order, start=1)
    }
    tie_sizes: dict[tuple[float, float], int] = defaultdict(int)
    for state_id in expected_order:
        key = (
            float(expected[state_id]["selection_score"]),
            float(expected[state_id]["state_value"]),
        )
        tie_sizes[key] += 1
    requested = evidence.batch.requested_parent_count
    if evidence.contract.allocation_type == "ranked_topk":
        expected_selected = expected_order[:requested]
    else:
        by_id = {row.state_id: row for row in candidates}
        expected_selected = []
        for state_id in expected_order:
            path = set(by_id[state_id].historical_lineage_path)
            if any(
                selected in path
                or state_id in set(by_id[selected].historical_lineage_path)
                for selected in expected_selected
            ):
                continue
            expected_selected.append(state_id)
            if len(expected_selected) >= requested:
                break
    formula_pass = all(
        pure_relative_close(row.puct_q, expected[row.state_id]["puct_q"])
        and row.q_source == expected[row.state_id]["q_source"]
        and pure_relative_close(row.puct_bonus, expected[row.state_id]["puct_bonus"])
        and pure_relative_close(
            row.selection_score, expected[row.state_id]["selection_score"]
        )
        for row in candidates
    )
    rank_pass = all(
        row.source_rank == expected_ranks[row.state_id]
        and row.tie_group_size
        == tie_sizes[(row.selection_score, row.state_value)]
        for row in candidates
    )
    actual_selected = list(evidence.selected_state_ids)
    selection_pass = actual_selected == expected_selected
    allocation_pass = [row.candidate_state_id for row in evidence.allocation_steps] == (
        expected_selected
    ) and all(row.selected_at_slot for row in evidence.allocation_steps)
    shortfall_reason: str | None = None
    if len(expected_selected) < requested:
        if (
            evidence.contract.allocation_type == "ranked_greedy_hard_lineage"
            and len(expected_selected) < min(requested, len(candidates))
        ):
            shortfall_reason = "lineage_exhausted"
        else:
            shortfall_reason = "candidate_pool_exhausted"
    cardinality_pass = (
        evidence.batch.actual_selected_parent_count == len(expected_selected)
        and len(evidence.parent_selections) == len(expected_selected)
        and len(evidence.allocation_steps) == len(expected_selected)
        and evidence.batch.selection_shortfall_reason == shortfall_reason
    )
    scale_pass = (
        evidence.batch.puct_scale_scope == scale_scope
        and pure_relative_close(evidence.batch.puct_scale_value, scale)
    )
    return {
        "expected": expected,
        "expected_ranks": expected_ranks,
        "expected_selected_state_ids": expected_selected,
        "formula_pass": formula_pass,
        "prior_pass": prior_pass,
        "rank_pass": rank_pass,
        "scale_pass": scale_pass,
        "selection_pass": selection_pass,
        "allocation_pass": allocation_pass,
        "cardinality_pass": cardinality_pass,
        "status": (
            "passed"
            if all(
                (
                    formula_pass,
                    prior_pass,
                    rank_pass,
                    scale_pass,
                    selection_pass,
                    allocation_pass,
                    cardinality_pass,
                )
            )
            else "failed"
        ),
    }


def _derive_puct_online_resolved(
    args: argparse.Namespace,
    *,
    resolved: Sequence[tuple[RunSpec, Path, tuple[Path, ...]]],
) -> DerivedData:
    tables: dict[str, list[dict[str, Any]]] = {
        basename: []
        for basename in PUCT_ONLINE_V4_PAYLOAD_SCHEMAS
        if basename not in {RUN_REGISTRY_FILE, SUMMARY_FILE}
    }
    profiles: dict[str, tuple[str, Mapping[str, Any]]] = {}
    run_rows: list[dict[str, Any]] = []

    for spec, _root, attempt_paths in resolved:
        attempts = [
            load_observed_attempt(path, run_label=spec.label)
            for path in attempt_paths
        ]
        if not all(isinstance(attempt, PuctObservedAttempt) for attempt in attempts):
            raise CanonicalSelectorError(
                "canonical PUCT v4 derive cannot mix selector families"
            )
        puct_attempts = [attempt for attempt in attempts if isinstance(attempt, PuctObservedAttempt)]
        profile = _puct_online_profile(
            puct_attempts[0], total_rollouts=args.total_rollouts
        )
        identifier = puct_profile_id(profile)
        previous = profiles.get(identifier)
        if previous is None:
            profiles[identifier] = (spec.label, profile)
        elif previous[1] != profile:
            raise CanonicalSelectorError("PUCT profile identity collision")
        for attempt in puct_attempts:
            if _puct_online_profile(
                attempt, total_rollouts=args.total_rollouts
            ) != profile:
                raise CanonicalSelectorError(
                    f"run {spec.label} changes canonical PUCT profile"
                )

        all_state_facts = [
            row for attempt in puct_attempts for row in attempt.runtime.state_facts
        ]
        all_parents = [
            row
            for attempt in puct_attempts
            for row in attempt.runtime.parent_selections
        ]
        all_children = [
            row for attempt in puct_attempts for row in attempt.runtime.child_attempts
        ]
        all_events = [
            row for attempt in puct_attempts for row in attempt.runtime.sampler_events
        ]
        try:
            validate_run_state_evidence(
                state_facts=all_state_facts,
                child_attempts=all_children,
            )
            validate_run_subject_foreign_keys(
                parent_selections=all_parents,
                child_attempts=all_children,
                sampler_events=all_events,
            )
        except EvidenceAdapterError as exc:
            raise CanonicalSelectorError(str(exc)) from exc

        run_id = puct_attempts[0].canonical.identity.run_id
        best_raw_score: float | None = None
        run_source_batches: list[dict[str, Any]] = []
        run_source_candidates: list[dict[str, Any]] = []
        run_child_count = 0
        run_selected_count = 0
        for attempt in puct_attempts:
            evidence = attempt.canonical
            identity = evidence.identity
            if identity.run_id != run_id:
                raise CanonicalSelectorError(f"run {spec.label} changes run_id")
            expected_children = (
                evidence.batch.actual_selected_parent_count
                * evidence.batch.sampling_count
            )
            if len(attempt.runtime.child_attempts) != expected_children:
                raise CanonicalSelectorError(
                    f"{attempt.path}: PUCT child cardinality mismatch"
                )
            oracle = _puct_decision_oracle(attempt)
            if oracle["status"] != "passed":
                raise CanonicalSelectorError(
                    f"{attempt.path}: PUCT source decision parity failed"
                )
            base = {
                "dataset_scope": ONLINE_DATASET_SCOPE,
                "evidence_kind": "puct_observed_execution",
                "run_label": spec.label,
                "run_id": identity.run_id,
                "rollout_id": identity.rollout_id,
                "attempt_uuid": identity.attempt_uuid,
                "selection_batch_id": identity.selection_batch_id,
                "profile_id": identifier,
            }
            contract = evidence.contract
            batch_row = {
                **base,
                "call_index": evidence.batch.call_index,
                "selector_family": contract.selector_family,
                "selector_schema_version": contract.selector_schema_version,
                "allocation_type": contract.allocation_type,
                "lineage_policy": contract.lineage_policy,
                "allocation_trace_scope": contract.allocation_trace_scope,
                "requested_parent_count": evidence.batch.requested_parent_count,
                "actual_selected_parent_count": (
                    evidence.batch.actual_selected_parent_count
                ),
                "sampling_count": evidence.batch.sampling_count,
                "candidate_source_count": evidence.batch.candidate_source_count,
                "candidate_pool_count": evidence.batch.candidate_pool_count,
                "candidate_pool_policy": contract.candidate_pool_policy,
                "selection_shortfall_reason": (
                    evidence.batch.selection_shortfall_reason
                ),
                "puct_c": contract.puct_c,
                "total_count_T": evidence.batch.puct_total_count,
                "scale_scope": evidence.batch.puct_scale_scope,
                "scale_value": evidence.batch.puct_scale_value,
                "q_formula_id": contract.q_formula_id,
                "prior_formula_id": contract.prior_formula_id,
                "scale_formula_id": contract.scale_formula_id,
                "score_formula_id": contract.score_formula_id,
                "sort_formula_id": contract.sort_formula_id,
                "value_span_floor": contract.value_span_floor,
                "candidate_source_component_id": (
                    contract.candidate_source_component_id
                ),
                "quality_component_id": contract.quality_component_id,
                "pool_policy_component_id": contract.pool_policy_component_id,
                "allocation_component_id": contract.allocation_component_id,
                "runtime_update_component_id": (
                    contract.runtime_update_component_id
                ),
                "typed_extensions": list(evidence.batch.typed_extensions),
            }
            tables[SOURCE_SELECTION_BATCHES_FILE].append(batch_row)
            run_source_batches.append(batch_row)

            expected_selected = list(oracle["expected_selected_state_ids"])
            actual_selected = list(evidence.selected_state_ids)
            tables[SELECTION_PARITY_FILE].append(
                {
                    **base,
                    "formula_pass": oracle["formula_pass"],
                    "prior_pass": oracle["prior_pass"],
                    "rank_pass": oracle["rank_pass"],
                    "scale_pass": oracle["scale_pass"],
                    "selection_pass": oracle["selection_pass"],
                    "allocation_pass": oracle["allocation_pass"],
                    "cardinality_pass": oracle["cardinality_pass"],
                    "status": oracle["status"],
                }
            )
            tables[SELECTION_SETS_FILE].append(
                {
                    **base,
                    "requested_parent_count": evidence.batch.requested_parent_count,
                    "actual_selected_parent_count": len(actual_selected),
                    "actual_selected_state_ids": actual_selected,
                    "expected_selected_state_ids": expected_selected,
                    "selection_shortfall_reason": (
                        evidence.batch.selection_shortfall_reason
                    ),
                }
            )
            expected_slot = {
                state_id: slot for slot, state_id in enumerate(expected_selected)
            }
            selected_ids = set(actual_selected)
            candidate_by_id = {row.state_id: row for row in evidence.candidates}
            child_count_by_parent = defaultdict(int)
            for candidate in evidence.candidates:
                expected_row = oracle["expected"][candidate.state_id]
                source_row = {
                    **base,
                    "candidate_snapshot_id": candidate.candidate_snapshot_id,
                    "candidate_state_id": candidate.state_id,
                    "candidate_program_id": candidate.program_id,
                    "archive_index": candidate.archive_index,
                    "state_value": candidate.state_value,
                    "historical_depth": candidate.historical_depth,
                    "retained_depth": candidate.retained_depth,
                    "historical_lineage_path": list(
                        candidate.historical_lineage_path
                    ),
                    "retained_lineage_path": list(candidate.retained_lineage_path),
                    "historical_path_source": candidate.historical_path_source,
                    "retained_path_source": candidate.retained_path_source,
                    "lineage_truncated_by_retention": (
                        candidate.lineage_truncated_by_retention
                    ),
                    "historical_parent_state_id": (
                        candidate.historical_parent_state_id
                    ),
                    "retained_parent_state_id": candidate.retained_parent_state_id,
                    "is_initial_state": candidate.is_initial_state,
                    "state_role": candidate.state_role,
                    "origin_child_attempt_id": candidate.origin_child_attempt_id,
                    "origin_child_attempt_scope": (
                        candidate.origin_child_attempt_scope
                    ),
                    "insertion_ordinal": candidate.insertion_ordinal,
                    "selection_score": candidate.selection_score,
                    "puct_q": candidate.puct_q,
                    "q_source": candidate.q_source,
                    "rank_prior": candidate.rank_prior,
                    "puct_bonus": candidate.puct_bonus,
                    "visit_count_n": candidate.visit_count,
                    "puct_m": candidate.puct_m,
                    "selection_rank": candidate.source_rank,
                    "quality_tie_group_size": candidate.tie_group_size,
                    "selected_slot": candidate.selected_slot,
                    "state_extensions": list(candidate.state_extensions),
                    "typed_extensions": list(candidate.typed_extensions),
                }
                tables[SOURCE_CANDIDATE_SNAPSHOTS_FILE].append(source_row)
                run_source_candidates.append(source_row)
                tables[SELECTION_MEMBERS_FILE].append(
                    {
                        **base,
                        "candidate_snapshot_id": candidate.candidate_snapshot_id,
                        "candidate_state_id": candidate.state_id,
                        "selection_rank": candidate.source_rank,
                        "actual_selected": candidate.state_id in selected_ids,
                        "actual_selected_slot": candidate.selected_slot,
                        "expected_selected": candidate.state_id in expected_slot,
                        "expected_selected_slot": expected_slot.get(candidate.state_id),
                        "expected_selection_score": expected_row[
                            "selection_score"
                        ],
                    }
                )
                parent_id = candidate.historical_parent_state_id
                if parent_id in candidate_by_id:
                    child_count_by_parent[parent_id] += 1

            for row in evidence.allocation_steps:
                tables[ALLOCATION_TRACE_FILE].append(
                    {
                        **base,
                        "allocation_step_id": row.allocation_step_id,
                        "selector_slot": row.selector_slot,
                        "candidate_snapshot_id": row.candidate_snapshot_id,
                        "candidate_state_id": row.candidate_state_id,
                        "allocation_type": contract.allocation_type,
                        "allocation_score": row.allocation_score,
                        "selected_at_slot": row.selected_at_slot,
                        "trace_scope": contract.allocation_trace_scope,
                        "typed_extensions": list(row.typed_extensions),
                    }
                )

            puct_candidate_by_state = {
                row.state_id: row for row in evidence.candidates
            }
            for row in attempt.runtime.parent_selections:
                candidate = puct_candidate_by_state[str(row["selected_state_id"])]
                typed_extensions = list(row["typed_extensions"])
                parent_payload = typed_extensions[0]["payload"]
                tables[SOURCE_PARENT_SELECTIONS_FILE].append(
                    {
                        **base,
                        "selector_slot": row["selector_slot"],
                        "parent_selection_id": row["parent_selection_id"],
                        "candidate_snapshot_id": row["candidate_snapshot_id"],
                        "selected_state_id": row["selected_state_id"],
                        "selection_status": row["selection_status"],
                        "selection_status_reason": row["selection_status_reason"],
                        "selector_name": row["selector_name"],
                        "parent_selector": row["parent_selector"],
                        "selected_program_id": row["selected_program_id"],
                        "selected_parent_state_id": row[
                            "selected_parent_state_id"
                        ],
                        "selected_historical_depth": row[
                            "selected_historical_depth"
                        ],
                        "selected_retained_depth": row[
                            "selected_retained_depth"
                        ],
                        "historical_lineage_path": list(
                            row["historical_lineage_path"]
                        ),
                        "retained_lineage_path": list(
                            row["retained_lineage_path"]
                        ),
                        "historical_path_source": row["historical_path_source"],
                        "retained_path_source": row["retained_path_source"],
                        "lineage_path_source": row["lineage_path_source"],
                        "lineage_truncated_by_retention": row[
                            "lineage_truncated_by_retention"
                        ],
                        "history_cutoff_rollout_id": row[
                            "history_cutoff_rollout_id"
                        ],
                        "initial_state_refresh_applied": row[
                            "initial_state_refresh_applied"
                        ],
                        "prompt_parent_code_hash": row[
                            "prompt_parent_code_hash"
                        ],
                        "prompt_parent_construction_hash": row[
                            "prompt_parent_construction_hash"
                        ],
                        "prompt_parent_raw_score": row[
                            "prompt_parent_raw_score"
                        ],
                        "prompt_parent_value": row["prompt_parent_value"],
                        "prompt_snapshot_source": row["prompt_snapshot_source"],
                        "selection_score": candidate.selection_score,
                        "selection_rank": candidate.source_rank,
                        "rank_prior": candidate.rank_prior,
                        "puct_q": candidate.puct_q,
                        "puct_m": candidate.puct_m,
                        "puct_bonus": candidate.puct_bonus,
                        "visit_count_n": candidate.visit_count,
                        "total_count_T": evidence.batch.puct_total_count,
                        "scale_scope": evidence.batch.puct_scale_scope,
                        "scale_value": evidence.batch.puct_scale_value,
                        "quality_semantics": parent_payload[
                            "quality_semantics"
                        ],
                        "typed_extensions": typed_extensions,
                    }
                )

            for table_name, rows in (
                (SOURCE_ATTEMPT_FACTS_FILE, attempt.runtime.attempt_facts),
                (SOURCE_STATE_FACTS_FILE, attempt.runtime.state_facts),
                (SOURCE_CHILD_ATTEMPTS_FILE, attempt.runtime.child_attempts),
                (SOURCE_SAMPLER_EVENTS_FILE, attempt.runtime.sampler_events),
                (SOURCE_GENERATION_EDGES_FILE, attempt.runtime.generation_edges),
            ):
                tables[table_name].extend(
                    {**base, **dict(row), "profile_id": identifier} for row in rows
                )

            paths = {
                row.state_id: row.historical_lineage_path
                for row in evidence.candidates
            }
            tree_rows: list[dict[str, Any]] = []
            for candidate in evidence.candidates:
                tree_row = {
                    **base,
                    "candidate_state_id": candidate.state_id,
                    "root_state_id": candidate.historical_lineage_path[0],
                    "historical_parent_state_id": (
                        candidate.historical_parent_state_id
                    ),
                    "historical_depth": candidate.historical_depth,
                    "retained_depth": candidate.retained_depth,
                    "historical_lineage_path": list(
                        candidate.historical_lineage_path
                    ),
                    "retained_lineage_path": list(candidate.retained_lineage_path),
                    "archive_child_count": child_count_by_parent[candidate.state_id],
                    "selected": candidate.state_id in selected_ids,
                    "selected_slot": candidate.selected_slot,
                }
                tree_rows.append(tree_row)
                tables[SOURCE_TREE_CANDIDATE_FILE].append(tree_row)
                if candidate.state_id in selected_ids:
                    tables[TREE_SELECTED_FILE].append(dict(tree_row))
            tables[SOURCE_TREE_ROLLOUT_FILE].append(
                {
                    **base,
                    "candidate_count": len(evidence.candidates),
                    "selected_count": len(selected_ids),
                    "root_count": len({row.historical_lineage_path[0] for row in evidence.candidates}),
                    "max_historical_depth": max(
                        row.historical_depth for row in evidence.candidates
                    ),
                    "max_retained_depth": max(
                        row.retained_depth for row in evidence.candidates
                    ),
                }
            )
            for left_id, right_id in combinations(sorted(paths), 2):
                lca_id, lca_depth, distance, relation = _genealogy_pair(
                    paths[left_id],
                    paths[right_id],
                )
                pair = {
                    **base,
                    "left_state_id": left_id,
                    "right_state_id": right_id,
                    "genealogy_lca_state_id": lca_id,
                    "genealogy_lca_depth": lca_depth,
                    "genealogy_distance": distance,
                    "genealogy_relation": relation,
                    "left_selected": left_id in selected_ids,
                    "right_selected": right_id in selected_ids,
                }
                tables[SOURCE_GENEALOGY_PAIRS_FILE].append(pair)
                if left_id in selected_ids and right_id in selected_ids:
                    tables[SELECTED_GENEALOGY_PAIRS_FILE].append(dict(pair))

            children_by_parent: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
            finite_child_scores: list[float] = []
            for child in attempt.runtime.child_attempts:
                parent_id = str(child["parent_selection_id"])
                children_by_parent[parent_id].append(child)
                raw_score = child.get("raw_score")
                finite = isinstance(raw_score, (int, float)) and math.isfinite(
                    float(raw_score)
                )
                before = best_raw_score
                if finite:
                    score = float(raw_score)
                    finite_child_scores.append(score)
                    if best_raw_score is None:
                        best_raw_score = score
                    elif args.raw_score_direction == "minimize":
                        best_raw_score = min(best_raw_score, score)
                    else:
                        best_raw_score = max(best_raw_score, score)
                tables[OUTCOME_FILE].append(
                    {
                        **base,
                        **dict(child),
                        "raw_score_is_finite": finite,
                        "best_raw_score_before": before,
                        "best_raw_score_after": best_raw_score,
                    }
                )
            for parent in attempt.runtime.parent_selections:
                bundle = children_by_parent[str(parent["parent_selection_id"])]
                bundle_scores = [
                    float(row["raw_score"])
                    for row in bundle
                    if isinstance(row.get("raw_score"), (int, float))
                    and math.isfinite(float(row["raw_score"]))
                ]
                tables[PARENT_BUNDLES_FILE].append(
                    {
                        **base,
                        "parent_selection_id": parent["parent_selection_id"],
                        "parent_state_id": parent["selected_state_id"],
                        "selector_slot": parent["selector_slot"],
                        "child_attempt_count": len(bundle),
                        "finite_raw_score_count": len(bundle_scores),
                        "best_raw_score": (
                            min(bundle_scores)
                            if bundle_scores and args.raw_score_direction == "minimize"
                            else max(bundle_scores)
                            if bundle_scores
                            else None
                        ),
                    }
                )
            for event in attempt.runtime.sampler_events:
                if event.get("event_category") in {
                    "inserted",
                    "rejected",
                    "dropped",
                    "trimmed",
                }:
                    tables[RETENTION_EVENTS_FILE].append({**base, **dict(event)})
                if event.get("puct_T_before") is not None:
                    tables[PUCT_DYNAMICS_FILE].append({**base, **dict(event)})
            tables[FRONTIER_CURVES_FILE].append(
                {
                    **base,
                    "raw_score_direction": args.raw_score_direction,
                    "finite_child_count": len(finite_child_scores),
                    "best_raw_score_after_rollout": best_raw_score,
                }
            )
            tables[ONLINE_ROLLOUT_SUMMARY_FILE].append(
                {
                    **base,
                    "candidate_count": len(evidence.candidates),
                    "selected_parent_count": len(actual_selected),
                    "child_attempt_count": len(attempt.runtime.child_attempts),
                    "sampler_event_count": len(attempt.runtime.sampler_events),
                    "selection_shortfall_reason": (
                        evidence.batch.selection_shortfall_reason
                    ),
                    "parity_status": oracle["status"],
                }
            )
            run_child_count += len(attempt.runtime.child_attempts)
            run_selected_count += len(actual_selected)

        fingerprint = "sha256:" + hashlib.sha256(
            canonical_json_bytes(
                {
                    "selection_batches": run_source_batches,
                    "candidate_snapshots": run_source_candidates,
                }
            )
        ).hexdigest()
        tables[RUN_FINGERPRINT_FILE].append(
            {
                "dataset_scope": ONLINE_DATASET_SCOPE,
                "evidence_kind": "puct_observed_execution",
                "run_label": spec.label,
                "run_id": run_id,
                "profile_id": identifier,
                "source_fingerprint": fingerprint,
                "rollout_count": len(puct_attempts),
            }
        )
        run_summary = {
            "dataset_scope": ONLINE_DATASET_SCOPE,
            "evidence_kind": "puct_observed_execution",
            "run_label": spec.label,
            "run_id": run_id,
            "profile_id": identifier,
            "rollout_count": len(puct_attempts),
            "selected_parent_count": run_selected_count,
            "child_attempt_count": run_child_count,
            "best_raw_score": best_raw_score,
            "selection_parity_passed": True,
        }
        tables[ONLINE_RUN_SUMMARY_FILE].append(run_summary)
        run_rows.append(
            {
                "run_id": run_id,
                "run_label": spec.label,
                "profile_id": identifier,
                "rollout_count": len(puct_attempts),
                "source_fingerprint": fingerprint,
            }
        )

    registry = _puct_registry(profiles, run_rows)
    summary = {
        "schema_version": PUCT_ONLINE_AUDIT_SCHEMA_VERSION,
        "payload_contract_id": PUCT_ONLINE_PAYLOAD_CONTRACT_ID,
        "dataset_scope": ONLINE_DATASET_SCOPE,
        "evidence_kind": "puct_observed_execution",
        "run_count": len(run_rows),
        "total_rollouts": args.total_rollouts,
        "profile_ids": sorted(profiles),
        "raw_score_direction": args.raw_score_direction,
        "row_counts": {name: len(rows) for name, rows in sorted(tables.items())},
        "selection_parity_pass_count": len(tables[SELECTION_PARITY_FILE]),
        "selection_parity_failure_count": 0,
        "capability_boundary": {
            "observed_execution": True,
            "counterfactual_replay": False,
            "plotting": False,
        },
    }
    return DerivedData(
        registry=registry,
        parity=[],
        max_rollout=[],
        slot=[],
        outcome=[],
        pairs=[],
        critical=[],
        summary=summary,
        manifest_fields={
            "source_kind": "online",
            "artifact_kind": "canonical_puct_online_audit",
            "dataset_scope": ONLINE_DATASET_SCOPE,
            "evidence_kind": "puct_observed_execution",
            "payload_contract_id": PUCT_ONLINE_PAYLOAD_CONTRACT_ID,
            "selector_family": "canonical_puct",
            "run_count": len(run_rows),
            "total_rollouts": args.total_rollouts,
            "raw_score_direction": args.raw_score_direction,
            "raw_score_thresholds": list(args.raw_score_thresholds),
            "profile_ids": sorted(profiles),
            "capabilities": {
                "observed_execution": True,
                "source_selection_batches": True,
                "source_candidate_snapshots": True,
                "runtime_ledgers": True,
                "tree_diagnostics": True,
                "outcome_diagnostics": True,
                "counterfactual_replay": False,
                "plotting": False,
            },
        },
        schema_version=PUCT_ONLINE_AUDIT_SCHEMA_VERSION,
        extra_jsonl=tables,
    )


def _derive_online(args: argparse.Namespace) -> DerivedData:
    resolved = _resolve_online_runs(args.run, args.total_rollouts)
    puct = [
        isinstance(load_observed_attempt(paths[0], run_label=spec.label), PuctObservedAttempt)
        for spec, _root, paths in resolved
    ]
    if any(puct):
        if not all(puct):
            raise CanonicalSelectorError(
                "canonical PUCT v4 derive cannot mix selector families"
            )
        return _derive_puct_online_resolved(args, resolved=resolved)
    spool: _DiskRowSpool | None = None
    if args.out_dir is not None:
        roots = [root for _spec, root, _paths in resolved]
        validate_disjoint_paths(args.out_dir, roots)
        scratch_dir = getattr(args, "scratch_dir", None)
        _validate_explicit_scratch(
            scratch_dir, output_dir=args.out_dir, sources=roots
        )
        output_dir = Path(args.out_dir).expanduser().resolve(strict=False)
        spool = _DiskRowSpool(
            parent=(Path(scratch_dir) if scratch_dir is not None else output_dir.parent),
            name_hint=output_dir.name,
            forbidden_paths=(output_dir, *roots),
        )
    try:
        return _derive_online_resolved(args, resolved=resolved, spool=spool)
    except BaseException:
        if spool is not None:
            spool.close()
        raise


def _derive_online_resolved(
    args: argparse.Namespace,
    *,
    resolved: Sequence[tuple[RunSpec, Path, tuple[Path, ...]]],
    spool: _DiskRowSpool | None,
) -> DerivedData:
    outcome_redundancy_config = _outcome_redundancy_config(args)
    profiles_by_id: dict[str, tuple[str, dict[str, Any]]] = {}
    run_rows: list[dict[str, Any]] = []
    parity: list[dict[str, Any]] = []
    rollout: list[dict[str, Any]] = []
    slot: Any = spool.table(ALLOCATION_TRACE_FILE) if spool is not None else []
    outcome: list[dict[str, Any]] = []
    pairs: Any = spool.table(PARENT_OUTCOME_PAIRS_FILE) if spool is not None else []
    critical: list[dict[str, Any]] = []
    extra: dict[str, Any] = defaultdict(list)
    if spool is not None:
        for basename in (
            ONLINE_RUN_SUMMARY_FILE,
            ONLINE_ROLLOUT_SUMMARY_FILE,
            SELECTION_SETS_FILE,
            SELECTION_MEMBERS_FILE,
            SEMANTIC_FEATURE_VECTORS_FILE,
            SOURCE_TREE_ROLLOUT_FILE,
            SOURCE_TREE_CANDIDATE_FILE,
            SOURCE_GENEALOGY_PAIRS_FILE,
            SOURCE_ATTEMPT_FACTS_FILE,
            SOURCE_STATE_FACTS_FILE,
            TREE_SELECTED_FILE,
            SELECTED_GENEALOGY_PAIRS_FILE,
            SOURCE_PARENT_SELECTIONS_FILE,
            SOURCE_CHILD_ATTEMPTS_FILE,
            SOURCE_SAMPLER_EVENTS_FILE,
            SOURCE_GENERATION_EDGES_FILE,
            PARENT_BUNDLES_FILE,
            QUALITY_CALIBRATION_FILE,
            QUALITY_SAMPLER_REWARD_ASSOCIATION_FILE,
            QUALITY_SAMPLER_REWARD_ASSOCIATION_SUMMARY_FILE,
            RETENTION_EVENTS_FILE,
            PUCT_DYNAMICS_FILE,
            FIRST_EXACT_RESELECTION_FILE,
            CANDIDATE_EXACT_EVIDENCE_TRAJECTORY_FILE,
            FRONTIER_PRIOR_SENSITIVITY_FILE,
            FRONTIER_PRIOR_CANDIDATE_SENSITIVITY_FILE,
            FUTURE_BEST_ANCESTOR_FILE,
            SELECTED_LINEAGE_CREDIT_FILE,
            BREAKTHROUGH_EVENTS_FILE,
            SUBTREE_OUTCOME_DECAY_FILE,
            SUBTREE_RAW_SCORE_DECAY_FILE,
            PARENT_RAW_SCORE_CROSSING_FILE,
            RUN_FINGERPRINT_FILE,
            CANDIDATE_FATE_FILE,
        ):
            extra[basename] = spool.table(basename)
    for spec, _root, attempt_paths in resolved:
        try:
            # One run is the intentional online memory boundary.  Several
            # longitudinal diagnostics need the complete H-attempt history,
            # but unrelated runs no longer coexist as decoded Python graphs.
            attempts = [
                load_observed_attempt(
                    path,
                    run_label=spec.label,
                )
                for path in attempt_paths
            ]
        except (OSError, ValueError) as exc:
            raise CanonicalSelectorError(
                f"run {spec.label} has an unreadable attempt: {exc}"
            ) from exc
        first_profile = _online_profile(attempts[0], total_rollouts=args.total_rollouts)
        first_profile_id = profile_id(first_profile)
        for attempt in attempts:
            candidate_profile = _online_profile(attempt, total_rollouts=args.total_rollouts)
            if candidate_profile != first_profile:
                raise CanonicalSelectorError(f"run {spec.label} changes canonical profile")
            _validate_attempt_rows(attempt, first_profile)
        try:
            validate_run_state_evidence(
                state_facts=(
                    row
                    for attempt in attempts
                    for row in attempt.runtime.state_facts
                ),
                child_attempts=(
                    row
                    for attempt in attempts
                    for row in attempt.runtime.child_attempts
                ),
            )
        except EvidenceAdapterError as exc:
            raise CanonicalSelectorError(str(exc)) from exc
        _validate_online_event_ledgers(attempts)
        attempt_fact_scopes = {
            str(row.get("source_fact_scope"))
            for attempt in attempts
            for row in attempt.runtime.attempt_facts
        }
        state_ledger_scopes = {
            str(row.get("source_fact_scope"))
            for attempt in attempts
            for row in attempt.runtime.state_facts
        }
        child_disposition_scopes = {
            str(row.get("disposition_evidence_scope"))
            for attempt in attempts
            for row in attempt.runtime.child_attempts
        }
        sampler_event_scopes = {_sampler_event_scope(attempt) for attempt in attempts}
        if (
            len(attempt_fact_scopes) != 1
            or not attempt_fact_scopes <= ONLINE_ATTEMPT_FACT_SCOPES
        ):
            raise CanonicalSelectorError(
                f"run {spec.label}: unstable or invalid attempt-fact scope"
            )
        if (
            len(state_ledger_scopes) != 1
            or not state_ledger_scopes <= ONLINE_STATE_LEDGER_SCOPES
        ):
            raise CanonicalSelectorError(
                f"run {spec.label}: unstable or invalid state-ledger scope"
            )
        if (
            len(child_disposition_scopes) != 1
            or not child_disposition_scopes <= ONLINE_CHILD_DISPOSITION_SCOPES
        ):
            raise CanonicalSelectorError(
                f"run {spec.label}: unstable or invalid child-disposition scope"
            )
        if (
            len(sampler_event_scopes) != 1
            or not sampler_event_scopes <= ONLINE_SAMPLER_EVENT_SCOPES
        ):
            raise CanonicalSelectorError(
                f"run {spec.label}: unstable or invalid sampler-event scope"
            )
        attempt_fact_scope = next(iter(attempt_fact_scopes))
        state_ledger_scope = next(iter(state_ledger_scopes))
        child_disposition_scope = next(iter(child_disposition_scopes))
        sampler_event_scope = next(iter(sampler_event_scopes))
        comparison_signature = {
            "family": attempts[0].manifest.get("family"),
            "task_profile": attempts[0].manifest.get("task_profile"),
            "model": attempts[0].manifest.get("model"),
            "baseline_semantics": attempts[0].manifest.get("baseline_semantics"),
        }
        if any(not isinstance(value, str) or not value for value in comparison_signature.values()):
            raise CanonicalSelectorError(f"run {spec.label} lacks comparison signature")
        for attempt in attempts[1:]:
            current = {
                "family": attempt.manifest.get("family"),
                "task_profile": attempt.manifest.get("task_profile"),
                "model": attempt.manifest.get("model"),
                "baseline_semantics": attempt.manifest.get("baseline_semantics"),
            }
            if current != comparison_signature:
                raise CanonicalSelectorError(f"run {spec.label} changes comparison signature")
        stable_profile_label = (
            f"{first_profile['allocation_type']}_actual_"
            f"{first_profile_id.removeprefix('sha256:')[:12]}"
        )
        profiles_by_id.setdefault(
            first_profile_id,
            (stable_profile_label, first_profile),
        )
        run_id = str(attempts[0].manifest["run_id"])
        history = _bundle_history(attempts)
        run_outcomes: list[dict[str, Any]] = []
        stable_initial_ids: tuple[str, ...] | None = None
        previous_states: set[str] = set()
        cumulative_states: set[str] = set()
        pre_rollout_sampler_reward_frontier: float | None = None
        run_rollout_summary_inputs: list[dict[str, Any]] = []
        for attempt in attempts:
            current_initial_ids = _initial_state_ids(attempt)
            if stable_initial_ids is None:
                stable_initial_ids = current_initial_ids
            elif current_initial_ids != stable_initial_ids:
                raise CanonicalSelectorError(
                    f"{attempt.path}: initial bootstrap nodes changed within run"
                )
            parity_row, rollout_row, slot_rows, outcome_row = _online_attempt_rows(
                attempt=attempt,
                profile=first_profile,
                source_profile_id=first_profile_id,
                history=history,
                total_rollouts=args.total_rollouts,
                raw_score_direction=args.raw_score_direction,
            )
            parity.append(parity_row)
            rollout.append(rollout_row)
            slot.extend(slot_rows)
            outcome.append(outcome_row)
            run_outcomes.append(outcome_row)
            normalized = _selection_tables(
                attempt=attempt,
                source_profile_id=first_profile_id,
                rollout_row=rollout_row,
                slot_rows=slot_rows,
            )
            for basename, rows in normalized.items():
                extra[basename].extend(rows)
            (
                tree_rollout_row,
                tree_candidate_rows,
                source_pair_rows,
                selected_tree_rows,
                selected_pair_rows,
            ) = _tree_tables_for_attempt(
                attempt=attempt,
                source_profile_id=first_profile_id,
                selected_by_profile={
                    first_profile_id: tuple(rollout_row["actual_selected_state_ids"])
                },
                prior_state_ids=previous_states,
                cumulative_state_ids=cumulative_states,
            )
            extra[SOURCE_TREE_ROLLOUT_FILE].append(tree_rollout_row)
            extra[SOURCE_TREE_CANDIDATE_FILE].extend(tree_candidate_rows)
            extra[SOURCE_GENEALOGY_PAIRS_FILE].extend(source_pair_rows)
            extra[TREE_SELECTED_FILE].extend(selected_tree_rows)
            extra[SELECTED_GENEALOGY_PAIRS_FILE].extend(selected_pair_rows)
            previous_states = {
                str(row["candidate_state_id"]) for row in attempt.candidates
            }
            enrichment_tables = _online_enrichment_tables(
                attempt=attempt,
                source_profile_id=first_profile_id,
            )
            for basename, rows in enrichment_tables.items():
                extra[basename].extend(rows)
            run_rollout_summary_inputs.append(
                {
                    "attempt": attempt,
                    "parity_row": parity_row,
                    "rollout_row": rollout_row,
                    "outcome_row": outcome_row,
                    "tree_rollout_row": tree_rollout_row,
                    "parent_bundles": enrichment_tables[PARENT_BUNDLES_FILE],
                    "selected_genealogy_pairs": selected_pair_rows,
                }
            )
            geometry_phi_by_state = {
                str(row["candidate_state_id"]): _phi_pairs(
                    row["geometry_phi"], field="geometry_phi"
                )
                for row in slot_rows
            }
            pairs.extend(
                _bundle_outcome_pairs(
                    attempt=attempt,
                    source_profile_id=first_profile_id,
                    geometry_phi_by_state=geometry_phi_by_state,
                    raw_score_direction=args.raw_score_direction,
                    pre_rollout_sampler_reward_frontier=(
                        pre_rollout_sampler_reward_frontier
                    ),
                    sampler_reward_threshold=args.sampler_reward_threshold,
                )
            )
            step_reward_max = outcome_row.get("observed_sampler_reward_max")
            if step_reward_max is not None:
                pre_rollout_sampler_reward_frontier = (
                    float(step_reward_max)
                    if pre_rollout_sampler_reward_frontier is None
                    else max(
                        pre_rollout_sampler_reward_frontier,
                        float(step_reward_max),
                    )
                )
        try:
            validate_run_subject_foreign_keys(
                parent_selections=[
                    row
                    for row in extra.get(SOURCE_PARENT_SELECTIONS_FILE, [])
                    if row.get("run_id") == run_id
                ],
                child_attempts=[
                    row
                    for row in extra.get(SOURCE_CHILD_ATTEMPTS_FILE, [])
                    if row.get("run_id") == run_id
                ],
                sampler_events=[
                    row
                    for row in extra.get(SOURCE_SAMPLER_EVENTS_FILE, [])
                    if row.get("run_id") == run_id
                ],
            )
        except EvidenceAdapterError as exc:
            raise CanonicalSelectorError(str(exc)) from exc
        running: float | None = None
        running_sampler: float | None = None
        for row in sorted(run_outcomes, key=lambda item: int(item["rollout_id"])):
            current = row["observed_best_raw_score"]
            if current is not None:
                running = (
                    current
                    if running is None
                    else (
                        min(running, current)
                        if args.raw_score_direction == "minimize"
                        else max(running, current)
                    )
                )
            row["running_best_raw_score"] = running
            reward = row["observed_sampler_reward_max"]
            if reward is not None:
                running_sampler = reward if running_sampler is None else max(running_sampler, reward)
            row["running_sampler_reward_max"] = running_sampler
        run_rollout_summaries = [
            _online_rollout_summary_row(
                attempt=item["attempt"],
                source_profile_id=first_profile_id,
                attempt_fact_scope=attempt_fact_scope,
                state_ledger_scope=state_ledger_scope,
                child_disposition_scope=child_disposition_scope,
                sampler_event_scope=sampler_event_scope,
                parity_row=item["parity_row"],
                rollout_row=item["rollout_row"],
                outcome_row=item["outcome_row"],
                tree_rollout_row=item["tree_rollout_row"],
                parent_bundles=item["parent_bundles"],
                selected_genealogy_pairs=item["selected_genealogy_pairs"],
            )
            for item in run_rollout_summary_inputs
        ]
        extra[ONLINE_ROLLOUT_SUMMARY_FILE].extend(run_rollout_summaries)
        extra[ONLINE_RUN_SUMMARY_FILE].append(
            _online_run_summary_row(
                run_id=run_id,
                label=spec.label,
                source_profile_id=first_profile_id,
                rollout_rows=run_rollout_summaries,
            )
        )
        run_frontier_rows = [
            row
            for row in extra.get(FRONTIER_CURVES_FILE, [])
            if row.get("run_id") == run_id
        ]
        _fill_sampler_reward_frontier(run_frontier_rows)
        critical.extend(
            _critical_online_rows(
                run_id=run_id,
                source_profile_id=first_profile_id,
                thresholds=args.raw_score_thresholds,
                direction=args.raw_score_direction,
                outcomes=run_outcomes,
                attempts=attempts,
            )
        )
        for basename, rows in _online_longitudinal_tables(
            attempts=attempts,
            source_profile_id=first_profile_id,
            total_rollouts=args.total_rollouts,
            raw_score_direction=args.raw_score_direction,
            raw_score_thresholds=args.raw_score_thresholds,
        ).items():
            extra[basename].extend(rows)
        run_parent_bundles = [
            row
            for row in extra[PARENT_BUNDLES_FILE]
            if row.get("run_id") == run_id
        ]
        utility_calibration_rows = _quality_utility_calibration_rows(
            attempts=attempts,
            source_profile_id=first_profile_id,
            parent_bundles=run_parent_bundles,
        )
        extra[QUALITY_CALIBRATION_FILE].extend(utility_calibration_rows)
        extra[FIRST_EXACT_RESELECTION_FILE].extend(
            _legacy_first_exact_reselection_rows(utility_calibration_rows)
        )
        extra[SUBTREE_OUTCOME_DECAY_FILE].extend(
            _sampler_reward_subtree_decay_rows(
                run_parent_bundles,
                source_profile_id=first_profile_id,
                subtree_depths=args.subtree_depths,
                sampler_reward_threshold=args.sampler_reward_threshold,
            )
        )
        # Canonical q distributions retain full source, candidate pool, and selected
        # scopes without reintroducing any initial-root grouping.
        for attempt in attempts:
            rollout_id = int(attempt.manifest["rollout_id"])
            batch_id, selected_ids = _selector_actual(attempt)
            source_rows = sorted(
                attempt.candidates, key=lambda row: int(row["source_rank"])
            )
            pool_rows = [row for row in source_rows if row.get("in_candidate_pool") is True]
            by_id = {str(row["candidate_state_id"]): row for row in source_rows}
            scopes = {
                "source": source_rows,
                "candidate_pool": pool_rows,
                "selected": [by_id[state_id] for state_id in selected_ids],
            }
            for scope, scope_rows in scopes.items():
                for branch in (None, "observed_reuse", "frontier_prior"):
                    filtered = [
                        row for row in scope_rows
                        if branch is None or row.get("quality_branch") == branch
                    ]
                    values = [float(row["quality_score"]) for row in filtered]
                    if not values:
                        continue
                    extra[QUALITY_DISTRIBUTION_FILE].append(
                        {
                            **_common_row(
                                dataset_scope=ONLINE_DATASET_SCOPE,
                                evidence_kind="online_quality_distribution",
                                run_id=run_id,
                                source_profile_id=first_profile_id,
                                evaluated_profile_id=first_profile_id,
                            ),
                            "rollout_id": rollout_id,
                            "attempt_uuid": attempt.manifest["attempt_uuid"],
                            "selection_batch_id": batch_id,
                            "scope": scope,
                            "quality_branch": branch or "all",
                            "candidate_count": len(values),
                            "q_min": min(values),
                            "q_mean": mean(values),
                            "q_median": _percentile(values, 0.5),
                            "q_p75": _percentile(values, 0.75),
                            "q_p90": _percentile(values, 0.9),
                            "q_max": max(values),
                        }
                    )
        extra[QUALITY_DISTRIBUTION_FILE].extend(
            _legacy_phase_quality_distribution_rows(
                attempts=attempts,
                source_profile_id=first_profile_id,
            )
        )
        calibration_rows = [
            row for row in extra[QUALITY_CALIBRATION_FILE] if row["run_id"] == run_id
        ]
        extra[QUALITY_CALIBRATION_SUMMARY_FILE].extend(
            _quality_association_summary_rows(
                calibration_rows,
                run_id=run_id,
                source_profile_id=first_profile_id,
                outcome_field="u_next",
                evidence_kind="online_quality_utility_calibration_summary",
                analysis_kind="quality_utility_calibration",
            )
        )
        extra[QUALITY_CALIBRATION_SUMMARY_FILE].extend(
            _legacy_quality_calibration_summary_rows(
                calibration_rows,
                run_id=run_id,
                source_profile_id=first_profile_id,
            )
        )
        sampler_association_rows = [
            row
            for row in extra[QUALITY_SAMPLER_REWARD_ASSOCIATION_FILE]
            if row["run_id"] == run_id
        ]
        extra[QUALITY_SAMPLER_REWARD_ASSOCIATION_SUMMARY_FILE].extend(
            _quality_association_summary_rows(
                sampler_association_rows,
                run_id=run_id,
                source_profile_id=first_profile_id,
                outcome_field="sampler_reward_mean",
                evidence_kind=(
                    "online_quality_sampler_reward_mean_association_summary"
                ),
                analysis_kind="quality_sampler_reward_mean_association",
            )
        )
        # Candidate-fate is an observed later-selection diagnostic.  It never
        # treats bootstrap nodes as separate coverage basins.  Keep the event
        # semantics in one pure helper shared by production and pinned golden
        # regression tests.
        bundle_by_selection = {
            str(row["parent_selection_id"]): row
            for row in extra.get(PARENT_BUNDLES_FILE, [])
            if row.get("run_id") == run_id
        }
        extra[CANDIDATE_FATE_FILE].extend(
            _candidate_fate_rows(
                run_id=run_id,
                source_profile_id=first_profile_id,
                total_rollouts=args.total_rollouts,
                k=int(first_profile["k"]),
                raw_score_direction=args.raw_score_direction,
                candidate_rows_by_rollout={
                    int(attempt.manifest["rollout_id"]): attempt.candidates
                    for attempt in attempts
                },
                selection_rows_by_rollout={
                    int(attempt.manifest["rollout_id"]): attempt.selectors
                    for attempt in attempts
                },
                attempt_identity_by_rollout={
                    int(attempt.manifest["rollout_id"]): (
                        str(attempt.manifest["attempt_uuid"]),
                        _selector_actual(attempt)[0],
                    )
                    for attempt in attempts
                },
                bundle_by_selection=bundle_by_selection,
            )
        )
        source_child_rows = [
            row
            for row in extra.get(SOURCE_CHILD_ATTEMPTS_FILE, [])
            if row.get("run_id") == run_id
        ]
        source_generation_rows = [
            row
            for row in extra.get(SOURCE_GENERATION_EDGES_FILE, [])
            if row.get("run_id") == run_id
        ]
        identified_child_attempt_ids = {
            str(row["child_attempt_id"])
            for row in source_child_rows
            if isinstance(row.get("child_state_id"), str)
            and row.get("child_state_id")
            and isinstance(row.get("parent_state_id"), str)
            and row.get("parent_state_id")
        }
        inserted_child_attempt_ids = {
            str(row["child_attempt_id"])
            for row in source_generation_rows
            if isinstance(row.get("child_attempt_id"), str)
            and row.get("child_attempt_id")
        }
        if not inserted_child_attempt_ids.issubset(identified_child_attempt_ids):
            raise CanonicalSelectorError(
                f"run {spec.label}: inserted generation edge lacks child identity"
            )
        generation_evidence = {
            "child_attempt_count": len(source_child_rows),
            "identified_child_identity_count": len(identified_child_attempt_ids),
            "inserted_generation_edge_count": len(source_generation_rows),
            "identified_not_inserted_count": len(
                identified_child_attempt_ids - inserted_child_attempt_ids
            ),
            "unresolved_child_identity_count": (
                len(source_child_rows) - len(identified_child_attempt_ids)
            ),
            "generation_edge_completeness": "inserted_event_only",
        }
        run_rows.append(
            {
                "run_id": run_id,
                "label": spec.label,
                "source_profile_id": first_profile_id,
                "evaluated_profile_ids": [first_profile_id],
                "rollout_count": len(attempts),
                "attempt_fact_scope": attempt_fact_scope,
                "state_ledger_scope": state_ledger_scope,
                "child_disposition_scope": child_disposition_scope,
                "sampler_event_scope": sampler_event_scope,
                "generation_evidence": generation_evidence,
                **comparison_signature,
            }
        )
        # Do not retain the decoded canonical-attempt graph while the next run
        # is loaded. Derived rows contain only normalized values.
        del attempts, history, attempt
        del (
            run_outcomes,
            run_rollout_summary_inputs,
            run_rollout_summaries,
            run_frontier_rows,
            run_parent_bundles,
            utility_calibration_rows,
            calibration_rows,
            sampler_association_rows,
            bundle_by_selection,
            source_child_rows,
            source_generation_rows,
            identified_child_attempt_ids,
            inserted_child_attempt_ids,
        )
        if args.validate_only:
            # Validation publishes nothing.  Every reconstruction/parity/FK
            # check above has completed for this run, so retaining its decoded
            # normalized rows while the next run loads only increases peak
            # memory and cannot strengthen cohort validation.
            parity.clear()
            rollout.clear()
            slot.clear()
            outcome.clear()
            pairs.clear()
            critical.clear()
            extra.clear()
    if not args.validate_only:
        extra[QUALITY_CALIBRATION_SUMMARY_FILE].extend(
            _legacy_quality_run_first_cohort_rows(
                calibration_rows=tuple(extra[QUALITY_CALIBRATION_FILE]),
                run_rows=run_rows,
            )
        )
    raw_crossing_rows: list[dict[str, Any]] = []
    for run_row in run_rows:
        run_id = str(run_row["run_id"])
        run_pairs = [row for row in pairs if row["run_id"] == run_id]
        source_profile_id = str(run_row["source_profile_id"])
        for threshold_index, threshold in enumerate(args.raw_score_thresholds):
            eligible = [
                row
                for row in run_pairs
                if row.get("eligible_outcome_pair") is True
                if row.get("left_direction_best_raw") is not None
                and row.get("right_direction_best_raw") is not None
            ]
            def crosses(value: Any, *, current_threshold: float = threshold) -> bool:
                return (
                    float(value) <= current_threshold
                    if args.raw_score_direction == "minimize"
                    else float(value) >= current_threshold
                )
            left_crosses = [crosses(row["left_direction_best_raw"]) for row in eligible]
            right_crosses = [crosses(row["right_direction_best_raw"]) for row in eligible]
            both_count = sum(
                left_cross and right_cross
                for left_cross, right_cross in zip(left_crosses, right_crosses, strict=True)
            )
            at_least_one_count = sum(
                left_cross or right_cross
                for left_cross, right_cross in zip(left_crosses, right_crosses, strict=True)
            )
            endpoint_count = 2 * len(eligible)
            crossed_endpoint_count = sum(left_crosses) + sum(right_crosses)
            endpoint_rate = (
                crossed_endpoint_count / endpoint_count if endpoint_count else None
            )
            endpoint_identity: dict[str, bool] = {}
            for row, left_cross, right_cross in zip(
                eligible, left_crosses, right_crosses, strict=True
            ):
                endpoint_identity[str(row["left_parent_selection_id"])] = left_cross
                endpoint_identity[str(row["right_parent_selection_id"])] = right_cross
            unique_endpoint_rate = (
                sum(endpoint_identity.values()) / len(endpoint_identity)
                if endpoint_identity
                else None
            )
            joint_rate = both_count / len(eligible) if eligible else None
            at_least_one_rate = (
                at_least_one_count / len(eligible) if eligible else None
            )
            conditional = (
                both_count / at_least_one_count if at_least_one_count else None
            )
            independent = endpoint_rate**2 if endpoint_rate is not None else None
            lift = (
                joint_rate / independent
                if joint_rate is not None and independent not in (None, 0.0)
                else None
            )
            left_values = [float(row["left_direction_best_raw"]) for row in eligible]
            right_values = [float(row["right_direction_best_raw"]) for row in eligible]
            pearson = _pearson(left_values, right_values) if len(eligible) >= 8 else None
            raw_crossing_rows.append(
                {
                    **_common_row(
                        dataset_scope=ONLINE_DATASET_SCOPE,
                        evidence_kind="online_parent_raw_score_joint_crossing",
                        run_id=run_id,
                        source_profile_id=source_profile_id,
                        evaluated_profile_id=None,
                    ),
                    "threshold_index": threshold_index,
                    "threshold": threshold,
                    "outcome_field": "direction_best_raw",
                    "raw_score_direction": args.raw_score_direction,
                    "eligible_pair_count": len(eligible),
                    "both_cross_pair_count": both_count,
                    "at_least_one_cross_pair_count": at_least_one_count,
                    "joint_crossing_rate": joint_rate,
                    "at_least_one_crossing_rate": at_least_one_rate,
                    "conditional_cross_given_one_cross": conditional,
                    "pair_weighted_endpoint_crossing_rate": endpoint_rate,
                    "unique_endpoint_crossing_rate": unique_endpoint_rate,
                    "independent_baseline": independent,
                    "joint_crossing_lift": lift,
                    "joint_crossing_lift_skipped_reason": (
                        "zero_independent_baseline"
                        if independent == 0.0
                        else "missing_crossing_rate" if lift is None else None
                    ),
                    "pearson_corr_slot_ordered": pearson,
                    "pearson_min_pairs": 8,
                    "pearson_skipped_reason": (
                        "insufficient_pairs"
                        if len(eligible) < 8
                        else "zero_variance" if pearson is None else None
                    ),
                    "pair_rows_are_iid": False,
                    "causal_redundancy_supported": False,
                }
            )
    extra[PARENT_RAW_SCORE_CROSSING_FILE] = raw_crossing_rows
    sampler_redundancy_rows: list[dict[str, Any]] = []
    for run_row in run_rows:
        run_id = str(run_row["run_id"])
        sampler_redundancy_rows.extend(
            _sampler_reward_redundancy_summaries(
                [row for row in pairs if row["run_id"] == run_id],
                run_id=run_id,
                source_profile_id=str(run_row["source_profile_id"]),
                pearson_min_pairs=args.pearson_min_pairs,
                threshold_source=outcome_redundancy_config[
                    "sampler_reward_threshold_source"
                ],
                threshold_varies_by_rollout=outcome_redundancy_config[
                    "sampler_reward_threshold_varies_by_rollout"
                ],
            )
        )
    extra[PARENT_OUTCOME_CROSSING_FILE] = sampler_redundancy_rows
    registry = _registry(list(profiles_by_id.values()), run_rows)
    extra[PARENT_OUTCOME_PAIRS_FILE] = pairs
    profile_allocation_by_id = {
        identifier: str(profile["allocation_type"])
        for identifier, (_label, profile) in profiles_by_id.items()
    }
    max_rollout_rows = [
        row
        for row in rollout
        if profile_allocation_by_id[str(row["evaluated_profile_id"])] == "max"
    ]
    row_counts = {
        PARITY_FILE: len(parity),
        MAX_ROLLOUT_FILE: len(max_rollout_rows),
        SLOT_FILE: len(slot),
        OUTCOME_FILE: len(outcome),
        PAIR_FILE: len(pairs),
        CRITICAL_FILE: len(critical),
        SOURCE_ATTEMPT_FACTS_FILE: len(extra[SOURCE_ATTEMPT_FACTS_FILE]),
        SOURCE_STATE_FACTS_FILE: len(extra[SOURCE_STATE_FACTS_FILE]),
    }
    source_scope_capabilities = {
        "attempt_fact_scope_by_run": {
            str(row["run_id"]): str(row["attempt_fact_scope"])
            for row in run_rows
        },
        "state_ledger_scope_by_run": {
            str(row["run_id"]): str(row["state_ledger_scope"])
            for row in run_rows
        },
        "child_disposition_scope_by_run": {
            str(row["run_id"]): str(row["child_disposition_scope"])
            for row in run_rows
        },
        "sampler_event_scope_by_run": {
            str(row["run_id"]): str(row["sampler_event_scope"])
            for row in run_rows
        },
        "full_attempt_state_ledger_for_all_runs": all(
            row["state_ledger_scope"] == "full_attempt_ledger"
            for row in run_rows
        ),
        "complete_child_disposition_for_all_runs": all(
            row["child_disposition_scope"] == "full_attempt_ledger"
            for row in run_rows
        ),
        "complete_sampler_event_ledger_for_all_runs": all(
            row["sampler_event_scope"] == "full_attempt_ledger"
            for row in run_rows
        ),
    }
    structured_run_summaries = list(extra[ONLINE_RUN_SUMMARY_FILE])
    structured_rollout_summary_count = len(extra[ONLINE_ROLLOUT_SUMMARY_FILE])
    offline_reason_counts: dict[str, int] = defaultdict(int)
    for row in structured_run_summaries:
        for reason, count in row["offline_eligibility"][
            "observed_outcome_statistics"
        ]["reason_counts"].items():
            offline_reason_counts[str(reason)] += int(count)
    summary = {
        "schema_version": ALL_AUDIT_PAYLOAD_SCHEMAS[SUMMARY_FILE],
        "dataset_scope": ONLINE_DATASET_SCOPE,
        "evidence_kind": "online_execution",
        "run_count": len(run_rows),
        "profile_count": len(registry["profiles"]),
        "row_counts": row_counts,
        "parity_pass_count": sum(row["status"] == "passed" for row in parity),
        "structured_online_summary": {
            "run_summary_count": len(structured_run_summaries),
            "rollout_summary_count": structured_rollout_summary_count,
            "offline_statistics_eligible_run_count": sum(
                row["offline_statistics_eligible"]
                for row in structured_run_summaries
            ),
            "offline_statistics_not_eligible_run_count": sum(
                not row["offline_statistics_eligible"]
                for row in structured_run_summaries
            ),
            "offline_statistics_reason_counts": dict(
                sorted(offline_reason_counts.items())
            ),
        },
        "run_first_metrics": _run_first_summary(
            run_ids=[str(row["run_id"]) for row in run_rows],
            profiles=sorted(profiles_by_id),
            rollout_rows=rollout,
            outcome_rows=outcome,
            pair_rows=pairs,
            critical_rows=critical,
        ),
        "generation_evidence": {
            "child_attempt_count": sum(
                int(row["generation_evidence"]["child_attempt_count"])
                for row in run_rows
            ),
            "identified_child_identity_count": sum(
                int(row["generation_evidence"]["identified_child_identity_count"])
                for row in run_rows
            ),
            "inserted_generation_edge_count": sum(
                int(row["generation_evidence"]["inserted_generation_edge_count"])
                for row in run_rows
            ),
            "identified_not_inserted_count": sum(
                int(row["generation_evidence"]["identified_not_inserted_count"])
                for row in run_rows
            ),
            "unresolved_child_identity_count": sum(
                int(row["generation_evidence"]["unresolved_child_identity_count"])
                for row in run_rows
            ),
            "generation_edge_completeness": "inserted_event_only",
        },
        "identification_limits": {
            "observed_outcomes_only": True,
            "counterfactual_tree_growth_supported": False,
            "causal_performance_supported": False,
        },
        "analysis_config": {
            "outcome_redundancy": outcome_redundancy_config,
        },
        "source_fact_scopes": source_scope_capabilities,
        "capabilities": {
            **{
                basename.removesuffix(".jsonl"): bool(rows)
                for basename, rows in sorted(extra.items())
            },
            **source_scope_capabilities,
        },
    }
    return DerivedData(
        registry=registry,
        parity=parity,
        max_rollout=max_rollout_rows,
        slot=slot,
        outcome=outcome,
        pairs=pairs,
        critical=critical,
        summary=summary,
        manifest_fields={
            "source_kind": "online",
            "artifact_kind": "canonical_online_audit",
            "dataset_scope": ONLINE_DATASET_SCOPE,
            "evidence_kind": "online_execution",
            "run_count": len(run_rows),
            "total_rollouts": args.total_rollouts,
            "raw_score_direction": args.raw_score_direction,
            "raw_score_thresholds": list(args.raw_score_thresholds),
            "analysis_config": {
                "outcome_redundancy": outcome_redundancy_config,
            },
            "profile_ids": sorted(profiles_by_id),
            "capabilities": {
                **{
                    basename.removesuffix(".jsonl"): bool(rows)
                    for basename, rows in sorted(extra.items())
                },
                **source_scope_capabilities,
            },
        },
        schema_version=ONLINE_AUDIT_SCHEMA_VERSION,
        extra_jsonl=dict(extra),
        spool=spool,
    )


def _midrank_priors(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    values: list[tuple[str, float]] = []
    result: dict[str, float] = {}
    for row in rows:
        state_id = _nonempty(row.get("candidate_state_id"), field="candidate_state_id")
        finite_marker = row.get("value_is_finite")
        if not isinstance(finite_marker, bool):
            raise CanonicalSelectorError(
                "portable replay candidate value_is_finite must be boolean"
            )
        archived = row.get("rank_state_value")
        finite_value = row.get("finite_value")
        if finite_marker:
            value = _strict_finite(archived, field="rank_state_value")
            normalized_finite = _strict_finite(finite_value, field="finite_value")
            assert value is not None and normalized_finite is not None
            if not pure_relative_close(value, normalized_finite):
                raise CanonicalSelectorError(
                    "portable replay candidate finite value fields disagree"
                )
            values.append((state_id, value))
        else:
            if archived is not None or finite_value is not None:
                raise CanonicalSelectorError(
                    "portable replay nonfinite candidate carries a finite value"
                )
            result[state_id] = 0.0
    ordered = sorted(values, key=lambda item: (-float(item[1]), item[0]))
    position = 1
    cursor = 0
    while cursor < len(ordered):
        end = cursor + 1
        while end < len(ordered) and ordered[end][1] == ordered[cursor][1]:
            end += 1
        midrank = (position + position + (end - cursor) - 1) / 2.0
        prior = (len(ordered) - midrank + 1.0) / len(ordered)
        for state_id, _value in ordered[cursor:end]:
            result[state_id] = float(prior)
        position += end - cursor
        cursor = end
    return result


def _replay_batch_key(row: Mapping[str, Any]) -> tuple[str, int, str, str]:
    return (
        _nonempty(row.get("run_id"), field="run_id"),
        _exact_int(row.get("rollout_id"), field="rollout_id"),
        _nonempty(row.get("attempt_uuid"), field="attempt_uuid"),
        _nonempty(row.get("selection_batch_id"), field="selection_batch_id"),
    )


def _iter_replay_batch_groups(
    artifact: Any, basename: str
) -> Iterator[tuple[tuple[str, int, str, str], list[dict[str, Any]]]]:
    replay_source = _replay_source_module()
    """Yield one physically ordered replay batch and reject order drift.

    Portable source producers declare batch-leading primary keys for all large
    replay tables.  Requiring that contract here is what makes lock-step
    validation possible without an in-memory ``batch -> rows`` copy.
    """

    current_key: tuple[str, int, str, str] | None = None
    current_rows: list[dict[str, Any]] = []
    previous_key: tuple[str, int, str, str] | None = None
    previous_tail: tuple[Any, ...] | None = None
    for row in iter_verified_jsonl(artifact, basename):
        key = _replay_batch_key(row)
        if previous_key is not None and key < previous_key:
            raise CanonicalSelectorError(
                f"portable replay payload is not batch ordered: {basename}"
            )
        previous_key = key
        if current_key is None:
            current_key = key
        elif key != current_key:
            yield current_key, current_rows
            current_key = key
            current_rows = []
            previous_tail = None
        if basename in {
            replay_source.SOURCE_CANDIDATES_FILE,
            replay_source.SOURCE_TREE_CANDIDATE_METRICS_FILE,
        }:
            tail = (
                _nonempty(
                    row.get("candidate_state_id"), field="candidate_state_id"
                ),
            )
        elif basename == replay_source.SOURCE_GENEALOGY_PAIRS_FILE:
            tail = (
                _exact_int(row.get("left_slot"), field="left_slot"),
                _exact_int(row.get("right_slot"), field="right_slot"),
            )
        else:  # pragma: no cover - helper is intentionally narrow
            raise CanonicalSelectorError(
                f"unsupported grouped replay payload: {basename}"
            )
        if previous_tail is not None and tail <= previous_tail:
            raise CanonicalSelectorError(
                f"portable replay payload primary key is duplicate or unordered: {basename}"
            )
        previous_tail = tail
        current_rows.append(row)
    if current_key is not None:
        yield current_key, current_rows


def _next_group(
    groups: Iterator[tuple[tuple[str, int, str, str], list[dict[str, Any]]]],
    *,
    basename: str,
) -> tuple[tuple[str, int, str, str], list[dict[str, Any]]]:
    try:
        return next(groups)
    except StopIteration as exc:
        raise CanonicalSelectorError(
            f"portable replay payload has an incomplete batch grid: {basename}"
        ) from exc


def _require_group_exhausted(
    groups: Iterator[tuple[tuple[str, int, str, str], list[dict[str, Any]]]],
    *,
    basename: str,
) -> None:
    try:
        next(groups)
    except StopIteration:
        return
    raise CanonicalSelectorError(
        f"portable replay payload has extra batches: {basename}"
    )


def _validate_replay_candidate_batch(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[str, ...]:
    if not rows:
        raise CanonicalSelectorError("portable replay candidate batch is empty")
    state_ids: set[str] = set()
    archive_indices: set[int] = set()
    paths_by_state: dict[str, tuple[str, ...]] = {}
    roots: set[str] = set()
    for row in rows:
        state_id = _nonempty(row.get("candidate_state_id"), field="candidate_state_id")
        archive_index = _exact_int(row.get("archive_index"), field="archive_index")
        if state_id in state_ids or archive_index in archive_indices:
            raise CanonicalSelectorError(
                "portable replay candidate state/archive identity is not unique"
            )
        state_ids.add(state_id)
        archive_indices.add(archive_index)

        path = row.get("historical_lineage_path")
        if (
            not isinstance(path, list)
            or not path
            or any(not isinstance(item, str) or not item for item in path)
        ):
            raise CanonicalSelectorError("portable replay candidate lineage invalid")
        if path[-1] != state_id:
            raise CanonicalSelectorError("portable replay lineage does not terminate at candidate")
        if len(path) != len(set(path)):
            raise CanonicalSelectorError("portable replay candidate lineage contains a cycle")
        if PROBLEM_ROOT_ID in path:
            raise CanonicalSelectorError("portable replay historical lineage contains reserved root")
        ranking_depth = _exact_int(row.get("historical_depth"), field="historical_depth")
        if ranking_depth != len(path) - 1:
            raise CanonicalSelectorError("portable replay candidate depth/lineage mismatch")
        paths_by_state[state_id] = tuple(path)
        roots.add(path[0])

        parent_prior = _strict_finite(row.get("parent_prior"), field="parent_prior")
        q_dft = _strict_finite(row.get("q_dft"), field="q_dft")
        exact_tail = _strict_finite(
            row.get("exact_tail_mean"), field="exact_tail_mean", nullable=True
        )
        for field, value in (("parent_prior", parent_prior), ("q_dft", q_dft)):
            assert value is not None
            if not 0.0 <= value <= 1.0:
                raise CanonicalSelectorError(f"portable replay {field} must be in [0, 1]")
        if exact_tail is not None and not 0.0 <= exact_tail <= 1.0:
            raise CanonicalSelectorError(
                "portable replay exact_tail_mean must be in [0, 1]"
            )

    for root in roots:
        if paths_by_state.get(root) != (root,):
            raise CanonicalSelectorError(
                "portable replay lineage root is absent or not a depth-zero candidate"
            )
    return tuple(sorted(roots))


def _validate_replay_candidate_groups(
    groups: Mapping[tuple[str, int, str, str], Sequence[Mapping[str, Any]]],
) -> None:
    initial_by_run: dict[str, tuple[str, ...]] = {}
    for batch, rows in groups.items():
        current = _validate_replay_candidate_batch(rows)
        previous = initial_by_run.setdefault(batch[0], current)
        if current != previous:
            raise CanonicalSelectorError(
                "portable replay initial states are not stable across run rollouts"
            )


def _validate_replay_pair_grid(
    rows: Sequence[Mapping[str, Any]],
    *,
    batch_keys: set[tuple[str, int, str, str]],
    k: int,
) -> None:
    expected = {(left, right) for left in range(k) for right in range(left + 1, k)}
    observed: dict[tuple[str, int, str, str], set[tuple[int, int]]] = {
        batch: set() for batch in batch_keys
    }
    for row in rows:
        batch = _replay_batch_key(row)
        if batch not in batch_keys:
            raise CanonicalSelectorError("portable replay pair references unknown batch")
        left = _exact_int(row.get("left_slot"), field="left_slot")
        right = _exact_int(row.get("right_slot"), field="right_slot")
        if left >= right or right >= k:
            raise CanonicalSelectorError("portable replay pair slot bounds/order invalid")
        if (left, right) in observed[batch]:
            raise CanonicalSelectorError("duplicate portable replay pair")
        observed[batch].add((left, right))
    if any(values != expected for values in observed.values()):
        raise CanonicalSelectorError("portable replay pair grid is not dense")


def _validate_replay_source_genealogy_pairs(
    rows: Sequence[Mapping[str, Any]],
    *,
    batch_by_key: Mapping[tuple[str, int, str, str], Mapping[str, Any]],
    candidate_groups: Mapping[
        tuple[str, int, str, str], Sequence[Mapping[str, Any]]
    ],
    k: int,
) -> None:
    """Bind the portable source pair grid to selected identities and lineage."""

    batch_keys = set(batch_by_key)
    _validate_replay_pair_grid(rows, batch_keys=batch_keys, k=k)
    selected_by_batch: dict[tuple[str, int, str, str], list[str]] = {}
    paths_by_batch: dict[
        tuple[str, int, str, str], dict[str, tuple[str, ...]]
    ] = {}
    for batch in batch_keys:
        selected = batch_by_key[batch].get("source_selected_state_ids")
        if (
            not isinstance(selected, list)
            or len(selected) != k
            or len(set(selected)) != k
            or any(not isinstance(state_id, str) or not state_id for state_id in selected)
        ):
            raise CanonicalSelectorError(
                "portable replay source selection identity is invalid"
            )
        candidate_by_id = {
            _nonempty(row.get("candidate_state_id"), field="candidate_state_id"): row
            for row in candidate_groups[batch]
        }
        if any(state_id not in candidate_by_id for state_id in selected):
            raise CanonicalSelectorError(
                "portable replay source selection references an unknown candidate"
            )
        selected_by_batch[batch] = selected
        # The source pair grid concerns only K selected endpoints.  Retaining
        # every candidate lineage here would duplicate the largest source
        # table merely to validate K*(K-1)/2 rows.
        paths_by_batch[batch] = {
            state_id: tuple(candidate_by_id[state_id]["historical_lineage_path"])
            for state_id in selected
        }
    for row in rows:
        batch = _replay_batch_key(row)
        selected = selected_by_batch[batch]
        left_slot = _exact_int(row.get("left_slot"), field="left_slot")
        right_slot = _exact_int(row.get("right_slot"), field="right_slot")
        left_state = selected[left_slot]
        right_state = selected[right_slot]
        if row.get("left_state_id") != left_state or row.get(
            "right_state_id"
        ) != right_state:
            raise CanonicalSelectorError(
                "portable replay pair state identity disagrees with source selection"
            )
        paths = paths_by_batch[batch]
        expected_geometry = genealogy_pair(paths[left_state], paths[right_state])
        expected_flags = {
            "same_parent": (
                len(paths[left_state]) > 1
                and len(paths[right_state]) > 1
                and paths[left_state][-2] == paths[right_state][-2]
            ),
            "sibling_pair": expected_geometry["genealogy_relation"] == "siblings",
            "ancestor_descendant_pair": expected_geometry["genealogy_relation"]
            in {"left_ancestor", "right_ancestor"},
            "cousin_pair": expected_geometry["genealogy_relation"] == "cousins",
            "cross_virtual_root_pair": expected_geometry["genealogy_relation"]
            == "cross_virtual_root",
        }
        for field, expected_value in {**expected_geometry, **expected_flags}.items():
            if row.get(field) != expected_value:
                raise CanonicalSelectorError(
                    f"portable replay pair {field} parity failed"
                )


def _validate_replay_tree_candidate_grid(
    rows: Sequence[Mapping[str, Any]],
    *,
    candidate_groups: Mapping[
        tuple[str, int, str, str], Sequence[Mapping[str, Any]]
    ],
) -> dict[tuple[str, int, str, str, str], Mapping[str, Any]]:
    """Validate the source tree-candidate table as a candidate-bound grid."""

    expected = {
        (*batch, _nonempty(row.get("candidate_state_id"), field="candidate_state_id")): row
        for batch, candidates in candidate_groups.items()
        for row in candidates
    }
    observed: dict[tuple[str, int, str, str, str], Mapping[str, Any]] = {}
    for row in rows:
        state_id = _nonempty(row.get("candidate_state_id"), field="candidate_state_id")
        key = (*_replay_batch_key(row), state_id)
        if key in observed:
            raise CanonicalSelectorError(
                "portable replay tree candidate identity is duplicated"
            )
        source = expected.get(key)
        if source is None:
            raise CanonicalSelectorError(
                "portable replay tree candidate references unknown candidate"
            )
        for tree_field, source_field in (
            ("archive_index", "archive_index"),
            ("canonical_source_rank", "canonical_source_rank"),
            ("canonical_pool_rank", "canonical_pool_rank"),
            ("historical_depth", "historical_depth"),
            ("historical_lineage_path", "historical_lineage_path"),
        ):
            if row.get(tree_field) != source.get(source_field):
                raise CanonicalSelectorError(
                    f"portable replay tree candidate {tree_field} parity failed"
                )
        observed[key] = row
    if set(observed) != set(expected):
        raise CanonicalSelectorError(
            "portable replay tree candidate grid is incomplete"
        )
    return observed


def _replay_quality_candidates(
    rows: Sequence[dict[str, Any]], *, frontier_prior_c: float
) -> tuple[tuple[QualityCandidate, ...], tuple[str, ...]]:
    initial_state_ids = _validate_replay_candidate_batch(rows)
    priors = _midrank_priors(rows)
    quality: list[QualityCandidate] = []
    for row in rows:
        state_id = _nonempty(row.get("candidate_state_id"), field="candidate_state_id")
        archived_prior = _strict_finite(row.get("parent_prior"), field="parent_prior")
        if not pure_relative_close(archived_prior, priors[state_id]):
            raise CanonicalSelectorError("portable replay parent-prior recompute mismatch")
        value_is_finite = row.get("value_is_finite")
        if not isinstance(value_is_finite, bool):
            raise CanonicalSelectorError(
                "portable replay candidate value_is_finite must be boolean"
            )
        expected_prior_source = (
            "finite_value_midrank" if value_is_finite else "nonfinite_floor"
        )
        if row.get("parent_prior_source") != expected_prior_source:
            raise CanonicalSelectorError(
                "portable replay candidate prior-source mismatch"
            )
        if row.get("parent_prior_fallback_used") is not (not value_is_finite):
            raise CanonicalSelectorError(
                "portable replay candidate prior-fallback mismatch"
            )
        exact_count = _exact_int(row.get("exact_evidence_count"), field="exact_evidence_count")
        exact_tail = _strict_finite(
            row.get("exact_tail_mean"), field="exact_tail_mean", nullable=True
        )
        if exact_count > 0:
            if exact_tail is None:
                raise CanonicalSelectorError("exact evidence lacks exact tail mean")
            if row.get("frontier_prior_reason") is not None:
                raise CanonicalSelectorError("exact evidence carries frontier reason")
            expected_q = exact_tail
            branch = OBSERVED_REUSE
            reason = None
        else:
            if exact_tail is not None:
                raise CanonicalSelectorError("frontier candidate carries exact tail mean")
            expected_q = frontier_prior_c * priors[state_id]
            branch = FRONTIER_PRIOR
            reason = row.get("frontier_prior_reason")
            if reason not in {NO_EXACT_HISTORY, REFERENCE_UNAVAILABLE}:
                raise CanonicalSelectorError("frontier candidate has invalid reason")
        archived_q = _strict_finite(row.get("q_dft"), field="q_dft")
        if not pure_relative_close(archived_q, expected_q):
            raise CanonicalSelectorError("portable replay q recompute mismatch")
        if row.get("quality_branch") != branch:
            raise CanonicalSelectorError("portable replay quality branch mismatch")
        path = row.get("historical_lineage_path")
        assert isinstance(path, list)
        state_value = (
            _strict_finite(row.get("rank_state_value"), field="rank_state_value")
            if value_is_finite
            else None
        )
        if not value_is_finite and row.get("rank_state_value") is not None:
            raise CanonicalSelectorError(
                "portable replay nonfinite candidate carries rank_state_value"
            )
        assert archived_q is not None
        snapshot = CandidateSnapshot(
            state_id=state_id,
            archive_index=_exact_int(row.get("archive_index"), field="archive_index"),
            state_value=state_value,
            ranking_depth=_exact_int(row.get("historical_depth"), field="historical_depth"),
            lineage_path_ids_root_to_self=tuple(path),
        )
        quality.append(
            QualityCandidate(
                candidate=snapshot,
                value_is_finite=value_is_finite,
                finite_value=state_value,
                value_sort_key=(state_value if state_value is not None else float("-inf")),
                parent_prior=priors[state_id],
                parent_prior_source=expected_prior_source,
                parent_prior_fallback_used=not value_is_finite,
                q_dft=archived_q,
                quality_branch=branch,
                frontier_prior_reason=reason,
                exact_evidence_count=exact_count,
                exact_tail_mean=exact_tail,
            )
        )
    return tuple(quality), initial_state_ids


def _quality_rank_key(item: QualityCandidate) -> tuple[Any, ...]:
    return (
        -item.q_dft,
        -item.parent_prior,
        -item.value_sort_key,
        -item.candidate.ranking_depth,
        item.candidate.archive_index,
        item.candidate.state_id,
    )


def _winner_covered_best_objects(
    pairs: Sequence[tuple[str, float]], *, selected: bool
) -> list[dict[str, Any]] | None:
    return _pair_objects(pairs, "covered_best") if selected else None


def _replay_generation_index(
    rows: Iterable[Mapping[str, Any]],
    *,
    total_rollouts: int,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Index portable generation edges without allowing cross-run collisions."""

    result: dict[tuple[str, str], dict[str, Any]] = {}
    for raw in rows:
        run_id = _nonempty(raw.get("run_id"), field="generation edge run_id")
        child_id = _nonempty(
            raw.get("child_state_id"), field="generation edge child_state_id"
        )
        parent_id = _nonempty(
            raw.get("parent_state_id"), field="generation edge parent_state_id"
        )
        rollout_id = _exact_int(
            raw.get("generation_rollout_id"), field="generation_rollout_id"
        )
        if not 0 <= rollout_id < total_rollouts:
            raise CanonicalSelectorError("generation edge rollout is outside the horizon")
        key = (run_id, child_id)
        if key in result:
            raise CanonicalSelectorError("duplicate generation edge child identity")
        result[key] = {
            **dict(raw),
            "run_id": run_id,
            "child_state_id": child_id,
            "parent_state_id": parent_id,
            "generation_rollout_id": rollout_id,
        }
    return result


def _replay_generation_chain(
    *,
    run_id: str,
    child_state_id: str,
    event_parent_state_id: str,
    event_rollout_id: int,
    generation_by_child: Mapping[tuple[str, str], Mapping[str, Any]],
    initial_state_ids: set[str],
) -> tuple[list[dict[str, Any]], str, str | None, str | None]:
    """Trace one observed child to a neutral bootstrap node, fail closed on drift."""

    cursor = child_state_id
    seen: set[str] = set()
    previous_rollout: int | None = None
    chain: list[dict[str, Any]] = []
    # The winning child is a generated attempt, even if its identifier happens
    # to equal an existing bootstrap ID (for example after a duplicate
    # rejection).  Therefore the first inserted-event edge is mandatory; only
    # an edge *parent* may terminate the chain at an initial state.
    while True:
        if cursor in seen:
            return chain, "cycle", None, cursor
        seen.add(cursor)
        edge = generation_by_child.get((run_id, cursor))
        if edge is None:
            return chain, "missing_generation_record", None, cursor
        generation_rollout = _exact_int(
            edge.get("generation_rollout_id"), field="generation_rollout_id"
        )
        parent_id = _nonempty(
            edge.get("parent_state_id"), field="generation edge parent_state_id"
        )
        if not chain:
            if generation_rollout != event_rollout_id:
                raise CanonicalSelectorError(
                    "winning child generation rollout disagrees with outcome event"
                )
            if parent_id != event_parent_state_id:
                raise CanonicalSelectorError(
                    "winning child generation parent disagrees with outcome event"
                )
        elif previous_rollout is not None and generation_rollout >= previous_rollout:
            raise CanonicalSelectorError(
                "generation rollout ids must strictly decrease toward the initial state"
            )
        chain.append(
            {
                "child_state_id": cursor,
                "parent_state_id": parent_id,
                "generation_rollout_id": generation_rollout,
            }
        )
        previous_rollout = generation_rollout
        if parent_id in initial_state_ids:
            return chain, "complete_to_initial", parent_id, None
        cursor = parent_id


def _replay_critical_retention_fields(
    *,
    event_found: bool,
    event_parent_state_id: str | None,
    event_rollout_id: int | None,
    source_chain_status: str | None,
    chain: Sequence[Mapping[str, Any]],
    selected_by_rollout: Mapping[int, set[str]],
) -> dict[str, Any]:
    """Measure replay-policy retention without implying counterfactual growth."""

    null_fields = {
        "immediate_generator_selected": None,
        "generation_edge_count": None,
        "retained_prefix_count": None,
        "retained_prefix_fraction": None,
        "prefix_retained_edge_count": None,
        "retained_edge_count": None,
        "retained_edge_fraction": None,
        "complete_chain_recall": None,
        "complete_generation_chain_preserved": None,
        "first_missing_generation_rollout": None,
        "first_missing_generation_rollout_id": None,
        "first_missing_rollout_id": None,
        "first_missing_state_id": None,
        "first_missing_parent_state_id": None,
    }
    if not event_found:
        return null_fields
    # A partial or unresolved source chain can support the threshold event
    # identity, but it cannot support chain-retention statistics.  In
    # particular, the event parent being selected is not a substitute for an
    # inserted-event generation ledger.
    if source_chain_status != "complete_to_initial":
        return null_fields
    immediate = (
        event_parent_state_id
        in selected_by_rollout.get(event_rollout_id, set())
        if event_parent_state_id is not None and event_rollout_id is not None
        else None
    )
    retained_flags = [
        str(edge["parent_state_id"])
        in selected_by_rollout.get(int(edge["generation_rollout_id"]), set())
        for edge in chain
    ]
    prefix_count = 0
    for retained in retained_flags:
        if not retained:
            break
        prefix_count += 1
    first_missing = (
        chain[prefix_count] if prefix_count < len(chain) else None
    )
    edge_count = len(chain)
    prefix_fraction = prefix_count / edge_count if edge_count else None
    retained_count = sum(retained_flags)
    complete_source_chain = True
    complete_preserved = all(retained_flags)
    retained_fraction = (
        retained_count / edge_count
        if complete_source_chain and edge_count
        else (1.0 if complete_source_chain and not edge_count else None)
    )
    missing_rollout = (
        int(first_missing["generation_rollout_id"])
        if first_missing is not None
        else None
    )
    missing_state = (
        str(first_missing["parent_state_id"])
        if first_missing is not None
        else None
    )
    return {
        "immediate_generator_selected": immediate,
        "generation_edge_count": edge_count,
        "retained_prefix_count": prefix_count,
        "retained_prefix_fraction": prefix_fraction,
        "prefix_retained_edge_count": prefix_count,
        "retained_edge_count": retained_count,
        "retained_edge_fraction": retained_fraction,
        "complete_chain_recall": (
            1.0 if complete_preserved else 0.0
            if complete_preserved is not None
            else None
        ),
        "complete_generation_chain_preserved": complete_preserved,
        "first_missing_generation_rollout": missing_rollout,
        "first_missing_generation_rollout_id": missing_rollout,
        "first_missing_rollout_id": missing_rollout,
        "first_missing_state_id": missing_state,
        "first_missing_parent_state_id": missing_state,
    }


def _derive_replay(args: argparse.Namespace) -> DerivedData:
    # Authenticate every source byte and policy contract before creating even
    # the hidden sibling spool.
    preflight = _replay_preflight(args)
    output_dir = Path(args.out_dir).expanduser().resolve(strict=False)
    scratch_dir = getattr(args, "scratch_dir", None)
    _validate_explicit_scratch(
        scratch_dir, output_dir=output_dir, sources=[args.source_dir]
    )
    spool = _DiskRowSpool(
        parent=(Path(scratch_dir) if scratch_dir is not None else output_dir.parent),
        name_hint=output_dir.name,
        forbidden_paths=(output_dir, Path(args.source_dir)),
    )
    try:
        return _derive_replay_with_spool(
            args, spool=spool, preflight=preflight
        )
    except BaseException:
        spool.close()
        raise


def _derive_replay_with_spool(
    args: argparse.Namespace,
    *,
    spool: _DiskRowSpool,
    preflight: tuple[Any, dict[str, Any]],
) -> DerivedData:
    """Evaluate dynamic policies on a policy-free portable replay source."""

    replay_source = _replay_source_module()
    artifact, manifest = preflight
    source_artifact_id = _nonempty(
        manifest.get("artifact_id"), field="replay source artifact_id"
    )
    source_registry = read_verified_json(artifact, replay_source.RUN_REGISTRY_FILE)
    if source_registry.get("schema_version") != replay_source.REPLAY_SOURCE_PAYLOAD_SCHEMAS[
        replay_source.RUN_REGISTRY_FILE
    ]:
        raise CanonicalSelectorError("replay source registry schema mismatch")
    source_runs = source_registry.get("runs")
    if not isinstance(source_runs, list) or not source_runs:
        raise CanonicalSelectorError("replay source registry has no runs")
    history_policies: set[str | None] = set()
    for run in source_runs:
        policy = run.get("history_observation_policy")
        if policy in (None, "exclude_any_infra_v1"):
            history_policies.add(None)
        elif policy == DFT_HISTORY_OBSERVATION_POLICY:
            history_policies.add(policy)
        else:
            raise CanonicalSelectorError(
                f"replay source has unsupported history observation policy {policy!r}"
            )
    if len(history_policies) != 1:
        raise CanonicalSelectorError(
            "replay sources mix history observation policies; derive each policy cohort separately"
        )
    history_observation_policy = next(iter(history_policies))
    lineage_weightings = {
        run.get("source_lineage_weighting", "inverse_depth") for run in source_runs
    }
    if len(lineage_weightings) != 1:
        raise CanonicalSelectorError(
            "replay sources mix lineage weightings; derive each weighting cohort separately"
        )
    lineage_weighting = next(iter(lineage_weightings))
    lineage_weighting_fields(lineage_weighting)
    source_fingerprint_by_run: dict[str, dict[str, Any]] = {}
    for row in iter_verified_jsonl(
        artifact, replay_source.RUN_FINGERPRINT_FILE
    ):
        run_id = _nonempty(row.get("run_id"), field="source fingerprint run_id")
        if run_id in source_fingerprint_by_run:
            raise CanonicalSelectorError("replay source run fingerprint is duplicated")
        fingerprint = _nonempty(
            row.get("fingerprint"), field="source run fingerprint"
        )
        if not fingerprint.startswith("sha256:"):
            raise CanonicalSelectorError("source run fingerprint must be sha256-prefixed")
        source_fingerprint_by_run[run_id] = row
    source_run_ids = {
        _nonempty(row.get("run_id"), field="source run_id")
        for row in source_runs
        if isinstance(row, dict)
    }
    if set(source_fingerprint_by_run) != source_run_ids:
        raise CanonicalSelectorError("replay source run fingerprint grid mismatch")
    source_summary = read_verified_json(artifact, replay_source.SUMMARY_FILE)
    source_run_summaries = source_summary.get("run_summaries")
    if not isinstance(source_run_summaries, list) or {
        row.get("run_id")
        for row in source_run_summaries
        if isinstance(row, dict)
    } != source_run_ids:
        raise CanonicalSelectorError("replay source per-run summary grid mismatch")
    for row in source_run_summaries:
        if not isinstance(row, dict) or row.get("source_fingerprint") != (
            source_fingerprint_by_run[str(row.get("run_id"))]["fingerprint"]
        ):
            raise CanonicalSelectorError("replay source summary/fingerprint mismatch")
    signature = manifest["compatibility_signature"]
    k = int(signature["k"])
    pool_multiplier = signature["pool_multiplier"]
    candidate_pool_policy = str(signature["candidate_pool_policy"])
    if candidate_pool_policy not in {
        QUALITY_TOP_M_POOL_POLICY,
        FULL_SOURCE_POOL_POLICY,
    }:
        raise CanonicalSelectorError("replay source candidate pool policy is invalid")
    frontier_prior_c = float(signature["frontier_prior_c"])
    horizon = int(signature["total_rollouts"])

    source_profiles: dict[str, dict[str, Any]] = {}
    source_profile_by_run: dict[str, str] = {}
    profile_entries: list[tuple[str, Mapping[str, Any]]] = []
    normalized_runs: list[dict[str, Any]] = []
    for run in source_runs:
        if not isinstance(run, dict):
            raise CanonicalSelectorError("replay source run entry must be object")
        run_id = _nonempty(run.get("run_id"), field="source run_id")
        adapter_id = _nonempty(run.get("adapter_id"), field="source adapter_id")
        source_quality_formula_id = _nonempty(
            run.get("source_quality_formula_id"),
            field="source quality formula",
        )
        _nonempty(
            run.get("source_quality_semantics"),
            field="source quality semantics",
        )
        if run.get("canonical_replay_formula_id") != DFT_FORMULA_ID:
            raise CanonicalSelectorError("canonical replay formula provenance mismatch")
        # Previously packed canonical_replay_source_v3 artifacts retain their
        # original formula provenance independently of the raw evidence reader.
        if adapter_id == "historical_v1_17_exactonly":
            if (
                run.get("source_historical_formula_id") != "evidence_l2_blend"
                or source_quality_formula_id != "evidence_l2_blend"
            ):
                raise CanonicalSelectorError(
                    "historical source formula provenance mismatch"
                )
        elif run.get("source_historical_formula_id") is not None or (
            source_quality_formula_id != DFT_FORMULA_ID
        ):
            raise CanonicalSelectorError("canonical source formula provenance mismatch")
        selector_schema = _nonempty(
            run.get("source_selector_schema_version"), field="source selector schema"
        )
        source_allocation_type = _nonempty(
            run.get("source_allocation_type"), field="source allocation type"
        )
        source_actual_topology = run.get("source_actual_topology")
        source_policy = run.get("source_normalized_lambda_policy")
        if source_allocation_type == "ranked_topk":
            if source_actual_topology is not None or source_policy is not None:
                raise CanonicalSelectorError(
                    "ranked replay source must have null topology and lambda policy"
                )
            normalized_source_policy = None
        elif source_allocation_type in {"max"}:
            if source_actual_topology != PROBLEM_ROOT_TOPOLOGY_POLICY:
                raise CanonicalSelectorError(
                    "coverage replay source topology mismatch"
                )
            try:
                normalized_source_policy = parse_lambda_policy(
                    source_policy
                ).semantic_object()
            except ValueError as exc:
                raise CanonicalSelectorError(
                    f"invalid replay source lambda policy: {exc}"
                ) from exc
            if source_policy != normalized_source_policy:
                raise CanonicalSelectorError(
                    "replay source lambda policy is not normalized"
                )
        else:
            raise CanonicalSelectorError(
                f"unsupported replay source allocation type: {source_allocation_type!r}"
            )
        profile = _make_profile(
            dataset_scope=REPLAY_DATASET_SCOPE,
            profile_kind="portable_source_archive",
            selector_schema_version=selector_schema,
            allocation_type=source_allocation_type,
            k=k,
            pool_multiplier=pool_multiplier,
            candidate_pool_policy=candidate_pool_policy,
            frontier_prior_c=frontier_prior_c,
            total_rollouts=horizon,
            actual_topology=source_actual_topology,
            normalized_lambda_policy=normalized_source_policy,
            analysis_geometry_id=None,
            formula_id=source_quality_formula_id,
            lineage_weighting=run.get("source_lineage_weighting", "inverse_depth"),
            history_observation_policy=history_observation_policy,
        )
        source_id = profile_id(profile)
        source_profiles[source_id] = profile
        source_profile_by_run[run_id] = source_id
        profile_entries.append((f"source_{source_id[-12:]}", profile))

    evaluated_profiles: list[tuple[str, str, dict[str, Any]]] = []
    ranked_profile = _make_profile(
        dataset_scope=REPLAY_DATASET_SCOPE,
        profile_kind="evaluated_allocation",
        selector_schema_version=None,
        allocation_type="ranked_topk",
        k=k,
        pool_multiplier=pool_multiplier,
        candidate_pool_policy=candidate_pool_policy,
        frontier_prior_c=frontier_prior_c,
        total_rollouts=horizon,
        actual_topology=None,
        normalized_lambda_policy=None,
        analysis_geometry_id=ANALYSIS_GEOMETRY_ID,
        history_observation_policy=history_observation_policy,
        lineage_weighting=lineage_weighting,
    )
    evaluated_profiles.append(("quality_only", profile_id(ranked_profile), ranked_profile))
    profile_entries.append(("quality_only", ranked_profile))
    for label, policy in args.max_lambda_policy:
        profile = _make_profile(
            dataset_scope=REPLAY_DATASET_SCOPE,
            profile_kind="evaluated_allocation",
            selector_schema_version=None,
            allocation_type="max",
            k=k,
            pool_multiplier=pool_multiplier,
            candidate_pool_policy=candidate_pool_policy,
            frontier_prior_c=frontier_prior_c,
            total_rollouts=horizon,
            actual_topology=PROBLEM_ROOT_TOPOLOGY_POLICY,
            normalized_lambda_policy=policy,
            analysis_geometry_id=ANALYSIS_GEOMETRY_ID,
            history_observation_policy=history_observation_policy,
            lineage_weighting=lineage_weighting,
        )
        evaluated_profiles.append((label, profile_id(profile), profile))
        profile_entries.append((label, profile))
    evaluated_ids = [identifier for _label, identifier, _profile in evaluated_profiles]
    for run in source_runs:
        run_id = str(run["run_id"])
        normalized_runs.append(
            {
                **dict(run),
                "source_profile_id": source_profile_by_run[run_id],
                "source_fingerprint": source_fingerprint_by_run[run_id][
                    "fingerprint"
                ],
                "evaluated_profile_ids": evaluated_ids,
            }
        )
    registry = _registry(profile_entries, normalized_runs)

    # Batch-level tables are tiny (H rows/run) and form the authenticated grid
    # against which the large candidate/tree/pair streams are consumed.
    batches = list(iter_verified_jsonl(artifact, replay_source.SOURCE_BATCHES_FILE))
    outcomes = (
        list(iter_verified_jsonl(artifact, replay_source.OUTCOME_TRAJECTORY_FILE))
        if replay_source.OUTCOME_TRAJECTORY_FILE in artifact.payloads
        else []
    )
    batch_by_key = {_replay_batch_key(row): row for row in batches}
    if len(batch_by_key) != len(batches):
        raise CanonicalSelectorError("replay source batch identity is duplicated")
    expected_batches = {
        (str(run["run_id"]), rollout)
        for run in source_runs
        for rollout in range(horizon)
    }
    if len(batch_by_key) != len(expected_batches) or {
        (key[0], key[1]) for key in batch_by_key
    } != expected_batches:
        raise CanonicalSelectorError("replay source run/rollout grid is incomplete")
    tree_rollout_rows = list(
        iter_verified_jsonl(
            artifact, replay_source.SOURCE_TREE_ROLLOUT_METRICS_FILE
        )
    )
    tree_rollout_by_key = {_replay_batch_key(row): row for row in tree_rollout_rows}
    if (
        len(tree_rollout_by_key) != len(tree_rollout_rows)
        or set(tree_rollout_by_key) != set(batch_by_key)
    ):
        raise CanonicalSelectorError(
            "portable replay tree rollout grid is incomplete or duplicated"
        )

    parity: list[dict[str, Any]] = []
    rollout_rows: list[dict[str, Any]] = []
    trace_rows = spool.table(ALLOCATION_TRACE_FILE)
    selection_sets: list[dict[str, Any]] = []
    selection_members = spool.table(SELECTION_MEMBERS_FILE)
    semantic_vectors = spool.table(SEMANTIC_FEATURE_VECTORS_FILE)
    selected_tree = spool.table(TREE_SELECTED_FILE)
    selected_pairs = spool.table(SELECTED_GENEALOGY_PAIRS_FILE)
    selected_by_run_profile_rollout: dict[tuple[str, str, int], set[str]] = {}
    initial_by_run: dict[str, set[str]] = {}
    stable_initial_by_run: dict[str, tuple[str, ...]] = {}
    candidate_groups = _iter_replay_batch_groups(
        artifact, replay_source.SOURCE_CANDIDATES_FILE
    )
    tree_candidate_groups = _iter_replay_batch_groups(
        artifact, replay_source.SOURCE_TREE_CANDIDATE_METRICS_FILE
    )
    source_pair_groups = _iter_replay_batch_groups(
        artifact, replay_source.SOURCE_GENEALOGY_PAIRS_FILE
    )
    for batch_key in sorted(batch_by_key):
        candidate_key, raw_rows = _next_group(
            candidate_groups, basename=replay_source.SOURCE_CANDIDATES_FILE
        )
        tree_key, tree_rows = _next_group(
            tree_candidate_groups,
            basename=replay_source.SOURCE_TREE_CANDIDATE_METRICS_FILE,
        )
        if k > 1:
            pair_key, pair_rows = _next_group(
                source_pair_groups,
                basename=replay_source.SOURCE_GENEALOGY_PAIRS_FILE,
            )
        else:
            pair_key, pair_rows = batch_key, []
        if candidate_key != batch_key or tree_key != batch_key or pair_key != batch_key:
            raise CanonicalSelectorError(
                "replay source batch/candidate/tree/pair identity mismatch"
            )
        current_initial = _validate_replay_candidate_batch(raw_rows)
        previous_initial = stable_initial_by_run.setdefault(
            batch_key[0], current_initial
        )
        if current_initial != previous_initial:
            raise CanonicalSelectorError(
                "portable replay initial states are not stable across run rollouts"
            )
        initial_by_run[batch_key[0]] = set(current_initial)
        tree_metric_by_key = _validate_replay_tree_candidate_grid(
            tree_rows, candidate_groups={batch_key: raw_rows}
        )
        _validate_replay_source_genealogy_pairs(
            pair_rows,
            batch_by_key={batch_key: batch_by_key[batch_key]},
            candidate_groups={batch_key: raw_rows},
            k=k,
        )
        batch = batch_by_key[batch_key]
        run_id, rollout_id, attempt_uuid, batch_id = batch_key
        source_id = source_profile_by_run[run_id]
        quality_source, initial_ids = _replay_quality_candidates(
            raw_rows, frontier_prior_c=frontier_prior_c
        )
        ranked, source_pool_count, quality_top_k = ranked_top_m_top_k(
            quality_source,
            rank_key=_quality_rank_key,
            k=k,
            pool_multiplier=pool_multiplier,
            candidate_pool_policy=candidate_pool_policy,
        )
        if source_pool_count != batch.get("candidate_pool_count"):
            raise CanonicalSelectorError("replay source pool-count parity failed")
        raw_by_id = {str(row["candidate_state_id"]): row for row in raw_rows}
        for rank, item in enumerate(ranked, start=1):
            raw = raw_by_id[item.candidate.state_id]
            if raw.get("canonical_source_rank") != rank or raw.get(
                "in_canonical_candidate_pool"
            ) is not (rank <= source_pool_count):
                raise CanonicalSelectorError("replay source canonical rank parity failed")
        source_allocation_candidates = build_allocation_candidates(
            ranked[:source_pool_count], initial_state_ids=initial_ids,
            lineage_weighting=source_profiles[source_id].get("lineage_weighting", "inverse_depth"),
        )
        for item in source_allocation_candidates:
            raw = raw_by_id[item.quality.candidate.state_id]
            if raw.get("geometry_feature_path") != list(item.feature_path) or not _pairs_close(
                _phi_pairs(raw.get("geometry_phi"), field="geometry_phi"), item.phi
            ):
                raise CanonicalSelectorError("replay source geometry parity failed")
        parity.append(
            {
                **_common_row(
                    dataset_scope=REPLAY_DATASET_SCOPE,
                    evidence_kind="portable_source_internal_parity",
                    run_id=run_id,
                    source_profile_id=source_id,
                    evaluated_profile_id=None,
                ),
                "rollout_id": rollout_id,
                "attempt_uuid": attempt_uuid,
                "selection_batch_id": batch_id,
                "formula_match_count": len(ranked),
                "source_rank_match_count": len(ranked),
                "pool_membership_match_count": len(ranked),
                "status": "passed",
            }
        )
        quality_top_ids = tuple(item.candidate.state_id for item in quality_top_k)
        paths_by_id = {
            str(row["candidate_state_id"]): tuple(row["historical_lineage_path"])
            for row in raw_rows
        }
        for label, evaluated_id, profile in evaluated_profiles:
            allocation_type = str(profile["allocation_type"])
            evaluated_pool_policy = str(profile["candidate_pool_policy"])
            evaluated_pool_count = (
                len(ranked)
                if evaluated_pool_policy == FULL_SOURCE_POOL_POLICY
                else min(len(ranked), k * pool_multiplier)
            )
            evaluated_allocation_candidates = build_allocation_candidates(
                ranked[:evaluated_pool_count], initial_state_ids=initial_ids,
                lineage_weighting=profile.get("lineage_weighting", "inverse_depth"),
            )
            evaluated_allocation_by_id = {
                item.quality.candidate.state_id: item
                for item in evaluated_allocation_candidates
            }
            is_max = allocation_type == "max"
            is_coverage = allocation_type in {"max"}
            if is_coverage:
                resolution = resolve_lambda(
                    parse_lambda_policy(profile["normalized_lambda_policy"]),
                    LambdaContext(rollout_id=rollout_id, total_rollouts=horizon),
                )
                effective_lambda, progress = resolution.value, resolution.progress
                selected, actual_trace = allocate_top_k(
                    evaluated_allocation_candidates,
                    k=k,
                    allocation_type=allocation_type,
                    lc_lambda=effective_lambda,
                )
                geometry_selected, geometry_trace = selected, actual_trace
                geometry_allocation_type = allocation_type
            else:
                effective_lambda = progress = None
                selected, actual_trace = allocate_top_k(
                    evaluated_allocation_candidates,
                    k=k,
                    allocation_type="ranked_topk",
                    lc_lambda=None,
                )
                geometry_selected, geometry_trace = allocate_top_k(
                    evaluated_allocation_candidates,
                    k=k,
                    allocation_type="max",
                    lc_lambda=0.0,
                )
                if selected != geometry_selected:
                    raise CanonicalSelectorError("ranked geometry projection changed Top-K")
                geometry_allocation_type = "max"
            selected_by_run_profile_rollout[(run_id, evaluated_id, rollout_id)] = set(selected)
            phi_by_id = {
                state_id: item.phi
                for state_id, item in evaluated_allocation_by_id.items()
            }
            quality_by_id = {item.candidate.state_id: item for item in ranked}
            selected_max_value = _max_value(selected, quality_by_id, phi_by_id)
            top_max_value = _max_value(quality_top_ids, quality_by_id, phi_by_id)
            q_selected = sum(quality_by_id[state_id].q_dft for state_id in selected)
            q_top = sum(quality_by_id[state_id].q_dft for state_id in quality_top_ids)
            common = _common_row(
                dataset_scope=REPLAY_DATASET_SCOPE,
                evidence_kind="observed_archive_policy_replay",
                run_id=run_id,
                source_profile_id=source_id,
                evaluated_profile_id=evaluated_id,
            )
            selection_sets.append(
                {
                    **common,
                    "rollout_id": rollout_id,
                    "attempt_uuid": attempt_uuid,
                    "selection_batch_id": batch_id,
                    "profile_label": label,
                    "allocation_type": profile["allocation_type"],
                    "quality_topk_state_ids": list(quality_top_ids),
                    "selected_state_ids": list(selected),
                    "candidate_source_count": len(ranked),
                    "candidate_pool_count": evaluated_pool_count,
                    "observed_archive_only": True,
                    "counterfactual_tree_growth_supported": False,
                }
            )
            ranked_by_id = {item.candidate.state_id: item for item in ranked}
            archive_order = sorted(
                ranked_by_id,
                key=lambda state_id: (
                    ranked_by_id[state_id].candidate.archive_index,
                    state_id,
                ),
            )
            archive_position_by_state = {
                state_id: (
                    ordinal,
                    ordinal / (len(archive_order) - 1)
                    if len(archive_order) > 1
                    else 0.0,
                )
                for ordinal, state_id in enumerate(archive_order)
            }
            for slot_index, state_id in enumerate(selected):
                item = ranked_by_id[state_id]
                tree_source = tree_metric_by_key[(*batch_key, state_id)]
                archive_position_ordinal, archive_position_percentile = (
                    archive_position_by_state[state_id]
                )
                selection_members.append(
                    {
                        **common,
                        "rollout_id": rollout_id,
                        "attempt_uuid": attempt_uuid,
                        "selection_batch_id": batch_id,
                        "selector_slot": slot_index,
                        "candidate_state_id": state_id,
                        "q_dft": item.q_dft,
                        "parent_prior": item.parent_prior,
                        "quality_branch": item.quality_branch,
                        "exact_evidence_count": item.exact_evidence_count,
                        "exact_tail_mean": item.exact_tail_mean,
                        "canonical_source_rank": raw_by_id[state_id]["canonical_source_rank"],
                        "canonical_pool_rank": raw_by_id[state_id]["canonical_pool_rank"],
                        "archive_index": item.candidate.archive_index,
                        "archive_position_ordinal": archive_position_ordinal,
                        "archive_position_percentile": archive_position_percentile,
                        "archive_position_population_count": len(archive_order),
                        "historical_depth": item.candidate.ranking_depth,
                        "in_quality_topk": state_id in quality_top_ids,
                    }
                )
                selected_tree.append(
                    {
                        **common,
                        "evidence_kind": "replay_selected_tree_position",
                        "rollout_id": rollout_id,
                        "attempt_uuid": attempt_uuid,
                        "selection_batch_id": batch_id,
                        "selector_slot": slot_index,
                        "candidate_state_id": state_id,
                        "archive_position_ordinal": archive_position_ordinal,
                        "archive_position_percentile": archive_position_percentile,
                        "archive_position_population_count": len(archive_order),
                        **{
                            field: tree_source.get(field)
                            for field in (
                                "archive_index", "canonical_source_rank", "canonical_pool_rank",
                                "historical_depth", "archive_snapshot_is_leaf",
                                "archive_child_count", "genealogy_is_leaf", "genealogy_child_count",
                            )
                        },
                    }
                )
            for left_slot in range(k):
                for right_slot in range(left_slot + 1, k):
                    left_id, right_id = selected[left_slot], selected[right_slot]
                    pair = genealogy_pair(paths_by_id[left_id], paths_by_id[right_id])
                    selected_pairs.append(
                        {
                            **common,
                            "evidence_kind": "replay_evaluated_genealogy",
                            "rollout_id": rollout_id,
                            "attempt_uuid": attempt_uuid,
                            "selection_batch_id": batch_id,
                            "left_slot": left_slot,
                            "right_slot": right_slot,
                            "left_candidate_state_id": left_id,
                            "right_candidate_state_id": right_id,
                            **pair,
                            "same_parent": (
                                len(paths_by_id[left_id]) > 1
                                and len(paths_by_id[right_id]) > 1
                                and paths_by_id[left_id][-2]
                                == paths_by_id[right_id][-2]
                            ),
                            "sibling_pair": pair["genealogy_relation"] == "siblings",
                            "ancestor_descendant_pair": pair["genealogy_relation"]
                            in {"left_ancestor", "right_ancestor"},
                            "cousin_pair": pair["genealogy_relation"] == "cousins",
                            "cross_virtual_root_pair": pair["genealogy_relation"]
                            == "cross_virtual_root",
                        }
                    )
            # Persist the canonical quality-only Top-K geometry beside each
            # evaluated policy.  This is a structural baseline on the same
            # frozen source tree, not a second execution or a coverage proxy.
            for left_slot in range(k):
                for right_slot in range(left_slot + 1, k):
                    left_id = quality_top_ids[left_slot]
                    right_id = quality_top_ids[right_slot]
                    pair = genealogy_pair(paths_by_id[left_id], paths_by_id[right_id])
                    selected_pairs.append(
                        {
                            **common,
                            "evidence_kind": "replay_quality_topk_genealogy_baseline",
                            "rollout_id": rollout_id,
                            "attempt_uuid": attempt_uuid,
                            "selection_batch_id": batch_id,
                            "left_slot": left_slot,
                            "right_slot": right_slot,
                            "left_candidate_state_id": left_id,
                            "right_candidate_state_id": right_id,
                            **pair,
                            "same_parent": (
                                len(paths_by_id[left_id]) > 1
                                and len(paths_by_id[right_id]) > 1
                                and paths_by_id[left_id][-2]
                                == paths_by_id[right_id][-2]
                            ),
                            "sibling_pair": pair["genealogy_relation"] == "siblings",
                            "ancestor_descendant_pair": pair["genealogy_relation"]
                            in {"left_ancestor", "right_ancestor"},
                            "cousin_pair": pair["genealogy_relation"] == "cousins",
                            "cross_virtual_root_pair": pair["genealogy_relation"]
                            == "cross_virtual_root",
                        }
                    )
            geometry_trace_by_key = {(row.slot, row.state_id): row for row in geometry_trace}
            actual_trace_by_key = {(row.slot, row.state_id): row for row in actual_trace}
            for slot_index, state_id in actual_trace_by_key:
                geometry = geometry_trace_by_key[(slot_index, state_id)]
                item = evaluated_allocation_by_id[state_id]
                actual = actual_trace_by_key[(slot_index, state_id)]
                trace_rows.append(
                    {
                        **common,
                        "evidence_kind": "replay_allocation_trace",
                        "rollout_id": rollout_id,
                        "attempt_uuid": attempt_uuid,
                        "selection_batch_id": batch_id,
                        "selector_slot": slot_index,
                        "candidate_state_id": state_id,
                        "q_dft": item.quality.q_dft,
                        "parent_prior": item.quality.parent_prior,
                        "quality_branch": item.quality.quality_branch,
                        "source_rank": raw_by_id[state_id]["canonical_source_rank"],
                        "selected_at_slot": actual.selected,
                        "slot_rank": actual.slot_rank,
                        "actual_feature_path": list(item.feature_path) if is_coverage else None,
                        "actual_phi": _pair_objects(item.phi, "weight") if is_coverage else None,
                        "actual_marginal": actual.marginal if is_coverage else None,
                        "actual_allocation_score": actual.allocation_score if is_coverage else None,
                        "actual_covered_best_before": _winner_covered_best_objects(
                            actual.covered_best_before, selected=actual.selected
                        ) if is_max else None,
                        "actual_covered_best_after": _winner_covered_best_objects(
                            actual.covered_best_after, selected=actual.selected
                        ) if is_max else None,
                        "selection_score_quality": item.quality.q_dft,
                        "geometry_feature_path": list(item.feature_path),
                        "geometry_phi": _pair_objects(item.phi, "weight"),
                        "geometry_marginal": geometry.marginal,
                        "geometry_allocation_score": geometry.allocation_score,
                        "geometry_covered_best_before": _winner_covered_best_objects(
                            geometry.covered_best_before, selected=geometry.selected
                        ) if geometry_allocation_type == "max" else None,
                        "geometry_covered_best_after": _winner_covered_best_objects(
                            geometry.covered_best_after, selected=geometry.selected
                        ) if geometry_allocation_type == "max" else None,
                        "geometry_allocation_type": "max",
                        "geometry_is_projection": not is_coverage,
                    }
                )
            for state_id, item in evaluated_allocation_by_id.items():
                semantic_vectors.append(
                    {
                        **common,
                        "evidence_kind": "replay_semantic_geometry",
                        "rollout_id": rollout_id,
                        "attempt_uuid": attempt_uuid,
                        "selection_batch_id": batch_id,
                        "candidate_state_id": state_id,
                        "geometry_feature_path": list(item.feature_path),
                        "geometry_phi": _pair_objects(item.phi, "weight"),
                        "actual_feature_path": list(item.feature_path) if is_coverage else None,
                        "actual_phi": _pair_objects(item.phi, "weight") if is_coverage else None,
                        "geometry_allocation_type": "max",
                        "geometry_is_projection": not is_coverage,
                    }
                )
            rollout_rows.append(
                {
                    **common,
                    "rollout_id": rollout_id,
                    "attempt_uuid": attempt_uuid,
                    "selection_batch_id": batch_id,
                    "actual_selected_state_ids": list(selected),
                    "geometry_selected_state_ids": list(geometry_selected),
                    "actual_effective_lambda": effective_lambda,
                    "actual_lambda_progress": progress,
                    "source_quality_branch_fractions": _branch_fractions(list(ranked)),
                    "candidate_pool_quality_branch_fractions": _branch_fractions(
                        list(ranked[:evaluated_pool_count])
                    ),
                    "selected_quality_branch_fractions": _branch_fractions(
                        [quality_by_id[state_id] for state_id in selected]
                    ),
                    **(
                        {
                            "actual_max_value_selected": selected_max_value,
                            "actual_max_value_quality_topk": top_max_value,
                            "actual_max_gain": selected_max_value - top_max_value,
                            "actual_quality_regret": _quality_regret(q_top, q_selected),
                            "actual_entry_count": len(set(selected) - set(quality_top_ids)),
                            "actual_exit_count": len(set(quality_top_ids) - set(selected)),
                            "actual_set_overlap": len(set(selected) & set(quality_top_ids)) / k,
                            "actual_slot_changes": sum(
                                left != right
                                for left, right in zip(
                                    selected, quality_top_ids, strict=True
                                )
                            ),
                        }
                        if is_max
                        else {}
                    ),
                    **_geometry_aggregates(
                        [
                            item.candidate.state_id
                            for item in ranked[:evaluated_pool_count]
                        ],
                        geometry_selected,
                        phi_by_id,
                    ),
                    "candidate_source_count": len(ranked),
                    "candidate_pool_count": evaluated_pool_count,
                    "observed_archive_only": True,
                }
            )

    _require_group_exhausted(
        candidate_groups, basename=replay_source.SOURCE_CANDIDATES_FILE
    )
    _require_group_exhausted(
        tree_candidate_groups,
        basename=replay_source.SOURCE_TREE_CANDIDATE_METRICS_FILE,
    )
    _require_group_exhausted(
        source_pair_groups, basename=replay_source.SOURCE_GENEALOGY_PAIRS_FILE
    )

    critical: list[dict[str, Any]] = []
    direction = manifest.get("raw_score_direction")
    thresholds = list(manifest.get("raw_score_thresholds") or [])
    outcomes_by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in outcomes:
        outcomes_by_run[str(row["run_id"])].append(row)
    edge_by_child = _replay_generation_index(
        (
            iter_verified_jsonl(
                artifact, replay_source.SOURCE_GENERATION_EDGES_FILE
            )
            if replay_source.SOURCE_GENERATION_EDGES_FILE in artifact.payloads
            else ()
        ),
        total_rollouts=horizon,
    )
    if direction is not None:
        for run in source_runs:
            run_id = str(run["run_id"])
            source_id = source_profile_by_run[run_id]
            for threshold_index, threshold in enumerate(thresholds):
                qualifying = [
                    row for row in outcomes_by_run[run_id]
                    if row.get("direction_best_raw") is not None
                    and (
                        float(row["direction_best_raw"]) <= threshold
                        if direction == "minimize"
                        else float(row["direction_best_raw"]) >= threshold
                    )
                ]
                event = min(qualifying, key=lambda row: int(row["rollout_id"])) if qualifying else None
                chain: list[dict[str, Any]] = []
                status = None
                unresolved = None
                terminal = None
                event_child = event.get("child_state_id") if event else None
                event_parent = event.get("parent_state_id") if event else None
                if (
                    event is not None
                    and isinstance(event_child, str)
                    and event_child
                    and isinstance(event_parent, str)
                    and event_parent
                ):
                    chain, status, terminal, unresolved = _replay_generation_chain(
                        run_id=run_id,
                        child_state_id=event_child,
                        event_parent_state_id=event_parent,
                        event_rollout_id=int(event["rollout_id"]),
                        generation_by_child=edge_by_child,
                        initial_state_ids=initial_by_run[run_id],
                    )
                elif event is not None:
                    status = "missing_event_identity"
                for _label, evaluated_id, _profile in evaluated_profiles:
                    selected_by_rollout = {
                        rollout: selected_by_run_profile_rollout.get(
                            (run_id, evaluated_id, rollout), set()
                        )
                        for rollout in range(horizon)
                    }
                    retention = _replay_critical_retention_fields(
                        event_found=event is not None,
                        event_parent_state_id=(
                            event_parent
                            if isinstance(event_parent, str) and event_parent
                            else None
                        ),
                        event_rollout_id=(int(event["rollout_id"]) if event else None),
                        source_chain_status=status,
                        chain=chain,
                        selected_by_rollout=selected_by_rollout,
                    )
                    critical.append(
                        {
                            **_common_row(
                                dataset_scope=REPLAY_DATASET_SCOPE,
                                evidence_kind="replay_critical_path",
                                run_id=run_id,
                                source_profile_id=source_id,
                                evaluated_profile_id=evaluated_id,
                            ),
                            "threshold_index": threshold_index,
                            "threshold": threshold,
                            "raw_score_direction": direction,
                            "event_found": event is not None,
                            "event_rollout_id": event.get("rollout_id") if event else None,
                            "event_raw_score": event.get("direction_best_raw") if event else None,
                            "event_attempt_uuid": event.get("attempt_uuid") if event else None,
                            "event_child_attempt_id": event.get("winning_child_attempt_id") if event else None,
                            "event_child_state_id": event.get("child_state_id") if event else None,
                            "event_parent_state_id": event.get("parent_state_id") if event else None,
                            "source_chain_status": status,
                            "generation_chain_edges": chain,
                            "terminal_state_id": terminal,
                            "first_unresolved_state_id": unresolved,
                            **retention,
                            "observed_archive_only": True,
                        }
                    )

    source_manifest_sha256 = sha256_file(
        artifact.root / "diagnostic_manifest.json"
    )
    audit_fingerprints: list[dict[str, Any]] = []
    profiles_by_id = {
        profile_id(profile): profile
        for _label, profile in profile_entries
    }
    for run in source_runs:
        run_id = str(run["run_id"])
        evaluation_contract = {
            "run_id": run_id,
            "source_fingerprint": source_fingerprint_by_run[run_id]["fingerprint"],
            "source_artifact_id": source_artifact_id,
            "compatibility_signature_id": manifest["compatibility_signature_id"],
            "source_profile_id": source_profile_by_run[run_id],
            "evaluated_profiles": [
                {
                    "profile_id": evaluated_id,
                    "canonical_profile": profiles_by_id[evaluated_id],
                }
                for evaluated_id in sorted(evaluated_ids)
            ],
        }
        result_projection = {
            "selection_sets": sorted(
                (
                    {
                        key: value
                        for key, value in row.items()
                        if key != "profile_label"
                    }
                    for row in selection_sets
                    if row["run_id"] == run_id
                ),
                key=canonical_json_bytes,
            ),
            "critical_path_recall": sorted(
                (row for row in critical if row["run_id"] == run_id),
                key=canonical_json_bytes,
            ),
        }
        result_digest = "sha256:" + __import__("hashlib").sha256(
            canonical_json_bytes(result_projection)
        ).hexdigest()
        fingerprint_payload = {
            "schema_version": "canonical_selector_run_fingerprint_v2",
            "evaluation_contract": evaluation_contract,
            "evaluation_result_sha256": result_digest,
        }
        audit_fingerprints.append(
            {
                "schema_version": "canonical_selector_run_fingerprint_v2",
                "dataset_scope": REPLAY_DATASET_SCOPE,
                "evidence_kind": "replay_policy_evaluation_fingerprint",
                "run_id": run_id,
                "source_profile_id": source_profile_by_run[run_id],
                "evaluated_profile_ids": sorted(evaluated_ids),
                "source_fingerprint": source_fingerprint_by_run[run_id][
                    "fingerprint"
                ],
                "source_artifact_id": source_artifact_id,
                "evaluation_result_sha256": result_digest,
                "fingerprint": "sha256:" + __import__("hashlib").sha256(
                    canonical_json_bytes(fingerprint_payload)
                ).hexdigest(),
                **fingerprint_payload,
            }
        )

    extra = {
        SELECTION_SETS_FILE: selection_sets,
        SELECTION_MEMBERS_FILE: selection_members,
        SEMANTIC_FEATURE_VECTORS_FILE: semantic_vectors,
        TREE_SELECTED_FILE: selected_tree,
        SELECTED_GENEALOGY_PAIRS_FILE: selected_pairs,
        RUN_FINGERPRINT_FILE: audit_fingerprints,
    }
    evaluated_type_by_id = {
        evaluated_id: str(profile["allocation_type"])
        for _label, evaluated_id, profile in evaluated_profiles
    }
    max_rollout_rows = [
        row
        for row in rollout_rows
        if evaluated_type_by_id[str(row["evaluated_profile_id"])] == "max"
    ]
    row_counts = {
        QUALITY_PARITY_FILE: len(parity),
        MAX_ROLLOUT_FILE: len(max_rollout_rows),
        ALLOCATION_TRACE_FILE: len(trace_rows),
        CRITICAL_FILE: len(critical),
        **{basename: len(rows) for basename, rows in extra.items()},
    }
    summary = {
        "schema_version": ALL_AUDIT_PAYLOAD_SCHEMAS[SUMMARY_FILE],
        "artifact_kind": "canonical_replay_audit",
        "dataset_scope": REPLAY_DATASET_SCOPE,
        "run_count": len(source_runs),
        "source_profile_count": len(source_profiles),
        "evaluated_profile_count": len(evaluated_profiles),
        "observed_archive_only": True,
        "counterfactual_tree_growth_supported": False,
        "counterfactual_final_score_supported": False,
        "row_counts": row_counts,
        "parity_pass_count": sum(row["status"] == "passed" for row in parity),
        "source_run_summaries": sorted(
            (dict(row) for row in source_run_summaries),
            key=lambda row: str(row["run_id"]),
        ),
        "run_first_metrics": _run_first_summary(
            run_ids=[str(row["run_id"]) for row in source_runs],
            profiles=sorted(evaluated_ids),
            rollout_rows=rollout_rows,
            outcome_rows=[],
            pair_rows=[],
            critical_rows=critical,
        ),
        "identification_limits": {
            "observed_outcomes_in_source_only": bool(outcomes),
            "counterfactual_tree_growth_supported": False,
            "causal_performance_supported": False,
        },
    }
    return DerivedData(
        registry=registry,
        parity=parity,
        max_rollout=max_rollout_rows,
        slot=trace_rows,
        outcome=[],
        pairs=[],
        critical=critical,
        summary=summary,
        manifest_fields={
            "artifact_kind": "canonical_replay_audit",
            "source_kind": "replay",
            "dataset_scope": REPLAY_DATASET_SCOPE,
            "evidence_kind": "observed_archive_policy_replay",
            "run_count": len(source_runs),
            "total_rollouts": horizon,
            "raw_score_direction": direction,
            "raw_score_thresholds": thresholds,
            "profile_ids": sorted(evaluated_ids),
            "source_artifact_schema": REPLAY_SCHEMA_VERSION,
            "source_artifact_id": source_artifact_id,
            "compatibility_signature_id": manifest["compatibility_signature_id"],
            "source_manifest_sha256": source_manifest_sha256,
            "observed_archive_only": True,
            "counterfactual_tree_growth_supported": False,
            "counterfactual_final_score_supported": False,
            "capabilities": {
                "allocation_replay": True,
                "critical_path": bool(critical),
                "observed_outcomes_in_source_only": bool(outcomes),
            },
        },
        schema_version=REPLAY_AUDIT_SCHEMA_VERSION,
        extra_jsonl=extra,
        spool=spool,
    )


def _manifest_counts(data: DerivedData) -> dict[str, int]:
    return {
        basename: len(rows)
        for basename, rows in _payload_jsonl_rows(data).items()
    }


def _payload_jsonl_rows(data: DerivedData) -> dict[str, Any]:
    if data.schema_version == PUCT_ONLINE_AUDIT_SCHEMA_VERSION:
        rows = dict(data.extra_jsonl or {})
        required = set(PUCT_ONLINE_V4_PAYLOAD_SCHEMAS) - {
            RUN_REGISTRY_FILE,
            SUMMARY_FILE,
        }
        if set(rows) != required:
            raise CanonicalSelectorError(
                "PUCT v4 derived payload set mismatch: "
                f"expected={sorted(required)!r}, actual={sorted(rows)!r}"
            )
        return rows
    rows: dict[str, Any] = {
        QUALITY_PARITY_FILE: data.parity,
        MAX_ROLLOUT_FILE: data.max_rollout,
        ALLOCATION_TRACE_FILE: data.slot,
        CRITICAL_FILE: data.critical,
    }
    if data.schema_version == ONLINE_AUDIT_SCHEMA_VERSION:
        rows[OUTCOME_FILE] = data.outcome
    for basename, values in (data.extra_jsonl or {}).items():
        if basename in rows:
            if rows[basename] is not values and rows[basename] != values:
                raise CanonicalSelectorError(f"duplicate derived table source: {basename}")
            continue
        rows[basename] = values
    required = (
        set(ONLINE_CORE_PAYLOAD_SCHEMAS)
        if data.schema_version == ONLINE_AUDIT_SCHEMA_VERSION
        else set(REPLAY_CORE_PAYLOAD_SCHEMAS)
    ) - {RUN_REGISTRY_FILE, SUMMARY_FILE}
    missing = required - set(rows)
    if missing:
        raise CanonicalSelectorError(f"derived core tables are missing: {sorted(missing)!r}")
    # Capability tables are absent, rather than zero-filled, when unavailable.
    return {
        basename: values
        for basename, values in rows.items()
        if basename in required or values
    }


def _iter_sorted_table(rows: Any) -> Iterable[Mapping[str, Any]]:
    if isinstance(rows, _SpoolTable):
        return iter(rows)
    if isinstance(rows, list):
        return iter(_sort_rows(rows))
    raise CanonicalSelectorError(
        f"unsupported derived row collection: {type(rows).__name__}"
    )


def _publish(data: DerivedData, out_dir: Path) -> dict[str, Any]:
    jsonl_rows = _payload_jsonl_rows(data)
    if data.schema_version == PUCT_ONLINE_AUDIT_SCHEMA_VERSION:
        payload_schemas = dict(PUCT_ONLINE_V4_PAYLOAD_SCHEMAS)
        cleanup_payload_schemas = PUCT_ONLINE_V4_PAYLOAD_SCHEMAS
        tool_version = PUCT_TOOL_VERSION
    else:
        payload_schemas = {
            RUN_REGISTRY_FILE: ALL_AUDIT_PAYLOAD_SCHEMAS[RUN_REGISTRY_FILE],
            **{
                basename: ALL_AUDIT_PAYLOAD_SCHEMAS[basename]
                for basename in jsonl_rows
            },
            SUMMARY_FILE: ALL_AUDIT_PAYLOAD_SCHEMAS[SUMMARY_FILE],
        }
        cleanup_payload_schemas = ALL_AUDIT_PAYLOAD_SCHEMAS
        tool_version = TOOL_VERSION
    publisher = ArtifactPublisher(
        out_dir,
        schema_version=data.schema_version,
        tool_version=tool_version,
        payload_schemas=payload_schemas,
        cleanup_payload_schemas=cleanup_payload_schemas,
        manifest_fields=data.manifest_fields,
    )
    try:
        publisher.start()
        publisher.write_json(RUN_REGISTRY_FILE, data.registry)
        for basename in sorted(jsonl_rows):
            publisher.write_jsonl(
                basename, _iter_sorted_table(jsonl_rows[basename])
            )
        publisher.write_json(SUMMARY_FILE, data.summary)
        identity_exclusions = (
            {"source_manifest_sha256"}
            if data.schema_version == REPLAY_AUDIT_SCHEMA_VERSION
            else set()
        )
        return publisher.complete(
            extra_manifest_fields={"row_counts": _manifest_counts(data)},
            artifact_id_excluded_fields=identity_exclusions,
        )
    except Exception as exc:
        publisher.fail(exc)
        raise


def _validate_explicit_scratch(
    scratch_dir: Path | None,
    *,
    output_dir: Path | None,
    sources: Sequence[Path],
) -> None:
    if scratch_dir is None:
        return
    if output_dir is None:
        raise CanonicalSelectorError("--scratch-dir requires --out-dir")
    raw_scratch = scratch_dir.expanduser()
    if raw_scratch.exists() and raw_scratch.is_symlink():
        raise CanonicalSelectorError(
            f"derive scratch directory may not be a symlink: {raw_scratch}"
        )
    scratch = raw_scratch.resolve(strict=False)
    comparisons = [output_dir.expanduser().resolve(strict=False)] + [
        source.expanduser().resolve(strict=True) for source in sources
    ]
    for other in comparisons:
        if (
            scratch == other
            or scratch.is_relative_to(other)
            or other.is_relative_to(scratch)
        ):
            raise CanonicalSelectorError(
                f"derive scratch overlaps source/output: {scratch} vs {other}"
            )


def _validate_args(args: argparse.Namespace) -> None:
    if args.source_kind == "online":
        resolved = _resolve_online_runs(args.run, args.total_rollouts)
        roots = [root for _spec, root, _paths in resolved]
        if args.out_dir is not None:
            validate_disjoint_paths(args.out_dir, roots)
        _validate_explicit_scratch(
            args.scratch_dir, output_dir=args.out_dir, sources=roots
        )
    else:
        validate_disjoint_paths(args.out_dir, [args.source_dir])
        _validate_explicit_scratch(
            args.scratch_dir,
            output_dir=args.out_dir,
            sources=[args.source_dir],
        )


def main(argv: Sequence[str] | None = None) -> dict[str, Any] | None:
    parser = build_parser()
    args = parser.parse_args(argv)
    data: DerivedData | None = None
    try:
        _validate_args(args)
        data = _derive_online(args) if args.source_kind == "online" else _derive_replay(args)
        if args.source_kind == "online" and args.validate_only:
            return None
        return _publish(data, args.out_dir)
    except Exception as exc:
        parser.exit(1, f"error: {exc}\n")
    finally:
        if data is not None:
            data.close()


if __name__ == "__main__":
    main()
