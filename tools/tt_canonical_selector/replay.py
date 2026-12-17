#!/usr/bin/env python3
"""Build a portable, policy-free replay source from local TT raw runs.

``pack`` normalizes one or more compatible archived runs.  It never evaluates
a counterfactual allocation policy; the resulting source can be moved and
reused by later replay/audit and plotting commands without the original run
directories.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sqlite3
import sys
import tempfile
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
ADAPTED_ROOT = REPO_ROOT / "openevolve_adapted"
for import_root in (REPO_ROOT, ADAPTED_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from openevolve.evolving_gym.parent_selection.allocation import (  # noqa: E402
    AllocationCandidate,
    PROBLEM_ROOT_ID,
    PROBLEM_ROOT_TOPOLOGY_POLICY,
    allocate_top_k,
    build_allocation_candidates,
    lineage_weighting_fields,
)
from openevolve.evolving_gym.parent_selection.contracts import (  # noqa: E402
    BundleEvidence,
    CandidateSnapshot,
    DFT_HISTORY_OBSERVATION_POLICY,
    DFTSelectionRequest,
)
from openevolve.evolving_gym.parent_selection.lambda_policy import (  # noqa: E402
    LambdaContext,
    parse_lambda_policy,
    resolve_lambda,
)
from openevolve.evolving_gym.parent_selection.quality.dft import (  # noqa: E402
    DFT_FORMULA_ID,
    FRONTIER_PRIOR,
    NO_EXACT_HISTORY,
    OBSERVED_REUSE,
    REFERENCE_UNAVAILABLE,
    QualityCandidate,
)
from openevolve.evolving_gym.parent_selection.ranking import (  # noqa: E402
    dft_quality_ranking_key,
    select_dft_parents,
)
from tools.tt_canonical_selector.common import (  # noqa: E402
    ranked_top_m_top_k,
    ArtifactPublisher,
    CanonicalSelectorError,
    FULL_SOURCE_POOL_POLICY,
    MANIFEST_FILE,
    PUCT_ONLINE_AUDIT_SCHEMA_VERSION,
    QUALITY_TOP_M_POOL_POLICY,
    canonical_json_bytes,
    validate_disjoint_paths,
)
from tools.tt_canonical_selector.genealogy import (  # noqa: E402
    GenealogyError,
    build_tree_snapshot,
    genealogy_pair,
    validate_lineage_evidence,
)
from tools.tt_canonical_selector.evidence import (  # noqa: E402
    CanonicalAttemptEvidence,
    CanonicalObservedAttempt,
    EvidenceAdapterError,
    PuctObservedAttempt,
    find_observed_attempt_dirs,
    finite_or_none as finite_float,
    load_observed_attempt,
    read_observed_attempt_header,
    resolve_observed_root,
    run_lambda_policy,
    validate_run_subject_foreign_keys,
)
from tools.tt_canonical_selector.replay_contract import (  # noqa: E402
    BREAKTHROUGH_EVENTS_FILE,
    FRONTIER_CURVES_FILE,
    OUTCOME_TRAJECTORY_FILE,
    PARENT_BUNDLES_FILE,
    PUCT_DYNAMICS_FILE,
    REPLAY_SOURCE_ARTIFACT_KIND,
    REPLAY_SOURCE_CORE_PAYLOAD_FILES,
    REPLAY_SOURCE_CORE_PAYLOAD_SCHEMAS as REPLAY_SOURCE_CORE_PAYLOAD_SCHEMAS,
    REPLAY_SOURCE_OPTIONAL_PAYLOAD_FILES as REPLAY_SOURCE_OPTIONAL_PAYLOAD_FILES,
    REPLAY_SOURCE_PAYLOAD_SCHEMAS,
    REPLAY_SOURCE_SCHEMA_VERSION,
    RETENTION_EVENTS_FILE,
    RUN_FINGERPRINT_FILE,
    RUN_REGISTRY_FILE,
    SOURCE_BATCHES_FILE,
    SOURCE_CANDIDATES_FILE,
    SOURCE_CHILD_ATTEMPTS_FILE,
    SOURCE_GENERATION_EDGES_FILE,
    SOURCE_GENEALOGY_PAIRS_FILE,
    SOURCE_PARENT_SELECTIONS_FILE,
    SOURCE_SAMPLER_EVENTS_FILE,
    SOURCE_SELECTOR_TRACE_FILE,
    SOURCE_TREE_CANDIDATE_METRICS_FILE,
    SOURCE_TREE_ROLLOUT_METRICS_FILE,
    SUMMARY_FILE,
)


TOOL_VERSION = "tt_canonical_selector_replay_pack_v3"
ARTIFACT_KIND = REPLAY_SOURCE_ARTIFACT_KIND
DATASET_SCOPE = "observed_archive_replay"
ANALYSIS_GEOMETRY_ID = "shared_problem_root_generated_ancestors_phi_inside_v1"
EVIDENCE_BASIS = "portable_raw_run_attested"
LABEL_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


# The on-disk spool uses the public payload primary keys.  Keeping this
# contract at module scope makes the pre-publication uniqueness/order check and
# the eventual JSONL order one and the same operation; there is no later
# all-table Python sort that can diverge from it.
PACKED_SORT_CONTRACTS = {
    "batches": ("run_id", "rollout_id", "attempt_uuid", "selection_batch_id"),
    "candidates": (
        "run_id",
        "rollout_id",
        "attempt_uuid",
        "selection_batch_id",
        "candidate_state_id",
    ),
    "parent_selections": (
        "run_id",
        "rollout_id",
        "attempt_uuid",
        "selection_batch_id",
        "selector_slot",
    ),
    "selector_trace": (
        "run_id",
        "rollout_id",
        "attempt_uuid",
        "selection_batch_id",
        "selector_slot",
        "candidate_state_id",
    ),
    "tree_rollout_metrics": (
        "run_id",
        "rollout_id",
        "attempt_uuid",
        "selection_batch_id",
    ),
    "tree_candidate_metrics": (
        "run_id",
        "rollout_id",
        "attempt_uuid",
        "selection_batch_id",
        "candidate_state_id",
    ),
    "genealogy_pairs": (
        "run_id",
        "rollout_id",
        "attempt_uuid",
        "selection_batch_id",
        "left_slot",
        "right_slot",
    ),
    "child_attempts": (
        "run_id",
        "rollout_id",
        "attempt_uuid",
        "selection_batch_id",
        "child_attempt_id",
    ),
    "sampler_events": ("run_id", "rollout_id", "attempt_uuid", "event_index"),
    "generation_edges": ("run_id", "child_state_id"),
    "parent_bundles": (
        "run_id",
        "rollout_id",
        "attempt_uuid",
        "parent_selection_id",
    ),
    "outcomes": ("run_id", "rollout_id", "attempt_uuid"),
    "breakthroughs": ("run_id", "threshold_index"),
    "retention_events": ("run_id", "rollout_id", "attempt_uuid", "event_index"),
    "puct_dynamics": ("run_id", "rollout_id", "attempt_uuid", "event_index"),
    "frontier_curves": ("run_id", "rollout_id", "attempt_uuid"),
}

PACKED_PAYLOAD_FILES = {
    "batches": SOURCE_BATCHES_FILE,
    "candidates": SOURCE_CANDIDATES_FILE,
    "parent_selections": SOURCE_PARENT_SELECTIONS_FILE,
    "selector_trace": SOURCE_SELECTOR_TRACE_FILE,
    "tree_rollout_metrics": SOURCE_TREE_ROLLOUT_METRICS_FILE,
    "tree_candidate_metrics": SOURCE_TREE_CANDIDATE_METRICS_FILE,
    "genealogy_pairs": SOURCE_GENEALOGY_PAIRS_FILE,
    "child_attempts": SOURCE_CHILD_ATTEMPTS_FILE,
    "sampler_events": SOURCE_SAMPLER_EVENTS_FILE,
    "generation_edges": SOURCE_GENERATION_EDGES_FILE,
    "parent_bundles": PARENT_BUNDLES_FILE,
    "outcomes": OUTCOME_TRAJECTORY_FILE,
    "breakthroughs": BREAKTHROUGH_EVENTS_FILE,
    "retention_events": RETENTION_EVENTS_FILE,
    "puct_dynamics": PUCT_DYNAMICS_FILE,
    "frontier_curves": FRONTIER_CURVES_FILE,
}

_INTEGER_PRIMARY_KEY_FIELDS = {
    "rollout_id",
    "selector_slot",
    "event_index",
    "threshold_index",
    "left_slot",
    "right_slot",
}


class ReplaySourceError(CanonicalSelectorError):
    """Raw run cannot support a safe portable replay source."""


@dataclass(frozen=True)
class RunSpec:
    label: str
    path: Path


@dataclass(frozen=True)
class AttemptRef:
    """Small latest-pointer identity retained during cohort preflight."""

    path: Path
    rollout_id: int
    attempt_uuid: str
    run_id: str


@dataclass(frozen=True)
class AdapterContract:
    adapter_id: str
    source_schema: str
    selector_schema: str
    source_allocation_type: str
    k: int
    pool_multiplier: int
    candidate_pool_policy: str
    r_target: int
    frontier_prior_c: float
    lineage_weighting: str = "inverse_depth"


def _source_execution_profile(
    attempt: CanonicalObservedAttempt,
    *,
    contract: AdapterContract,
    total_rollouts: int,
) -> dict[str, Any]:
    """Return the normalized identity of the selector that produced the archive.

    Effective lambda and progress are rollout observations, not profile identity.
    """

    # Missing/legacy policy keeps the original portable identity and hashes.
    # The adapter has validated any explicitly attested observation policy.
    history_profile = (
        {"history_observation_policy": DFT_HISTORY_OBSERVATION_POLICY}
        if attempt.manifest.get("history_observation_policy")
        == DFT_HISTORY_OBSERVATION_POLICY
        else {}
    )
    if contract.source_allocation_type == "ranked_topk":
        return {
            "source_allocation_type": "ranked_topk",
            "source_actual_topology": None,
            "source_normalized_lambda_policy": None,
            **history_profile,
        }
    if contract.source_allocation_type not in {"max"}:
        raise ReplaySourceError(
            f"{attempt.path}: unsupported source allocation type "
            f"{contract.source_allocation_type!r}"
        )
    archived_policy = attempt.manifest.get("lambda_policy_attestation")
    if archived_policy is None:
        raise ReplaySourceError(
            f"{attempt.path}: canonical Max source requires a lambda policy attestation"
        )
    try:
        policy = parse_lambda_policy(archived_policy).semantic_object()
    except ValueError as exc:
        raise ReplaySourceError(
            f"{attempt.path}: invalid source lambda policy: {exc}"
        ) from exc
    return {
        "source_allocation_type": contract.source_allocation_type,
        "source_actual_topology": PROBLEM_ROOT_TOPOLOGY_POLICY,
        "source_normalized_lambda_policy": run_lambda_policy(
            policy, segment_rollouts=attempt.manifest["lambda_total_rollouts"],
            total_rollouts=total_rollouts,
        ),
        **{f"source_{key}": value for key, value in lineage_weighting_fields(contract.lineage_weighting).items()},
        **history_profile,
    }


def _source_quality_provenance(
    attempt: CanonicalObservedAttempt,
) -> dict[str, Any]:
    """Preserve attested source and replay formula identities in the portable schema."""

    source_formula = _nonempty(
        attempt.manifest.get("source_quality_formula_id"),
        field="manifest.source_quality_formula_id",
    )
    semantics = _nonempty(
        attempt.manifest.get("source_quality_semantics"),
        field="manifest.source_quality_semantics",
    )
    return {
        "source_quality_formula_id": source_formula,
        "source_historical_formula_id": None,
        "source_quality_semantics": semantics,
        "canonical_replay_formula_id": DFT_FORMULA_ID,
    }


@dataclass
class PackedRows:
    batches: list[dict[str, Any]] = field(default_factory=list)
    candidates: list[dict[str, Any]] = field(default_factory=list)
    parent_selections: list[dict[str, Any]] = field(default_factory=list)
    selector_trace: list[dict[str, Any]] = field(default_factory=list)
    tree_rollout_metrics: list[dict[str, Any]] = field(default_factory=list)
    tree_candidate_metrics: list[dict[str, Any]] = field(default_factory=list)
    genealogy_pairs: list[dict[str, Any]] = field(default_factory=list)
    child_attempts: list[dict[str, Any]] = field(default_factory=list)
    sampler_events: list[dict[str, Any]] = field(default_factory=list)
    generation_edges: list[dict[str, Any]] = field(default_factory=list)
    parent_bundles: list[dict[str, Any]] = field(default_factory=list)
    outcomes: list[dict[str, Any]] = field(default_factory=list)
    breakthroughs: list[dict[str, Any]] = field(default_factory=list)
    retention_events: list[dict[str, Any]] = field(default_factory=list)
    puct_dynamics: list[dict[str, Any]] = field(default_factory=list)
    frontier_curves: list[dict[str, Any]] = field(default_factory=list)


class _ReplayRowSpool:
    """Disk-backed deterministic row set used before artifact publication.

    A replay source can contain millions of decoded JSON values across its
    tables.  Keeping those as sixteen concurrent ``list[dict]`` objects made
    memory scale with the complete cohort.  This spool owns only canonical
    UTF-8 row bytes plus typed primary-key columns in a temporary SQLite file.
    Rows are decoded one at a time when the atomic publisher consumes them.
    """

    def __init__(
        self, *, parent: Path, forbidden_paths: Sequence[Path] = ()
    ) -> None:
        self._parent = parent
        self._forbidden_paths = tuple(forbidden_paths)
        self._temporary: tempfile.TemporaryDirectory[str] | None = None
        self._connection: sqlite3.Connection | None = None
        self.path: Path | None = None

    def __enter__(self) -> _ReplayRowSpool:
        parent_resolved = self._parent.expanduser().resolve(strict=False)
        # Reject a scratch directory equal to or nested inside any protected
        # source/output leaf before mkdir or mkdtemp can mutate that leaf.  A
        # common ancestor (notably the output leaf's parent) is allowed; the
        # actual randomized spool sibling is checked in both directions below.
        for forbidden in self._forbidden_paths:
            forbidden_resolved = forbidden.expanduser().resolve(strict=False)
            if parent_resolved == forbidden_resolved or parent_resolved.is_relative_to(
                forbidden_resolved
            ):
                raise ReplaySourceError(
                    f"replay scratch parent overlaps protected path: "
                    f"{parent_resolved} vs {forbidden_resolved}"
                )
        self._parent.mkdir(parents=True, exist_ok=True)
        self._temporary = tempfile.TemporaryDirectory(
            prefix=".tt-replay-pack-", dir=self._parent
        )
        try:
            spool_root = Path(self._temporary.name).resolve(strict=True)
            for forbidden in self._forbidden_paths:
                forbidden_resolved = forbidden.expanduser().resolve(strict=False)
                if spool_root.is_relative_to(
                    forbidden_resolved
                ) or forbidden_resolved.is_relative_to(spool_root):
                    raise ReplaySourceError(
                        f"replay spool overlaps protected path: {spool_root} vs "
                        f"{forbidden_resolved}"
                    )
            self.path = spool_root / "rows.sqlite3"
            self._connection = sqlite3.connect(self.path)
            # Keep SQLite's own working set modest as well.  Large ORDER BY work
            # is explicitly allowed to spill to this persistent-disk directory.
            self._connection.execute("PRAGMA temp_store=FILE")
            self._connection.execute("PRAGMA cache_size=-8192")
            self._connection.execute("PRAGMA journal_mode=DELETE")
            for field_name, key_fields in PACKED_SORT_CONTRACTS.items():
                columns = []
                for index, key_field in enumerate(key_fields):
                    sql_type = (
                        "INTEGER"
                        if key_field in _INTEGER_PRIMARY_KEY_FIELDS
                        else "TEXT"
                    )
                    columns.append(f"key_{index} {sql_type} NOT NULL")
                unique = ", ".join(
                    f"key_{index}" for index in range(len(key_fields))
                )
                self._connection.execute(
                    f"CREATE TABLE payload_{field_name} "
                    f"({', '.join(columns)}, row_json BLOB NOT NULL, "
                    f"UNIQUE ({unique}))"
                )
            self._connection.execute(
                "CREATE TABLE parent_origins ("
                "run_id TEXT NOT NULL, parent_selection_id TEXT NOT NULL, "
                "selection_batch_id TEXT NOT NULL, selected_state_id TEXT NOT NULL, "
                "UNIQUE (run_id, parent_selection_id))"
            )
            self._connection.execute(
                "CREATE TABLE child_origins ("
                "run_id TEXT NOT NULL, child_attempt_id TEXT NOT NULL, "
                "parent_selection_id TEXT NOT NULL, selection_batch_id TEXT NOT NULL, "
                "parent_state_id TEXT NOT NULL, child_state_id TEXT, "
                "UNIQUE (run_id, child_attempt_id))"
            )
            self._connection.commit()
            return self
        except BaseException:
            if self._connection is not None:
                self._connection.close()
                self._connection = None
            self._temporary.cleanup()
            self._temporary = None
            raise

    def __exit__(self, _exc_type: object, _exc: object, _traceback: object) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None
        if self._temporary is not None:
            self._temporary.cleanup()
            self._temporary = None

    @property
    def connection(self) -> sqlite3.Connection:
        if self._connection is None:
            raise RuntimeError("replay row spool is not open")
        return self._connection

    @staticmethod
    def _key_value(*, payload: str, field: str, value: Any) -> str | int:
        if field in _INTEGER_PRIMARY_KEY_FIELDS:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ReplaySourceError(
                    f"{payload} primary key {field} must be an integer"
                )
            return value
        if not isinstance(value, str) or not value:
            raise ReplaySourceError(
                f"{payload} primary key {field} must be a nonempty string"
            )
        return value

    def add_rows(
        self, field_name: str, rows: Sequence[Mapping[str, Any]]
    ) -> None:
        key_fields = PACKED_SORT_CONTRACTS[field_name]
        placeholders = ", ".join("?" for _ in range(len(key_fields) + 1))
        statement = f"INSERT INTO payload_{field_name} VALUES ({placeholders})"
        for row in rows:
            keys = tuple(
                self._key_value(
                    payload=field_name, field=key_field, value=row.get(key_field)
                )
                for key_field in key_fields
            )
            try:
                self.connection.execute(
                    statement,
                    (*keys, sqlite3.Binary(canonical_json_bytes(row))),
                )
                if field_name == "parent_selections":
                    self.connection.execute(
                        "INSERT INTO parent_origins VALUES (?, ?, ?, ?)",
                        (
                            row["run_id"],
                            row["parent_selection_id"],
                            row["selection_batch_id"],
                            row["selected_state_id"],
                        ),
                    )
                elif field_name == "child_attempts":
                    self.connection.execute(
                        "INSERT INTO child_origins VALUES (?, ?, ?, ?, ?, ?)",
                        (
                            row["run_id"],
                            row["child_attempt_id"],
                            row["parent_selection_id"],
                            row["selection_batch_id"],
                            row["parent_state_id"],
                            row.get("child_state_id"),
                        ),
                    )
            except sqlite3.IntegrityError as exc:
                key = {name: row.get(name) for name in key_fields}
                if field_name == "parent_selections":
                    detail = "duplicate parent_selection_id across rollouts"
                elif field_name == "child_attempts":
                    detail = "duplicate child_attempt_id across rollouts"
                else:
                    detail = f"duplicate primary key in {field_name}: {key}"
                raise ReplaySourceError(detail) from exc

    def add_packed(self, rows: PackedRows) -> None:
        for field_name in PACKED_SORT_CONTRACTS:
            self.add_rows(field_name, getattr(rows, field_name))

    def commit(self) -> None:
        self.connection.commit()

    def iter_rows(
        self, field_name: str, *, run_id: str | None = None
    ) -> Iterator[dict[str, Any]]:
        key_fields = PACKED_SORT_CONTRACTS[field_name]
        ordering = ", ".join(f"key_{index}" for index in range(len(key_fields)))
        if run_id is None:
            cursor = self.connection.execute(
                f"SELECT row_json FROM payload_{field_name} ORDER BY {ordering}"
            )
        else:
            # Every canonical packed-table primary key starts with run_id.
            cursor = self.connection.execute(
                f"SELECT row_json FROM payload_{field_name} "
                f"WHERE key_0 = ? ORDER BY {ordering}",
                (run_id,),
            )
        for (encoded,) in cursor:
            decoded = json.loads(bytes(encoded))
            if not isinstance(decoded, dict):
                raise ReplaySourceError(f"spooled {field_name} row is not an object")
            yield decoded

    def count(self, field_name: str, *, run_id: str | None = None) -> int:
        if run_id is None:
            row = self.connection.execute(
                f"SELECT COUNT(*) FROM payload_{field_name}"
            ).fetchone()
        else:
            row = self.connection.execute(
                f"SELECT COUNT(*) FROM payload_{field_name} WHERE key_0 = ?",
                (run_id,),
            ).fetchone()
        assert row is not None
        return int(row[0])

    def last_row(self, field_name: str, *, run_id: str) -> dict[str, Any] | None:
        key_fields = PACKED_SORT_CONTRACTS[field_name]
        ordering = ", ".join(
            f"key_{index} DESC" for index in range(len(key_fields))
        )
        row = self.connection.execute(
            f"SELECT row_json FROM payload_{field_name} "
            f"WHERE key_0 = ? ORDER BY {ordering} LIMIT 1",
            (run_id,),
        ).fetchone()
        if row is None:
            return None
        decoded = json.loads(bytes(row[0]))
        if not isinstance(decoded, dict):
            raise ReplaySourceError(f"spooled {field_name} row is not an object")
        return decoded

    def parent_origin(self, run_id: str, parent_id: str) -> dict[str, Any] | None:
        row = self.connection.execute(
            "SELECT parent_selection_id, selection_batch_id, selected_state_id "
            "FROM parent_origins WHERE run_id = ? AND parent_selection_id = ?",
            (run_id, parent_id),
        ).fetchone()
        if row is None:
            return None
        return {
            "parent_selection_id": row[0],
            "selection_batch_id": row[1],
            "selected_state_id": row[2],
        }

    def child_origin(self, run_id: str, child_id: str) -> dict[str, Any] | None:
        row = self.connection.execute(
            "SELECT child_attempt_id, parent_selection_id, selection_batch_id, "
            "parent_state_id, child_state_id FROM child_origins "
            "WHERE run_id = ? AND child_attempt_id = ?",
            (run_id, child_id),
        ).fetchone()
        if row is None:
            return None
        return {
            "child_attempt_id": row[0],
            "parent_selection_id": row[1],
            "selection_batch_id": row[2],
            "parent_state_id": row[3],
            "child_state_id": row[4],
        }


@dataclass(frozen=True)
class NormalizedAttemptLedgers:
    """Canonical source-ledger projection shared by pack and online audit.

    This projection deliberately contains no replay-policy fields.  It is a
    normalized view of the source selector call and its optional observed
    child/event evidence, so online and replay artifacts cannot silently drift
    in their FK, failure-event, or inserted-generation semantics.
    """

    contract: AdapterContract
    run_id: str
    rollout_id: int
    attempt_uuid: str
    selection_batch_id: str
    raw_selectors: tuple[dict[str, Any], ...]
    parent_selections: tuple[dict[str, Any], ...]
    child_attempts: tuple[dict[str, Any], ...]
    sampler_events: tuple[dict[str, Any], ...]
    generation_edges: tuple[dict[str, Any], ...]
    parent_bundles: tuple[dict[str, Any], ...]
    retention_events: tuple[dict[str, Any], ...]
    puct_dynamics: tuple[dict[str, Any], ...]


def _parse_run(value: str) -> RunSpec:
    if "=" not in value:
        raise argparse.ArgumentTypeError("--run must use LABEL=PATH")
    label, raw_path = value.split("=", 1)
    label, raw_path = label.strip(), raw_path.strip()
    if not LABEL_PATTERN.fullmatch(label) or not raw_path:
        raise argparse.ArgumentTypeError("--run must use a valid LABEL=PATH")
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
        raise argparse.ArgumentTypeError("thresholds must be finite CSV floats") from exc
    if not result or any(not math.isfinite(item) for item in result):
        raise argparse.ArgumentTypeError("thresholds must be finite CSV floats")
    if len(result) != len(set(result)):
        raise argparse.ArgumentTypeError("thresholds must be unique")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("pack", help="normalize raw runs into a portable source")
    pack.add_argument("--run", action="append", type=_parse_run, required=True)
    pack.add_argument("--total-rollouts", type=_positive_int, required=True)
    pack.add_argument("--out-dir", type=Path, required=True)
    pack.add_argument(
        "--scratch-dir",
        type=Path,
        help=(
            "persistent-disk parent for the bounded SQLite spool; defaults to "
            "the output leaf's parent, never the system temporary directory"
        ),
    )
    pack.add_argument("--raw-score-direction", choices=("minimize", "maximize"))
    pack.add_argument("--raw-score-thresholds", type=_thresholds)
    return parser


def _exact_int(value: Any, *, field: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ReplaySourceError(f"{field} must be an integer >= {minimum}")
    return value


def _nonempty(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ReplaySourceError(f"{field} must be a non-empty string")
    return value


def _finite(value: Any, *, field: str, nullable: bool = False) -> float | None:
    result = finite_float(value)
    if result is None:
        if nullable and value is None:
            return None
        raise ReplaySourceError(f"{field} must be finite")
    return result


def _relative_close(left: Any, right: Any, tolerance: float = 1e-12) -> bool:
    a, b = finite_float(left), finite_float(right)
    if a is None or b is None:
        return False
    if a == 0.0 and b == 0.0:
        return True
    return abs(a - b) <= tolerance * max(abs(a), abs(b))


def _hash_object(value: Mapping[str, Any]) -> str:
    return "sha256:" + hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _reject_puct_v4_replay_root(path: Path) -> None:
    """Keep canonical PUCT V4 outside the replay capability boundary."""

    manifest_path = path / MANIFEST_FILE
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if (
        isinstance(manifest, Mapping)
        and manifest.get("schema_version") == PUCT_ONLINE_AUDIT_SCHEMA_VERSION
    ):
        raise ReplaySourceError(
            "PUCT replay unsupported: canonical PUCT online audit v4 is not "
            "replay-pack eligible; PUCT V4 does not expand the DFT replay "
            "capability boundary"
        )


def _attempt_paths(spec: RunSpec, total_rollouts: int) -> tuple[Path, list[AttemptRef]]:
    try:
        raw_root = resolve_observed_root(spec.path).expanduser()
    except EvidenceAdapterError:
        # A derived PUCT audit has its own capability error. The V2 locator
        # only recognizes execution records and cannot name this boundary.
        input_path = spec.path.expanduser()
        if not input_path.is_symlink():
            _reject_puct_v4_replay_root(input_path)
        raise
    if raw_root.is_symlink():
        raise ReplaySourceError(f"audit root may not be a symlink: {raw_root}")
    root = raw_root.resolve(strict=True)
    if not root.is_dir():
        raise ReplaySourceError(f"audit root is not a directory: {root}")
    _reject_puct_v4_replay_root(root)
    try:
        attempt_paths = find_observed_attempt_dirs(root, total_rollouts=total_rollouts)
    except (EvidenceAdapterError, FileNotFoundError, OSError, ValueError) as exc:
        raise ReplaySourceError(f"run {spec.label} has invalid latest attempts: {exc}") from exc
    attempts: list[AttemptRef] = []
    seen_uuids: set[str] = set()
    for rollout_id, attempt_path in enumerate(attempt_paths):
        try:
            identity = read_observed_attempt_header(attempt_path)
        except EvidenceAdapterError as exc:
            raise ReplaySourceError(str(exc)) from exc
        if identity.rollout_id != rollout_id:
            raise ReplaySourceError(f"observed rollout mismatch: {attempt_path}")
        attempt_uuid = identity.attempt_uuid
        if attempt_uuid in seen_uuids:
            raise ReplaySourceError(f"duplicate latest attempt UUID: {attempt_uuid}")
        seen_uuids.add(attempt_uuid)
        attempts.append(
            AttemptRef(
                path=attempt_path,
                rollout_id=rollout_id,
                attempt_uuid=attempt_uuid,
                run_id=identity.run_id,
            )
        )
    return root, attempts


def _load_attempt_ref(
    reference: AttemptRef, *, run_label: str
) -> CanonicalObservedAttempt:
    """Load and bind one attempt after lightweight cohort path preflight."""

    try:
        attempt = load_observed_attempt(
            reference.path, run_label=run_label
        )
    except EvidenceAdapterError as exc:
        raise ReplaySourceError(str(exc)) from exc
    if isinstance(attempt, PuctObservedAttempt):
        raise ReplaySourceError(
            "PUCT replay unsupported: canonical PUCT observed evidence is not "
            "replay-pack eligible; "
            "PUCT v4 does not expand the DFT replay capability boundary"
        )
    identity = attempt.canonical.source.identity
    if (
        identity.rollout_id != reference.rollout_id
        or identity.attempt_uuid != reference.attempt_uuid
        or identity.run_id != reference.run_id
    ):
        raise ReplaySourceError(
            f"latest/attempt identity mismatch: {reference.path}"
        )
    return attempt


def _adapter_contract(attempt: CanonicalObservedAttempt) -> AdapterContract:
    """Read the version-neutral contract produced by the evidence adapter."""

    if isinstance(attempt, PuctObservedAttempt):
        raise ReplaySourceError(
            "PUCT replay unsupported: canonical PUCT observed evidence is not "
            "replay-pack eligible; "
            "PUCT v4 does not expand the DFT replay capability boundary"
        )
    source = attempt.canonical.source.contract
    return AdapterContract(
        adapter_id=source.adapter_id,
        source_schema=source.raw_schema_version,
        selector_schema=source.selector_schema_version,
        source_allocation_type=source.allocation_type,
        k=source.k,
        pool_multiplier=source.pool_multiplier,
        candidate_pool_policy=source.candidate_pool_policy,
        r_target=source.r_target,
        frontier_prior_c=source.frontier_prior_c,
        lineage_weighting=source.lineage_weighting,
    )


def _validated_replay_contract(
    attempt: CanonicalObservedAttempt, *, total_rollouts: int
) -> AdapterContract:
    """Apply replay eligibility above the canonical evidence boundary."""

    mapped = _adapter_contract(attempt)
    manifest = attempt.manifest
    context = str(attempt.path)
    if mapped.adapter_id != "execution_evidence_v2_canonical_dft":
        raise ReplaySourceError(
            f"{context}: unsupported canonical adapter {mapped.adapter_id!r}"
        )
    for field_name, expected in {
        "write_completion_status": "complete",
        "pending_state": "drained_clean",
        "selection_batch_count": 1,
        "selection_call_indices_seen": [0],
    }.items():
        if manifest.get(field_name) != expected:
            raise ReplaySourceError(
                f"{context}:{field_name} mismatch: expected {expected!r}, "
                f"got {manifest.get(field_name)!r}"
            )
    if mapped.source_allocation_type == "ranked_topk":
        if manifest.get("effective_lambda") is not None:
            raise ReplaySourceError(f"{context}: ranked selector carries lambda")
    elif mapped.source_allocation_type in {"max"}:
        effective_lambda = _finite(
            manifest.get("effective_lambda"), field=f"{context}:effective_lambda"
        )
        assert effective_lambda is not None
        if not 0.0 <= effective_lambda <= 1.0:
            raise ReplaySourceError(f"{context}: lambda outside [0,1]")
        if (
            manifest.get("problem_root_id") != PROBLEM_ROOT_ID
            or manifest.get("allocation_topology_policy")
            != PROBLEM_ROOT_TOPOLOGY_POLICY
        ):
            raise ReplaySourceError(f"{context}: shared-root topology mismatch")
        policy_payload = manifest.get("lambda_policy_attestation")
        if mapped.source_allocation_type == "max" and policy_payload is None:
            raise ReplaySourceError(
                f"{context}: canonical Max source requires a lambda policy attestation"
            )
        if policy_payload is not None:
            try:
                policy = parse_lambda_policy(policy_payload)
                horizon = _exact_int(
                    manifest.get("lambda_total_rollouts"), field="lambda_total_rollouts", minimum=1
                )
                resolution = resolve_lambda(
                    policy,
                    LambdaContext(
                        rollout_id=_exact_int(
                            manifest.get("rollout_id"), field="rollout_id"
                        ),
                        total_rollouts=horizon,
                    ),
                )
            except ValueError as exc:
                raise ReplaySourceError(
                    f"{context}: invalid lambda policy: {exc}"
                ) from exc
            if horizon > total_rollouts:
                raise ReplaySourceError(f"{context}: lambda policy horizon mismatch")
            if not _relative_close(effective_lambda, resolution.value):
                raise ReplaySourceError(f"{context}: effective lambda parity failed")
            progress = manifest.get("lambda_progress")
            if resolution.progress is None:
                if progress is not None:
                    raise ReplaySourceError(f"{context}: lambda progress parity failed")
            elif not _relative_close(progress, resolution.progress):
                raise ReplaySourceError(f"{context}: lambda progress parity failed")
    else:
        raise ReplaySourceError(
            f"{context}: unsupported allocation type {mapped.source_allocation_type!r}"
        )
    if not 0.0 < mapped.frontier_prior_c <= 1.0:
        raise ReplaySourceError(f"{context}: frontier prior is outside (0,1]")
    for field_name in (
        "target_selected_parent_count",
        "expected_parent_slots",
        "selected_parent_count",
        "realized_parent_count",
    ):
        if manifest.get(field_name) != mapped.k:
            raise ReplaySourceError(f"{context}:{field_name} != K")
    return mapped


def _batch_identity(
    attempt: CanonicalObservedAttempt, k: int
) -> tuple[str, int, str, str, list[dict[str, Any]]]:
    manifest = attempt.manifest
    run_id = _nonempty(manifest.get("run_id"), field="manifest.run_id")
    rollout_id = _exact_int(manifest.get("rollout_id"), field="manifest.rollout_id")
    attempt_uuid = _nonempty(
        manifest.get("attempt_uuid"), field="manifest.attempt_uuid"
    )
    if len(attempt.selectors) != k:
        raise ReplaySourceError(f"{attempt.path}: expected exactly K selector rows")
    selectors = sorted(
        (dict(row) for row in attempt.selectors),
        key=lambda row: _exact_int(row.get("selector_slot"), field="selector_slot"),
    )
    if [row.get("selector_slot") for row in selectors] != list(range(k)):
        raise ReplaySourceError(f"{attempt.path}: selector slots are not contiguous")
    batch_ids = {row.get("selection_batch_id") for row in selectors}
    if len(batch_ids) != 1:
        raise ReplaySourceError(f"{attempt.path}: expected one selection batch")
    batch_id = _nonempty(next(iter(batch_ids)), field="selection_batch_id")
    selected = []
    parent_selection_ids: set[str] = set()
    for row in selectors:
        for field_name, expected in (
            ("run_id", run_id),
            ("rollout_id", rollout_id),
            ("attempt_uuid", attempt_uuid),
            ("selection_batch_id", batch_id),
            ("selection_status", "realized"),
        ):
            if row.get(field_name) != expected:
                raise ReplaySourceError(f"{attempt.path}: selector {field_name} mismatch")
        selected.append(_nonempty(row.get("selected_state_id"), field="selected_state_id"))
        parent_selection_ids.add(
            _nonempty(row.get("parent_selection_id"), field="parent_selection_id")
        )
    if len(set(selected)) != k or len(parent_selection_ids) != k:
        raise ReplaySourceError(f"{attempt.path}: selected/parent IDs are not unique")
    return run_id, rollout_id, attempt_uuid, batch_id, selectors


def _midrank_priors(snapshots: Sequence[CandidateSnapshot]) -> dict[str, float]:
    finite = [(item.state_id, finite_float(item.state_value)) for item in snapshots]
    result: dict[str, float] = {item.state_id: 0.0 for item in snapshots}
    finite = [(state_id, value) for state_id, value in finite if value is not None]
    ordered = sorted(((sid, float(value)) for sid, value in finite), key=lambda item: (-item[1], item[0]))
    cursor = 0
    while cursor < len(ordered):
        end = cursor + 1
        while end < len(ordered) and ordered[end][1] == ordered[cursor][1]:
            end += 1
        midrank = ((cursor + 1) + end) / 2.0
        prior = (len(ordered) - midrank + 1.0) / len(ordered)
        for state_id, _value in ordered[cursor:end]:
            result[state_id] = float(prior)
        cursor = end
    return result


def _lineage(raw: Mapping[str, Any], *, context: str) -> Any:
    historical = raw.get("historical_lineage_path")
    retained = raw.get("retained_lineage_path")
    if retained is None:
        retained = historical
    retained_depth = raw.get("retained_depth")
    if retained_depth is None and isinstance(retained, list):
        retained_depth = len(retained) - 1
    truncated = raw.get("lineage_truncated_by_retention")
    if truncated is None and isinstance(historical, list) and isinstance(retained, list):
        truncated = historical != retained
    try:
        return validate_lineage_evidence(
            state_id=raw.get("candidate_state_id"),
            historical_path=historical,
            retained_path=retained,
            historical_depth=raw.get("historical_depth"),
            retained_depth=retained_depth,
            path_source=raw.get("lineage_path_source"),
            retention_truncated=truncated,
        )
    except GenealogyError as exc:
        raise ReplaySourceError(f"{context}: {exc}") from exc


def _normalize_candidates(
    attempt: CanonicalObservedAttempt,
    *,
    contract: AdapterContract,
    run_label: str,
    run_id: str,
    rollout_id: int,
    attempt_uuid: str,
    batch_id: str,
    selectors: Sequence[Mapping[str, Any]],
    history: Sequence[BundleEvidence],
    production_history_attestation_available: bool,
) -> tuple[list[dict[str, Any]], tuple[str, ...]]:
    context = str(attempt.path)
    if len(attempt.candidates) < contract.k:
        raise ReplaySourceError(f"{context}: candidate source is smaller than K")
    selected_by_id = {
        _nonempty(row.get("selected_state_id"), field="selected_state_id"):
        _exact_int(row.get("selector_slot"), field="selector_slot")
        for row in selectors
    }
    # Candidate rows can be the largest in-memory source table.  They are
    # immutable inputs here, so retain references instead of duplicating every
    # raw dict before producing the normalized portable row.
    raw_by_id: dict[str, Mapping[str, Any]] = {}
    evidence_by_id: dict[str, Any] = {}
    snapshots: list[CandidateSnapshot] = []
    archive_indices: set[int] = set()
    initial_ids: set[str] = set()
    for index, input_row in enumerate(attempt.candidates):
        raw = input_row
        state_id = _nonempty(raw.get("candidate_state_id"), field=f"candidate[{index}].state_id")
        if state_id in raw_by_id or state_id == PROBLEM_ROOT_ID:
            raise ReplaySourceError(f"{context}: duplicate or reserved candidate ID {state_id}")
        for field_name, expected in (
            ("run_id", run_id),
            ("rollout_id", rollout_id),
            ("attempt_uuid", attempt_uuid),
            ("selection_batch_id", batch_id),
        ):
            if raw.get(field_name) != expected:
                raise ReplaySourceError(f"{context}: candidate {field_name} mismatch")
        archive_index = _exact_int(
            raw.get("archive_index"), field=f"{state_id}.archive_index"
        )
        if archive_index in archive_indices:
            raise ReplaySourceError(f"{context}: duplicate archive index")
        archive_indices.add(archive_index)
        evidence = _lineage(raw, context=f"{context}:candidate[{state_id}]")
        is_initial = raw.get("is_initial_state")
        if not isinstance(is_initial, bool):
            raise ReplaySourceError(f"{context}: candidate is_initial_state must be boolean")
        if is_initial:
            if evidence.historical_path != (state_id,):
                raise ReplaySourceError(f"{context}: initial candidate lineage is invalid")
            initial_ids.add(state_id)
        if raw.get("root_state_id") != evidence.historical_path[0]:
            raise ReplaySourceError(f"{context}: root_state_id mismatch")
        state_value = _finite(
            raw.get("rank_state_value"),
            field=f"{state_id}.rank_state_value",
            nullable=True,
        )
        snapshots.append(
            CandidateSnapshot(
                state_id=state_id,
                archive_index=archive_index,
                state_value=state_value,
                ranking_depth=evidence.historical_depth,
                lineage_path_ids_root_to_self=evidence.historical_path,
            )
        )
        raw_by_id[state_id] = raw
        evidence_by_id[state_id] = evidence
    roots = {item.historical_path[0] for item in evidence_by_id.values()}
    if roots != initial_ids or not initial_ids:
        raise ReplaySourceError(f"{context}: lineage roots do not equal initial candidates")

    quality: list[QualityCandidate] = []
    recomputed_priors = _midrank_priors(snapshots)
    production = (
        select_dft_parents(
            DFTSelectionRequest(
                candidates=tuple(snapshots),
                history=tuple(history),
                current_rollout_id=rollout_id,
                r_target=contract.r_target,
                k=contract.k,
                frontier_prior_c=contract.frontier_prior_c,
                allocation_type="ranked_topk",
                lc_lambda=None,
                initial_state_ids=tuple(sorted(initial_ids)),
            )
        )
        if production_history_attestation_available
        else None
    )
    production_by_id = (
        {item.state_id: item for item in production.ranked_candidates}
        if production is not None
        else {}
    )
    for snapshot in snapshots:
        raw = raw_by_id[snapshot.state_id]
        archived_q = _finite(raw.get("quality_score"), field="quality_score")
        archived_prior = _finite(raw.get("parent_prior"), field="parent_prior")
        exact_count = _exact_int(
            raw.get("exact_evidence_count"), field="exact_evidence_count"
        )
        exact_mean = _finite(
            raw.get("exact_tail_mean"), field="exact_tail_mean", nullable=True
        )
        if (exact_count > 0) != (exact_mean is not None):
            raise ReplaySourceError(f"{context}: canonical exact count/mean mismatch")
        parent_prior = recomputed_priors[snapshot.state_id]
        if not _relative_close(archived_prior, parent_prior):
            raise ReplaySourceError(f"{context}: canonical parent-prior parity failed")
        if exact_count:
            assert exact_mean is not None
            q_dft, expected_branch, expected_reason = exact_mean, OBSERVED_REUSE, None
        else:
            q_dft = contract.frontier_prior_c * parent_prior
            expected_branch = FRONTIER_PRIOR
            expected_reason = raw.get("frontier_prior_reason")
            if expected_reason not in {NO_EXACT_HISTORY, REFERENCE_UNAVAILABLE}:
                raise ReplaySourceError(f"{context}: canonical frontier reason invalid")
        if not _relative_close(archived_q, q_dft):
            raise ReplaySourceError(f"{context}: canonical q parity failed")
        if raw.get("quality_branch") != expected_branch:
            raise ReplaySourceError(f"{context}: canonical quality branch parity failed")
        if raw.get("frontier_prior_reason") != expected_reason:
            raise ReplaySourceError(f"{context}: canonical frontier reason parity failed")
        value_is_finite = snapshot.state_value is not None
        finite_value = float(snapshot.state_value) if value_is_finite else None
        parent_prior_source = "finite_value_midrank" if value_is_finite else "nonfinite_floor"
        fallback = not value_is_finite
        if raw.get("value_is_finite") is not value_is_finite:
            raise ReplaySourceError(f"{context}: canonical finite-value marker parity failed")
        archived_finite = finite_float(raw.get("rank_state_value"))
        if finite_value is None:
            if archived_finite is not None:
                raise ReplaySourceError(f"{context}: canonical finite-value parity failed")
        elif not _relative_close(archived_finite, finite_value):
            raise ReplaySourceError(f"{context}: canonical finite-value parity failed")
        if raw.get("parent_prior_source") != parent_prior_source:
            raise ReplaySourceError(f"{context}: canonical prior-source parity failed")
        if raw.get("parent_prior_fallback_used") is not fallback:
            raise ReplaySourceError(f"{context}: canonical prior-fallback parity failed")
        scored = production_by_id.get(snapshot.state_id)
        if scored is not None:
            if (
                not _relative_close(scored.parent_prior, parent_prior)
                or not _relative_close(scored.q_dft, q_dft)
                or scored.quality_branch != expected_branch
                or scored.frontier_prior_reason != expected_reason
                or scored.exact_evidence_count != exact_count
                or (
                    exact_mean is None
                    and scored.exact_tail_mean is not None
                )
                or (
                    exact_mean is not None
                    and not _relative_close(scored.exact_tail_mean, exact_mean)
                )
            ):
                raise ReplaySourceError(
                    f"{context}: production history quality attestation failed"
                )
        quality.append(
            QualityCandidate(
                candidate=snapshot,
                value_is_finite=value_is_finite,
                finite_value=finite_value,
                value_sort_key=finite_value if finite_value is not None else float("-inf"),
                parent_prior=parent_prior,
                parent_prior_source=parent_prior_source,
                parent_prior_fallback_used=fallback,
                q_dft=float(q_dft),
                quality_branch=expected_branch,
                frontier_prior_reason=expected_reason,
                exact_evidence_count=exact_count,
                exact_tail_mean=exact_mean,
            )
        )

    ranked, pool_count, _ = ranked_top_m_top_k(
        quality,
        rank_key=dft_quality_ranking_key,
        k=contract.k,
        pool_multiplier=contract.pool_multiplier,
        candidate_pool_policy=contract.candidate_pool_policy,
    )
    expected_pool_count = (
        len(ranked)
        if contract.candidate_pool_policy == FULL_SOURCE_POOL_POLICY
        else min(len(ranked), contract.k * contract.pool_multiplier)
    )
    if pool_count != expected_pool_count:
        raise ReplaySourceError(f"{context}: canonical pool count mismatch")
    allocation = build_allocation_candidates(ranked[:pool_count], initial_state_ids=tuple(sorted(initial_ids)),
        lineage_weighting=contract.lineage_weighting)
    allocation_by_id = {item.quality.candidate.state_id: item for item in allocation}
    normalized: list[dict[str, Any]] = []
    for source_rank, item in enumerate(ranked, start=1):
        state_id = item.candidate.state_id
        raw = raw_by_id[state_id]
        evidence = evidence_by_id[state_id]
        if raw.get("source_rank") != source_rank:
            raise ReplaySourceError(f"{context}: archived canonical source-rank parity failed")
        archived_pool = raw.get("in_candidate_pool") is True
        if archived_pool != (source_rank <= pool_count):
            raise ReplaySourceError(f"{context}: archived canonical pool parity failed")
        if raw.get("selected_slot") != selected_by_id.get(state_id):
            raise ReplaySourceError(f"{context}: archived canonical selected-slot parity failed")
        geometry = allocation_by_id.get(state_id)
        normalized.append(
            {
                "run_label": run_label,
                "run_id": run_id,
                "rollout_id": rollout_id,
                "attempt_uuid": attempt_uuid,
                "selection_batch_id": batch_id,
                "candidate_state_id": state_id,
                "candidate_program_id": raw.get("candidate_program_id"),
                "archive_index": item.candidate.archive_index,
                "rank_state_value": item.finite_value,
                "value_is_finite": item.value_is_finite,
                "finite_value": item.finite_value,
                "historical_depth": evidence.historical_depth,
                "retained_depth": evidence.retained_depth,
                "historical_lineage_path": list(evidence.historical_path),
                "retained_lineage_path": list(evidence.retained_path),
                "lineage_path_source": evidence.path_source,
                "lineage_truncated_by_retention": evidence.retention_truncated,
                "parent_state_id": raw.get("parent_state_id"),
                "is_initial_state": raw.get("is_initial_state"),
                "canonical_source_rank": source_rank,
                "canonical_pool_rank": source_rank if source_rank <= pool_count else None,
                "in_canonical_candidate_pool": source_rank <= pool_count,
                "source_selected_slot": selected_by_id.get(state_id),
                "parent_prior": item.parent_prior,
                "parent_prior_source": item.parent_prior_source,
                "parent_prior_fallback_used": item.parent_prior_fallback_used,
                "q_dft": item.q_dft,
                "quality_branch": item.quality_branch,
                "frontier_prior_reason": item.frontier_prior_reason,
                "exact_evidence_count": item.exact_evidence_count,
                "exact_tail_mean": item.exact_tail_mean,
                "geometry_feature_path": list(geometry.feature_path) if geometry else None,
                "geometry_phi": (
                    [{"feature_id": key, "weight": value} for key, value in geometry.phi]
                    if geometry else None
                ),
                "puct_score": finite_float(raw.get("puct_score")),
                "puct_Q": finite_float(raw.get("puct_q")),
                "puct_bonus": finite_float(raw.get("puct_bonus")),
                "puct_n": (
                    raw.get("puct_visit_count")
                    if type(raw.get("puct_visit_count")) is int
                    else None
                ),
                "observed_archive_only": True,
            }
        )
    return normalized, tuple(sorted(initial_ids))


def _normalized_parent_selections(
    selectors: Sequence[Mapping[str, Any]], *, run_label: str
) -> list[dict[str, Any]]:
    return [{**dict(source), "run_label": run_label} for source in selectors]


def _validate_parent_selection_candidate_parity(
    *,
    attempt: CanonicalObservedAttempt,
    selectors: Sequence[Mapping[str, Any]],
    candidates: Sequence[Mapping[str, Any]],
) -> None:
    """Join every selected-parent snapshot back to its candidate row.

    Selector rows intentionally duplicate the snapshot used to launch a
    parent bundle.  Treating those fields as unrelated payload loses the main
    audit invariant: the selected depth, lineage, rank, and quality must be
    the values of the selected candidate in that exact batch.
    """

    normalized_by_id = {
        str(row["candidate_state_id"]): row for row in candidates
    }
    selected_ids: set[str] = set()
    for selector in selectors:
        state_id = _nonempty(
            selector.get("selected_state_id"), field="selector.selected_state_id"
        )
        candidate = normalized_by_id.get(state_id)
        if candidate is None:
            raise ReplaySourceError(
                f"{attempt.path}: selector references unknown candidate {state_id!r}"
            )
        slot = _exact_int(selector.get("selector_slot"), field="selector_slot")
        if candidate.get("source_selected_slot") != slot:
            raise ReplaySourceError(
                f"{attempt.path}: selector/candidate selected-slot parity failed"
            )
        selected_ids.add(state_id)
        stable_pairs = {
            "selected_historical_depth": "historical_depth",
            "selected_retained_depth": "retained_depth",
            "historical_lineage_path": "historical_lineage_path",
            "retained_lineage_path": "retained_lineage_path",
            "lineage_path_source": "lineage_path_source",
            "lineage_truncated_by_retention": "lineage_truncated_by_retention",
            "selected_program_id": "candidate_program_id",
            "selected_parent_state_id": "parent_state_id",
            "source_selected_rank": "canonical_source_rank",
            "source_selected_pool_rank": "canonical_pool_rank",
            "selected_parent_prior": "parent_prior",
            "source_selected_q": "q_dft",
            "selected_quality_branch": "quality_branch",
            "selected_frontier_prior_reason": "frontier_prior_reason",
            "selected_exact_evidence_count": "exact_evidence_count",
            "selected_exact_tail_mean": "exact_tail_mean",
        }
        finite_fields = {
            "source_selected_q",
            "selected_parent_prior",
            "selected_exact_tail_mean",
        }
        for selected_field, candidate_field in stable_pairs.items():
            selected_value = selector.get(selected_field)
            candidate_value = candidate.get(candidate_field)
            matches = (
                (
                    selected_value is None
                    and candidate_value is None
                    or _relative_close(selected_value, candidate_value)
                )
                if selected_field in finite_fields
                else selected_value == candidate_value
            )
            if not matches:
                raise ReplaySourceError(
                    f"{attempt.path}: selected candidate attestation drift for "
                    f"{selected_field}"
                )

    marked_selected = {
        str(row["candidate_state_id"])
        for row in candidates
        if row.get("source_selected_slot") is not None
    }
    if marked_selected != selected_ids:
        raise ReplaySourceError(
            f"{attempt.path}: candidate/selector selected set parity failed"
        )
    return

def normalize_run_subject_foreign_keys(
    *,
    parent_selections: Sequence[Mapping[str, Any]],
    child_attempts: Sequence[Mapping[str, Any]],
    sampler_events: Sequence[Mapping[str, Any]],
) -> None:
    """Validate event subject-origin references across a complete source run.

    Causal identifiers are attempt-local and are checked while normalizing the
    event.  Subject identifiers describe the entity's origin and can point to
    an earlier rollout; here we resolve those references against the complete
    run and verify their associated batch/parent/state identities instead of
    merely checking that an opaque ID appears somewhere.
    """

    try:
        validate_run_subject_foreign_keys(
            parent_selections=parent_selections,
            child_attempts=child_attempts,
            sampler_events=sampler_events,
        )
    except EvidenceAdapterError as exc:
        raise ReplaySourceError(str(exc)) from exc
    return

def _validate_spooled_run_subject_foreign_keys(
    spool: _ReplayRowSpool, *, run_id: str
) -> None:
    """Disk-backed equivalent of ``normalize_run_subject_foreign_keys``."""

    for event in spool.iter_rows("sampler_events", run_id=run_id):
        subject_parent_id = event.get("subject_parent_selection_id")
        subject_child_id = event.get("subject_child_attempt_id")
        parent = (
            spool.parent_origin(run_id, str(subject_parent_id))
            if subject_parent_id is not None
            else None
        )
        child = (
            spool.child_origin(run_id, str(subject_child_id))
            if subject_child_id is not None
            else None
        )
        if subject_parent_id is not None and parent is None:
            raise ReplaySourceError(
                f"run {run_id}: subject-origin event subject_parent_selection_id FK mismatch"
            )
        if subject_child_id is not None and child is None:
            raise ReplaySourceError(
                f"run {run_id}: subject-origin event subject_child_attempt_id FK mismatch"
            )
        if parent is not None and child is not None and (
            child.get("parent_selection_id") != parent.get("parent_selection_id")
        ):
            raise ReplaySourceError(
                f"run {run_id}: event subject child/parent origins disagree"
            )
        subject_batch = event.get("subject_selection_batch_id")
        origin_batches = {
            str(row["selection_batch_id"])
            for row in (parent, child)
            if row is not None
        }
        if subject_batch is not None and (
            not origin_batches or origin_batches != {str(subject_batch)}
        ):
            raise ReplaySourceError(
                f"run {run_id}: event subject selection-batch origin mismatch"
            )
        subject_parent_state = event.get("subject_parent_state_id")
        if subject_parent_state is not None:
            expected_parent_states = {
                str(value)
                for value in (
                    parent.get("selected_state_id") if parent is not None else None,
                    child.get("parent_state_id") if child is not None else None,
                )
                if value is not None
            }
            if expected_parent_states != {str(subject_parent_state)}:
                raise ReplaySourceError(
                    f"run {run_id}: event subject parent-state origin mismatch"
                )
        if event.get("event_reason") == "inserted":
            if child is None:
                raise ReplaySourceError(
                    f"run {run_id}: inserted event lacks resolvable child origin"
                )
            if (
                event.get("subject_state_id") != child.get("child_state_id")
                or event.get("subject_parent_state_id")
                != child.get("parent_state_id")
            ):
                raise ReplaySourceError(
                    f"run {run_id}: inserted event child/parent identity mismatch"
                )


def _normalized_selector_trace(
    attempt: CanonicalObservedAttempt,
    *,
    contract: AdapterContract,
    run_label: str,
    candidates: Sequence[Mapping[str, Any]],
    initial_state_ids: Sequence[str],
    selectors: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    if not attempt.allocation_slot_trace:
        return []

    quality_by_rank: list[QualityCandidate] = []
    for row in sorted(candidates, key=lambda item: int(item["canonical_source_rank"])):
        snapshot = CandidateSnapshot(
            state_id=str(row["candidate_state_id"]),
            archive_index=int(row["archive_index"]),
            state_value=finite_float(row.get("rank_state_value")),
            ranking_depth=int(row["historical_depth"]),
            lineage_path_ids_root_to_self=tuple(row["historical_lineage_path"]),
        )
        finite_value = finite_float(row.get("finite_value"))
        quality_by_rank.append(
            QualityCandidate(
                candidate=snapshot,
                value_is_finite=bool(row["value_is_finite"]),
                finite_value=finite_value,
                value_sort_key=finite_value if finite_value is not None else float("-inf"),
                parent_prior=float(row["parent_prior"]),
                parent_prior_source=str(row["parent_prior_source"]),
                parent_prior_fallback_used=bool(row["parent_prior_fallback_used"]),
                q_dft=float(row["q_dft"]),
                quality_branch=str(row["quality_branch"]),
                frontier_prior_reason=row.get("frontier_prior_reason"),
                exact_evidence_count=int(row["exact_evidence_count"]),
                exact_tail_mean=finite_float(row.get("exact_tail_mean")),
            )
        )
    pool_count = (
        len(quality_by_rank)
        if contract.candidate_pool_policy == FULL_SOURCE_POOL_POLICY
        else min(len(quality_by_rank), contract.k * contract.pool_multiplier)
    )
    pool_quality = tuple(quality_by_rank[:pool_count])
    if contract.source_allocation_type in {"max"}:
        allocation_candidates = build_allocation_candidates(
            pool_quality, initial_state_ids=tuple(initial_state_ids), lineage_weighting=contract.lineage_weighting
        )
        effective_lambda = _finite(
            attempt.manifest.get("effective_lambda"),
            field=f"{attempt.path}:effective_lambda",
        )
    else:
        allocation_candidates = tuple(
            AllocationCandidate(item, (), ()) for item in pool_quality
        )
        effective_lambda = None
    try:
        expected_selected, expected_trace = allocate_top_k(
            allocation_candidates,
            k=contract.k,
            allocation_type=contract.source_allocation_type,
            lc_lambda=effective_lambda,
        )
    except ValueError as exc:
        raise ReplaySourceError(
            f"{attempt.path}: could not reconstruct source allocation trace: {exc}"
        ) from exc
    archived_selected = tuple(
        str(row["selected_state_id"])
        for row in sorted(selectors, key=lambda row: int(row["selector_slot"]))
    )
    if expected_selected != archived_selected:
        raise ReplaySourceError(
            f"{attempt.path}: allocation trace selected-order parity failed"
        )

    expected_by_key = {(row.slot, row.state_id): row for row in expected_trace}
    actual_by_key: dict[tuple[int, str], Mapping[str, Any]] = {}

    def state_pairs(
        raw_value: Any, *, field: str, value_field: str
    ) -> tuple[tuple[str, float], ...]:
        if not isinstance(raw_value, list):
            raise ReplaySourceError(f"{attempt.path}: trace {field} must be a list")
        result: list[tuple[str, float]] = []
        seen: set[str] = set()
        for index, item in enumerate(raw_value):
            if not isinstance(item, dict):
                raise ReplaySourceError(
                    f"{attempt.path}: trace {field}[{index}] must be an object"
                )
            feature_id = _nonempty(
                item.get("feature_id"), field=f"trace.{field}[{index}].feature_id"
            )
            if feature_id in seen:
                raise ReplaySourceError(
                    f"{attempt.path}: trace {field} has duplicate feature IDs"
                )
            seen.add(feature_id)
            value = _finite(
                item.get(value_field),
                field=f"trace.{field}[{index}].{value_field}",
            )
            assert value is not None
            result.append((feature_id, value))
        return tuple(result)

    rows: list[dict[str, Any]] = []
    expected_identity = {
        "run_id": attempt.manifest.get("run_id"),
        "rollout_id": attempt.manifest.get("rollout_id"),
        "attempt_uuid": attempt.manifest.get("attempt_uuid"),
        "selection_batch_id": selectors[0].get("selection_batch_id"),
    }
    for raw in attempt.allocation_slot_trace:
        for field_name, expected_value in expected_identity.items():
            if raw.get(field_name) != expected_value:
                raise ReplaySourceError(
                    f"{attempt.path}: allocation trace {field_name} identity mismatch"
                )
        if raw.get("allocation_type") != contract.source_allocation_type:
            raise ReplaySourceError(
                f"{attempt.path}: allocation trace allocation_type mismatch"
            )
        slot = _exact_int(raw.get("slot"), field="trace.slot")
        state_id = _nonempty(
            raw.get("candidate_state_id"), field="trace.candidate_state_id"
        )
        key = (slot, state_id)
        if key in actual_by_key:
            raise ReplaySourceError(f"{attempt.path}: duplicate allocation trace key {key!r}")
        actual_by_key[key] = raw
        expected = expected_by_key.get(key)
        if expected is None:
            raise ReplaySourceError(
                f"{attempt.path}: allocation trace candidate/slot FK mismatch"
            )
        marginal = _finite(raw.get("marginal_gain"), field="trace.marginal")
        score = _finite(raw.get("allocation_score"), field="trace.allocation_score")
        slot_rank = _exact_int(raw.get("slot_rank"), field="trace.slot_rank", minimum=1)
        selected = raw.get("selected_at_slot")
        if not isinstance(selected, bool):
            raise ReplaySourceError(
                f"{attempt.path}: trace.selected_at_slot must be boolean"
            )
        before = state_pairs(
            raw.get("residual_before"),
            field="residual_before",
            value_field="residual",
        )
        after = state_pairs(
            raw.get("residual_after"),
            field="residual_after",
            value_field="residual",
        )
        covered_before = state_pairs(
            raw.get("covered_best_before", []),
            field="covered_best_before",
            value_field="covered_best",
        )
        covered_after = state_pairs(
            raw.get("covered_best_after", []),
            field="covered_best_after",
            value_field="covered_best",
        )
        if contract.source_allocation_type == "max":
            if before or after:
                raise ReplaySourceError(
                    f"{attempt.path}: Max trace carries residual state"
                )
        elif before or after or covered_before or covered_after:
            raise ReplaySourceError(
                f"{attempt.path}: ranked trace carries allocator state"
            )
        if (
            not _relative_close(marginal, expected.marginal)
            or not _relative_close(score, expected.allocation_score)
            or slot_rank != expected.slot_rank
            or selected is not expected.selected
            or len(covered_before) != len(expected.covered_best_before)
            or len(covered_after) != len(expected.covered_best_after)
            or any(
                left_id != right_id or not _relative_close(left_value, right_value)
                for (left_id, left_value), (right_id, right_value) in zip(
                    covered_before, expected.covered_best_before, strict=True
                )
            )
            or any(
                left_id != right_id or not _relative_close(left_value, right_value)
                for (left_id, left_value), (right_id, right_value) in zip(
                    covered_after, expected.covered_best_after, strict=True
                )
            )
        ):
            raise ReplaySourceError(
                f"{attempt.path}: allocation trace value parity failed at {key!r}"
            )
        archived_lambda = raw.get("effective_lambda")
        if effective_lambda is None:
            if archived_lambda is not None:
                raise ReplaySourceError(
                    f"{attempt.path}: ranked allocation trace claims lambda"
                )
        elif not _relative_close(
            _finite(archived_lambda, field="trace.effective_lambda"),
            effective_lambda,
        ):
            raise ReplaySourceError(
                f"{attempt.path}: allocation trace lambda parity failed"
            )
        rows.append(
            {
                "run_label": run_label,
                "run_id": raw["run_id"],
                "rollout_id": raw["rollout_id"],
                "attempt_uuid": raw["attempt_uuid"],
                "selection_batch_id": raw["selection_batch_id"],
                "selector_slot": slot,
                "candidate_state_id": state_id,
                "source_allocation_type": contract.source_allocation_type,
                "marginal": marginal,
                "allocation_score": score,
                "slot_rank": slot_rank,
                "selected_at_slot": selected,
                "residual_before": raw["residual_before"],
                "residual_after": raw["residual_after"],
                "covered_best_before": raw.get("covered_best_before", []),
                "covered_best_after": raw.get("covered_best_after", []),
                "effective_lambda": effective_lambda,
            }
        )
    if set(actual_by_key) != set(expected_by_key):
        raise ReplaySourceError(
            f"{attempt.path}: allocation trace is incomplete for remaining candidates"
        )
    return rows


def _runtime_event_analysis_views(
    events: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Derive retention/PUCT analysis rows from canonical event facts."""

    retention: list[dict[str, Any]] = []
    puct: list[dict[str, Any]] = []
    for event in events:
        reason = event.get("event_reason")
        common = {
            "run_label": event.get("run_label"),
            "run_id": event.get("run_id"),
            "rollout_id": event.get("rollout_id"),
            "attempt_uuid": event.get("attempt_uuid"),
            "event_index": event.get("event_index"),
            "sampler_event_id": event.get("sampler_event_id"),
        }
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
                    **common,
                    "retention_action": reason,
                    "subject_state_id": event.get("subject_state_id"),
                    "subject_parent_state_id": event.get(
                        "subject_parent_state_id"
                    ),
                    "subject_child_attempt_id": event.get(
                        "subject_child_attempt_id"
                    ),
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
            visit_ids = event.get("affected_visit_state_ids")
            puct.append(
                {
                    **common,
                    "stats_update_kind": reason,
                    "subject_state_id": event.get("subject_state_id"),
                    "subject_child_attempt_id": event.get(
                        "subject_child_attempt_id"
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
                        if isinstance(before_m, (int, float))
                        and not isinstance(before_m, bool)
                        and isinstance(after_m, (int, float))
                        and not isinstance(after_m, bool)
                        else None
                    ),
                    "affected_visit_state_count": (
                        len(visit_ids) if isinstance(visit_ids, list) else 0
                    ),
                    "infra_excluded": bool(event.get("ftba_infra_error_phase"))
                    or event.get("ftba_evaluation_completed") is False,
                }
            )
    return retention, puct


def _canonical_parent_bundles(
    attempt: CanonicalObservedAttempt,
    *,
    run_label: str,
    contract: AdapterContract,
    parent_by_selection: Mapping[str, str],
) -> list[dict[str, Any]]:
    children_by_parent: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for child in attempt.runtime.child_attempts:
        parent_id = _nonempty(
            child.get("parent_selection_id"), field="child.parent_selection_id"
        )
        if parent_id not in parent_by_selection:
            raise ReplaySourceError(
                f"{attempt.path}: child references unknown parent selection"
            )
        children_by_parent[parent_id].append(child)
    if not children_by_parent:
        return []
    if set(children_by_parent) != set(parent_by_selection):
        raise ReplaySourceError(f"{attempt.path}: parent child bundles are incomplete")

    def quantile(values: Sequence[float], probability: float) -> float | None:
        if not values:
            return None
        ordered = sorted(values)
        position = probability * (len(ordered) - 1)
        lower = int(math.floor(position))
        upper = int(math.ceil(position))
        if lower == upper:
            return ordered[lower]
        return ordered[lower] * (upper - position) + ordered[upper] * (
            position - lower
        )

    rows: list[dict[str, Any]] = []
    identity = attempt.canonical.source.identity
    retain_completed = (
        attempt.manifest.get("history_observation_policy")
        == DFT_HISTORY_OBSERVATION_POLICY
    )
    for parent_id in sorted(parent_by_selection):
        children = children_by_parent[parent_id]
        indices = {
            _exact_int(
                child.get("rollout_idx_within_parent"),
                field="child.rollout_idx_within_parent",
            )
            for child in children
        }
        if len(children) != contract.r_target or indices != set(
            range(contract.r_target)
        ):
            raise ReplaySourceError(f"{attempt.path}: child bundle indices are not dense")
        completed_children = [
            child for child in children
            if child.get("evaluation_completed") is True
            and not child.get("infra_excluded")
        ]
        reward_children = completed_children if retain_completed else children
        rewards = [
            float(child["sampler_reward"])
            for child in reward_children
            if child.get("sampler_reward_is_finite") is True
        ]
        raw_scores = [
            float(child["raw_score"])
            for child in children
            if child.get("raw_score_is_finite") is True
        ]
        infra_count = sum(child.get("infra_excluded") is True for child in children)
        rows.append(
            {
                "run_label": run_label,
                "run_id": identity.run_id,
                "rollout_id": identity.rollout_id,
                "attempt_uuid": identity.attempt_uuid,
                "selection_batch_id": identity.selection_batch_id,
                "parent_selection_id": parent_id,
                "parent_state_id": parent_by_selection[parent_id],
                "expected_rollouts_per_parent": contract.r_target,
                "observed_child_count": len(children),
                "bundle_complete": True,
                "infra_error_count": infra_count,
                "finite_child_reward_count": len(rewards),
                "finite_child_rewards": rewards,
                "sampler_reward_min": min(rewards) if rewards else None,
                "sampler_reward_mean": (
                    sum(rewards) / len(rewards) if rewards else None
                ),
                "sampler_reward_max": max(rewards) if rewards else None,
                "sampler_reward_q90": quantile(rewards, 0.90),
                "sampler_reward_q99": quantile(rewards, 0.99),
                "finite_raw_count": len(raw_scores),
                "raw_score_min": min(raw_scores) if raw_scores else None,
                "raw_score_mean": (
                    sum(raw_scores) / len(raw_scores) if raw_scores else None
                ),
                "raw_score_max": max(raw_scores) if raw_scores else None,
                "entered_train_batch_count": sum(
                    child.get("entered_train_batch") is True for child in children
                ),
                "entered_parent_buffer_immediate_count": sum(
                    child.get("entered_parent_buffer_immediate") is True
                    for child in children
                ),
                "all_same_reward": len(set(rewards)) <= 1 if rewards else None,
                "mixed_reward": len(set(rewards)) > 1 if rewards else None,
                "infra_excluded": (
                    not completed_children if retain_completed else infra_count > 0
                ),
                "evidence_source": "canonical_child_ledger",
            }
        )
    return rows


def normalize_attempt_ledgers(
    attempt: CanonicalObservedAttempt,
    *,
    run_label: str,
    total_rollouts: int,
) -> NormalizedAttemptLedgers:
    """Normalize source selector/child/event ledgers without replaying policy.

    Child and event tables are optional as a capability, but they are atomic:
    if either table is present, the full bundle/event contract is applied.  A
    generation edge is emitted only for a production ``inserted`` event; a
    child row with an identity alone is not evidence that it entered the
    observed archive.
    """

    # ``total_rollouts`` remains part of the public normalization signature so
    # callers need not special-case schema versions.  Structural normalization
    # does not resolve a lambda policy or otherwise use the horizon.
    del total_rollouts
    contract = _adapter_contract(attempt)
    run_id, rollout_id, attempt_uuid, batch_id, selectors = _batch_identity(
        attempt, contract.k
    )
    parent_selections = _normalized_parent_selections(
        selectors, run_label=run_label
    )
    parent_by_selection = {
        str(row["parent_selection_id"]): str(row["selected_state_id"])
        for row in parent_selections
    }
    children = [dict(row) for row in attempt.runtime.child_attempts]
    events = [dict(row) for row in attempt.runtime.sampler_events]
    generation = tuple(dict(row) for row in attempt.runtime.generation_edges)
    bundles = _canonical_parent_bundles(
        attempt,
        run_label=run_label,
        contract=contract,
        parent_by_selection=parent_by_selection,
    )
    retention, puct = _runtime_event_analysis_views(events)
    return NormalizedAttemptLedgers(
        contract=contract,
        run_id=run_id,
        rollout_id=rollout_id,
        attempt_uuid=attempt_uuid,
        selection_batch_id=batch_id,
        raw_selectors=tuple(selectors),
        parent_selections=tuple(parent_selections),
        child_attempts=tuple(children),
        sampler_events=tuple(events),
        generation_edges=generation,
        parent_bundles=tuple(bundles),
        retention_events=tuple(retention),
        puct_dynamics=tuple(puct),
    )


def _outcome_row(
    children: Sequence[Mapping[str, Any]],
    *,
    run_label: str,
    run_id: str,
    rollout_id: int,
    attempt_uuid: str,
    direction: str,
) -> dict[str, Any]:
    finite_rows = [row for row in children if row.get("raw_score_is_finite") is True]
    raw_values = [float(row["raw_score"]) for row in finite_rows]
    reward_values = [
        float(row["sampler_reward"])
        for row in children
        if row.get("sampler_reward_is_finite") is True
    ]
    if finite_rows:
        best_value = min(raw_values) if direction == "minimize" else max(raw_values)
        winner = next(row for row in finite_rows if float(row["raw_score"]) == best_value)
    else:
        best_value, winner = None, None
    return {
        "run_label": run_label,
        "run_id": run_id,
        "rollout_id": rollout_id,
        "attempt_uuid": attempt_uuid,
        "finite_child_count": len(finite_rows),
        "raw_min": min(raw_values) if raw_values else None,
        "raw_max": max(raw_values) if raw_values else None,
        "direction_best_raw": best_value,
        "cumulative_direction_best_raw": None,
        "rollout_sampler_reward_max": max(reward_values) if reward_values else None,
        "cumulative_sampler_reward_max": None,
        "winning_child_attempt_id": winner.get("child_attempt_id") if winner else None,
        "source_child_row_index": winner.get("source_child_row_index") if winner else None,
        "child_state_id": winner.get("child_state_id") if winner else None,
        "parent_state_id": winner.get("parent_state_id") if winner else None,
    }


def _breakthrough_rows(
    outcomes: Sequence[Mapping[str, Any]], *, direction: str, thresholds: Sequence[float]
) -> list[dict[str, Any]]:
    by_run: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in outcomes:
        by_run[str(row["run_id"])].append(row)
    result: list[dict[str, Any]] = []
    for run_id, run_rows in sorted(by_run.items()):
        ordered = sorted(run_rows, key=lambda row: int(row["rollout_id"]))
        for threshold_index, threshold in enumerate(thresholds):
            event = next(
                (
                    row
                    for row in ordered
                    if row.get("direction_best_raw") is not None
                    and (
                        float(row["direction_best_raw"]) <= threshold
                        if direction == "minimize"
                        else float(row["direction_best_raw"]) >= threshold
                    )
                ),
                None,
            )
            result.append(
                {
                    "run_label": ordered[0]["run_label"],
                    "run_id": run_id,
                    "threshold_index": threshold_index,
                    "threshold": threshold,
                    "raw_score_direction": direction,
                    "event_found": event is not None,
                    "rollout_id": event.get("rollout_id") if event else None,
                    "attempt_uuid": event.get("attempt_uuid") if event else None,
                    "winning_child_attempt_id": (
                        event.get("winning_child_attempt_id") if event else None
                    ),
                    "source_child_row_index": (
                        event.get("source_child_row_index") if event else None
                    ),
                    "child_state_id": event.get("child_state_id") if event else None,
                    "parent_state_id": event.get("parent_state_id") if event else None,
                    "raw_score": event.get("direction_best_raw") if event else None,
                }
            )
    return result


def _update_cumulative_outcomes(
    outcomes: list[dict[str, Any]], *, direction: str
) -> None:
    best_by_run: dict[str, float | None] = defaultdict(lambda: None)
    reward_by_run: dict[str, float | None] = defaultdict(lambda: None)
    for row in sorted(outcomes, key=lambda item: (str(item["run_id"]), int(item["rollout_id"]))):
        run_id = str(row["run_id"])
        value = row.get("direction_best_raw")
        if value is not None:
            current = best_by_run[run_id]
            best_by_run[run_id] = float(value) if current is None else (
                min(current, float(value)) if direction == "minimize" else max(current, float(value))
            )
        reward = row.get("rollout_sampler_reward_max")
        if reward is not None:
            current_reward = reward_by_run[run_id]
            reward_by_run[run_id] = float(reward) if current_reward is None else max(current_reward, float(reward))
        row["cumulative_direction_best_raw"] = best_by_run[run_id]
        row["cumulative_sampler_reward_max"] = reward_by_run[run_id]


def _update_tree_growth(rows: list[dict[str, Any]]) -> None:
    seen_endpoints: dict[str, set[str]] = defaultdict(set)
    for row in sorted(rows, key=lambda item: (str(item["run_id"]), int(item["rollout_id"]))):
        run_id = str(row["run_id"])
        _update_tree_growth_row(row, seen_endpoints=seen_endpoints[run_id])


def _update_tree_growth_row(
    row: dict[str, Any], *, seen_endpoints: set[str]
) -> None:
    """Add cumulative tree metrics without retaining prior snapshot rows."""

    current = {
        str(node["state_id"])
        for node in row["genealogy_nodes"]
        if node.get("node_kind") == "archive_candidate"
    }
    new_ids = current - seen_endpoints
    seen_endpoints.update(current)
    archive_edges = [
        edge
        for edge in row["genealogy_edges"]
        if edge.get("child_state_id") in current
        and edge.get("parent_state_id") != PROBLEM_ROOT_ID
    ]
    row["archive_node_count"] = len(current)
    row["archive_edge_count"] = len(archive_edges)
    row["new_node_count"] = len(new_ids)
    row["cumulative_node_count"] = len(seen_endpoints)


def _validate_attempt_row_counts(
    attempt: CanonicalObservedAttempt, *, contract: AdapterContract
) -> dict[str, Any]:
    """Bind canonical ledger declarations to the adapted table projections."""

    row_counts = attempt.manifest.get("row_counts")
    if not isinstance(row_counts, Mapping):
        raise ReplaySourceError(f"{attempt.path}: manifest.row_counts must be an object")
    row_counts = dict(row_counts)
    observed = {
        "candidates": len(attempt.candidates),
        "parent_selections": len(attempt.selectors),
        "child_attempts": len(attempt.children),
        "sampler_events": len(attempt.events),
        "allocation_steps": len(attempt.allocation_slot_trace),
    }
    for required_name in ("candidates", "parent_selections"):
        if row_counts.get(required_name) is None:
            raise ReplaySourceError(
                f"{attempt.path}: canonical row_counts lacks {required_name}"
            )
    for field_name, observed_count in observed.items():
        declared = row_counts.get(field_name)
        if declared is None:
            if observed_count:
                raise ReplaySourceError(
                    f"{attempt.path}: undeclared canonical ledger {field_name}"
                )
            continue
        if _exact_int(declared, field=f"row_counts.{field_name}") != observed_count:
            raise ReplaySourceError(
                f"{attempt.path}: row count mismatch for {field_name}"
            )
    if row_counts.get("child_attempts") is not None:
        expected_children = contract.k * contract.r_target
        if observed["child_attempts"] != expected_children:
            raise ReplaySourceError(
                f"{attempt.path}: child ledger must contain K*R={expected_children} rows"
            )
    if row_counts.get("sampler_events") is not None and not observed["sampler_events"]:
        raise ReplaySourceError(f"{attempt.path}: declared event ledger may not be empty")
    if row_counts.get("allocation_steps") is not None and not observed["allocation_steps"]:
        raise ReplaySourceError(
            f"{attempt.path}: declared allocation trace may not be empty"
        )
    return row_counts

def _pack_attempt(
    attempt: CanonicalObservedAttempt,
    *,
    run_label: str,
    expected_contract: AdapterContract | None,
    raw_score_direction: str | None,
    total_rollouts: int,
    history: Sequence[BundleEvidence],
    production_history_attestation_available: bool,
) -> tuple[AdapterContract, PackedRows, dict[str, Any], tuple[str, ...]]:
    contract = _validated_replay_contract(
        attempt, total_rollouts=total_rollouts
    )
    canonical_evidence: CanonicalAttemptEvidence = attempt.canonical
    mapped = canonical_evidence.source.contract
    mapped_contract = AdapterContract(
        adapter_id=mapped.adapter_id,
        source_schema=mapped.raw_schema_version,
        selector_schema=mapped.selector_schema_version,
        source_allocation_type=mapped.allocation_type,
        k=mapped.k,
        pool_multiplier=mapped.pool_multiplier,
        candidate_pool_policy=mapped.candidate_pool_policy,
        r_target=mapped.r_target,
        frontier_prior_c=mapped.frontier_prior_c,
        lineage_weighting=mapped.lineage_weighting,
    )
    if mapped_contract != contract:
        raise ReplaySourceError(f"{attempt.path}: canonical evidence contract drift")
    if expected_contract is not None and contract != expected_contract:
        raise ReplaySourceError(f"run {run_label} changes replay contract across rollouts")
    identity = canonical_evidence.source.identity
    run_id = identity.run_id
    rollout_id = identity.rollout_id
    attempt_uuid = identity.attempt_uuid
    batch_id = identity.selection_batch_id
    selectors = sorted(attempt.selectors, key=lambda row: int(row["selector_slot"]))
    row_counts = _validate_attempt_row_counts(attempt, contract=contract)
    candidates, initial_ids = _normalize_candidates(
        attempt,
        contract=contract,
        run_label=run_label,
        run_id=run_id,
        rollout_id=rollout_id,
        attempt_uuid=attempt_uuid,
        batch_id=batch_id,
        selectors=selectors,
        history=history,
        production_history_attestation_available=production_history_attestation_available,
    )
    ledgers = normalize_attempt_ledgers(
        attempt, run_label=run_label, total_rollouts=total_rollouts
    )
    if ledgers.contract != contract:
        raise ReplaySourceError(f"{attempt.path}: source ledger contract drift")
    parent_selections = list(ledgers.parent_selections)
    _validate_parent_selection_candidate_parity(
        attempt=attempt,
        selectors=selectors,
        candidates=candidates,
    )
    children = list(ledgers.child_attempts)
    events = list(ledgers.sampler_events)
    generation = list(ledgers.generation_edges)
    bundles = list(ledgers.parent_bundles)
    retention = list(ledgers.retention_events)
    puct = list(ledgers.puct_dynamics)
    try:
        tree = build_tree_snapshot(candidates)
    except GenealogyError as exc:
        raise ReplaySourceError(f"{attempt.path}: {exc}") from exc
    candidate_by_id = {str(row["candidate_state_id"]): row for row in candidates}
    selected_rows = sorted(parent_selections, key=lambda row: int(row["selector_slot"]))
    selected_depths = [
        int(candidate_by_id[str(row["selected_state_id"])]["historical_depth"])
        for row in selected_rows
    ]
    pool_rows = [row for row in candidates if row["in_canonical_candidate_pool"]]
    rollout_tree = {
        "run_label": run_label,
        "run_id": run_id,
        "rollout_id": rollout_id,
        "attempt_uuid": attempt_uuid,
        "selection_batch_id": batch_id,
        **tree.rollout_metrics,
        "genealogy_nodes": list(tree.nodes),
        "genealogy_edges": list(tree.edges),
        "candidate_pool_count": len(pool_rows),
        "selected_parent_count": len(selected_rows),
        "mean_pool_historical_depth": sum(float(row["historical_depth"]) for row in pool_rows) / len(pool_rows),
        "mean_selected_historical_depth": sum(selected_depths) / len(selected_depths),
    }
    tree_candidates = []
    tree_metric_by_id = {str(row["candidate_state_id"]): row for row in tree.candidate_metrics}
    for row in candidates:
        tree_candidates.append(
            {
                "run_label": run_label,
                "run_id": run_id,
                "rollout_id": rollout_id,
                "attempt_uuid": attempt_uuid,
                "selection_batch_id": batch_id,
                "archive_index": row["archive_index"],
                "canonical_source_rank": row["canonical_source_rank"],
                "canonical_pool_rank": row["canonical_pool_rank"],
                "source_selected_slot": row["source_selected_slot"],
                "historical_lineage_path": row["historical_lineage_path"],
                **tree_metric_by_id[str(row["candidate_state_id"])],
            }
        )
    pairs = []
    for left_index, left in enumerate(selected_rows):
        for right in selected_rows[left_index + 1 :]:
            left_state, right_state = str(left["selected_state_id"]), str(right["selected_state_id"])
            left_path = candidate_by_id[left_state]["historical_lineage_path"]
            right_path = candidate_by_id[right_state]["historical_lineage_path"]
            pair_geometry = genealogy_pair(left_path, right_path)
            pairs.append(
                {
                    "run_label": run_label,
                    "run_id": run_id,
                    "rollout_id": rollout_id,
                    "attempt_uuid": attempt_uuid,
                    "selection_batch_id": batch_id,
                    "left_slot": left["selector_slot"],
                    "right_slot": right["selector_slot"],
                    "left_state_id": left_state,
                    "right_state_id": right_state,
                    **pair_geometry,
                    "same_parent": (
                        len(left_path) > 1
                        and len(right_path) > 1
                        and left_path[-2] == right_path[-2]
                    ),
                    "sibling_pair": pair_geometry["genealogy_relation"] == "siblings",
                    "ancestor_descendant_pair": pair_geometry["genealogy_relation"]
                    in {"left_ancestor", "right_ancestor"},
                    "cousin_pair": pair_geometry["genealogy_relation"] == "cousins",
                    "cross_virtual_root_pair": pair_geometry["genealogy_relation"]
                    == "cross_virtual_root",
                }
            )
    batch = {
        "run_label": run_label,
        "run_id": run_id,
        "rollout_id": rollout_id,
        "attempt_uuid": attempt_uuid,
        "selection_batch_id": batch_id,
        "adapter_id": contract.adapter_id,
        "source_schema_version": contract.source_schema,
        "source_selector_schema_version": contract.selector_schema,
        "source_allocation_type": contract.source_allocation_type,
        "source_lambda_policy": _source_execution_profile(
            attempt, contract=contract, total_rollouts=total_rollouts
        )["source_normalized_lambda_policy"],
        "source_effective_lambda": (
            finite_float(attempt.manifest.get("effective_lambda"))
            if contract.source_allocation_type in {"max"}
            else None
        ),
        "source_lambda_progress": finite_float(
            attempt.manifest.get("lambda_progress")
        ),
        "formula_id": DFT_FORMULA_ID,
        "analysis_geometry_id": ANALYSIS_GEOMETRY_ID,
        "k": contract.k,
        "pool_multiplier": contract.pool_multiplier,
        "candidate_pool_policy": contract.candidate_pool_policy,
        "r_target": contract.r_target,
        "frontier_prior_c": contract.frontier_prior_c,
        "candidate_source_count": len(candidates),
        "candidate_pool_count": len(pool_rows),
        "source_selected_state_ids": [row["selected_state_id"] for row in selected_rows],
        "initial_state_count": len(initial_ids),
        "child_ledger_available": row_counts.get("child_attempts") is not None,
        "event_ledger_available": row_counts.get("sampler_events") is not None,
        "source_allocation_trace_available": row_counts.get("allocation_steps")
        is not None,
        "production_history_quality_attested": production_history_attestation_available,
        "observed_archive_only": True,
    }
    rows = PackedRows(
        batches=[batch],
        candidates=candidates,
        parent_selections=parent_selections,
        selector_trace=_normalized_selector_trace(
            attempt,
            contract=contract,
            run_label=run_label,
            candidates=candidates,
            initial_state_ids=initial_ids,
            selectors=selectors,
        ),
        tree_rollout_metrics=[rollout_tree],
        tree_candidate_metrics=tree_candidates,
        genealogy_pairs=pairs,
        child_attempts=children,
        sampler_events=events,
        generation_edges=generation,
        parent_bundles=bundles,
        outcomes=(
            [
                _outcome_row(
                    children,
                    run_label=run_label,
                    run_id=run_id,
                    rollout_id=rollout_id,
                    attempt_uuid=attempt_uuid,
                    direction=raw_score_direction,
                )
            ]
            if raw_score_direction is not None and children
            else []
        ),
        retention_events=retention,
        puct_dynamics=puct,
        frontier_curves=[
            {
                "run_label": run_label,
                "run_id": run_id,
                "rollout_id": rollout_id,
                "attempt_uuid": attempt_uuid,
                "history_bundle_count": attempt.manifest.get("history_bundle_count"),
                "reference_child_reward_count": attempt.manifest.get(
                    "reference_child_reward_count"
                ),
                "reference_ready": attempt.manifest.get("reference_ready"),
                "current_frontier_value": attempt.manifest.get("current_frontier_value"),
            }
        ],
    )
    return contract, rows, batch, initial_ids


def _compatibility_signature(
    contract: AdapterContract,
    *,
    total_rollouts: int,
    raw_score_direction: str | None,
    raw_score_provenance: str,
    failure_raw_score_semantics: str,
) -> dict[str, Any]:
    return {
        "formula_id": DFT_FORMULA_ID,
        "k": contract.k,
        "pool_multiplier": contract.pool_multiplier,
        "candidate_pool_policy": contract.candidate_pool_policy,
        "frontier_prior_c": contract.frontier_prior_c,
        "total_rollouts": total_rollouts,
        "raw_score_direction": raw_score_direction,
        "raw_score_provenance": raw_score_provenance,
        "failure_raw_score_semantics": failure_raw_score_semantics,
        "analysis_geometry_id": ANALYSIS_GEOMETRY_ID,
    }


def _source_run_summary(
    *,
    run: Mapping[str, Any],
    spool: _ReplayRowSpool,
) -> dict[str, Any]:
    """Return a deterministic, policy-independent per-run source summary."""

    run_id = str(run["run_id"])

    def numeric_mean(table: str, field: str) -> float | None:
        total = 0.0
        count = 0
        for row in spool.iter_rows(table, run_id=run_id):
            if row.get(field) is not None:
                total += float(row[field])
                count += 1
        return total / count if count else None

    final_tree = spool.last_row("tree_rollout_metrics", run_id=run_id) or {}

    return {
        "run_id": run_id,
        "rollout_count": spool.count("batches", run_id=run_id),
        "candidate_occurrence_count": spool.count("candidates", run_id=run_id),
        "parent_selection_count": spool.count("parent_selections", run_id=run_id),
        "genealogy_pair_count": spool.count("genealogy_pairs", run_id=run_id),
        "child_attempt_count": spool.count("child_attempts", run_id=run_id),
        "sampler_event_count": spool.count("sampler_events", run_id=run_id),
        "inserted_generation_edge_count": spool.count(
            "generation_edges", run_id=run_id
        ),
        "outcome_rollout_count": spool.count("outcomes", run_id=run_id),
        "mean_source_historical_depth": numeric_mean(
            "candidates", "historical_depth"
        ),
        "mean_selected_historical_depth": numeric_mean(
            "parent_selections", "selected_historical_depth"
        ),
        "mean_selected_genealogy_distance": numeric_mean(
            "genealogy_pairs", "genealogy_distance"
        ),
        "final_archive_node_count": final_tree.get("archive_node_count"),
        "final_genealogy_node_count": final_tree.get("tree_node_count"),
        "final_cumulative_node_count": final_tree.get("cumulative_node_count"),
        "final_max_historical_depth": final_tree.get("max_historical_depth"),
        "source_quality_formula_id": run["source_quality_formula_id"],
        "source_historical_formula_id": run["source_historical_formula_id"],
        "canonical_replay_formula_id": run["canonical_replay_formula_id"],
    }


def _source_run_fingerprint(
    *,
    run: Mapping[str, Any],
    run_summary: Mapping[str, Any],
) -> dict[str, Any]:
    source_contract = {
        key: run[key]
        for key in (
            "run_id",
            "family",
            "task_profile",
            "model",
            "baseline_semantics",
            "raw_score_provenance",
            "failure_raw_score_semantics",
            "adapter_id",
            "source_schema_version",
            "source_selector_schema_version",
            "source_allocation_type",
            "source_candidate_pool_policy",
            "source_actual_topology",
            "source_normalized_lambda_policy",
            "source_quality_formula_id",
            "source_historical_formula_id",
            "source_quality_semantics",
            "canonical_replay_formula_id",
            "rollout_count",
        )
    }
    if "source_lineage_weighting" in run:
        source_contract["source_lineage_weighting"] = run["source_lineage_weighting"]
    if run.get("history_observation_policy") == DFT_HISTORY_OBSERVATION_POLICY:
        source_contract["history_observation_policy"] = run[
            "history_observation_policy"
        ]
    payload = {
        "schema_version": "canonical_replay_source_run_fingerprint_v3",
        "source_contract": source_contract,
        "source_evidence_summary": dict(run_summary),
    }
    return {
        "schema_version": "canonical_replay_source_run_fingerprint_v3",
        "evidence_kind": "portable_source_run_fingerprint",
        "run_id": run["run_id"],
        "fingerprint": _hash_object(payload),
        **payload,
    }


def _validate_pack_args(args: argparse.Namespace) -> None:
    labels = [spec.label for spec in args.run]
    if len(labels) != len(set(labels)):
        raise ReplaySourceError("--run labels must be unique")
    if (args.raw_score_direction is None) != (args.raw_score_thresholds is None):
        raise ReplaySourceError(
            "--raw-score-direction and --raw-score-thresholds must be supplied together"
        )


def _pack(args: argparse.Namespace) -> dict[str, Any]:
    _validate_pack_args(args)
    resolved: list[tuple[RunSpec, Path, list[AttemptRef]]] = []
    seen_roots: dict[Path, str] = {}
    seen_run_ids: dict[str, str] = {}
    # Lightweight cohort/path preflight retains only paths and latest-pointer
    # identities.  Full semantic validation is performed into the temporary
    # spool below, still before the output lifecycle starts.
    for spec in args.run:
        root, attempts = _attempt_paths(spec, args.total_rollouts)
        if root in seen_roots:
            raise ReplaySourceError(
                f"run {spec.label} aliases audit root already used by {seen_roots[root]}"
            )
        seen_roots[root] = spec.label
        logical_ids = {
            reference.run_id for reference in attempts
        }
        if len(logical_ids) != 1:
            raise ReplaySourceError(f"run {spec.label} changes logical run ID")
        run_id = next(iter(logical_ids))
        if run_id in seen_run_ids:
            raise ReplaySourceError(
                f"logical run ID {run_id!r} is duplicated by {seen_run_ids[run_id]} and {spec.label}"
            )
        seen_run_ids[run_id] = spec.label
        resolved.append((spec, root, attempts))
    validate_disjoint_paths(args.out_dir, [root for _spec, root, _attempts in resolved])

    scratch_parent = (
        args.scratch_dir if args.scratch_dir is not None else args.out_dir.parent
    ).expanduser()
    with _ReplayRowSpool(
        parent=scratch_parent,
        forbidden_paths=(
            args.out_dir,
            *(root for _spec, root, _attempts in resolved),
        ),
    ) as spool:
        run_registry_rows: list[dict[str, Any]] = []
        shared_signature: dict[str, Any] | None = None
        adapter_ids: set[str] = set()
        source_schemas: set[str] = set()
        for spec, _root, attempt_refs in resolved:
            expected_contract: AdapterContract | None = None
            expected_source_profile: dict[str, Any] | None = None
            expected_quality_provenance: dict[str, Any] | None = None
            expected_initial_ids: tuple[str, ...] | None = None
            expected_metadata: dict[str, str] | None = None
            run_batch_count = 0
            history: list[BundleEvidence] = []
            production_history_attestation_available = True
            tree_endpoints: set[str] = set()
            run_outcomes: list[dict[str, Any]] = []
            run_id = attempt_refs[0].run_id

            for reference in attempt_refs:
                attempt = _load_attempt_ref(reference, run_label=spec.label)
                if str(attempt.manifest["run_id"]) != run_id:
                    raise ReplaySourceError(f"run {spec.label} changes logical run ID")
                contract, rows, _batch, initial_ids = _pack_attempt(
                    attempt,
                    run_label=spec.label,
                    expected_contract=expected_contract,
                    raw_score_direction=args.raw_score_direction,
                    total_rollouts=args.total_rollouts,
                    history=history,
                    production_history_attestation_available=production_history_attestation_available,
                )
                expected_contract = contract
                source_profile = _source_execution_profile(
                    attempt, contract=contract, total_rollouts=args.total_rollouts
                )
                if expected_source_profile is None:
                    expected_source_profile = source_profile
                elif source_profile != expected_source_profile:
                    raise ReplaySourceError(
                        f"run {spec.label} source execution profile changes across rollouts"
                    )
                quality_provenance = _source_quality_provenance(attempt)
                if expected_quality_provenance is None:
                    expected_quality_provenance = quality_provenance
                elif quality_provenance != expected_quality_provenance:
                    raise ReplaySourceError(
                        f"run {spec.label} source quality provenance changes across rollouts"
                    )
                adapter_ids.add(contract.adapter_id)
                source_schemas.add(contract.source_schema)
                if expected_initial_ids is None:
                    expected_initial_ids = initial_ids
                elif initial_ids != expected_initial_ids:
                    raise ReplaySourceError(f"run {spec.label} changes initial state IDs")
                metadata = {}
                for source_field, output_field in (
                    ("family", "family"),
                    ("task_profile", "task_profile"),
                    ("model", "model"),
                    ("baseline_semantics", "baseline_semantics"),
                    ("raw_score_provenance", "raw_score_provenance"),
                    ("failure_raw_score_semantics", "failure_raw_score_semantics"),
                ):
                    metadata[output_field] = _nonempty(
                        attempt.manifest.get(source_field),
                        field=f"manifest.{source_field}",
                    )
                if expected_metadata is None:
                    expected_metadata = metadata
                elif metadata != expected_metadata:
                    raise ReplaySourceError(
                        f"run {spec.label} metadata changes across rollouts"
                    )
                signature = _compatibility_signature(
                    contract,
                    total_rollouts=args.total_rollouts,
                    raw_score_direction=args.raw_score_direction,
                    raw_score_provenance=metadata["raw_score_provenance"],
                    failure_raw_score_semantics=metadata[
                        "failure_raw_score_semantics"
                    ],
                )
                if shared_signature is None:
                    shared_signature = signature
                elif signature != shared_signature:
                    raise ReplaySourceError(
                        f"run {spec.label} is incompatible with this replay source artifact"
                    )

                # The two cumulative tables need only per-run state.  The
                # potentially large snapshot row itself is spooled immediately.
                _update_tree_growth_row(
                    rows.tree_rollout_metrics[0], seen_endpoints=tree_endpoints
                )
                run_outcomes.extend(rows.outcomes)
                rows.outcomes = []
                spool.add_packed(rows)
                spool.commit()
                history.extend(
                    BundleEvidence(
                        parent_state_id=str(row["parent_state_id"]),
                        rollout_id=int(row["rollout_id"]),
                        expected_rollouts_per_parent=int(
                            row["expected_rollouts_per_parent"]
                        ),
                        finite_child_rewards=tuple(
                            float(value) for value in row["finite_child_rewards"]
                        ),
                        infra_excluded=bool(row["infra_excluded"]),
                    )
                    for row in rows.parent_bundles
                )
                production_history_attestation_available = (
                    production_history_attestation_available
                    and bool(rows.batches[0]["child_ledger_available"])
                    and bool(rows.batches[0]["event_ledger_available"])
                )
                run_batch_count += 1
                # Make the one-attempt lifetime explicit; the next ledger load
                # must not retain every prior decoded canonical attempt.
                del rows
                del attempt

            assert (
                expected_contract is not None
                and expected_metadata is not None
                and expected_source_profile is not None
                and expected_quality_provenance is not None
            )
            if args.raw_score_direction is not None:
                _update_cumulative_outcomes(
                    run_outcomes, direction=args.raw_score_direction
                )
                spool.add_rows("outcomes", run_outcomes)
                spool.add_rows(
                    "breakthroughs",
                    _breakthrough_rows(
                        run_outcomes,
                        direction=args.raw_score_direction,
                        thresholds=args.raw_score_thresholds,
                    ),
                )
                spool.commit()
            _validate_spooled_run_subject_foreign_keys(spool, run_id=run_id)
            run_registry_rows.append(
                {
                    "label": spec.label,
                    "run_id": run_id,
                    **expected_metadata,
                    "adapter_id": expected_contract.adapter_id,
                    "source_schema_version": expected_contract.source_schema,
                    "source_selector_schema_version": expected_contract.selector_schema,
                    "source_candidate_pool_policy": (
                        expected_contract.candidate_pool_policy
                    ),
                    **expected_source_profile,
                    **expected_quality_provenance,
                    "rollout_count": run_batch_count,
                }
            )

        assert shared_signature is not None
        run_registry_rows.sort(key=lambda row: str(row["run_id"]))
        batch_count = spool.count("batches")
        child_attempt_count = spool.count("child_attempts")
        sampler_event_count = spool.count("sampler_events")
        generation_edge_count = spool.count("generation_edges")
        identified_child_identity_count = 0
        for row in spool.iter_rows("child_attempts"):
            if (
                isinstance(row.get("child_state_id"), str)
                and bool(row.get("child_state_id"))
                and isinstance(row.get("parent_state_id"), str)
                and bool(row.get("parent_state_id"))
            ):
                identified_child_identity_count += 1
        unresolved_child_identity_count = (
            child_attempt_count - identified_child_identity_count
        )
        identified_not_inserted_count = (
            identified_child_identity_count - generation_edge_count
        )
        source_trace_available = True
        child_ledgers_available = True
        event_ledgers_available = True
        for row in spool.iter_rows("batches"):
            source_trace_available = source_trace_available and bool(
                row["source_allocation_trace_available"]
            )
            child_ledgers_available = child_ledgers_available and bool(
                row["child_ledger_available"]
            )
            event_ledgers_available = event_ledgers_available and bool(
                row["event_ledger_available"]
            )
        capabilities = {
            "source_candidates": True,
            "source_parent_selections": True,
            "source_tree_structure": True,
            "source_allocation_trace": source_trace_available,
            "child_attempts": child_ledgers_available,
            "sampler_events": event_ledgers_available,
            "observed_outcomes": (
                args.raw_score_direction is not None
                and spool.count("outcomes") == batch_count
            ),
            "generation_edges": generation_edge_count > 0,
            "generation_edge_completeness": "inserted_event_only",
            "legacy_identified_generation_edge_count": identified_child_identity_count,
            "identified_child_identity_count": identified_child_identity_count,
            "identified_not_inserted_count": identified_not_inserted_count,
            "unresolved_child_identity_count": unresolved_child_identity_count,
            "retention": event_ledgers_available,
            "puct_dynamics": event_ledgers_available,
            "frontier_curves": True,
        }
        compatibility_id = _hash_object(shared_signature)
        resolved_runs = [
            {"label": row["label"], "run_id": row["run_id"]}
            for row in run_registry_rows
        ]
        run_summaries = [
            _source_run_summary(run=row, spool=spool)
            for row in run_registry_rows
        ]
        run_fingerprints = [
            _source_run_fingerprint(run=row, run_summary=run_summary)
            for row, run_summary in zip(
                run_registry_rows, run_summaries, strict=True
            )
        ]
        run_fingerprint_by_id = {
            str(row["run_id"]): str(row["fingerprint"])
            for row in run_fingerprints
        }
        for row in run_summaries:
            row["source_fingerprint"] = run_fingerprint_by_id[str(row["run_id"])]
        manifest_fields = {
            "artifact_kind": ARTIFACT_KIND,
            "dataset_scope": DATASET_SCOPE,
            "evidence_basis": EVIDENCE_BASIS,
            "total_rollouts": args.total_rollouts,
            "run_count": len(run_registry_rows),
            "resolved_runs": resolved_runs,
            "compatibility_signature": shared_signature,
            "compatibility_signature_id": compatibility_id,
            "raw_score_direction": args.raw_score_direction,
            "raw_score_thresholds": list(args.raw_score_thresholds or ()),
            "capabilities": capabilities,
            "adapter_ids": sorted(adapter_ids),
            "source_schema_versions": sorted(source_schemas),
            "observed_archive_only": True,
            "counterfactual_tree_growth_supported": False,
            "counterfactual_final_score_supported": False,
            "optional_source_paths": [
                str(root) for _spec, root, _attempts in resolved
            ],
        }
        summary = {
            "schema_version": REPLAY_SOURCE_SCHEMA_VERSION,
            "artifact_kind": ARTIFACT_KIND,
            "run_count": len(run_registry_rows),
            "rollout_count": batch_count,
            "candidate_count": spool.count("candidates"),
            "parent_selection_count": spool.count("parent_selections"),
            "child_attempt_count": child_attempt_count,
            "sampler_event_count": sampler_event_count,
            "generation_edge_count": generation_edge_count,
            "generation_edge_completeness": "inserted_event_only",
            "legacy_identified_generation_edge_count": identified_child_identity_count,
            "identified_child_identity_count": identified_child_identity_count,
            "identified_not_inserted_count": identified_not_inserted_count,
            "unresolved_child_identity_count": unresolved_child_identity_count,
            "compatibility_signature_id": compatibility_id,
            "capabilities": capabilities,
            "observed_archive_only": True,
            "run_summaries": sorted(
                run_summaries, key=lambda row: str(row["run_id"])
            ),
        }
        registry = {
            "schema_version": REPLAY_SOURCE_PAYLOAD_SCHEMAS[RUN_REGISTRY_FILE],
            "compatibility_signature_id": compatibility_id,
            "runs": run_registry_rows,
        }
        field_by_basename = {
            basename: field_name
            for field_name, basename in PACKED_PAYLOAD_FILES.items()
        }
        # Capability tables are omitted when the source carries no evidence for
        # them.  The publisher still owns the fixed schema universe so a rerun
        # can safely remove stale optional payloads.
        published_files = tuple(
            basename
            for basename in REPLAY_SOURCE_PAYLOAD_SCHEMAS
            if basename in REPLAY_SOURCE_CORE_PAYLOAD_FILES
            or (
                basename in field_by_basename
                and spool.count(field_by_basename[basename]) > 0
            )
        )
        published_schemas = {
            basename: REPLAY_SOURCE_PAYLOAD_SCHEMAS[basename]
            for basename in published_files
        }
        publisher = ArtifactPublisher(
            args.out_dir,
            schema_version=REPLAY_SOURCE_SCHEMA_VERSION,
            tool_version=TOOL_VERSION,
            payload_schemas=published_schemas,
            cleanup_payload_schemas=REPLAY_SOURCE_PAYLOAD_SCHEMAS,
            manifest_fields=manifest_fields,
        )
        try:
            publisher.start()
            for basename in published_files:
                if basename == RUN_REGISTRY_FILE:
                    publisher.write_json(basename, registry)
                elif basename == SUMMARY_FILE:
                    publisher.write_json(basename, summary)
                elif basename == RUN_FINGERPRINT_FILE:
                    publisher.write_jsonl(basename, iter(run_fingerprints))
                else:
                    publisher.write_jsonl(
                        basename,
                        spool.iter_rows(field_by_basename[basename]),
                    )
            return publisher.complete(
                artifact_id_excluded_fields={"optional_source_paths"}
            )
        except Exception as exc:
            publisher.fail(exc)
            raise


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    if args.command == "pack":
        return _pack(args)
    raise ReplaySourceError(f"unsupported command: {args.command}")


if __name__ == "__main__":
    main()
