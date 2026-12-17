from __future__ import annotations

import copy
import json
import logging
import math
import os
import hashlib
import threading
import uuid
from collections import Counter
from dataclasses import dataclass, fields, replace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

from .parent_selection import (
    CANONICAL_ALLOCATION_TYPES,
    CANDIDATE_POOL_POLICY_FULL_SOURCE,
    COVERAGE_ALLOCATION_TYPES,
    LambdaContext,
    LambdaPolicySpec,
    PROBLEM_ROOT_ID,
    PROBLEM_ROOT_TOPOLOGY_POLICY,
    BundleEvidence,
    CandidateSnapshot,
    DFTSelectionRequest,
    parse_lambda_policy,
    parse_lambda_policy_json,
    resolve_lambda,
    select_dft_parents,
)
from .parent_selection.contracts import DFT_HISTORY_OBSERVATION_POLICY
from .parent_selection.allocation import allocate_top_k, build_allocation_candidates, lineage_weighting_fields, ranked_greedy_hard_lineage, RANKED_ALLOCATION_TYPES
from .parent_selection.quality.puct import PUCT_QUALITY_TRANSFORMS, puct_quality
from .tt_state import TTState

logger = logging.getLogger(__name__)

TT_SAMPLER_SCHEMA_VERSION = 4
TT_RESUME_SAMPLER_SCHEMA_VERSION = "tt_sampler_resume_v1"
DFT_SELECTOR_SCHEMA_VERSION = "dft_selector_v1"
MAX_SELECTOR_SCHEMA_VERSION = "max_selector_v1"
CANONICAL_DFT_EXECUTION_SNAPSHOT_V1 = "canonical_dft_execution_snapshot_v1"
CANONICAL_DFT_EXECUTION_SNAPSHOT_V2 = "canonical_dft_execution_snapshot_v2"
CANONICAL_PUCT_EXECUTION_SNAPSHOT_V1 = "canonical_puct_execution_snapshot_v1"
PUCT_NO_LINEAGE_SELECTOR_SCHEMA_VERSION = "puct_no_lineage_selector_v1"
PUCT_HARD_LINEAGE_SELECTOR_SCHEMA_VERSION = "puct_hard_lineage_selector_v1"
LC_PUCT_SELECTOR_SCHEMA_VERSION = "lc_puct_selector_v1"
CANONICAL_PUCT_FORMULA_ID = "canonical_puct_rank_prior_visit_bonus_v1"
HISTORY_KEY_DEPTHS = (4, 8, 12, 16, 20, 24, 28, 32, 36)
LINEAGE_SOURCE_HISTORICAL = "historical_snapshot"
LINEAGE_SOURCE_LEGACY_RETAINED = "legacy_retained_fallback"
LINEAGE_SOURCE_PARENT_DROPPED = "parent_dropped_before_insert"
TT_UPSTREAM_CONSTRUCTION_LENGTH_LIMITS: Dict[str, tuple[int, int]] = {
    # TTT-discover/examples/ac_inequalities/env.py:
    # AutoCorrInequalityEnv.construction_length_limits
    "first_autocorrelation_inequality": (1000, 100000),
    "second_autocorrelation_inequality": (1000, 100000),
}
TT_UPSTREAM_MAX_CONSTRUCTION_LEN: Dict[str, int] = {
    # TTT-discover/examples/erdos_min_overlap/env.py:
    # ErdosMinOverlapEnv.max_construction_len
    "erdos_min_overlap": 1000,
}


@dataclass
class TTSamplerConfig:
    file_path: str
    max_buffer_size: int = 1000
    puct_c: float = 1.0
    puct_normalization: Optional[str] = None
    topk_children: int = 2
    batch_size: int = 1
    initial_state_code_source: str = "local_program"
    refresh_initial_hook: Optional[Callable[[TTState], None]] = None
    parent_selector: Optional[str] = None
    allocation_type: Optional[str] = None
    lineage_weighting: str = "inverse_depth"
    lc_lambda: Optional[float] = None
    allocation_lambda_policy: Any = None
    total_rollouts: Optional[int] = None
    dft_r_target: Optional[int] = None
    dft_frontier_prior_c: float = 0.5


@dataclass
class StagedSamplerSelection:
    """One selection preview whose sampler mutations are deferred to commit."""

    sampler_identity: int
    archive_state_ids: tuple[str, ...]
    selected_states_after_refresh: tuple[TTState, ...]
    last_sampled_id_before: Optional[str]
    last_sampled_id_after: Optional[str]
    last_scale_before: float
    last_scale_after: float
    canonical_dft_profile_before: Optional[tuple[Any, ...]]
    canonical_dft_profile_after: Optional[tuple[Any, ...]]
    canonical_dft_underflow_warned_before: bool
    canonical_dft_underflow_warned_after: bool
    consumed: bool = False


class TTExecutionContext:
    """Live rollout identity and selected-parent state, independent of recording."""

    def __init__(self) -> None:
        self.active = False
        self.rollout_id: Optional[int] = None
        self.execution_attempt_uuid: Optional[str] = None
        self.selection_call_index = 0
        self.expected_rollouts_per_parent: Optional[int] = None
        self.requested_parent_batch_size: Optional[int] = None
        self.run_id: Optional[str] = None
        self._selection_by_state_id: Dict[str, Dict[str, Any]] = {}
        self._completed_child_attempt_ids: set[str] = set()

    def begin(
        self,
        *,
        rollout_id: int,
        run_id: Optional[str],
        expected_rollouts_per_parent: int,
        requested_parent_batch_size: int,
        execution_attempt_uuid: Optional[str] = None,
    ) -> None:
        if self.active:
            raise RuntimeError(
                "Cannot begin a new TT execution rollout while the previous rollout is active."
            )
        if type(rollout_id) is not int or rollout_id < 0:
            raise ValueError("TT execution rollout_id must be a non-negative integer")
        if type(expected_rollouts_per_parent) is not int or expected_rollouts_per_parent <= 0:
            raise ValueError("TT execution expected_rollouts_per_parent must be positive")
        if type(requested_parent_batch_size) is not int or requested_parent_batch_size <= 0:
            raise ValueError("TT execution requested_parent_batch_size must be positive")
        self.active = True
        self.rollout_id = rollout_id
        self.execution_attempt_uuid = execution_attempt_uuid or str(uuid.uuid4())
        self.selection_call_index = 0
        self.expected_rollouts_per_parent = expected_rollouts_per_parent
        self.requested_parent_batch_size = requested_parent_batch_size
        self.run_id = run_id
        self._selection_by_state_id = {}
        self._completed_child_attempt_ids = set()

    def complete(self) -> None:
        self.active = False
        self.rollout_id = None
        self.execution_attempt_uuid = None
        self.selection_call_index = 0
        self.expected_rollouts_per_parent = None
        self.requested_parent_batch_size = None
        self.run_id = None
        self._selection_by_state_id = {}
        self._completed_child_attempt_ids = set()

    def selection_context(self, requested_parent_batch_size: int) -> Dict[str, Any]:
        if not self.active or self.execution_attempt_uuid is None or self.rollout_id is None:
            raise RuntimeError("TT execution rollout has not been started")
        call_index = self.selection_call_index
        self.selection_call_index += 1
        selection_batch_id = f"{self.rollout_id}:{self.execution_attempt_uuid}:{call_index}"
        return {
            "run_id": self.run_id,
            "rollout_id": self.rollout_id,
            # Preserve the v1.21 wire key; runtime now owns the value.
            "audit_attempt_uuid": self.execution_attempt_uuid,
            "selection_call_index": call_index,
            "selection_batch_id": selection_batch_id,
            "requested_parent_batch_size": int(requested_parent_batch_size),
            "expected_rollouts_per_parent": self.expected_rollouts_per_parent,
        }

    def record_selection_snapshot(self, snapshot: Optional[Mapping[str, Any]]) -> None:
        if not snapshot:
            return
        strategy = snapshot.get("strategy_attestation")
        strategy = strategy if isinstance(strategy, Mapping) else {}
        is_canonical_puct = (
            snapshot.get("snapshot_schema_version")
            == CANONICAL_PUCT_EXECUTION_SNAPSHOT_V1
        )
        compact_candidates = {
            str(row.get("state_id")): row
            for row in snapshot.get("candidate_snapshots") or []
            if isinstance(row, Mapping) and isinstance(row.get("state_id"), str)
        }
        for raw_row in snapshot.get("parent_selections") or []:
            if not isinstance(raw_row, Mapping):
                continue
            state_id = raw_row.get("state_id")
            if not isinstance(state_id, str) or not state_id:
                continue
            candidate = compact_candidates.get(state_id, {})
            selected_context = {
                **dict(raw_row),
                "selected_state_id": state_id,
                "selected_program_id": raw_row.get("program_id"),
                "selector_slot": raw_row.get("slot"),
            }
            if is_canonical_puct:
                selected_context.update(
                    {
                        "selection_score": candidate.get("quality_score"),
                        "selection_rank": candidate.get("quality_rank"),
                        "rank_prior": candidate.get("prior_score"),
                        "puct_q": candidate.get("puct_q"),
                        "puct_m": candidate.get("puct_m"),
                        "puct_bonus": candidate.get("puct_bonus"),
                        "puct_visit_count": candidate.get("puct_visit_count"),
                        "puct_T": strategy.get("puct_T"),
                        "puct_scale_scope": strategy.get("puct_scale_scope"),
                        "puct_scale_value": strategy.get("puct_scale_value"),
                    }
                )
            else:
                selected_context.update(
                    {
                        "selected_q_dft": candidate.get("quality_score"),
                        "selected_dft_source_rank": candidate.get("quality_rank"),
                        "selected_dft_candidate_pool_rank": candidate.get("pool_rank"),
                        "selected_allocation_phi": candidate.get(
                            "allocation_features"
                        ),
                        "selected_allocation_feature_path": candidate.get(
                            "allocation_feature_path"
                        ),
                        "ftba_threshold_policy": "not_used_canonical_dft",
                        "ftba_quality_semantics": raw_row.get("quality_semantics"),
                        "ftba_threshold_value_current": None,
                        "current_frontier_value": None,
                    }
                )
            self._selection_by_state_id[state_id] = selected_context

    def selected_context_for_state(self, state_id: str) -> Optional[Dict[str, Any]]:
        row = self._selection_by_state_id.get(state_id)
        return dict(row) if row else None

    def selection_rows(self) -> List[Dict[str, Any]]:
        """Return the latest staged status for every selected parent."""

        return [dict(row) for row in self._selection_by_state_id.values()]

    def mark_selection(
        self,
        parent_selection_id: Optional[str],
        status: str,
        reason: Optional[str] = None,
    ) -> None:
        if not parent_selection_id:
            return
        for row in self._selection_by_state_id.values():
            if row.get("parent_selection_id") == parent_selection_id:
                row["selection_status"] = status
                row["selection_status_reason"] = reason

    def claim_child_outcome(self, child_attempt_id: Optional[str]) -> bool:
        """Claim one terminal outcome for a runtime child identity."""

        if not isinstance(child_attempt_id, str) or not child_attempt_id:
            return False
        if child_attempt_id in self._completed_child_attempt_ids:
            return False
        self._completed_child_attempt_ids.add(child_attempt_id)
        return True

    def has_child_outcome(self, child_attempt_id: Optional[str]) -> bool:
        return (
            isinstance(child_attempt_id, str)
            and bool(child_attempt_id)
            and child_attempt_id in self._completed_child_attempt_ids
        )

    def build_sample_metadata(
        self,
        tt_context: Optional[Mapping[str, Any]],
        rollout_idx: int,
    ) -> Optional[Dict[str, Any]]:
        if not (self.active and isinstance(tt_context, Mapping)):
            return None
        parent_selection_id = tt_context.get("parent_selection_id")
        if not isinstance(parent_selection_id, str) or not parent_selection_id:
            return None
        child_attempt_id = f"{parent_selection_id}:r{rollout_idx}"
        return {
            "run_id": self.run_id,
            "rollout_id": self.rollout_id,
            "audit_attempt_uuid": self.execution_attempt_uuid,
            "selection_batch_id": tt_context.get("selection_batch_id"),
            "parent_selection_id": parent_selection_id,
            "child_attempt_id": child_attempt_id,
            "rollout_idx_within_parent": int(rollout_idx),
            "expected_rollouts_per_parent": self.expected_rollouts_per_parent,
            "parent_state_id": tt_context.get("state_id"),
            "parent_program_id": tt_context.get("program_id"),
            "parent_timestep": tt_context.get("timestep"),
            "rank_parent_value": tt_context.get("rank_parent_value"),
            "rank_parent_raw_score": tt_context.get("rank_parent_raw_score"),
            "rank_parent_construction_hash": tt_context.get("rank_parent_construction_hash"),
            "rank_parent_code_hash": tt_context.get("rank_parent_code_hash"),
            "prompt_parent_value": tt_context.get("value"),
            "prompt_parent_raw_score": tt_context.get("raw_score"),
            "prompt_parent_construction_hash": tt_context.get("prompt_parent_construction_hash"),
            "prompt_parent_code_hash": tt_context.get("prompt_parent_code_hash"),
            "child_attempt_id_assigned_before_generation": True,
        }


class TTStateSampler:
    """
    PUCT sampler for TT-style state search.
    """

    def __init__(self, cfg: TTSamplerConfig, *, resume_snapshot_path: Optional[str] = None):
        self.cfg = cfg
        if cfg.allocation_type == "noisy_or":
            raise ValueError("unsupported canonical DFT allocation type: 'noisy_or'")
        lineage_weighting_fields(cfg.lineage_weighting)
        if cfg.lineage_weighting != "inverse_depth" and cfg.allocation_type not in COVERAGE_ALLOCATION_TYPES:
            raise ValueError("lineage weighting requires a coverage allocator")
        self._lock = threading.Lock()
        self._states: List[TTState] = []
        self._initial_states: List[TTState] = []
        self._n: Dict[str, int] = {}
        self._m: Dict[str, float] = {}
        self._T: int = 0
        self._last_scale: float = 1.0
        self._last_sampled_id: Optional[str] = None
        self._loaded_from_existing_file = False
        self._load_time_topk_drop_count = 0
        self._load_time_topk_dropped_state_ids_top50: List[str] = []
        self._load_time_global_trim_drop_count = 0
        self._load_time_global_trim_dropped_state_ids_top50: List[str] = []
        self._ftba_child_outcome_by_id: Dict[str, Dict[str, Any]] = {}
        self._ftba_bundle_children: Dict[str, List[Dict[str, Any]]] = {}
        self._ftba_finalized_parent_selection_ids: set[str] = set()
        self._ftba_bundle_records: List[Dict[str, Any]] = []
        self._canonical_dft_profile: Optional[tuple[Any, ...]] = None
        self._canonical_dft_underflow_warned = False
        self._checkpoint_configuration_metadata: Dict[str, Any] = {}
        self._checkpoint_has_puct_normalization = True
        self._puct_normalization_explicit = self.cfg.puct_normalization is not None
        self._allocation_lambda_policy: Optional[LambdaPolicySpec] = None
        if self.cfg.allocation_lambda_policy is not None:
            self._allocation_lambda_policy = (
                parse_lambda_policy_json(self.cfg.allocation_lambda_policy)
                if isinstance(self.cfg.allocation_lambda_policy, str)
                else parse_lambda_policy(self.cfg.allocation_lambda_policy)
            )
        self.continuation_horizon: int | None = None
        self._ensure_parent_dir()
        self._validate_lc_config()
        if resume_snapshot_path is None:
            self._load_if_exists()
        else:
            if os.path.realpath(resume_snapshot_path) == os.path.realpath(self.cfg.file_path):
                raise ValueError("TT live sampler path cannot overwrite its immutable resume snapshot")
            self._load_resume_snapshot(resume_snapshot_path)

    @property
    def training_horizon(self):
        return self.continuation_horizon or self.cfg.total_rollouts

    @property
    def selection_policy(self):
        policy = self._allocation_lambda_policy
        if policy is not None and self.continuation_horizon is not None:
            return replace(policy, period=policy.period or self.cfg.total_rollouts)
        return policy

    def _resume_configuration(self) -> Dict[str, Any]:
        """The immutable selector contract, excluding the live path and callback."""
        configuration = dict(self._checkpoint_configuration_metadata)
        configuration.update({
            field.name: getattr(self.cfg, field.name)
            for field in fields(TTSamplerConfig)
            if field.name not in {"file_path", "refresh_initial_hook", "allocation_lambda_policy", "lineage_weighting", "puct_normalization"}
        })
        if self.cfg.parent_selector == "lc_puct" and self._checkpoint_has_puct_normalization:
            configuration["puct_normalization"] = self.cfg.puct_normalization
        configuration.update(lineage_weighting_fields(self.cfg.lineage_weighting))
        configuration["allocation_lambda_policy"] = (
            self._allocation_lambda_policy.semantic_object()
            if self._allocation_lambda_policy is not None else None
        )
        if self.cfg.parent_selector == "dft":
            configuration["history_observation_policy"] = DFT_HISTORY_OBSERVATION_POLICY
        # JSON normalizes tuple/list spelling without changing selector semantics.
        return json.loads(json.dumps(configuration, allow_nan=False))

    def _resume_snapshot_payload_locked(self) -> Dict[str, Any]:
        if set(self._ftba_bundle_children) - self._ftba_finalized_parent_selection_ids:
            raise RuntimeError("Cannot checkpoint unfinished TT child bundles")
        return {
            "schema_version": TT_RESUME_SAMPLER_SCHEMA_VERSION,
            "configuration": self._resume_configuration(),
            "states": [state.to_dict() for state in self._states],
            "initial_state_ids": [state.id for state in self._initial_states],
            "n": self._n,
            "m": self._m,
            "T": self._T,
            "last_scale": self._last_scale,
            "last_sampled_id": self._last_sampled_id,
            "ftba_child_outcome_by_id": self._ftba_child_outcome_by_id,
            "ftba_bundle_children": self._ftba_bundle_children,
            "ftba_finalized_parent_selection_ids": sorted(self._ftba_finalized_parent_selection_ids),
            # Preserve every reward (including duplicates) and the original order.
            "ftba_bundle_records": self._ftba_bundle_records,
            "canonical_dft_profile": self._canonical_dft_profile,
            "canonical_dft_underflow_warned": self._canonical_dft_underflow_warned,
            "origin": {
                "loaded_from_existing_file": self._loaded_from_existing_file,
                "load_time_topk_drop_count": self._load_time_topk_drop_count,
                "load_time_topk_dropped_state_ids_top50": self._load_time_topk_dropped_state_ids_top50,
                "load_time_global_trim_drop_count": self._load_time_global_trim_drop_count,
                "load_time_global_trim_dropped_state_ids_top50": self._load_time_global_trim_dropped_state_ids_top50,
            },
        }

    def resume_state_sha256(self) -> str:
        """Digest the actual in-memory state, suitable for before/after proof."""
        with self._lock:
            encoded = json.dumps(
                self._resume_snapshot_payload_locked(), ensure_ascii=True,
                sort_keys=True, separators=(",", ":"),
            ).encode("utf-8")
            return hashlib.sha256(encoded).hexdigest()

    def save_resume_snapshot(self, path: str) -> None:
        """Persist the completed search boundary without pruning or reordering it."""
        with self._lock:
            payload = self._resume_snapshot_payload_locked()
            if self.cfg.parent_selector == "lc_puct":
                payload["configuration"]["puct_normalization"] = self.cfg.puct_normalization
            # Existing committed snapshots must never be silently overwritten.
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, "x", encoding="utf-8") as stream:
                json.dump(payload, stream, ensure_ascii=True)
                stream.flush()
                os.fsync(stream.fileno())
            # Preserve the loaded digest until a new snapshot is actually saved.
            self._checkpoint_has_puct_normalization = True

    def _load_resume_snapshot(self, path: str) -> None:
        """Restore a verified, versioned checkpoint verbatim; no legacy repair."""
        with open(path, "r", encoding="utf-8") as stream:
            payload = json.load(stream)
        if payload.get("schema_version") != TT_RESUME_SAMPLER_SCHEMA_VERSION:
            raise ValueError(f"Unsupported TT sampler resume snapshot: {path}")
        configuration = payload.get("configuration")
        if isinstance(configuration, dict) and self.cfg.parent_selector == "lc_puct":
            self._checkpoint_has_puct_normalization = "puct_normalization" in configuration
            if not self._checkpoint_has_puct_normalization and not self._puct_normalization_explicit:
                raise ValueError("LC-PUCT checkpoint needs normalization resolved from its execution evidence")
        expected_configuration = self._resume_configuration()
        if isinstance(configuration, dict) and configuration.get("lineage_weighting", "inverse_depth") != self.cfg.lineage_weighting:
            raise ValueError("TT sampler checkpoint lineage weighting does not match this run")
        if not isinstance(configuration, dict) or {
            key: value for key, value in configuration.items() if key in expected_configuration
        } != expected_configuration:
            raise ValueError("TT sampler checkpoint selector configuration does not match this run")
        # Keep inert metadata in the snapshot digest; only current fields configure execution.
        self._checkpoint_configuration_metadata = {
            key: value for key, value in configuration.items() if key not in expected_configuration
        }
        state_fields = {field.name for field in fields(TTState)}
        if not payload.get("states") or any(set(row) != state_fields for row in payload["states"]):
            raise ValueError("TT resume snapshot has missing or incomplete archive states")
        states = [TTState(**row) for row in payload["states"]]
        state_by_id = {state.id: state for state in states}
        initial_ids = payload["initial_state_ids"]
        if (
            len(state_by_id) != len(states)
            or len(initial_ids) != self.cfg.batch_size
            or len(set(initial_ids)) != len(initial_ids)
            or any(state_id not in state_by_id for state_id in initial_ids)
        ):
            raise ValueError("TT resume snapshot has inconsistent archive/initial state IDs")
        if any(type(count) is not int or count < 0 for count in payload["n"].values()):
            raise ValueError("TT resume snapshot has invalid visit counts")
        if type(payload["T"]) is not int or payload["T"] < 0:
            raise ValueError("TT resume snapshot has an invalid total visit count")
        finalized = set(payload["ftba_finalized_parent_selection_ids"])
        if set(payload["ftba_bundle_children"]) - finalized:
            raise ValueError("TT resume snapshot contains unfinished child bundles")

        def restore_tuple(value):
            return tuple(restore_tuple(item) for item in value) if isinstance(value, list) else value

        self._states = states
        self._initial_states = [state_by_id[state_id] for state_id in initial_ids]
        self._n = payload["n"]
        self._m = payload["m"]
        self._T = payload["T"]
        self._last_scale = payload["last_scale"]
        self._last_sampled_id = payload["last_sampled_id"]
        self._ftba_child_outcome_by_id = payload["ftba_child_outcome_by_id"]
        self._ftba_bundle_children = payload["ftba_bundle_children"]
        self._ftba_finalized_parent_selection_ids = finalized
        self._ftba_bundle_records = payload["ftba_bundle_records"]
        self._canonical_dft_profile = restore_tuple(payload["canonical_dft_profile"])
        self._canonical_dft_underflow_warned = payload["canonical_dft_underflow_warned"]
        for name, value in payload["origin"].items():
            if name not in {
                "loaded_from_existing_file", "load_time_topk_drop_count",
                "load_time_topk_dropped_state_ids_top50", "load_time_global_trim_drop_count",
                "load_time_global_trim_dropped_state_ids_top50",
            }:
                raise ValueError(f"Unknown TT resume origin field: {name}")
            setattr(self, f"_{name}", value)
        expected_digest = hashlib.sha256(json.dumps(
            payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")).hexdigest()
        if self.resume_state_sha256() != expected_digest:
            raise ValueError("TT resume changed the persisted sampler state")
        logger.info("TT sampler restored: state_sha256=%s states=%d bundles=%d visits=%d",
                    expected_digest, len(states), len(self._ftba_bundle_records), self._T)

    def write_live_state(self) -> None:
        """Update the convenience JSON only after checkpoint validation succeeds."""
        with self._lock:
            self._save()

    def _validate_lc_config(self) -> None:
        if (
            isinstance(self.cfg.puct_c, bool)
            or not isinstance(self.cfg.puct_c, (int, float))
            or not math.isfinite(float(self.cfg.puct_c))
            or float(self.cfg.puct_c) < 0.0
        ):
            raise ValueError("puct_c must be finite and non-negative")
        self.cfg.puct_c = float(self.cfg.puct_c)
        parent_selector = self.cfg.parent_selector
        if parent_selector == "lc_puct":
            if self.cfg.puct_normalization is None:
                self.cfg.puct_normalization = "minmax"
            if self.cfg.puct_normalization not in PUCT_QUALITY_TRANSFORMS:
                raise ValueError("LC-PUCT normalization must be rank or minmax")
        elif self.cfg.puct_normalization is not None:
            raise ValueError("PUCT normalization requires LC-PUCT")
        if parent_selector is not None and parent_selector not in {
            "puct_hard_lineage",
            "puct_no_lineage",
            "lc_puct",
            "dft",
        }:
            raise ValueError(
                "tt parent selector must be one of "
                "puct_hard_lineage, puct_no_lineage, lc_puct, dft."
            )
        if parent_selector in {"dft", "lc_puct"}:
            if parent_selector == "lc_puct" and (
                self.cfg.allocation_type != "max"
                or self._allocation_lambda_policy is None
                or self._allocation_lambda_policy.semantic_object()
                != {"type": "reverse_centered_sigmoid_v1"}
            ):
                raise ValueError("LC-PUCT requires max allocation and reverse_centered_sigmoid_v1")
            if self.cfg.allocation_type not in CANONICAL_ALLOCATION_TYPES:
                raise ValueError(
                    "canonical DFT requires allocation_type ranked_topk, ranked_greedy_hard_lineage, or max"
                )
            if self.cfg.allocation_type == "max":
                if self.cfg.lc_lambda is not None:
                    raise ValueError(
                        "max allocation rejects scalar --tt-lc-lambda and requires "
                        "--tt-allocation-lambda-policy-json"
                    )
                if self._allocation_lambda_policy is None:
                    raise ValueError(
                        "max allocation requires --tt-allocation-lambda-policy-json"
                    )
                if type(self.cfg.total_rollouts) is not int or self.cfg.total_rollouts <= 0:
                    raise ValueError(
                        "policy-based max requires explicit total_rollouts > 0"
                    )
                resolve_lambda(
                    self._allocation_lambda_policy,
                    LambdaContext(0, self.cfg.total_rollouts),
                )
            elif self.cfg.lc_lambda is not None or self._allocation_lambda_policy is not None:
                raise ValueError(
                    "ranked_topk allocation cannot define lambda scalar or policy"
                )
        elif self.cfg.lc_lambda is not None and not (
            0.0 <= float(self.cfg.lc_lambda) <= 1.0
        ):
            raise ValueError("--tt-lc-lambda must be in [0, 1].")
        elif self._allocation_lambda_policy is not None:
            raise ValueError(
                "lambda policy is only supported by canonical DFT coverage allocation"
            )
        if parent_selector == "dft" and (
            type(self.cfg.dft_r_target) is not int or self.cfg.dft_r_target <= 0
        ):
            raise ValueError("canonical DFT requires --tt-dft-r-target > 0.")
        if not math.isfinite(float(self.cfg.dft_frontier_prior_c)) or not (
            0.0 < float(self.cfg.dft_frontier_prior_c) <= 1.0
        ):
            raise ValueError("--tt-dft-frontier-prior-c must be finite and in (0, 1].")


    def _resolve_parent_selector(self, lineage_blocking: bool, parent_selector: Optional[str]) -> str:
        selector = parent_selector if parent_selector is not None else self.cfg.parent_selector
        if selector:
            if selector not in {
                "puct_hard_lineage",
                "puct_no_lineage",
                "lc_puct",
                "dft",
            }:
                raise ValueError(f"Unsupported TT parent selector: {selector}")
            return selector
        return "puct_hard_lineage" if lineage_blocking else "puct_no_lineage"

    def _ensure_parent_dir(self) -> None:
        parent = os.path.dirname(self.cfg.file_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

    def _load_if_exists(self) -> None:
        if not os.path.exists(self.cfg.file_path):
            return
        self._loaded_from_existing_file = True
        with open(self.cfg.file_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        schema_version = int(payload.get("schema_version", 0) or 0)
        code_source = payload.get("tt_initial_state_code_source")
        initial_states_payload = payload.get("initial_states")
        if (
            schema_version != TT_SAMPLER_SCHEMA_VERSION
            or code_source != self.cfg.initial_state_code_source
            or not isinstance(initial_states_payload, list)
        ):
            raise ValueError(
                f"Incompatible TT sampler state file at {self.cfg.file_path}. "
                "Delete this sampler JSON and rerun initialization."
            )
        self._states = [TTState.from_dict(x) for x in payload.get("states", [])]
        state_by_id = {state.id: state for state in self._states}
        self._initial_states = []
        for entry in initial_states_payload:
            state_id = entry.get("id")
            if state_id not in state_by_id:
                raise ValueError(
                    f"Corrupt TT sampler state file at {self.cfg.file_path}: "
                    f"initial state {state_id!r} missing from states."
                )
            self._initial_states.append(state_by_id[state_id])
        if len(self._initial_states) != int(self.cfg.batch_size):
            raise ValueError(
                f"Incompatible TT sampler state file at {self.cfg.file_path}: "
                f"expected {self.cfg.batch_size} initial states, found {len(self._initial_states)}. "
                "Delete this sampler JSON and rerun initialization."
            )
        self._n = {str(k): int(v) for k, v in (payload.get("n", {}) or {}).items()}
        self._m = {str(k): float(v) for k, v in (payload.get("m", {}) or {}).items()}
        self._T = int(payload.get("T", 0))
        self._last_scale = float(payload.get("last_scale", 1.0))
        self._last_sampled_id = payload.get("last_sampled_id")
        self._normalize_historical_lineage_locked()
        load_topk_events = self._apply_topk_children_locked(
            audit_context=None,
            event_reason="topk_per_parent_load",
            buffer_entry_phase="load",
            topk_update_semantics=None,
            event_stage="load",
        )
        self._load_time_topk_drop_count = len(load_topk_events)
        self._load_time_topk_dropped_state_ids_top50 = [
            str(event.get("subject_state_id"))
            for event in load_topk_events[:50]
            if event.get("subject_state_id") is not None
        ]
        load_trim_events = self._trim_global_buffer_locked(
            audit_context=None,
            trigger_state_id=None,
            event_stage="load",
        )
        self._load_time_global_trim_drop_count = len(load_trim_events)
        self._load_time_global_trim_dropped_state_ids_top50 = [
            str(event.get("subject_state_id"))
            for event in load_trim_events[:50]
            if event.get("subject_state_id") is not None
        ]
    def _save(self) -> None:
        payload = {
            "schema_version": TT_SAMPLER_SCHEMA_VERSION,
            "tt_initial_state_code_source": self.cfg.initial_state_code_source,
            "states": [s.to_dict() for s in self._states],
            "initial_states": [s.to_dict() for s in self._initial_states],
            "n": self._n,
            "m": self._m,
            "T": self._T,
            "last_scale": self._last_scale,
            "last_sampled_id": self._last_sampled_id,
            "topk_children": int(self.cfg.topk_children),
        }
        tmp_path = f"{self.cfg.file_path}.tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=True, sort_keys=True)
            os.replace(tmp_path, self.cfg.file_path)
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    logger.warning("Failed to remove temporary TT sampler file %s", tmp_path)
            raise

    def flush(self) -> None:
        with self._lock:
            self._flush_locked(save=True, audit_context=None)

    def flush_with_context(
        self,
        execution_context: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            return self._flush_locked(save=True, audit_context=execution_context)

    def _flush_locked(self, *, save: bool, audit_context: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
        events = self._apply_topk_children_locked(
            audit_context=audit_context,
            event_reason="topk_per_parent_flush",
            buffer_entry_phase="flush",
            topk_update_semantics=None,
            event_stage="flush",
        )
        events.extend(
            self._trim_global_buffer_locked(
                audit_context=audit_context,
                trigger_state_id=None,
                event_stage="flush",
            )
        )
        if save:
            self._save()
        return events

    def is_empty(self) -> bool:
        with self._lock:
            return len(self._states) == 0

    def get_state(self, state_id: str) -> Optional[TTState]:
        with self._lock:
            for state in self._states:
                if state.id == state_id:
                    return state
        return None

    def iter_states(self) -> List[TTState]:
        """Return a stable snapshot of buffered states."""
        with self._lock:
            return list(self._states)

    def execution_state_snapshot(self) -> List[Dict[str, Any]]:
        """Return normalized runtime state facts for an observational sink.

        This is deliberately independent from whether any sink is enabled.  It
        exposes current retained geometry plus the immutable historical path;
        consumers must not feed these rows back into selection.
        """

        with self._lock:
            state_map = {state.id: state for state in self._states}
            rows: List[Dict[str, Any]] = []
            for archive_index, state in enumerate(self._states):
                fields = self._audit_state_fields_locked(
                    state,
                    state_map,
                    buffer_index=archive_index,
                )
                historical_path = list(fields["lineage_path_ids_root_to_self"])
                retained_path = list(fields["retained_lineage_path_ids_root_to_self"])
                metadata = state.metadata if isinstance(state.metadata, dict) else {}
                rows.append(
                    {
                        "state_id": state.id,
                        "program_id": state.program_id,
                        "is_initial_state": self._is_initial_state_locked(state),
                        "restored_from_checkpoint": bool(self._loaded_from_existing_file),
                        "historical_parent_state_id": (
                            historical_path[-2] if len(historical_path) > 1 else None
                        ),
                        "historical_depth": max(0, len(historical_path) - 1),
                        "historical_path_source": state.lineage_path_source,
                        "retained_parent_state_id": (
                            retained_path[-2] if len(retained_path) > 1 else None
                        ),
                        "retained_depth": max(0, len(retained_path) - 1),
                        "retained_path_source": "runtime.archive_snapshot",
                        "retention_truncated": bool(
                            fields["lineage_truncated_by_retention"]
                        ),
                        "origin_child_attempt_id": (
                            metadata.get("child_attempt_id")
                            or metadata.get("audit_child_attempt_id")
                        ),
                        "archive_index_current": archive_index,
                        "timestep": int(state.timestep),
                        "state_value": float(state.value),
                        "raw_score": state.raw_score,
                        "parent_values": list(state.parent_values),
                        "construction_hash": fields["construction_hash"],
                        "construction_length": fields["construction_length"],
                        "code_hash": fields["code_hash"],
                        "dedup_key_type": fields["dedup_key_type"],
                        "dedup_key_hash": fields["dedup_key_hash"],
                        "created_at_unix_s": state.created_at,
                    }
                )
            return rows

    def execution_state_fact(self, state: TTState) -> Dict[str, Any]:
        """Return a source fact for a generated state even if it is no longer retained."""

        with self._lock:
            state_map = {item.id: item for item in self._states}
            state_map[state.id] = state
            archive_index = next(
                (
                    index
                    for index, item in enumerate(self._states)
                    if item.id == state.id
                ),
                None,
            )
            fields = self._audit_state_fields_locked(state, state_map)
            historical_path = list(fields["lineage_path_ids_root_to_self"])
            retained_path = list(fields["retained_lineage_path_ids_root_to_self"])
            metadata = state.metadata if isinstance(state.metadata, dict) else {}
            return {
                "state_id": state.id,
                "program_id": state.program_id,
                "is_initial_state": self._is_initial_state_locked(state),
                "restored_from_checkpoint": False,
                "historical_parent_state_id": (
                    historical_path[-2] if len(historical_path) > 1 else None
                ),
                "historical_depth": max(0, len(historical_path) - 1),
                "historical_path_source": state.lineage_path_source,
                "retained_parent_state_id": (
                    retained_path[-2] if len(retained_path) > 1 else None
                ),
                "retained_depth": max(0, len(retained_path) - 1),
                "retained_path_source": (
                    "runtime.archive_snapshot"
                    if archive_index is not None
                    else "runtime.generated_state_fact"
                ),
                "retention_truncated": bool(
                    fields["lineage_truncated_by_retention"]
                ),
                "origin_child_attempt_id": (
                    metadata.get("child_attempt_id")
                    or metadata.get("audit_child_attempt_id")
                ),
                "archive_index_current": archive_index,
                "timestep": int(state.timestep),
                "state_value": float(state.value),
                "raw_score": state.raw_score,
                "parent_values": list(state.parent_values),
                "construction_hash": fields["construction_hash"],
                "construction_length": fields["construction_length"],
                "code_hash": fields["code_hash"],
                "dedup_key_type": fields["dedup_key_type"],
                "dedup_key_hash": fields["dedup_key_hash"],
                "created_at_unix_s": state.created_at,
            }

    def get_visit_count(self, state_id: str) -> int:
        with self._lock:
            return int(self._n.get(state_id, 0))

    def execution_evidence_fresh_only_manifest_fields(self) -> Dict[str, Any]:
        with self._lock:
            state_map = {s.id: s for s in self._states}
            lineage_source_counts: Dict[str, int] = {}
            truncated_count = 0
            historical_depths: List[int] = []
            retained_depths: List[int] = []
            for state in self._states:
                self._ensure_state_historical_lineage_locked(state, state_map)
                source = state.lineage_path_source or "unknown"
                lineage_source_counts[source] = lineage_source_counts.get(source, 0) + 1
                historical_path = self._lineage_path_root_to_self_locked(state.id, state_map)
                retained_path, retained_complete = self._retained_lineage_path_root_to_self_locked(state.id, state_map)
                if historical_path != retained_path or not retained_complete:
                    truncated_count += 1
                historical_depths.append(max(0, len(historical_path) - 1))
                retained_depths.append(max(0, len(retained_path) - 1))
            return {
                "fresh_only_paper_mvp": True,
                "resume_sampler_state_loaded": bool(self._loaded_from_existing_file),
                "load_time_topk_drop_count": int(self._load_time_topk_drop_count),
                "load_time_topk_dropped_state_ids_top50": list(self._load_time_topk_dropped_state_ids_top50),
                "load_time_global_trim_drop_count": int(self._load_time_global_trim_drop_count),
                "load_time_global_trim_dropped_state_ids_top50": list(
                    self._load_time_global_trim_dropped_state_ids_top50
                ),
                "sampler_lineage_path_source_distribution": lineage_source_counts,
                "sampler_lineage_truncated_by_retention_count": truncated_count,
                "sampler_lineage_truncated_by_retention_rate": (
                    truncated_count / len(self._states) if self._states else 0.0
                ),
                "mean_historical_depth": (
                    sum(historical_depths) / len(historical_depths) if historical_depths else None
                ),
                "mean_retained_depth": (
                    sum(retained_depths) / len(retained_depths) if retained_depths else None
                ),
            }

    def _initial_state_ids_locked(self) -> set[str]:
        return {state.id for state in self._initial_states}

    def _is_initial_state_locked(self, state: TTState) -> bool:
        # Root/program markers also identify initial states during initialization,
        # before the explicit initial-state list is populated.
        return state.id in self._initial_state_ids_locked() or (
            state.parent_state_id is None
            or (isinstance(state.metadata, dict) and state.metadata.get("source") == "initial_program")
        )

    def add_initial_state(self, state: TTState, save: bool = True) -> None:
        with self._lock:
            state.historical_lineage_path_ids_root_to_self = [state.id]
            state.lineage_path_source = LINEAGE_SOURCE_HISTORICAL
            existing_ids = {s.id for s in self._states}
            if state.id in existing_ids:
                if state.id not in self._initial_state_ids_locked():
                    self._initial_states.append(next(s for s in self._states if s.id == state.id))
                if save:
                    self._save()
                return
            self._states.append(state)
            if state.id not in self._initial_state_ids_locked():
                self._initial_states.append(state)
            if save:
                self._save()

    def add_initial_states(self, states: List[TTState], save: bool = True) -> None:
        with self._lock:
            existing_ids = {s.id for s in self._states}
            initial_ids = self._initial_state_ids_locked()
            for state in states:
                state.historical_lineage_path_ids_root_to_self = [state.id]
                state.lineage_path_source = LINEAGE_SOURCE_HISTORICAL
                if state.id not in existing_ids:
                    self._states.append(state)
                    existing_ids.add(state.id)
                if state.id not in initial_ids:
                    ref = next(s for s in self._states if s.id == state.id)
                    self._initial_states.append(ref)
                    initial_ids.add(state.id)
            if save:
                self._save()

    def _refresh_initial_state_locked(self, state: TTState) -> None:
        hook = self.cfg.refresh_initial_hook
        if hook is None or not self._is_initial_state_locked(state):
            return
        original_id = state.id
        # Hooks may mutate construction in place, including before raising or
        # after inspecting a partially refreshed state. Other content changes
        # replace construction/code and are detected by the cache references.
        state.__dict__.pop("_tt_content_cache", None)
        try:
            result = hook(state)
        finally:
            state.__dict__.pop("_tt_content_cache", None)
        if result is not None:
            raise ValueError("refresh_initial_hook must mutate state in place and return None.")
        if state.id != original_id:
            raise ValueError("refresh_initial_hook must not replace state.id.")

    def _rank_prior(self, values: np.ndarray) -> np.ndarray:
        if values.size == 0:
            return np.array([], dtype=np.float64)
        n = len(values)
        ranks = np.argsort(np.argsort(-values))
        weights = (n - ranks).astype(np.float64)
        total = float(weights.sum())
        if total <= 0:
            return np.full(n, 1.0 / n, dtype=np.float64)
        return weights / total

    def _has_construction_locked(self, state: TTState) -> bool:
        construction = state.construction
        if construction is None:
            return False
        if hasattr(construction, "__len__"):
            return len(construction) > 0
        return True

    def _state_content_cache_locked(self, state: TTState) -> Dict[str, Any]:
        # Runtime-only: never add this to TTState's dataclass fields, whose
        # exact names are part of the resume snapshot contract. Holding the
        # references also preserves their aliases during staged deep copies.
        cache = getattr(state, "_tt_content_cache", None)
        if (
            cache is None
            or cache["construction"] is not state.construction
            or cache["code"] is not state.code
        ):
            cache = {"construction": state.construction, "code": state.code}
            state._tt_content_cache = cache
        return cache

    def _state_key_locked(self, state: TTState) -> Optional[tuple[str, str]]:
        cache = self._state_content_cache_locked(state)
        if "key" not in cache:
            cache["key"] = self._compute_state_key_locked(state)
        return cache["key"]

    def _compute_state_key_locked(self, state: TTState) -> Optional[tuple[str, str]]:
        if self._has_construction_locked(state):
            construction = state.construction
            if isinstance(construction, (list, tuple, np.ndarray)):
                values = [
                    value.item() if isinstance(value, (np.integer, np.floating, np.bool_)) else value
                    for value in construction
                ]
                if all(
                    isinstance(value, (int, float))
                    and (isinstance(value, int) or math.isfinite(value))
                    for value in values
                ):
                    # Upstream uses tuple(construction): equal finite numbers
                    # (1/1.0/True and signed zero) share a key. Canonicalize only
                    # their key representation, preserving exact integer values
                    # and the original construction/code stored in the state.
                    construction = [
                        int(value) if isinstance(value, int) or value.is_integer() else value
                        for value in values
                    ]
            try:
                return ("construction", json.dumps(construction, sort_keys=True, default=str))
            except (TypeError, ValueError):
                return ("construction", repr(construction))
        if state.code:
            return ("code", state.code)
        return None

    def _state_key_audit_locked(self, state: TTState) -> tuple[Optional[str], Optional[str]]:
        cache = self._state_content_cache_locked(state)
        if "key_audit" not in cache:
            key = self._state_key_locked(state)
            cache["key_audit"] = (None, None) if key is None else (key[0], self._hash_text(str(key[1])))
        return cache["key_audit"]

    def _state_content_hashes_locked(self, state: TTState) -> tuple[Optional[str], Optional[str]]:
        cache = self._state_content_cache_locked(state)
        if "hashes" not in cache:
            # Raw content hashes intentionally differ from the canonical key
            # digest: [1] and [1.0] deduplicate but retain distinct evidence.
            cache["hashes"] = (self._hash_text(state.construction), self._hash_text(state.code))
        return cache["hashes"]

    def _hash_text(self, value: Any) -> Optional[str]:
        if value is None:
            return None
        if not isinstance(value, str):
            try:
                value = json.dumps(value, sort_keys=True, default=str)
            except (TypeError, ValueError):
                value = repr(value)
        digest = hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()
        return f"sha256:{digest}"

    def _construction_length_limits_locked(self, state: TTState) -> Optional[tuple[int, int]]:
        problem_type = str((state.metadata or {}).get("problem_type", "") or "")
        return TT_UPSTREAM_CONSTRUCTION_LENGTH_LIMITS.get(problem_type)

    def _max_construction_len_locked(self, state: TTState) -> Optional[int]:
        problem_type = str((state.metadata or {}).get("problem_type", "") or "")
        return TT_UPSTREAM_MAX_CONSTRUCTION_LEN.get(problem_type)

    def _passes_construction_filters_locked(self, state: TTState) -> bool:
        construction = state.construction
        if not self._has_construction_locked(state) or not hasattr(construction, "__len__"):
            return True

        limits = self._construction_length_limits_locked(state)
        if limits is not None:
            lo, hi = limits
            if not (lo <= len(construction) <= hi):
                return False

        max_len = self._max_construction_len_locked(state)
        if max_len is not None and len(construction) > max_len:
            return False

        return True

    def _clean_lineage_path(self, path: Any) -> List[str]:
        if not isinstance(path, list):
            return []
        cleaned: List[str] = []
        seen: set[str] = set()
        for item in path:
            if item is None:
                continue
            sid = str(item)
            if not sid or sid in seen:
                continue
            cleaned.append(sid)
            seen.add(sid)
        return cleaned

    def _retained_lineage_path_root_to_self_locked(
        self,
        state_id: str,
        state_map: Dict[str, TTState],
    ) -> tuple[List[str], bool]:
        if state_id not in state_map:
            return [state_id], False
        path: List[str] = []
        cur: Optional[str] = state_id
        visited: set[str] = set()
        complete = True
        cycle_detected = False
        while cur and cur not in visited:
            visited.add(cur)
            path.append(cur)
            state = state_map.get(cur)
            if state is None:
                complete = False
                cur = None
                break
            parent = state.parent_state_id
            if not parent:
                cur = None
                break
            if parent not in state_map:
                complete = False
                cur = None
                break
            cur = parent
        if cur and cur in visited:
            cycle_detected = True
        if cycle_detected:
            complete = False
        path.reverse()
        return path or [state_id], complete

    def _ensure_state_historical_lineage_locked(
        self,
        state: TTState,
        state_map: Optional[Dict[str, TTState]] = None,
    ) -> None:
        existing = self._clean_lineage_path(getattr(state, "historical_lineage_path_ids_root_to_self", []))
        source = str(getattr(state, "lineage_path_source", "") or "")
        if existing and existing[-1] == state.id and source:
            state.historical_lineage_path_ids_root_to_self = existing
            state.lineage_path_source = source
            return
        if state.parent_state_id is None:
            state.historical_lineage_path_ids_root_to_self = [state.id]
            state.lineage_path_source = LINEAGE_SOURCE_HISTORICAL
            return
        if state_map is None:
            state_map = {s.id: s for s in self._states}
        retained_path, complete = self._retained_lineage_path_root_to_self_locked(state.id, state_map)
        state.historical_lineage_path_ids_root_to_self = retained_path
        state.lineage_path_source = LINEAGE_SOURCE_HISTORICAL if complete else LINEAGE_SOURCE_PARENT_DROPPED

    def _normalize_historical_lineage_locked(self) -> None:
        state_map = {state.id: state for state in self._states}
        for state in self._states:
            self._ensure_state_historical_lineage_locked(
                state,
                state_map,
            )

    def _parent_snapshot_from_context_locked(
        self,
        parent_state_id: str,
        context: Optional[Mapping[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        if not isinstance(context, Mapping):
            return None
        path = self._clean_lineage_path(
            context.get("parent_historical_lineage_path_ids_root_to_self")
            or context.get("historical_lineage_path_ids_root_to_self")
            or context.get("lineage_path_ids_root_to_self")
        )
        if not path or path[-1] != parent_state_id:
            return None
        return {
            "parent_state_id": parent_state_id,
            "parent_historical_lineage_path_ids_root_to_self": path,
            "parent_lineage_path_source": str(
                context.get("parent_lineage_path_source")
                or context.get("lineage_path_source")
                or LINEAGE_SOURCE_PARENT_DROPPED
            ),
            "parent_value": context.get("parent_value", context.get("value")),
            "parent_raw_score": context.get("parent_raw_score", context.get("raw_score")),
            "parent_timestep": context.get("parent_timestep", context.get("timestep")),
            "parent_values": list(context.get("parent_values") or []),
        }

    def _parent_snapshot_for_state_locked(self, state: TTState) -> Dict[str, Any]:
        state_map = {s.id: s for s in self._states}
        self._ensure_state_historical_lineage_locked(state, state_map)
        return {
            "parent_state_id": state.id,
            "parent_historical_lineage_path_ids_root_to_self": list(
                state.historical_lineage_path_ids_root_to_self
            ),
            "parent_lineage_path_source": state.lineage_path_source or LINEAGE_SOURCE_PARENT_DROPPED,
            "parent_value": float(state.value),
            "parent_raw_score": state.raw_score,
            "parent_timestep": int(state.timestep),
            "parent_values": list(state.parent_values),
        }

    def parent_snapshot_for_state(self, state_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            for state in self._states:
                if state.id == state_id:
                    return self._parent_snapshot_for_state_locked(state)
        return None

    def parent_snapshot_for_state_instance(self, state: TTState) -> Dict[str, Any]:
        """Describe the exact prompt state, including a staged refresh copy."""

        with self._lock:
            return self._parent_snapshot_for_state_locked(state)

    def _resolve_parent_snapshot_locked(
        self,
        parent_state_id: str,
        *,
        parent_snapshot: Optional[Mapping[str, Any]] = None,
        audit_context: Optional[Mapping[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        snapshot = self._parent_snapshot_from_context_locked(parent_state_id, parent_snapshot)
        if snapshot is not None:
            return snapshot
        snapshot = self._parent_snapshot_from_context_locked(parent_state_id, audit_context)
        if snapshot is not None:
            return snapshot
        state_map = {s.id: s for s in self._states}
        parent = state_map.get(parent_state_id)
        if parent is None:
            return None
        self._ensure_state_historical_lineage_locked(parent, state_map)
        return self._parent_snapshot_for_state_locked(parent)

    def _apply_child_historical_lineage_locked(
        self,
        child_state: TTState,
        parent_state_id: str,
        *,
        parent_snapshot: Optional[Mapping[str, Any]] = None,
        audit_context: Optional[Mapping[str, Any]] = None,
    ) -> None:
        child_state.parent_state_id = parent_state_id
        snapshot = self._resolve_parent_snapshot_locked(
            parent_state_id,
            parent_snapshot=parent_snapshot,
            audit_context=audit_context,
        )
        if snapshot is None:
            child_state.historical_lineage_path_ids_root_to_self = [parent_state_id, child_state.id]
            child_state.lineage_path_source = LINEAGE_SOURCE_PARENT_DROPPED
            return
        parent_path = self._clean_lineage_path(snapshot.get("parent_historical_lineage_path_ids_root_to_self"))
        if not parent_path or parent_path[-1] != parent_state_id:
            child_state.historical_lineage_path_ids_root_to_self = [parent_state_id, child_state.id]
            child_state.lineage_path_source = LINEAGE_SOURCE_PARENT_DROPPED
            return
        child_state.historical_lineage_path_ids_root_to_self = list(parent_path) + [child_state.id]
        parent_source = str(snapshot.get("parent_lineage_path_source") or LINEAGE_SOURCE_PARENT_DROPPED)
        child_state.lineage_path_source = (
            LINEAGE_SOURCE_HISTORICAL if parent_source == LINEAGE_SOURCE_HISTORICAL else parent_source
        )

    def _lineage_path_root_to_self_locked(self, state_id: str, state_map: Dict[str, TTState]) -> List[str]:
        if state_id not in state_map:
            return [state_id]
        state = state_map[state_id]
        self._ensure_state_historical_lineage_locked(state, state_map)
        path = self._clean_lineage_path(state.historical_lineage_path_ids_root_to_self)
        return path if path and path[-1] == state_id else [state_id]

    def _audit_state_fields_locked(
        self,
        state: TTState,
        state_map: Dict[str, TTState],
        *,
        prefix: str = "",
        buffer_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        key_type, key_hash = self._state_key_audit_locked(state)
        construction_hash, code_hash = self._state_content_hashes_locked(state)
        path = self._lineage_path_root_to_self_locked(state.id, state_map)
        retained_path, retained_complete = self._retained_lineage_path_root_to_self_locked(state.id, state_map)
        retained_truncated = retained_path != path or not retained_complete
        out: Dict[str, Any] = {
            f"{prefix}state_id": state.id,
            f"{prefix}program_id": state.program_id,
            f"{prefix}parent_state_id": state.parent_state_id,
            f"{prefix}root_state_id": path[0] if path else state.id,
            f"{prefix}depth": max(0, len(path) - 1),
            f"{prefix}historical_depth": max(0, len(path) - 1),
            f"{prefix}lineage_path_ids_root_to_self": path,
            f"{prefix}retained_depth": max(0, len(retained_path) - 1),
            f"{prefix}retained_lineage_path_ids_root_to_self": retained_path,
            f"{prefix}lineage_path_source": state.lineage_path_source,
            f"{prefix}lineage_truncated_by_retention": bool(retained_truncated),
            f"{prefix}value": float(state.value),
            f"{prefix}raw_score": state.raw_score,
            f"{prefix}construction_hash": construction_hash,
            f"{prefix}construction_length": (
                len(state.construction) if hasattr(state.construction, "__len__") else None
            ),
            f"{prefix}code_hash": code_hash,
            f"{prefix}dedup_key_type": key_type,
            f"{prefix}dedup_key_hash": key_hash,
        }
        if buffer_index is not None:
            out[f"{prefix}buffer_index_before_selection"] = buffer_index
        metadata = state.metadata if isinstance(state.metadata, dict) else {}
        parent_selection_id = metadata.get("parent_selection_id") or metadata.get("audit_parent_selection_id")
        selection_batch_id = metadata.get("selection_batch_id") or metadata.get("audit_selection_batch_id")
        child_attempt_id = metadata.get("child_attempt_id") or metadata.get("audit_child_attempt_id")
        if prefix == "subject_":
            out["subject_parent_selection_id"] = parent_selection_id
            out["subject_selection_batch_id"] = selection_batch_id
            out["subject_child_attempt_id"] = child_attempt_id
        elif parent_selection_id or selection_batch_id or child_attempt_id:
            out[f"{prefix}origin_parent_selection_id"] = parent_selection_id
            out[f"{prefix}origin_selection_batch_id"] = selection_batch_id
            out[f"{prefix}origin_child_attempt_id"] = child_attempt_id
        return out

    def _score_candidate_details_locked(self, blocked_state_ids: Optional[set[str]] = None) -> List[Dict[str, Any]]:
        if not self._states:
            return []

        blocked: set[str] = set()
        if blocked_state_ids:
            blocked = {str(x) for x in blocked_state_ids}

        values = np.array([float(s.value) for s in self._states], dtype=np.float64)
        initial_ids = self._initial_state_ids_locked()
        non_initial_mask = np.array([state.id not in initial_ids for state in self._states], dtype=bool)
        puct_scale_scope = "non_initial_if_available" if non_initial_mask.any() else "all_states"
        scale_values = values[non_initial_mask] if non_initial_mask.any() else values
        value_span = float(max(scale_values.max() - scale_values.min(), 1e-6))
        self._last_scale = value_span
        priors = self._rank_prior(values)
        sqrt_t = math.sqrt(1.0 + self._T)

        scored: List[Dict[str, Any]] = []
        for i, state in enumerate(self._states):
            if state.id in blocked:
                continue
            n = self._n.get(state.id, 0)
            q = self._m.get(state.id, float(state.value)) if n > 0 else float(state.value)
            m_present = state.id in self._m
            bonus = self.cfg.puct_c * value_span * float(priors[i]) * sqrt_t / (1.0 + n)
            score = q + bonus
            key_type, key_hash = self._state_key_audit_locked(state)
            construction_hash, code_hash = self._state_content_hashes_locked(state)
            scored.append(
                {
                    "score": float(score),
                    "value": float(state.value),
                    "state": state,
                    "buffer_index_before_selection": i,
                    "n": int(n),
                    "q": float(q),
                    "p": float(priors[i]),
                    "bonus": float(bonus),
                    "m_present": m_present,
                    "m": float(self._m[state.id]) if m_present else None,
                    "T": int(self._T),
                    "puct_scale_scope": puct_scale_scope,
                    "puct_scale_value": float(value_span),
                    "rank_raw_score": state.raw_score,
                    "rank_construction_hash": construction_hash,
                    "rank_code_hash": code_hash,
                    "rank_dedup_key_type": key_type,
                    "rank_dedup_key_hash": key_hash,
                }
            )

        scored.sort(key=lambda x: (x["score"], x["value"]), reverse=True)
        for rank, entry in enumerate(scored, start=1):
            entry["raw_puct_rank"] = rank
        return scored

    def _score_candidates_locked(self, blocked_state_ids: Optional[set[str]] = None) -> List[tuple[float, float, TTState]]:
        return [
            (entry["score"], entry["value"], entry["state"])
            for entry in self._score_candidate_details_locked(blocked_state_ids=blocked_state_ids)
        ]


    def _ftba_history_records_for_selection_locked(
        self,
        *,
        current_rollout_id: Optional[int],
    ) -> List[Dict[str, Any]]:
        records: List[Dict[str, Any]] = []
        for record in self._ftba_bundle_records:
            rollout_id = record.get("rollout_id")
            if current_rollout_id is not None:
                if not isinstance(rollout_id, int) or rollout_id >= int(current_rollout_id):
                    continue
            records.append(record)
        return records

    def _ftba_current_frontier_locked(self, current_rollout_id: Optional[int]) -> Optional[float]:
        values = [
            float(record["Y_bundle_max"])
            for record in self._ftba_history_records_for_selection_locked(current_rollout_id=current_rollout_id)
            if isinstance(record.get("Y_bundle_max"), (int, float)) and math.isfinite(float(record["Y_bundle_max"]))
        ]
        return max(values) if values else None


    def _ftba_record_child_outcome_locked(
        self,
        audit_context: Optional[Dict[str, Any]],
        *,
        sampler_reward: Optional[float],
        child_state_id: Optional[str],
        evaluation_completed: bool,
        infra_error_phase: Optional[str] = None,
        error_type: Optional[str] = None,
    ) -> None:
        if not isinstance(audit_context, dict):
            return
        child_attempt_id = audit_context.get("child_attempt_id")
        parent_selection_id = audit_context.get("parent_selection_id")
        if not isinstance(child_attempt_id, str) or not child_attempt_id:
            return
        if child_attempt_id in self._ftba_child_outcome_by_id:
            return
        if not isinstance(parent_selection_id, str) or not parent_selection_id:
            return
        parent_state_id = audit_context.get("parent_state_id")
        parent_path: List[str] = []
        if isinstance(parent_state_id, str) and parent_state_id:
            snapshot = self._resolve_parent_snapshot_locked(parent_state_id, audit_context=audit_context)
            if snapshot is not None:
                parent_path = self._clean_lineage_path(
                    snapshot.get("parent_historical_lineage_path_ids_root_to_self")
                )
            if not parent_path:
                state_map = {state.id: state for state in self._states}
                parent_path = self._lineage_path_root_to_self_locked(str(parent_state_id), state_map)
        reward_value: Optional[float] = None
        if isinstance(sampler_reward, (int, float)) and math.isfinite(float(sampler_reward)):
            reward_value = float(sampler_reward)
        infra_dominated = bool(infra_error_phase) or not bool(evaluation_completed)
        outcome = {
            "child_attempt_id": child_attempt_id,
            "parent_selection_id": parent_selection_id,
            "selection_batch_id": audit_context.get("selection_batch_id"),
            "rollout_id": audit_context.get("rollout_id"),
            "parent_state_id": parent_state_id,
            "child_state_id": child_state_id,
            "sampler_reward": reward_value,
            "sampler_reward_is_finite": reward_value is not None,
            "evaluation_completed": bool(evaluation_completed),
            "infra_error_phase": infra_error_phase,
            "error_type": error_type,
            "infra_dominated": infra_dominated,
            "expected_rollouts_per_parent": int(audit_context.get("expected_rollouts_per_parent") or 1),
            "pre_rollout_frontier_at_record_time": audit_context.get("ftba_threshold_value_current"),
            "lineage_path_ids_root_to_self": parent_path,
            "coverage_keys_by_depth": {
                str(depth): f"d{depth}:{parent_path[depth]}" if len(parent_path) > depth else None
                for depth in HISTORY_KEY_DEPTHS
            },
        }
        self._ftba_child_outcome_by_id[child_attempt_id] = outcome
        bucket = self._ftba_bundle_children.setdefault(parent_selection_id, [])
        bucket.append(outcome)
        expected = max(1, int(outcome["expected_rollouts_per_parent"]))
        if len(bucket) >= expected and parent_selection_id not in self._ftba_finalized_parent_selection_ids:
            self._ftba_finalize_bundle_locked(parent_selection_id, bucket[:expected])

    def _ftba_finalize_bundle_locked(self, parent_selection_id: str, children: List[Dict[str, Any]]) -> None:
        self._ftba_finalized_parent_selection_ids.add(parent_selection_id)
        canonical_dft = self.cfg.parent_selector == "dft"
        infra_children = [child for child in children if child.get("infra_dominated")]
        completed_children = [
            child for child in children
            if child.get("evaluation_completed") is True and not child.get("infra_dominated")
        ]
        # A finalized canonical bundle still consumed its nominal r_target slots.
        # Keep its observed results when only some slots failed in infrastructure;
        # missing outcomes neither invent rewards nor lower the DFT exponent.
        reward_children = completed_children if canonical_dft else children
        finite_rewards = [
            float(child["sampler_reward"])
            for child in reward_children
            if child.get("sampler_reward_is_finite") is True
            and isinstance(child.get("sampler_reward"), (int, float))
        ]
        all_invalid_non_infra = bool(children) and not finite_rewards and not infra_children
        infra_excluded = not completed_children if canonical_dft else bool(infra_children)
        threshold = children[0].get("pre_rollout_frontier_at_record_time") if children else None
        y_bundle_max = max(finite_rewards) if finite_rewards else None
        include = not infra_excluded
        crossed = (
            bool(include)
            and y_bundle_max is not None
            and isinstance(threshold, (int, float))
            and math.isfinite(float(threshold))
            and float(y_bundle_max) > float(threshold)
        )
        record = {
            "parent_selection_id": parent_selection_id,
            "selection_batch_id": children[0].get("selection_batch_id") if children else None,
            "parent_state_id": children[0].get("parent_state_id") if children else None,
            "rollout_id": children[0].get("rollout_id") if children else None,
            "pre_rollout_frontier_at_record_time": threshold,
            "Y_bundle_max": y_bundle_max,
            "observed_child_attempt_count": len(children),
            "expected_rollouts_per_parent": children[0].get("expected_rollouts_per_parent") if children else None,
            "finite_reward_count": len(finite_rewards),
            "all_invalid_non_infra": all_invalid_non_infra,
            "infra_excluded": infra_excluded,
            "include_in_qhat_evidence": include,
            "crossed_record_frontier": crossed,
            "lineage_path_ids_root_to_self": children[0].get("lineage_path_ids_root_to_self") if children else [],
            "coverage_keys_by_depth": children[0].get("coverage_keys_by_depth") if children else {},
            "child_attempt_ids": [child.get("child_attempt_id") for child in children],
            # In-memory distributional FTBA evidence. This is not copied to the
            # manifest or selector trace; offline reconstruction still uses
            # rollout_child_table.jsonl.
            "finite_child_rewards": finite_rewards,
        }
        if canonical_dft:
            record.update({
                "history_observation_policy": DFT_HISTORY_OBSERVATION_POLICY,
                "completed_child_count": len(completed_children),
                "infra_child_count": len(infra_children),
                "partial_observed_bundle": bool(completed_children and infra_children),
            })
        self._ftba_bundle_records.append(record)


    def _select_canonical_dft_locked(
        self,
        *,
        num_states: int,
        audit_context: Optional[Dict[str, Any]],
    ) -> tuple[
        List[Dict[str, Any]],
        List[Dict[str, Any]],
        Dict[str, Any],
        List[Dict[str, Any]],
    ]:
        if not isinstance(audit_context, dict):
            raise RuntimeError("canonical DFT requires rollout execution context")
        rollout_id = audit_context.get("rollout_id")
        r_target = self.cfg.dft_r_target
        sampling_count = audit_context.get("expected_rollouts_per_parent")
        if not isinstance(rollout_id, int) or rollout_id < 0:
            raise RuntimeError("canonical DFT execution context requires a non-negative rollout_id")
        if type(r_target) is not int or r_target <= 0:
            raise RuntimeError("canonical DFT requires configured r_target > 0")
        if not isinstance(sampling_count, int) or sampling_count <= 0:
            raise RuntimeError(
                "canonical DFT execution context requires expected_rollouts_per_parent > 0"
            )
        if sampling_count != r_target:
            raise RuntimeError(
                "canonical DFT sampling count must equal the independently configured r_target: "
                f"sampling={sampling_count}, r_target={r_target}"
            )

        frontier_prior_c = float(self.cfg.dft_frontier_prior_c)
        candidate_pool_policy = CANDIDATE_POOL_POLICY_FULL_SOURCE
        allocation_type = str(self.cfg.allocation_type)
        lambda_resolution = None
        if (
            allocation_type in COVERAGE_ALLOCATION_TYPES
            and self._allocation_lambda_policy is not None
        ):
            assert self.cfg.total_rollouts is not None
            lambda_resolution = resolve_lambda(
                self.selection_policy,
                LambdaContext(rollout_id, self.training_horizon),
            )
            effective_lambda = lambda_resolution.value
            lambda_profile: Any = (
                "policy",
                json.dumps(
                    self._allocation_lambda_policy.semantic_object(),
                    ensure_ascii=True,
                    allow_nan=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ),
                self.cfg.total_rollouts,
            )
        elif allocation_type in RANKED_ALLOCATION_TYPES:
            effective_lambda = None
            lambda_profile = None
        else:
            raise RuntimeError(
                f"unsupported canonical DFT allocation type: {allocation_type!r}"
            )
        profile = (
            int(r_target),
            int(num_states),
            frontier_prior_c,
            candidate_pool_policy,
            allocation_type,
            lambda_profile,
            DFT_HISTORY_OBSERVATION_POLICY,
        )
        if self.cfg.lineage_weighting != "inverse_depth":
            profile += (self.cfg.lineage_weighting,)
        # Earlier full-source snapshots included an inactive Top-M multiplier.
        old = self._canonical_dft_profile
        if old is not None and len(old) == len(profile) + 1 and old[4] == "full_source":
            if old[:3] + old[4:] == profile:
                self._canonical_dft_profile = profile
        if self._canonical_dft_profile is None:
            self._canonical_dft_profile = profile
        elif self._canonical_dft_profile != profile:
            raise RuntimeError(
                "canonical DFT immutable profile changed within one sampler run: "
                f"initial={self._canonical_dft_profile}, current={profile}"
            )

        state_map = {state.id: state for state in self._states}
        initial_state_ids = tuple(state.id for state in self._initial_states)
        if PROBLEM_ROOT_ID in state_map:
            raise RuntimeError("reserved problem root id collides with a real state")
        snapshots: List[CandidateSnapshot] = []
        state_by_id: Dict[str, TTState] = {}
        for archive_index, state in enumerate(self._states):
            path = self._lineage_path_root_to_self_locked(state.id, state_map)
            ranking_depth = len(path) - 1
            snapshots.append(
                CandidateSnapshot(
                    state_id=state.id,
                    archive_index=archive_index,
                    state_value=(
                        float(state.value)
                        if isinstance(state.value, (int, float))
                        else None
                    ),
                    ranking_depth=ranking_depth,
                    lineage_path_ids_root_to_self=tuple(path),
                )
            )
            state_by_id[state.id] = state

        history: List[BundleEvidence] = []
        for record in self._ftba_bundle_records:
            record_rollout = record.get("rollout_id")
            parent_state_id = record.get("parent_state_id")
            expected = record.get("expected_rollouts_per_parent")
            if not isinstance(record_rollout, int):
                raise RuntimeError("canonical DFT bundle ledger contains a non-integer rollout_id")
            if not isinstance(parent_state_id, str) or not parent_state_id:
                raise RuntimeError("canonical DFT bundle ledger contains a missing parent_state_id")
            if not isinstance(expected, int) or expected <= 0:
                raise RuntimeError("canonical DFT bundle ledger contains an invalid expected rollout count")
            raw_finite_rewards = record.get("finite_child_rewards") or []
            if not isinstance(raw_finite_rewards, (list, tuple)) or any(
                not isinstance(value, (int, float)) or not math.isfinite(float(value))
                for value in raw_finite_rewards
            ):
                raise RuntimeError(
                    "canonical DFT bundle ledger contains invalid finite_child_rewards"
                )
            finite_rewards = tuple(float(value) for value in raw_finite_rewards)
            history.append(
                BundleEvidence(
                    parent_state_id=parent_state_id,
                    rollout_id=record_rollout,
                    expected_rollouts_per_parent=expected,
                    finite_child_rewards=finite_rewards,
                    infra_excluded=bool(record.get("infra_excluded")),
                )
            )

        result = select_dft_parents(
            DFTSelectionRequest(
                candidates=tuple(snapshots),
                history=tuple(history),
                current_rollout_id=rollout_id,
                r_target=r_target,
                k=num_states,
                frontier_prior_c=frontier_prior_c,
                allocation_type=allocation_type,
                lc_lambda=effective_lambda,
                initial_state_ids=initial_state_ids,
                lineage_weighting=self.cfg.lineage_weighting,
            )
        )
        if result.diagnostics.utility_underflow_count and not self._canonical_dft_underflow_warned:
            logger.warning(
                "Canonical DFT utility underflow detected; selection continues and the "
                "execution attestation records the diagnostic."
            )
            self._canonical_dft_underflow_warned = True

        entries: List[Dict[str, Any]] = []
        for row in result.ranked_candidates:
            state = state_by_id[row.state_id]
            key_type, key_hash = self._state_key_audit_locked(state)
            construction_hash, code_hash = self._state_content_hashes_locked(state)
            entries.append(
                {
                    "state": state,
                    "buffer_index_before_selection": row.archive_index,
                    "archive_index": row.archive_index,
                    "ranking_depth": row.ranking_depth,
                    "value_is_finite": row.value_is_finite,
                    "finite_value": row.finite_value,
                    "value_sort_key": row.value_sort_key,
                    "dft_parent_prior": row.parent_prior,
                    "dft_parent_prior_source": row.parent_prior_source,
                    "dft_parent_prior_fallback_used": row.parent_prior_fallback_used,
                    "q_dft": row.q_dft,
                    "dft_quality_branch": row.quality_branch,
                    "dft_frontier_prior_reason": row.frontier_prior_reason,
                    "dft_exact_evidence_count": row.exact_evidence_count,
                    "dft_exact_tail_mean": row.exact_tail_mean,
                    "dft_source_rank": row.source_rank,
                    "dft_candidate_pool_rank": row.pool_rank,
                    "in_dft_candidate_pool": row.in_candidate_pool,
                    "selected_slot": row.selected_slot,
                    "dft_q_tie_group_size": row.q_tie_group_size,
                    "allocation_feature_path": list(row.allocation_feature_path),
                    "allocation_phi": [
                        {"feature_id": feature_id, "weight": weight}
                        for feature_id, weight in row.allocation_phi
                    ],
                    "selected_marginal": row.selected_marginal,
                    "selected_allocation_score": row.selected_allocation_score,
                    "selected_slot_rank": row.selected_slot_rank,
                    "rank_raw_score": state.raw_score,
                    "rank_construction_hash": construction_hash,
                    "rank_code_hash": code_hash,
                    "rank_dedup_key_type": key_type,
                    "rank_dedup_key_hash": key_hash,
                }
            )

        selected_ids = set(result.selected_state_ids)
        picked_entries = [entry for entry in entries if entry["state"].id in selected_ids]
        picked_entries.sort(key=lambda entry: int(entry["selected_slot"]))
        if len(picked_entries) != num_states and allocation_type != "ranked_greedy_hard_lineage":
            raise RuntimeError(
                f"canonical DFT selected {len(picked_entries)} parents, expected {num_states}"
            )

        snapshot_schema_version = (
            CANONICAL_DFT_EXECUTION_SNAPSHOT_V2
            if allocation_type == "max"
            else CANONICAL_DFT_EXECUTION_SNAPSHOT_V1
        )
        compact_attestation = {
            "snapshot_schema_version": snapshot_schema_version,
            "allocation_type": allocation_type,
            **(
                {
                    "selector_schema_version": MAX_SELECTOR_SCHEMA_VERSION,
                    "selector_method_name": "Max",
                    "dft_selected_slot_policy": "max_greedy",
                }
                if allocation_type == "max"
                else {}
            ),
            "effective_lambda": (
                effective_lambda
                if allocation_type in COVERAGE_ALLOCATION_TYPES
                else None
            ),
            "lambda_policy": (
                self.selection_policy.semantic_object()
                if lambda_resolution is not None
                else None
            ),
            "lambda_total_rollouts": (
                self.training_horizon if lambda_resolution is not None else None
            ),
            "lambda_progress": (
                lambda_resolution.progress if lambda_resolution is not None else None
            ),
            "problem_root_id": (
                PROBLEM_ROOT_ID
                if allocation_type in COVERAGE_ALLOCATION_TYPES
                else None
            ),
            "topology_policy": (
                PROBLEM_ROOT_TOPOLOGY_POLICY
                if allocation_type in COVERAGE_ALLOCATION_TYPES
                else None
            ),
            "formula_id": result.diagnostics.formula_id,
            "history_observation_policy": DFT_HISTORY_OBSERVATION_POLICY,
            "resolved_r_target": r_target,
            "resolved_k": num_states,
            "frontier_prior_c": frontier_prior_c,
            "history_cutoff_policy": result.diagnostics.history_cutoff_policy,
            "exact_match_key": result.diagnostics.exact_match_key,
            "history_bundle_count": result.diagnostics.history_bundle_count,
            "reference_child_reward_count": (
                result.diagnostics.reference_child_reward_count
            ),
            "reference_ready": result.diagnostics.reference_ready,
            "r_target_mismatch_bundle_count": (
                result.diagnostics.r_target_mismatch_bundle_count
            ),
            "infra_excluded_bundle_count": (
                result.diagnostics.infra_excluded_bundle_count
            ),
            "negative_no_finite_bundle_count": (
                result.diagnostics.negative_no_finite_bundle_count
            ),
            "utility_underflow_count": result.diagnostics.utility_underflow_count,
            "warning_codes": list(result.diagnostics.warning_codes),
            "nonfinite_candidate_count": sum(
                1 for entry in entries if not entry["value_is_finite"]
            ),
        }
        compact_allocation_steps = [
            {
                "slot": row.slot,
                "state_id": row.state_id,
                "marginal_gain": row.marginal,
                "allocation_score": row.allocation_score,
                "slot_rank": row.slot_rank,
                "selected": row.selected,
                **(
                    {
                        "covered_best_before": [
                            {
                                "feature_id": feature_id,
                                "covered_best": covered_best,
                            }
                            for feature_id, covered_best in row.covered_best_before
                        ],
                        "covered_best_after": [
                            {
                                "feature_id": feature_id,
                                "covered_best": covered_best,
                            }
                            for feature_id, covered_best in row.covered_best_after
                        ],
                    }
                    if allocation_type == "max"
                    else {}
                ),
            }
            for row in result.allocation_trace_rows
        ]
        return (
            entries,
            picked_entries,
            compact_attestation,
            compact_allocation_steps,
        )


    def _select_lc_puct_locked(
        self, *, num_states: int, execution_context: Mapping[str, Any],
    ) -> tuple[List[TTState], Dict[str, Any]]:
        rollout_id = execution_context.get("rollout_id")
        if type(rollout_id) is not int or rollout_id < 0:
            raise ValueError("LC-PUCT requires a non-negative global rollout_id")
        resolution = resolve_lambda(
            self.selection_policy,
            LambdaContext(rollout_id, self.training_horizon),
        )
        scored = self._score_candidate_details_locked()
        state_map = {state.id: state for state in self._states}
        if PROBLEM_ROOT_ID in state_map:
            raise RuntimeError("reserved problem root id collides with a real state")
        snapshots = []
        for entry in scored:
            state = entry["state"]
            path = self._lineage_path_root_to_self_locked(state.id, state_map)
            snapshots.append(CandidateSnapshot(
                state_id=state.id,
                archive_index=entry["buffer_index_before_selection"],
                state_value=entry["value"],
                ranking_depth=len(path) - 1,
                lineage_path_ids_root_to_self=tuple(path),
            ))
        allocation_candidates = build_allocation_candidates(
            puct_quality(snapshots, {entry["state"].id: entry["score"] for entry in scored},
                         self.cfg.puct_normalization),
            initial_state_ids=(state.id for state in self._initial_states),
            lineage_weighting=self.cfg.lineage_weighting,
        )
        selected_ids, trace = allocate_top_k(
            allocation_candidates, k=num_states, allocation_type="max",
            lc_lambda=resolution.value,
        )
        by_id = {entry["state"].id: entry for entry in scored}
        picked_entries = [by_id[state_id] for state_id in selected_ids]
        for entry in picked_entries:
            self._refresh_initial_state_locked(entry["state"])
        self._last_sampled_id = picked_entries[-1]["state"].id
        audit = self._build_canonical_puct_execution_snapshot_locked(
            scored, picked_entries, execution_context=execution_context,
            parent_selector="lc_puct", requested_parent_batch_size=num_states,
        )
        features = {item.quality.candidate.state_id: item for item in allocation_candidates}
        quality_counts = Counter(item.quality.quality_score for item in allocation_candidates)
        for row in audit["candidate_snapshots"]:
            item = features[row["state_id"]]
            row["puct_score"] = row["quality_score"]
            row["quality_score"] = item.quality.quality_score
            row["quality_tie_group_size"] = quality_counts[item.quality.quality_score]
            row["allocation_features"] = [
                {"feature_id": key, "weight": weight} for key, weight in item.phi
            ]
        audit["allocation_steps"] = [
            {
                "slot": row.slot, "state_id": row.state_id,
                "marginal_gain": row.marginal, "allocation_score": row.allocation_score,
                "slot_rank": row.slot_rank, "selected": row.selected,
                "covered_best_before": [
                    {"feature_id": key, "covered_best": value}
                    for key, value in row.covered_best_before
                ],
                "covered_best_after": [
                    {"feature_id": key, "covered_best": value}
                    for key, value in row.covered_best_after
                ],
            }
            for row in trace
        ]
        audit["strategy_attestation"].update({
            "quality_transform": PUCT_QUALITY_TRANSFORMS[self.cfg.puct_normalization],
            "effective_lambda": resolution.value,
            "lambda_policy": self.selection_policy.semantic_object(),
            "lambda_total_rollouts": self.training_horizon,
            "lambda_progress": resolution.progress,
            "problem_root_id": PROBLEM_ROOT_ID,
            "topology_policy": PROBLEM_ROOT_TOPOLOGY_POLICY,
        })
        return [entry["state"] for entry in picked_entries], audit

    def _build_canonical_puct_execution_snapshot_locked(
        self,
        scored: List[Dict[str, Any]],
        picked_entries: List[Dict[str, Any]],
        *,
        execution_context: Mapping[str, Any],
        parent_selector: str,
        requested_parent_batch_size: int,
    ) -> Dict[str, Any]:
        """Build a compact, method-owned attestation for baseline PUCT.

        Selection has already completed when this observer runs.  The method
        deliberately records every ranked candidate but only the actual
        winners as allocation steps; hard-lineage feasibility is verified from
        the immutable historical-parent graph rather than an expanded blocked
        candidate trace.
        """

        if parent_selector not in {"puct_no_lineage", "puct_hard_lineage", "lc_puct"}:
            raise RuntimeError(
                f"canonical PUCT snapshot received unsupported selector {parent_selector!r}"
            )
        if not scored:
            raise RuntimeError("canonical PUCT snapshot requires ranked candidates")

        hard_lineage = parent_selector == "puct_hard_lineage"
        allocation_type = (
            "max" if parent_selector == "lc_puct"
            else "ranked_greedy_hard_lineage" if hard_lineage else "ranked_topk"
        )
        selector_schema_version = (
            LC_PUCT_SELECTOR_SCHEMA_VERSION if parent_selector == "lc_puct"
            else PUCT_HARD_LINEAGE_SELECTOR_SCHEMA_VERSION
            if hard_lineage
            else PUCT_NO_LINEAGE_SELECTOR_SCHEMA_VERSION
        )
        lineage_policy = (
            "historical_self_ancestor_descendant_exclusion_v1"
            if hard_lineage
            else "none"
        )
        first = scored[0]
        puct_t = int(first["T"])
        scale_scope = str(first["puct_scale_scope"])
        scale_value = float(first["puct_scale_value"])
        if any(
            int(entry["T"]) != puct_t
            or str(entry["puct_scale_scope"]) != scale_scope
            or float(entry["puct_scale_value"]) != scale_value
            for entry in scored
        ):
            raise RuntimeError("canonical PUCT candidate batch has inconsistent shared state")

        tie_group_sizes: Dict[tuple[float, float], int] = {}
        for entry in scored:
            key = (float(entry["score"]), float(entry["value"]))
            tie_group_sizes[key] = tie_group_sizes.get(key, 0) + 1

        candidate_snapshots: List[Dict[str, Any]] = []
        candidate_by_state_id: Dict[str, Dict[str, Any]] = {}
        state_map = {item.id: item for item in self._states}
        state_map.update(
            {entry["state"].id: entry["state"] for entry in picked_entries}
        )
        for entry in scored:
            state = entry["state"]
            historical_path = self._lineage_path_root_to_self_locked(
                state.id,
                state_map,
            )
            tie_key = (float(entry["score"]), float(entry["value"]))
            row = {
                "state_id": state.id,
                "archive_index": int(entry["buffer_index_before_selection"]),
                "state_value": float(entry["value"]),
                "ranking_depth": max(0, len(historical_path) - 1),
                "quality_score": float(entry["score"]),
                "quality_rank": int(entry["raw_puct_rank"]),
                "pool_rank": int(entry["raw_puct_rank"]),
                "quality_tie_group_size": int(tie_group_sizes[tie_key]),
                "prior_score": float(entry["p"]),
                "allocation_features": [],
                "puct_q": float(entry["q"]),
                "q_source": (
                    "parent_best_child"
                    if int(entry["n"]) > 0 and entry["m_present"]
                    else "state_value_fallback"
                ),
                "puct_bonus": float(entry["bonus"]),
                "puct_visit_count": int(entry["n"]),
                "puct_m": (
                    float(entry["m"]) if entry["m_present"] else None
                ),
            }
            candidate_snapshots.append(row)
            candidate_by_state_id[state.id] = row

        parent_selections: List[Dict[str, Any]] = []
        allocation_steps: List[Dict[str, Any]] = []
        for slot, entry in enumerate(picked_entries):
            state = entry["state"]
            rank_row = candidate_by_state_id[state.id]
            prompt_fields = self._audit_state_fields_locked(
                state,
                state_map,
                prefix="prompt_parent_",
            )
            parent_selection_id = (
                f"{execution_context['selection_batch_id']}:slot_{slot}"
            )
            parent_selections.append(
                {
                    "selection_batch_id": execution_context["selection_batch_id"],
                    "parent_selection_id": parent_selection_id,
                    "slot": slot,
                    "state_id": state.id,
                    "program_id": state.program_id,
                    "rank_state_value": rank_row["state_value"],
                    "rank_raw_score": entry["rank_raw_score"],
                    "rank_construction_hash": entry["rank_construction_hash"],
                    "rank_code_hash": entry["rank_code_hash"],
                    "prompt_parent_value": prompt_fields["prompt_parent_value"],
                    "prompt_parent_raw_score": prompt_fields[
                        "prompt_parent_raw_score"
                    ],
                    "prompt_parent_construction_hash": prompt_fields[
                        "prompt_parent_construction_hash"
                    ],
                    "prompt_parent_code_hash": prompt_fields[
                        "prompt_parent_code_hash"
                    ],
                    "initial_state_refresh_applied": (
                        entry["rank_construction_hash"]
                        != prompt_fields["prompt_parent_construction_hash"]
                        or entry["rank_raw_score"]
                        != prompt_fields["prompt_parent_raw_score"]
                        or rank_row["state_value"]
                        != prompt_fields["prompt_parent_value"]
                    ),
                    "prompt_snapshot_source": "post_refresh_selected_state",
                    "quality_semantics": CANONICAL_PUCT_FORMULA_ID,
                    "history_cutoff_rollout_id": int(
                        execution_context["rollout_id"]
                    )
                    - 1,
                    "selection_status": "unresolved_selection",
                    "selection_status_reason": None,
                }
            )
            allocation_steps.append(
                {
                    "slot": slot,
                    "state_id": state.id,
                    "marginal_gain": None,
                    "allocation_score": float(entry["score"]),
                    "slot_rank": 1,
                    "selected": True,
                }
            )

        strategy_attestation = {
            "snapshot_schema_version": CANONICAL_PUCT_EXECUTION_SNAPSHOT_V1,
            "allocation_type": allocation_type,
            "selector_schema_version": selector_schema_version,
            "selector_method_name": "LC-PUCT" if parent_selector == "lc_puct" else "PUCT",
            "parent_selector": parent_selector,
            "formula_id": CANONICAL_PUCT_FORMULA_ID,
            "resolved_k": int(requested_parent_batch_size),
            "actual_selected_parent_count": len(picked_entries),
            "candidate_source_count": len(scored),
            "candidate_pool_count": len(scored),
            "candidate_pool_policy": "full_source",
            "lineage_policy": lineage_policy,
            "selection_shortfall_reason": (
                None
                if len(picked_entries) >= requested_parent_batch_size
                else "lineage_exhausted"
                if hard_lineage
                and len(picked_entries)
                < min(requested_parent_batch_size, len(scored))
                else "candidate_pool_exhausted"
            ),
            "puct_c": float(self.cfg.puct_c),
            "puct_T": puct_t,
            "puct_scale_scope": scale_scope,
            "puct_scale_value": scale_value,
            "q_formula_id": (
                "canonical_puct.parent_best_child_else_state_value_v1"
            ),
            "prior_formula_id": (
                "canonical_puct.ordinal_value_rank_prior_attested_ties_v1"
            ),
            "scale_formula_id": (
                "canonical_puct.non_initial_value_span_floor_v1"
            ),
            "score_formula_id": "canonical_puct.q_plus_rank_prior_bonus_v1",
            "sort_formula_id": "canonical_puct.score_value_archive_order_v1",
            "value_span_floor": 1e-6,
            "history_cutoff_policy": "previous_rollouts_only",
        }
        return {
            "snapshot_schema_version": CANONICAL_PUCT_EXECUTION_SNAPSHOT_V1,
            "strategy_attestation": strategy_attestation,
            "candidate_snapshots": candidate_snapshots,
            "allocation_steps": allocation_steps,
            "parent_selections": parent_selections,
        }

    def _build_canonical_dft_execution_snapshot_locked(
        self,
        entries: List[Dict[str, Any]],
        picked_entries: List[Dict[str, Any]],
        *,
        execution_context: Dict[str, Any],
        strategy_attestation: Dict[str, Any],
        allocation_steps: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Build the compact runtime attestation without legacy audit aliases."""

        state_map = {state.id: state for state in self._states}
        state_map.update(
            {entry["state"].id: entry["state"] for entry in picked_entries}
        )
        candidate_snapshots: List[Dict[str, Any]] = []
        candidate_by_state_id: Dict[str, Dict[str, Any]] = {}
        for entry in entries:
            state = entry["state"]
            row = {
                "state_id": state.id,
                "archive_index": int(entry["archive_index"]),
                "ranking_depth": int(entry["ranking_depth"]),
                "state_value": entry["finite_value"],
                "raw_score": entry["rank_raw_score"],
                "value_is_finite": bool(entry["value_is_finite"]),
                "value_sort_key": entry["value_sort_key"],
                "quality_score": entry["q_dft"],
                "quality_rank": int(entry["dft_source_rank"]),
                "pool_rank": entry["dft_candidate_pool_rank"],
                "quality_tie_group_size": int(entry["dft_q_tie_group_size"]),
                "prior_score": entry["dft_parent_prior"],
                "prior_source": entry["dft_parent_prior_source"],
                "prior_fallback_used": bool(entry["dft_parent_prior_fallback_used"]),
                "quality_branch": entry["dft_quality_branch"],
                "frontier_prior_reason": entry["dft_frontier_prior_reason"],
                "exact_evidence_count": int(entry["dft_exact_evidence_count"]),
                "exact_tail_mean": entry["dft_exact_tail_mean"],
                "allocation_feature_path": list(entry["allocation_feature_path"]),
                "allocation_features": list(entry["allocation_phi"]),
                "construction_hash": entry["rank_construction_hash"],
                "code_hash": entry["rank_code_hash"],
                "dedup_key_type": entry["rank_dedup_key_type"],
                "dedup_key_hash": entry["rank_dedup_key_hash"],
            }
            candidate_snapshots.append(row)
            candidate_by_state_id[state.id] = row

        parent_selections: List[Dict[str, Any]] = []
        for slot, entry in enumerate(picked_entries):
            state = entry["state"]
            rank_row = candidate_by_state_id[state.id]
            prompt_fields = self._audit_state_fields_locked(
                state,
                state_map,
                prefix="prompt_parent_",
            )
            parent_selections.append(
                {
                    "selection_batch_id": execution_context["selection_batch_id"],
                    "parent_selection_id": (
                        f"{execution_context['selection_batch_id']}:slot_{slot}"
                    ),
                    "slot": slot,
                    "state_id": state.id,
                    "program_id": state.program_id,
                    "rank_state_value": rank_row["state_value"],
                    "rank_raw_score": rank_row["raw_score"],
                    "rank_construction_hash": rank_row["construction_hash"],
                    "rank_code_hash": rank_row["code_hash"],
                    "prompt_parent_value": prompt_fields["prompt_parent_value"],
                    "prompt_parent_raw_score": prompt_fields["prompt_parent_raw_score"],
                    "prompt_parent_construction_hash": prompt_fields[
                        "prompt_parent_construction_hash"
                    ],
                    "prompt_parent_code_hash": prompt_fields["prompt_parent_code_hash"],
                    "initial_state_refresh_applied": (
                        rank_row["construction_hash"]
                        != prompt_fields["prompt_parent_construction_hash"]
                        or rank_row["raw_score"]
                        != prompt_fields["prompt_parent_raw_score"]
                        or rank_row["state_value"]
                        != prompt_fields["prompt_parent_value"]
                    ),
                    "prompt_snapshot_source": "post_refresh_selected_state",
                    "quality_semantics": strategy_attestation["formula_id"],
                    "history_cutoff_rollout_id": int(
                        execution_context["rollout_id"]
                    )
                    - 1,
                    "selection_status": "unresolved_selection",
                    "selection_status_reason": None,
                }
            )
        snapshot_schema_version = str(strategy_attestation["snapshot_schema_version"])
        allocation_type = str(strategy_attestation["allocation_type"])
        expected_snapshot_schema = (
            CANONICAL_DFT_EXECUTION_SNAPSHOT_V2
            if allocation_type == "max"
            else CANONICAL_DFT_EXECUTION_SNAPSHOT_V1
            if allocation_type in {"ranked_topk", "ranked_greedy_hard_lineage"}
            else None
        )
        if snapshot_schema_version != expected_snapshot_schema:
            raise RuntimeError(
                "canonical DFT allocation/snapshot schema pairing is invalid: "
                f"allocation_type={allocation_type!r}, "
                f"snapshot_schema_version={snapshot_schema_version!r}"
            )
        return {
            "snapshot_schema_version": snapshot_schema_version,
            "strategy_attestation": dict(strategy_attestation),
            "candidate_snapshots": candidate_snapshots,
            "allocation_steps": list(allocation_steps),
            "parent_selections": parent_selections,
        }

    def _sample_batch_locked(
        self,
        num_states: int,
        lineage_blocking: bool = True,
        parent_selector: Optional[str] = None,
        audit_context: Optional[Dict[str, Any]] = None,
    ) -> tuple[List[TTState], Optional[Dict[str, Any]]]:
        if num_states <= 0:
            return [], None
        resolved_selector = self._resolve_parent_selector(lineage_blocking, parent_selector)
        if resolved_selector == "lc_puct":
            if not isinstance(audit_context, dict):
                raise ValueError("LC-PUCT requires rollout execution context")
            return self._select_lc_puct_locked(
                num_states=num_states, execution_context=audit_context,
            )
        if resolved_selector == "dft":
            (
                canonical_entries,
                picked_entries,
                canonical_metadata,
                allocation_trace_rows,
            ) = self._select_canonical_dft_locked(
                num_states=num_states,
                audit_context=audit_context,
            )
            for entry in picked_entries:
                self._refresh_initial_state_locked(entry["state"])
            self._last_sampled_id = picked_entries[-1]["state"].id
            audit = self._build_canonical_dft_execution_snapshot_locked(
                canonical_entries,
                picked_entries,
                execution_context=audit_context or {},
                strategy_attestation=canonical_metadata,
                allocation_steps=allocation_trace_rows,
            )
            return [entry["state"] for entry in picked_entries], audit
        if audit_context is not None:
            rollout_id = audit_context.get("rollout_id")
            current_rollout_id = int(rollout_id) if isinstance(rollout_id, int) else None
            audit_context = {
                **audit_context,
                "ftba_threshold_policy": "record_time_frontier",
                "ftba_quality_semantics": "historical_frontier_improvement_propensity",
                "ftba_threshold_value_current": self._ftba_current_frontier_locked(current_rollout_id),
                "current_frontier_value": self._ftba_current_frontier_locked(current_rollout_id),
                "history_cutoff_rollout_id": (current_rollout_id - 1) if current_rollout_id is not None else None,
            }
        scored = self._score_candidate_details_locked()
        if not scored:
            return [], None

        state_map = {s.id: s for s in self._states}
        picked_entries: List[Dict[str, Any]]

        if resolved_selector == "puct_no_lineage" or num_states == 1:
            picked_entries = scored[:num_states]
        else:
            paths = {
                entry["state"].id: tuple(self._lineage_path_root_to_self_locked(entry["state"].id, state_map))
                for entry in scored
            }
            picked_ids = ranked_greedy_hard_lineage([
                CandidateSnapshot(entry["state"].id, index, entry["state"].value,
                                  len(paths[entry["state"].id]) - 1, paths[entry["state"].id])
                for index, entry in enumerate(scored)
            ], k=num_states)
            picked_set = set(picked_ids)
            picked_entries = [entry for entry in scored if entry["state"].id in picked_set]
        for entry in picked_entries:
            self._refresh_initial_state_locked(entry["state"])
        if picked_entries:
            self._last_sampled_id = picked_entries[-1]["state"].id

        audit = None
        if audit_context is not None:
            audit = self._build_canonical_puct_execution_snapshot_locked(
                scored,
                picked_entries,
                execution_context=audit_context,
                parent_selector=resolved_selector,
                requested_parent_batch_size=num_states,
            )
        return [entry["state"] for entry in picked_entries], audit

    def sample(self, blocked_state_ids: Optional[set[str]] = None) -> Optional[TTState]:
        with self._lock:
            scored = self._score_candidates_locked(blocked_state_ids=blocked_state_ids)
            if not scored:
                return None
            picked = scored[0][2]
            self._refresh_initial_state_locked(picked)
            self._last_sampled_id = picked.id
            return picked

    def sample_batch(
        self,
        num_states: int,
        lineage_blocking: bool = True,
        parent_selector: Optional[str] = None,
    ) -> List[TTState]:
        with self._lock:
            picked, _audit = self._sample_batch_locked(
                num_states,
                lineage_blocking=lineage_blocking,
                parent_selector=parent_selector,
            )
            return picked

    def sample_batch_with_context(
        self,
        num_states: int,
        lineage_blocking: bool,
        execution_context: Dict[str, Any],
        parent_selector: Optional[str] = None,
    ) -> tuple[List[TTState], Dict[str, Any]]:
        with self._lock:
            picked, audit = self._sample_batch_locked(
                num_states,
                lineage_blocking=lineage_blocking,
                parent_selector=parent_selector,
                audit_context=execution_context,
            )
            return picked, audit or {
                "snapshot_schema_version": "empty_execution_snapshot_v1",
                "strategy_attestation": {},
                "candidate_snapshots": [],
                "allocation_steps": [],
                "parent_selections": [],
            }

    def sample_batch_with_context_staged(
        self,
        num_states: int,
        lineage_blocking: bool,
        execution_context: Dict[str, Any],
        parent_selector: Optional[str] = None,
    ) -> tuple[List[TTState], Dict[str, Any], StagedSamplerSelection]:
        """Preview selection while restoring every sampler-owned mutation.

        Returned state copies contain any initial-state refresh and are safe to
        use for prompts. ``commit_staged_selection`` is the only operation that
        publishes those refreshes and the selection cursor to the live sampler.
        """

        with self._lock:
            state_snapshots = [copy.deepcopy(state.__dict__) for state in self._states]
            archive_state_ids = tuple(state.id for state in self._states)
            last_sampled_id_before = self._last_sampled_id
            last_scale_before = self._last_scale
            canonical_profile_before = self._canonical_dft_profile
            underflow_before = self._canonical_dft_underflow_warned
            try:
                picked, audit = self._sample_batch_locked(
                    num_states,
                    lineage_blocking=lineage_blocking,
                    parent_selector=parent_selector,
                    audit_context=execution_context,
                )
                picked_copies = tuple(copy.deepcopy(state) for state in picked)
                transaction = StagedSamplerSelection(
                    sampler_identity=id(self),
                    archive_state_ids=archive_state_ids,
                    selected_states_after_refresh=picked_copies,
                    last_sampled_id_before=last_sampled_id_before,
                    last_sampled_id_after=self._last_sampled_id,
                    last_scale_before=last_scale_before,
                    last_scale_after=self._last_scale,
                    canonical_dft_profile_before=canonical_profile_before,
                    canonical_dft_profile_after=self._canonical_dft_profile,
                    canonical_dft_underflow_warned_before=underflow_before,
                    canonical_dft_underflow_warned_after=self._canonical_dft_underflow_warned,
                )
                audit_copy = copy.deepcopy(
                    audit
                    or {
                        "snapshot_schema_version": "empty_execution_snapshot_v1",
                        "strategy_attestation": {},
                        "candidate_snapshots": [],
                        "allocation_steps": [],
                        "parent_selections": [],
                    }
                )
            finally:
                for state, snapshot in zip(self._states, state_snapshots, strict=True):
                    state.__dict__.clear()
                    state.__dict__.update(snapshot)
                self._last_sampled_id = last_sampled_id_before
                self._last_scale = last_scale_before
                self._canonical_dft_profile = canonical_profile_before
                self._canonical_dft_underflow_warned = underflow_before
            return list(picked_copies), audit_copy, transaction

    def commit_staged_selection(self, transaction: StagedSamplerSelection) -> None:
        """Publish one previously previewed selection at the commit barrier."""

        with self._lock:
            if transaction.sampler_identity != id(self):
                raise RuntimeError("staged sampler selection belongs to another sampler")
            if transaction.consumed:
                raise RuntimeError("staged sampler selection was already consumed")
            if tuple(state.id for state in self._states) != transaction.archive_state_ids:
                raise RuntimeError("sampler archive changed before staged selection commit")
            if self._last_sampled_id != transaction.last_sampled_id_before:
                raise RuntimeError("sampler cursor changed before staged selection commit")
            if self._last_scale != transaction.last_scale_before:
                raise RuntimeError("sampler scale changed before staged selection commit")
            if self._canonical_dft_profile != transaction.canonical_dft_profile_before:
                raise RuntimeError("canonical DFT profile changed before staged selection commit")
            if (
                self._canonical_dft_underflow_warned
                != transaction.canonical_dft_underflow_warned_before
            ):
                raise RuntimeError("canonical DFT diagnostics changed before staged selection commit")

            state_by_id = {state.id: state for state in self._states}
            for staged_state in transaction.selected_states_after_refresh:
                live_state = state_by_id.get(staged_state.id)
                if live_state is None:
                    raise RuntimeError(
                        f"selected sampler state disappeared before commit: {staged_state.id}"
                    )
                live_state.__dict__.clear()
                live_state.__dict__.update(copy.deepcopy(staged_state.__dict__))
            self._last_sampled_id = transaction.last_sampled_id_after
            self._last_scale = transaction.last_scale_after
            self._canonical_dft_profile = transaction.canonical_dft_profile_after
            self._canonical_dft_underflow_warned = (
                transaction.canonical_dft_underflow_warned_after
            )
            transaction.consumed = True

    def discard_staged_selection(self, transaction: StagedSamplerSelection) -> None:
        """Consume a preview without publishing any sampler mutation."""

        if transaction.sampler_identity != id(self):
            raise RuntimeError("staged sampler selection belongs to another sampler")
        if transaction.consumed:
            return
        transaction.consumed = True

    def _increment_visit_counts_locked(
        self,
        parent_state_id: str,
        *,
        parent_snapshot: Optional[Mapping[str, Any]] = None,
        audit_context: Optional[Mapping[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        # Vendored TTT-discover exposes a batch update API, but its current
        # Environment.step path calls update_states([child], [parent]) per
        # trajectory. Keep visit accounting on the direct parent plus ancestors.
        state_map = {state.id: state for state in self._states}
        snapshot = self._resolve_parent_snapshot_locked(
            parent_state_id,
            parent_snapshot=parent_snapshot,
            audit_context=audit_context,
        )
        if snapshot is not None:
            ancestor_ids = self._clean_lineage_path(snapshot.get("parent_historical_lineage_path_ids_root_to_self"))
        else:
            ancestor_ids = self._lineage_path_root_to_self_locked(parent_state_id, state_map)
        if parent_state_id not in ancestor_ids:
            ancestor_ids.append(parent_state_id)
        changes: List[Dict[str, Any]] = []
        for ancestor_id in ancestor_ids:
            before = self._n.get(ancestor_id, 0)
            after = before + 1
            self._n[ancestor_id] = after
            changes.append({"state_id": ancestor_id, "n_before": before, "n_after": after})
        return changes

    def record_failed_rollout(
        self,
        parent_state_id: str,
        *,
        parent_snapshot: Optional[Mapping[str, Any]] = None,
    ) -> None:
        with self._lock:
            self._increment_visit_counts_locked(parent_state_id, parent_snapshot=parent_snapshot)
            self._T += 1

    def record_failed_rollout_with_context(
        self,
        parent_state_id: str,
        execution_context: Optional[Dict[str, Any]] = None,
        parent_snapshot: Optional[Mapping[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            t_before = self._T
            visit_changes = self._increment_visit_counts_locked(
                parent_state_id,
                parent_snapshot=parent_snapshot,
                audit_context=execution_context,
            )
            self._T += 1
            self._ftba_record_child_outcome_locked(
                execution_context,
                sampler_reward=execution_context.get("ftba_child_sampler_reward") if execution_context else None,
                child_state_id=execution_context.get("child_state_id") if execution_context else None,
                evaluation_completed=bool(execution_context.get("ftba_evaluation_completed")) if execution_context else False,
                infra_error_phase=execution_context.get("ftba_infra_error_phase") if execution_context else None,
                error_type=execution_context.get("ftba_error_type") if execution_context else None,
            )
            return [
                self._build_stats_event_locked(
                    parent_state_id=parent_state_id,
                    event_reason="failed_rollout_recorded",
                    event_stage="failed_rollout",
                    stats_update_source="record_failed_rollout",
                    stats_update_applies_before_buffer_filter=None,
                    t_before=t_before,
                    t_after=self._T,
                    visit_changes=visit_changes,
                    audit_context=execution_context,
                )
            ]

    def _build_stats_event_locked(
        self,
        *,
        parent_state_id: str,
        event_reason: str,
        event_stage: str,
        stats_update_source: Optional[str],
        stats_update_applies_before_buffer_filter: Optional[bool],
        t_before: int,
        t_after: int,
        visit_changes: List[Dict[str, Any]],
        audit_context: Optional[Dict[str, Any]],
        m_state_id: Optional[str] = None,
        m_before: Optional[float] = None,
        m_after: Optional[float] = None,
    ) -> Dict[str, Any]:
        event = {
            "event_category": "puct_stats_updated",
            "event_reason": event_reason,
            "event_stage": event_stage,
            "buffer_entry_phase": None,
            "topk_update_semantics": None,
            "stats_update_source": stats_update_source,
            "stats_update_applies_before_buffer_filter": stats_update_applies_before_buffer_filter,
            "subject_state_id": parent_state_id,
            "subject_program_id": None,
            "subject_parent_state_id": None,
            "subject_parent_selection_id": audit_context.get("parent_selection_id") if audit_context else None,
            "subject_child_attempt_id": audit_context.get("child_attempt_id") if audit_context else None,
            "puct_T_before": t_before,
            "puct_T_after": t_after,
            "affected_visit_state_ids": [item["state_id"] for item in visit_changes],
            "affected_visit_n_before_after": visit_changes,
            "affected_m_state_id": m_state_id,
            "m_before": m_before,
            "m_after": m_after,
        }
        if audit_context:
            event.update(audit_context)
        return event

    def _build_subject_event_locked(
        self,
        *,
        state: TTState,
        event_category: str,
        event_reason: str,
        event_stage: str,
        buffer_entry_phase: Optional[str],
        topk_update_semantics: Optional[str],
        audit_context: Optional[Dict[str, Any]],
        buffer_size_before: int,
        buffer_size_after: int,
        trigger_state_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        state_map = {s.id: s for s in self._states}
        if state.id not in state_map:
            state_map[state.id] = state
        fields = self._audit_state_fields_locked(state, state_map, prefix="subject_")
        event = {
            "event_category": event_category,
            "event_reason": event_reason,
            "event_stage": event_stage,
            "buffer_entry_phase": buffer_entry_phase,
            "topk_update_semantics": topk_update_semantics,
            "stats_update_source": None,
            "stats_update_applies_before_buffer_filter": None,
            "trigger_child_state_id": trigger_state_id,
            "subject_child_attempt_id": audit_context.get("child_attempt_id") if audit_context else None,
            "buffer_size_before": buffer_size_before,
            "buffer_size_after": buffer_size_after,
            "max_buffer_size": self.cfg.max_buffer_size,
        }
        event.update(fields)
        if audit_context:
            event.update(audit_context)
        return event

    def _apply_topk_children_locked(
        self,
        *,
        audit_context: Optional[Dict[str, Any]] = None,
        event_reason: str = "topk_per_parent_flush",
        buffer_entry_phase: str = "flush",
        topk_update_semantics: Optional[str] = None,
        event_stage: str = "flush",
        trigger_state_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        k = int(getattr(self.cfg, "topk_children", 0))
        if k <= 0:
            return []

        no_parent: List[TTState] = []
        by_parent: Dict[str, List[TTState]] = {}
        for state in self._states:
            if not state.parent_state_id:
                no_parent.append(state)
            else:
                by_parent.setdefault(state.parent_state_id, []).append(state)

        before_states = list(self._states)
        filtered = list(no_parent)
        for children in by_parent.values():
            children.sort(key=lambda x: float(x.value), reverse=True)
            filtered.extend(children[:k])
        self._states = filtered
        kept = {state.id for state in self._states}
        events: List[Dict[str, Any]] = []
        for state in before_states:
            if state.id not in kept:
                events.append(
                    self._build_subject_event_locked(
                        state=state,
                        event_category="dropped",
                        event_reason=event_reason,
                        event_stage=event_stage,
                        buffer_entry_phase=buffer_entry_phase,
                        topk_update_semantics=topk_update_semantics,
                        audit_context=audit_context,
                        buffer_size_before=len(before_states),
                        buffer_size_after=len(self._states),
                        trigger_state_id=trigger_state_id,
                    )
                )
        return events

    def _trim_global_buffer_locked(
        self,
        *,
        audit_context: Optional[Dict[str, Any]],
        trigger_state_id: Optional[str],
        event_stage: str,
    ) -> List[Dict[str, Any]]:
        if len(self._states) <= self.cfg.max_buffer_size:
            return []
        before_states = list(self._states)
        initial_ids = self._initial_state_ids_locked()
        initial_indices = {i for i, state in enumerate(before_states) if state.id in initial_ids}
        keep_indices = set(initial_indices)
        if len(keep_indices) < self.cfg.max_buffer_size:
            actual_values = [state.value if state.value is not None else float("-inf") for state in before_states]
            # Match upstream TTT-discover exactly: np.argsort(values)[::-1]
            # determines trim priority, while retained buffer order follows the
            # original index order below.
            by_actual = list(np.argsort(actual_values)[::-1])
            for index in by_actual:
                if len(keep_indices) >= self.cfg.max_buffer_size:
                    break
                keep_indices.add(int(index))
        keep_ids = {before_states[index].id for index in keep_indices}
        self._states = [state for state in before_states if state.id in keep_ids]
        self._initial_states = [state for state in self._states if state.id in initial_ids]
        events: List[Dict[str, Any]] = []
        for state in before_states:
            if state.id not in keep_ids:
                events.append(
                    self._build_subject_event_locked(
                        state=state,
                        event_category="trimmed",
                        event_reason="global_buffer_trim",
                        event_stage=event_stage,
                        buffer_entry_phase=event_stage if event_stage in {"flush", "load"} else "post_insert",
                        topk_update_semantics=None,
                        audit_context=audit_context,
                        buffer_size_before=len(before_states),
                        buffer_size_after=len(self._states),
                        trigger_state_id=trigger_state_id,
                    )
                )
        return events

    def _update_locked(
        self,
        child_state: TTState,
        parent_state_id: str,
        *,
        save: bool = True,
        audit_context: Optional[Dict[str, Any]] = None,
        parent_snapshot: Optional[Mapping[str, Any]] = None,
    ) -> tuple[str, List[Dict[str, Any]]]:
        events: List[Dict[str, Any]] = []
        t_before = self._T
        self._apply_child_historical_lineage_locked(
            child_state,
            parent_state_id,
            parent_snapshot=parent_snapshot,
            audit_context=audit_context,
        )
        visit_changes = self._increment_visit_counts_locked(
            parent_state_id,
            parent_snapshot=parent_snapshot,
            audit_context=audit_context,
        )
        m_before = self._m.get(parent_state_id)
        m_after = (
            float(child_state.value)
            if m_before is None
            else max(float(m_before), float(child_state.value))
        )
        self._m[parent_state_id] = m_after
        self._T += 1
        events.append(
            self._build_stats_event_locked(
                parent_state_id=parent_state_id,
                event_reason="valued_child_stats_update",
                event_stage="update",
                stats_update_source="update_states",
                stats_update_applies_before_buffer_filter=True,
                t_before=t_before,
                t_after=self._T,
                visit_changes=visit_changes,
                audit_context=audit_context,
                m_state_id=parent_state_id,
                m_before=None if m_before is None else float(m_before),
                m_after=float(m_after),
            )
        )

        if any(s.id == child_state.id for s in self._states):
            events.append(
                self._build_subject_event_locked(
                    state=child_state,
                    event_category="rejected",
                    event_reason="duplicate_reject",
                    event_stage="update",
                    buffer_entry_phase="pre_insert",
                    topk_update_semantics=None,
                    audit_context=audit_context,
                    buffer_size_before=len(self._states),
                    buffer_size_after=len(self._states),
                )
            )
            if save:
                self._save()
            return "not_added_duplicate", events
        if not self._passes_construction_filters_locked(child_state):
            events.append(
                self._build_subject_event_locked(
                    state=child_state,
                    event_category="rejected",
                    event_reason="task_filter_reject",
                    event_stage="update",
                    buffer_entry_phase="pre_insert",
                    topk_update_semantics=None,
                    audit_context=audit_context,
                    buffer_size_before=len(self._states),
                    buffer_size_after=len(self._states),
                )
            )
            if save:
                self._save()
            return "not_added_filter", events
        existing_keys = {self._state_key_locked(state) for state in self._states}
        existing_keys.discard(None)
        child_key = self._state_key_locked(child_state)
        if child_key is not None and child_key in existing_keys:
            events.append(
                self._build_subject_event_locked(
                    state=child_state,
                    event_category="rejected",
                    event_reason="duplicate_reject",
                    event_stage="update",
                    buffer_entry_phase="pre_insert",
                    topk_update_semantics=None,
                    audit_context=audit_context,
                    buffer_size_before=len(self._states),
                    buffer_size_after=len(self._states),
                )
            )
            if save:
                self._save()
            return "not_added_filter", events

        before_append = len(self._states)
        self._states.append(child_state)
        outcome = "added"
        events.append(
            self._build_subject_event_locked(
                state=child_state,
                event_category="inserted",
                event_reason="inserted",
                event_stage="update",
                buffer_entry_phase="post_insert",
                topk_update_semantics=None,
                audit_context=audit_context,
                buffer_size_before=before_append,
                buffer_size_after=len(self._states),
                trigger_state_id=child_state.id,
            )
        )
        if save:
            self._save()
        return outcome, events

    def update(
        self,
        child_state: TTState,
        parent_state_id: str,
        save: bool = True,
        *,
        parent_snapshot: Optional[Mapping[str, Any]] = None,
    ) -> str:
        with self._lock:
            outcome, _events = self._update_locked(
                child_state,
                parent_state_id,
                save=save,
                audit_context=None,
                parent_snapshot=parent_snapshot,
            )
            return outcome

    def update_with_context(
        self,
        child_state: TTState,
        parent_state_id: str,
        *,
        save: bool = True,
        execution_context: Optional[Dict[str, Any]] = None,
        parent_snapshot: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            outcome, events = self._update_locked(
                child_state,
                parent_state_id,
                save=save,
                audit_context=execution_context,
                parent_snapshot=parent_snapshot,
            )
            metadata = child_state.metadata if isinstance(child_state.metadata, dict) else {}
            self._ftba_record_child_outcome_locked(
                execution_context,
                sampler_reward=metadata.get("sampler_reward"),
                child_state_id=child_state.id,
                evaluation_completed=True,
                infra_error_phase=None,
                error_type=None,
            )
            return {"outcome": outcome, "events": events}

    def get_stats(self) -> Dict[str, float]:
        with self._lock:
            vals = np.array([s.value for s in self._states], dtype=np.float64) if self._states else np.array([])
            out = {
                "tt_sampler/buffer_size": float(len(self._states)),
                "tt_sampler/T": float(self._T),
                "tt_sampler/scale_last": float(self._last_scale),
                "tt_sampler/topk_children": float(getattr(self.cfg, "topk_children", 0)),
            }
            if vals.size > 0:
                out.update(
                    {
                        "tt_sampler/value_min": float(vals.min()),
                        "tt_sampler/value_max": float(vals.max()),
                        "tt_sampler/value_mean": float(vals.mean()),
                    }
                )
            return out
