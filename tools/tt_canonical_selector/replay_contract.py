"""Presentation-neutral contract for portable replay-source artifacts.

This module contains only filenames and schema identities.  It deliberately
does not import the replay packer or evaluator, so verification, inspection,
and presentation code can recognize a source artifact without importing
policy-replay business logic.
"""

from __future__ import annotations

from types import MappingProxyType


REPLAY_SOURCE_SCHEMA_VERSION = "canonical_replay_source_v3"
REPLAY_SOURCE_ARTIFACT_KIND = "canonical_replay_source"

RUN_REGISTRY_FILE = "run_registry.json"
SOURCE_BATCHES_FILE = "source_batches.jsonl"
SOURCE_CANDIDATES_FILE = "source_candidates.jsonl"
SOURCE_PARENT_SELECTIONS_FILE = "source_parent_selections.jsonl"
SOURCE_SELECTOR_TRACE_FILE = "source_selector_trace.jsonl"
SOURCE_TREE_ROLLOUT_METRICS_FILE = "source_tree_rollout_metrics.jsonl"
SOURCE_TREE_CANDIDATE_METRICS_FILE = "source_tree_candidate_metrics.jsonl"
SOURCE_GENEALOGY_PAIRS_FILE = "source_genealogy_pairs.jsonl"
SOURCE_CHILD_ATTEMPTS_FILE = "source_child_attempts.jsonl"
SOURCE_SAMPLER_EVENTS_FILE = "source_sampler_events.jsonl"
SOURCE_GENERATION_EDGES_FILE = "source_generation_edges.jsonl"
PARENT_BUNDLES_FILE = "parent_bundles.jsonl"
OUTCOME_TRAJECTORY_FILE = "outcome_trajectory.jsonl"
BREAKTHROUGH_EVENTS_FILE = "breakthrough_events.jsonl"
RETENTION_EVENTS_FILE = "retention_events.jsonl"
PUCT_DYNAMICS_FILE = "puct_dynamics.jsonl"
FRONTIER_CURVES_FILE = "frontier_curves.jsonl"
RUN_FINGERPRINT_FILE = "run_fingerprint.jsonl"
SUMMARY_FILE = "summary.json"

REPLAY_SOURCE_PAYLOAD_SCHEMAS = MappingProxyType(
    {
        RUN_REGISTRY_FILE: "canonical_replay_source_run_registry_v3",
        SOURCE_BATCHES_FILE: "canonical_replay_source_batches_v3",
        SOURCE_CANDIDATES_FILE: "canonical_replay_source_candidates_v3",
        SOURCE_PARENT_SELECTIONS_FILE: "canonical_replay_source_parent_selections_v3",
        SOURCE_SELECTOR_TRACE_FILE: "canonical_replay_source_selector_trace_v3",
        SOURCE_TREE_ROLLOUT_METRICS_FILE: "canonical_replay_source_tree_rollout_metrics_v3",
        SOURCE_TREE_CANDIDATE_METRICS_FILE: "canonical_replay_source_tree_candidate_metrics_v3",
        SOURCE_GENEALOGY_PAIRS_FILE: "canonical_replay_source_genealogy_pairs_v3",
        SOURCE_CHILD_ATTEMPTS_FILE: "canonical_replay_source_child_attempts_v3",
        SOURCE_SAMPLER_EVENTS_FILE: "canonical_replay_source_sampler_events_v3",
        SOURCE_GENERATION_EDGES_FILE: "canonical_replay_source_generation_edges_v3",
        PARENT_BUNDLES_FILE: "canonical_replay_source_parent_bundles_v3",
        OUTCOME_TRAJECTORY_FILE: "canonical_replay_source_outcome_trajectory_v3",
        BREAKTHROUGH_EVENTS_FILE: "canonical_replay_source_breakthrough_events_v3",
        RETENTION_EVENTS_FILE: "canonical_replay_source_retention_events_v3",
        PUCT_DYNAMICS_FILE: "canonical_replay_source_puct_dynamics_v3",
        FRONTIER_CURVES_FILE: "canonical_replay_source_frontier_curves_v3",
        RUN_FINGERPRINT_FILE: "canonical_replay_source_run_fingerprint_v3",
        SUMMARY_FILE: "canonical_replay_source_summary_v3",
    }
)

REPLAY_SOURCE_CORE_PAYLOAD_FILES = (
    RUN_REGISTRY_FILE,
    SOURCE_BATCHES_FILE,
    SOURCE_CANDIDATES_FILE,
    SOURCE_PARENT_SELECTIONS_FILE,
    SOURCE_SELECTOR_TRACE_FILE,
    SOURCE_TREE_ROLLOUT_METRICS_FILE,
    SOURCE_TREE_CANDIDATE_METRICS_FILE,
    SOURCE_GENEALOGY_PAIRS_FILE,
    FRONTIER_CURVES_FILE,
    RUN_FINGERPRINT_FILE,
    SUMMARY_FILE,
)
REPLAY_SOURCE_OPTIONAL_PAYLOAD_FILES = tuple(
    basename
    for basename in REPLAY_SOURCE_PAYLOAD_SCHEMAS
    if basename not in REPLAY_SOURCE_CORE_PAYLOAD_FILES
)
REPLAY_SOURCE_CORE_PAYLOAD_SCHEMAS = MappingProxyType(
    {
        basename: REPLAY_SOURCE_PAYLOAD_SCHEMAS[basename]
        for basename in REPLAY_SOURCE_CORE_PAYLOAD_FILES
    }
)


__all__ = [
    "BREAKTHROUGH_EVENTS_FILE",
    "FRONTIER_CURVES_FILE",
    "OUTCOME_TRAJECTORY_FILE",
    "PARENT_BUNDLES_FILE",
    "PUCT_DYNAMICS_FILE",
    "REPLAY_SOURCE_ARTIFACT_KIND",
    "REPLAY_SOURCE_CORE_PAYLOAD_FILES",
    "REPLAY_SOURCE_CORE_PAYLOAD_SCHEMAS",
    "REPLAY_SOURCE_OPTIONAL_PAYLOAD_FILES",
    "REPLAY_SOURCE_PAYLOAD_SCHEMAS",
    "REPLAY_SOURCE_SCHEMA_VERSION",
    "RETENTION_EVENTS_FILE",
    "RUN_FINGERPRINT_FILE",
    "RUN_REGISTRY_FILE",
    "SOURCE_BATCHES_FILE",
    "SOURCE_CANDIDATES_FILE",
    "SOURCE_CHILD_ATTEMPTS_FILE",
    "SOURCE_GENERATION_EDGES_FILE",
    "SOURCE_GENEALOGY_PAIRS_FILE",
    "SOURCE_PARENT_SELECTIONS_FILE",
    "SOURCE_SAMPLER_EVENTS_FILE",
    "SOURCE_SELECTOR_TRACE_FILE",
    "SOURCE_TREE_CANDIDATE_METRICS_FILE",
    "SOURCE_TREE_ROLLOUT_METRICS_FILE",
    "SUMMARY_FILE",
]
