"""Pure genealogy helpers for canonical shared-root TT diagnostics.

The historical lineage is source evidence.  The shared problem root is a
virtual structural prefix derived on demand; it is deliberately not persisted
as a second copy of each lineage.  Initial states remain ordinary, neutral
bootstrap nodes below that root and are never interpreted as semantic basins.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


PROBLEM_ROOT_ID = "__tt_problem_root__"

# These identities deliberately distinguish three historical/canonical uses of
# the word "cousin".  The old search-tree pair table treated every diverging
# same-root pair (including siblings) as a cousin.  The old structural
# concentration aggregate required at least two edges on *both* sides of the
# LCA.  The canonical relation is mutually exclusive with siblings but allows
# an asymmetric split.  They are all valid formulas; none is an alias for
# another.
CANONICAL_SHARED_ROOT_PAIR_FORMULA_ID = "canonical_shared_root_pair_geometry_v1"
CANONICAL_RELATION_COUSIN_FORMULA_ID = "canonical_shared_root_relation_cousin_v1"
LEGACY_FOREST_PAIR_FORMULA_ID = "legacy_forest_pair_geometry_v1"
LEGACY_PAIR_TABLE_COUSIN_FORMULA_ID = "legacy_search_tree_pair_bucket_cousin_v1"
LEGACY_STRICT_COUSIN_FORMULA_ID = (
    "legacy_structural_concentration_strict_cousin_v1"
)
CANONICAL_SHARED_ROOT_COMMON_LCA_FORMULA_ID = (
    "canonical_shared_root_common_lca_v1"
)
LEGACY_FOREST_COMMON_LCA_FORMULA_ID = "legacy_forest_common_lca_v1"


class GenealogyError(ValueError):
    """Lineage evidence is incomplete or structurally inconsistent."""


def _state_path(value: Any, *, field: str, allow_empty: bool = False) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise GenealogyError(f"{field} must be a list of state IDs")
    path = tuple(value)
    if not path and not allow_empty:
        raise GenealogyError(f"{field} must not be empty")
    if any(not isinstance(item, str) or not item for item in path):
        raise GenealogyError(f"{field} contains an invalid state ID")
    if len(path) != len(set(path)):
        raise GenealogyError(f"{field} contains a cycle")
    if PROBLEM_ROOT_ID in path:
        raise GenealogyError(f"{field} contains the reserved problem root")
    return path


@dataclass(frozen=True)
class LineageEvidence:
    state_id: str
    historical_path: tuple[str, ...]
    retained_path: tuple[str, ...]
    historical_depth: int
    retained_depth: int
    path_source: str
    retention_truncated: bool


def validate_lineage_evidence(
    *,
    state_id: Any,
    historical_path: Any,
    retained_path: Any,
    historical_depth: Any,
    retained_depth: Any,
    path_source: Any,
    retention_truncated: Any,
) -> LineageEvidence:
    """Validate the two independent lineage evidence fields for a candidate."""

    if not isinstance(state_id, str) or not state_id or state_id == PROBLEM_ROOT_ID:
        raise GenealogyError("candidate state ID is invalid or reserved")
    historical = _state_path(historical_path, field="historical_lineage_path")
    retained = _state_path(retained_path, field="retained_lineage_path")
    if historical[-1] != state_id or retained[-1] != state_id:
        raise GenealogyError("lineage evidence does not terminate at candidate")
    if type(historical_depth) is not int or historical_depth != len(historical) - 1:
        raise GenealogyError("historical depth does not match historical lineage")
    if type(retained_depth) is not int or retained_depth != len(retained) - 1:
        raise GenealogyError("retained depth does not match retained lineage")
    if not isinstance(path_source, str) or not path_source:
        raise GenealogyError("lineage path source must be non-empty")
    if not isinstance(retention_truncated, bool):
        raise GenealogyError("lineage retention-truncated marker must be boolean")
    if len(retained) > len(historical):
        raise GenealogyError("retained lineage is longer than historical lineage")
    if tuple(historical[-len(retained) :]) != retained:
        raise GenealogyError("retained lineage is not a suffix of historical lineage")
    expected_truncated = retained != historical
    if retention_truncated is not expected_truncated:
        raise GenealogyError("lineage retention-truncated marker is inconsistent")
    return LineageEvidence(
        state_id=state_id,
        historical_path=historical,
        retained_path=retained,
        historical_depth=historical_depth,
        retained_depth=retained_depth,
        path_source=path_source,
        retention_truncated=retention_truncated,
    )


def canonical_genealogy_path(historical_path: Sequence[str]) -> tuple[str, ...]:
    """Derive the shared-root genealogy without persisting duplicate evidence."""

    path = _state_path(historical_path, field="historical_lineage_path")
    return (PROBLEM_ROOT_ID, *path)


def allocation_feature_path(historical_path: Sequence[str]) -> tuple[str, ...]:
    """Return production shared-root generated-ancestor features (no seed/self)."""

    path = _state_path(historical_path, field="historical_lineage_path")
    return (PROBLEM_ROOT_ID, *path[1:-1])


def genealogy_pair(left_path: Sequence[str], right_path: Sequence[str]) -> dict[str, Any]:
    """Describe a pair structurally; no result is a coverage metric."""

    left = canonical_genealogy_path(left_path)
    right = canonical_genealogy_path(right_path)
    shared = 0
    for left_id, right_id in zip(left, right, strict=False):
        if left_id != right_id:
            break
        shared += 1
    lca = left[shared - 1]
    lca_depth = shared - 1
    distance = (len(left) - shared) + (len(right) - shared)
    left_state = left[-1]
    right_state = right[-1]
    if left_state == right_state:
        relation = "same"
    elif shared == len(left):
        relation = "left_ancestor"
    elif shared == len(right):
        relation = "right_ancestor"
    elif lca == PROBLEM_ROOT_ID:
        relation = "cross_virtual_root"
    elif left[-2] == right[-2]:
        relation = "siblings"
    else:
        relation = "cousins"
    return {
        "genealogy_relation": relation,
        "genealogy_lca_state_id": lca,
        "genealogy_lca_depth": lca_depth,
        "genealogy_distance": distance,
    }


def genealogy_pair_formula_projection(
    left_path: Sequence[str], right_path: Sequence[str]
) -> dict[str, Any]:
    """Project one historical pair through every maintained genealogy formula.

    The returned legacy geometry uses the original forest coordinate system:
    paths under different initial states have no LCA or distance.  Canonical
    geometry adds the neutral virtual problem root, so a same-root LCA depth is
    exactly one greater and a cross-root pair has a defined path through that
    virtual root.  The initial state IDs remain ordinary structural facts; no
    field here assigns them coverage or basin meaning.
    """

    left = _state_path(left_path, field="left_historical_lineage_path")
    right = _state_path(right_path, field="right_historical_lineage_path")
    canonical = genealogy_pair(left, right)

    shared = 0
    for left_id, right_id in zip(left, right, strict=False):
        if left_id != right_id:
            break
        shared += 1
    if shared:
        legacy_lca_state_id: str | None = left[shared - 1]
        legacy_lca_depth: int | None = shared - 1
        legacy_distance: int | None = (len(left) - shared) + (
            len(right) - shared
        )
    else:
        legacy_lca_state_id = None
        legacy_lca_depth = None
        legacy_distance = None

    left_branch_depth = len(left) - shared
    right_branch_depth = len(right) - shared
    legacy_pair_table_cousin = bool(
        shared
        and shared < len(left)
        and shared < len(right)
        and legacy_distance is not None
        and legacy_distance >= 2
    )
    legacy_strict_cousin = bool(
        shared
        and shared < len(left)
        and shared < len(right)
        and left_branch_depth >= 2
        and right_branch_depth >= 2
    )
    return {
        "canonical_pair_formula_id": CANONICAL_SHARED_ROOT_PAIR_FORMULA_ID,
        "canonical_genealogy_lca_state_id": canonical["genealogy_lca_state_id"],
        "canonical_genealogy_lca_depth": canonical["genealogy_lca_depth"],
        "canonical_genealogy_distance": canonical["genealogy_distance"],
        "canonical_genealogy_relation": canonical["genealogy_relation"],
        "legacy_forest_pair_formula_id": LEGACY_FOREST_PAIR_FORMULA_ID,
        "legacy_forest_lca_state_id": legacy_lca_state_id,
        "legacy_forest_lca_depth": legacy_lca_depth,
        "legacy_forest_distance": legacy_distance,
        "canonical_relation_cousin_formula_id": (
            CANONICAL_RELATION_COUSIN_FORMULA_ID
        ),
        "canonical_relation_cousin_pair": (
            canonical["genealogy_relation"] == "cousins"
        ),
        "legacy_pair_table_cousin_formula_id": (
            LEGACY_PAIR_TABLE_COUSIN_FORMULA_ID
        ),
        "legacy_pair_table_cousin_pair": legacy_pair_table_cousin,
        "legacy_strict_cousin_formula_id": LEGACY_STRICT_COUSIN_FORMULA_ID,
        "legacy_strict_cousin_pair": legacy_strict_cousin,
    }


def genealogy_common_lca_formula_projection(
    paths: Sequence[Sequence[str]],
) -> dict[str, Any]:
    """Return old-forest and canonical shared-root all-selected LCA values."""

    historical = tuple(
        _state_path(path, field=f"historical_lineage_paths[{index}]")
        for index, path in enumerate(paths)
    )
    if not historical:
        legacy_state_id = None
        legacy_depth = None
        canonical_state_id = None
        canonical_depth = None
    else:
        legacy_shared = min(len(path) for path in historical)
        for index in range(legacy_shared):
            if len({path[index] for path in historical}) != 1:
                legacy_shared = index
                break
        if legacy_shared:
            legacy_state_id = historical[0][legacy_shared - 1]
            legacy_depth = legacy_shared - 1
        else:
            legacy_state_id = None
            legacy_depth = None

        canonical_paths = tuple(canonical_genealogy_path(path) for path in historical)
        canonical_shared = min(len(path) for path in canonical_paths)
        for index in range(canonical_shared):
            if len({path[index] for path in canonical_paths}) != 1:
                canonical_shared = index
                break
        canonical_state_id = canonical_paths[0][canonical_shared - 1]
        canonical_depth = canonical_shared - 1

    return {
        "legacy_forest_common_lca_formula_id": (
            LEGACY_FOREST_COMMON_LCA_FORMULA_ID
        ),
        "legacy_forest_common_lca_state_id": legacy_state_id,
        "legacy_forest_common_lca_depth": legacy_depth,
        "canonical_common_lca_formula_id": (
            CANONICAL_SHARED_ROOT_COMMON_LCA_FORMULA_ID
        ),
        "canonical_common_lca_state_id": canonical_state_id,
        "canonical_common_lca_depth": canonical_depth,
    }


@dataclass(frozen=True)
class TreeSnapshot:
    nodes: tuple[dict[str, Any], ...]
    edges: tuple[dict[str, Any], ...]
    candidate_metrics: tuple[dict[str, Any], ...]
    rollout_metrics: dict[str, Any]


def build_tree_snapshot(candidates: Sequence[Mapping[str, Any]], *, evidenced_initial_ids: Sequence[str] = ()) -> TreeSnapshot:
    """Build a tree from the union of full historical paths.

    Ancestors no longer retained in the current archive remain explicit
    ``lineage_only_ancestor`` nodes.  Branching aggregates exclude the fixed
    virtual-root bootstrap fan-out, while the bootstrap edges remain available
    for faithful visualization.
    """

    if not candidates:
        raise GenealogyError("tree snapshot requires at least one candidate")
    evidence_by_id: dict[str, LineageEvidence] = {}
    endpoint_ids: set[str] = set()
    initial_ids: set[str] = set(evidenced_initial_ids)
    for row in candidates:
        evidence = validate_lineage_evidence(
            state_id=row.get("candidate_state_id"),
            historical_path=row.get("historical_lineage_path"),
            retained_path=row.get("retained_lineage_path"),
            historical_depth=row.get("historical_depth"),
            retained_depth=row.get("retained_depth"),
            path_source=row.get("lineage_path_source"),
            retention_truncated=row.get("lineage_truncated_by_retention"),
        )
        if evidence.state_id in evidence_by_id:
            raise GenealogyError(f"duplicate candidate state ID: {evidence.state_id}")
        evidence_by_id[evidence.state_id] = evidence
        endpoint_ids.add(evidence.state_id)
        if row.get("is_initial_state") is True:
            if evidence.historical_depth != 0:
                raise GenealogyError("initial candidate must have depth zero")
            initial_ids.add(evidence.state_id)
        elif not isinstance(row.get("is_initial_state"), bool):
            raise GenealogyError("is_initial_state must be boolean")
    roots = {evidence.historical_path[0] for evidence in evidence_by_id.values()}
    if roots != initial_ids or not initial_ids:
        raise GenealogyError("historical lineage roots do not equal initial candidates")

    parent_by_child: dict[str, str] = {}
    all_nodes = {PROBLEM_ROOT_ID}
    edge_pairs: set[tuple[str, str]] = set()
    for initial_id in initial_ids:
        edge_pairs.add((PROBLEM_ROOT_ID, initial_id))
        parent_by_child[initial_id] = PROBLEM_ROOT_ID
    for evidence in evidence_by_id.values():
        path = evidence.historical_path
        all_nodes.update(path)
        for parent, child in zip(path, path[1:], strict=False):
            previous = parent_by_child.get(child)
            if previous is not None and previous != parent:
                raise GenealogyError(f"lineage node {child!r} has multiple parents")
            parent_by_child[child] = parent
            edge_pairs.add((parent, child))

    children: dict[str, set[str]] = defaultdict(set)
    for parent, child in edge_pairs:
        children[parent].add(child)
    depths = {PROBLEM_ROOT_ID: 0}
    pending = [PROBLEM_ROOT_ID]
    while pending:
        parent = pending.pop()
        for child in sorted(children.get(parent, ())):
            proposed = depths[parent] + 1
            if child in depths and depths[child] != proposed:
                raise GenealogyError("genealogy depth is inconsistent")
            if child not in depths:
                depths[child] = proposed
                pending.append(child)
    if set(depths) != all_nodes:
        raise GenealogyError("genealogy contains nodes disconnected from problem root")

    nodes = tuple(
        {
            "state_id": state_id,
            "node_kind": (
                "virtual_problem_root"
                if state_id == PROBLEM_ROOT_ID
                else "archive_candidate"
                if state_id in endpoint_ids
                else "lineage_only_ancestor"
            ),
            "genealogy_depth": depths[state_id],
            "genealogy_child_count": len(children.get(state_id, ())),
            "genealogy_is_leaf": not children.get(state_id),
            "is_initial_state": state_id in initial_ids,
        }
        for state_id in sorted(all_nodes)
    )
    edges = tuple(
        {
            "parent_state_id": parent,
            "child_state_id": child,
            "edge_kind": (
                "virtual_root_bootstrap"
                if parent == PROBLEM_ROOT_ID
                else "historical_generation"
            ),
            "included_in_branching_metrics": parent != PROBLEM_ROOT_ID,
        }
        for parent, child in sorted(edge_pairs)
    )

    candidate_metrics: list[dict[str, Any]] = []
    for state_id, evidence in sorted(evidence_by_id.items()):
        archive_children = children.get(state_id, set()) & endpoint_ids
        candidate_metrics.append(
            {
                "candidate_state_id": state_id,
                "historical_depth": evidence.historical_depth,
                "retained_depth": evidence.retained_depth,
                "genealogy_child_count": len(children.get(state_id, ())),
                "archive_child_count": len(archive_children),
                "genealogy_is_leaf": not children.get(state_id),
                "archive_snapshot_is_leaf": not archive_children,
                "is_lineage_endpoint_candidate": True,
            }
        )

    nonbootstrap_parents = [
        state_id for state_id in all_nodes if state_id != PROBLEM_ROOT_ID and children.get(state_id)
    ]
    branch_counts = [len(children[state_id]) for state_id in nonbootstrap_parents]
    endpoint_depths = [item.historical_depth for item in evidence_by_id.values()]
    node_kinds = Counter(row["node_kind"] for row in nodes)
    archive_leaf_count = sum(row["archive_snapshot_is_leaf"] for row in candidate_metrics)
    genealogy_leaf_count = sum(row["genealogy_is_leaf"] for row in nodes)
    rollout_metrics = {
        "archive_candidate_count": len(endpoint_ids),
        "tree_node_count": len(all_nodes),
        "tree_edge_count": len(edge_pairs),
        "lineage_only_ancestor_count": node_kinds["lineage_only_ancestor"],
        "initial_state_count": len(initial_ids),
        "bootstrap_edge_count": len(initial_ids),
        "historical_generation_edge_count": len(edge_pairs) - len(initial_ids),
        "archive_snapshot_leaf_count": archive_leaf_count,
        "archive_snapshot_internal_count": len(endpoint_ids) - archive_leaf_count,
        "genealogy_leaf_count": genealogy_leaf_count,
        "genealogy_internal_count": len(all_nodes) - genealogy_leaf_count,
        "max_historical_depth": max(endpoint_depths),
        "mean_historical_depth": sum(endpoint_depths) / len(endpoint_depths),
        "branching_parent_count": len(branch_counts),
        "mean_branching_factor_excluding_bootstrap": (
            sum(branch_counts) / len(branch_counts) if branch_counts else 0.0
        ),
        "max_branching_factor_excluding_bootstrap": max(branch_counts, default=0),
    }
    if any(isinstance(value, float) and not math.isfinite(value) for value in rollout_metrics.values()):
        raise GenealogyError("tree metrics contain a non-finite value")
    return TreeSnapshot(
        nodes=nodes,
        edges=edges,
        candidate_metrics=tuple(candidate_metrics),
        rollout_metrics=rollout_metrics,
    )


def ranked_lineage_decisions(ranked_candidates, requested, *, hard_lineage):
    """Project a recorded ranking through the shared hard-lineage rule.

    Only candidates examined before the requested slots fill are classified.
    This describes selection structure and never predicts offspring rewards.
    """
    by_id = {str(row["candidate_state_id"]): row for row in ranked_candidates}
    selected = []
    decisions = []
    for candidate in ranked_candidates:
        if len(selected) >= requested:
            break
        state_id = str(candidate["candidate_state_id"])
        blocker = relation = None
        if hard_lineage:
            for chosen in selected:
                pair = genealogy_pair(candidate["historical_lineage_path"], by_id[chosen]["historical_lineage_path"])
                if pair["genealogy_relation"] in {"same", "left_ancestor", "right_ancestor"}:
                    blocker = chosen
                    relation = "descendant" if pair["genealogy_relation"] == "right_ancestor" else "ancestor"
                    break
        slot = len(selected) if blocker is None else None
        if blocker is None:
            selected.append(state_id)
        decisions.append({"candidate_state_id":state_id,"selection_rank":candidate["selection_rank"],
                          "decision":"selected" if blocker is None else "hard_lineage_blocked", "selected_slot":slot,
                          "blocking_selected_state_id":blocker,"lineage_relation":relation})
    return decisions
