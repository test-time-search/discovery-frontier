"""Performance and admitted-node frontiers from a verified V2 tree projection.

Performance includes every valid proposal. The structural trajectory keeps one
historically admitted representative: ties never replace it, and a strict new
best chooses the earliest evidenced insertion among that round's tied winners.
"""
from __future__ import annotations

from collections import defaultdict
import math

VERSION = "v2_frontier_events_v2"


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def valid_child(child):
    return (child.get("evaluation_completed") is True
            and not child.get("infra_excluded", False)
            and child.get("correctness") is True and finite(child.get("raw_score")))


def _ordinal(value):
    return value if type(value) is int and value >= 0 else None


def _generation_order(edges):
    """Index admission and its order without using collection or identifier order."""
    admitted, order = set(), {}
    for edge in edges:
        if edge.get("kind") != "generation" or not edge.get("child_attempt_id"):
            continue
        child_id = edge["child_attempt_id"]
        admitted.add(child_id)
        positions = set()
        for ref in edge.get("evidence_refs", []):
            if ref.get("table") != "runtime_events":
                continue
            index = _ordinal(ref.get("event_index"))
            rollout = _ordinal(ref.get("rollout_id", edge.get("rollout_id")))
            if index is not None and rollout is not None:
                positions.add((rollout, index))
        # Conflicting references cannot establish an insertion order.
        if len(positions) == 1:
            position = positions.pop()
            if child_id in order and order[child_id] != position:
                order[child_id] = None
            else:
                order[child_id] = position
    return admitted, order


def _known_path(state_id, nodes):
    node = nodes.get(state_id, {})
    path = node.get("historical_lineage_path")
    evidenced = (node.get("state_evidenced") is True or node.get("inserted") is True
                 or node.get("role") in {"bootstrap", "initial", "initial_state"})
    return path if evidenced and path and path[-1] == state_id else None


def _representative(child_ids, initial_ids, children, nodes, generation_order):
    choices = [(sid, None) for sid in initial_ids]
    choices.extend((children[cid].get("child_state_id"), cid) for cid in child_ids)
    if not choices:
        return {"state_id": None, "child_id": None, "status": "lineage_missing",
                "ordering_evidence": None}
    evidence = "unique_best"
    if len(choices) > 1:
        ordinals = []
        for sid, _ in choices:
            node = nodes.get(sid, {})
            fact = node.get("state_fact") or {}
            # Legacy combined rows can expose an archive position under the
            # same field name. Only the immutable contract attests admission.
            contract = node.get("state_contract_version", fact.get("state_contract_version"))
            ordinal = _ordinal(node.get("insertion_ordinal")) if contract == "immutable_v2" else None
            if ordinal is None and contract == "immutable_v2":
                ordinal = _ordinal(fact.get("insertion_ordinal"))
            ordinals.append(ordinal)
        positions = ordinals if all(value is not None for value in ordinals) else None
        evidence = "state_insertion_ordinal"
        if positions is None or positions.count(min(positions)) != 1:
            positions = [generation_order.get(cid) for _, cid in choices]
            evidence = "generation_runtime_event"
        if any(value is None for value in positions) or positions.count(min(positions)) != 1:
            return {"state_id": None, "child_id": None, "status": "ordering_missing",
                    "ordering_evidence": None}
        choices = [choices[positions.index(min(positions))]]
    sid, cid = choices[0]
    return {"state_id": sid, "child_id": cid,
            "status": "available" if _known_path(sid, nodes) else "lineage_missing",
            "ordering_evidence": evidence}


def _representative_fields(representative):
    return {"representative_state_id": representative["state_id"],
            "representative_child_id": representative["child_id"],
            "representative_status": representative["status"],
            "representative_ordering_evidence": representative["ordering_evidence"]}


def _ids(representative):
    return ([representative["state_id"]] if representative["state_id"] is not None else [],
            [representative["child_id"]] if representative["child_id"] is not None else [])


def _tied_locations(child_ids, initial_ids, children, nodes):
    ids = set(initial_ids)
    parents = set()
    for cid in child_ids:
        child = children[cid]
        if child.get("child_state_id") in nodes:
            ids.add(child["child_state_id"])
        if child.get("parent_state_id") is not None:
            parents.add(child["parent_state_id"])
    return sorted(ids), sorted(parents)


def _transition(previous, current, nodes):
    if previous["status"] != "available" or current["status"] != "available":
        reason = ("ordering_missing" if "ordering_missing" in {previous["status"], current["status"]}
                  else "lineage_missing")
        return "unavailable", reason
    old, new = previous["state_id"], current["state_id"]
    relation = ("continuation" if old in _known_path(new, nodes) or new in _known_path(old, nodes)
                else "branch_switch")
    return relation, None


def derive_frontier_events(run):
    """Keep raw-performance observations independent of the admitted best path.

Historical admission is established by the child or its generation edge, not
by final buffer membership. Thus later pruning cannot erase a best path, while
duplicate/filter rejects cannot become path representatives. Missing insertion
order or lineage remains explicit evidence unavailability, never a new path
category or an arbitrary tie-breaking rule.
"""
    direction = run.get("task", {}).get("direction")
    if direction not in {"minimize", "maximize"}:
        raise ValueError("frontier analysis requires an attested raw-score direction")
    optimize = min if direction == "minimize" else max
    nodes = {node["state_id"]: node for node in run.get("nodes", [])}
    inserted_children, generation_order = _generation_order(run.get("edges", []))
    children, by_round = {}, defaultdict(list)
    for child in run.get("offspring", []):
        cid = child["child_attempt_id"]
        if cid in children:
            raise ValueError("duplicate child attempt in frontier analysis")
        children[cid] = child
        by_round[child["rollout_id"]].append(child)
    events, performance_events, rows = [], [], []
    counters = {"strict_improvement_count": 0, "branch_switch_count": 0,
                "branch_transition_known_count": 0, "branch_transition_unavailable_count": 0,
                "performance_strict_improvement_count": 0}
    baseline = run.get("initial_baseline") or {}
    # An incomplete initial population cannot establish its optimum.
    best = (baseline.get("value") if baseline.get("status") == "available"
            and not baseline.get("missing_state_ids") and finite(baseline.get("value")) else None)
    admitted_best = best
    initial_ids = list(baseline.get("state_ids", [])) if best is not None else []
    incumbent_children = []
    representative = {"state_id": None, "child_id": None, "status": "unavailable",
                      "ordering_evidence": None}
    if best is not None:
        representative = _representative([], initial_ids, children, nodes, generation_order)
        ids, cids = _ids(representative)
        events.append({"rollout_id": -1, "kind": "baseline", "value": best, "gain": None,
                       "state_ids": ids, "child_ids": cids, "parent_ids": [],
                       "tied_state_ids": sorted(initial_ids), "tied_child_ids": [],
                       "locations_complete": representative["status"] == "available",
                       "transition": "not_applicable", "transition_reason": None,
                       "previous_state_ids": [], "previous_child_ids": [],
                       **_representative_fields(representative)})
        performance_events.append({"rollout_id": -1, "kind": "baseline", "value": best,
                                   "gain": None, "state_ids": sorted(initial_ids), "child_ids": []})
    for source_row in sorted(run.get("rollouts", []), key=lambda item: item["rollout_id"]):
        rid = source_row["rollout_id"]
        valid = [child for child in by_round[rid] if valid_child(child)]
        raw_best = optimize(child["raw_score"] for child in valid) if valid else None
        raw_winners = sorted(child["child_attempt_id"] for child in valid if child["raw_score"] == raw_best)
        performance_improvement = best is not None and raw_best is not None and optimize(best, raw_best) != best
        gain = abs(raw_best - best) if performance_improvement else None
        if performance_improvement or (best is None and raw_best is not None):
            counters["performance_strict_improvement_count"] += int(performance_improvement)
            ids, _ = _tied_locations(raw_winners, [], children, nodes)
            performance_events.append({"rollout_id": rid,
                                       "kind": "improvement" if performance_improvement else "first_observed",
                                       "value": raw_best, "gain": gain, "state_ids": ids,
                                       "child_ids": raw_winners})
            best = raw_best

        admitted = [child for child in valid if child.get("inserted") is True
                    or child["child_attempt_id"] in inserted_children]
        admitted_raw_best = optimize(child["raw_score"] for child in admitted) if admitted else None
        winners = sorted(child["child_attempt_id"] for child in admitted
                         if child["raw_score"] == admitted_raw_best)
        improvement = (admitted_best is not None and admitted_raw_best is not None
                       and optimize(admitted_best, admitted_raw_best) != admitted_best)
        first = admitted_best is None and admitted_raw_best is not None
        admitted_gain = abs(admitted_raw_best - admitted_best) if improvement else None
        transition, transition_reason = None, None
        if improvement or first:
            previous = representative
            representative = _representative(winners, [], children, nodes, generation_order)
            transition, transition_reason = (_transition(previous, representative, nodes) if improvement
                                              else ("not_applicable", None))
            if improvement:
                counters["strict_improvement_count"] += 1
                counters["branch_transition_known_count"] += int(transition in {"continuation", "branch_switch"})
                counters["branch_switch_count"] += int(transition == "branch_switch")
                counters["branch_transition_unavailable_count"] += int(transition == "unavailable")
            ids, cids = _ids(representative)
            old_ids, old_cids = _ids(previous)
            tied_ids, _ = _tied_locations(winners, [], children, nodes)
            events.append({"rollout_id": rid, "kind": "improvement" if improvement else "first_observed",
                           "value": admitted_raw_best, "gain": admitted_gain,
                           "state_ids": ids, "child_ids": cids,
                           "parent_ids": ([children[cids[0]]["parent_state_id"]]
                                          if cids and children[cids[0]].get("parent_state_id") is not None else []),
                           "tied_state_ids": tied_ids, "tied_child_ids": winners,
                           "locations_complete": representative["status"] == "available",
                           "transition": transition, "transition_reason": transition_reason,
                           "previous_state_ids": old_ids, "previous_child_ids": old_cids,
                           "previous_locations_complete": previous["status"] == "available",
                           "previous_representative_status": previous["status"],
                           **_representative_fields(representative)})
            incumbent_children, initial_ids = winners, []
            admitted_best = admitted_raw_best
        elif admitted_raw_best is not None and admitted_raw_best == admitted_best:
            incumbent_children = sorted(set(incumbent_children).union(winners))
        ids, parents = _tied_locations(incumbent_children, initial_ids, children, nodes)
        rows.append({"rollout_id": rid, "best_so_far": best, "raw_best": raw_best,
                     "frontier_gain": gain, "performance_strict_improvement": performance_improvement,
                     "admitted_best_so_far": admitted_best, "admitted_raw_best": admitted_raw_best,
                     "admitted_frontier_gain": admitted_gain, "strict_improvement": improvement,
                     "best_state_ids": ids, "best_child_ids": list(incumbent_children),
                     "best_parent_ids": parents, "locations_complete": representative["status"] == "available",
                     "transition": transition, "transition_reason": transition_reason,
                     **_representative_fields(representative), **counters})
    return {"schema_version": VERSION, "events": events, "performance_events": performance_events,
            "rollouts": rows, "summary": {**counters, "final_best_raw": best,
                        "final_admitted_best_raw": admitted_best,
                        "branch_switch_rate": counters["branch_switch_count"] / counters["branch_transition_known_count"]
                        if counters["branch_transition_known_count"] else None}}
