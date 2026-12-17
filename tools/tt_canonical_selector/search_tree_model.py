"""Compact V2 facts shared by the interactive and publication tree views.

Only selected-parent pairs are materialized. No alternative selection rewards
or full candidate-pair analysis is inferred by this projection.
"""
from __future__ import annotations

import math
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from typing import Any, Iterable, Mapping

from .common import CanonicalSelectorError
from .history_observations import _bundle_reward_observations, _history_observation_policy
from .evidence import validate_run_state_evidence, validate_run_subject_foreign_keys
from .genealogy import PROBLEM_ROOT_ID, GenealogyError, build_tree_snapshot, genealogy_pair, ranked_lineage_decisions

SCHEMA_VERSION = "search_tree_view_v1"
TOOL_VERSION = "1"


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def payload(extensions, name):
    result = {}
    for extension in extensions or ():
        if extension.get("extension_type") == name:
            result.update(extension.get("payload", {}))
    return result


def method_identity(manifest):
    """The adapter has validated these IDs against the strategy components."""
    component = manifest.get("allocation_component_id", "").split("@")[0]
    if manifest.get("parent_selector") == "lc_puct" and component == "canonical_dft.shared_root_max":
        return "LC-PUCT"
    methods = {
        "canonical_dft.shared_root_max": "LC-DFT",
        "canonical_dft.hard_lineage_greedy": "DFT (hard lineage)",
        "canonical_dft.topk": "DFT",
        "canonical_dft.ranked_topk": "DFT",
        "canonical_dft.quality_topk": "DFT",
        "canonical_puct.hard_lineage_greedy": "puct_hard_lineage",
        "canonical_puct.no_lineage_topk": "puct_no_lineage",
    }
    if component in methods:
        return methods[component]
    # Older DFT V2 uses this exact validated allocator identity.
    if component == "canonical_dft.independent_topk":
        return "DFT"
    raise CanonicalSelectorError(f"unsupported V2 strategy component: {component!r}")


def selected_relations(rows):
    pairs = []
    unknown = 0
    for left, right in combinations(rows, 2):
        try:
            pair = genealogy_pair(left.get("historical_lineage_path"), right.get("historical_lineage_path"))
        except GenealogyError:
            unknown += 1
            continue
        pairs.append({"left_state_id": left["candidate_state_id"],
                      "right_state_id": right["candidate_state_id"], **pair})
    count = len(pairs)
    return {
        "known_pair_count": count, "unknown_pair_count": unknown,
        "denominator": "selected parent pairs with both historical paths known",
        "mean_distance": sum(p["genealogy_distance"] for p in pairs) / count if count else None,
        "sibling_fraction": sum(p["genealogy_relation"] == "siblings" for p in pairs) / count if count else None,
        "ancestor_fraction": sum(p["genealogy_relation"] in {"left_ancestor", "right_ancestor"} for p in pairs) / count if count else None,
        "records": pairs,
    }


def tree_metrics(nodes, ids):
    """Reuse canonical genealogy statistics, with explicit missing evidence."""
    ids = set(ids)
    rows = []
    for sid in sorted(ids):
        n = nodes[sid]
        path = n.get("historical_lineage_path")
        if not path:
            return {"archive_node_count": len(ids), "status": "unavailable", "reason": "historical lineage is missing"}
        rows.append({"candidate_state_id": sid, "historical_lineage_path": path,
                     "retained_lineage_path": path, "historical_depth": len(path)-1,
                     "retained_depth": len(path)-1, "lineage_path_source": "historical_snapshot",
                     "lineage_truncated_by_retention": False, "is_initial_state": n["role"] == "bootstrap"})
    if not rows:
        return {"archive_node_count": 0, "genealogy_node_count": 0, "status": "available", "max_depth": None,
                "mean_depth": None, "mean_branching": None, "leaf_fraction": None}
    # Roots may be evidenced without belonging to this archive. Pass identity
    # separately so they never enter the archive endpoint denominator.
    roots = {r["historical_lineage_path"][0] for r in rows}
    if any(sid not in nodes or nodes[sid]["role"] != "bootstrap" for sid in roots):
        return {"archive_node_count": len(ids), "status": "unavailable", "reason": "initial identity is not evidenced"}
    try:
        m = build_tree_snapshot(rows, evidenced_initial_ids=sorted(roots)).rollout_metrics
    except GenealogyError as exc:
        return {"archive_node_count": len(ids), "status": "unavailable", "reason": str(exc)}
    return {**m, "status": "available", "archive_node_count": len(ids),
            "genealogy_node_count": m["tree_node_count"], "max_depth": m["max_historical_depth"],
            "mean_depth": m["mean_historical_depth"], "mean_branching": m["mean_branching_factor_excluding_bootstrap"],
            "leaf_fraction": m["archive_snapshot_leaf_count"] / len(rows),
            "denominator": "historical union of evidenced state paths; virtual-root fan-out excluded from branching"}


def layout_nodes(nodes):
    """Stable iterative postorder layout, independent of completion ordering."""
    children = defaultdict(list)
    for sid, n in nodes.items():
        parent = n.get("parent_state_id")
        if sid != PROBLEM_ROOT_ID:
            children[parent if parent in nodes else PROBLEM_ROOT_ID].append(sid)
    for group in children.values():
        group.sort(key=lambda sid: (nodes[sid].get("first_seen_rollout", -1), sid))
    stack = [(PROBLEM_ROOT_ID, False, 0)]
    leaf = 0
    visited = set()
    while stack:
        sid, done, depth = stack.pop()
        if not done:
            if sid in visited:
                raise CanonicalSelectorError("cycle or repeated edge in tree layout")
            visited.add(sid)
            stack.append((sid, True, depth))
            stack.extend((child, False, depth+1) for child in reversed(children[sid]))
        else:
            child_ids = children[sid]
            x = sum(nodes[c]["x"] for c in child_ids) / len(child_ids) if child_ids else leaf
            if not child_ids:
                leaf += 1
            nodes[sid]["x"], nodes[sid]["y"] = x, depth
    if visited != set(nodes):
        raise CanonicalSelectorError("disconnected cyclic lineage cannot be laid out")


def _classification(child, *, inserted=False, event_reasons=()):
    if child.get("infra_excluded"):
        return "infrastructure_failure"
    operational = child.get("operational_disposition") or child.get("child_outcome_operational") or {}
    timeout = operational.get("timeout", {})
    metrics_timeout = (child.get("evaluation_metrics") or {}).get("program_timeout", {})
    if timeout.get("value") or metrics_timeout.get("value"):
        return "timeout"
    update = child.get("child_outcome_sampler_update") or {}
    text = str(update.get("outcome") or child.get("tt_update_status") or "") + " ".join(event_reasons)
    reason = str(update.get("rejection_reason") or child.get("rejection_reason") or "")
    if "duplicate" in text + reason:
        return "duplicate"
    if child.get("correctness") is False:
        return "incorrect"
    if inserted:
        return "inserted"
    if "filter" in text + reason or "reject" in text:
        return "filtered"
    if child.get("evaluation_completed"):
        return "completed_without_state"
    return "unavailable"


CHILD_FIELDS = (
    "child_attempt_id", "attempt_uuid", "parent_selection_id", "parent_state_id", "child_state_id", "rollout_idx_within_parent",
    "raw_score", "sampler_reward", "archived_sampler_reward", "correctness", "evaluation_completed",
    "evaluation_status", "infrastructure_status", "infra_excluded", "entered_train_batch", "train_reward_observation",
    "evaluation_metrics", "child_outcome_sampler_update", "operational_disposition", "response_attestation",
    "child_program_id", "sampler_update_disposition", "rejection_reason", "disposition_event_id", "tt_update_status",
)
DETAIL_FIELDS = (
    "quality_score", "quality_branch", "exact_evidence_count", "exact_tail_mean", "frontier_prior_reason",
    "parent_prior", "puct_q", "puct_bonus", "puct_score", "puct_visit_count", "rank_state_value", "source_rank", "pool_rank",
    "historical_lineage_path", "retained_lineage_path", "historical_depth", "retained_depth", "lineage_truncated_by_retention",
)


def _selection_observation(candidate, task_id):
    """Expose only observations evidenced before selected-parent refresh."""
    dft = payload(candidate.get("typed_extensions"), "canonical_dft.candidate")
    facts = payload(candidate.get("state_extensions"), "tt.state")
    fields = ("raw_score", "code_hash", "construction_hash", "construction_length")
    mutable = {"raw_score", "construction_hash", "construction_length"} if (
        candidate.get("state_role") == "bootstrap" and task_id in {
            "first_autocorrelation_inequality", "second_autocorrelation_inequality",
        }
    ) else set()
    # Older DFT candidates carry explicit pre-refresh observations; compact DFT
    # and PUCT candidates rely on state facts only where identity is immutable.
    observation = {key: dft[key] if key in dft else None if key in mutable else facts.get(key)
                   for key in fields}
    scope = "candidate ranking before selected-parent refresh; prompt observation is separate"
    if mutable - dft.keys():
        scope += "; unrecorded AC bootstrap raw score and construction are unavailable before refresh"
    return {"state_id": candidate["candidate_state_id"], **observation,
            "state_value": candidate.get("rank_state_value"),
            "program_id": candidate.get("candidate_program_id"),
            "observation_scope": scope,
            "candidate_snapshot_id": candidate["candidate_snapshot_id"]}


def _initial_baseline(nodes, candidates, task):
    """Bind the initial incumbent before any mutable parent refresh.

    Ranking values are never converted into task scores. AC bootstrap state
    facts can describe already-refreshed constructions, so only explicit
    candidate observations attest their initial raw score. Every bootstrap
    score must be known before their optimum can establish the initial best.
    """
    mutable = task["task_id"] in {
        "first_autocorrelation_inequality", "second_autocorrelation_inequality",
    }
    bootstrap = {sid: node for sid, node in nodes.items() if node["role"] == "bootstrap"}
    values = {}
    for sid, node in bootstrap.items():
        value = (payload(candidates.get(sid, {}).get("typed_extensions"),
                         "canonical_dft.candidate").get("raw_score")
                 if mutable else node.get("raw_score"))
        if finite(value):
            values[sid] = value
    missing = sorted(bootstrap.keys() - values.keys())
    reason = None
    if task["direction"] not in {"minimize", "maximize"}:
        reason = "raw-score direction is unavailable"
    elif missing:
        reason = ("pre-refresh raw scores are unavailable for some AC bootstrap states" if mutable
                  else "initial raw scores are unavailable for some immutable bootstrap states")
    elif not values:
        reason = "initial bootstrap raw-score observations are unavailable"
    available = reason is None
    optimize = min if task["direction"] == "minimize" else max
    value = optimize(values.values()) if available else None
    return {
        "status": "available" if available else "unavailable", "value": value,
        "state_ids": sorted(sid for sid, score in values.items() if available and score == value),
        "source": "candidate_pre_refresh_raw_score" if mutable else "immutable_bootstrap_state_raw_score",
        "scope": "before_first_parent_refresh", "reason": reason,
        "missing_state_ids": missing,
    }


def project_run(source, attempts: Iterable, *, label: str, direction: str | None = None):
    run = {"run_id": source.run_id, "label": label, "method": "unavailable", "selector_family": None,
           "profile_id": None, "task": {}, "history_observation_policy": None,
           "status": source.status, "scope": source.scope, "total_rollouts": source.total_rollouts,
           "source": {k:v for k,v in source.source_metadata.items() if not k.startswith("_")},
           "nodes": [], "edges": [], "offspring": [], "snapshots": [], "rollouts": [], "capabilities": {},
           "initial_baseline": {"status": "unavailable", "value": None, "state_ids": [],
                                "source": None, "scope": "before_first_parent_refresh",
                                "reason": "the selected evidence does not include completed rollout zero",
                                "missing_state_ids": []},
           "best_so_far_semantics": "initial baseline when available plus verified-correct offspring; subsequent bootstrap refreshes are excluded"}
    nodes = {PROBLEM_ROOT_ID: {"state_id": PROBLEM_ROOT_ID, "parent_state_id": None, "role": "virtual_problem_root",
                              "first_seen_rollout": -1, "historical_lineage_path": [], "raw_score": None,
                              "state_value": None, "inserted": False, "evidence_refs": []}}
    previous_states = {}
    validation_children = []
    validation_parents = []
    seen_children = set()
    best = None
    best_ids = []
    initial_baseline = None
    best_initial_ids = []
    child_state_ids = {}
    baseline_kind = "first_valid_observation"
    signature = None
    membership_missing = []
    for attempt in attempts:
        m = attempt.manifest
        rid = m["rollout_id"]
        method = method_identity(m)
        policy = _history_observation_policy(attempt) if not method.startswith("puct_") else "not_applicable"
        task = {"family": m.get("family"), "profile": m.get("task_profile"), "task_id": m.get("task_id"),
                "model": m.get("model"), "direction": m.get("raw_score_direction"), "metric": "raw_score",
                "metric_source": m.get("raw_score_provenance")}
        if direction and task["direction"] != direction:
            raise CanonicalSelectorError("requested direction disagrees with V2 provenance")
        current_signature = (method, policy, task)
        if signature is not None and signature != current_signature:
            raise CanonicalSelectorError("method, policy or task provenance changed across selected attempts")
        signature = current_signature
        run.setdefault("recorded_run", m.get("run_provenance", {}))
        run["configuration_id"] = "search_tree_config_sha256:" + hashlib.sha256(json.dumps({"task":task,"components":m.get("run_provenance",{}).get("components",[]),"history_observation_policy":policy},sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
        run.update(method=method, selector_family=m.get("selector_family", "canonical_dft"),
                   profile_id=task["profile"], task=task, history_observation_policy=policy)
        ref = {"attempt_path": str(attempt.path), "attempt_id": m["attempt_uuid"], "rollout_id": rid}
        state_rows = list(attempt.runtime.state_facts)
        def identity_projection(state):
            # AC bootstrap refresh changes observations, not lineage identity.
            # Keep unprojected observations below for per-attempt display.
            from tools.tt_resume_check import _historical_state_identity
            identity = _historical_state_identity(
                {"role": state["state_role"], "extensions": state.get("typed_extensions", [])},
                task["task_id"],
            )
            return {**state, "typed_extensions": identity["extensions"]}
        identity_rows = [identity_projection(state) for state in state_rows]
        child_keys = ("run_id", "rollout_id", "attempt_uuid", "selection_batch_id",
                      "parent_selection_id", "parent_state_id", "child_attempt_id", "child_state_id")
        validation_children.extend({k: c.get(k) for k in child_keys} for c in attempt.children)
        parent_keys = ("run_id", "rollout_id", "attempt_uuid", "selection_batch_id",
                       "parent_selection_id", "selected_state_id")
        validation_parents.extend({k: s.get(k) for k in parent_keys} for s in attempt.selectors)
        for c in attempt.children:
            if c["child_attempt_id"] in seen_children:
                raise CanonicalSelectorError("duplicate child attempt across selected history")
            seen_children.add(c["child_attempt_id"])
        if source.scope != "single_attempt":
            validate_run_state_evidence(state_facts=[*previous_states.values(), *identity_rows], child_attempts=validation_children)
            # Only selected prefix attempts may satisfy historical event origins;
            # abandoned/superseded attempts never enter these identity indexes.
            validate_run_subject_foreign_keys(
                parent_selections=validation_parents,
                child_attempts=validation_children,
                sampler_events=attempt.events,
            )
        for state in state_rows:
            previous_states.setdefault(state["state_id"], identity_projection(state))
            sid = state["state_id"]
            data = payload(state.get("typed_extensions"), "tt.state")
            if sid not in nodes or not nodes[sid].get("state_evidenced"):
                nodes[sid] = {"state_id": sid, "parent_state_id": state.get("historical_parent_state_id"),
                              "role": state["state_role"], "first_seen_rollout": rid,
                              "insertion_ordinal": state.get("insertion_ordinal"),
                              "state_contract_version": state.get("state_contract_version"),
                              "historical_lineage_path": None, "inserted": False, "state_evidenced":True, "state_fact":data,
                              **{k:data.get(k) for k in ("raw_score", "state_value", "program_id", "code_hash", "construction_hash", "construction_length")},
                              "evidence_refs": []}
            evidence_ref={**ref, "table":"states", "record_id":sid}
            if not nodes[sid]["evidence_refs"]:
                nodes[sid]["evidence_refs"].append(evidence_ref)
            nodes[sid]["last_evidence_ref"] = evidence_ref
            nodes[sid]["state_evidence_count"] = nodes[sid].get("state_evidence_count",0)+1
        for edge in attempt.runtime.generation_edges:
            child = edge["child_state_id"]
            nodes[child]["inserted"] = True
            run["edges"].append({"parent_state_id": edge["parent_state_id"], "child_state_id": child,
                                 "rollout_id": rid, "child_attempt_id": edge["child_attempt_id"], "kind": "generation",
                                 "evidence_refs": [{**ref, "table": "runtime_events", "event_index": edge.get("event_index")} ]})
        # Canonical candidate paths also supply ancestors absent from the current
        # retained archive. Such placeholders are explicitly evidence-limited.
        for candidate in attempt.candidates:
            path = candidate.get("historical_lineage_path")
            if not path:
                continue
            for i, sid in enumerate(path):
                if sid not in nodes:
                    nodes[sid] = {"state_id": sid, "parent_state_id": path[i-1] if i else None,
                                  "role": "lineage_only_ancestor", "first_seen_rollout": rid, "inserted": False,
                                  "raw_score": None, "state_value": None, "evidence_refs": [{**ref, "table": "candidate_attestations", "record_id": candidate["candidate_snapshot_id"]}]}
                nodes[sid]["historical_lineage_path"] = path[:i+1]
        # Derive paths only through evidenced parents ending in a real bootstrap.
        for sid in list(nodes):
            if sid == PROBLEM_ROOT_ID or nodes[sid].get("historical_lineage_path"):
                continue
            trail, seen, cursor = [], set(), sid
            while cursor in nodes and cursor not in seen:
                seen.add(cursor)
                n = nodes[cursor]
                if n.get("historical_lineage_path"):
                    trail = list(n["historical_lineage_path"]) + list(reversed(trail))
                    break
                trail.append(cursor)
                if n["role"] == "bootstrap":
                    trail.reverse()
                    break
                cursor = n.get("parent_state_id")
            else:
                trail = []
            if trail:
                nodes[sid]["historical_lineage_path"] = trail
        candidates = {c["candidate_state_id"]: c for c in attempt.candidates}
        selected = [s for s in attempt.selectors if s.get("selected_state_id")]
        selected_ids = [s["selected_state_id"] for s in selected]
        details = []
        for s in selected:
            sid = s["selected_state_id"]
            c = candidates[sid]
            details.append({"state_id": sid, "slot": s.get("selector_slot"),
                            **{k:c.get(k) for k in DETAIL_FIELDS}, "selection": dict(s),
                            "allocation_trace": [dict(t) for t in attempt.allocation_slot_trace if t.get("selected_at_slot") and t.get("candidate_state_id") == sid],
                            "evidence_refs": [{**ref, "table": "parent_selections", "record_id": s["parent_selection_id"]}]})
        members = attempt.runtime.archive_memberships
        final_ids = {r["state_id"] for r in members if r["snapshot_phase"] == "attempt_final" and r["present"]}
        if not members:
            membership_missing.append(rid)
        historical_ids = {sid for sid,n in nodes.items() if n.get("state_evidenced")}
        historical_metrics = tree_metrics(nodes, historical_ids)
        for phase in ("selection_input", "attempt_final"):
            phase_rows = [r for r in members if r["snapshot_phase"] == phase]
            present_ids = [r["state_id"] for r in phase_rows if r["present"]]
            phase_history = ({sid for sid in historical_ids if nodes[sid]["first_seen_rollout"] < rid or nodes[sid]["role"] == "bootstrap" or sid in candidates}
                             if phase == "selection_input" else set(historical_ids))
            for sid in list(phase_history):
                phase_history.update(nodes[sid].get("historical_lineage_path") or ())
            run["snapshots"].append({"rollout_id": rid, "phase": phase,
                "status": "available" if members else "unavailable",
                "reason": None if members else "this V2 state contract has no snapshot-scoped archive membership table",
                "node_ids": sorted(present_ids), "historical_node_ids": sorted(phase_history | {PROBLEM_ROOT_ID}),
                "candidate_details": [{"state_id":sid, **{k:c.get(k) for k in DETAIL_FIELDS if k != "historical_lineage_path"},
                    **{k:payload(c.get("typed_extensions"),"canonical_puct.candidate").get(k) for k in ("puct_m","q_source")},
                    "historical_lineage_state_id":sid} for sid,c in candidates.items()] if phase == "selection_input" else [],
                "candidate_details_phase":"selection_input",
                "candidate_ids": list(candidates), "pool_ids": [sid for sid,c in candidates.items() if c.get("in_candidate_pool")],
                "selected_ids": selected_ids, "selection_details": details,
                "memberships": [{k:v for k,v in r.items() if k not in {"attempt_id","snapshot_id","snapshot_phase","extensions"}} for r in phase_rows if r["present"]],
                "membership_projection":"present rows; for an available complete snapshot, other evidenced state IDs are absent",
                "membership_total_count":len(phase_rows) if members else None,
                "membership_absent_count":sum(not r["present"] for r in phase_rows) if members else None,
                "membership_evidence_ref":{**ref,"table":"archive_memberships"} if members else None,
                "state_observation_scope":"selection rank or mutable bootstrap observation; immutable state payload lives on the node",
                "state_observation_evidence_ref":ref,
                "state_observations": ([_selection_observation(c, task["task_id"])
                    for c in candidates.values()] if phase == "selection_input" else
                    [{"state_id":s["state_id"], **payload(s.get("typed_extensions"), "tt.state"),
                      "observation_scope":"attempt state evidence", "evidence_refs":[{**ref,"table":"states","record_id":s["state_id"]}]} for s in state_rows if s["state_role"] == "bootstrap"]),
                "metrics": tree_metrics(nodes, present_ids) if members else {"status":"unavailable"},
                "historical_metrics": (tree_metrics(nodes, phase_history)
                                       if phase == "selection_input" else historical_metrics)})
        offspring = []
        inserted_children = {e["child_attempt_id"] for e in attempt.runtime.generation_edges}
        reasons_by_child = defaultdict(list)
        for event in attempt.events:
            cid=event.get("child_attempt_id") or event.get("subject_child_attempt_id")
            if cid and event.get("event_reason"):
                reasons_by_child[cid].append(event["event_reason"])
        for c in attempt.children:
            row = {k:c.get(k) for k in CHILD_FIELDS}
            row.update(rollout_id=rid, run_id=source.run_id, classification=_classification(c,inserted=c["child_attempt_id"] in inserted_children,event_reasons=reasons_by_child[c["child_attempt_id"]]),
                       inserted=c["child_attempt_id"] in inserted_children, sampler_event_reasons=reasons_by_child[c["child_attempt_id"]],
                       evidence_refs=[{**ref, "table": "child_attempts", "record_id": c["child_attempt_id"]}])
            offspring.append(row)
        run["offspring"].extend(offspring)
        child_state_ids.update({c["child_attempt_id"]:c.get("child_state_id") for c in offspring})
        optimize = min if task["direction"] == "minimize" else max
        if not run["rollouts"] and rid == 0:
            baseline = _initial_baseline(nodes, candidates, task)
            run["initial_baseline"] = baseline
            if baseline["status"] == "available":
                best, baseline_kind = baseline["value"], "initial_baseline"
                initial_baseline = best
                best_initial_ids = list(baseline["state_ids"])
            else:
                baseline_kind = "initial_baseline_unavailable"
        valid = [c for c in offspring if c.get("evaluation_completed") is True and not c["infra_excluded"] and c["correctness"] is True and finite(c["raw_score"])]
        raw_best = optimize(c["raw_score"] for c in valid) if valid and task["direction"] in {"minimize","maximize"} else None
        ids = [c["child_attempt_id"] for c in valid if c["raw_score"] == raw_best]
        improvement = best is not None and raw_best is not None and optimize(best, raw_best) != best
        gain = abs(raw_best-best) if improvement else None
        if raw_best is not None:
            if best is None or improvement:
                best_initial_ids = []
                best_ids = ids
            elif raw_best == best:
                best_ids = list(dict.fromkeys([*best_ids, *ids]))
            best = raw_best if best is None else optimize(best, raw_best)
        grouped = defaultdict(list)
        for c in attempt.children:
            grouped[c["parent_selection_id"]].append(c)
        bundles = []
        for selection_id, group in grouped.items():
            if method.startswith("puct_") or method == "LC-PUCT":
                rewards, excluded = [], None
            else:
                rewards, excluded = _bundle_reward_observations(attempt, group)
            bundles.append({"parent_selection_id": selection_id, "parent_state_id": group[0]["parent_state_id"],
                "expected_rollouts_per_parent": m.get("r_target", m.get("sampling_count")),
                "observed_child_count": len(group), "completed_child_count": sum(c.get("evaluation_completed") is True and not c.get("infra_excluded") for c in group),
                "infra_error_count": sum(c.get("infra_excluded") is True for c in group),
                "infra_excluded": excluded, "finite_child_rewards": rewards,
                "history_observation_policy": policy, "history_max_reward": max(rewards) if rewards else None,
                "history_utility_status": "not_applicable" if method.startswith("puct_") or method == "LC-PUCT" else "excluded" if excluded else "zero_no_finite_reward" if not rewards else "observed"})
        quality = Counter(c.get("quality_branch") or "unavailable" for c in candidates.values())
        ranked = sorted((c for c in candidates.values() if c.get("in_candidate_pool")),
                        key=lambda c:(c.get("pool_rank") is None, c.get("pool_rank") or 0, c["candidate_state_id"]))
        baseline_ids = [c["candidate_state_id"] for c in ranked[:len(selected_ids)]]
        puct_decisions = []
        if method.startswith("puct_"):
            puct_decisions = ranked_lineage_decisions(
                [{**c, "selection_rank":c["pool_rank"]} for c in ranked],
                int(m["requested_parent_count"]), hard_lineage=method == "puct_hard_lineage")
            if [r["candidate_state_id"] for r in puct_decisions if r["decision"] == "selected"] != selected_ids:
                raise CanonicalSelectorError("recorded PUCT winners disagree with recorded ranking and lineage")
        retention = Counter(e.get("event_category") or "unavailable" for e in attempt.events)
        run["rollouts"].append({"rollout_id": rid, "raw_best": raw_best, "best_so_far": best,
            "breakthrough_gain": gain, "breakthrough_child_ids": ids if improvement else [], "best_state_ids": sorted(set(best_initial_ids + [child_state_ids[cid] for cid in best_ids if child_state_ids.get(cid) in nodes])), "best_child_ids": list(best_ids), "raw_best_child_ids": ids,
            "baseline_kind": baseline_kind, "baseline_value": initial_baseline,
            "counts": {"candidate":len(candidates), "pool":sum(bool(c.get("in_candidate_pool")) for c in candidates.values()),
                       "selected":len(selected_ids), "offspring":len(offspring), "completed":sum(c.get("evaluation_completed") is True and not c["infra_excluded"] for c in offspring),
                       "infra":sum(c["infra_excluded"] is True for c in offspring), "finite_reward":sum(finite(c.get("sampler_reward")) for c in offspring),
                       "inserted":len(attempt.runtime.generation_edges), "retained":len(final_ids) if members else None,
                       "rejected":sum(not c["inserted"] for c in offspring)},
            "tree": historical_metrics, "archive_tree": tree_metrics(nodes, final_ids) if members else {"status":"unavailable"},
            "pairs": selected_relations([candidates[sid] for sid in selected_ids]),
            "quality_composition": dict(quality),
            "selection_distributions": {name:{"denominator":len(group),
                "historical_depth":dict(Counter(str(c.get("historical_depth")) for c in group)),
                "role":dict(Counter(c.get("state_role") or "unavailable" for c in group)),
                "quality_branch":dict(Counter(c.get("quality_branch") or "unavailable" for c in group))}
                for name,group in {"source":list(candidates.values()),"pool":ranked,"selected":[candidates[sid] for sid in selected_ids]}.items()},
            "bundles":bundles, "retention_counts":dict(retention),
            "selection_comparison": {"overlap_count":len(set(selected_ids)&set(baseline_ids)), "selected_count":len(selected_ids),
                                     "baseline_ids":baseline_ids, "baseline_pairs":selected_relations([candidates[sid] for sid in baseline_ids]), "meaning":"same-pool recorded ranking; structural comparison only, not counterfactual scores"},
            "method_details":details, "puct_decisions":puct_decisions, "method_parameters":{k:m.get(k) for k in ("puct_T","puct_c","puct_scale_value","puct_scale_scope","lineage_policy","allocation_trace_scope","effective_lambda","r_target","reference_child_reward_count","history_bundle_count")},
            "outcomes":dict(Counter(c["classification"] for c in offspring))})
    # Link bootstrap nodes through an explicitly virtual edge; ancestor-only
    # relationships are historical attestations, never generated-state evidence.
    edge_ids = {(e["parent_state_id"],e["child_state_id"]) for e in run["edges"]}
    for sid,n in nodes.items():
        if sid == PROBLEM_ROOT_ID:
            continue
        parent = PROBLEM_ROOT_ID if n["role"] == "bootstrap" else n.get("parent_state_id")
        if parent in nodes and (parent,sid) not in edge_ids:
            run["edges"].append({"parent_state_id":parent,"child_state_id":sid,"rollout_id":n["first_seen_rollout"],
                                 "child_attempt_id":None,"kind":"bootstrap" if parent==PROBLEM_ROOT_ID else "historical_lineage"})
    layout_nodes(nodes)
    run["nodes"] = sorted(nodes.values(), key=lambda n:(n["first_seen_rollout"],n["state_id"]))
    rollout_ids = [r["rollout_id"] for r in run["rollouts"]]
    run["coverage"] = {"start":min(rollout_ids) if rollout_ids else None, "end":max(rollout_ids) if rollout_ids else None, "count":len(rollout_ids)}
    run.setdefault("recorded_run", {})
    run.setdefault("configuration_id", None)
    no_completed = ["no selected completed attempts"] if not rollout_ids else []
    local_history = ["prior history is outside the explicitly selected leaf"] if source.scope == "single_attempt" else []
    run["capabilities"] = {
        "raw_score_aggregation": {"status":"available" if rollout_ids and run["task"].get("direction") in {"minimize","maximize"} else "unavailable", "reasons":no_completed or ([] if run["task"].get("direction") in {"minimize","maximize"} else ["raw-score direction is missing"])},
        "archive_membership": {"status":"partial" if membership_missing and len(membership_missing)<len(rollout_ids) else "unavailable" if membership_missing or not rollout_ids else "available", "reasons":no_completed or ([f"no independent membership snapshot at rollouts {membership_missing}"] if membership_missing else [])},
        "program_text": {"status":"unavailable", "reasons":["V2 stores program identities and hashes, not code or prompt full text; no external files were joined"]},
        "state_identity": {"status":"available" if rollout_ids else "unavailable", "reasons":no_completed or ["AC bootstrap observations use the existing exact-resume historical identity projection; per-attempt values are preserved."]},
        "history": {"status":"unavailable" if not rollout_ids else "local_snapshot" if source.scope=="single_attempt" else "verified_prefix", "reasons":no_completed or local_history},
        "subject_origin_foreign_keys": {"status":"unavailable" if not rollout_ids else "local_snapshot" if source.scope=="single_attempt" else "verified_prefix", "reasons":no_completed or local_history},
    }
    return run


def comparison_contract(runs):
    groups = defaultdict(list)
    for run in runs:
        t=run["task"]
        key=tuple(t.get(k) for k in ("family","profile","task_id","metric","direction"))
        groups[key].append(run)
    result=[]
    for key, group in groups.items():
        eligible = len(group)>1 and all(r["scope"]!="single_attempt" and r["coverage"]["start"]==0 for r in group) and all(key)
        end = min(r["coverage"]["end"] for r in group) if eligible else None
        result.append({"eligible":eligible,"reason":None if eligible else "requires matching task/profile/metric/direction and verified prefixes from rollout zero",
                       "common_start":0 if eligible else None,"common_end":end,"run_ids":[r["run_id"] for r in group],
                       "aggregation":"independent runs; seeds and history policies are never pooled"})
    eligible = len(result)==1 and result[0]["eligible"]
    return {"eligible":eligible,"reason":None if eligible else "select a compatible task group; local snapshots cannot establish a shared history",
            "common_start":result[0]["common_start"] if eligible else None,"common_end":result[0]["common_end"] if eligible else None,
            "run_ids":[r["run_id"] for r in runs],"groups":result}
