#!/usr/bin/env python3
"""Read-only, HPC-side check of one quiescent, checkpointed resume segment.

Run against the actual resume payload after its validation stop (or completion).
This reads real rank-local restore proofs and immutable artifacts; it does not
load Torch checkpoints, replay search, or establish full-experiment equivalence.
"""

from __future__ import annotations

import argparse
import fcntl
import gzip
import hashlib
import json
import re
import socket
import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slime.utils.tt_checkpoint import (  # noqa: E402
    CheckpointError, _read, file_digest, json_digest, load_checkpoint_manifest, member_path, resume_lambda_period,
)
from slime.utils.tt_checkpoint_outputs import _checkpoint_evidence  # noqa: E402


EVIDENCE = Path("records/execution_evidence_v2")
TABLES = {
    "attempt": "attempts.jsonl.gz", "state": "states.jsonl.gz",
    "selection_batch": "selection_batches.jsonl.gz",
    "archive_membership": "archive_memberships.jsonl.gz",
    "candidate_snapshot": "candidate_snapshots.jsonl.gz",
    "allocation_step": "allocation_steps.jsonl.gz",
    "parent_selection": "parent_selections.jsonl.gz",
    "child_attempt": "child_attempts.jsonl.gz", "runtime_event": "runtime_events.jsonl.gz",
}
PROGRAM_FIELDS = frozenset({
    "id", "code", "language", "parent_id", "generation", "timestamp", "iteration_found",
    "metrics", "complexity", "diversity", "metadata", "artifacts_json", "artifact_dir", "code_hash",
})
DATABASE_METADATA_FIELDS = frozenset({
    "feature_map", "islands", "archive", "program_order", "best_program_id", "island_best_programs",
    "last_iteration", "current_island", "island_generations", "last_migration_generation",
    "historical_best_programs", "reinit_count", "smallest_restart_step", "largest_restart_step",
    "last_reinit_step", "use_bulk_io", "island_program_counter", "programs_per_island",
})


def require(condition, message):
    if not condition:
        raise CheckpointError(message)


def digest_json(value):
    # Match TTStateSampler.resume_state_sha256, including its nonfinite handling.
    return hashlib.sha256(json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()


def extension(record, name, *, version=None):
    matches = [item for item in record.get("extensions", []) if item["extension_type"] == name]
    require(len(matches) == 1, f"missing or repeated {name} extension")
    if version is not None:
        require(matches[0].get("schema_version") == version, f"expected {name}/{version} extension")
    return matches[0]["payload"]


def read_leaf(leaf, entry=None):
    """Verify stored and decoded table hashes, retaining only small identity tables."""
    manifest_path = leaf / "manifest.json"
    manifest = _read(manifest_path)
    require(manifest.get("schema_version") == "execution_evidence_v2", f"bad leaf schema: {leaf}")
    if entry is not None:
        require(entry["manifest_sha256"] == "sha256:" + file_digest(manifest_path),
                f"unbound evidence manifest: {leaf}")
        require(manifest["status"] == entry["status"], f"leaf/registry status mismatch: {leaf}")
    result = {}
    table_names = set()
    for table in manifest["tables"]:
        kind = table["record_kind"]
        require(kind in TABLES and kind not in result and table["path"] == TABLES[kind],
                f"unknown or duplicate evidence table: {leaf}")
        result[kind] = []
        path = member_path(leaf, table["path"])
        require(not path.is_symlink() and table["compression"] == "gzip", f"unsafe table: {path}")
        require(path.stat().st_size == table["stored_bytes"]
                and "sha256:" + file_digest(path) == table["stored_sha256"], f"changed table: {path}")
        table_names.add(path.name)
        digest, count, size = hashlib.sha256(), 0, 0
        with gzip.open(path, "rb") as stream:
            for line in stream:
                require(line.endswith(b"\n") and len(line) <= manifest["max_record_bytes"],
                        f"invalid JSONL envelope length: {path}")
                envelope = json.loads(line)
                require(set(envelope) == {"sequence", "record"} and envelope["sequence"] == count,
                        f"noncontiguous table sequence: {path}")
                if kind in {"attempt", "state", "child_attempt"}:
                    result[kind].append(envelope["record"])
                digest.update(line)
                size += len(line)
                count += 1
        require((count, size, "sha256:" + digest.hexdigest()) == (
            table["row_count"], table["uncompressed_bytes"], table["content_sha256"]),
            f"decoded table hash/count mismatch: {path}")
    require(set(result) == set(TABLES), f"missing evidence table: {leaf}")
    require({item.name for item in leaf.iterdir()} == table_names | {"manifest.json"},
            f"unregistered files in evidence leaf: {leaf}")
    require(len(result["attempt"]) == 1, f"expected one attempt record: {leaf}")
    return manifest, result


def check_training(root, manifest, invocation_dir, payload):
    training = payload["base_job_env"]["IS_TRAINING"] == "True"
    require(training == (manifest["model_path"] is not None), "resume changed training mode")
    if not training:
        require(not list(invocation_dir.glob("training_rank_*.json")),
                "search-only resume unexpectedly has training restore proofs")
        return 0
    ranks = int(payload["base_job_env"]["ACTOR_NUM_NODES"]) * int(
        payload["base_job_env"]["ACTOR_NUM_GPUS_PER_NODE"])
    require(ranks > 0, "empty actor rank set")
    expected_names = {f"training_rank_{rank:05d}.json" for rank in range(ranks)}
    require({path.name for path in invocation_dir.glob("training_rank_*.json")} == expected_names,
            "missing or extra actual training restore proof ranks")
    total_parameters = total_moments = 0
    for rank in range(ranks):
        expected = _read(root / manifest["model_path"] / f"tt_training_state_rank_{rank:05d}.json")
        actual = _read(invocation_dir / f"training_rank_{rank:05d}.json")
        require(actual.pop("status", None) == "matched", f"rank {rank} restore did not match")
        require(actual.pop("manifest_path", None) == payload["resume"]["checkpoint_path"],
                f"rank {rank} proof refers to another checkpoint")
        require(actual == expected, f"rank {rank} actual restored state differs from original proof")
        require((actual["schema"], actual["rank"], actual["world_size"], actual["rollout_id"]) == (
            "tt_training_state_proof_v1", rank, ranks, manifest["rollout_id"]),
            f"rank {rank} proof identity mismatch")
        for name in ("model", "optimizer", "scheduler"):
            require(re.fullmatch(r"[0-9a-f]{64}", actual[name]["sha256"]), f"invalid {name} proof hash")
        require(actual["model"]["tensors"]["count"] > 0 and actual["model"]["tensors"]["bytes"] > 0,
                f"rank {rank} has an empty model proof")
        parameters, moments = actual["optimizer_parameter_numel"], actual["optimizer_state_tensor_count"]
        require(parameters >= 0 and moments >= 0 and (not parameters or (
            actual["optimizer_state_entries"] > 0 and moments > 0
            and actual["optimizer"]["tensors"]["bytes"] > 0)), f"rank {rank} optimizer moments are empty")
        total_parameters += parameters
        total_moments += moments
    require(total_parameters > 0 and total_moments > 0, "all rank optimizer proofs are empty")
    return ranks


def check_search(root, manifest, sidecar, invocation_dir):
    sampler = _read(member_path(root, manifest["search_paths"]["sampler"]))
    proof = _read(invocation_dir / "search_state.json")
    require(sampler["schema_version"] == "tt_sampler_resume_v1", "invalid source sampler schema")
    require((proof["schema_version"], proof["status"], proof["rollout_id"], proof["next_rollout_id"]) == (
        "tt_resume_search_state_v1", "matched", manifest["rollout_id"], manifest["rollout_id"] + 1),
        "actual restored search proof has wrong checkpoint identity")
    require(proof["sampler_state_sha256"] == digest_json(sampler),
            "actual restored sampler differs from immutable source sampler JSON")
    require((proof["sampler_state_count"], proof["sampler_bundle_count"], proof["sampler_total_visits"],
             proof["ledger_count"]) == (len(sampler["states"]), len(sampler["ftba_bundle_records"]),
                                      sampler["T"], len(sidecar["state_ledger"])),
            "actual search counts disagree with source snapshots")
    profile = proof["sampler_profile"]
    require(profile["configuration"] == sampler["configuration"]
            and profile["canonical_dft_profile"] == sampler["canonical_dft_profile"],
            "actual sampler configuration/profile changed")
    initial = {row["program_id"] for row in sampler["states"] if row["id"] in sampler["initial_state_ids"]}
    require(proof["initial_program_id"] in initial, "restored initial program identity changed")
    require(set(proof["sample_counters"]) == {"sample_offset", "epoch_id", "sample_group_index", "sample_index"}
            and all(type(value) is int and value >= 0 for value in proof["sample_counters"].values()),
            "invalid actual datasource counters")
    programs = read_programs(root, manifest)
    require(proof["program_count"] > 0, "empty restored database")
    require(proof["program_count"] == len(programs),
            "actual restored database program count differs from source snapshot")
    metadata = _read(member_path(root, manifest["search_paths"]["database"]) / "metadata.json")
    expected_database = database_state_digest(
        metadata, programs, sidecar["run_evidence"]["provenance"]["optimize_direction"],
    )
    require(proof["database_state_sha256"] == expected_database,
            "actual restored database differs from immutable source database JSON")
    require(proof["database_last_iteration"] == metadata["last_iteration"],
            "actual restored database last_iteration differs from source snapshot")
    return proof["sampler_state_sha256"]


def database_state_digest(metadata, programs, optimize_direction):
    """Mirror ProgramDatabase.resume_state_sha256 without importing the runtime."""
    require(set(metadata) == DATABASE_METADATA_FIELDS, "unsupported source database metadata fields")
    require(optimize_direction in {"minimize", "maximize"}, "invalid source TT objective direction")
    require(len(metadata["program_order"]) == len(programs)
            and set(metadata["program_order"]) == set(programs), "invalid source database program order")
    normalized_metadata = dict(metadata)
    normalized_metadata["islands"] = [sorted(island) for island in metadata["islands"]]
    normalized_metadata["archive"] = sorted(metadata["archive"])
    ordered_programs, code_hashes = [], set()
    for pid in metadata["program_order"]:
        stored = programs[pid]
        # Both existing serializers may add prompts; Program.from_dict ignores
        # that export-only field, while Program.to_dict emits every dataclass field.
        require(PROGRAM_FIELDS <= set(stored) <= PROGRAM_FIELDS | {"prompts"},
                f"unsupported or incomplete source Program fields: {pid}")
        value = {key: stored[key] for key in PROGRAM_FIELDS}
        require(value["id"] == pid and isinstance(value["code_hash"], str), "invalid source Program identity/hash")
        if value["artifact_dir"]:
            value["artifact_dir"] = {"program_id": pid}
        ordered_programs.append([pid, value])
        code_hashes.add(value["code_hash"])
    return digest_json({
        "schema_version": "tt_database_state_v1", "programs": ordered_programs,
        "metadata": normalized_metadata, "code_hashes": sorted(code_hashes),
        "tt_objective_mode": optimize_direction,
    })


def read_programs(root, manifest):
    directory = member_path(root, manifest["search_paths"]["database"])
    metadata = _read(directory / "metadata.json")
    if metadata["use_bulk_io"]:
        programs = _read(directory / "programs_bulk.json")
    else:
        records = [_read(path) for path in (directory / "programs").glob("*.json")]
        programs = {record["id"]: record for record in records}
        require(len(programs) == len(records), "database repeats a program ID")
    require(set(programs) == set(metadata["program_order"])
            and len(programs) == len(metadata["program_order"]), "database program insertion order is incomplete")
    require(all(key == value["id"] for key, value in programs.items()), "misowned database program ID")
    return programs


def check_registry(root, source, invocation):
    evidence_root = root / EVIDENCE
    registry = _read(evidence_root / "run_registry.json")
    original, start = source["run_registry"], source["rollout_id"]
    for key in ("schema_version", "artifact_kind", "run_id", "task_id"):
        require(registry[key] == original[key], f"registry changed original {key}")
    horizon = original["total_rollouts"]
    prefixes = original.get("checkpoint_prefixes", [])
    require(isinstance(prefixes, list) and prefixes == source["run_evidence"]["provenance"].get(
        "checkpoint_prefixes", []), "source registry disagrees with RunEvidence checkpoint prefixes")
    previous = 0
    for prefix in prefixes:
        require(isinstance(prefix, list) and len(prefix) == 2 and type(prefix[0]) is int
                and previous < prefix[0] < horizon, "invalid source checkpoint prefix")
        previous = prefix[0]
    if registry["total_rollouts"] == horizon:
        require(registry["run_identity_sha256"] == original["run_identity_sha256"], "registry changed original run identity")
    else:
        require(registry["total_rollouts"] > horizon and start + 1 == horizon,
                "a larger rollout horizon requires a completed source checkpoint")
        prefixes = [*prefixes, [horizon, original["run_identity_sha256"]]]
    require(registry.get("checkpoint_prefixes", []) == prefixes, "registry changed checkpoint prefixes")
    rows, attempts = registry["rollouts"], registry["attempts"]
    require([row["rollout_id"] for row in rows] == list(range(registry["total_rollouts"])), "bad rollout grid")
    require([a for a in attempts if a["rollout_id"] <= start] == original["attempts"]
            and rows[:start + 1] == original["rollouts"][:start + 1], "original registry prefix changed")
    by_id = {a["attempt_id"]: a for a in attempts}
    require(len(by_id) == len(attempts), "duplicate registry attempt IDs")
    leaves = {a["leaf_path"] for a in attempts}
    require(len(leaves) == len(attempts) and {p.name for p in evidence_root.iterdir()} == leaves | {"run_registry.json"},
            "unregistered/abandoned leaves remain in active evidence root")
    complete = [row["rollout_id"] for row in rows if row["status"] == "complete"]
    require(complete and complete == list(range(max(complete) + 1)) and max(complete) > start,
            "no globally continuous completed resumed suffix")
    last = max(complete)
    chosen = []
    for row in rows:
        local = [a for a in attempts if a["rollout_id"] == row["rollout_id"]]
        require([a["attempt_index"] for a in local] == list(range(len(local))), "noncontiguous attempt indices")
        require(row["attempt_ids"] == [a["attempt_id"] for a in local], "rollout attempt links disagree")
        require(row["latest_attempt_id"] == (local[-1]["attempt_id"] if local else None), "wrong latest attempt link")
        if row["rollout_id"] <= last:
            require(local and local[-1]["status"] == "complete"
                    and row["chosen_attempt_id"] == local[-1]["attempt_id"], "latest complete attempt not chosen")
            chosen.append(local[-1])
        else:
            require(not local and row["status"] == "pending" and row["chosen_attempt_id"] is None,
                    "run is not quiescent after its latest complete rollout")
    for attempt in attempts:
        require(attempt["status"] in {"complete", "incomplete"}, "active attempt: wait for validation stop")
        require(Path(attempt["leaf_path"]).name == attempt["leaf_path"], "unsafe attempt leaf")
        if attempt["rollout_id"] > start:
            require(attempt["invocation_id"] == invocation, "abandoned invocation mixed into active suffix")
    return registry, chosen, last


def _run_semantics(run, period):
    """Compare selector and task semantics across an explicit horizon extension."""
    identity = deepcopy(run)
    horizon = identity.pop("total_rollouts")
    identity.pop("started_at_unix_s", None)
    # Each extension gets its own launch and an additional checkpoint prefix.
    provenance = identity["provenance"]
    for key in ("checkpoint_prefixes", "repo_git_hash", "launch_run_id", "launch_repo_revision",
                "launch_spec_hash", "launch_payload_hash", "launch_train_argv_hash"):
        provenance.pop(key, None)
    identity["configuration"].pop("resume_sampler_state_loaded", None)
    for component in identity["components"]:
        cfg = component["configuration"]
        cfg.pop("resume_sampler_state_loaded", None)
        if cfg.get("lambda_policy_json"):
            policy = json.loads(cfg["lambda_policy_json"])
            require(isinstance(policy, dict) and policy.pop("period", horizon) == period,
                    "continuation changed the original lambda period")
            cfg["lambda_policy_json"] = policy
    return identity


def _check_run_evidence(run, original, registry, rollout_id):
    prefixes = registry.get("checkpoint_prefixes", [])
    if not prefixes:
        require(run == original, "attempt changed immutable original RunEvidence")
        return
    # Each prefix horizon is exclusive. A later extension must not rewrite old leaves.
    index = next((i for i, (end, _) in enumerate(prefixes) if rollout_id < end), len(prefixes))
    horizon, digest = (prefixes[index] if index < len(prefixes)
                       else (registry["total_rollouts"], registry["run_identity_sha256"]))
    require(run["total_rollouts"] == horizon and "sha256:" + json_digest(run) == digest
            and run["provenance"].get("checkpoint_prefixes", []) == prefixes[:index],
            "RunEvidence disagrees with its checkpoint segment")
    period = prefixes[0][0]
    require(_run_semantics(run, period) == _run_semantics(original, period),
            "continuation changed original RunEvidence semantics")


def _historical_state_identity(state, task_id):
    identity = {key: value for key, value in state.items() if key != "origin_child_attempt_scope"}
    if state["role"] == "bootstrap" and task_id in {
        "first_autocorrelation_inequality", "second_autocorrelation_inequality",
    }:
        # AC refreshes the bootstrap construction when it is selected again.
        # These are per-attempt observations, not immutable lineage identity.
        # Exact checkpoint-boundary values are checked by check_search instead.
        refreshed = {"state_value", "raw_score", "construction_hash", "construction_length", "dedup_key_hash"}
        identity["extensions"] = [
            {**item, "payload": {key: value for key, value in item["payload"].items() if key not in refreshed}}
            if item["extension_type"] == "tt.state" and item["schema_version"] == "v2" else item
            for item in state["extensions"]
        ]
    return identity


def check_evidence(root, source, registry, chosen, invocation):
    all_children, accepted_children, states, program_steps = set(), set(), {}, {}
    chosen_ids = {entry["attempt_id"] for entry in chosen}
    for entry in registry["attempts"]:
        manifest, tables = read_leaf(member_path(root / EVIDENCE, entry["leaf_path"]), entry)
        _check_run_evidence(manifest["run"], source["run_evidence"], registry, entry["rollout_id"])
        record = tables["attempt"][0]
        require(all(record[key] == entry[key] for key in ("attempt_id", "attempt_index", "rollout_id", "invocation_id")),
                "attempt record/registry identity mismatch")
        if entry["rollout_id"] > source["rollout_id"]:
            resume = extension(record, "tt.resume")
            require(resume["checkpoint_rollout_id"] == source["rollout_id"]
                    and resume["launch_run_id"] == invocation and resume["resume_sampler_state_loaded"] is True
                    and resume["evidence_sidecar"] == f"rollout/tt_evidence_state_{source['rollout_id']}.json"
                    and resume["evidence_sidecar_sha256"] == file_digest(root / resume["evidence_sidecar"]),
                    "resumed attempt lacks exact original checkpoint provenance")
        accepted = entry["attempt_id"] in chosen_ids
        if accepted and entry["rollout_id"] > source["rollout_id"]:
            require(tables["child_attempt"], "completed resumed rollout contains no child outcomes")
        for child in tables["child_attempt"]:
            cid = child["child_attempt_id"]
            require(cid not in all_children and child["attempt_id"] == entry["attempt_id"], "duplicate/misowned child ID")
            all_children.add(cid)
            if accepted:
                accepted_children.add(cid)
                pid = extension(child, "tt.child_outcome", version="v3")["child_program_id"]
                if pid:
                    program_steps.setdefault(pid, entry["rollout_id"])
        if not accepted:
            continue
        local_states = {}
        for state in tables["state"]:
            sid = state["state_id"]
            require(sid not in local_states, "duplicate state in one attempt")
            immutable = _historical_state_identity(state, source["run_evidence"]["task_id"])
            require(sid not in states or states[sid] == immutable, f"immutable historical state changed: {sid}")
            local_states[sid] = immutable
            states[sid] = immutable
            if state["role"] == "bootstrap":
                pid = extension(state, "tt.state")["program_id"]
                if pid:
                    program_steps.setdefault(pid, entry["rollout_id"])
        if entry["rollout_id"] >= source["rollout_id"]:
            require(all(sid in local_states and local_states[sid]["insertion_ordinal"] == index
                        for sid, index in source["insertion_indices"].items()), "original insertion ledger changed or disappeared")
    require(all(not state["origin_child_attempt_id"] or state["origin_child_attempt_id"] in accepted_children
                for state in states.values()), "historical state links to an unchosen/abandoned child")
    return all_children, program_steps


def check_abandoned(root, source, registry, active_children, invocation, required):
    attempt_ids = {a["attempt_id"] for a in registry["attempts"]}
    archived = current_complete = 0
    for archive in (root / "resume/abandoned").glob("*"):
        for leaf in (archive / EVIDENCE).glob("rollout_*"):
            # Interrupted old attempts need not have a final manifest. The leaf
            # basename still must not be reachable from the active registry.
            require(leaf.name not in {a["leaf_path"] for a in registry["attempts"]}, "quarantined leaf is active")
            match = re.match(r"rollout_(\d+)_attempt_", leaf.name)
            if not match or int(match[1]) <= source["rollout_id"]:
                continue
            archived += 1
            if not (leaf / "manifest.json").is_file():
                continue
            try:
                archived_manifest = _read(leaf / "manifest.json")
            except CheckpointError:
                continue
            if archived_manifest.get("status") != "complete":
                continue
            try:
                _, tables = read_leaf(leaf)
            except (OSError, EOFError, ValueError, KeyError, TypeError):
                # A damaged abandoned attempt is not active evidence. It cannot
                # prove --require-rollback, but must not fail a valid resume.
                continue
            current_complete += archive.name == invocation
            require(tables["attempt"][0]["attempt_id"] not in attempt_ids, "quarantined attempt ID is active")
            require(not ({row["child_attempt_id"] for row in tables["child_attempt"]} & active_children),
                    "quarantined child ID is active")
    require(not required or current_complete > 0,
            "--require-rollback needs a completed abandoned suffix attempt for this invocation")
    return archived


def check_outputs(root, last, program_steps, programs):
    best_root, postrun_root = root / "records/best_program", root / "records/postrun"
    best_files = set()
    for directory in best_root.glob("best_step_*"):
        match = re.fullmatch(r"best_step_(\d+)", directory.name)
        require(match is not None, f"invalid best directory: {directory}")
        step = int(match[1])
        metadata = _read(directory / f"best_metadata_step_{step}.json")
        require(step <= last and metadata["training_step"] == step and metadata["id"] in program_steps
                and program_steps[metadata["id"]] <= step, f"best output references abandoned/future program: {directory}")
        paths = list(directory.glob(f"best_program_step_{step}.*"))
        require(len(paths) == 1 and not paths[0].is_symlink(), f"ambiguous best program: {directory}")
        # TT ProgramDatabase is a full ledger: sampler eviction never deletes
        # its programs, so even historical best code must remain in this snapshot.
        require(metadata["id"] in programs and paths[0].read_text() == programs[metadata["id"]]["code"],
                f"best output differs from its committed program code: {directory}")
        best_files.add(paths[0].resolve())
    postrun_count = 0
    for path in postrun_root.rglob("*.json"):
        result = _read(path)
        require(isinstance(result.get("program_path"), str), f"unbound active postrun output: {path}")
        program = Path(result["program_path"])
        require(program.is_absolute() and program.resolve() in best_files
                and result.get("program_sha256") == "sha256:" + file_digest(program),
                f"postrun refers to abandoned/changed program: {path}")
        postrun_count += 1
    return len(best_files), postrun_count


def check(payload_path, require_rollback):
    require(payload_path.is_absolute(), "--payload must be an absolute resume payload path")
    payload = _read(payload_path)
    require(payload["payload_hash"] == json_digest({k: v for k, v in payload.items() if k != "payload_hash"}),
            "resume payload hash mismatch")
    require(Path(payload["paths"]["payload_path"]).resolve() == payload_path.resolve(), "payload path binding mismatch")
    resume, invocation = payload["resume"], payload["launch_run_id"]
    require(resume["schema_version"] == "tt_resume_invocation_v1"
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", invocation), "invalid resume invocation")
    manifest = load_checkpoint_manifest(resume["checkpoint_path"], verify_files=True)
    require((resume["checkpoint_sha256"], resume["rollout_id"], resume["source_launch_run_id"]) == (
        manifest["manifest_sha256"], manifest["rollout_id"], manifest["launch_run_id"]), "source checkpoint binding mismatch")
    root = Path(manifest["run_dir"])
    require(payload["paths"]["run_dir"] == str(root) and payload["run_identity"]["run_name"] == root.name,
            "resume payload belongs to another logical run")
    active = _read(root / "resume/active_invocation.json")
    require(active == {"invocation_id": invocation, "checkpoint_rollout_id": manifest["rollout_id"],
                       "evidence_sidecar": manifest["search_paths"]["evidence"]}, "payload is not the active invocation")
    source = _checkpoint_evidence(root, manifest["search_paths"]["evidence"], manifest["rollout_id"])
    require(source["evidence_enabled"] is True, "segment check requires execution evidence V2")
    target = payload["invariants"]["num_rollout"]
    period = resume_lambda_period(manifest, target)
    require(resume.get("lambda_period") == period, "resume payload changed original lambda period")
    require(source["run_registry"]["total_rollouts"] == manifest["total_rollouts"],
            "source evidence and checkpoint horizons disagree")
    # A checkout override can relocate the profile without changing its contents.
    methods = [{k: v for k, v in item["method"].items() if k != "profile_path"}
               for item in (manifest["origin_payload"], payload)]
    require(methods[0] == methods[1], "resume payload changed the checkpoint method")
    invocation_dir = root / "resume/invocations" / invocation
    ranks = check_training(root, manifest, invocation_dir, payload)
    sampler_digest = check_search(root, manifest, source, invocation_dir)
    registry, chosen, last = check_registry(root, source, invocation)
    prefixes = registry.get("checkpoint_prefixes", [])
    require(registry["total_rollouts"] == target and period == (prefixes[0][0] if prefixes else None),
            "registry disagrees with resume horizon or lambda period")
    latest = load_checkpoint_manifest(root / "resume/checkpoints" / f"rollout_{last:07d}/manifest.json", verify_files=True)
    require(latest["launch_run_id"] == invocation, "latest completed rollout is not committed by this invocation")
    require(latest["total_rollouts"] == target and latest["origin_payload"] == payload,
            "latest checkpoint disagrees with the active resume payload")
    if last + 1 < target:
        pause = _read(invocation_dir / "paused.json")
        require(pause == {"rollout_id": last, "manifest_path": str(root / "resume/checkpoints" /
                    f"rollout_{last:07d}/manifest.json"), "total_rollouts": target,
                    "reason": "checkpoint_validation_stop"}, "segment did not reach its explicit checkpoint stop")
    next_sidecar = _checkpoint_evidence(root, latest["search_paths"]["evidence"], last)
    require(next_sidecar["run_registry"] == registry, "current registry differs from latest committed boundary")
    _check_run_evidence(next_sidecar["run_evidence"], source["run_evidence"], registry, last)
    require(all(next_sidecar["insertion_indices"].get(sid) == index
                for sid, index in source["insertion_indices"].items()), "next checkpoint changed original insertion indices")
    children, program_steps = check_evidence(root, source, registry, chosen, invocation)
    programs = read_programs(root, latest)
    require(set(programs) <= set(program_steps), "latest database contains an abandoned/unrecorded program")
    archived = check_abandoned(root, source, registry, children, invocation, require_rollback)
    best, postrun = check_outputs(root, last, program_steps, programs)
    require(_read(root / EVIDENCE / "run_registry.json") == registry
            and _read(root / "resume/active_invocation.json") == active, "run changed during the segment check")
    return {"result": "CHECKPOINT_RESUME_SEGMENT_PASS", "host": socket.gethostname(),
            "run_dir": str(root), "invocation_id": invocation, "source_rollout_id": manifest["rollout_id"],
            "segment_first_rollout_id": manifest["rollout_id"] + 1, "segment_last_rollout_id": last,
            "matched_training_ranks": ranks, "restored_sampler_sha256": sampler_digest,
            "active_child_count": len(children), "quarantined_suffix_attempt_count": archived,
            "active_best_snapshots": best, "active_postrun_results": postrun,
            "scope": "artifact-backed resume segment only; not full-run or independent selector replay acceptance"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", required=True, type=Path, help="absolute resolved resume payload JSON")
    parser.add_argument("--require-rollback", action="store_true", help="require a quarantined old suffix in this invocation")
    args = parser.parse_args()
    try:
        require(args.payload.is_absolute(), "--payload must be an absolute resume payload path")
        run = Path(_read(args.payload)["paths"]["run_dir"])
        # Do not create a lock file or allow writers to race this read-only audit.
        with (run.parent / ".tt_run_locks" / f"{run.name}.lock").open("rb") as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise CheckpointError("run is still locked by its writer; wait for job exit") from exc
            result = check(args.payload, args.require_rollback)
    except (CheckpointError, OSError, EOFError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"result": "CHECKPOINT_RESUME_SEGMENT_FAIL", "error": str(exc)}, sort_keys=True))
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
