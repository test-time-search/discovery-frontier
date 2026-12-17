"""Write static, independently compressed resources for the search-tree viewer."""
from __future__ import annotations

import base64
import gzip
import hashlib
import json
import tempfile
from pathlib import Path


OFFSPRING_BLOCK_SIZE = 64


def _write_asset(directory: Path, kind: str, value: object) -> str:
    raw = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    compressed = gzip.compress(raw, compresslevel=6, mtime=0)
    # Classic scripts can load adjacent resources over file:// as well as HTTP.
    # The payload is data only; evaluated programs never become script source.
    payload = b'document.currentScript.treeData="' + base64.b64encode(compressed) + b'";\n'
    digest = hashlib.sha256(payload).hexdigest()[:20]
    target = directory / f"{kind}-{digest}.js"
    if not target.exists():
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
                tmp = Path(stream.name)
                stream.write(payload)
            tmp.chmod(0o644)
            tmp.replace(target)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
    return f"{directory.name}/{target.name}"


def _pack_structure(run: dict, chunks: dict) -> None:
    # Use ordinals on the wire, while preserving the viewer's original node
    # order, UUID lookup, lineage paths, and snapshot membership exactly.
    ids = sorted(node["state_id"] for node in run.get("nodes", ()))
    index = {state_id: i for i, state_id in enumerate(ids)}

    def compact(value):
        return index.get(value, value)

    # Children from a single parent occupy contiguous spans in the
    # rollout-local index. Keep the exact ordering for sparse spans too.
    if "_offspring_index" in run:
        ranges = {}
        for parent, entries in run.pop("_offspring_index").items():
            spans = []
            for rid, slot in entries:
                if spans and spans[-1][0] == rid and spans[-1][1] + spans[-1][2] == slot:
                    spans[-1][2] += 1
                else:
                    spans.append([rid, slot, 1])
            ranges[parent] = spans
        run["_offspring_ranges"] = ranges
    run["_state_ids"] = ids
    for node in run.get("nodes", ()):
        if "last_evidence_ref" in node and "_detail_rollout" in node:
            fields = chunks[run["_detail_chunks"][str(node["_detail_rollout"])]]["nodes"][node["state_id"]]
            fields["last_evidence_ref"] = node.pop("last_evidence_ref")
        for field in ("state_id", "parent_state_id"):
            if field in node:
                node[field] = compact(node[field])
        if isinstance(node.get("historical_lineage_path"), list):
            node["historical_lineage_path"] = [compact(x) for x in node["historical_lineage_path"]]
    run["edges"] = [
        {**edge, "parent_state_id": compact(edge["parent_state_id"]), "child_state_id": compact(edge["child_state_id"])}
        for edge in run.get("edges", ())
    ]
    previous = set()
    for snapshot in run.get("snapshots", ()):
        for key in ("node_ids", "pool_ids", "candidate_ids", "selected_ids"):
            if key in snapshot:
                snapshot[key] = [compact(x) for x in snapshot[key]]
        if "historical_node_ids" not in snapshot:
            continue
        encoded = [compact(x) for x in snapshot["historical_node_ids"]]
        current = set(encoded)
        if all(isinstance(x, int) for x in encoded) and encoded == sorted(current):
            snapshot["_history_delta"] = [sorted(previous - current), sorted(current - previous)]
            del snapshot["historical_node_ids"]
        else:
            snapshot["historical_node_ids"] = encoded
        previous = current if all(isinstance(x, int) for x in encoded) else set()


def write_web_assets(out_path: Path, core: dict, chunks: list[tuple[str, dict]]) -> dict:
    """Externalize a freshly partitioned bundle. Keep published HTML references immutable."""
    directory = out_path.parent / "tree-data"
    directory.mkdir(parents=True, exist_ok=True)
    by_id = dict(chunks)
    for run in core["runs"]:
        # Guards hover against accidentally loading large node and snapshot
        # records. Only the phase-specific score overrides are needed there.
        nodes = {node["state_id"]: node for node in run.get("nodes", ())}
        for snap in run.get("snapshots", ()):
            chunk_id = run.get("_detail_chunks", {}).get(str(snap["rollout_id"]))
            if not chunk_id:
                continue
            chunk = by_id[chunk_id]
            observations = {**chunk["shared_snapshot"], **chunk["snapshots"].get(snap["phase"], {})}.get("state_observations", ())
            overrides = {row["state_id"]: row["raw_score"] for row in observations if "raw_score" in row
                         and row["raw_score"] != nodes.get(row["state_id"], {}).get("raw_score")}
            if overrides:
                snap["_hover_scores"] = overrides
        _pack_structure(run, by_id)
        run["_web_offspring_block_size"] = OFFSPRING_BLOCK_SIZE
        parts = {}
        for rid, name in run.get("_detail_chunks", {}).items():
            chunk = by_id[name]
            group = {}
            context = {k: chunk[k] for k in ("snapshots", "shared_snapshot", "rollout")}
            if any(context.values()):
                group["context"] = _write_asset(directory, f"context-{rid}", context)
            if chunk["nodes"]:
                group["nodes"] = _write_asset(directory, f"nodes-{rid}", chunk["nodes"])
            children = chunk["offspring"]
            # A page shows 12 attempts; retrieve only the nearby slices.
            if children:
                group["offspring"] = [
                    _write_asset(directory, f"offspring-{rid}-{i // OFFSPRING_BLOCK_SIZE}", children[i:i + OFFSPRING_BLOCK_SIZE])
                    for i in range(0, len(children), OFFSPRING_BLOCK_SIZE)
                ]
            parts[rid] = group
        run["_web_parts"] = parts
    return {"schema_version": "search_tree_static_v1", "structure": _write_asset(directory, "structure", core)}
