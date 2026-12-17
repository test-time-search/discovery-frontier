"""Publish a self-contained viewer for an already-derived search-tree bundle."""

from __future__ import annotations

import html
import json
import re
import tempfile
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlsplit

from .search_tree_frontier import derive_frontier_events


SNAPSHOT_DETAILS = ("candidate_details", "state_observations", "selection_details", "memberships")
ROLLOUT_DETAILS = ("bundles", "method_details", "puct_decisions")
NODE_DETAILS = ("evidence_refs", "code_hash", "construction_hash", "construction_length", "state_fact")
SCORE_DISPLAY_SOURCE = Path(__file__).with_name("search_tree_scores.json")


def _partition_bundle(bundle: dict) -> tuple[dict, list[tuple[str, dict]]]:
    """Index evidence and embed the shared frontier facts for presentation."""
    runs = []
    chunks = []
    score_displays = {}
    for task in json.loads(SCORE_DISPLAY_SOURCE.read_text(encoding="utf-8")):
        display = {key: task[key] for key in ("decimals", "scale", "unit")}
        score_displays[task["id"]] = display
        if "evidence_id" in task:
            score_displays[task["evidence_id"]] = display
    for run_index, run in enumerate(bundle["runs"]):
        buckets = defaultdict(lambda: {"offspring": [], "snapshots": {}, "rollout": {}, "nodes": {}})
        core = dict(run)
        if run.get("task", {}).get("direction") in {"minimize", "maximize"}:
            core["_frontier"] = derive_frontier_events(run)
        performance_rows = {row["rollout_id"]: row for row in core.get("_frontier", {}).get("rollouts", [])}
        task_id = run.get("task", {}).get("task_id")
        if task_id in score_displays:
            core["_score_display"] = dict(score_displays[task_id])
        offspring_index = defaultdict(list)
        children_by_id = {}
        by_rollout = defaultdict(list)
        for child in run.get("offspring", []):
            by_rollout[child["rollout_id"]].append(child)
            children_by_id[child["child_attempt_id"]] = child
        for rid, children in sorted(by_rollout.items()):
            children = sorted(children, key=lambda child: str(child["child_attempt_id"]))
            buckets[rid]["offspring"] = children
            for index, child in enumerate(children):
                offspring_index[child["parent_state_id"]].append([rid, index])
        if "offspring" in run:
            core.pop("offspring")
            core["_offspring_index"] = dict(offspring_index)
        if "nodes" in run:
            core["nodes"] = []
            for node in run["nodes"]:
                details = {key: node[key] for key in NODE_DETAILS if key in node}
                projected = {key: value for key, value in node.items() if key not in NODE_DETAILS}
                if details:
                    rid = node.get("first_seen_rollout", -1)
                    buckets[rid]["nodes"][node["state_id"]] = details
                    projected["_detail_rollout"] = rid
                core["nodes"].append(projected)
        if "snapshots" in run:
            core["snapshots"] = []
            for snapshot in run["snapshots"]:
                details = {key: snapshot[key] for key in SNAPSHOT_DETAILS if key in snapshot}
                if details:
                    buckets[snapshot["rollout_id"]]["snapshots"][snapshot["phase"]] = details
                core["snapshots"].append({key: value for key, value in snapshot.items() if key not in SNAPSHOT_DETAILS})
        if "rollouts" in run:
            core["rollouts"] = []
            node_ids = {node["state_id"] for node in run.get("nodes", [])}
            best_child_ids = {cid for row in run["rollouts"] for cid in row.get("best_child_ids", [])}
            core["_best_child_refs"] = {
                cid: {key: children_by_id[cid].get(key)
                      for key in ("child_state_id", "parent_state_id", "rollout_id")}
                for cid in sorted(best_child_ids & children_by_id.keys())
            }
            for row in run["rollouts"]:
                projected = {key: value for key, value in row.items() if key not in ROLLOUT_DETAILS}
                # Cached normalized rows may predate baseline-completeness
                # checks. All score panels and comparison endpoints must use
                # the same shared all-valid frontier as selection-input views.
                performance = performance_rows.get(row["rollout_id"])
                if performance is not None:
                    projected.update(raw_best=performance["raw_best"],
                                     best_so_far=performance["best_so_far"],
                                     breakthrough_gain=performance["frontier_gain"])
                details = {key: row[key] for key in ROLLOUT_DETAILS if key in row}
                if details:
                    buckets[row["rollout_id"]]["rollout"] = details
                best = [children_by_id[cid] for cid in row.get("best_child_ids", []) if cid in children_by_id]
                projected["_best_parent_ids"] = list(dict.fromkeys(child["parent_state_id"] for child in best))
                projected["_best_child_state_ids"] = list(dict.fromkeys(child["child_state_id"] for child in best if child.get("child_state_id") in node_ids))
                projected["_best_parent_fallback"] = any(child.get("child_state_id") not in node_ids for child in best)
                core["rollouts"].append(projected)
        if buckets:
            core["_detail_chunks"] = {}
            for rid, chunk in sorted(buckets.items()):
                chunk_id = f"search-tree-detail-r{run_index}-b{rid}"
                core["_detail_chunks"][str(rid)] = chunk_id
                phases = list(chunk["snapshots"].values())
                # Both phases frequently carry the same attested candidate and
                # selection rows. Store identical fields once within this chunk.
                shared = {}
                if len(phases) > 1:
                    for key in SNAPSHOT_DETAILS:
                        if all(key in phase for phase in phases) and all(phase[key] == phases[0][key] for phase in phases[1:]):
                            shared[key] = phases[0][key]
                            for phase in phases:
                                phase.pop(key)
                chunk["shared_snapshot"] = shared
                chunks.append((chunk_id, chunk))
        runs.append(core)
    return {**bundle, "runs": runs}, chunks


def _write_json(stream, value) -> None:
    """Encode and escape in bounded buffers, without a second large JSON copy."""
    encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    pieces = []
    size = 0
    for piece in encoder.iterencode(value):
        pieces.append(piece)
        size += len(piece)
        if size >= 65536:
            _write_escaped(stream, "".join(pieces))
            pieces, size = [], 0
    if pieces:
        _write_escaped(stream, "".join(pieces))


def _write_escaped(stream, value: str) -> None:
    # application/json is also an HTML raw-text element, so escape its end tag.
    for character, escaped in (("&", "\\u0026"), ("<", "\\u003c"), (">", "\\u003e"), ("\u2028", "\\u2028"), ("\u2029", "\\u2029")):
        value = value.replace(character, escaped)
    stream.write(value)


def _navigation_html(navigation: list[tuple[str, str]] | None) -> str:
    links = []
    for label, href in navigation or []:
        parsed = urlsplit(href)
        if (not parsed.path or parsed.scheme or parsed.netloc or href.startswith(("/", "\\"))
                or "\\" in href or any(ord(character) < 32 for character in href)):
            raise ValueError("search-tree navigation requires local relative links")
        links.append(f'<a href="{html.escape(href, quote=True)}">{html.escape(label)}</a>')
    if not links:
        return ""
    return '<nav class="dashboard-navigation" aria-label="Dashboard">' + "".join(links) + "</nav>"


def _validate_viewer_catalog(bundle: dict, catalog: dict | None) -> None:
    if catalog is None:
        return
    if (len(bundle["runs"]) != 1 or not isinstance(catalog, dict)
            or catalog.get("schema_version") != "search_tree_viewer_catalog_v1"
            or not isinstance(catalog.get("task_id"), str) or not catalog["task_id"]
            or not isinstance(catalog.get("models"), list) or not catalog["models"]
            or not isinstance(catalog.get("runs"), list) or not catalog["runs"]):
        raise ValueError("invalid search-tree viewer catalog")
    models = {}
    for model in catalog["models"]:
        if (not isinstance(model, dict)
                or any(not isinstance(model.get(key), str) or not model[key] for key in ("id", "label"))
                or model["id"] in models):
            raise ValueError("invalid or duplicate viewer catalog model")
        models[model["id"]] = model["label"]
    ids = set()
    for row in catalog["runs"]:
        if (not isinstance(row, dict)
                or any(not isinstance(row.get(key), str) or not row[key]
                       for key in ("run_id", "model_id", "model_label", "task_id", "task_label", "method", "replicate", "label", "href"))
                or row["run_id"] in ids):
            raise ValueError("invalid or duplicate viewer catalog run")
        if row["model_id"] not in models or row["model_label"] != models[row["model_id"]]:
            raise ValueError("viewer catalog run model does not match the model directory")
        _navigation_html([(row["label"], row["href"])])
        ids.add(row["run_id"])
    current = catalog.get("current_run_id")
    if (not isinstance(current, str) or current not in ids
            or current not in {run.get("run_id") for run in bundle["runs"]}):
        raise ValueError("viewer catalog current run does not match the bundle")
    current_row = next(row for row in catalog["runs"] if row["run_id"] == current)
    if current_row["task_id"] != catalog["task_id"]:
        raise ValueError("viewer catalog current task does not match the current run")
    if catalog.get("current_model_id") != current_row["model_id"]:
        raise ValueError("viewer catalog current model does not match the current run")


def write_html(bundle: dict, out_path: Path, *, navigation: list[tuple[str, str]] | None = None,
               viewer_catalog: dict | None = None, split_data: bool = False) -> None:
    """Render the canonical view bundle and local assets without external I/O.

    This renderer owns presentation only.  Metrics, selection decisions and
    comparison eligibility must already be present in ``bundle``.
    Optional navigation pairs and a cross-task viewer catalog contain local relative links.
    Set split_data for a web page with adjacent, on-demand static data files.
    """
    if bundle.get("schema_version") != "search_tree_view_v1":
        raise ValueError("unsupported search-tree view schema")
    if not isinstance(bundle.get("runs"), list):
        raise ValueError("search-tree view bundle must contain runs")
    _validate_viewer_catalog(bundle, viewer_catalog)
    assets = Path(__file__).parent
    style = (assets / "search_tree_viewer.css").read_text(encoding="utf-8")
    script = (assets / "search_tree_viewer.js").read_text(encoding="utf-8")
    core, chunks = _partition_bundle(bundle)
    title = html.escape(str(bundle.get("title") or "Search tree · V2 evidence"))
    document = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; connect-src 'none'; base-uri 'none'; form-action 'none'">
<title>__TITLE__</title><style>__STYLE__</style></head>
<body><header class="app-header"><div><span class="eyebrow">SEARCH TREE / V2 EVIDENCE</span>
<h1>Search Tree Viewer</h1></div><div id="bundle-status" class="header-status"></div></header>
__NAVIGATION__
<main class="workspace"><aside class="controls" aria-label="View options">
<label>Model<select id="model-select"></select></label>
<label>Experiment<select id="experiment-select"></select></label>
<label>Run<select id="run-select"></select></label>
<div id="run-context" class="context"></div>
<div class="control-section"><label>Rollout<select id="rollout-select"></select></label>
<div class="range-row"><button id="previous-rollout" aria-label="Previous rollout" aria-keyshortcuts="ArrowLeft" title="Previous rollout (Left arrow)">←</button>
<input id="rollout-range" type="range" min="0" max="0" value="0" aria-label="Rollout">
<button id="next-rollout" aria-label="Next rollout" aria-keyshortcuts="ArrowRight" title="Next rollout (Right arrow)">→</button></div>
<label>Snapshot phase<select id="phase-select"></select></label></div>
<fieldset class="control-section"><legend>Visible nodes</legend>
<label class="check"><input id="layer-history" type="checkbox">Generated state history</label>
<label class="check"><input id="layer-ancestors" type="checkbox" checked>Show ancestor paths</label></fieldset>
<fieldset class="control-section"><legend>Highlights</legend>
<label class="check"><input id="layer-pool" type="checkbox" checked>Highlight candidate pool</label>
<label class="check"><input id="layer-selected" type="checkbox" checked>Highlight selected parents</label>
<label class="check"><input id="layer-best" type="checkbox" checked>Highlight admitted best path</label>
<div class="muted">Highlights do not change which states are shown.</div></fieldset>
<div class="control-section"><label>Background node limit<select id="node-limit">
<option value="300">300</option><option value="800" selected>800</option><option value="1600">1600</option><option value="4000">4000</option>
</select></label><label>Background depth<input id="depth-limit" type="range" min="0" max="1" value="1"></label>
<div id="depth-caption" class="muted"></div>
<button id="expand-tree" class="secondary">Expand background</button></div>
<div class="control-section"><label>Search state / program ID<input id="node-search" type="search" placeholder="Enter an ID and press Enter"></label>
<div id="search-result" role="status" class="muted"></div></div>
<div id="capabilities" class="control-section"></div>
<div class="offline-note">Data and scripts are embedded for offline viewing. All metrics come from precomputed evidence.</div>
</aside><section class="center-column">
<section id="metric-strip" class="metric-strip" aria-label="Current rollout metrics"></section>
<section class="canvas-panel"><div class="canvas-toolbar"><div id="snapshot-label"></div>
<div class="button-row"><button id="fit-tree">Fit</button><button id="zoom-out" aria-label="Zoom out">−</button>
<button id="zoom-in" aria-label="Zoom in">＋</button><button id="find-best">Find admitted best path</button></div></div>
<div class="canvas-wrap"><canvas id="tree-canvas" tabindex="0" aria-label="Search tree: drag to pan, scroll to zoom, and click a node for details"></canvas>
<div id="canvas-empty" class="canvas-empty" hidden></div><div id="node-tooltip" class="node-tooltip" hidden></div></div>
<div class="canvas-footer"><div id="display-count" role="status"></div><div class="legend">
<span title="Initial states use a diamond unless they are current best"><i class="bootstrap"></i>initial</span><span><i class="retained"></i>state</span>
<span><i class="pool"></i>pool</span><span title="An outer ring marks selected parents, including current-best stars"><i class="selected"></i>selected</span>
<span><i class="best"></i>admitted best path</span><span title="Best historically admitted states at this phase; ties share a purple star; an outer ring indicates selection"><b class="current-best-symbol" aria-hidden="true">★</b>best admitted</span><span><i class="unknown"></i>lineage only</span></div></div></section>
<div id="trajectory-status" class="caption" role="status"></div>
<section class="lower-panels"><section class="information-card"><h2>Rollout records</h2><div id="rollout-facts"></div></section>
<section class="information-card"><h2>Same-task comparison over shared rollouts</h2><div id="comparison-panel"></div></section></section>
</section><aside class="details" aria-label="Node and offspring details"><div class="details-heading"><h2>Node details</h2><button id="clear-selection" class="secondary">Clear</button></div>
<div id="node-details"><p class="muted">Click a tree node to inspect ancestors, offspring, and V2 references.</p></div></aside></main>
<script id="search-tree-bundle" type="application/json">__PAYLOAD__</script>
__DETAIL_CHUNKS__
__VIEWER_CATALOG__<script>__SCRIPT__</script></body></html>"""
    # Substitute once: neither titles nor evidence can introduce template keys.
    replacements = {"__TITLE__": title, "__STYLE__": style, "__SCRIPT__": script, "__NAVIGATION__": _navigation_html(navigation)}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if split_data:
        from .search_tree_web_assets import write_web_assets
        core = write_web_assets(out_path, core, chunks)
        chunks = ()
        # Single-file exports do not need the sharded-data loader.
        replacements["__SCRIPT__"] = (assets / "search_tree_static.js").read_text(encoding="utf-8") + "\n" + script
        # The packaged viewer reads only its own static data scripts. The
        # inline single-file viewer keeps its existing, stricter default.
        document = document.replace("script-src 'unsafe-inline'", "script-src 'self' file: 'unsafe-inline'")
        document = document.replace("Data and scripts are embedded for offline viewing.",
                                    "Node details load when selected. Keep the adjacent tree-data folder for offline viewing.")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=out_path.parent, prefix=".search-tree-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            start = 0
            for match in re.finditer(r"__TITLE__|__STYLE__|__SCRIPT__|__NAVIGATION__|__PAYLOAD__|__DETAIL_CHUNKS__|__VIEWER_CATALOG__", document):
                stream.write(document[start:match.start()])
                marker = match[0]
                if marker == "__PAYLOAD__":
                    _write_json(stream, core)
                elif marker == "__VIEWER_CATALOG__":
                    if viewer_catalog is not None:
                        stream.write('<script id="search-tree-viewer-catalog" type="application/json">')
                        _write_json(stream, viewer_catalog)
                        stream.write("</script>\n")
                elif marker == "__DETAIL_CHUNKS__":
                    for chunk_id, chunk in chunks:
                        stream.write(f'<script id="{html.escape(chunk_id, quote=True)}" type="application/json">')
                        _write_json(stream, chunk)
                        stream.write("</script>\n")
                else:
                    stream.write(replacements[marker])
                start = match.end()
            stream.write(document[start:])
        temporary.replace(out_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
