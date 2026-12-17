from __future__ import annotations

import json
import re
import shutil
import subprocess
from copy import deepcopy
from pathlib import Path

import pytest

from tools.tt_canonical_selector.search_tree_html import _partition_bundle, write_html
from tools.tt_canonical_selector.search_tree_frontier import derive_frontier_events


VIEWER = Path(__file__).resolve().parents[1] / "tools/tt_canonical_selector/search_tree_viewer.js"


def test_html_is_self_contained_and_escapes_evidence(tmp_path: Path) -> None:
    hostile = '</script><img src=x onerror="alert(1)">&\u2028\u2029'
    bundle = {
        "schema_version": "search_tree_view_v1",
        "tool_version": "1",
        "title": "__SCRIPT__ " + hostile,
        "runs": [{"run_id": hostile, "label": hostile, "nodes": []}],
        "comparison": {"eligible": False, "reason": hostile},
    }
    path = tmp_path / "nested" / "viewer.html"
    write_html(bundle, path)
    document = path.read_text(encoding="utf-8")
    payload = re.search(r'<script id="search-tree-bundle" type="application/json">(.*?)</script>', document, re.S)
    assert payload is not None
    assert json.loads(payload[1]) == bundle
    assert "</script>" not in payload[1]
    assert "<img" not in document
    assert "__SCRIPT__ &lt;/script&gt;" in document
    assert len(re.findall(r"<script\b", document)) == 2
    assert not re.search(r"<(?:script|link)\b[^>]*(?:src|href)=", document)
    assert "connect-src 'none'" in document
    assert '<html lang="en">' in document
    assert '<nav ' not in document
    assert "canvas" in document
    assert "innerHTML" not in VIEWER.read_text(encoding="utf-8")


def test_html_escapes_optional_dashboard_navigation(tmp_path: Path) -> None:
    bundle = {"schema_version": "search_tree_view_v1", "runs": []}
    path = tmp_path / "viewer.html"
    write_html(bundle, path, navigation=[
        ("Search Tree", "../../current_search_tree.html"),
        ('Leaderboard <check> & "review"', '../../leaderboard.html?note="hello"&page=1'),
        ("Experiment Figures", "../../current_experiment_figures.html"),
    ])
    document = path.read_text(encoding="utf-8")
    assert '<nav class="dashboard-navigation" aria-label="Dashboard">' in document
    assert '<a href="../../current_search_tree.html">Search Tree</a>' in document
    assert 'href="../../leaderboard.html?note=&quot;hello&quot;&amp;page=1"' in document
    assert 'Leaderboard &lt;check&gt; &amp; &quot;review&quot;' in document
    assert '<a href="../../current_experiment_figures.html">Experiment Figures</a>' in document
    assert "connect-src 'none'" in document


@pytest.mark.parametrize("href", ["https://example.org", "//example.org", "javascript:alert(1)", "/absolute.html", "\\\\example.org", "../\\example.org", "\nrelative.html"])
def test_html_rejects_nonlocal_navigation(tmp_path: Path, href: str) -> None:
    path = tmp_path / "viewer.html"
    with pytest.raises(ValueError, match="local relative links"):
        write_html({"schema_version": "search_tree_view_v1", "runs": []}, path, navigation=[("Link", href)])
    assert not path.exists()


@pytest.mark.parametrize("bundle", [{}, {"schema_version": "other", "runs": []}, {"schema_version": "search_tree_view_v1", "runs": {}}])
def test_html_rejects_unsupported_bundle_without_output(tmp_path: Path, bundle: dict) -> None:
    path = tmp_path / "viewer.html"
    with pytest.raises(ValueError):
        write_html(bundle, path)
    assert not path.exists()


def test_html_rejects_nonfinite_data(tmp_path: Path) -> None:
    path = tmp_path / "viewer.html"
    with pytest.raises(ValueError):
        write_html({"schema_version": "search_tree_view_v1", "runs": [], "value": float("nan")}, path)
    assert not path.exists()


def _node_eval(expression: str, payload: dict | None = None):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is unavailable for the pure viewer projection test")
    script = "const view=require(process.argv[1]);const data=JSON.parse(require('fs').readFileSync(0,'utf8'));" + expression
    payload = deepcopy(payload or {})
    run = payload.get("run")
    if isinstance(run, dict) and run.get("task", {}).get("direction") in {"minimize", "maximize"} and "_frontier" not in run:
        run["_frontier"] = derive_frontier_events(run)
    result = subprocess.run(
        [node, "-e", script, str(VIEWER)],
        input=json.dumps(payload or {}),
        check=True, capture_output=True, text=True, timeout=20,
    )
    return json.loads(result.stdout)


def _run_fixture() -> dict:
    root = {"state_id": "root", "parent_state_id": None, "role": "initial", "first_seen_rollout": 0, "inserted": False, "historical_lineage_path": ["root"], "x": 0, "y": 0}
    nodes = [root, *[
        {"state_id": f"child-{index}", "parent_state_id": "root", "role": "generated", "first_seen_rollout": 0, "inserted": True, "historical_lineage_path": ["root", f"child-{index}"], "x": index, "y": 1}
        for index in range(1000)
    ]]
    return {
        "run_id": "run", "nodes": nodes, "task": {"direction": "maximize"},
        "initial_baseline": {"status": "available", "value": 0.0, "state_ids": ["root"]},
        "edges": [{"parent_state_id": "root", "child_state_id": row["state_id"], "rollout_id": 0} for row in nodes[1:]],
        "offspring": [{"child_attempt_id": "best-attempt", "child_state_id": "child-999", "parent_state_id": "root", "rollout_id": 0,
                       "raw_score": 1, "evaluation_completed": True, "correctness": True, "infra_excluded": False, "inserted": True}],
        "rollouts": [{"rollout_id": 0, "best_child_ids": ["best-attempt"]}],
    }


def test_large_tree_folding_preserves_selected_best_and_focus_paths() -> None:
    run = _run_fixture()
    payload = {
        "run": run,
        "snapshot": {"rollout_id": 0, "phase": "attempt_final", "node_ids": [row["state_id"] for row in run["nodes"]], "selected_ids": ["child-998"], "pool_ids": []},
        "options": {"history": False, "ancestors": True, "limit": 3, "depth": 0, "focusId": "child-997"},
    }
    result = _node_eval("const r=view.computeView(data.run,data.snapshot,data.options);console.log(JSON.stringify({ids:r.nodes.map(n=>n.state_id),total:r.eligibleCount,folded:r.foldedCount,edges:r.edges.length}));", payload)
    assert set(result["ids"]) == {"root", "child-997", "child-998", "child-999"}
    assert result["total"] == 1001
    assert result["folded"] == 997
    assert result["edges"] == 3


def test_history_does_not_show_future_or_invent_rejected_states() -> None:
    run = _run_fixture()
    run["nodes"].append({"state_id": "future", "role": "generated", "first_seen_rollout": 2, "inserted": True, "historical_lineage_path": ["root", "future"], "parent_state_id": "root"})
    run["offspring"][0].update(child_state_id="unretained-proposal", inserted=False)
    result = _node_eval("const r=view.computeView(data.run,{rollout_id:0,node_ids:['root'],selected_ids:[]},{history:true,ancestors:true,limit:2000,depth:10,focusId:'future'});console.log(JSON.stringify({ids:r.nodes.map(n=>n.state_id),best:[...r.bestPath],parentFallback:r.bestParentFallback}));", {"run": run})
    assert "future" not in result["ids"]
    assert "unretained-proposal" not in result["ids"]
    assert result["best"] == ["root"]
    assert result["parentFallback"] is False


def test_comparison_uses_server_eligibility_without_inference() -> None:
    result = _node_eval("console.log(JSON.stringify([view.comparisonForRun(data,{run_id:'a'}),view.comparisonForRun(data,{run_id:'other'}),view.format(null),view.format(0)]));", {
        "comparison": {"eligible": True, "groups": [{"eligible": False, "reason": "direction_unknown", "run_ids": ["a", "b"]}]},
    })
    assert result[0] == {"eligible": False, "reason": "direction_unknown", "run_ids": ["a", "b"]}
    assert result[1]["eligible"] is False
    assert result[2:] == ["Unavailable", "0"]


def test_initial_view_requires_recorded_rollout_and_phase() -> None:
    result = _node_eval(
        "console.log(JSON.stringify(data.requests.map(request=>view.initialViewForRun(data.run,request))));",
        {
            "run": {"rollouts": [{"rollout_id": 0}, {"rollout_id": 49}], "snapshots": [
                {"rollout_id": 0, "phase": "selection_input"},
                {"rollout_id": 49, "phase": "attempt_final"},
            ]},
            "requests": [None, {"rollout_id": 49, "phase": "attempt_final"},
                         {"rollout_id": 49, "phase": "missing"},
                         {"rollout_id": 50, "phase": "attempt_final"}],
        },
    )
    assert result == [None, {"rollout_id": 49, "phase": "attempt_final"}, None, None]


def test_selection_input_keeps_new_best_out_of_history_and_focus() -> None:
    run = _run_fixture()
    result = _node_eval(
        "const r=view.computeView(data.run,{rollout_id:0,phase:'selection_input',node_ids:['root'],selected_ids:['root']},{history:true,ancestors:true,limit:2000,depth:10,focusId:'child-999'});console.log(JSON.stringify({ids:r.nodes.map(n=>n.state_id),best:[...r.bestPath],deferred:r.deferredBest}));",
        {"run": run},
    )
    assert result == {"ids": ["root"], "best": ["root"], "deferred": False}


def test_selection_incumbent_never_borrows_current_rollout_outcomes() -> None:
    result = _node_eval(
        "const known={initial_baseline:{status:'available',value:0,state_ids:['initial']},rollouts:["
        "{rollout_id:0,best_so_far:3,best_state_ids:['past'],best_child_ids:['past-attempt']},"
        "{rollout_id:1,best_so_far:9,best_state_ids:['future'],best_child_ids:['future-attempt']}]};"
        "known._frontier={rollouts:known.rollouts,events:[{kind:'baseline',rollout_id:-1,value:0,tied_state_ids:['initial'],"
        "representative_state_id:'initial',representative_child_id:null,representative_status:'available',locations_complete:true}],"
        "performance_events:[{kind:'baseline',rollout_id:-1,value:0}]};"
        "const unknown={...known,_frontier:{...known._frontier,events:[],performance_events:[]}};"
        "const partial={...known,initial_baseline:{...known.initial_baseline,missing_state_ids:['unscored']},_frontier:{events:[],performance_events:[]}};"
        "known.initial_baseline={status:'available',value:99,state_ids:['future']};"
        "console.log(JSON.stringify([view.selectionIncumbent(known,0),view.selectionIncumbent(known,1),"
        "view.selectionIncumbent(unknown,0),view.selectionIncumbent({rollouts:[known.rollouts[1]]},1),"
        "view.selectionIncumbent(partial,0)]));",
    )
    assert result[0] == {"best_so_far": 0, "admitted_best_so_far": 0, "best_state_ids": ["initial"], "best_child_ids": [],
                         "representative_state_id": "initial", "representative_child_id": None,
                         "representative_status": "available", "locations_complete": True}
    assert result[1]["best_state_ids"] == ["past"]
    assert result[1]["best_so_far"] == 3
    assert all(row["best_so_far"] is None and row["best_state_ids"] == [] for row in result[2:])


def test_selection_view_highlights_prior_incumbent_only() -> None:
    run = _run_fixture()
    run["nodes"].append({"state_id": "future-winner", "role": "generated", "first_seen_rollout": 1,
                         "inserted": True, "historical_lineage_path": ["root", "future-winner"]})
    run["rollouts"] = [{"rollout_id": 0, "best_so_far": 3, "best_state_ids": ["child-1"]},
                       {"rollout_id": 1, "best_so_far": 9, "best_state_ids": ["future-winner"]}]
    run["offspring"][0].update(child_state_id="child-1", raw_score=3)
    run["offspring"].append({**run["offspring"][0], "child_attempt_id": "future-attempt", "child_state_id": "future-winner", "raw_score": 9, "rollout_id": 1})
    result = _node_eval(
        "const r=view.computeView(data.run,{rollout_id:1,phase:'selection_input',node_ids:['root'],selected_ids:['root']},"
        "{history:true,ancestors:true,limit:300,depth:10});console.log(JSON.stringify({best:[...r.bestPath],value:r.incumbent.best_so_far}));",
        {"run": run},
    )
    assert result == {"best": ["child-1", "root"], "value": 3}


@pytest.mark.parametrize("chunked", [False, True])
def test_selection_offspring_only_contains_completed_previous_rollouts(chunked) -> None:
    run = {"_offspring_index": {"parent": [[0, 0], [1, 0]]}} if chunked else {"offspring": [
        {"parent_state_id": "parent", "rollout_id": rid, "child_attempt_id": f"c{rid}"} for rid in [0, 1]
    ]}
    result = _node_eval(
        "console.log(JSON.stringify([[0,'selection_input'],[1,'selection_input'],[1,'attempt_final']]"
        ".map(([rid,phase])=>view.offspringEntries(data.run,'parent',rid,phase).length)));",
        {"run": run},
    )
    assert result == [0, 1, 2]


@pytest.mark.parametrize("limit", [3, 300])
def test_history_keeps_current_archive_sample_and_pool_under_budget(limit) -> None:
    run = _run_fixture()
    result = _node_eval(
        "const snapshot={rollout_id:0,phase:'attempt_final',node_ids:['root',...Array.from({length:30},(_,i)=>'child-'+i)],"
        "pool_ids:['child-998'],selected_ids:['child-997']};"
        "const options={ancestors:true,depth:10,limit:data.limit};"
        "const base=view.computeView(data.run,snapshot,{...options,history:false});"
        "const history=view.computeView(data.run,snapshot,{...options,history:true});"
        "const shallow=view.computeView(data.run,snapshot,{...options,history:true,depth:0});"
        "console.log(JSON.stringify({base:base.nodes.map(n=>n.state_id),history:history.nodes.map(n=>n.state_id),shallow:shallow.nodes.map(n=>n.state_id)}));",
        {"run": run, "limit": limit},
    )
    assert set(result["base"]) <= set(result["history"])
    assert {"root", "child-997", "child-998", "child-999"} <= set(result["shallow"])
    assert len(result["history"]) <= limit + 4


def _expansion_fixture() -> tuple[dict, dict, set[str]]:
    run = _run_fixture()
    for index in range(1000, 5000):
        parent = f"child-{index % 1000}" if index % 2 else "root"
        path = ["root", parent, f"child-{index}"] if parent != "root" else ["root", f"child-{index}"]
        run["nodes"].append({
            "state_id": f"child-{index}", "parent_state_id": parent, "role": "generated",
            "first_seen_rollout": 0, "state_evidenced": True, "inserted": True,
            "historical_lineage_path": path, "x": index, "y": len(path) - 1,
        })
    protected = {"root"}
    for index, role in enumerate(("pool", "selected", "best", "focus")):
        parent, leaf = f"{role}-parent", f"{role}-leaf"
        protected.update((parent, leaf))
        for state_id, parent_id, path in ((parent, "root", ["root", parent]),
                                         (leaf, parent, ["root", parent, leaf])):
            run["nodes"].append({
                "state_id": state_id, "parent_state_id": parent_id, "role": "generated",
                "first_seen_rollout": 0, "state_evidenced": True, "inserted": True,
                "historical_lineage_path": path, "x": 5000 + index, "y": len(path) - 1,
            })
    historical_ids = [node["state_id"] for node in run["nodes"]]
    run["nodes"].append({
        "state_id": "future", "parent_state_id": "root", "role": "generated",
        "first_seen_rollout": 50, "state_evidenced": True, "inserted": True,
        "historical_lineage_path": ["root", "future"], "x": 6000, "y": 1,
    })
    run["offspring"] = [{"child_attempt_id": "best-attempt", "child_state_id": "best-leaf",
                         "parent_state_id": "best-parent", "rollout_id": 0, "raw_score": 1,
                         "evaluation_completed": True, "correctness": True, "infra_excluded": False, "inserted": True}]
    run["rollouts"] = [{"rollout_id": rid, "best_child_ids": ["best-attempt"]} for rid in (0, 49)]
    snapshot = {
        "rollout_id": 49, "phase": "attempt_final",
        "node_ids": ["root", *(f"child-{index}" for index in range(4000, 5000))],
        "historical_node_ids": historical_ids, "pool_ids": ["pool-leaf"],
        "selected_ids": ["selected-leaf"],
    }
    return run, snapshot, protected


@pytest.mark.parametrize("history", [False, True])
@pytest.mark.parametrize("ancestors", [False, True])
@pytest.mark.parametrize("depth", [0, 1, 10])
def test_background_budget_expansion_is_nested_and_preserves_protected_paths(history, ancestors, depth) -> None:
    run, snapshot, protected = _expansion_fixture()
    result = _node_eval(
        "const original=JSON.stringify(data.run);"
        "const rows=data.limits.map(limit=>{"
        "const r=view.computeView(data.run,data.snapshot,{...data.options,limit});"
        "return {ids:r.nodes.map(n=>n.state_id),focus:r.focusId,best:[...r.bestPath]};});"
        "console.log(JSON.stringify({rows,unchanged:original===JSON.stringify(data.run)}));",
        {"run": run, "snapshot": snapshot, "limits": [0, 200, 800, 1600, 4000, 100000],
         "options": {"history": history, "ancestors": ancestors, "depth": depth, "focusId": "focus-leaf"}},
    )
    previous: set[str] = set()
    for row in result["rows"]:
        visible = set(row["ids"])
        assert previous <= visible, f"Increasing the budget removed {len(previous - visible)} visible nodes"
        assert protected <= visible
        assert "future" not in visible
        assert row["focus"] == "focus-leaf"
        assert set(row["best"]) == {"root", "best-parent", "best-leaf"}
        previous = visible
    assert set(result["rows"][0]["ids"]) == protected
    if depth == 10 and history:
        assert previous == set(snapshot["historical_node_ids"])
    assert result["unchanged"] is True


def test_history_toggle_preserves_archive_samples_at_each_expansion_budget() -> None:
    run, snapshot, protected = _expansion_fixture()
    result = _node_eval(
        "const rows=data.limits.map(limit=>{"
        "const options={ancestors:true,depth:10,focusId:'focus-leaf',limit};"
        "const archive=view.computeView(data.run,data.snapshot,{...options,history:false});"
        "const history=view.computeView(data.run,data.snapshot,{...options,history:true});"
        "return {archive:archive.nodes.map(n=>n.state_id),history:history.nodes.map(n=>n.state_id)};});"
        "console.log(JSON.stringify(rows));",
        {"run": run, "snapshot": snapshot, "limits": [0, 200, 800, 1600, 4000, 100000]},
    )
    for row in result:
        assert set(row["archive"]) <= set(row["history"])
        assert protected <= set(row["archive"])
        assert "future" not in row["history"]


def test_focus_tracks_snapshot_without_dropping_known_pruned_states() -> None:
    run = _run_fixture()
    run["nodes"].append({"state_id": "new", "role": "generated", "first_seen_rollout": 1,
                         "state_evidenced": True, "inserted": True,
                         "historical_lineage_path": ["root", "new"], "parent_state_id": "root"})
    result = _node_eval(
        "const options={history:false,ancestors:true,limit:0,depth:0};"
        "let focus='new';const transitions=data.snapshots.map(snapshot=>{"
        "const current=view.computeView(data.run,snapshot,{...options,focusId:focus});"
        "focus=current.focusId;return {focus,ids:current.nodes.map(node=>node.state_id)};});"
        "const pruned=view.computeView(data.run,data.snapshots[2],{...options,focusId:'child-1'});"
        "const known=view.computeView(data.run,{...data.snapshots[2],historical_node_ids:['new']},{...options,focusId:'new'});"
        "const missing=view.computeView(data.run,null,{...options,focusId:'new'});"
        "console.log(JSON.stringify({transitions,pruned:pruned.focusId,known:known.focusId,missing:missing.focusId}));",
        {"run": run, "snapshots": [
            {"rollout_id": 1, "phase": "attempt_final", "node_ids": ["root", "new"]},
            {"rollout_id": 0, "phase": "attempt_final", "node_ids": ["root"]},
            {"rollout_id": 1, "phase": "selection_input", "node_ids": ["root"]},
        ]},
    )
    assert [row["focus"] for row in result["transitions"]] == ["new", None, None]
    assert "new" not in result["transitions"][1]["ids"]
    assert result["pruned"] == "child-1"
    assert result["known"] == "new"
    assert result["missing"] is None
    phase_result = _node_eval(
        "const r=view.computeView(data.run,data.snapshot,{history:false,ancestors:true,limit:0,depth:0,focusId:'new'});console.log(JSON.stringify(r.focusId));",
        {"run": run, "snapshot": {"rollout_id": 1, "phase": "selection_input", "node_ids": ["root"]}},
    )
    assert phase_result is None


def test_known_states_do_not_use_lineage_placeholder_presentation() -> None:
    result = _node_eval(
        "console.log(JSON.stringify(data.nodes.map(view.lineageOnly)));",
        {"nodes": [
            {"role": "historical_state", "state_evidenced": True, "inserted": False},
            {"role": "generated", "inserted": True},
            {"role": "bootstrap", "inserted": False},
            {"role": "lineage_only_ancestor", "inserted": False},
        ]},
    )
    assert result == [False, False, False, True]


@pytest.mark.parametrize("raw_score", [0.0, None])
def test_node_details_use_snapshot_observations_without_changing_layout(raw_score) -> None:
    result = _node_eval(
        "console.log(JSON.stringify(view.nodeObservation(data.node,data.snapshot)));",
        {
            "node": {"state_id": "initial", "role": "bootstrap", "raw_score": 3.0,
                     "construction_hash": "attempt-final-result", "construction_length": 42, "x": 2},
            "snapshot": {"state_observations": [{"state_id": "initial", "raw_score": raw_score,
                         "state_value": None, "construction_hash": None, "construction_length": None, "x": 99}]},
        },
    )
    assert result == {"state_id": "initial", "role": "bootstrap", "raw_score": raw_score,
                      "state_value": None, "construction_hash": None, "construction_length": None, "x": 2}


def test_node_radius_has_screen_pixel_floor_and_zoom_cap() -> None:
    result = _node_eval(
        "console.log(JSON.stringify([0.008,0.1,1,5,25].map(scale=>view.nodeRadius(scale)*scale)));",
    )
    assert result == pytest.approx([3, 3, 3, 7, 7])


def test_wide_history_keeps_depth_visible_without_changing_recorded_layout() -> None:
    result = _node_eval(
        "const before=JSON.stringify(data.nodes), width=920, height=600;"
        "const stretch=view.verticalStretch(data.nodes,width,height);"
        "const points=data.nodes.map(node=>view.displayPosition(node,stretch));"
        "const scale=(width-85)/(points.at(-1).x-points[0].x);"
        "console.log(JSON.stringify({stretch,depthPixels:(points.at(-1).y-points[0].y)*scale,"
        "x:points.map(point=>point.x),unchanged:before===JSON.stringify(data.nodes),"
        "compact:view.verticalStretch([{x:0,y:0},{x:3,y:1}],width,height),"
        "flat:view.verticalStretch([{x:0,y:0},{x:20000,y:0}],width,height)}));",
        {"nodes": [{"x": 0, "y": 0}, {"x": 10000, "y": 9}, {"x": 20000, "y": 19}]},
    )
    assert result["stretch"] > 1
    assert result["depthPixels"] == pytest.approx(515)
    assert result["x"] == [0, 420000, 840000]
    assert result["unchanged"] is True
    assert result["compact"] == result["flat"] == 1


def test_html_chunks_preserve_details_and_remove_startup_payload(tmp_path) -> None:
    hostile = '</script><img src=x onerror="alert(1)">'
    shared = [{"state_id": "root", "quality_score": 0.5, "evidence": hostile}]
    run = {
        "run_id": hostile,
        "nodes": [{"state_id": "root", "role": "bootstrap", "first_seen_rollout": 0, "x": 2, "y": 0, "evidence_refs": [hostile], "state_fact": {"fact": hostile}}],
        "offspring": [
            {"rollout_id": 1, "parent_state_id": "root", "child_attempt_id": "second", "child_state_id": None, "sampler_reward": None, "train_reward_observation": {"value": 0.0}},
            {"rollout_id": 0, "parent_state_id": "root", "child_attempt_id": "first", "child_state_id": "proposal", "sampler_reward": 0.0, "evidence_refs": [hostile]},
        ],
        "snapshots": [
            {"rollout_id": 0, "phase": phase, "node_ids": ["root"], "candidate_details": shared, "selection_details": shared,
             "state_observations": [{"state_id": "root", "raw_score": value}]}
            for phase, value in [("selection_input", 1.0), ("attempt_final", 2.0)]
        ],
        "rollouts": [{"rollout_id": 0, "counts": {"offspring": 1}, "best_child_ids": ["first"], "bundles": [{"finite_child_rewards": [0.0]}]}],
    }
    bundle = {"schema_version": "search_tree_view_v1", "runs": [run]}
    unchanged = json.dumps(bundle, sort_keys=True)
    core, chunks = _partition_bundle(bundle)
    projected = core["runs"][0]
    assert "offspring" not in projected
    assert projected["_offspring_index"] == {"root": [[0, 0], [1, 0]]}
    assert projected["nodes"][0]["x"] == 2
    assert "evidence_refs" not in projected["nodes"][0]
    assert "state_fact" not in projected["nodes"][0]
    assert "candidate_details" not in projected["snapshots"][0]
    assert "bundles" not in projected["rollouts"][0]
    assert projected["rollouts"][0]["_best_parent_ids"] == ["root"]
    assert projected["rollouts"][0]["_best_parent_fallback"] is True
    first = dict(chunks)[projected["_detail_chunks"]["0"]]
    assert first["shared_snapshot"]["candidate_details"] == shared
    assert "candidate_details" not in first["snapshots"]["attempt_final"]
    assert first["snapshots"]["selection_input"]["state_observations"][0]["raw_score"] == 1.0
    assert first["snapshots"]["attempt_final"]["state_observations"][0]["raw_score"] == 2.0
    assert first["offspring"][0]["sampler_reward"] == 0.0
    assert dict(chunks)[projected["_detail_chunks"]["1"]]["offspring"][0]["sampler_reward"] is None
    assert json.dumps(bundle, sort_keys=True) == unchanged
    path = tmp_path / "chunked.html"
    write_html(bundle, path)
    document = path.read_text()
    scripts = dict(re.findall(r'<script id="([^"]+)" type="application/json">(.*?)</script>', document, re.S))
    assert json.loads(scripts["search-tree-bundle"]) == core
    for chunk_id, chunk in chunks:
        assert json.loads(scripts[chunk_id]) == chunk
        assert hostile not in scripts[chunk_id]
    assert "<img" not in document


def test_chunk_cache_is_lazy_and_bounded_to_three_rollouts() -> None:
    result = _node_eval(
        "let reads=0;const store=view.createChunkStore(id=>{reads++;return JSON.stringify({id});},3);const initial=reads;const first=store.get('r0');const same=store.get('r0')===first;store.get('r1');store.get('r2');store.get('r3');const cached=store.cachedIds();store.get('r0');console.log(JSON.stringify({initial,same,cached,reads,retained:store.cachedIds().length}));",
    )
    assert result == {"initial": 0, "same": True, "cached": ["r1", "r2", "r3"], "reads": 5, "retained": 3}


def test_final_phase_reuses_selection_candidate_detail_but_keeps_own_observation() -> None:
    result = _node_eval(
        "console.log(JSON.stringify(view.snapshotWithDetails(data.run,data.snapshot,data.chunk)));",
        {
            "run": {"_detail_chunks": {"0": "chunk"}},
            "snapshot": {"rollout_id": 0, "phase": "attempt_final", "candidate_details_phase": "selection_input"},
            "chunk": {"snapshots": {
                "selection_input": {"candidate_details": [{"state_id": "root", "quality_score": 0.5}], "state_observations": [{"raw_score": 1.0}]},
                "attempt_final": {"candidate_details": [], "state_observations": [{"raw_score": 2.0}]},
            }},
        },
    )
    assert result["candidate_details"] == [{"state_id": "root", "quality_score": 0.5}]
    assert result["state_observations"] == [{"raw_score": 2.0}]


def test_catalog_navigation_filters_experiments_and_preserves_run_choice() -> None:
    entries = [
        {"run_id": run_id, "task_id": task, "method": method, "replicate": replicate}
        for run_id, task, method, replicate in [
            ("a-p-a", "a", "PUCT", "repA"), ("a-d-a", "a", "DFT", "repA"),
            ("a-d-b", "a", "DFT", "repB"), ("a-l-b", "a", "LC-DFT", "repB"),
            ("b-p-a", "b", "PUCT", "repA"), ("b-d-a", "b", "DFT", "repA"),
            ("b-d-b", "b", "DFT", "repB"), ("c-d-a", "c", "DFT", "repA"),
            ("d-l-a", "d", "LC-DFT", "repA"), ("d-l-b", "d", "LC-DFT", "repB"),
            ("e-l-a", "e", "LC-DFT", "repA"),
        ]
    ]
    result = _node_eval(
        "const original=JSON.stringify(data.catalog);"
        "const rows=['a','b','c','d','e','missing'].map(task=>{"
        "const options=view.catalogRunOptions(data.catalog,task,'a-d-b');"
        "return {ids:options.runs.map(row=>row.run_id),selected:options.selectedRunId};});"
        "console.log(JSON.stringify({rows,unchanged:original===JSON.stringify(data.catalog)}));",
        {"catalog": {"runs": entries}},
    )
    assert result["rows"] == [
        {"ids": ["a-p-a", "a-d-a", "a-d-b", "a-l-b"], "selected": "a-d-b"},
        {"ids": ["b-p-a", "b-d-a", "b-d-b"], "selected": "b-d-b"},
        {"ids": ["c-d-a"], "selected": "c-d-a"},
        {"ids": ["d-l-a", "d-l-b"], "selected": "d-l-b"},
        {"ids": ["e-l-a"], "selected": "e-l-a"},
        {"ids": [], "selected": None},
    ]
    assert result["unchanged"] is True


def test_catalog_model_navigation_keeps_runs_separate_and_preserves_method_rep() -> None:
    catalog = {"models": [{"id": "8b", "label": "8B"}, {"id": "27b", "label": "27B"},
                          {"id": "future", "label": "Future model"}], "runs": [
        {"run_id": "8-lc-b", "model_id": "8b", "task_id": "a", "method": "LC-DFT", "replicate": "repB"},
        {"run_id": "27-lc-a", "model_id": "27b", "task_id": "a", "method": "LC-DFT", "replicate": "repA"},
        {"run_id": "27-lc-b", "model_id": "27b", "task_id": "a", "method": "LC-DFT", "replicate": "repB"},
        {"run_id": "27-dft-b", "model_id": "27b", "task_id": "a", "method": "DFT", "replicate": "repB"},
        {"run_id": "27-other", "model_id": "27b", "task_id": "b", "method": "LC-DFT", "replicate": "repB"},
    ]}
    result = _node_eval(
        "console.log(JSON.stringify({models:view.catalogModelOptions(data),"
        "other:view.catalogRunOptions(data,'a','8-lc-b','27b'),"
        "current:view.catalogRunOptions(data,'a','8-lc-b','8b'),"
        "missing:view.catalogRunOptions(data,'a','8-lc-b','future')}));", catalog)
    assert result["models"] == [
        {"id": "8b", "label": "8B", "available": True},
        {"id": "27b", "label": "27B", "available": True},
        {"id": "future", "label": "Future model", "available": False},
    ]
    assert [r["run_id"] for r in result["other"]["runs"]] == ["27-lc-a", "27-lc-b", "27-dft-b"]
    assert result["other"]["selectedRunId"] == "27-lc-b"
    assert [r["run_id"] for r in result["current"]["runs"]] == ["8-lc-b"]
    assert result["current"]["selectedRunId"] == "8-lc-b"
    assert result["missing"] == {"runs": [], "selectedRunId": None}


def _trajectory_fixture():
    specs = [('root', None, -1), ('a', 'root', 0), ('a2', 'a', 1),
             ('b', 'root', 0), ('b2', 'b', 2), ('b3', 'b2', 4), ('tie', 'b2', 3),
             ('later', 'b3', 5)]
    paths = {}
    nodes = []
    insertion_order = {sid: index for index, (sid, _, _) in enumerate(sorted(specs, key=lambda spec: (spec[2], spec[0])))}
    for sid, parent, rid in specs:
        paths[sid] = [*paths.get(parent, []), sid]
        nodes.append({'state_id': sid, 'parent_state_id': parent, 'first_seen_rollout': rid,
                      'historical_lineage_path': paths[sid], 'inserted': True, 'state_evidenced': True,
                      'role': 'bootstrap' if parent is None else 'generated',
                      'state_fact': {'state_contract_version': 'immutable_v2', 'insertion_ordinal': insertion_order[sid]}})
    return {'task': {'direction': 'maximize'}, 'nodes': nodes,
            'initial_baseline': {'status': 'available', 'value': 0, 'state_ids': ['root']},
            'edges': [{'parent_state_id': n['parent_state_id'], 'child_state_id': n['state_id'],
                       'rollout_id': n['first_seen_rollout']} for n in nodes if n['parent_state_id']],
            'offspring': [{'child_attempt_id': 'child-' + sid, 'child_state_id': sid, 'parent_state_id': parent,
                           'rollout_id': rid, 'raw_score': score, 'evaluation_completed': True,
                           'correctness': True, 'infra_excluded': False, 'inserted': True}
                          for sid, parent, rid, score in [('a', 'root', 0, 1), ('b', 'root', 0, .5),
                              ('a2', 'a', 1, 2), ('b2', 'b', 2, 3), ('tie', 'b2', 3, 3),
                              ('b3', 'b2', 4, 4), ('later', 'b3', 5, 5)]],
            'rollouts': [{'rollout_id': rid, 'best_so_far': score, 'best_state_ids': ids}
                         for rid, score, ids in [(0, 1, ['a']), (1, 2, ['a2']), (2, 3, ['b2']),
                                                 (3, 3, ['b2', 'tie']), (4, 4, ['b3']), (5, 5, ['later'])]]}


def _trajectory_eval(run, rid, phase='attempt_final'):
    return _node_eval(
        "const before=JSON.stringify(data.run);const r=view.computeView(data.run,"
        "{rollout_id:data.rid,phase:data.phase,node_ids:['root']},"
        "{history:false,ancestors:false,limit:0,depth:0});const t=r.trajectory;"
        "console.log(JSON.stringify({nodes:r.nodes.map(n=>n.state_id),trail:[...t.nodeIds],"
        "edges:[...t.edgeKeys].map(JSON.parse),ties:[...t.coBestIds],events:t.events,"
        "jumps:t.transitions,gaps:t.gaps,statistics:t.statistics,status:view.trajectoryStatus(t),unchanged:before===JSON.stringify(data.run)}));",
        {'run': run, 'rid': rid, 'phase': phase})


def test_best_trajectory_keeps_old_branch_and_marks_switch_without_relighting_root():
    result = _trajectory_eval(_trajectory_fixture(), 4)
    assert result['edges'] == [['root', 'a'], ['a', 'a2'], ['b2', 'b3']]
    assert len(result['jumps']) == 1
    assert {k: result['jumps'][0][k] for k in ('from', 'to', 'rollout_id', 'kind')} == {
        'from': 'a2', 'to': 'b2', 'rollout_id': 2, 'kind': 'best_transition'}
    assert {'a', 'a2', 'b2', 'b3'} <= set(result['nodes'])
    assert 'b' not in result['trail'] and 'later' not in result['nodes']
    assert result['unchanged'] is True


def test_best_trajectory_selection_phase_and_late_ties_use_shared_incumbent_set():
    run = _trajectory_fixture()
    before = _trajectory_eval(run, 2, 'selection_input')
    assert before['jumps'] == [] and 'b2' not in before['nodes']
    initial = _trajectory_eval(run, 0, 'selection_input')
    assert initial['trail'] == ['root'] and len(initial['events']) == 1
    tied = _trajectory_eval(run, 3)
    assert len(tied['events']) == 4 and set(tied['ties']) == {'b2', 'tie'}
    assert 'tie' not in tied['trail']
    # A later tie adds a star without changing the b2 representative or path.
    after = _trajectory_eval(run, 4)
    assert ['b2', 'b3'] in after['edges'] and len(after['jumps']) == 1
    assert after['events'][-1]['transition'] == 'continuation'
    assert after['events'][-1]['previous_state_ids'] == ['b2']


def test_best_trajectory_handles_minimize_and_sub_display_precision_improvement():
    run = _trajectory_fixture()
    run['task']['direction'] = 'minimize'
    run['initial_baseline']['value'] = 1.0
    values = [0.5, 0.5 - 1e-16, 0.4, 0.4, 0.3, 0.2]
    for row, value in zip(run['rollouts'], values):
        row['best_so_far'] = value
    for child in run['offspring']:
        child['raw_score'] = values[child['rollout_id']] + (.05 if child['child_state_id'] == 'b' else 0)
    result = _trajectory_eval(run, 4)
    assert len(result['events']) == 5 and len(result['jumps']) == 1
    assert result['events'][2]['value'] < 0.5


def test_best_trajectory_does_not_invent_missing_admitted_state_or_parent_score():
    run = _trajectory_fixture()
    run['rollouts'][2]['best_state_ids'] = []
    run['rollouts'][2]['best_child_ids'] = ['unretained']
    run['rollouts'][3] = {**run['rollouts'][2], 'rollout_id': 3}
    for child in run['offspring']:
        if child['child_state_id'] in {'b2', 'tie'}:
            child['child_state_id'] = 'missing'
    result = _trajectory_eval(run, 4)
    assert result['gaps'] == 1 and result['jumps'] == []
    assert 'missing' not in result['nodes'] and 'b' not in result['trail']
    assert result['events'][3]['state_ids'] == ['missing']
    assert result['events'][3]['unlocated'] is True
    assert ['root', 'b'] not in result['edges']


def test_rejected_raw_best_keeps_admitted_representative_without_fallback():
    run = _trajectory_fixture()
    run['offspring'].append({'child_attempt_id': 'rejected-best', 'child_state_id': 'rejected',
                            'parent_state_id': 'a2', 'rollout_id': 3, 'raw_score': 9,
                            'evaluation_completed': True, 'correctness': True, 'inserted': False})
    run['rollouts'][3]['best_child_ids'] = ['rejected-best']
    core, _ = _partition_bundle({'runs': [run]})
    viewer_run = core['runs'][0]
    previous = _trajectory_eval(viewer_run, 2)
    result = _trajectory_eval(viewer_run, 3)
    assert result['trail'] == previous['trail']
    assert result['edges'] == previous['edges'] and result['jumps'] == previous['jumps']
    assert result['events'] == previous['events'] and result['gaps'] == 0
    assert set(result['ties']) == {'b2', 'tie'} and 'rejected' not in result['nodes']
    details = _node_eval(
        "const r=view.computeView(data.run,{rollout_id:3,phase:'attempt_final',node_ids:['root']},"
        "{history:false,ancestors:false,limit:0,depth:0});"
        "const before=view.selectionIncumbent(data.run,4);"
        "console.log(JSON.stringify({fallback:r.bestParentFallback,score:r.rollout.best_so_far,"
        "performance:r.incumbent.best_so_far,admitted:r.incumbent.admitted_best_so_far,"
        "representative:r.incumbent.representative_state_id,bestPath:[...r.bestPath],before}));",
        {'run': viewer_run})
    assert set(details['bestPath']) == {'root', 'b', 'b2', 'tie'}
    assert details['fallback'] is False
    assert details['score'] == details['performance'] == 9
    assert details['admitted'] == 3 and details['representative'] == 'b2'
    assert details['before']['best_so_far'] == 9 and details['before']['representative_state_id'] == 'b2'


def test_selection_input_uses_shared_initial_representative_and_tied_stars():
    run = _trajectory_fixture()
    run['nodes'].append({'state_id': 'initial-tie', 'role': 'bootstrap', 'first_seen_rollout': -1,
                         'historical_lineage_path': ['initial-tie'], 'state_evidenced': True,
                         'state_fact': {'state_contract_version': 'immutable_v2', 'insertion_ordinal': 99}})
    run['initial_baseline']['state_ids'] = ['initial-tie', 'root']
    result = _trajectory_eval(run, 0, 'selection_input')
    assert result['trail'] == ['root']
    assert set(result['ties']) == {'root', 'initial-tie'}
    assert result['events'][0]['state_ids'] == ['root']
    assert not result['edges'] and not result['jumps']
    assert 'a' not in result['nodes']


def test_best_trajectory_uses_earliest_insertion_for_same_round_ties():
    run = _trajectory_fixture()
    run['rollouts'][0]['best_state_ids'] = ['a', 'b']
    run['rollouts'][1]['best_state_ids'] = ['a', 'b']
    for child in run['offspring']:
        if child['rollout_id'] <= 1:
            child['raw_score'] = 1
    # b is earlier even though a precedes it in IDs and source list order.
    next(node for node in run['nodes'] if node['state_id'] == 'b')['state_fact']['insertion_ordinal'] = 0
    result = _trajectory_eval(run, 1)
    assert result['jumps'] == []
    assert ['a', 'b'] not in result['edges'] and ['b', 'a'] not in result['edges']
    assert result['events'][-1]['state_ids'] == ['b']
    assert result['trail'] == ['root', 'b']
    assert set(result['ties']) == {'a', 'b', 'a2'}
    assert result['unchanged'] is True


def test_best_trajectory_unknown_initial_is_first_observation_not_breakthrough():
    run = _trajectory_fixture()
    run['initial_baseline'] = {'status': 'unavailable', 'value': None}
    result = _trajectory_eval(run, 0)
    assert result['events'][0]['kind'] == 'first_observed'
    assert result['events'][0]['value'] == 1 and result['jumps'] == []
    assert result['edges'] == [['root', 'a']]


def test_best_trajectory_partitioned_and_full_bundle_match():
    run = _trajectory_fixture()
    run['rollouts'][2]['best_state_ids'] = []
    run['rollouts'][2]['best_child_ids'] = ['winning-child']
    next(child for child in run['offspring'] if child['child_state_id'] == 'b2')['child_attempt_id'] = 'winning-child'
    core, _ = _partition_bundle({'schema_version': 'search_tree_view_v1', 'runs': [run]})
    assert core['runs'][0]['_frontier'] == derive_frontier_events(run)
    assert _trajectory_eval(run, 4) == _trajectory_eval(core['runs'][0], 4)


def test_cached_partial_baseline_uses_shared_performance_in_all_viewer_phases():
    run = _trajectory_fixture()
    # Historical normalized bundles could call a partial observed baseline
    # available. Their saved rows then carry that unsupported score forward.
    run['initial_baseline'].update(value=2, missing_state_ids=['unscored-initial'])
    run['offspring'] = [child for child in run['offspring'] if child['child_state_id'] in {'a', 'a2'}]
    run['offspring'][0]['raw_score'] = 0
    run['offspring'][1]['raw_score'] = 3
    run['rollouts'] = [dict(rollout_id=0, raw_best=0, best_so_far=2, breakthrough_gain=None),
                       dict(rollout_id=1, raw_best=3, best_so_far=3, breakthrough_gain=1)]
    saved = deepcopy(run)
    core, _ = _partition_bundle({'schema_version': 'search_tree_view_v1', 'runs': [run]})
    assert run == saved
    projected = core['runs'][0]
    assert [row['best_so_far'] for row in projected['rollouts']] == [0, 3]
    assert [row['raw_best'] for row in projected['rollouts']] == [0, 3]
    assert [row['breakthrough_gain'] for row in projected['rollouts']] == [None, 3]
    result = _node_eval(
        "const options={history:false,ancestors:false,depth:0,limit:0};"
        "const final=view.computeView(data.run,{rollout_id:0,phase:'attempt_final',node_ids:['root']},options);"
        "const input=view.computeView(data.run,{rollout_id:1,phase:'selection_input',node_ids:['root']},options);"
        "console.log(JSON.stringify({finalScore:final.rollout.best_so_far,sharedScore:final.incumbent.best_so_far,"
        "inputScore:input.incumbent.best_so_far,comparisonEndpoint:data.run.rollouts.find(r=>r.rollout_id===0).best_so_far}));",
        {'run': projected})
    assert result == dict(finalScore=0, sharedScore=0, inputScore=0, comparisonEndpoint=0)


def test_late_tie_on_another_branch_does_not_move_representative_before_strict_gain():
    run = _trajectory_fixture()
    tie = next(node for node in run['nodes'] if node['state_id'] == 'tie')
    tie.update(parent_state_id='a2', historical_lineage_path=['root', 'a', 'a2', 'tie'])
    winner = next(node for node in run['nodes'] if node['state_id'] == 'b3')
    winner.update(parent_state_id='tie', historical_lineage_path=[*tie['historical_lineage_path'], 'b3'])
    for child in run['offspring']:
        if child['child_state_id'] == 'tie':
            child['parent_state_id'] = 'a2'
        elif child['child_state_id'] == 'b3':
            child['parent_state_id'] = 'tie'
    before_tie = _trajectory_eval(run, 2)
    tied = _trajectory_eval(run, 3)
    assert tied['trail'] == before_tie['trail']
    assert tied['edges'] == before_tie['edges'] and tied['jumps'] == before_tie['jumps']
    assert set(tied['ties']) == {'b2', 'tie'}
    result = _trajectory_eval(run, 4)
    assert result['events'][-1]['transition'] == 'branch_switch'
    assert result['events'][-1]['previous_state_ids'] == ['b2']
    assert ['tie', 'b3'] not in result['edges']
    assert [jump['rollout_id'] for jump in result['jumps']] == [2, 4]
    assert result['ties'] == ['b3']


def test_viewer_consumes_shared_frontier_without_reclassifying_raw_rows():
    run = _trajectory_fixture()
    run['_frontier'] = derive_frontier_events(run)
    reference = _trajectory_eval(run, 4)
    # Presentation must trust the supplied shared facts; the original rows
    # remain available for other detail panels but cannot override the trail.
    for row in run['rollouts']:
        row.update(best_so_far=-999, best_state_ids=['root'])
    for child in run['offspring']:
        child['raw_score'] = -999
    assert _trajectory_eval(run, 4) == reference


def test_trajectory_status_counts_single_representative_switches():
    run = _trajectory_fixture()
    next(child for child in run['offspring'] if child['child_state_id'] == 'b')['raw_score'] = 1
    winner = next(node for node in run['nodes'] if node['state_id'] == 'a2')
    winner.update(parent_state_id='root', historical_lineage_path=['root', 'a2'])
    next(child for child in run['offspring'] if child['child_state_id'] == 'a2')['parent_state_id'] = 'root'
    result = _trajectory_eval(run, 1)
    assert result['events'][-1]['transition'] == 'branch_switch'
    assert result['events'][-1]['previous_state_ids'] == ['a']
    assert len(result['jumps']) == 1
    assert result['statistics'] == {'strict_improvement_count': 2, 'branch_switch_count': 1}
    assert '1 branch switches · 1 dashed links drawn' in result['status']
    assert '2 admitted improvements' in result['status']
    assert _trajectory_eval(run, 1, 'selection_input')['statistics']['branch_switch_count'] == 0
    assert _trajectory_eval(run, 0, 'selection_input')['statistics']['strict_improvement_count'] == 0
    run['_frontier'] = {'events': [], 'rollouts': []}
    unavailable = _trajectory_eval(run, 1)
    assert unavailable['statistics'] == {'strict_improvement_count': None, 'branch_switch_count': None}
    assert 'Unavailable branch switches' in unavailable['status']


def test_best_trajectory_continuous_segment_keeps_intermediate_tree_node():
    run = _trajectory_fixture()
    middle = {'state_id': 'bridge', 'parent_state_id': 'b2', 'first_seen_rollout': 3,
              'historical_lineage_path': ['root', 'b', 'b2', 'bridge'], 'inserted': True,
              'role': 'generated', 'state_evidenced': True}
    run['nodes'].append(middle)
    end = next(n for n in run['nodes'] if n['state_id'] == 'b3')
    end['parent_state_id'] = 'bridge'
    end['historical_lineage_path'] = [*middle['historical_lineage_path'], 'b3']
    next(child for child in run['offspring'] if child['child_state_id'] == 'b3')['parent_state_id'] = 'bridge'
    run['edges'] = [e for e in run['edges'] if e['child_state_id'] != 'b3'] + [
        {'parent_state_id': 'b2', 'child_state_id': 'bridge', 'rollout_id': 3},
        {'parent_state_id': 'bridge', 'child_state_id': 'b3', 'rollout_id': 3}]
    result = _trajectory_eval(run, 4)
    assert 'bridge' in result['nodes'] and 'bridge' in result['trail']
    assert ['b2', 'bridge'] in result['edges'] and ['bridge', 'b3'] in result['edges']
    assert ['b2', 'b3'] not in result['edges']
    assert len(result['jumps']) == 1


def test_rollout_arrow_keys_preserve_native_editing_and_modified_shortcuts():
    result = _node_eval(
        "const events=[{key:'ArrowLeft'},{key:'ArrowRight'},{key:'ArrowDown'},"
        "{key:'ArrowRight',altKey:true},{key:'ArrowLeft',ctrlKey:true},"
        "{key:'ArrowRight',metaKey:true},{key:'ArrowLeft',shiftKey:true},"
        "{key:'ArrowRight',isComposing:true},{key:'ArrowRight',defaultPrevented:true},"
        "{key:'ArrowLeft',target:{isContentEditable:true}},"
        "{key:'ArrowRight',target:{closest:()=>true}},"
        "{key:'ArrowRight',target:{closest:()=>null}}];"
        "console.log(JSON.stringify(events.map(view.keyboardRolloutStep)));"
    )
    assert result == [-1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]


@pytest.mark.parametrize(('task_id', 'value', 'expected'), [
    ('erdos_min_overlap', 0.38093093436176273, '0.38093093'),
    ('first_autocorrelation_inequality', 1.5048848535298862, '1.50488485'),
    ('second_autocorrelation_inequality', 0.9488484652657553, '0.94885'),
    ('circle_packing_n26', 2.6359830849156, '2.635983084916'),
    ('circle_packing_n32', 2.9395727712, '2.939572771200'),
    ('trimul', 6554.2276308222345, '6,554.2'),
    ('mla_decode', 3573.3643333333334, '3,573.4'),
    ('ahc058_scheduling', 5000000.25, '750,000,038'),
    ('denoising_pancreas', 0.123456789, '0.1235'),
])
def test_score_display_applies_task_precision_without_changing_values(task_id, value, expected):
    scores = json.loads((VIEWER.parent / 'search_tree_scores.json').read_text())
    display = next(row for row in scores if row['id'] == task_id)
    result = _node_eval(
        'const before=JSON.stringify(data);console.log(JSON.stringify({value:view.formatScore(data.value,data.display),'
        'unchanged:before===JSON.stringify(data)}));', {'value': value, 'display': display})
    assert result == {'value': expected, 'unchanged': True}


def test_raw_score_details_do_not_apply_ahc_scale_or_round_small_gains_to_zero():
    result = _node_eval(
        "console.log(JSON.stringify([view.formatScore(5000000.25,{decimals:0,scale:150},true),"
        "view.formatScore(0,{decimals:8,scale:1}),view.formatScore(null,{decimals:8,scale:1}),"
        "view.formatScore(.12345678901234566,null),view.format(1.11e-16),view.format(512)]));"
    )
    assert result == ['5,000,000', '0.00000000', 'Unavailable', '0.12345678901234566', '1.11e-16', '512']


def test_display_equal_scores_do_not_become_best_ties():
    run = _trajectory_fixture()
    run['rollouts'] = [
        {'rollout_id': 0, 'best_so_far': 0.38093093436176273, 'best_state_ids': ['a']},
        {'rollout_id': 1, 'best_so_far': 0.3809309343617628, 'best_state_ids': ['a2']},
    ]
    run['offspring'] = [child for child in run['offspring'] if child['child_state_id'] in {'a', 'a2'}]
    for child in run['offspring']:
        child['raw_score'] = run['rollouts'][child['rollout_id']]['best_so_far']
    result = _node_eval(
        "const d={decimals:8,scale:1};const r=view.computeView(data.run,"
        "{rollout_id:1,phase:'attempt_final',node_ids:['root']},{history:false,ancestors:false,limit:0,depth:0});"
        "console.log(JSON.stringify({labels:data.run.rollouts.map(r=>view.formatScore(r.best_so_far,d)),"
        "events:r.trajectory.events.filter(e=>e.kind==='improvement').length,best:[...r.trajectory.coBestIds]}));",
        {'run': run})
    assert result['labels'] == ['0.38093093', '0.38093093']
    assert result['events'] == 2 and result['best'] == ['a2']
