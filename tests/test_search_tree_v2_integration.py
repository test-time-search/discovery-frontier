from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from tools.tt_canonical_selector import search_tree as cli
from tools.tt_canonical_selector.common import CanonicalSelectorError
from tools.tt_canonical_selector.search_tree_model import project_run, tree_metrics
from tools.tt_canonical_selector.search_tree_source import TreeSourceChanged, prepare_tree_source, iter_tree_attempts
from tests.test_search_tree_v2_semantics import _record_run


def test_archive_denominator_does_not_add_missing_bootstrap():
    nodes={"a":{"role":"bootstrap","historical_lineage_path":["a"]},
           "b":{"role":"generated","historical_lineage_path":["a","b"]}}
    metrics=tree_metrics(nodes,{"b"})
    assert metrics["archive_node_count"]==metrics["archive_candidate_count"]==1
    assert metrics["leaf_fraction"]==1
    assert metrics["mean_depth"]==1
    assert metrics["genealogy_node_count"]==3


def test_local_leaf_keeps_prior_state_facts_without_claiming_history(tmp_path):
    root,_,attempts=_record_run(tmp_path,"valid_zero")
    source=prepare_tree_source(attempts[-1].path)
    run=project_run(source,iter_tree_attempts(source),label="leaf")
    assert run["scope"]=="single_attempt"
    for snapshot in run["snapshots"]:
        assert set(snapshot["selected_ids"]) <= set(snapshot["historical_node_ids"])
    assert run["coverage"]=={"start":1,"end":1,"count":1}
    assert run["capabilities"]["history"]["status"]=="local_snapshot"
    assert run["rollouts"][0]["baseline_kind"]=="first_valid_observation"


def test_selection_input_has_no_future_observations_and_initial_best_is_locatable(tmp_path):
    root,_,_= _record_run(tmp_path,"valid_zero")
    b,_=cli.build_bundle([("test",root)])
    r=b["runs"][0]
    assert r["rollouts"][0]["best_state_ids"]
    for snapshot in r["snapshots"]:
        if snapshot["phase"]=="selection_input":
            assert {o["state_id"] for o in snapshot["state_observations"]}==set(snapshot["candidate_ids"])
            assert not ({c["child_state_id"] for c in r["offspring"] if c["rollout_id"]==snapshot["rollout_id"] and c["inserted"]}&set(snapshot["historical_node_ids"]))


def test_artifacts_offline_roundtrip_hash_manifest_and_no_overwrite(tmp_path):
    root,_,_=_record_run(tmp_path/"source","partial_mixed")
    b,_=cli.build_bundle([("test",root)])
    output=tmp_path/"view"
    manifest=cli.write_artifacts(b,output,plots=False)
    assert cli.load_bundle(output)==json.loads(json.dumps(b))
    assert (output/"index.html").is_file()
    assert manifest["tables"]["offspring"]==16
    assert "tools/tt_canonical_selector/history_observations.py" in manifest["tool"]["files"]
    assert "openevolve_adapted/openevolve/evolving_gym/execution_evidence.py" in manifest["tool"]["files"]
    assert "openevolve_adapted/openevolve/evolving_gym/execution_evidence_registry.py" in manifest["tool"]["files"]
    for table,count in manifest["tables"].items():
        assert len((output/"tables"/f"{table}.jsonl").read_text().splitlines())==count
    with pytest.raises(CanonicalSelectorError,match="already exists"):
        cli.write_artifacts(b,output,plots=False)
    (output/"bundle.json").write_text("{}")
    with pytest.raises(CanonicalSelectorError,match="integrity failure"):
        cli.load_bundle(output)


def test_compact_membership_and_immutable_observations_keep_exact_counts(tmp_path):
    root,_,attempts=_record_run(tmp_path,"pruned")
    b,_=cli.build_bundle([("test",root)])
    run=b["runs"][0]
    for snapshot in run["snapshots"]:
        attempt=next(a for a in attempts if a.manifest["rollout_id"]==snapshot["rollout_id"])
        all_rows=[m for m in attempt.runtime.archive_memberships if m["snapshot_phase"]==snapshot["phase"]]
        assert len(snapshot["memberships"])+snapshot["membership_absent_count"]==snapshot["membership_total_count"]==len(all_rows)
        assert {m["state_id"] for m in snapshot["memberships"]}=={m["state_id"] for m in all_rows if m["present"]}
        if snapshot["phase"]=="attempt_final":
            assert all(next(n for n in run["nodes"] if n["state_id"]==o["state_id"])["role"]=="bootstrap" for o in snapshot["state_observations"])
    for node in run["nodes"]:
        if node.get("state_evidenced"):
            assert len(node["evidence_refs"])==1
            assert node["state_evidence_count"]>=1
            assert node["state_fact"]["raw_score"]==node["raw_score"]


def test_source_retry_once_never_swallows_corrupt_identity(tmp_path,monkeypatch):
    root,_,_=_record_run(tmp_path,"valid_zero")
    original=cli.assert_source_unchanged
    calls=[]
    def once(source):
        calls.append(source)
        if len(calls)==1: raise TreeSourceChanged("fixture changed")
        return original(source)
    monkeypatch.setattr(cli,"assert_source_unchanged",once)
    b,_=cli.build_bundle([("test",root)])
    assert b["read_retry_count"]==1 and len(calls)==2
    monkeypatch.setattr(cli,"assert_source_unchanged",lambda s: (_ for _ in ()).throw(TreeSourceChanged("fixture changed")))
    with pytest.raises(TreeSourceChanged,match="both reads"):
        cli.build_bundle([("test",root)])
    with pytest.raises(CanonicalSelectorError,match="duplicate logical run"):
        cli.build_bundle([("A",root),("B",root)])


def test_cross_rollout_generated_identity_remains_strict(tmp_path):
    root,_,attempts=_record_run(tmp_path,"valid_zero")
    second=attempts[1]
    states=[dict(s) for s in second.runtime.state_facts]
    state=next(s for s in states if s["state_role"]=="generated" and s["origin_child_attempt_scope"]=="prior_attempt")
    state["historical_parent_state_id"]="different-parent"
    tampered=replace(second,runtime=replace(second.runtime,state_facts=tuple(states)))
    with pytest.raises(CanonicalSelectorError,match="changes immutable"):
        project_run(prepare_tree_source(root),iter([attempts[0],tampered]),label="tampered")


# Optional 512-child runs. Each variable points to a records/execution_evidence_v2
# directory outside the checkout. The one-rollout case also accepts an attempt leaf.
REAL_SOURCES = [
    ("LC-DFT", "DISCOVERY_TEST_MAX_EVIDENCE", 2),
    ("DFT", "DISCOVERY_TEST_DFT_EVIDENCE", 2),
    ("puct_hard_lineage", "DISCOVERY_TEST_PUCT_EVIDENCE", 1),
]


@pytest.mark.parametrize("method,variable,count", REAL_SOURCES)
def test_existing_real_evidence_state_child_membership_counts(method, variable, count):
    location = os.environ.get(variable)
    if not location:
        pytest.skip(f"set {variable} to an external Evidence V2 directory")
    path = Path(location).expanduser()
    assert path.is_dir(), f"{variable} is not a directory: {path}"
    source = prepare_tree_source(path, through_rollout=count - 1)
    if count == 1 and source.scope != "single_attempt":
        # Exercise the single-leaf reader on the attempt selected by the registry.
        source = prepare_tree_source(source.attempt_paths[0], through_rollout=0)
    # Actual public reader validates all source table hashes before projection.
    attempts=list(iter_tree_attempts(source))
    run=project_run(source,iter(attempts),label=method)
    assert run["method"]==method and run["coverage"]["count"]==count
    assert len(run["offspring"])==sum(len(a.children) for a in attempts)==512*count
    states={s["state_id"] for a in attempts for s in a.runtime.state_facts}
    assert {n["state_id"] for n in run["nodes"] if n.get("state_evidenced")}==states
    assert len({c["child_attempt_id"] for c in run["offspring"]})==len(run["offspring"])
    for snapshot in run["snapshots"]:
        attempt=next(a for a in attempts if a.manifest["rollout_id"]==snapshot["rollout_id"])
        if attempt.runtime.archive_memberships:
            expected={m["state_id"] for m in attempt.runtime.archive_memberships if m["snapshot_phase"]==snapshot["phase"] and m["present"]}
            assert set(snapshot["node_ids"])==expected
        else:
            assert snapshot["status"]=="unavailable"
