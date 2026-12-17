"""Initial-score provenance and snapshot-time history from production V2 records."""
from dataclasses import replace

import pytest

from openevolve.evolving_gym.execution_evidence import (
    CandidateSnapshotEvidence, ImmutableStateEvidence, TypedExtension,
)
from tests.test_search_tree_v2_regressions import _rewrite_leaf
from tests.test_search_tree_v2_semantics import _record_run
from tools.tt_canonical_selector.search_tree import build_bundle
from tools.tt_canonical_selector.search_tree_frontier import derive_frontier_events


def _attest_initial_raw(leaf, omitted=()):
    # These are the fixture's actual pre-refresh raw scores. The typed candidate
    # extension records them independently of the candidate's ranking value.
    initial_raw = {"initial_a": 1.0, "initial_b": 2.0, "initial_c": 3.0}

    def annotate(record):
        if not isinstance(record, CandidateSnapshotEvidence) or record.state_id in omitted:
            return record
        return replace(record, attestations=tuple(
            TypedExtension(extension.extension_type, extension.schema_version,
                           {**extension.payload, "raw_score": initial_raw[record.state_id]})
            if extension.extension_type == "canonical_dft.candidate" else extension
            for extension in record.attestations
        ))

    return _rewrite_leaf(leaf, annotate)


def _replace_immutable_initial_raw(attempts, values):
    def annotate(record):
        if not isinstance(record, ImmutableStateEvidence) or record.state_id not in values:
            return record
        return replace(record, extensions=tuple(
            TypedExtension(extension.extension_type, extension.schema_version,
                           {**extension.payload, "raw_score": values[record.state_id]})
            if extension.extension_type == "tt.state" else extension
            for extension in record.extensions
        ))

    for attempt in attempts:
        _rewrite_leaf(attempt.path, annotate)


def test_ac_baseline_uses_attested_pre_refresh_raw_and_keeps_refresh_out_of_frontier(tmp_path):
    root, _, attempts = _record_run(
        tmp_path, "prior_event", task_id="second_autocorrelation_inequality", refresh_bootstrap=True,
    )
    _attest_initial_raw(attempts[0].path)
    bundle, _ = build_bundle([("AC", root)])
    run = bundle["runs"][0]
    baseline = run["initial_baseline"]
    assert baseline == {
        "status": "available", "value": 3.0, "state_ids": ["initial_c"],
        "source": "candidate_pre_refresh_raw_score", "scope": "before_first_parent_refresh",
        "reason": None, "missing_state_ids": [],
    }
    assert [row["baseline_value"] for row in run["rollouts"]] == [3.0, 3.0]
    assert all(row["baseline_kind"] == "initial_baseline" for row in run["rollouts"])
    assert [row["best_so_far"] for row in run["rollouts"]] == [13.0, 23.0]
    assert [row["breakthrough_gain"] for row in run["rollouts"]] == [10.0, 10.0]
    assert all(row["best_child_ids"] for row in run["rollouts"])
    final = [s for s in run["snapshots"] if s["phase"] == "attempt_final"]
    assert max(o["raw_score"] for o in final[0]["state_observations"]) == 103
    assert max(o["raw_score"] for o in final[1]["state_observations"]) > 103
    assert "subsequent bootstrap refreshes are excluded" in run["best_so_far_semantics"]
    frontier = derive_frontier_events(run)
    assert [event["kind"] for event in frontier["performance_events"]] == ["baseline", "improvement", "improvement"]
    assert [event["gain"] for event in frontier["performance_events"]] == [None, 10.0, 10.0]
    # This fixture's short AC constructions fail the task admission filter.
    assert all(not child["inserted"] for child in run["offspring"])
    assert [event["kind"] for event in frontier["events"]] == ["baseline"]
    assert frontier["summary"]["final_admitted_best_raw"] == 3.0


@pytest.mark.parametrize("task", ["first_autocorrelation_inequality", "second_autocorrelation_inequality"])
@pytest.mark.parametrize("selector", ["dft", "puct_no_lineage", "puct_hard_lineage"])
def test_missing_ac_pre_refresh_raw_stays_unknown_without_rank_or_post_refresh_fallback(tmp_path, task, selector):
    root, _, _ = _record_run(tmp_path, "valid_zero", task_id=task,
                             parent_selector=selector, refresh_bootstrap=True)
    bundle, _ = build_bundle([("AC unknown baseline", root)])
    run = bundle["runs"][0]
    baseline = run["initial_baseline"]
    assert baseline["status"] == "unavailable"
    assert baseline["value"] is None and baseline["state_ids"] == []
    assert baseline["missing_state_ids"] == ["initial_a", "initial_b", "initial_c"]
    assert "pre-refresh" in baseline["reason"]
    for row in run["rollouts"]:
        assert row["baseline_value"] is None
        assert row["baseline_kind"] == "initial_baseline_unavailable"
        assert row["best_so_far"] == row["raw_best"] == 0.0
        assert row["best_state_ids"] == []  # Valid zero children were not inserted.
        assert row["best_child_ids"]
        assert row["breakthrough_gain"] is None


def test_partial_ac_baseline_does_not_silently_use_only_known_initial_states(tmp_path):
    root, _, attempts = _record_run(tmp_path, "valid_zero",
                                    task_id="second_autocorrelation_inequality", refresh_bootstrap=True)
    _attest_initial_raw(attempts[0].path, omitted={"initial_b"})
    bundle, _ = build_bundle([("AC partial baseline", root)])
    baseline = bundle["runs"][0]["initial_baseline"]
    assert baseline["status"] == "unavailable" and baseline["value"] is None
    assert baseline["missing_state_ids"] == ["initial_b"]
    assert baseline["state_ids"] == []
    frontier = derive_frontier_events(bundle["runs"][0])
    assert frontier["events"] == []  # These valid zero-score proposals never entered the archive.
    assert [event["kind"] for event in frontier["performance_events"]] == ["first_observed"]
    assert frontier["performance_events"][0]["value"] == 0.0
    assert frontier["performance_events"][0]["gain"] is None
    assert frontier["summary"]["strict_improvement_count"] == 0


@pytest.mark.parametrize("selector", ["dft", "puct_no_lineage", "puct_hard_lineage"])
@pytest.mark.parametrize("omitted", ["initial_a", "initial_c"])
@pytest.mark.parametrize("scenario, raw_best", [("ordinary", 3.0), ("valid_zero", 0.0)])
def test_partial_immutable_baseline_cannot_claim_an_initial_best(tmp_path, selector, omitted, scenario, raw_best):
    root, _, attempts = _record_run(tmp_path, scenario, parent_selector=selector)
    _replace_immutable_initial_raw(attempts, {omitted: None})
    bundle, _ = build_bundle([("partial immutable baseline", root)])
    run = bundle["runs"][0]
    assert run["initial_baseline"] == {
        "status": "unavailable", "value": None, "state_ids": [],
        "source": "immutable_bootstrap_state_raw_score", "scope": "before_first_parent_refresh",
        "reason": "initial raw scores are unavailable for some immutable bootstrap states",
        "missing_state_ids": [omitted],
    }
    for row in run["rollouts"]:
        assert row["baseline_kind"] == "initial_baseline_unavailable"
        assert row["baseline_value"] is None
        assert row["best_so_far"] == row["raw_best"] == raw_best
        assert row["breakthrough_gain"] is None
        assert row["breakthrough_child_ids"] == []
    frontier = derive_frontier_events(run)
    assert [event["kind"] for event in frontier["performance_events"]] == ["first_observed"]
    assert frontier["performance_events"][0]["value"] == raw_best
    assert frontier["performance_events"][0]["gain"] is None
    assert [event["kind"] for event in frontier["events"]] == ["first_observed"]
    assert frontier["summary"]["strict_improvement_count"] == 0


def test_complete_immutable_zero_baseline_is_available(tmp_path):
    root, _, attempts = _record_run(tmp_path, "valid_zero")
    _replace_immutable_initial_raw(attempts, dict.fromkeys(("initial_a", "initial_b", "initial_c"), 0.0))
    bundle, _ = build_bundle([("zero initial baseline", root)])
    run = bundle["runs"][0]
    baseline = run["initial_baseline"]
    assert baseline["status"] == "available"
    assert baseline["value"] == 0.0
    assert baseline["state_ids"] == ["initial_a", "initial_b", "initial_c"]
    assert baseline["missing_state_ids"] == []
    assert all(row["baseline_kind"] == "initial_baseline" and row["baseline_value"] == 0.0
               for row in run["rollouts"])
    frontier = derive_frontier_events(run)
    assert [event["kind"] for event in frontier["events"]] == ["baseline"]
    assert frontier["events"][0]["value"] == 0.0
    nodes = {node["state_id"]: node for node in run["nodes"]}
    assert all(type(nodes[sid]["insertion_ordinal"]) is int for sid in baseline["state_ids"])
    first = min(baseline["state_ids"], key=lambda sid: nodes[sid]["insertion_ordinal"])
    assert frontier["events"][0]["state_ids"] == [first]
    assert frontier["summary"]["strict_improvement_count"] == 0


def test_immutable_baseline_and_pre_selection_historical_metrics_keep_their_scope(tmp_path):
    root, _, attempts = _record_run(tmp_path, "prior_event")
    bundle, _ = build_bundle([("immutable initial states", root)])
    run = bundle["runs"][0]
    assert run["initial_baseline"]["status"] == "available"
    assert run["initial_baseline"]["missing_state_ids"] == []
    assert run["initial_baseline"]["value"] == 3
    assert run["initial_baseline"]["state_ids"] == ["initial_c"]
    assert run["initial_baseline"]["source"] == "immutable_bootstrap_state_raw_score"
    for row in run["rollouts"]:
        before = next(s for s in run["snapshots"] if s["rollout_id"] == row["rollout_id"] and s["phase"] == "selection_input")
        after = next(s for s in run["snapshots"] if s["rollout_id"] == row["rollout_id"] and s["phase"] == "attempt_final")
        assert after["historical_metrics"] == row["tree"]
        expected = 0 if row["rollout_id"] == 0 else run["rollouts"][row["rollout_id"] - 1]["tree"]["max_depth"]
        assert before["historical_metrics"]["max_depth"] == expected
        assert before["historical_metrics"]["max_depth"] < after["historical_metrics"]["max_depth"]
    local, _ = build_bundle([("later leaf", attempts[1].path)])
    assert local["runs"][0]["initial_baseline"]["status"] == "unavailable"
    assert local["runs"][0]["initial_baseline"]["value"] is None
    assert local["runs"][0]["initial_baseline"]["state_ids"] == []
