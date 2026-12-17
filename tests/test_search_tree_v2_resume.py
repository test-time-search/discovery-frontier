"""Controlled sampler/evidence recovery; this does not restore model weights."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import test_tt_execution_evidence_v2_runtime as runtime
from openevolve.evolving_gym.execution_evidence_registry import load_execution_evidence_run_registry
from openevolve.evolving_gym.resume_evidence import restore_resume_evidence, save_resume_evidence
from slime.utils.tt_checkpoint_outputs import rollback_resume_outputs
from tools.tt_canonical_selector import derive, replay, verify
from tools.tt_canonical_selector.evidence import (
    EvidenceAdapterError, find_observed_attempt_dirs, load_observed_attempt,
)
from tools.tt_canonical_selector.search_tree import build_bundle


def _gym(tmp_path: Path, label: str, selector: str):
    gym = (
        runtime._make_gym(tmp_path, label=label, allocation_type="max", evidence_enabled=True)
        if selector == "dft" else
        runtime._make_puct_gym(tmp_path, label=label, parent_selector=selector)
    )
    gym.tt_total_rollouts = gym._tt_sampler.cfg.total_rollouts = 2
    gym._tt_sampler.cfg.max_buffer_size = 100
    gym._tt_sampler.cfg.topk_children = 0
    gym.config.template_variables["PROBLEM_TYPE"] = "erdos_min_overlap"
    return gym


def _round(gym, root: Path, rollout: int, attempt: str):
    """Use actual Gym updates, sampler events, V2 finalization and registry writes."""
    gym.begin_tt_execution_rollout(
        rollout_id=rollout, run_id=root.name,
        expected_rollouts_per_parent=2, requested_parent_batch_size=2,
        evidence_output_root=str(root), execution_attempt_uuid=attempt,
    )
    parents = gym._sample_tt_states(
        2, lineage_blocking=gym.tt_parent_selector == "puct_hard_lineage",
    )
    groups = []
    for slot, parent in enumerate(parents):
        base = runtime._selected_context(gym, parent)
        group = []
        for index in range(2):
            context = {**base, **gym._tt_execution.build_sample_metadata(base, index)}
            reward = float(10 * (rollout + 1) + slot + index)
            metrics = {"correctness": 1.0, "validity": 1.0, "reward": reward, "raw_score": reward}
            artifacts = {"current_solution": {"data": [[rollout, slot, index, reward]]}}
            gym._tt_update_from_result(
                context, runtime.Program(id=f"{attempt}-program-{slot}-{index}", code="candidate"),
                metrics, artifacts, sampler_save=False,
            )
            group.append(SimpleNamespace(
                metadata={"tt_context": context}, response="candidate", response_length=1,
                reward={"reward": reward, "metrics": metrics, "artifacts": artifacts},
            ))
        groups.append(group)
    leaf = gym._tt_execution_evidence_v2.artifact_root
    gym.flush_tt_sampler_execution(rollout, defer_evidence_completion=True)
    assert gym.write_tt_execution_evidence_v2_rollout(all_data=groups, train_data=groups) == str(leaf)
    return leaf, load_observed_attempt(leaf)


@pytest.mark.parametrize("selector", ["dft", "puct_hard_lineage", "puct_no_lineage"])
def test_restored_sampler_and_evidence_append_one_chosen_round_and_exclude_abandoned(tmp_path, monkeypatch, selector):
    root = tmp_path / f"resume-{selector}"
    monkeypatch.setenv("TT_LAUNCH_RUN_ID", "original-invocation")
    original = _gym(tmp_path, "original", selector)
    first_leaf, first = _round(original, root, 0, "accepted-zero")
    first_bytes = (first_leaf / "manifest.json").read_bytes()
    checkpoint = root / "rollout" / "sampler-resume-0.json"
    original._tt_sampler.save_resume_snapshot(str(checkpoint))
    checkpoint_hash = original._tt_sampler.resume_state_sha256()
    sidecar = save_resume_evidence(original, str(root), 0)
    saved = json.loads((root / sidecar).read_text())
    assert saved["state_ledger"]
    assert saved["insertion_indices"]

    # Complete a suffix using the original process, then exercise the real
    # recovery quarantine. The reader must not discover that abandoned branch.
    abandoned_leaf, abandoned = _round(original, root, 1, "abandoned-one")
    monkeypatch.setenv("TT_LAUNCH_RUN_ID", "restored-invocation")
    rollback_resume_outputs(str(root), 0, "restored-invocation", sidecar)
    assert not abandoned_leaf.exists()
    quarantined = root / "resume" / "abandoned" / "restored-invocation" / abandoned_leaf.relative_to(root)
    assert (quarantined / "manifest.json").is_file()

    restored = _gym(tmp_path, "restored", selector)
    restored._tt_sampler = runtime.TTStateSampler(
        replace(original._tt_sampler.cfg, file_path=str(tmp_path / "restored-sampler.json")),
        resume_snapshot_path=str(checkpoint),
    )
    assert restored._tt_sampler.resume_state_sha256() == checkpoint_hash
    restore_resume_evidence(restored, str(root), 0)
    assert restored._tt_execution_evidence_v2_state_ledger == saved["state_ledger"]
    assert restored._tt_execution_evidence_v2_insertion_indices == saved["insertion_indices"]
    assert restored._tt_resume_run_evidence.run_id == root.name
    resumed_leaf, resumed = _round(restored, root, 1, "accepted-one-after-resume")
    assert (first_leaf / "manifest.json").read_bytes() == first_bytes

    # The restored search boundary must choose the same next parents and
    # attest the same selector values as the uninterrupted boundary did.
    assert [r["selected_state_id"] for r in resumed.selectors] == [r["selected_state_id"] for r in abandoned.selectors]
    fields = ("candidate_state_id", "quality_score", "puct_q", "puct_bonus", "puct_score", "puct_visit_count", "pool_rank")
    assert [tuple(c.get(k) for k in fields) for c in resumed.candidates] == [tuple(c.get(k) for k in fields) for c in abandoned.candidates]

    registry = load_execution_evidence_run_registry(root / "records" / "execution_evidence_v2")
    assert [(a.rollout_id, a.attempt_id) for a in registry.chosen_attempts] == [(0, "accepted-zero"), (1, "accepted-one-after-resume")]
    assert {a.attempt_id for a in registry.attempts} == {"accepted-zero", "accepted-one-after-resume"}
    bundle, sources = build_bundle([("resumed", root)])
    run, = bundle["runs"]
    assert sources[0].attempt_paths == (first_leaf, resumed_leaf)
    assert run["run_id"] == root.name
    assert run["coverage"] == {"start": 0, "end": 1, "count": 2}
    assert [r["rollout_id"] for r in run["rollouts"]] == [0, 1]
    assert len(run["offspring"]) == len(first.children) + len(resumed.children) == 8
    assert len({c["child_attempt_id"] for c in run["offspring"]}) == 8
    assert {c["attempt_uuid"] for c in run["offspring"]} == {"accepted-zero", "accepted-one-after-resume"}
    assert not ({c["child_attempt_id"] for c in abandoned.children} & {c["child_attempt_id"] for c in run["offspring"]})
    assert all("abandoned-one" not in ref["attempt_path"] for node in run["nodes"] for ref in node["evidence_refs"])


def test_extended_search_tree_and_audits_keep_the_original_schedule(tmp_path, monkeypatch):
    root = tmp_path / "extended-search"
    monkeypatch.setenv("TT_LAUNCH_RUN_ID", "original")
    gym = _gym(tmp_path, "original", "dft")
    policy = {"type": "reverse_centered_sigmoid_v1"}
    gym.tt_allocation_lambda_policy_json = json.dumps(policy)
    sampler = runtime.TTStateSampler(replace(gym._tt_sampler.cfg, allocation_lambda_policy=policy))
    sampler.add_initial_states(list(gym._tt_sampler.iter_states()), save=False)
    gym._tt_sampler = sampler
    for rollout_id in range(2):
        _round(gym, root, rollout_id, f"original-{rollout_id}")

    for start, horizon in ((2, 4), (4, 6)):
        snapshot = root / "rollout" / f"sampler-{start}.json"
        gym._tt_sampler.save_resume_snapshot(str(snapshot))
        save_resume_evidence(gym, str(root), start - 1)
        monkeypatch.setenv("TT_LAUNCH_RUN_ID", f"extension-{horizon}")
        restored = _gym(tmp_path, f"resumed-{horizon}", "dft")
        restored._tt_sampler = runtime.TTStateSampler(
            replace(gym._tt_sampler.cfg, file_path=str(tmp_path / f"live-{horizon}.json")),
            resume_snapshot_path=str(snapshot),
        )
        origin = {} if start == 2 else {"resume": {"lambda_period": 2}}
        restored._tt_resume_manifest = {"origin_payload": origin}
        restored.tt_total_rollouts = restored._tt_sampler.continuation_horizon = horizon
        restored.tt_allocation_lambda_policy_json = json.dumps(
            restored._tt_sampler.selection_policy.semantic_object(), sort_keys=True, separators=(",", ":")
        )
        restore_resume_evidence(restored, str(root), start - 1)
        for rollout_id in range(start, horizon):
            _round(restored, root, rollout_id, f"continued-{rollout_id}")
        gym = restored

    out = tmp_path / "analysis"
    bundle, _ = build_bundle([("extended", root)], require_complete_run=True)
    run, = bundle["runs"]
    assert run["coverage"] == {"start": 0, "end": horizon - 1, "count": horizon}
    assert len(run["offspring"]) == 4 * horizon
    for command, action in ((derive, "online"), (replay, "pack")):
        target = out / action
        command.main([
            action, "--run", f"extended={root}", "--total-rollouts", str(horizon),
            "--raw-score-direction", "maximize", "--raw-score-thresholds", "4,6,12",
            "--out-dir", str(target),
        ])
        assert verify.verify_artifact(target)["status"] == "verified"
    batches = [json.loads(line) for line in (out / "pack/source_batches.jsonl").read_text().splitlines()]
    assert [b["source_lambda_progress"] for b in batches] == [0.0, 1.0] * (horizon // 2)
    assert all(b["source_lambda_policy"]["period"] == 2 for b in batches)

    evidence = root / "records/execution_evidence_v2"
    registry = evidence / "run_registry.json"
    registry.rename(tmp_path / "detached-registry.json")
    with pytest.raises(EvidenceAdapterError, match="unregistered v2 attempt"):
        find_observed_attempt_dirs(evidence, total_rollouts=horizon)
