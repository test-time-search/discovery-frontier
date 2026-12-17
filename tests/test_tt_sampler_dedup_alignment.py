from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from upstream_reference_support import reference_root


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "openevolve_adapted"))

from openevolve.evolving_gym.tt_sampler import TTSamplerConfig, TTStateSampler
from openevolve.evolving_gym.tt_state import TTState


@pytest.fixture
def upstream(monkeypatch):
    """Load the actual sampler without the package's eager Tinker/chz imports."""
    base = reference_root() / "ttt_discover"
    for name, path in (
        ("ttt_discover", base),
        ("ttt_discover.tinker_utils", base / "tinker_utils"),
        ("ttt_discover.rl", base / "rl"),
    ):
        package = types.ModuleType(name)
        package.__path__ = [str(path)]
        monkeypatch.setitem(sys.modules, name, package)
    # These RL types are imported only for State/Experience annotations. No
    # sampler, state, persistence, or numeric function is mocked or copied.
    rl_types = types.ModuleType("ttt_discover.rl.types")
    rl_types.Action = object
    rl_types.StepResult = object
    monkeypatch.setitem(sys.modules, rl_types.__name__, rl_types)
    modules = {}
    for leaf in ("state", "best_sequence_utils", "sampler"):
        name = f"ttt_discover.tinker_utils.{leaf}"
        spec = importlib.util.spec_from_file_location(name, base / "tinker_utils" / f"{leaf}.py")
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        modules[leaf] = module
    return types.SimpleNamespace(State=modules["state"].State, PUCTSampler=modules["sampler"].PUCTSampler)


@pytest.mark.parametrize(
    ("left", "right", "equal"),
    [
        ([1, 2], [1.0, 2.0], True),
        ([-0.0, 1], [0.0, 1.0], True),
        ([2**53], [float(2**53)], True),
        ([2**53 + 1], [float(2**53)], False),
        ([0.1], [np.nextafter(0.1, 1.0)], False),
        (np.array([1, 0], dtype=np.int64), np.array([1.0, -0.0]), True),
        ([np.float32(0.1)], [float(np.float32(0.1))], True),
        ([True, False], [1.0, -0.0], True),
        (np.array([True, False]), [1, 0], True),
    ],
)
def test_numeric_construction_keys_match_actual_upstream(tmp_path, upstream, left, right, equal):
    sampler = TTStateSampler(TTSamplerConfig(file_path=str(tmp_path / "local.json")))
    local_states = [TTState(construction=value, code=f"different-code-{i}") for i, value in enumerate((left, right))]
    upstream_states = [
        upstream.State(timestep=0, construction=value, code=f"different-code-{i}")
        for i, value in enumerate((left, right))
    ]
    upstream_keys = [upstream.PUCTSampler._get_construction_key(None, state) for state in upstream_states]
    assert (upstream_keys[0] == upstream_keys[1]) is equal
    local_keys = [sampler._state_key_locked(state) for state in local_states]
    assert (local_keys[0] == local_keys[1]) is equal
    audit_keys = [sampler._state_key_audit_locked(state) for state in local_states]
    assert (audit_keys[0] == audit_keys[1]) is equal
    assert local_states[0].construction is left
    assert local_states[1].construction is right
    assert local_states[0].code != local_states[1].code


@pytest.mark.parametrize("construction", [None, [], ()])
def test_empty_construction_keeps_exact_code_dedup(tmp_path, upstream, construction):
    sampler = TTStateSampler(TTSamplerConfig(file_path=str(tmp_path / "local.json")))
    for code in ("x = 1", "x=1", ""):
        state = TTState(construction=construction, code=code)
        upstream_state = upstream.State(timestep=0, construction=construction, code=code)
        key = upstream.PUCTSampler._get_construction_key(None, upstream_state)
        assert sampler._state_key_locked(state) == (("code", key) if key else None)


@pytest.mark.parametrize("construction", [[[1.0], [2.0]], {"x": [1.0]}, [1.0, "x"], [float("inf")]])
def test_other_construction_shapes_keep_existing_json_key(tmp_path, construction):
    sampler = TTStateSampler(TTSamplerConfig(file_path=str(tmp_path / "local.json")))
    assert sampler._state_key_locked(TTState(construction=construction)) == (
        "construction", json.dumps(construction, sort_keys=True, default=str)
    )


def _sampler_pair(tmp_path, upstream, label):
    class Env:
        state_type = upstream.State
        construction_length_limits = (1000, 100000)

        @classmethod
        def create_initial_state(cls, _problem_type):
            return upstream.State(id="root", timestep=-1, value=0.0, construction=[], code="root")

    up = upstream.PUCTSampler(str(tmp_path / f"{label}_up.json"), Env, topk_children=2)
    local = TTStateSampler(TTSamplerConfig(file_path=str(tmp_path / f"{label}_local.json"), topk_children=2))
    local.add_initial_state(TTState(id="root", timestep=-1, value=0.0, code="root"), save=False)
    return up, local


def _apply_pair(up, local, upstream, event):
    child_id, parent_id, value, construction = event
    up_parent = next(state for state in up._states if state.id == parent_id)
    if value is None:
        up.record_failed_rollout(up_parent)
        local.record_failed_rollout(parent_id)
        return
    up.update_states(
        [upstream.State(id=child_id, timestep=0, value=value, construction=construction, code=child_id)],
        [up_parent], save=False,
    )
    local.update(
        TTState(id=child_id, value=value, construction=construction, code=child_id,
                 metadata={"problem_type": "first_autocorrelation_inequality"}),
        parent_id, save=False,
    )


def _snapshot(sampler):
    return (sampler._n.copy(), sampler._m.copy(), sampler._T, [state.id for state in sampler._states])


@pytest.mark.parametrize("infrastructure_failed", [False, True])
def test_gym_failed_rollouts_keep_upstream_parent_ancestor_visits(
    tmp_path, upstream, infrastructure_failed,
):
    from openevolve.evolving_gym.single_task_gym import SingleTaskEvolvingGym

    up, local = _sampler_pair(tmp_path, upstream, "failed-rollouts")
    for event in (("middle", "root", 1.0, [1] * 1000), ("parent", "middle", 2.0, [2] * 1000)):
        _apply_pair(up, local, upstream, event)
    up_parent = next(state for state in up._states if state.id == "parent")
    gym = object.__new__(SingleTaskEvolvingGym)
    gym._tt_sampler = local
    gym._active_tt_discover_family = lambda: None
    gym.evolving_gym_mode = "tt_discover"
    snapshot = local.parent_snapshot_for_state("parent")
    state_ids_before = [state.id for state in local._states]
    n_before, m_before, t_before = local._n.copy(), local._m.copy(), local._T

    for index in range(64):
        # Even contradictory partial scores must not create a successful child.
        metrics = {"correctness": 1.0, "validity": 1.0, "reward": 9.0, "raw_score": 9.0,
                   "combined_score": 9.0, "rl_normalized_reward": 9.0} if infrastructure_failed else {
            "correctness": 0.0, "validity": 0.0, "reward": 0.0, "raw_score": None,
        }
        artifacts = {"infrastructure_status": "failed", "error_type": "ahc_worker_thread_resource_exhausted"} if infrastructure_failed else {}
        child = types.SimpleNamespace(id=f"failed-{index}", metrics=dict(metrics))
        status = gym._tt_update_from_result({"state_id": "parent", **snapshot}, child, metrics, artifacts)
        up.record_failed_rollout(up_parent)
        assert status == "rejected_recorded"
        assert metrics == {"correctness": 0.0, "validity": 0.0, "reward": 0.0, "raw_score": None}
        if infrastructure_failed:
            assert artifacts["infrastructure_status"] == "failed"
            assert child.metrics == metrics

    assert _snapshot(up) == _snapshot(local)
    assert local._T == t_before + 64
    assert all(local._n[state_id] == n_before.get(state_id, 0) + 64 for state_id in ("root", "middle", "parent"))
    assert local._m == m_before
    assert [state.id for state in local._states] == state_ids_before


def test_numeric_duplicate_does_not_displace_distinct_child_from_topk(tmp_path, upstream):
    up, local = _sampler_pair(tmp_path, upstream, "topk")
    for event in (
        ("ints", "root", 2.0, [1] * 1000),
        ("floats", "root", 2.0, [1.0] * 1000),
        ("distinct", "root", 1.0, [0.5] * 1000),
    ):
        _apply_pair(up, local, upstream, event)
    up.flush(1)
    local.flush()
    assert _snapshot(up) == _snapshot(local)
    assert [state.id for state in local._states] == ["root", "ints", "distinct"]
    assert local._n["root"] == local._T == 3
    assert local._states[1].construction == [1] * 1000
    assert isinstance(local._states[1].construction[0], int)


@pytest.mark.parametrize(("b_first", "expected"), [(False, ["a", "q"]), (True, ["b", "p"])])
def test_same_order_deferred_outcomes_preserve_actual_upstream_parent_selection(tmp_path, upstream, b_first, expected):
    immediate = _sampler_pair(tmp_path, upstream, "immediate")
    deferred = _sampler_pair(tmp_path, upstream, "deferred")
    for pair in (immediate, deferred):
        for event in (("p", "root", 1.0, []), ("q", "root", 1.0, [])):
            _apply_pair(*pair, upstream, event)
    # All parents are already fixed; evaluation order is retained. A duplicate
    # from another parent and a failed trajectory must not disappear in replay.
    completed = []
    children = [("a", "p", 5.0, [1] * 1000), ("b", "q", 5.0, [1.0] * 1000)]
    if b_first:
        children.reverse()
    for event in (children[0], ("failed", "q", None, []), children[1]):
        _apply_pair(*immediate, upstream, event)
        completed.append(event)
    for event in completed:
        _apply_pair(*deferred, upstream, event)
    for up, local in (immediate, deferred):
        up.flush(1)
        local.flush()
        assert _snapshot(up) == _snapshot(local)
        assert [state.id for state in up.sample_states(2)] == expected
        assert [state.id for state in local.sample_batch(2, parent_selector="puct_hard_lineage")] == expected
    assert _snapshot(immediate[0]) == _snapshot(deferred[0])
