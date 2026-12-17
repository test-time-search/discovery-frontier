from __future__ import annotations

import copy
import json
import sys
from dataclasses import fields, replace
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "openevolve_adapted"))

from openevolve.evolving_gym.tt_sampler import TTSamplerConfig, TTStateSampler
from openevolve.evolving_gym.tt_state import TTState


def _sampler(tmp_path, **kwargs):
    return TTStateSampler(
        TTSamplerConfig(file_path=str(tmp_path / "sampler.json"), **kwargs)
    )


def _content(sampler, state):
    return (
        sampler._state_key_locked(state),
        sampler._state_key_audit_locked(state),
        sampler._state_content_hashes_locked(state),
    )


def test_repeated_audit_reuses_keys_and_raw_content_hashes(tmp_path, monkeypatch):
    sampler = _sampler(tmp_path)
    state = TTState(id="root", construction=[1.0, -0.0], code="candidate", value=1.0)
    sampler.add_initial_state(state, save=False)
    calls = {"key": 0, "hash": 0}
    compute_key, hash_text = sampler._compute_state_key_locked, sampler._hash_text

    def count_key(state):
        calls["key"] += 1
        return compute_key(state)

    def count_hash(value):
        calls["hash"] += 1
        return hash_text(value)

    monkeypatch.setattr(sampler, "_compute_state_key_locked", count_key)
    monkeypatch.setattr(sampler, "_hash_text", count_hash)
    first = sampler.execution_state_fact(state)
    assert calls == {"key": 1, "hash": 3}
    for _ in range(10):
        assert sampler.execution_state_fact(state) == first
    state.value = 9.0
    assert sampler.execution_state_fact(state)["state_value"] == 9.0
    assert calls == {"key": 1, "hash": 3}


def test_equal_numeric_keys_keep_distinct_raw_hashes_and_state_local_cache(tmp_path):
    sampler = _sampler(tmp_path)
    states = [TTState(id="same-id", construction=value) for value in ([1], [1.0], [True])]
    values = [_content(sampler, state) for state in states]
    assert len({value[0] for value in values}) == 1
    assert len({value[1] for value in values}) == 1
    assert len({value[2][0] for value in values}) == 3


@pytest.mark.parametrize("replacement", [[], [2.0], {"nested": [3]}, None])
def test_construction_replacement_and_code_change_invalidate_cache(tmp_path, replacement):
    sampler = _sampler(tmp_path)
    state = TTState(construction=[1], code="old")
    before = _content(sampler, state)
    state.construction = replacement
    state.code = "new"
    actual = _content(sampler, state)
    fresh = TTState(construction=replacement, code="new")
    assert actual == _content(sampler, fresh)
    assert actual != before


@pytest.mark.parametrize("construction", [None, [1]])
def test_code_change_alone_refreshes_content_digest_and_fallback_key(tmp_path, construction):
    sampler = _sampler(tmp_path)
    state = TTState(construction=construction, code="old")
    before = _content(sampler, state)
    state.code = "new"
    actual = _content(sampler, state)
    assert actual == _content(sampler, TTState(construction=construction, code="new"))
    assert actual[2][1] != before[2][1]
    assert (actual[0] != before[0]) is (construction is None)


@pytest.mark.parametrize("raises", [False, True])
def test_refresh_invalidates_before_and_after_in_place_mutation(tmp_path, raises):
    sampler = _sampler(tmp_path)
    state = TTState(id="root", construction=[1], code="root")
    sampler.add_initial_state(state, save=False)
    before = _content(sampler, state)

    def refresh(state):
        assert "_tt_content_cache" not in state.__dict__
        state.construction.append(2)
        _content(sampler, state)
        state.construction.append(3)
        if raises:
            raise RuntimeError("refresh failed after mutation")

    sampler.cfg.refresh_initial_hook = refresh
    if raises:
        with pytest.raises(RuntimeError, match="after mutation"):
            sampler._refresh_initial_state_locked(state)
    else:
        sampler._refresh_initial_state_locked(state)
    assert "_tt_content_cache" not in state.__dict__
    assert _content(sampler, state) == _content(sampler, TTState(construction=[1, 2, 3], code="root"))
    assert _content(sampler, state) != before


@pytest.mark.parametrize("commit", [False, True])
def test_warm_cache_survives_staged_refresh_rollback_and_commit(tmp_path, commit):
    sampler = _sampler(tmp_path, parent_selector="puct_no_lineage")
    state = TTState(id="root", construction=[1], code="root", value=1.0)
    sampler.add_initial_state(state, save=False)
    before = _content(sampler, state)
    before_state = copy.deepcopy(state.to_dict())

    def refresh(state):
        state.construction.append(2)
        state.code = "refreshed"

    sampler.cfg.refresh_initial_hook = refresh
    selected, _, transaction = sampler.sample_batch_with_context_staged(
        1, lineage_blocking=False,
        execution_context={"rollout_id": 0, "run_id": "cache", "selection_batch_id": "batch"},
        parent_selector="puct_no_lineage",
    )
    assert state.to_dict() == before_state
    assert _content(sampler, state) == before
    assert state._tt_content_cache["construction"] is state.construction
    assert selected[0].construction == [1, 2]
    after = _content(sampler, selected[0])
    assert after != before
    if commit:
        sampler.commit_staged_selection(transaction)
        assert state.to_dict() == selected[0].to_dict()
        assert _content(sampler, state) == after
    else:
        sampler.discard_staged_selection(transaction)
        assert state.to_dict() == before_state
        assert _content(sampler, state) == before
    assert state._tt_content_cache["construction"] is state.construction


def test_warm_cache_does_not_change_live_or_resume_serialization(tmp_path):
    sampler = _sampler(tmp_path)
    state = TTState(id="root", construction=[1.0, -0.0], code="root")
    sampler.add_initial_state(state, save=False)
    cold_digest = sampler.resume_state_sha256()
    original_fields = {field.name for field in fields(TTState)}
    _content(sampler, state)
    assert set(state.to_dict()) == original_fields
    assert sampler.resume_state_sha256() == cold_digest
    sampler.write_live_state()
    snapshot = tmp_path / "resume.json"
    sampler.save_resume_snapshot(str(snapshot))
    assert "_tt_content_cache" not in json.dumps(json.loads(snapshot.read_text()))
    assert "_tt_content_cache" not in Path(sampler.cfg.file_path).read_text()
    restored = TTStateSampler(
        replace(sampler.cfg, file_path=str(tmp_path / "restored.json")),
        resume_snapshot_path=str(snapshot),
    )
    assert restored.resume_state_sha256() == cold_digest
    assert _content(restored, restored._states[0]) == _content(sampler, state)
