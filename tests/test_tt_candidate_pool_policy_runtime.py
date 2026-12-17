from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest


ROOT = Path(__file__).resolve().parents[1]
OPENEVOLVE_ROOT = ROOT / "openevolve_adapted"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(OPENEVOLVE_ROOT) not in sys.path:
    sys.path.insert(0, str(OPENEVOLVE_ROOT))

from openevolve.evolving_gym.parent_selection import (  # noqa: E402
    CandidateSnapshot,
    DFTSelectionRequest,
    select_dft_parents,
)
from openevolve.evolving_gym.tt_sampler import (  # noqa: E402
    TTSamplerConfig,
    TTStateSampler,
)
from openevolve.evolving_gym.tt_state import TTState  # noqa: E402


def _load_slime_allocation_validator():
    path = ROOT / "slime/utils/arguments.py"
    module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    function = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_validate_canonical_dft_allocation_args"
    )
    namespace = {"Any": Any}
    exec(
        compile(
            ast.Module(body=[function], type_ignores=[]),
            filename=str(path),
            mode="exec",
        ),
        namespace,
    )
    return namespace["_validate_canonical_dft_allocation_args"]


_validate_canonical_dft_allocation_args = _load_slime_allocation_validator()


def _candidate(
    state_id: str,
    archive_index: int,
    value: float,
    path: tuple[str, ...],
) -> CandidateSnapshot:
    return CandidateSnapshot(
        state_id=state_id,
        archive_index=archive_index,
        state_value=value,
        ranking_depth=len(path) - 1,
        lineage_path_ids_root_to_self=path,
    )


def _request(
    *,
    allocation_type: str,
    candidates: tuple[CandidateSnapshot, ...],
    initial_state_ids: tuple[str, ...] = ("initial_a", "initial_b"),
) -> DFTSelectionRequest:
    return DFTSelectionRequest(
        candidates=candidates,
        history=(),
        current_rollout_id=0,
        r_target=2,
        k=2,
        frontier_prior_c=0.5,

        allocation_type=allocation_type,
        lc_lambda=1.0,
        initial_state_ids=initial_state_ids,

    )


def test_full_source_skips_top_m_and_exposes_lower_ranked_branch() -> None:
    candidates = (
        _candidate("a", 0, 0.9, ("initial_a", "shared", "a")),
        _candidate("b", 1, 0.9, ("initial_a", "shared", "b")),
        _candidate("c", 2, 0.9, ("initial_b", "other", "c")),
    )

    full_source = select_dft_parents(
        _request(
            allocation_type="max",
            candidates=candidates,
        )
    )

    assert full_source.diagnostics.candidate_pool_count == 3
    assert full_source.diagnostics.candidate_pool_policy == "full_source"
    assert full_source.selected_state_ids == ("a", "c")
    assert all(row.in_candidate_pool for row in full_source.ranked_candidates)
    assert [row.pool_rank for row in full_source.ranked_candidates] == [1, 2, 3]
    assert all(row.allocation_feature_path for row in full_source.ranked_candidates)
    assert len(full_source.allocation_trace_rows) == 3 + 2


def test_selector_has_no_pool_filter_knobs():
    assert "pool_multiplier" not in DFTSelectionRequest.__dataclass_fields__
    assert "candidate_pool_policy" not in DFTSelectionRequest.__dataclass_fields__
    assert "dft_candidate_pool_multiplier" not in TTSamplerConfig.__dataclass_fields__
    assert "dft_candidate_pool_policy" not in TTSamplerConfig.__dataclass_fields__


def test_full_source_validates_lineage_outside_quality_top_m() -> None:
    candidates = (
        _candidate("a", 0, 0.9, ("initial_a", "shared", "a")),
        _candidate("b", 1, 0.8, ("initial_a", "shared", "b")),
        _candidate("bad", 2, 0.7, ("not_initial", "other", "bad")),
    )
    with pytest.raises(ValueError, match="does not start at an initial state"):
        select_dft_parents(
            _request(
                allocation_type="max",
                candidates=candidates,
            )
        )


def _state(state_id: str, value: float) -> TTState:
    return TTState(
        id=state_id,
        program_id=f"program-{state_id}",
        parent_state_id=None,
        timestep=0,
        value=value,
        raw_score=-value,
        code=f"code-{state_id}",
        construction=[state_id],
        metadata={"state_id": state_id},
    )


def test_sampler_full_source_metadata_and_membership(tmp_path: Path) -> None:
    sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(tmp_path / "sampler.json"),
            parent_selector="dft",
            allocation_type="max",
            allocation_lambda_policy={"type": "constant", "value": 1.0},
            total_rollouts=2,
            dft_r_target=2,


        )
    )
    sampler.add_initial_states(
        [_state("a", 0.9), _state("b", 0.8), _state("c", 0.7)],
        save=False,
    )

    _picked, snapshot = sampler.sample_batch_with_context(
        1,
        lineage_blocking=False,
        parent_selector="dft",
        execution_context={
            "run_id": "run",
            "rollout_id": 0,
            "audit_attempt_uuid": "attempt-0",
            "selection_batch_id": "0:attempt-0:0",
            "requested_parent_batch_size": 1,
            "expected_rollouts_per_parent": 2,
        },
    )

    metadata = snapshot["strategy_attestation"]
    assert metadata["allocation_type"] == "max"
    assert len(snapshot["candidate_snapshots"]) == 3
    assert sorted(row["pool_rank"] for row in snapshot["candidate_snapshots"]) == [1, 2, 3]
    assert len(snapshot["allocation_steps"]) == 3
    assert len(snapshot["parent_selections"]) == 1


def test_slime_accepts_full_source_for_max_allocation() -> None:
    args = SimpleNamespace(
        tt_parent_selector="dft",
        tt_dft_r_target=2,
        tt_allocation_type="max",

        num_rollout=50,
    )
    _validate_canonical_dft_allocation_args(
        args,
        tt_lc_lambda=None,
        lambda_policy={"type": "centered_sigmoid_v1"},
    )
