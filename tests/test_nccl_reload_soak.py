from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from tools.nccl_reload_soak import CycleSample, _build_group_specs, _parse_args, _summarize_rank


REPO_ROOT = Path(__file__).resolve().parents[1]


def _samples(
    cycles: int,
    *,
    fd_by_cycle: dict[int, int] | None = None,
    lifecycle_by_cycle: dict[int, float] | None = None,
) -> list[CycleSample]:
    fd_by_cycle = fd_by_cycle or {}
    lifecycle_by_cycle = lifecycle_by_cycle or {}
    samples: list[CycleSample] = []
    for cycle in range(1, cycles + 1):
        fd = fd_by_cycle.get(cycle, 100)
        lifecycle = lifecycle_by_cycle.get(cycle, 0.3)
        samples.append(
            CycleSample(
                cycle=cycle,
                destroy_seconds=lifecycle / 3,
                reload_seconds=lifecycle * 2 / 3,
                lifecycle_seconds=lifecycle,
                fd_before=fd,
                fd_after_destroy=fd - 10,
                fd_after_reload=fd,
                fd_stable=fd,
                system_file_allocated=1_000,
                generation=2 * cycle,
                registered_group_count=20,
                active_group_count=20,
            )
        )
    return samples


def test_cli_requires_acceptance_baseline_and_positive_parallel_sizes() -> None:
    with pytest.raises(SystemExit) as cycles_error:
        _parse_args(
            [
                "--cycles",
                "19",
                "--tensor-parallel-size",
                "1",
                "--pipeline-parallel-size",
                "4",
            ]
        )
    assert cycles_error.value.code == 2

    with pytest.raises(SystemExit) as size_error:
        _parse_args(["--tensor-parallel-size", "0", "--pipeline-parallel-size", "4"])
    assert size_error.value.code == 2


@pytest.mark.parametrize(
    ("world_size", "tp_size", "pp_size", "expected_dp_size", "expected_group_count"),
    [(4, 1, 4, 1, 11), (8, 2, 1, 4, 30)],
)
def test_megatron_equivalent_group_specs(
    world_size: int,
    tp_size: int,
    pp_size: int,
    expected_dp_size: int,
    expected_group_count: int,
) -> None:
    dp_size, specs = _build_group_specs(world_size, tp_size, pp_size)

    assert dp_size == expected_dp_size
    assert len(specs) == expected_group_count
    assert all(spec.ranks for spec in specs)
    assert all(len(spec.ranks) == len(set(spec.ranks)) for spec in specs)
    assert all(0 <= rank < world_size for spec in specs for rank in spec.ranks)
    assert any(len(spec.ranks) == 1 for spec in specs)
    assert any(spec.name.startswith("embedding.") for spec in specs)


def test_group_specs_reject_non_divisible_world() -> None:
    with pytest.raises(ValueError, match="must be divisible"):
        _build_group_specs(world_size=8, tp_size=3, pp_size=1)


def test_twenty_cycle_summary_is_only_short_acceptance() -> None:
    summary = _summarize_rank(
        rank=0,
        samples=_samples(20),
        transition_timeout_seconds=120,
    )

    assert summary["passed"] is True
    assert summary["final_generation"] == 40
    assert summary["fd"]["tail_plateau_applicable"] is False
    assert summary["fd"]["tail_plateau_reason"] == "requires at least 120 cycles"
    assert summary["timing"]["p95_ratio_applicable"] is False
    assert summary["timing"]["p95_ratio_reason"] == "requires at least 120 cycles"


def test_twenty_cycle_summary_rejects_warm_fd_spike() -> None:
    summary = _summarize_rank(
        rank=0,
        samples=_samples(20, fd_by_cycle={20: 140}),
        transition_timeout_seconds=120,
    )

    assert summary["passed"] is False
    assert summary["fd"]["max_pass"] is False
    assert any("FD warm maximum" in failure for failure in summary["failures"])


def test_120_cycle_summary_accepts_stable_fd_and_timing() -> None:
    summary = _summarize_rank(
        rank=0,
        samples=_samples(120),
        transition_timeout_seconds=120,
    )

    assert summary["passed"] is True
    assert summary["final_generation"] == 240
    assert summary["fd"]["tail_cycles"] == [111, 120]
    assert summary["fd"]["tail_pass"] is True
    assert summary["timing"]["tail_cycles"] == [101, 120]
    assert summary["timing"]["ratio_pass"] is True


def test_120_cycle_summary_rejects_fd_and_timing_regressions() -> None:
    fd_by_cycle = {cycle: 109 for cycle in range(111, 121)}
    lifecycle_by_cycle = {cycle: 0.7 for cycle in range(101, 121)}
    summary = _summarize_rank(
        rank=0,
        samples=_samples(120, fd_by_cycle=fd_by_cycle, lifecycle_by_cycle=lifecycle_by_cycle),
        transition_timeout_seconds=120,
    )

    assert summary["passed"] is False
    assert summary["fd"]["tail_pass"] is False
    assert summary["timing"]["ratio_pass"] is False
    assert len(summary["failures"]) == 2


def test_module_help_does_not_require_cuda() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "tools.nccl_reload_soak", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "--tensor-parallel-size" in result.stdout
    assert "--pipeline-parallel-size" in result.stdout
