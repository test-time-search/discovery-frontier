"""HPC-only soak test for slime's reloadable NCCL process groups.

Run this module under ``torchrun`` on a single GPU node.  It does not load a
model.  Instead, it builds a deterministic Megatron-equivalent TP/PP/DP group
grid (plus embedding and singleton groups), repeatedly destroys and restores
WORLD, and verifies NCCL and the canonical raw Gloo group after every reload.

Examples::

    torchrun --standalone --nproc-per-node=4 -m tools.nccl_reload_soak \
      --cycles 20 --tensor-parallel-size 1 --pipeline-parallel-size 4

    torchrun --standalone --nproc-per-node=8 -m tools.nccl_reload_soak \
      --cycles 120 --tensor-parallel-size 2 --pipeline-parallel-size 1

The output is line-oriented JSON prefixed with ``[nccl-reload-soak]`` so a
Slurm log can be audited without a separate artifact writer.  The 120-cycle
configuration applies the planned cycle 11--20 versus 111--120 FD plateau and
cycle 11--30 versus 101--120 lifecycle latency checks.  A 20-cycle run is only
a short topology/correctness test: it still enforces generation, group-count,
collective, warm-window FD-spike, and per-transition timeout checks, but its
output explicitly marks both 120-cycle trend criteria as not applicable.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta
from typing import Any


LOG_PREFIX = "[nccl-reload-soak]"
FD_TAIL_ALLOWANCE = 8
FD_MAX_ALLOWANCE = 32
LIFECYCLE_P95_RATIO_LIMIT = 2.0
MIN_CYCLES = 20


@dataclass(frozen=True)
class GroupSpec:
    name: str
    ranks: tuple[int, ...]


@dataclass
class CycleSample:
    cycle: int
    destroy_seconds: float
    reload_seconds: float
    lifecycle_seconds: float
    fd_before: int | None
    fd_after_destroy: int | None
    fd_after_reload: int | None
    fd_stable: int | None
    system_file_allocated: int | None
    generation: int
    registered_group_count: int
    active_group_count: int


def _emit(**payload: Any) -> None:
    print(f"{LOG_PREFIX} {json.dumps(payload, sort_keys=True, separators=(',', ':'))}", flush=True)


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return parsed


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stress slime's NCCL WORLD/subgroup destroy-reload lifecycle under torchrun.",
    )
    parser.add_argument(
        "--cycles",
        type=_positive_int,
        default=MIN_CYCLES,
        help=f"Number of complete destroy/reload cycles (minimum: {MIN_CYCLES}; default: {MIN_CYCLES}).",
    )
    parser.add_argument("--tensor-parallel-size", type=_positive_int, required=True)
    parser.add_argument("--pipeline-parallel-size", type=_positive_int, required=True)
    parser.add_argument(
        "--timeout-seconds",
        type=_positive_float,
        default=120.0,
        help="Process-group timeout and maximum accepted duration of one destroy or reload transition.",
    )
    parser.add_argument(
        "--local-rank",
        "--local_rank",
        type=_nonnegative_int,
        default=None,
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args(argv)
    if args.cycles < MIN_CYCLES:
        parser.error(f"--cycles must be at least {MIN_CYCLES} so the FD baseline window exists")
    return args


def _read_fd_count() -> int | None:
    try:
        return len(os.listdir("/proc/self/fd"))
    except OSError:
        return None


def _read_system_file_allocated() -> int | None:
    try:
        with open("/proc/sys/fs/file-nr", encoding="utf-8") as handle:
            return int(handle.read().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def _nearest_rank_percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        raise ValueError("percentile input must not be empty")
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[index]


def _median(values: Sequence[int]) -> float:
    if not values:
        raise ValueError("median input must not be empty")
    ordered = sorted(values)
    midpoint = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[midpoint])
    return (ordered[midpoint - 1] + ordered[midpoint]) / 2.0


def _grid_rank(dp_rank: int, pp_rank: int, tp_rank: int, *, pp_size: int, tp_size: int) -> int:
    return (dp_rank * pp_size + pp_rank) * tp_size + tp_rank


def _build_group_specs(world_size: int, tp_size: int, pp_size: int) -> tuple[int, list[GroupSpec]]:
    model_parallel_size = tp_size * pp_size
    if world_size % model_parallel_size != 0:
        raise ValueError(
            f"WORLD_SIZE={world_size} must be divisible by tensor_parallel_size * "
            f"pipeline_parallel_size={model_parallel_size}"
        )
    dp_size = world_size // model_parallel_size
    specs: list[GroupSpec] = []

    # Every rank calls new_group for every spec in this exact order, matching
    # Megatron's global-order construction requirement for overlapping groups.
    for dp_rank in range(dp_size):
        for pp_rank in range(pp_size):
            ranks = tuple(
                _grid_rank(dp_rank, pp_rank, tp_rank, pp_size=pp_size, tp_size=tp_size)
                for tp_rank in range(tp_size)
            )
            specs.append(GroupSpec(name=f"tp.dp{dp_rank}.pp{pp_rank}", ranks=ranks))

    for dp_rank in range(dp_size):
        for tp_rank in range(tp_size):
            ranks = tuple(
                _grid_rank(dp_rank, pp_rank, tp_rank, pp_size=pp_size, tp_size=tp_size)
                for pp_rank in range(pp_size)
            )
            specs.append(GroupSpec(name=f"pp.dp{dp_rank}.tp{tp_rank}", ranks=ranks))

    for pp_rank in range(pp_size):
        for tp_rank in range(tp_size):
            ranks = tuple(
                _grid_rank(dp_rank, pp_rank, tp_rank, pp_size=pp_size, tp_size=tp_size)
                for dp_rank in range(dp_size)
            )
            specs.append(GroupSpec(name=f"dp.pp{pp_rank}.tp{tp_rank}", ranks=ranks))

    for dp_rank in range(dp_size):
        for tp_rank in range(tp_size):
            first = _grid_rank(dp_rank, 0, tp_rank, pp_size=pp_size, tp_size=tp_size)
            last = _grid_rank(dp_rank, pp_size - 1, tp_rank, pp_size=pp_size, tp_size=tp_size)
            embedding_ranks = (first,) if first == last else (first, last)
            specs.append(GroupSpec(name=f"embedding.dp{dp_rank}.tp{tp_rank}", ranks=embedding_ranks))
            # Megatron also caches a first-stage position-embedding group.  It
            # is deliberately singleton here to exercise its reload path.
            specs.append(GroupSpec(name=f"position_embedding.dp{dp_rank}.tp{tp_rank}", ranks=(first,)))

    return dp_size, specs


def _create_groups(dist: Any, specs: Sequence[GroupSpec]) -> list[Any]:
    return [dist.new_group(ranks=list(spec.ranks), backend="nccl") for spec in specs]


def _expected_sum(ranks: Sequence[int], cycle: int, world_size: int) -> int:
    return sum(ranks) + len(ranks) * cycle * world_size


def _check_collectives(
    *,
    torch: Any,
    dist: Any,
    device: Any,
    rank: int,
    world_size: int,
    cycle: int,
    group_specs: Sequence[GroupSpec],
    group_handles: Sequence[Any],
    gloo_group: Any,
) -> list[str]:
    failures: list[str] = []
    world_value = torch.tensor([rank + cycle * world_size], dtype=torch.int64, device=device)
    dist.all_reduce(world_value)
    expected_world = _expected_sum(range(world_size), cycle, world_size)
    actual_world = int(world_value.item())
    if actual_world != expected_world:
        failures.append(f"WORLD checksum mismatch: expected {expected_world}, got {actual_world}")

    for spec, handle in zip(group_specs, group_handles, strict=True):
        if rank not in spec.ranks:
            continue
        value = torch.tensor([rank + cycle * world_size], dtype=torch.int64, device=device)
        dist.all_reduce(value, group=handle)
        expected = _expected_sum(spec.ranks, cycle, world_size)
        actual = int(value.item())
        if actual != expected:
            failures.append(f"{spec.name} checksum mismatch: expected {expected}, got {actual}")

    gloo_value = torch.tensor([rank + cycle * world_size], dtype=torch.int64)
    dist.all_reduce(gloo_value, group=gloo_group)
    actual_gloo = int(gloo_value.item())
    if actual_gloo != expected_world:
        failures.append(f"raw Gloo checksum mismatch: expected {expected_world}, got {actual_gloo}")
    return failures


def _snapshot_fields(snapshot: dict[str, Any]) -> tuple[int, int, int]:
    return (
        int(snapshot["generation"]),
        int(snapshot["registered_group_count"]),
        int(snapshot["active_group_count"]),
    )


def _sync_failures(torch: Any, dist: Any, gloo_group: Any, failures: Sequence[str]) -> bool:
    failed = torch.tensor([int(bool(failures))], dtype=torch.int32)
    dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=gloo_group)
    return bool(int(failed.item()))


def _summarize_rank(
    *,
    rank: int,
    samples: Sequence[CycleSample],
    transition_timeout_seconds: float,
) -> dict[str, Any]:
    failures: list[str] = []
    fd_values_available = all(sample.fd_stable is not None for sample in samples)
    full_trend_criteria_applicable = len(samples) >= 120
    fd_metrics: dict[str, Any] = {
        "available": fd_values_available,
        "baseline_cycles": [11, 20],
        "tail_plateau_applicable": full_trend_criteria_applicable,
    }
    if fd_values_available:
        stable_fds = [int(sample.fd_stable) for sample in samples if sample.fd_stable is not None]
        baseline_fd = _median(stable_fds[10:20])
        warm_fd_max = max(stable_fds[10:])
        max_pass = warm_fd_max <= baseline_fd + FD_MAX_ALLOWANCE
        fd_metrics.update(
            {
                "baseline_median": baseline_fd,
                "warm_max": warm_fd_max,
                "max_allowance": FD_MAX_ALLOWANCE,
                "max_pass": max_pass,
            }
        )
        if full_trend_criteria_applicable:
            tail_fd = _median(stable_fds[-10:])
            tail_pass = tail_fd <= baseline_fd + FD_TAIL_ALLOWANCE
            fd_metrics.update(
                {
                    "tail_cycles": [len(samples) - 9, len(samples)],
                    "tail_median": tail_fd,
                    "tail_allowance": FD_TAIL_ALLOWANCE,
                    "tail_pass": tail_pass,
                }
            )
            if not tail_pass:
                failures.append(
                    f"FD cycle {len(samples) - 9}-{len(samples)} median {tail_fd} exceeds cycle 11-20 baseline "
                    f"{baseline_fd} + {FD_TAIL_ALLOWANCE}"
                )
        else:
            fd_metrics["tail_plateau_reason"] = "requires at least 120 cycles"
        if not max_pass:
            failures.append(
                f"FD warm maximum {warm_fd_max} exceeds cycle 11-20 baseline {baseline_fd} + {FD_MAX_ALLOWANCE}"
            )
    else:
        fd_metrics["reason"] = "/proc/self/fd unavailable; best-effort FD criteria not evaluated"

    lifecycle_seconds = [sample.lifecycle_seconds for sample in samples]
    timing_metrics: dict[str, Any] = {
        "transition_limit_seconds": transition_timeout_seconds,
        "max_destroy_seconds": max(sample.destroy_seconds for sample in samples),
        "max_reload_seconds": max(sample.reload_seconds for sample in samples),
        "p95_ratio_applicable": full_trend_criteria_applicable,
    }
    if full_trend_criteria_applicable:
        baseline_p95 = _nearest_rank_percentile(lifecycle_seconds[10:30], 0.95)
        tail_p95 = _nearest_rank_percentile(lifecycle_seconds[-20:], 0.95)
        ratio_pass = tail_p95 <= baseline_p95 * LIFECYCLE_P95_RATIO_LIMIT
        timing_metrics.update(
            {
                "baseline_cycles": [11, 30],
                "baseline_p95_seconds": baseline_p95,
                "tail_cycles": [len(samples) - 19, len(samples)],
                "tail_p95_seconds": tail_p95,
                "ratio_limit": LIFECYCLE_P95_RATIO_LIMIT,
                "ratio_pass": ratio_pass,
            }
        )
        if not ratio_pass:
            failures.append(
                f"lifecycle tail p95 {tail_p95:.6f}s exceeds baseline p95 {baseline_p95:.6f}s "
                f"* {LIFECYCLE_P95_RATIO_LIMIT}"
            )
    else:
        timing_metrics["p95_ratio_reason"] = "requires at least 120 cycles"

    return {
        "rank": rank,
        "cycles": len(samples),
        "final_generation": samples[-1].generation,
        "registered_group_count": samples[-1].registered_group_count,
        "active_group_count": samples[-1].active_group_count,
        "fd": fd_metrics,
        "timing": timing_metrics,
        "failures": failures,
        "passed": not failures,
    }


def _run(args: argparse.Namespace) -> int:
    # These settings are consumed when NCCL process groups are initialized.
    # Preserve an explicit caller choice while giving this stress test bounded
    # failure behavior by default.
    os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
    os.environ.setdefault("TORCH_NCCL_BLOCKING_WAIT", "1")

    import torch
    import torch.distributed as dist

    from slime.utils.distributed_utils import get_gloo_group, init_gloo_group
    from slime.utils.reloadable_process_group import (
        destroy_process_groups,
        get_process_group_lifecycle_snapshot,
        monkey_patch_torch_dist,
        register_default_process_group,
        reload_process_groups,
    )

    if not dist.is_available():
        raise RuntimeError("torch.distributed is unavailable")
    if not dist.is_nccl_available():
        raise RuntimeError("PyTorch was built without NCCL support")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; run this entrypoint on an HPC GPU node")
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        raise RuntimeError("RANK and WORLD_SIZE are missing; launch this module with torchrun")

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = args.local_rank if args.local_rank is not None else int(os.environ.get("LOCAL_RANK", "0"))
    if local_rank >= torch.cuda.device_count():
        raise RuntimeError(
            f"LOCAL_RANK={local_rank} is outside this process's {torch.cuda.device_count()} visible CUDA devices"
        )

    dp_size, group_specs = _build_group_specs(
        world_size,
        args.tensor_parallel_size,
        args.pipeline_parallel_size,
    )
    timeout = timedelta(seconds=args.timeout_seconds)
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    initialized = False
    samples: list[CycleSample] = []
    try:
        monkey_patch_torch_dist()
        dist.init_process_group(backend="nccl", init_method="env://", timeout=timeout)
        initialized = True
        register_default_process_group(timeout=timeout)
        init_gloo_group()
        group_handles = _create_groups(dist, group_specs)

        initial_snapshot = get_process_group_lifecycle_snapshot()
        initial_generation, registered_group_count, active_group_count = _snapshot_fields(initial_snapshot)
        if initial_generation != 0:
            raise RuntimeError(f"fresh stress process must start at generation 0, got {initial_generation}")
        if not initial_snapshot.get("registered"):
            raise RuntimeError("default WORLD did not register for reload")
        if registered_group_count != len(group_specs) or active_group_count != registered_group_count:
            raise RuntimeError(
                "unexpected initial group registry: "
                f"specs={len(group_specs)}, registered={registered_group_count}, active={active_group_count}"
            )

        _emit(
            event="start",
            rank=rank,
            world_size=world_size,
            local_rank=local_rank,
            cycles=args.cycles,
            tensor_parallel_size=args.tensor_parallel_size,
            pipeline_parallel_size=args.pipeline_parallel_size,
            data_parallel_size=dp_size,
            registered_group_count=registered_group_count,
            transition_limit_seconds=args.timeout_seconds,
            topology="megatron_equivalent_tp_pp_dp_embedding_v1",
        )

        # Initialize every communicator before the measured cycles.  This keeps
        # the FD plateau comparison focused on repeated lifecycle behavior.
        preflight_failures = _check_collectives(
            torch=torch,
            dist=dist,
            device=device,
            rank=rank,
            world_size=world_size,
            cycle=0,
            group_specs=group_specs,
            group_handles=group_handles,
            gloo_group=get_gloo_group(),
        )
        if _sync_failures(torch, dist, get_gloo_group(), preflight_failures):
            raise RuntimeError(f"preflight collective failure on rank {rank}: {preflight_failures}")

        for cycle in range(1, args.cycles + 1):
            failures: list[str] = []
            fd_before = _read_fd_count()
            destroy_started = time.monotonic()
            destroy_process_groups()
            destroy_seconds = time.monotonic() - destroy_started
            fd_after_destroy = _read_fd_count()
            destroyed_snapshot = get_process_group_lifecycle_snapshot()
            destroyed_generation, destroyed_registered_count, destroyed_active_count = _snapshot_fields(
                destroyed_snapshot
            )

            reload_started = time.monotonic()
            reload_process_groups()
            reload_seconds = time.monotonic() - reload_started
            if args.pipeline_parallel_size > 2:
                # Matches the production actor's post-wake WORLD priming for
                # Megatron batched PP P2P.
                dist.barrier(device_ids=[local_rank])
            fd_after_reload = _read_fd_count()
            active_snapshot = get_process_group_lifecycle_snapshot()
            generation, current_registered_count, current_active_count = _snapshot_fields(active_snapshot)

            expected_destroyed_generation = 2 * cycle - 1
            expected_generation = 2 * cycle
            if destroyed_generation != expected_destroyed_generation:
                failures.append(
                    f"destroy generation mismatch: expected {expected_destroyed_generation}, got {destroyed_generation}"
                )
            if generation != expected_generation:
                failures.append(f"reload generation mismatch: expected {expected_generation}, got {generation}")
            if destroyed_registered_count != registered_group_count or destroyed_active_count != 0:
                failures.append(
                    "destroyed group-count mismatch: "
                    f"registered={destroyed_registered_count}, active={destroyed_active_count}, "
                    f"expected={registered_group_count}/0"
                )
            if current_registered_count != registered_group_count or current_active_count != registered_group_count:
                failures.append(
                    "active group-count mismatch: "
                    f"registered={current_registered_count}, active={current_active_count}, "
                    f"expected={registered_group_count}/{registered_group_count}"
                )
            if destroy_seconds > args.timeout_seconds:
                failures.append(
                    f"destroy transition took {destroy_seconds:.6f}s, exceeding {args.timeout_seconds:.6f}s"
                )
            if reload_seconds > args.timeout_seconds:
                failures.append(f"reload transition took {reload_seconds:.6f}s, exceeding {args.timeout_seconds:.6f}s")

            failures.extend(
                _check_collectives(
                    torch=torch,
                    dist=dist,
                    device=device,
                    rank=rank,
                    world_size=world_size,
                    cycle=cycle,
                    group_specs=group_specs,
                    group_handles=group_handles,
                    gloo_group=get_gloo_group(),
                )
            )
            fd_stable = _read_fd_count()
            sample = CycleSample(
                cycle=cycle,
                destroy_seconds=destroy_seconds,
                reload_seconds=reload_seconds,
                lifecycle_seconds=destroy_seconds + reload_seconds,
                fd_before=fd_before,
                fd_after_destroy=fd_after_destroy,
                fd_after_reload=fd_after_reload,
                fd_stable=fd_stable,
                system_file_allocated=_read_system_file_allocated(),
                generation=generation,
                registered_group_count=current_registered_count,
                active_group_count=current_active_count,
            )
            samples.append(sample)
            _emit(
                event="cycle",
                rank=rank,
                **sample.__dict__,
                failures=failures,
                passed=not failures,
            )
            if _sync_failures(torch, dist, get_gloo_group(), failures):
                raise RuntimeError(f"cycle {cycle} failed on at least one rank; local failures={failures}")

        local_summary = _summarize_rank(
            rank=rank,
            samples=samples,
            transition_timeout_seconds=args.timeout_seconds,
        )
        summaries: list[dict[str, Any] | None] = [None] * world_size
        dist.all_gather_object(summaries, local_summary, group=get_gloo_group())
        complete_summaries = [summary for summary in summaries if summary is not None]
        passed = len(complete_summaries) == world_size and all(summary["passed"] for summary in complete_summaries)
        if rank == 0:
            _emit(
                event="complete",
                passed=passed,
                expected_final_generation=2 * args.cycles,
                rank_summaries=complete_summaries,
            )
        if not passed:
            raise RuntimeError("one or more ranks failed the soak acceptance criteria")
        return 0
    finally:
        if initialized and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception as cleanup_error:
                _emit(
                    event="cleanup_warning",
                    rank=rank,
                    exception_type=type(cleanup_error).__name__,
                    message=str(cleanup_error),
                )


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        return _run(args)
    except KeyboardInterrupt:
        _emit(event="fatal", rank=os.environ.get("RANK"), exception_type="KeyboardInterrupt", message="interrupted")
        return 130
    except Exception as error:
        _emit(
            event="fatal",
            rank=os.environ.get("RANK"),
            exception_type=type(error).__name__,
            message=str(error),
        )
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
