# Modified from the version distributed with ThetaEvolve for Discovery Frontier.
import hashlib
import itertools
import json
import logging
import math
import multiprocessing
import os
import random
import shutil
import tempfile
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import ray
import torch
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_WEIGHTS

try:
    from sglang.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH
except ImportError:
    GPU_MEMORY_TYPE_CUDA_GRAPH = None

from slime.backends.sglang_utils.sglang_engine import SGLangEngine
from slime.rollout.base_types import call_rollout_fn
from slime.utils.async_utils import run
from slime.utils import logging_utils
from slime.utils.health_monitor import RolloutHealthMonitor
from slime.utils.http_utils import (
    _wrap_ipv6,
    find_available_port,
    get_host_info,
    init_http_client,
    is_port_available,
)
from slime.utils.logging_utils import configure_logger, init_tracking
from slime.utils.metric_utils import (
    MetricChecker,
    compute_pass_rate,
    compute_rollout_step,
    compute_statistics,
    dict_add_prefix,
)
from slime.utils.misc import Box, group_by, load_function
from slime.utils.seqlen_balancing import get_seqlen_balanced_partitions
from slime.utils.types import Sample
from slime.utils.gpu_phased_contract import (
    GPU_PHASED_CANCELLATION_POLL_SECONDS,
    GPU_PHASED_ENGINE_CLEANUP_TIMEOUT_SECONDS,
    GPU_PHASED_ENGINE_PREPARE_TIMEOUT_SECONDS,
    GPU_PHASED_ENGINE_RESUME_TIMEOUT_SECONDS,
    GPU_PHASED_MANAGER_ACTIVATE_TIMEOUT_SECONDS,
    GPU_PHASED_MANAGER_RESUME_TIMEOUT_SECONDS,
    GPU_PHASED_ROLLOUT_RELEASE_TIMEOUT_SECONDS,
)

from ..utils.metric_utils import has_repetition
from .utils import NOSET_VISIBLE_DEVICES_ENV_VARS_LIST, Lock

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)
_ROLLOUT_BEST_REWARD_SO_FAR = float("-inf")
_GPU_PHASED_APP_PORT_MIN_ENV = "TT_GPU_PHASED_APP_PORT_MIN"
_GPU_PHASED_APP_PORT_MAX_ENV = "TT_GPU_PHASED_APP_PORT_MAX"
QWEN38_27B_PROVIDER_PATH = (
    "tools.qwen38_27b_bridge.qwen38_27b_bridge_model_provider"
)


def _rollout_engine_env_vars(args) -> dict[str, str]:
    from slime.utils.bridge060_runtime import enabled

    env_vars = {name: "1" for name in NOSET_VISIBLE_DEVICES_ENV_VARS_LIST} | {
        key: os.environ.get(key, default_val)
        for key, default_val in {
            "SGLANG_JIT_DEEPGEMM_PRECOMPILE": "false",
            "SGL_DISABLE_TP_MEMORY_INBALANCE_CHECK": "true",
            "SGLANG_DISABLE_TP_MEMORY_INBALANCE_CHECK": "true",
            "SGLANG_MEMORY_SAVER_CUDA_GRAPH": "true",
            "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT": "true",
            "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "false",
            "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE": "false",
        }.items()
    }
    if getattr(args, "custom_model_provider_path", None) == QWEN38_27B_PROVIDER_PATH:
        # The scheduler callback selects the preload controller before its
        # first allocation; SGLang injects the library in that child itself.
        env_vars["SGLANG_MEMORY_SAVER_CUDA_GRAPH"] = "true"
        env_vars["SLIME_QWEN38_TMS_PRELOAD"] = "1"
        from slime.utils.qwen38_resource_probe import child_environment

        env_vars.update(child_environment())
    else:
        # Do not inherit the Qwen3.8 callback into a legacy model's engines.
        env_vars["SLIME_QWEN38_TMS_PRELOAD"] = "0"
    # The callback only manages the pinned TMS controller; it does not alter
    # model parameters, attention, sampling, or the Qwen3.8 prefill policy.
    env_vars["SLIME_BRIDGE060_TMS_PRELOAD"] = "1" if enabled(args) else "0"
    return env_vars


def _qwen38_local_gpu_ordinal(raw_gpu_id: Any) -> int:
    visible = [
        token.strip()
        for token in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if token.strip()
    ]
    raw = str(raw_gpu_id)
    if isinstance(raw_gpu_id, float) and raw_gpu_id.is_integer():
        raw = str(int(raw_gpu_id))
    if raw in visible:
        return visible.index(raw)
    if raw.isdigit() and 0 <= int(raw) < len(visible):
        return int(raw)
    raise RuntimeError(
        f"Qwen3.8 rollout GPU {raw!r} is absent from CUDA_VISIBLE_DEVICES"
    )


def _gpu_phased_application_port_bounds(args) -> tuple[int, int] | None:
    """Resolve the application slice of the host-wide phased port lease."""

    if not bool(getattr(args, "tt_gpu_phased_verifier", False)):
        return None
    raw_min = os.environ.get(_GPU_PHASED_APP_PORT_MIN_ENV, "")
    raw_max = os.environ.get(_GPU_PHASED_APP_PORT_MAX_ENV, "")
    if not raw_min.isdigit() or not raw_max.isdigit():
        raise RuntimeError(
            "phased GPU verifier requires its job-scoped application port lease"
        )
    port_min = int(raw_min)
    port_max = int(raw_max)
    if not (0 < port_min < port_max <= 65535):
        raise RuntimeError(
            "phased GPU verifier application port lease is invalid: "
            f"{port_min}-{port_max}"
        )
    return port_min, port_max


def _compute_entropic_adaptive_beta_advantages(
    rewards: torch.Tensor,
    *,
    target_kl: float = math.log(2.0),
    beta_max: float = 1e6,
    iters: int = 60,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Compute TTT-Discover style entropic adaptive-beta advantages for one group."""
    r = rewards.float()
    k = int(r.numel())
    if k <= 1:
        return torch.zeros_like(r)

    log_k = math.log(k)

    def kl_hat(beta_scalar: float) -> float:
        beta = r.new_tensor(beta_scalar)
        logits = beta * (r - r.max(dim=0, keepdim=True).values)
        log_q = logits - torch.logsumexp(logits, dim=0, keepdim=True)
        q = torch.exp(log_q)
        kl = (q * (log_q + log_k)).sum(dim=0)
        return float(kl.mean().item())

    lo, hi = 0.0, 1.0
    beta = None
    if kl_hat(hi) < target_kl:
        while hi < beta_max and kl_hat(hi) < target_kl:
            hi *= 2.0
        if kl_hat(hi) < target_kl:
            beta = r.new_tensor(hi)

    if beta is None:
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            if kl_hat(mid) < target_kl:
                lo = mid
            else:
                hi = mid
        beta = r.new_tensor(hi)

    # Match TTT-Discover: leave-one-out entropic normalization over the group.
    e = torch.exp(beta * (r - r.max(dim=0, keepdim=True).values))
    z = (e.sum(dim=0, keepdim=True) - e) / (k - 1)
    w = e / (z + eps)
    return w - 1.0


@ray.remote
class RolloutManager:
    """The class to run rollout and convert rollout data to training data."""

    def __init__(self, args, pg):
        configure_logger()

        self.args = args
        self.pg = pg
        self._gpu_phased_router_process = None
        started_router = _start_router(args)
        if getattr(args, "tt_gpu_phased_verifier", False):
            if started_router is None:
                raise RuntimeError(
                    "phased GPU verifier requires a manager-owned router guardian"
                )
            self._gpu_phased_router_process = started_router
        # TODO make args immutable
        init_tracking(args, primary=False, router_addr=f"http://{args.sglang_router_ip}:{args.sglang_router_port}")
        init_http_client(args)

        data_source_cls = load_function(self.args.data_source_path)
        self.data_source = data_source_cls(args) # slime.rollout.data_source.RolloutDataSourceWithBuffer

        self.generate_rollout = load_function(self.args.rollout_function_path) # defualt path: slime.rollout.sglang_rollout.generate_rollout
        self.eval_generate_rollout = load_function(self.args.eval_function_path)
        self.custom_reward_post_process_func = None
        if self.args.custom_reward_post_process_path is not None:
            self.custom_reward_post_process_func = load_function(self.args.custom_reward_post_process_path)
        self.custom_convert_samples_to_train_data_func = None
        if self.args.custom_convert_samples_to_train_data_path is not None:
            self.custom_convert_samples_to_train_data_func = load_function(
                self.args.custom_convert_samples_to_train_data_path
            )
        logger.info(f"import {self.args.rollout_function_path} as generate_rollout function.")
        logger.info(f"import {self.args.eval_function_path} as eval_generate_rollout function.")

        if self.args.debug_train_only:
            self.all_rollout_engines = []
        else:
            num_gpu_per_engine = min(args.rollout_num_gpus_per_engine, args.num_gpus_per_node)
            num_engines = args.rollout_num_gpus // num_gpu_per_engine
            self.all_rollout_engines = [None] * num_engines
        self._gpu_phased_verifier_pool = None
        self._gpu_phased_canary_complete = False
        self._gpu_phased_expected_rollout_id = (
            args.tt_resume_rollout_id + 1 if getattr(args, "tt_resume_checkpoint", None) else 0
        )
        self._gpu_phased_poisoned = False
        self._gpu_phased_rollout_activated = False
        self._gpu_phased_driver_plan_published = False
        self._gpu_phased_engine_processes = []
        phased_gpu_verifier = bool(
            getattr(args, "tt_gpu_phased_verifier", False)
        )
        phased_slot_count = None
        if phased_gpu_verifier:
            phased_slot_count = self._validate_gpu_phased_contract()
        engine_width = min(
            args.rollout_num_gpus_per_engine,
            args.num_gpus_per_node,
        )
        if args.rollout_num_gpus % engine_width != 0:
            raise RuntimeError("rollout GPU count is not divisible by engine width")
        expected_engine_count = args.rollout_num_gpus // engine_width
        try:
            self.num_new_engines = init_rollout_engines(
                args,
                pg,
                self.all_rollout_engines,
            )
            if phased_gpu_verifier and len(self.all_rollout_engines) != expected_engine_count:
                raise RuntimeError(
                    "phased rollout engine cardinality mismatch: "
                    f"expected {expected_engine_count}, got {len(self.all_rollout_engines)}"
                )
            self.nodes_per_engine = max(
                1,
                args.rollout_num_gpus_per_engine // args.num_gpus_per_node,
            )
            self.rollout_engine_lock = Lock.options(
                num_cpus=1,
                num_gpus=0,
            ).remote()
            self.rollout_id = -1
            if phased_gpu_verifier:
                self._capture_gpu_phased_engine_processes(strict=True)
                from slime.ray.gpu_phased_verifier import create_gpu_phased_verifier_pool

                self._gpu_phased_verifier_pool = create_gpu_phased_verifier_pool(
                    pg_layout=pg,
                    expected_slots=phased_slot_count,
                    per_attempt_watchdog_seconds=610.0,
                )
                manager_node_id = str(ray.get_runtime_context().get_node_id())
                pool_node_id = self._gpu_phased_verifier_pool.node_id
                if pool_node_id != manager_node_id:
                    raise RuntimeError(
                        "phased verifier pool and rollout manager resolved to different nodes: "
                        f"manager={manager_node_id}, pool={pool_node_id}"
                    )
        except BaseException:
            if phased_gpu_verifier:
                if self._gpu_phased_verifier_pool is not None:
                    try:
                        self._gpu_phased_verifier_pool.close()
                    except Exception:
                        logger.exception(
                            "Failed to close phased verifier pool during initialization abort"
                        )
                    self._gpu_phased_verifier_pool = None
                try:
                    self._terminate_gpu_phased_rollout_engines()
                except Exception:
                    logger.exception(
                        "Failed to prove rollout-engine cleanup during phased initialization abort"
                    )
            raise

        self._metric_checker = MetricChecker.maybe_create(args)
        self._acceptance_load_evidence = None
        from slime.utils.training_acceptance import enabled as training_acceptance_enabled

        if training_acceptance_enabled(args) and not args.debug_train_only:
            from slime.utils.rollout_load_evidence import RolloutLoadEvidence

            endpoints = ray.get([engine.get_acceptance_endpoint.remote() for engine in self.rollout_engines], timeout=30)
            self._acceptance_load_evidence = RolloutLoadEvidence(
                Path(args.save) / "diagnostics" / "rollout_load", endpoints,
            )
            self._acceptance_load_evidence.start()
        self._health_monitor = None
        if self.args.use_fault_tolerance:
            self._health_monitor = RolloutHealthMonitor(self, args)
            self._health_monitor.start()  # Start the monitor thread (in paused state)
            self._ci_fault_injection_pending = self.args.ci_test  # Flag for CI fault injection

    def _try_ci_fault_injection(self):
        """Try to inject fault during generate (when health monitor is running)."""
        if not self._ci_fault_injection_pending:
            return

        # Only inject fault once
        self._ci_fault_injection_pending = False

        if self.all_rollout_engines and self.all_rollout_engines[0]:
            logger.info("CI Fault Injection: Simulating crash on engine 0 during generate")
            try:
                # This will cause the ray actor to exit
                self.all_rollout_engines[0].simulate_crash.remote()
                # Wait for health monitor to detect the crash and mark engine as None
                # health_check_interval + health_check_timeout + buffer
                wait_time = self.args.rollout_health_check_interval + self.args.rollout_health_check_timeout + 5
                logger.info(f"CI Fault Injection: Waiting {wait_time}s for health monitor to detect crash")
                time.sleep(wait_time)
            except Exception as e:
                logger.warning(f"CI Fault Injection failed: {e}")

    def _capture_gpu_phased_engine_processes(
        self,
        *,
        strict: bool,
        deadline_monotonic: float | None = None,
    ):
        """Freeze exact colocated SGLang child identities before generation."""

        from openevolve_adapted.examples.gpu_mode.local_worker_supervisor import (
            descendant_pids,
            read_proc_stat,
        )

        manager_boot_id = Path("/proc/sys/kernel/random/boot_id").read_text(
            encoding="utf-8"
        ).strip()
        deadline = (
            time.monotonic() + GPU_PHASED_ENGINE_CLEANUP_TIMEOUT_SECONDS
            if deadline_monotonic is None
            else float(deadline_monotonic)
        )
        captured_indices = {
            int(item["index"])
            for item in self._gpu_phased_engine_processes
        }
        failures = []
        for index, engine in enumerate(self.all_rollout_engines):
            if engine is None or index in captured_indices:
                continue
            try:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        "shared engine identity-capture deadline expired"
                    )
                identity = ray.get(
                    engine.get_process_identity.remote(),
                    timeout=remaining,
                )
                if identity.get("host_boot_id") != manager_boot_id:
                    raise RuntimeError("engine is not colocated with its manager")
                server_pid = identity.get("server_pid")
                frozen_start = identity.get("server_start_time_ticks")
                if (
                    not isinstance(server_pid, int)
                    or server_pid <= 0
                    or not isinstance(frozen_start, int)
                    or frozen_start <= 0
                ):
                    raise RuntimeError("engine has no frozen server identity")
                closure: dict[int, int] = {}
                for raw in identity.get("server_process_identity_closure", ()):
                    if not isinstance(raw, dict):
                        raise RuntimeError("engine process closure is malformed")
                    pid = raw.get("pid")
                    start_time_ticks = raw.get("start_time_ticks")
                    if (
                        not isinstance(pid, int)
                        or pid <= 0
                        or not isinstance(start_time_ticks, int)
                        or start_time_ticks <= 0
                    ):
                        raise RuntimeError("engine process closure identity is malformed")
                    closure[pid] = start_time_ticks
                if closure.get(server_pid) != frozen_start:
                    raise RuntimeError("engine process closure does not contain its root")

                # Persist the actor-owned closure before requiring a live
                # root.  If the HTTP root just crashed, this snapshot is the
                # only safe way to find already-reparented CUDA descendants.
                record = {
                    "index": index,
                    "engine": engine,
                    "server_pid": server_pid,
                    "server_start_time_ticks": frozen_start,
                    "process_identity_closure": tuple(sorted(closure.items())),
                }
                self._gpu_phased_engine_processes.append(record)

                stat = read_proc_stat(server_pid)
                if (
                    stat is None
                    or stat.state == "Z"
                    or stat.start_time_ticks != frozen_start
                ):
                    raise RuntimeError("frozen server identity is no longer live")

                # The actor owns the frozen initial closure.  Once its exact
                # root is proven live, the manager may safely add descendants
                # that appeared between healthy init and this capture.
                for pid in descendant_pids(server_pid):
                    observed = read_proc_stat(pid)
                    if observed is not None and observed.state != "Z":
                        closure[pid] = observed.start_time_ticks
                record["process_identity_closure"] = tuple(
                    sorted(closure.items())
                )
            except Exception as exc:
                failures.append(
                    f"engine {index}: {type(exc).__name__}: {exc}"
                )
        if strict and failures:
            raise RuntimeError(
                "phased rollout engine identity capture failed: "
                + "; ".join(failures)
            )
        live_indices = {
            index
            for index, engine in enumerate(self.all_rollout_engines)
            if engine is not None
        }
        captured_indices = {
            int(item["index"])
            for item in self._gpu_phased_engine_processes
        }
        if strict and not live_indices.issubset(captured_indices):
            raise RuntimeError(
                "phased GPU verifier did not capture every live rollout engine"
            )
        return list(self._gpu_phased_engine_processes)

    def _terminate_gpu_phased_rollout_engines(self) -> None:
        """Fail-stop every captured rollout engine and its exact child tree."""

        from openevolve_adapted.examples.gpu_mode.local_worker_supervisor import (
            cleanup_external_process_closure,
        )

        failures = []
        # Initialization can fail part-way through strict identity capture.
        # Recovery is bounded independently so a stuck actor cannot consume
        # the external-process cleanup budget for already captured engines.
        try:
            self._capture_gpu_phased_engine_processes(
                strict=False,
                deadline_monotonic=(
                    time.monotonic()
                    + GPU_PHASED_ENGINE_CLEANUP_TIMEOUT_SECONDS
                ),
            )
        except Exception as exc:
            failures.append(
                "engine identity recovery failed: "
                f"{type(exc).__name__}: {exc}"
            )

        cleanup_proven: dict[int, bool] = {}
        records = list(getattr(self, "_gpu_phased_engine_processes", ()))
        captured_identities = sorted(
            {
                tuple(identity)
                for item in records
                for identity in item["process_identity_closure"]
            }
        )
        if captured_identities:
            try:
                remaining = cleanup_external_process_closure(
                    captured_identities,
                    term_grace_seconds=min(
                        2.0,
                        GPU_PHASED_ENGINE_CLEANUP_TIMEOUT_SECONDS / 2,
                    ),
                    kill_grace_seconds=min(
                        2.0,
                        GPU_PHASED_ENGINE_CLEANUP_TIMEOUT_SECONDS / 2,
                    ),
                    deadline_monotonic=(
                        time.monotonic()
                        + GPU_PHASED_ENGINE_CLEANUP_TIMEOUT_SECONDS
                    ),
                )
                if remaining:
                    # The shared cleaner may discover a late descendant after
                    # the snapshot without exposing which root produced it.
                    # Retain every record conservatively so a later retry owns
                    # the complete surviving identity set.
                    for item in records:
                        cleanup_proven[item["index"]] = False
                        item["process_identity_closure"] = tuple(
                            sorted(
                                {
                                    *item["process_identity_closure"],
                                    *remaining,
                                }
                            )
                        )
                    failures.append(
                        f"engine processes remaining={remaining}"
                    )
                else:
                    for item in records:
                        cleanup_proven[item["index"]] = True
            except Exception as exc:
                for item in records:
                    cleanup_proven[item["index"]] = False
                failures.append(
                    "engine process cleanup failed: "
                    f"{type(exc).__name__}: {exc}"
                )

        record_by_index = {int(item["index"]): item for item in records}
        source_cleanup_refs = []
        for index, engine in enumerate(self.all_rollout_engines):
            if engine is None or index in record_by_index:
                continue
            try:
                source_cleanup_refs.append(
                    (index, engine.force_shutdown_local.remote())
                )
            except Exception as exc:
                cleanup_proven[index] = False
                failures.append(
                    f"engine {index} had no manager-captured process closure and "
                    f"source cleanup submission failed: {type(exc).__name__}: {exc}"
                )

        source_cleanup_deadline = (
            time.monotonic() + GPU_PHASED_ENGINE_CLEANUP_TIMEOUT_SECONDS
        )
        pending_source_refs = list(source_cleanup_refs)
        while pending_source_refs:
            remaining = source_cleanup_deadline - time.monotonic()
            if remaining <= 0:
                for index, ref in pending_source_refs:
                    cleanup_proven[index] = False
                    try:
                        ray.cancel(ref, force=False, recursive=True)
                    except Exception:
                        logger.exception(
                            "Failed to cancel an unresponsive phased engine cleanup ref"
                        )
                    failures.append(
                        f"engine {index} had no manager-captured process closure and "
                        "source cleanup timed out"
                    )
                break

            ref_to_index = {
                ref: index for index, ref in pending_source_refs
            }
            try:
                done, _ = ray.wait(
                    list(ref_to_index),
                    num_returns=1,
                    timeout=remaining,
                )
            except Exception as exc:
                # A wait failure affects the whole unresolved batch; actor
                # termination below must still run for every engine.
                for pending_index, _pending_ref in pending_source_refs:
                    cleanup_proven[pending_index] = False
                failures.append(
                    "uncaptured engine cleanup wait failed: "
                    f"{type(exc).__name__}: {exc}"
                )
                break
            if not done:
                continue

            ref = done[0]
            index = ref_to_index[ref]
            pending_source_refs = [
                item for item in pending_source_refs if item[1] != ref
            ]
            try:
                ray.get(ref)
                cleanup_proven[index] = True
            except Exception as exc:
                cleanup_proven[index] = False
                failures.append(
                    f"engine {index} had no manager-captured process closure and "
                    f"source cleanup failed: {type(exc).__name__}: {exc}"
                )

        actor_killed: dict[int, bool] = {}
        for index in range(len(self.all_rollout_engines)):
            engine = self.all_rollout_engines[index]
            if engine is None:
                item = record_by_index.get(index)
                engine = None if item is None else item["engine"]
            if engine is None:
                continue
            try:
                ray.kill(engine, no_restart=True)
                actor_killed[index] = True
                self.all_rollout_engines[index] = None
            except Exception as exc:
                actor_killed[index] = False
                failures.append(
                    f"engine {index} actor kill failed: {type(exc).__name__}: {exc}"
                )

        # Retain every unproven identity/handle so a later manager cleanup can
        # retry it.  The driver independently holds the same plan in case this
        # actor itself must be killed.
        self._gpu_phased_engine_processes = [
            item
            for item in records
            if not cleanup_proven.get(item["index"], False)
            or not actor_killed.get(item["index"], False)
        ]
        for index, killed in actor_killed.items():
            if not cleanup_proven.get(index, False) and killed:
                # Actor termination alone does not prove that an already
                # reparented SGLang descendant released CUDA memory.
                failures.append(
                    f"engine {index} actor was killed without process-closure proof"
                )
        if failures:
            raise RuntimeError(
                "phased rollout engine cleanup was not proven: "
                + "; ".join(failures)
            )

    def _gpu_phased_driver_cleanup_plan_payload(self) -> dict[str, Any]:
        router = getattr(self, "_gpu_phased_router_process", None)
        return {
            "schema": "gpu_phased_driver_cleanup_plan_v1",
            "host_boot_id": Path("/proc/sys/kernel/random/boot_id")
            .read_text(encoding="utf-8")
            .strip(),
            "auxiliary_process_identity_closure": (
                ()
                if router is None
                else tuple(router["process_identity_closure"])
            ),
            "engines": tuple(
                {
                    "index": int(item["index"]),
                    "engine": item["engine"],
                    "process_identity_closure": tuple(
                        item["process_identity_closure"]
                    ),
                }
                for item in self._gpu_phased_engine_processes
            ),
        }

    def get_gpu_phased_driver_cleanup_plan(self) -> dict[str, Any]:
        """Return a source-owned fail-stop plan to the colocated driver."""

        if not getattr(self.args, "tt_gpu_phased_verifier", False):
            raise RuntimeError("driver cleanup plan is phased-GPU-only")
        if getattr(self, "_gpu_phased_router_process", None) is None:
            raise RuntimeError(
                "phased GPU driver cleanup plan has no router guardian"
            )
        self._capture_gpu_phased_engine_processes(strict=True)
        self._gpu_phased_driver_plan_published = True
        return self._gpu_phased_driver_cleanup_plan_payload()

    def activate_gpu_phased_rollout_engines(self) -> dict[str, Any]:
        """Release every prepared guardian only after the driver owns its plan."""

        if not getattr(self.args, "tt_gpu_phased_verifier", False):
            raise RuntimeError("phased rollout activation is phased-GPU-only")
        if self._gpu_phased_rollout_activated:
            raise RuntimeError("phased rollout engines were already activated")
        if not self._gpu_phased_driver_plan_published:
            raise RuntimeError(
                "phased rollout activation requires a driver-published cleanup plan"
            )
        if not self._gpu_phased_engine_processes:
            raise RuntimeError(
                "phased rollout activation requires a published guardian plan"
            )

        refs = [
            engine.activate_gpu_phased_guardian.remote()
            for engine in self.all_rollout_engines
            if engine is not None
        ]
        if len(refs) != len(self._gpu_phased_engine_processes):
            raise RuntimeError(
                "phased rollout activation engine/guardian cardinality mismatch"
            )

        # An engine may legitimately spend the full health deadline and then
        # finish its bounded router registration/process snapshot.  Keep the
        # manager deadline outside that complete engine-owned interval.
        deadline = time.monotonic() + GPU_PHASED_MANAGER_ACTIVATE_TIMEOUT_SECONDS
        pending = list(refs)
        try:
            while pending:
                if self._gpu_phased_cancellation_requested():
                    raise RuntimeError(
                        "phased rollout activation was canceled"
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        "phased rollout engine activation timed out"
                    )
                done, pending = ray.wait(
                    pending,
                    num_returns=1,
                    timeout=min(
                        GPU_PHASED_CANCELLATION_POLL_SECONDS,
                        remaining,
                    ),
                )
                if done:
                    ray.get(done[0])

            # Replace the prepare-time guardian-only snapshots only after every
            # engine is healthy.  Preserve them if the refresh itself fails so
            # the driver can still clean each exact guardian root.
            prepared_records = list(self._gpu_phased_engine_processes)
            self._gpu_phased_engine_processes = []
            try:
                self._capture_gpu_phased_engine_processes(strict=True)
            except BaseException:
                captured_indices = {
                    int(item["index"])
                    for item in self._gpu_phased_engine_processes
                }
                self._gpu_phased_engine_processes.extend(
                    item
                    for item in prepared_records
                    if int(item["index"]) not in captured_indices
                )
                self._gpu_phased_engine_processes.sort(
                    key=lambda item: int(item["index"])
                )
                raise
            self._gpu_phased_rollout_activated = True
            return self._gpu_phased_driver_cleanup_plan_payload()
        except BaseException:
            for ref in pending:
                try:
                    ray.cancel(ref, force=False, recursive=True)
                except Exception:
                    logger.exception(
                        "Failed to cancel phased rollout activation ref"
                    )
            try:
                self._terminate_gpu_phased_rollout_engines()
            except Exception:
                logger.exception(
                    "Failed to prove guardian cleanup after rollout activation failure"
                )
            raise

    def get_gpu_phased_retained_cleanup_plan(
        self,
    ) -> dict[str, Any] | None:
        """Expose identities retained by a failed manager-side cleanup."""

        if not getattr(self.args, "tt_gpu_phased_verifier", False):
            raise RuntimeError("retained cleanup plan is phased-GPU-only")
        if (
            not self._gpu_phased_engine_processes
            and getattr(self, "_gpu_phased_router_process", None) is None
        ):
            return None
        return self._gpu_phased_driver_cleanup_plan_payload()

    def _terminate_gpu_phased_router(self) -> None:
        """Fail-stop the exact manager-owned router guardian closure."""

        router = getattr(self, "_gpu_phased_router_process", None)
        if router is None:
            return
        from openevolve_adapted.examples.gpu_mode.local_worker_supervisor import (
            cleanup_external_process_closure,
        )

        identities = tuple(router["process_identity_closure"])
        remaining = cleanup_external_process_closure(
            identities,
            deadline_monotonic=(
                time.monotonic() + GPU_PHASED_ENGINE_CLEANUP_TIMEOUT_SECONDS
            ),
        )
        if remaining:
            router["process_identity_closure"] = tuple(
                sorted({*identities, *remaining})
            )
            raise RuntimeError(
                f"phased router process closure survived cleanup: {remaining}"
            )
        process = router.get("process")
        if process is not None:
            try:
                process.join(timeout=0)
            except (AssertionError, ValueError):
                pass
        shutil.rmtree(router["runtime_root"], ignore_errors=True)
        self._gpu_phased_router_process = None

    def _validate_gpu_phased_contract(self) -> int:
        if not getattr(self.args, "evolving_gym", False):
            raise ValueError("--tt-gpu-phased-verifier requires --evolving-gym")
        required = {
            "evolving_gym_mode": (getattr(self.args, "evolving_gym_mode", None), "tt_discover"),
            "rm_type": (getattr(self.args, "rm_type", None), "evolving-gym"),
            "rollout_function_path": (
                getattr(self.args, "rollout_function_path", None),
                "slime.rollout.sglang_rollout.generate_rollout",
            ),
        }
        mismatches = [f"{name}={actual!r}" for name, (actual, expected) in required.items() if actual != expected]
        if mismatches:
            raise ValueError("invalid phased GPU verifier contract: " + ", ".join(mismatches))
        if not getattr(self.args, "colocate", False):
            raise ValueError("phased GPU verifier requires colocated training and rollout")
        if not getattr(self.args, "offload_rollout", False):
            raise ValueError("phased GPU verifier requires rollout offload")
        if not getattr(self.args, "debug_rollout_only", False) and not getattr(self.args, "offload_train", False):
            raise ValueError("phased GPU verifier requires train offload when training is enabled")
        provider_path = getattr(self.args, "custom_model_provider_path", None)
        if provider_path not in {None, QWEN38_27B_PROVIDER_PATH}:
            raise ValueError(
                "phased GPU verifier rejects unsupported custom model provider: "
                f"{provider_path!r}"
            )
        is_qwen38 = provider_path == QWEN38_27B_PROVIDER_PATH
        actor_num_nodes = int(getattr(self.args, "actor_num_nodes", 0))
        gpu_counts = {
            "actor_num_gpus_per_node": int(
                getattr(self.args, "actor_num_gpus_per_node", 0)
            ),
            "num_gpus_per_node": int(
                getattr(self.args, "num_gpus_per_node", 0)
            ),
            "rollout_num_gpus": int(
                getattr(self.args, "rollout_num_gpus", 0)
            ),
        }
        common_gpu_counts = set(gpu_counts.values())
        expected_gpu_counts = {8} if is_qwen38 else {4, 8}
        if (
            actor_num_nodes != 1
            or len(common_gpu_counts) != 1
            or next(iter(common_gpu_counts)) not in expected_gpu_counts
        ):
            rendered = ", ".join(
                f"{name}={value}" for name, value in gpu_counts.items()
            )
            raise ValueError(
                "Qwen phased GPU verifier requires actor_num_nodes=1 and "
                "exactly 4 or 8 matching actor/rollout GPUs "
                f"({rendered})"
            )
        slot_count = next(iter(common_gpu_counts))
        engine_width = int(getattr(self.args, "rollout_num_gpus_per_engine", 0))
        if engine_width <= 0 or slot_count % engine_width:
            raise ValueError(
                "phased GPU verifier requires a positive rollout engine width "
                f"dividing the GPU pool: width={engine_width}, GPUs={slot_count}"
            )
        if is_qwen38 and engine_width not in {2, 4}:
            raise ValueError(
                "Qwen3.8 phased GPU verifier requires rollout engine width 2 or 4"
            )
        if is_qwen38:
            train_tp = int(getattr(self.args, "tensor_model_parallel_size", 0))
            if train_tp not in {2, 4}:
                raise ValueError(
                    "Qwen3.8 phased training requires tensor_model_parallel_size=2 or 4, "
                    f"observed {train_tp}"
                )
            topology = {
                "pipeline_model_parallel_size": 1,
                "context_parallel_size": 1,
                "expert_model_parallel_size": 1,
                "expert_tensor_parallel_size": 1,
            }
            topology_mismatches = {
                name: {
                    "expected": expected,
                    "observed": getattr(self.args, name, None),
                }
                for name, expected in topology.items()
                if int(getattr(self.args, name, 0)) != expected
            }
            if topology_mismatches:
                raise ValueError(
                    f"Qwen3.8 phased training topology mismatch: {topology_mismatches}"
                )
            training_world = actor_num_nodes * gpu_counts["actor_num_gpus_per_node"]
            expected_train_dp = 8 // train_tp
            if training_world // train_tp != expected_train_dp:
                raise ValueError(
                    f"Qwen3.8 phased training must derive DP={expected_train_dp}"
                )
        if int(getattr(self.args, "sglang_dp_size", 0)) != 1:
            raise ValueError(
                "Qwen phased GPU verifier requires sglang_dp_size=1"
            )
        if int(getattr(self.args, "sglang_pp_size", 0)) != 1:
            raise ValueError(
                "Qwen phased GPU verifier requires sglang_pp_size=1"
            )
        if getattr(self.args, "prefill_num_servers", None) is not None:
            raise ValueError(
                "Qwen phased GPU verifier does not support disaggregated prefill"
            )
        incompatible = {
            "partial_rollout": bool(getattr(self.args, "partial_rollout", False)),
            "rollout_global_dataset": bool(
                getattr(self.args, "rollout_global_dataset", False)
            ),
            "group_rm": bool(getattr(self.args, "group_rm", False)),
            "rollout_external": bool(getattr(self.args, "rollout_external", False)),
            "use_distributed_post": bool(getattr(self.args, "use_distributed_post", False)),
            "use_fault_tolerance": bool(getattr(self.args, "use_fault_tolerance", False)),
            "check_weight_update_equal": bool(
                getattr(self.args, "check_weight_update_equal", False)
            ),
            "legacy_evidence": bool(getattr(self.args, "tt_batch_audit_enabled", False)),
            "use_critic": bool(getattr(self.args, "use_critic", False)),
            "debug_train_only": bool(getattr(self.args, "debug_train_only", False)),
            "eval_interval": getattr(self.args, "eval_interval", None) is not None,
            "load_debug_rollout_data": bool(getattr(self.args, "load_debug_rollout_data", None)),
            "buffer_filter_path": getattr(self.args, "buffer_filter_path", None) is not None,
            "custom_generate_function_path": getattr(self.args, "custom_generate_function_path", None) is not None,
            "custom_rm_path": getattr(self.args, "custom_rm_path", None) is not None,
            "custom_reward_post_process_path": self.custom_reward_post_process_func is not None,
            "custom_convert_samples_to_train_data_path": self.custom_convert_samples_to_train_data_func is not None,
            "custom_rollout_log_function_path": getattr(
                self.args,
                "custom_rollout_log_function_path",
                None,
            )
            is not None,
            "custom_eval_rollout_log_function_path": getattr(
                self.args,
                "custom_eval_rollout_log_function_path",
                None,
            )
            is not None,
            "dynamic_sampling_filter_path": getattr(self.args, "dynamic_sampling_filter_path", None) is not None,
            "rollout_sample_filter_path": getattr(self.args, "rollout_sample_filter_path", None) is not None,
            "rollout_all_samples_process_path": getattr(self.args, "rollout_all_samples_process_path", None) is not None,
        }
        enabled = sorted(name for name, active in incompatible.items() if active)
        if enabled:
            raise ValueError("phased GPU verifier is incompatible with: " + ", ".join(enabled))
        if os.environ.get("TT_GPU_VERIFIER_BACKEND", "local_hpc") != "local_hpc":
            raise ValueError("phased GPU verifier requires TT_GPU_VERIFIER_BACKEND=local_hpc")
        legacy_cuda = [
            name
            for name in ("TT_GPU_VERIFIER_CUDA_VISIBLE_DEVICES", "TT_GPU_VERIFIER_ALLOW_SHARED_CUDA")
            if os.environ.get(name)
        ]
        if legacy_cuda:
            raise ValueError("phased GPU verifier rejects legacy CUDA routing: " + ", ".join(legacy_cuda))
        return slot_count

    def dispose(self):
        cleanup_errors = []
        if getattr(self, "_acceptance_load_evidence", None) is not None:
            try:
                self._acceptance_load_evidence.stop()
            except Exception as exc:
                cleanup_errors.append(("rollout_load_evidence.stop", exc))
        if self._gpu_phased_verifier_pool is not None:
            try:
                self._gpu_phased_verifier_pool.close()
            except Exception as exc:
                cleanup_errors.append(("gpu_phased_verifier_pool.close", exc))
        if getattr(self.args, "evolving_gym", False) or getattr(
            self.args, "tt_gpu_phased_verifier", False
        ):
            try:
                self.data_source.shutdown()
            except Exception as exc:
                cleanup_errors.append(("data_source.shutdown", exc))
        if getattr(self.args, "tt_gpu_phased_verifier", False):
            try:
                self._terminate_gpu_phased_rollout_engines()
            except Exception as exc:
                cleanup_errors.append(
                    ("gpu_phased_rollout_engines.terminate", exc)
                )
            try:
                self._terminate_gpu_phased_router()
            except Exception as exc:
                cleanup_errors.append(("gpu_phased_router.terminate", exc))
        if self._metric_checker is not None:
            try:
                self._metric_checker.dispose()
            except Exception as exc:
                cleanup_errors.append(("metric_checker.dispose", exc))
        if self._health_monitor is not None:
            try:
                self._health_monitor.stop()
            except Exception as exc:
                cleanup_errors.append(("health_monitor.stop", exc))
        try:
            logging_utils.finish_tracking(self.args)
        except Exception as exc:
            cleanup_errors.append(("finish_tracking", exc))

        if cleanup_errors:
            raise RuntimeError(
                "RolloutManager cleanup failed: "
                + "; ".join(f"{label}: {type(exc).__name__}: {exc}" for label, exc in cleanup_errors)
            ) from cleanup_errors[0][1]

    # TODO maybe rename "rollout_engines" and "all_rollout_engines" later
    @property
    def rollout_engines(self):
        # when doing multi-node serving, we will only send request to node-0 for each engine.
        return self.all_rollout_engines[:: self.nodes_per_engine]

    def get_rollout_engines_and_lock(self):
        return self.rollout_engines, self.rollout_engine_lock, self.num_new_engines

    def get_num_rollout_per_epoch(self):
        assert self.args.rollout_global_dataset
        return len(self.data_source) // self.args.rollout_batch_size

    def generate(self, rollout_id):
        start_time = time.time()
        self.rollout_id = rollout_id
        self.health_monitoring_resume()
        if self.args.ci_test and self.args.use_fault_tolerance and rollout_id >= 2:
            self._try_ci_fault_injection()
        output = self._get_rollout_data(rollout_id=rollout_id)
        data, metrics = output
        self._save_debug_rollout_data(data, rollout_id=rollout_id, evaluation=False)
        _log_rollout_data(rollout_id, self.args, data, metrics, time.time() - start_time)
        data = self._convert_samples_to_train_data(data)
        return self._split_train_data_by_dp(data, self.train_parallel_config["dp_size"])

    def eval(self, rollout_id):
        if self.args.debug_train_only:
            # if debug train only, we don't generate evaluation data
            return
        self.health_monitoring_resume()

        result = call_rollout_fn(self.eval_generate_rollout, self.args, rollout_id, self.data_source, evaluation=True)
        data = result.data
        self._save_debug_rollout_data(data, rollout_id=rollout_id, evaluation=True)
        metrics = _log_eval_rollout_data(rollout_id, self.args, data, result.metrics)
        if self._metric_checker is not None:
            self._metric_checker.on_eval(metrics)

    def save(self, rollout_id):
        return self.data_source.save(rollout_id)

    def load(self, rollout_id=None):
        explicit_resume = bool(getattr(self.args, "tt_resume_checkpoint", None))
        if explicit_resume and rollout_id != self.args.tt_resume_rollout_id:
            raise RuntimeError("Rollout manager must load the explicitly committed TT checkpoint")
        if not explicit_resume and getattr(self.args, "tt_gpu_phased_verifier", False) and rollout_id not in (
            None,
            -1,
        ):
            raise RuntimeError(
                "phased GPU verifier is fresh-run only and cannot load a rollout checkpoint"
            )
        detected_rollout_id = self.data_source.load(rollout_id)
        if (
            not explicit_resume
            and getattr(self.args, "tt_gpu_phased_verifier", False)
            and detected_rollout_id is not None
        ):
            self._gpu_phased_poisoned = True
            raise RuntimeError(
                "phased GPU verifier is fresh-run only; an evolving-gym checkpoint was detected"
            )
        if explicit_resume:
            if detected_rollout_id != self.args.tt_resume_rollout_id:
                raise RuntimeError("TT datasource did not restore the committed checkpoint")
            self._gpu_phased_expected_rollout_id = detected_rollout_id + 1
        return detected_rollout_id

    def offload(self):
        self.health_monitoring_pause()
        return ray.get(
            [engine.release_memory_occupation.remote() for engine in self.rollout_engines if engine is not None]
        )

    def offload_gpu_phased_initial(self) -> None:
        """Run the initial model offload under the phased active deadline."""

        if not getattr(self.args, "tt_gpu_phased_verifier", False):
            raise RuntimeError("phased initial offload is phased-GPU-only")
        self._offload_gpu_phased_rollout_engines()

    def _offload_gpu_phased_rollout_engines(self) -> None:
        """Release all rollout engines under one active, cancel-aware deadline."""

        self.health_monitoring_pause()
        refs = [
            engine.release_memory_occupation.remote(
                timeout_seconds=GPU_PHASED_ROLLOUT_RELEASE_TIMEOUT_SECONDS,
            )
            for engine in self.rollout_engines
            if engine is not None
        ]
        if not refs:
            raise RuntimeError("phased rollout release found zero live engines")
        pending = list(refs)
        # Leave a small RPC-completion margin outside each engine's HTTP
        # release deadline instead of racing the same absolute duration.
        deadline = (
            time.monotonic()
            + GPU_PHASED_ROLLOUT_RELEASE_TIMEOUT_SECONDS
            + 1.0
        )
        try:
            while pending:
                if self._gpu_phased_cancellation_requested():
                    raise RuntimeError(
                        "phased GPU verifier task was canceled during rollout release"
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("phased rollout model release timed out")
                done, pending = ray.wait(
                    pending,
                    num_returns=1,
                    timeout=min(GPU_PHASED_CANCELLATION_POLL_SECONDS, remaining),
                )
                if done:
                    ray.get(done[0])
        except BaseException:
            for ref in pending:
                try:
                    ray.cancel(ref, force=False, recursive=True)
                except Exception:
                    logger.exception("Failed to cancel a phased rollout release ref")
            raise

    def onload(self, tags: list[str] | None = None):
        if getattr(self.args, "tt_gpu_phased_verifier", False):
            return self._onload_gpu_phased_rollout_engines(tags)
        return ray.get(
            [
                engine.resume_memory_occupation.remote(tags=tags)
                for engine in self.rollout_engines
                if engine is not None
            ]
        )

    def _onload_gpu_phased_rollout_engines(
        self,
        tags: list[str] | None,
    ) -> None:
        """Resume every SGLang engine under nested active deadlines."""

        refs = [
            engine.resume_memory_occupation.remote(
                tags=tags,
                timeout_seconds=GPU_PHASED_ENGINE_RESUME_TIMEOUT_SECONDS,
            )
            for engine in self.rollout_engines
            if engine is not None
        ]
        if not refs:
            raise RuntimeError("phased rollout resume found zero live engines")
        pending = list(refs)
        deadline = time.monotonic() + GPU_PHASED_MANAGER_RESUME_TIMEOUT_SECONDS
        try:
            while pending:
                if self._gpu_phased_cancellation_requested():
                    raise RuntimeError("phased rollout model resume was canceled")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("phased rollout model resume timed out")
                done, pending = ray.wait(
                    pending,
                    num_returns=1,
                    timeout=min(
                        GPU_PHASED_CANCELLATION_POLL_SECONDS,
                        remaining,
                    ),
                )
                if done:
                    ray.get(done[0])
        except BaseException:
            for ref in pending:
                try:
                    ray.cancel(ref, force=False, recursive=True)
                except Exception:
                    logger.exception(
                        "Failed to cancel a phased rollout resume ref"
                    )
            raise
        logger.info(
            "GPU_PHASED rollout_id=%s stage=rollout_engines_onloaded "
            "tags=%s engines=%s",
            int(getattr(self, "_gpu_phased_expected_rollout_id", 0)),
            ",".join(str(tag) for tag in (tags or ())) or "all",
            len(refs),
        )

    def onload_weights(self):
        self.onload(tags=[GPU_MEMORY_TYPE_WEIGHTS])

    def onload_kv(self):
        tags = [GPU_MEMORY_TYPE_KV_CACHE]
        if GPU_MEMORY_TYPE_CUDA_GRAPH is not None:
            tags.append(GPU_MEMORY_TYPE_CUDA_GRAPH)
        self.onload(tags=tags)

    def recover_rollout_engines(self):
        """Restart any dead rollout engines and update num_new_engines for update_weights detection."""
        self.health_monitoring_pause()
        if self.rollout_id == -1:
            return self.rollout_engines, self.rollout_engine_lock, self.num_new_engines

        dead_indices = [i for i, engine in enumerate(self.all_rollout_engines) if engine is None]
        self.num_new_engines = init_rollout_engines(self.args, self.pg, self.all_rollout_engines)
        logger.info(f"Recovered {self.num_new_engines} dead rollout engines")
        assert self.num_new_engines == len(dead_indices), "num_new_engines does not match dead_indices length"
        if self.args.offload_rollout and dead_indices:
            new_engines = [self.all_rollout_engines[i] for i in dead_indices]
            ray.get([engine.release_memory_occupation.remote() for engine in new_engines])
            ray.get([engine.resume_memory_occupation.remote(tags=[GPU_MEMORY_TYPE_WEIGHTS]) for engine in new_engines])

        return self.rollout_engines, self.rollout_engine_lock, self.num_new_engines

    def clear_num_new_engines(self):
        # when fault tolerance is not enabled, we need to manually clear num_new_engines after update_weights
        self.num_new_engines = 0

    def health_monitoring_pause(self) -> None:
        if self._health_monitor is not None:
            self._health_monitor.pause()

    def health_monitoring_resume(self) -> None:
        if self._health_monitor is not None:
            self._health_monitor.resume()

    def check_weights(self, action: str):
        return ray.get([engine.check_weights.remote(action=action) for engine in self.rollout_engines])

    @staticmethod
    def _phased_sample_context(sample: Sample) -> tuple[Any, dict[str, Any] | None]:
        metadata = sample.metadata
        if not isinstance(metadata, dict):
            raise RuntimeError("phased GPU verifier sample metadata must be a dict")
        parent_program = metadata.get("parent_program")
        if parent_program is None:
            raise RuntimeError("phased GPU verifier sample is missing parent_program")
        context = metadata.get("tt_context")
        audit = metadata.get("tt_batch_audit")
        if isinstance(context, dict) and isinstance(audit, dict):
            context = {**context, **audit}
        if not isinstance(context, dict):
            raise RuntimeError("phased GPU verifier sample is missing tt_context")
        return parent_program, context

    def _dispatch_gpu_verifier_requests(self, requests, *, on_final_outcome):
        """Dispatch all verifier requests and preserve their request order."""
        outcomes = self._gpu_phased_verifier_pool.dispatch(
            requests,
            on_final_outcome=on_final_outcome,
            cancellation_requested=self._gpu_phased_cancellation_requested,
        )
        if len(outcomes) != len(requests):
            raise RuntimeError("phased verifier dispatch returned wrong outcome cardinality")
        self._raise_if_gpu_phased_canceled("verifier dispatch")
        return outcomes

    @staticmethod
    def _gpu_phased_cancellation_requested() -> bool:
        """Return Ray's cooperative cancellation flag for this actor task."""
        return bool(ray.get_runtime_context().is_canceled())

    def _raise_if_gpu_phased_canceled(self, stage: str) -> None:
        if self._gpu_phased_cancellation_requested():
            raise RuntimeError(
                "phased GPU verifier task was canceled before core commit: "
                f"{stage}"
            )

    def phased_cancellation_barrier(self) -> dict[str, Any]:
        """A queued acknowledgement that the prior regular-actor task exited."""

        pool = getattr(self, "_gpu_phased_verifier_pool", None)
        if pool is None:
            verifier_closure = {
                "closed": True,
                "closure_proven": True,
                "terminal_close_failures": (),
            }
        else:
            verifier_closure = pool.closure_status()
            if not verifier_closure.get("closed"):
                try:
                    # This method is queued behind the canceled regular actor
                    # task.  It is therefore the final bounded opportunity to
                    # close an idle pool when the failure happened outside the
                    # phased _get_rollout_data body.
                    pool.close()
                except Exception:
                    logger.exception(
                        "Phased cancellation barrier could not prove verifier-pool closure"
                    )
                verifier_closure = pool.closure_status()
        verifier_cleanup_proven = bool(
            verifier_closure.get("closed")
            and verifier_closure.get("closure_proven")
            and not verifier_closure.get("terminal_close_failures")
        )
        status = {
            "poisoned": bool(self._gpu_phased_poisoned),
            "live_captured_rollout_engines": len(self._gpu_phased_engine_processes),
            "verifier_closure": verifier_closure,
            "cleanup_proven": (
                not self._gpu_phased_engine_processes
                and verifier_cleanup_proven
            ),
        }
        if self._gpu_phased_engine_processes:
            # Cleanup may discover late descendants that were not in the
            # driver's initial snapshot.  Transfer the retained identities
            # before asking the driver to execute the terminal fail-stop.
            status["driver_cleanup_plan"] = (
                self._gpu_phased_driver_cleanup_plan_payload()
            )
        return status

    def _get_gpu_phased_rollout_data(self, rollout_id):
        """Run generation, release SGLang, verify on all GPUs, then commit."""
        from openevolve.phased_verifier import (
            ExternalEvaluationPayload,
            PhasedEvaluationBatch,
            PreparedExternalEvaluation,
        )
        from openevolve_adapted.examples.gpu_mode.backend_config import (
            LOCAL_BACKEND,
            resolve_training_gpu_target_id,
            resolve_training_worker_timeout_seconds,
        )
        from openevolve_adapted.examples.gpu_mode.evaluators.evaluator_modular import (
            _evaluation_result_from_local_payload,
            evaluate_static_code_gate,
        )
        from slime.ray.gpu_phased_verifier import (
            GPUVerifierRequest,
            VerifierAttemptIdentity,
        )
        from slime.rollout.rm_hub.evolving_gym_rm import apply_evolving_gym_result
        from slime.rollout.sglang_rollout import finalize_phased_rollout, generate_phased_rollout

        self._validate_gpu_phased_contract()
        if self._gpu_phased_poisoned:
            raise RuntimeError("phased GPU verifier run is poisoned after an earlier failure")
        if rollout_id != self._gpu_phased_expected_rollout_id:
            raise RuntimeError(
                "phased GPU verifier requires a contiguous rollout sequence: "
                f"expected {self._gpu_phased_expected_rollout_id}, got {rollout_id}"
            )
        if self._gpu_phased_verifier_pool is None:
            raise RuntimeError("phased GPU verifier pool was not initialized")

        gym = None
        prepared_items: list[tuple[int, Sample, Any, dict[str, Any]]] = []
        completed_items: list[tuple[int, Sample, Any, dict[str, Any]]] = []
        adopted_by_preparation: dict[str, Any] = {}
        adopted_handles: list[Any] = []
        generated = None
        try:
            evolving_gym_manager = getattr(
                self.data_source,
                "evolving_gym_manager",
                None,
            )
            gym = getattr(evolving_gym_manager, "gym", None)
            if gym is None:
                raise RuntimeError(
                    "phased GPU verifier requires an initialized evolving gym manager"
                )
            self._raise_if_gpu_phased_canceled("before generation")
            generated = generate_phased_rollout(
                self.args,
                rollout_id,
                self.data_source,
                self._gpu_phased_cancellation_requested,
            )
            generated_count = sum(len(group) for group in generated.groups)
            logger.info(
                "GPU_PHASED rollout_id=%s stage=generation_complete children=%s",
                rollout_id,
                generated_count,
            )

            # This is the single rollout-model release for the phased path.  It
            # completes before parsing, verifier subprocess creation, or any
            # sampler/database/evidence child mutation.
            self._offload_gpu_phased_rollout_engines()
            logger.info(
                "GPU_PHASED rollout_id=%s stage=rollout_engines_unloaded engines=%s",
                rollout_id,
                len(self.all_rollout_engines),
            )
            self._raise_if_gpu_phased_canceled("generation and rollout release")

            problem_id = str(gym._current_problem_type() or "")
            if not problem_id:
                raise RuntimeError("phased GPU verifier could not resolve the gpu_mode problem id")
            target_id, target_source = resolve_training_gpu_target_id(
                problem_id,
                getattr(gym.config, "template_variables", None),
                backend=LOCAL_BACKEND,
            )
            worker_timeout_seconds = resolve_training_worker_timeout_seconds()

            for group in generated.groups:
                for sample in group:
                    sequence = (sample.metadata or {}).get("tt_gpu_phased_enqueue_sequence")
                    if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
                        raise RuntimeError("phased sample is missing a valid generation completion sequence")
                    parent_program, context = self._phased_sample_context(sample)
                    prepared = gym.prepare_response_for_external_verifier(
                        sample.response or "",
                        parent_program,
                        context,
                    )
                    item = (sequence, sample, prepared, context)
                    prepared_items.append(item)
                    if not isinstance(prepared, PreparedExternalEvaluation):
                        completed_items.append(item)
            prepared_items.sort(key=lambda item: item[0])
            sequences = [item[0] for item in prepared_items]
            if sequences != list(range(len(prepared_items))):
                raise RuntimeError(f"phased generation completion sequence is not contiguous: {sequences}")

            external_items = []
            for item in prepared_items:
                _sequence, _sample, prepared, _context = item
                if not isinstance(prepared, PreparedExternalEvaluation):
                    continue
                static_rejection = evaluate_static_code_gate(
                    prepared.evaluation_code,
                    problem_id,
                )
                if static_rejection is None:
                    external_items.append(item)
                    continue
                payload = ExternalEvaluationPayload(
                    result_id=str(uuid.uuid4()),
                    preparation_id=prepared.preparation_id,
                    child_program_id=prepared.child_program_id,
                    metrics=dict(static_rejection.metrics),
                    artifacts=dict(static_rejection.artifacts or {}),
                )
                adopted = gym.evaluator.adopt_external_evaluation(payload)
                adopted_by_preparation[prepared.preparation_id] = adopted
                adopted_handles.append(adopted)
                completed_items.append(item)

            # The first-use canary runs only after generation has released the
            # rollout model and pure CPU preparation/static rejection has
            # closed every response.
            self._raise_if_gpu_phased_canceled("CPU preparation")
            if not self._gpu_phased_canary_complete:
                self._gpu_phased_verifier_pool.canary(
                    rollout_id=rollout_id,
                    problem_id=problem_id,
                    target_id=target_id,
                    worker_timeout_seconds=worker_timeout_seconds,
                    cancellation_requested=(
                        self._gpu_phased_cancellation_requested
                    ),
                )
                self._gpu_phased_canary_complete = True
                logger.info(
                    "GPU_PHASED rollout_id=%s stage=canary_complete slots=%s",
                    rollout_id,
                    self._gpu_phased_verifier_pool.available_slot_count(),
                )
                self._raise_if_gpu_phased_canceled("verifier canary")

            requests = []
            for _sequence, _sample, prepared, context in external_items:
                child_attempt_id = context.get("child_attempt_id")
                if not isinstance(child_attempt_id, str) or not child_attempt_id:
                    raise RuntimeError("phased verifier request is missing child_attempt_id")
                requests.append(
                    GPUVerifierRequest(
                        identity=VerifierAttemptIdentity(
                            rollout_id=rollout_id,
                            child_attempt_id=child_attempt_id,
                            child_id=prepared.child_program_id,
                            code_sha256=hashlib.sha256(prepared.evaluation_code.encode("utf-8")).hexdigest(),
                        ),
                        problem_id=problem_id,
                        target_id=target_id,
                        code=prepared.evaluation_code,
                        gpu_target_source=target_source,
                        worker_timeout_seconds=worker_timeout_seconds,
                    )
                )

            def adopt_and_relinquish(original_index, request, outcome) -> None:
                if not 0 <= original_index < len(external_items):
                    raise RuntimeError(
                        "phased verifier callback returned an invalid request index: "
                        f"{original_index}"
                    )
                original_request = requests[original_index]
                if (
                    original_request.identity.retry_index != 0
                    or request.identity.retry_index not in {0, 1}
                    or replace(
                        request,
                        identity=replace(request.identity, retry_index=0),
                    )
                    != original_request
                    or outcome.identity != request.identity
                ):
                    raise RuntimeError(
                        "phased verifier callback changed the original request identity or payload"
                    )
                _sequence, _sample, prepared, _context = external_items[original_index]
                if prepared.preparation_id in adopted_by_preparation:
                    raise RuntimeError(
                        "phased verifier callback repeated a finalized child: "
                        f"{prepared.child_program_id}"
                    )
                local_payload = dict(outcome.payload)
                if outcome.is_infra_failure:
                    # The pool only delivers a final infrastructure outcome
                    # after proving identity, actor completion, and closure.
                    # Preserve the diagnostic payload, never its partial score.
                    local_payload = {
                        "status": "infra_failure",
                        "message": outcome.infra_error,
                        "details": {
                            "worker_payload": local_payload,
                            "retry_index": request.identity.retry_index,
                        },
                        "environment": local_payload.get("environment") or {},
                        "normalized_metrics": {
                            "correctness": 0.0,
                            "validity": 0.0,
                            "reward": 0.0,
                            "raw_score": None,
                        },
                    }
                evaluated = _evaluation_result_from_local_payload(
                    local_payload, prepared.evaluation_code,
                )
                artifacts = dict(evaluated.artifacts or {})
                if outcome.is_infra_failure:
                    artifacts.update({
                        "infrastructure_status": "failed",
                        "error_type": "gpu_phased_evaluator_infrastructure_error",
                    })
                payload = ExternalEvaluationPayload(
                    result_id=str(uuid.uuid4()),
                    preparation_id=prepared.preparation_id,
                    child_program_id=prepared.child_program_id,
                    metrics=dict(evaluated.metrics),
                    artifacts=artifacts,
                    runtime_environment_path=outcome.source_runtime_environment_path,
                    source_runtime_root=outcome.source_runtime_root,
                    ownership_token=outcome.ownership_token,
                )
                adopted = gym.evaluator.adopt_external_evaluation(payload)
                try:
                    adopted_handles.append(adopted)
                except BaseException:
                    try:
                        gym.evaluator.release_external_evaluation(adopted)
                    except Exception:
                        logger.exception(
                            "Failed to release an unledgered phased verifier adoption"
                        )
                    raise
                adopted_by_preparation[prepared.preparation_id] = adopted

                ownership_token = adopted.ownership_token
                if ownership_token is not None and not self._gpu_phased_verifier_pool.relinquish_runtime(
                    outcome.identity,
                    ownership_token,
                ):
                    raise RuntimeError(
                        "phased runtime ownership relinquishment failed for "
                        f"{outcome.identity.attempt_key}"
                    )
                completed_items.append(external_items[original_index])

            if requests:
                self._dispatch_gpu_verifier_requests(
                    requests,
                    on_final_outcome=adopt_and_relinquish,
                )

            # No sampler, temp-DB, evidence, or child-program mutation may
            # begin until every verifier actor proves it has no live attempt
            # and every source-owned runtime has been acknowledged.
            self._gpu_phased_verifier_pool.assert_quiescent()
            logger.info(
                "GPU_PHASED rollout_id=%s stage=quiescence_complete verified=%s",
                rollout_id,
                len(requests),
            )
            self._raise_if_gpu_phased_canceled("quiescence barrier")
            if len(completed_items) != len(prepared_items):
                raise RuntimeError("phased verifier did not close every prepared child")

            # This is the cancellation commit boundary.  Ray actor
            # cancellation is cooperative, so after the final check we
            # intentionally do not inspect the flag again: a late cancellation
            # cannot by itself interrupt the ordered commit between children.
            # The driver's bounded terminal fail-stop still invalidates the
            # fresh-only run if this region never drains.  Any operational
            # commit error follows the poison path below.
            gym.activate_phased_tt_execution_commit(rollout_id)
            # Upstream updates the sampler as each evaluation returns.  The
            # phased resource barrier delays those updates, but all parents
            # are already selected and no selection occurs during this batch.
            # Replay the observed evaluation completion order so duplicate
            # representatives and lineage ties are not chosen by generation
            # order.  CPU rejections complete before external verification.
            for _sequence, sample, prepared, context in completed_items:
                adopted = adopted_by_preparation.get(prepared.preparation_id)
                result = run(
                    gym.finalize_prepared_response(
                        prepared,
                        adopted,
                        sampler_save=False,
                        strict_core_mutations=True,
                    )
                )
                sample.reward = apply_evolving_gym_result(
                    self.args,
                    sample,
                    result,
                    tt_context=context,
                    strict_core_mutations=True,
                )

            finalized = finalize_phased_rollout(
                self.args,
                rollout_id,
                self.data_source,
                generated,
            )
            logger.info(
                "GPU_PHASED rollout_id=%s stage=commit_complete children=%s",
                rollout_id,
                len(prepared_items),
            )
            self._gpu_phased_expected_rollout_id += 1
            return finalized
        except BaseException:
            self._gpu_phased_poisoned = True
            if self._gpu_phased_verifier_pool is not None:
                try:
                    self._gpu_phased_verifier_pool.close()
                except Exception:
                    # The pool retains this terminal failure so the queued
                    # cancellation barrier and the later dispose both reject
                    # an unproven verifier closure.
                    logger.exception(
                        "Failed to prove phased verifier-pool closure while preserving the original error"
                    )
            try:
                self._terminate_gpu_phased_rollout_engines()
            except Exception:
                logger.exception(
                    "Failed to prove phased rollout-engine cleanup while preserving the original error"
                )
            if gym is not None:
                try:
                    gym.abort_phased_tt_execution(
                        rollout_id=rollout_id,
                        reason="gpu_phased_rollout_exception",
                        batch=PhasedEvaluationBatch(rollout_id=rollout_id, adoptions=tuple(adopted_handles)),
                    )
                except Exception:
                    logger.exception("Failed to abort phased TT execution while preserving the original error")
            raise

    def _get_rollout_data(self, rollout_id):
        if hasattr(self, "_dynamic_global_batch_size"):
            delattr(self, "_dynamic_global_batch_size")

        if self.args.load_debug_rollout_data:
            data = torch.load(
                self.args.load_debug_rollout_data.format(rollout_id=rollout_id),
                weights_only=False,
            )["samples"]
            data = [Sample.from_dict(sample) for sample in data]
            if (ratio := self.args.load_debug_rollout_data_subsample) is not None:
                original_num_rows = len(data)
                rough_subsample_num_rows = int(original_num_rows * ratio)
                data = data[: rough_subsample_num_rows // 2] + data[-rough_subsample_num_rows // 2 :]
                logger.info(
                    f"Subsample loaded debug rollout data using {ratio=} and change num rows {original_num_rows} -> {len(data)}"
                )
            metrics = None
        elif getattr(self.args, "tt_gpu_phased_verifier", False):
            output = self._get_gpu_phased_rollout_data(rollout_id)
            data, metrics = output.samples, output.metrics
        else:
            output = call_rollout_fn(self.generate_rollout, self.args, rollout_id, self.data_source, evaluation=False)
            metrics = output.metrics
            data = output.samples

        if not self.args.load_debug_rollout_data:
            # flatten the data if it is a list of lists
            while isinstance(data[0], list):
                data = list(itertools.chain.from_iterable(data))

            if not self.args.disable_rollout_trim_samples:
                global_batch_size = self.args.global_batch_size
                if self.args.use_dynamic_global_batch_size:
                    logger.info(f"Collected {len(data)} samples from rollout to train with dynamic global batch size")
                    # TODO: this is a temporary solution, we should directly save dynamic_global_batch_size to rollout data
                    self._dynamic_global_batch_size = self._compute_dynamic_global_batch_size(len(data))
                    global_batch_size = self._dynamic_global_batch_size

                if len(data) % global_batch_size != 0:
                    trim_len = (len(data) // global_batch_size) * global_batch_size
                    if trim_len == 0:
                        raise ValueError(f"Not enough samples {len(data)} for global_batch_size {global_batch_size}")
                    origin_data_length = len(data)
                    data = data[:trim_len]
                    logger.info(f"trim number of samples from {origin_data_length} to {trim_len}")
                logger.info(f"Final collected {len(data)} samples from rollout to train")

        return data, metrics

    def _compute_dynamic_global_batch_size(self, num_samples: int) -> int:
        """Calculate dynamic global_batch_size to ensure only one training step.

        Strategy: global_batch_size = num_samples rounded down to a multiple of dp_size
        This ensures num_steps_per_rollout = num_samples // global_batch_size = 1
        """
        dp_size = self.train_parallel_config["dp_size"]
        original_gbs = self.args.global_batch_size

        # Round down to a multiple of dp_size to ensure only one training step
        dynamic_gbs = (num_samples // dp_size) * dp_size

        if dynamic_gbs == 0:
            # Too few samples, use at least dp_size
            dynamic_gbs = dp_size
            logger.warning(f"num_samples={num_samples} < dp_size={dp_size}, using dp_size as global_batch_size")

        # Calculate how many samples will be discarded
        wasted = num_samples - dynamic_gbs

        if dynamic_gbs != original_gbs or wasted > 0:
            logger.info(
                f"Dynamic global_batch_size: {original_gbs} -> {dynamic_gbs} "
                f"(num_samples={num_samples}, dp_size={dp_size}, "
                f"num_steps=1, wasted={wasted})"
            )

        return dynamic_gbs

    def _save_debug_rollout_data(self, data, rollout_id, evaluation: bool):
        # TODO to be refactored (originally Buffer._set_data)
        if (path_template := self.args.save_debug_rollout_data) is not None:
            path = Path(path_template.format(rollout_id=("eval_" if evaluation else "") + str(rollout_id)))
            logger.info(f"Save debug rollout data to {path}")
            path.parent.mkdir(parents=True, exist_ok=True)

            # TODO may improve the format
            if evaluation:
                dump_data = dict(
                    samples=[sample.to_dict() for dataset_name, info in data.items() for sample in info["samples"]]
                )
            else:
                dump_data = dict(
                    samples=[sample.to_dict() for sample in data],
                )

            torch.save(dict(rollout_id=rollout_id, **dump_data), path)

    def _post_process_rewards(self, samples: list[Sample] | list[list[Sample]]):
        if self.custom_reward_post_process_func is not None:
            return self.custom_reward_post_process_func(self.args, samples)

        raw_rewards = [sample.get_reward_value(self.args) for sample in samples]

        if (
            getattr(self.args, "evolving_gym_mode", "classic") == "tt_discover"
            and getattr(self.args, "tt_adv_estimator", "grpo") == "entropic_adaptive_beta"
        ):
            grouped_items = group_by(
                enumerate(samples),
                key=lambda item: (
                    item[1].group_index
                    if item[1].group_index is not None
                    else item[0] // max(int(getattr(self.args, "n_samples_per_prompt", 1)), 1)
                ),
            )
            entropic_advantages = [0.0] * len(samples)
            for items in grouped_items.values():
                group_indices = [idx for idx, _sample in items]
                group_rewards = torch.tensor([raw_rewards[idx] for idx in group_indices], dtype=torch.float32)
                group_advantages = _compute_entropic_adaptive_beta_advantages(group_rewards)
                for idx, advantage in zip(group_indices, group_advantages.tolist(), strict=True):
                    entropic_advantages[idx] = float(advantage)
            return raw_rewards, entropic_advantages

        if (
            self.args.advantage_estimator in ["grpo", "gspo", "reinforce_plus_plus_baseline"]
            and self.args.rewards_normalization
        ):
            # group norm
            rewards = torch.tensor(raw_rewards, dtype=torch.float)
            if rewards.shape[-1] == self.args.n_samples_per_prompt * self.args.rollout_batch_size:
                rewards = rewards.reshape(-1, self.args.n_samples_per_prompt)
            else:
                # when samples count are not equal in each group
                rewards = rewards.view(-1, rewards.shape[-1])
            mean = rewards.mean(dim=-1, keepdim=True)
            rewards = rewards - mean

            if self.args.advantage_estimator in ["grpo", "gspo"] and self.args.grpo_std_normalization:
                std = rewards.std(dim=-1, keepdim=True)
                rewards = rewards / (std + 1e-6)

            return raw_rewards, rewards.flatten().tolist()

        return raw_rewards, raw_rewards

    def _convert_samples_to_train_data(self, samples: list[Sample] | list[list[Sample]]):
        """
        Convert inference generated samples to training data.
        """
        if self.custom_convert_samples_to_train_data_func is not None:
            return self.custom_convert_samples_to_train_data_func(self.args, samples)

        raw_rewards, rewards = self._post_process_rewards(samples)

        assert len(raw_rewards) == len(samples)
        assert len(rewards) == len(samples)

        train_data = {
            "tokens": [sample.tokens for sample in samples],
            "response_lengths": [sample.response_length for sample in samples],
            # some reward model, e.g. remote rm, may return multiple rewards,
            # we could use key to select the reward.
            "rewards": rewards,
            "raw_reward": raw_rewards,
            "truncated": [1 if sample.status == Sample.Status.TRUNCATED else 0 for sample in samples],
            "sample_indices": [sample.index for sample in samples],
        }

        # loss mask
        # TODO: compress the loss mask
        loss_masks = []
        for sample in samples:
            # always instantiate loss_mask if not provided
            if sample.loss_mask is None:
                sample.loss_mask = [1] * sample.response_length

            assert (
                len(sample.loss_mask) == sample.response_length
            ), f"loss mask length {len(sample.loss_mask)} != response length {sample.response_length}"
            if sample.remove_sample:
                sample.loss_mask = [0] * sample.response_length
            loss_masks.append(sample.loss_mask)
        train_data["loss_masks"] = loss_masks

        # overwriting the raw reward
        if samples[0].metadata and "raw_reward" in samples[0].metadata:
            train_data["raw_reward"] = [sample.metadata["raw_reward"] for sample in samples]

        # For rollout buffer
        if samples[0].metadata and "round_number" in samples[0].metadata:
            train_data["round_number"] = [sample.metadata["round_number"] for sample in samples]

        # Add rollout log probabilities for off-policy correction
        if samples[0].rollout_log_probs is not None:
            train_data["rollout_log_probs"] = [sample.rollout_log_probs for sample in samples]

        if samples[0].rollout_routed_experts is not None:
            train_data["rollout_routed_experts"] = [sample.rollout_routed_experts for sample in samples]

        if samples[0].train_metadata is not None:
            train_data["metadata"] = [sample.train_metadata for sample in samples]

        if any(sample.multimodal_train_inputs is not None for sample in samples):
            train_data["multimodal_train_inputs"] = [sample.multimodal_train_inputs for sample in samples]

        if samples[0].teacher_log_probs is not None:
            train_data["teacher_log_probs"] = [sample.teacher_log_probs for sample in samples]

        return train_data

    def set_train_parallel_config(self, config: dict):
        self.train_parallel_config = config

    def _split_train_data_by_dp(self, data, dp_size):
        """Split the train data by data parallel size."""
        rollout_data = {}

        if "prompt" in data:
            rollout_data["prompt"] = data["prompt"]

        total_lengths = [len(t) for t in data["tokens"]]
        data["total_lengths"] = total_lengths

        if self.args.balance_data:
            partitions = get_seqlen_balanced_partitions(total_lengths, dp_size, equal_size=True)
        else:
            partitions = [range(i, len(total_lengths), dp_size) for i in range(dp_size)]

        rollout_data_refs = []

        for i in range(dp_size):
            rollout_data = {}
            partition = partitions[i]
            rollout_data["partition"] = partition
            for key in [
                "tokens",
                "multimodal_train_inputs",
                "response_lengths",
                "rewards",
                "truncated",
                "loss_masks",
                "round_number",
                "sample_indices",
                "rollout_log_probs",
                "rollout_routed_experts",
                "prompt",
                "teacher_log_probs",
            ]:
                if key not in data:
                    continue
                val = [data[key][j] for j in partition]
                rollout_data[key] = val
            # keys that need to be splited at train side
            for key in [
                "raw_reward",
                "total_lengths",
            ]:
                if key not in data:
                    continue
                rollout_data[key] = data[key]
            # Pass dynamic global_batch_size to training side
            if hasattr(self, "_dynamic_global_batch_size"):
                rollout_data["dynamic_global_batch_size"] = self._dynamic_global_batch_size
            rollout_data_refs.append(Box(ray.put(rollout_data)))
        return rollout_data_refs


def init_rollout_engines(args, pg, all_rollout_engines):
    if args.debug_train_only:
        return 0

    num_gpu_per_engine = min(args.rollout_num_gpus_per_engine, args.num_gpus_per_node)
    num_engines = args.rollout_num_gpus // num_gpu_per_engine
    assert len(all_rollout_engines) == num_engines
    if args.prefill_num_servers is not None:
        prefill_num_servers = args.prefill_num_servers * args.rollout_num_gpus_per_engine // num_gpu_per_engine
        assert (
            num_engines > prefill_num_servers
        ), f"num_engines {num_engines} should be larger than prefill_num_servers {prefill_num_servers}"

    pg, reordered_bundle_indices, reordered_gpu_ids = pg
    if getattr(args, "custom_model_provider_path", None) == QWEN38_27B_PROVIDER_PATH:
        num_rollout_gpus = args.rollout_num_gpus
        ordinals = [_qwen38_local_gpu_ordinal(value) for value in reordered_gpu_ids]
        if ordinals != list(range(num_rollout_gpus)):
            raise RuntimeError(
                "Qwen3.8 rollout placement must match the requested local GPU "
                f"order 0..{num_rollout_gpus - 1}: {ordinals}"
            )
        engine_bases = [
            ordinals[index * num_gpu_per_engine] for index in range(num_engines)
        ]
        engine_width = args.rollout_num_gpus_per_engine
        # Each TP4 engine occupies four GPUs from this job's local allocation.
        supported_tp4 = (
            engine_width == 4
            and getattr(args, "actor_num_nodes", 1) == 1
            and getattr(args, "actor_num_gpus_per_node", num_rollout_gpus) == num_rollout_gpus
            and args.num_gpus_per_node >= num_rollout_gpus
            and getattr(args, "sglang_pp_size", 1) == 1
            and getattr(args, "sglang_dp_size", 1) == 1
            and args.prefill_num_servers is None
        )
        if engine_width not in (1, 2) and not supported_tp4:
            raise RuntimeError(
                f"Qwen3.8 rollout engine width must be 1, 2, or 4, got {engine_width}; "
                "TP4 requires one node with matching actor/rollout GPUs, SGLang PP/DP1, no disaggregated "
                "prefill"
            )
        expected_engine_bases = list(range(0, num_rollout_gpus, engine_width))
        if engine_bases != expected_engine_bases:
            raise RuntimeError(
                f"Qwen3.8 TP{engine_width} rollout engine bases must be "
                f"{expected_engine_bases}, got {engine_bases}"
            )

    RolloutRayActor = ray.remote(SGLangEngine)

    rollout_engines = []
    for i in range(num_engines):
        if all_rollout_engines[i] is not None:
            continue

        num_gpus = 0.2
        num_cpus = num_gpus

        # Get the base GPU ID from placement group
        # Ray may report either a numeric resource id or the original
        # CUDA_VISIBLE_DEVICES UUID.  Preserve that identity until the SGLang
        # actor maps it to a local ordinal in its own environment.
        base_gpu_id = reordered_gpu_ids[i * num_gpu_per_engine]

        scheduling_strategy = PlacementGroupSchedulingStrategy(
            placement_group=pg,
            placement_group_capture_child_tasks=True,
            placement_group_bundle_index=reordered_bundle_indices[i * num_gpu_per_engine],
        )

        env_vars = _rollout_engine_env_vars(args)

        worker_type = "regular"
        if args.prefill_num_servers is not None:
            if i < prefill_num_servers:
                worker_type = "prefill"
            else:
                worker_type = "decode"

        rollout_engine = RolloutRayActor.options(
            num_cpus=num_cpus,
            num_gpus=num_gpus,
            scheduling_strategy=scheduling_strategy,
            runtime_env={
                "env_vars": env_vars,
            },
        ).remote(args, rank=i, worker_type=worker_type, base_gpu_id=base_gpu_id)

        rollout_engines.append((i, rollout_engine))
        all_rollout_engines[i] = rollout_engine

    num_new_engines = len(rollout_engines)

    if num_new_engines == 0:
        return num_new_engines

    if args.rollout_external:
        addr_and_ports = _allocate_rollout_engine_addr_and_ports_external(args=args, rollout_engines=rollout_engines)
    else:
        addr_and_ports = _allocate_rollout_engine_addr_and_ports_normal(
            args=args, num_engines=num_engines, rollout_engines=rollout_engines
        )

    # TODO: don't ray.get here to overlap train actor init with rollout engine init.
    # somehow if we don't sync here, the --debug-rollout-only mode will crash.
    init_handles = [engine.init.remote(**(addr_and_ports[rank])) for rank, engine in rollout_engines]
    ray.get(init_handles)

    return num_new_engines


def _allocate_rollout_engine_addr_and_ports_external(args, rollout_engines):
    addr_and_ports = []
    for rank, _ in rollout_engines:
        addr = args.rollout_external_engine_addrs[rank]
        [host, port] = addr.split(":")
        addr_and_ports.append(
            dict(
                dist_init_addr=addr,
                nccl_port=None,
                host=host,
                port=int(port),
            )
        )
    return addr_and_ports


def _allocate_rollout_engine_addr_and_ports_normal(*, args, num_engines, rollout_engines):
    # get ports
    # there are 4 ports we need to allocate
    # 1. server port
    # 2. nccl port
    # 3. dist_init_addr port
    # 4. other ports for dp_attention, which is of size 4 + dp_size
    num_engines_per_node = max(
        1, min(args.num_gpus_per_node, args.rollout_num_gpus) // args.rollout_num_gpus_per_engine
    )
    addr_and_ports = [{} for _ in range(num_engines)]

    # Calculate prefill limit to identify prefill engines
    prefill_limit = 0
    if args.prefill_num_servers is not None:
        num_gpu_per_engine = min(args.rollout_num_gpus_per_engine, args.num_gpus_per_node)
        prefill_limit = args.prefill_num_servers * args.rollout_num_gpus_per_engine // num_gpu_per_engine

    phased_port_bounds = _gpu_phased_application_port_bounds(args)
    visited_nodes = set()
    for rank, engine in rollout_engines:
        if rank // num_engines_per_node in visited_nodes:
            continue
        visited_nodes.add(rank // num_engines_per_node)
        # TODO: currently when restarting engines, we will set port for all engines on this node starting with this rank.
        # e.g. for 8 gpus, if we are restarting engine on gpu 3, we will set port for engine 3,4,5,6,7 on this node.
        num_engines_on_this_node = num_engines_per_node - (rank % num_engines_per_node)

        def get_addr_and_ports(engine):
            # use small ports to prevent ephemeral port between 32768 and 65536.
            # also, ray uses port 10002-19999, thus we avoid near-10002 to avoid racing condition
            start_port = (
                phased_port_bounds[0] + 2
                if phased_port_bounds is not None
                else 15000
            )
            phased_node_addr = None

            def port(consecutive=1):
                nonlocal phased_node_addr, start_port
                requested_port = start_port
                if (
                    phased_port_bounds is not None
                    and requested_port + consecutive - 1
                    > phased_port_bounds[1]
                ):
                    raise RuntimeError(
                        "phased SGLang port allocation exceeds its job-scoped "
                        f"application lease {phased_port_bounds[0]}-"
                        f"{phased_port_bounds[1]}"
                    )
                selected_addr, selected_port = ray.get(
                    engine._get_current_node_ip_and_free_port.remote(
                        start_port=requested_port,
                        consecutive=consecutive,
                    )
                )
                if (
                    phased_port_bounds is not None
                    and selected_port != requested_port
                ):
                    raise RuntimeError(
                        "phased SGLang job-scoped port is unavailable: "
                        f"expected {requested_port}, got {selected_port}"
                    )
                if phased_port_bounds is not None:
                    if (
                        phased_node_addr is not None
                        and phased_node_addr != selected_addr
                    ):
                        raise RuntimeError(
                            "phased SGLang port allocator observed a node "
                            "address change"
                        )
                    phased_node_addr = selected_addr
                start_port = selected_port + consecutive
                return selected_port

            def addr():
                if phased_port_bounds is not None:
                    if phased_node_addr is None:
                        raise RuntimeError(
                            "phased SGLang node address was requested before "
                            "its leased port probe"
                        )
                    return phased_node_addr
                addr, _ = ray.get(engine._get_current_node_ip_and_free_port.remote())
                return addr

            return addr, port

        get_addr, get_port = get_addr_and_ports(engine)

        for i in range(num_engines_on_this_node):
            current_rank = rank + i
            if phased_port_bounds is not None:
                addr_and_ports[current_rank]["port"] = get_port()
                addr_and_ports[current_rank]["host"] = get_addr()
            else:
                addr_and_ports[current_rank]["host"] = get_addr()
                addr_and_ports[current_rank]["port"] = get_port()
            addr_and_ports[current_rank]["nccl_port"] = get_port()

            if args.prefill_num_servers is not None and current_rank < prefill_limit:
                addr_and_ports[current_rank]["disaggregation_bootstrap_port"] = get_port()

        if args.rollout_num_gpus_per_engine > args.num_gpus_per_node:
            num_node_per_engine = args.rollout_num_gpus_per_engine // args.num_gpus_per_node
            if rank % num_node_per_engine == 0:
                # this is the first node in the engine, we need to allocate the dist_init_addr port
                dist_init_addr = f"{get_addr()}:{get_port(30 + args.sglang_dp_size)}"
                for i in range(num_node_per_engine):
                    addr_and_ports[rank + i]["dist_init_addr"] = dist_init_addr
        else:
            for i in range(num_engines_on_this_node):
                addr_and_ports[rank + i]["dist_init_addr"] = f"{get_addr()}:{get_port(30 + args.sglang_dp_size)}"

    for i, _ in rollout_engines:
        for key in ["port", "nccl_port", "dist_init_addr"]:
            assert key in addr_and_ports[i], f"Engine {i} {key} is not set."
        logger.info(f"Ports for engine {i}: {addr_and_ports[i]}")

    return addr_and_ports


def _write_gpu_phased_router_ledger(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _run_gpu_phased_router_guardian(
    run_router,
    router_args,
    *,
    expected_parent_pid: int,
    ledger_path: str,
) -> None:
    """Contain the router tree and close it if the manager process disappears."""

    import signal

    from openevolve_adapted.examples.gpu_mode.local_worker_supervisor import (
        _CLEANUP_SIGNAL,
        arm_subreaper_parent_death_guardian,
        cleanup_descendants,
        read_proc_stat,
    )

    guardian_pid = os.getpid()
    guardian_start_time_ticks = None
    router_pid = None
    router_start_time_ticks = None
    cleanup_reason = None
    ledger_file = Path(ledger_path)

    def write(phase: str, **extra) -> None:
        _write_gpu_phased_router_ledger(
            ledger_file,
            {
                "schema_version": "gpu_phased_router_guardian_v1",
                "phase": phase,
                "guardian_pid": guardian_pid,
                "guardian_start_time_ticks": guardian_start_time_ticks,
                "expected_parent_pid": int(expected_parent_pid),
                "router_pid": router_pid,
                "router_start_time_ticks": router_start_time_ticks,
                "cleanup_reason": cleanup_reason,
                **extra,
            },
        )

    def request_cleanup(reason: str) -> None:
        nonlocal cleanup_reason
        if cleanup_reason is None:
            cleanup_reason = reason

    def handle_cleanup(signum, _frame) -> None:
        request_cleanup(f"signal:{int(signum)}")

    try:
        os.setsid()
        guardian_stat = read_proc_stat(guardian_pid)
        if guardian_stat is None or guardian_stat.state == "Z":
            raise RuntimeError("could not freeze phased router guardian identity")
        guardian_start_time_ticks = guardian_stat.start_time_ticks
        parent_unchanged = arm_subreaper_parent_death_guardian(
            expected_parent_pid=expected_parent_pid,
            cleanup_signal=_CLEANUP_SIGNAL,
            cleanup_handler=handle_cleanup,
        )
        signal.signal(signal.SIGTERM, handle_cleanup)
        if not parent_unchanged:
            request_cleanup("parent_changed_before_arm")
            write("parent_changed", observed_parent_pid=os.getppid())
        else:
            # The guardian is a daemon multiprocessing child so it cannot use
            # multiprocessing.Process itself.  This Linux-only HPC path uses a
            # raw fork after parent-death protection is armed; the child runs
            # the existing router callable while the guardian remains its
            # subreaper and lifecycle owner.
            router_pid = os.fork()
            if router_pid == 0:  # pragma: no cover - exercised by process tests
                try:
                    signal.signal(_CLEANUP_SIGNAL, signal.SIG_DFL)
                    signal.signal(signal.SIGTERM, signal.SIG_DFL)
                    run_router(router_args)
                except BaseException:
                    os._exit(70)
                os._exit(0)
            router_stat = read_proc_stat(router_pid)
            if router_stat is None or router_stat.state == "Z":
                raise RuntimeError("could not freeze phased router identity")
            router_start_time_ticks = router_stat.start_time_ticks
            write("armed", observed_parent_pid=os.getppid())
            while cleanup_reason is None:
                try:
                    exited_pid, status = os.waitpid(router_pid, os.WNOHANG)
                except ChildProcessError:
                    exited_pid, status = router_pid, 0
                if exited_pid == router_pid:
                    request_cleanup(f"router_exited:{status}")
                    break
                time.sleep(0.05)
    except BaseException as exc:
        request_cleanup(f"guardian_exception:{type(exc).__name__}")
        try:
            write(
                "guardian_exception",
                error=f"{type(exc).__name__}: {exc}",
            )
        except Exception:
            pass
    finally:
        remaining = cleanup_descendants(
            guardian_pid,
            term_grace_seconds=2.0,
            kill_grace_seconds=2.0,
            reap=True,
        )
        try:
            write(
                "exited",
                closure_status=(
                    "closed" if not remaining else "descendants_remaining"
                ),
                remaining_descendants=list(remaining),
            )
        except Exception:
            pass


def _start_router(args):
    """Start the legacy router or a parent-death guarded phased router."""

    phased = bool(getattr(args, "tt_gpu_phased_verifier", False))
    if args.sglang_router_ip is not None:
        if phased:
            raise RuntimeError(
                "phased GPU verifier requires a manager-owned local router"
            )
        return None

    phased_port_bounds = _gpu_phased_application_port_bounds(args)
    args.sglang_router_ip = _wrap_ipv6(get_host_info()[1])
    if phased_port_bounds is not None:
        expected_router_port = phased_port_bounds[0]
        if args.sglang_router_port not in (None, expected_router_port):
            raise RuntimeError(
                "phased GPU verifier router port does not match its "
                f"job-scoped lease: {args.sglang_router_port}"
            )
        if not is_port_available(expected_router_port):
            raise RuntimeError(
                "phased GPU verifier router port is unavailable inside its "
                f"job-scoped lease: {expected_router_port}"
            )
        args.sglang_router_port = expected_router_port
    elif args.sglang_router_port is None:
        args.sglang_router_port = find_available_port(random.randint(3000, 4000))

    if args.use_slime_router:
        assert args.prefill_num_servers is None, "slime router does not support prefill_num_servers."
        from slime.router.router import run_router

        router_args = args

    else:
        from sglang_router.launch_router import RouterArgs

        from slime.utils.http_utils import run_router

        router_args = RouterArgs.from_cli_args(args, use_router_prefix=True)
        router_args.host = args.sglang_router_ip
        router_args.port = args.sglang_router_port
        if phased_port_bounds is not None:
            prometheus_port = phased_port_bounds[0] + 1
            if prometheus_port > phased_port_bounds[1] or not is_port_available(
                prometheus_port
            ):
                raise RuntimeError(
                    "phased GPU verifier router metrics port is unavailable "
                    f"inside its job-scoped lease: {prometheus_port}"
                )
            router_args.prometheus_port = prometheus_port
        else:
            router_args.prometheus_port = find_available_port(
                random.randint(4000, 5000)
            )
        router_args.log_level = "warn"
        router_args.request_timeout_secs = args.sglang_router_request_timeout_secs

        if hasattr(args, "sglang_router_policy") and args.sglang_router_policy:
            router_args.policy = args.sglang_router_policy

        if args.prefill_num_servers is not None:
            router_args.pd_disaggregation = True

        logger.info(f"Launch router with args: {router_args}")

    if phased:
        from openevolve_adapted.examples.gpu_mode.local_worker_supervisor import (
            cleanup_external_process_closure,
            read_proc_stat,
        )

        runtime_root = Path(
            tempfile.mkdtemp(prefix="gpu_phased_router_", dir="/tmp")
        )
        runtime_root.chmod(0o700)
        ledger_path = runtime_root / "guardian_ledger.json"
        process = multiprocessing.get_context("spawn").Process(
            target=_run_gpu_phased_router_guardian,
            args=(run_router, router_args),
            kwargs={
                "expected_parent_pid": os.getpid(),
                "ledger_path": str(ledger_path),
            },
        )
        process.daemon = True
        process.start()
        guardian_stat = read_proc_stat(process.pid)
        if guardian_stat is None or guardian_stat.state == "Z":
            shutil.rmtree(runtime_root, ignore_errors=True)
            raise RuntimeError("phased router guardian identity was unavailable")

        deadline = time.monotonic() + GPU_PHASED_ENGINE_PREPARE_TIMEOUT_SECONDS
        ledger = None
        try:
            while time.monotonic() < deadline:
                if ledger_path.exists():
                    try:
                        candidate = json.loads(
                            ledger_path.read_text(encoding="utf-8")
                        )
                    except (OSError, json.JSONDecodeError):
                        candidate = None
                    if (
                        isinstance(candidate, dict)
                        and candidate.get("phase") == "armed"
                    ):
                        ledger = candidate
                        break
                if not process.is_alive():
                    break
                time.sleep(0.02)
            if ledger is None:
                raise TimeoutError(
                    "phased router guardian did not arm before its prepare deadline"
                )
            if (
                ledger.get("schema_version")
                != "gpu_phased_router_guardian_v1"
                or int(ledger.get("guardian_pid", -1)) != process.pid
                or int(ledger.get("guardian_start_time_ticks", -1))
                != guardian_stat.start_time_ticks
            ):
                raise RuntimeError("phased router guardian ledger identity mismatch")
            router_pid = ledger.get("router_pid")
            router_start_time_ticks = ledger.get("router_start_time_ticks")
            if (
                not isinstance(router_pid, int)
                or router_pid <= 0
                or not isinstance(router_start_time_ticks, int)
                or router_start_time_ticks <= 0
            ):
                raise RuntimeError(
                    "phased router guardian ledger has no router identity"
                )
            router_stat = read_proc_stat(router_pid)
            if (
                router_stat is None
                or router_stat.state == "Z"
                or router_stat.start_time_ticks != router_start_time_ticks
            ):
                raise RuntimeError("phased router identity is no longer live")
            # Preserve the legacy startup grace while actively checking both
            # exact identities instead of sleeping past an early crash.
            grace_deadline = min(deadline, time.monotonic() + 3.0)
            while time.monotonic() < grace_deadline:
                current_guardian = read_proc_stat(process.pid)
                current_router = read_proc_stat(router_pid)
                if (
                    current_guardian is None
                    or current_guardian.state == "Z"
                    or current_guardian.start_time_ticks
                    != guardian_stat.start_time_ticks
                    or current_router is None
                    or current_router.state == "Z"
                    or current_router.start_time_ticks
                    != router_start_time_ticks
                ):
                    raise RuntimeError(
                        "phased router exited during startup grace"
                    )
                time.sleep(0.05)
        except BaseException:
            cleanup_external_process_closure(
                [(process.pid, guardian_stat.start_time_ticks)],
                deadline_monotonic=(
                    time.monotonic()
                    + GPU_PHASED_ENGINE_CLEANUP_TIMEOUT_SECONDS
                ),
            )
            shutil.rmtree(runtime_root, ignore_errors=True)
            raise
        logger.info(
            "Router launched at %s:%s under phased guardian %s",
            args.sglang_router_ip,
            args.sglang_router_port,
            process.pid,
        )
        return {
            "process": process,
            "runtime_root": runtime_root,
            "process_identity_closure": (
                (process.pid, guardian_stat.start_time_ticks),
                (router_pid, router_start_time_ticks),
            ),
        }

    process = multiprocessing.Process(target=run_router, args=(router_args,))
    process.daemon = True  # Preserve the pre-existing flag-off process contract.
    process.start()
    time.sleep(3)
    assert process.is_alive()
    logger.info(f"Router launched at {args.sglang_router_ip}:{args.sglang_router_port}")
    return None


def _log_eval_rollout_data(rollout_id, args, data, extra_metrics: dict[str, Any] | None = None):
    if args.custom_eval_rollout_log_function_path is not None:
        custom_log_func = load_function(args.custom_eval_rollout_log_function_path)
        if custom_log_func(rollout_id, args, data, extra_metrics):
            return

    log_dict = extra_metrics or {}
    for key in data.keys():
        rewards = data[key]["rewards"]
        log_dict[f"eval/{key}"] = sum(rewards) / len(rewards)
        if (samples := data[key].get("samples")) is not None:
            log_dict |= dict_add_prefix(compute_metrics_from_samples(args, samples), f"eval/{key}/")
        if "truncated" in data[key]:
            truncated = data[key]["truncated"]
            log_dict[f"eval/{key}-truncated_ratio"] = sum(truncated) / len(truncated)
        if args.log_passrate:
            log_dict |= dict_add_prefix(
                compute_pass_rate(
                    flat_rewards=rewards,
                    group_size=args.n_samples_per_eval_prompt,
                ),
                f"eval/{key}-",
            )

    logger.info(f"eval {rollout_id}: {log_dict}")

    step = compute_rollout_step(args, rollout_id)
    log_dict["eval/step"] = step
    logging_utils.log(args, log_dict, step_key="eval/step")

    return log_dict


def _log_rollout_data(rollout_id, args, samples, rollout_extra_metrics, rollout_time):
    if args.custom_rollout_log_function_path is not None:
        custom_log_func = load_function(args.custom_rollout_log_function_path)
        if custom_log_func(rollout_id, args, samples, rollout_extra_metrics, rollout_time):
            return

    if args.load_debug_rollout_data:
        return

    log_dict = {**(rollout_extra_metrics or {})}
    log_dict |= dict_add_prefix(compute_metrics_from_samples(args, samples), "rollout/")
    log_dict |= dict_add_prefix(compute_perf_metrics_from_samples(args, samples, rollout_time), "perf/")
    logger.info(f"perf {rollout_id}: {log_dict}")
    step = compute_rollout_step(args, rollout_id)
    log_dict["rollout/step"] = step
    logging_utils.log(args, log_dict, step_key="rollout/step")


def compute_metrics_from_samples(args, samples):
    response_lengths = [sample.effective_response_length for sample in samples]
    rewards = [sample.get_reward_value(args) for sample in samples]

    log_dict = {}
    log_dict |= dict_add_prefix(compute_statistics(response_lengths), "response_len/")
    if rewards:
        log_dict["reward"] = float(np.mean(rewards))
        log_dict["reward_max"] = float(np.max(rewards))

        global _ROLLOUT_BEST_REWARD_SO_FAR
        _ROLLOUT_BEST_REWARD_SO_FAR = max(_ROLLOUT_BEST_REWARD_SO_FAR, log_dict["reward_max"])
        log_dict["reward_best_so_far"] = _ROLLOUT_BEST_REWARD_SO_FAR

    log_dict |= _compute_zero_std_metrics(args, samples)
    log_dict |= _compute_reward_cat_metrics(args, samples)
    log_dict["repetition_frac"] = np.mean([int(has_repetition(s.response)) for s in samples]).item()
    log_dict["truncated_ratio"] = np.mean([int(s.status == Sample.Status.TRUNCATED) for s in samples]).item()
    log_dict["tt_response_cap_truncated_ratio"] = np.mean(
        [int((s.metadata or {}).get("tt_response_cap_truncated") is True) for s in samples]
    ).item()
    return log_dict


def compute_perf_metrics_from_samples(args, samples, rollout_time):
    non_generation_time = [sample.non_generation_time for sample in samples]

    log_dict = {}
    log_dict["rollout_time"] = rollout_time
    if max(non_generation_time) > 0:
        log_dict |= dict_add_prefix(compute_statistics(non_generation_time), "non_generation_time/")

    def token_perf(response_lengths, non_generation_time, key=""):
        max_response_length = max(response_lengths)
        if args.rollout_num_gpus:
            log_dict[f"{key}tokens_per_gpu_per_sec"] = sum(response_lengths) / rollout_time / args.rollout_num_gpus
        log_dict[f"longest_{key}sample_tokens_per_sec"] = max_response_length / rollout_time

        if max(non_generation_time) == 0:
            return

        non_generation_time = [
            t for t, length in zip(non_generation_time, response_lengths, strict=True) if length == max_response_length
        ]
        mean_non_generation_time = sum(non_generation_time) / len(non_generation_time)

        log_dict[f"longest_{key}sample_non_generation_time"] = mean_non_generation_time
        log_dict[f"longest_{key}sample_tokens_per_sec_without_non_generation"] = max_response_length / (
            rollout_time - mean_non_generation_time
        )

    token_perf([sample.response_length for sample in samples], non_generation_time, key="")
    token_perf([sample.effective_response_length for sample in samples], non_generation_time, key="effective_")

    return log_dict


def _compute_zero_std_metrics(args, all_samples: list[Sample]):
    # only compute in GRPO-like algorithms where one prompt has multiple responses
    if args.advantage_estimator == "ppo":
        return {}

    def _is_zero_std(samples: list[Sample]):
        rewards = [sample.get_reward_value(args) for sample in samples]
        return len(rewards) == 0 or all(rewards[0] == r for r in rewards)

    all_sample_groups = group_by(all_samples, lambda s: s.group_index)
    interesting_sample_groups = [g for g in all_sample_groups.values() if _is_zero_std(g)]

    interesting_rewards = [str(round(g[0].get_reward_value(args), 1)) for g in interesting_sample_groups]

    return {f"zero_std/count_{reward}": len(items) for reward, items in group_by(interesting_rewards).items()}


def _compute_reward_cat_metrics(args, all_samples: list[Sample]):
    reward_cat_key = args.log_reward_category
    if reward_cat_key is None:
        return {}

    samples_of_reward_cat = group_by(all_samples, lambda s: s.reward[reward_cat_key])

    return {f"error_cat/{reward_cat}": len(s) / len(all_samples) for reward_cat, s in samples_of_reward_cat.items()}
