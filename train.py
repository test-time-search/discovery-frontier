# Modified from the version distributed with ThetaEvolve for Discovery Frontier.
import logging
import json
import os
import time
from pathlib import Path

import ray

from slime.ray.placement_group import create_placement_groups, create_rollout_manager, create_training_models
from slime.utils.arguments import parse_args
from slime.utils.cleanup_utils import run_cleanup_step
from slime.utils.logging_utils import configure_logger, finish_tracking, init_tracking
from slime.utils.misc import should_run_periodic_action
from slime.utils.gpu_phased_contract import (
    GPU_PHASED_CANCELLATION_POLL_SECONDS,
    GPU_PHASED_DRIVER_ACTIVATE_TIMEOUT_SECONDS,
    GPU_PHASED_DRIVER_BARRIER_TIMEOUT_SECONDS,
    GPU_PHASED_DRIVER_DISPOSE_TIMEOUT_SECONDS,
    GPU_PHASED_DRIVER_INITIAL_OFFLOAD_TIMEOUT_SECONDS,
    GPU_PHASED_DRIVER_PREPARE_TIMEOUT_SECONDS,
    GPU_PHASED_DRIVER_RESUME_TIMEOUT_SECONDS,
    GPU_PHASED_DRIVER_TRACKING_CLOSE_TIMEOUT_SECONDS,
    GPU_PHASED_DRIVER_WEIGHT_SYNC_TIMEOUT_SECONDS,
    GPU_PHASED_ENGINE_CLEANUP_TIMEOUT_SECONDS,
)

logger = logging.getLogger(__name__)


def _record_tt_checkpoint_pause(args, rollout_id, manifest_path):
    path = Path(args.save) / "resume" / "invocations" / args.tt_launch_run_id / "paused.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump({
            "rollout_id": rollout_id,
            "manifest_path": str(manifest_path),
            "total_rollouts": args.num_rollout,
            "reason": "checkpoint_validation_stop",
        }, stream, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    args.tt_checkpoint_paused = True
    logger.info("TT_CHECKPOINT_STOP status=paused completed_rollouts=%s manifest=%s", rollout_id + 1, manifest_path)


def _validate_gpu_phased_driver_cleanup_plan(plan):
    if not isinstance(plan, dict) or plan.get("schema") != "gpu_phased_driver_cleanup_plan_v1":
        raise RuntimeError("invalid phased GPU driver cleanup plan")
    driver_boot_id = Path("/proc/sys/kernel/random/boot_id").read_text(
        encoding="utf-8"
    ).strip()
    if plan.get("host_boot_id") != driver_boot_id:
        raise RuntimeError(
            "phased GPU rollout manager is not colocated with its driver cleanup owner"
        )
    engines = plan.get("engines")
    auxiliary = plan.get("auxiliary_process_identity_closure")
    if not isinstance(engines, (tuple, list)):
        raise RuntimeError("phased GPU driver cleanup plan engines are malformed")
    if not isinstance(auxiliary, (tuple, list)):
        raise RuntimeError(
            "phased GPU driver cleanup plan auxiliary closure is malformed"
        )
    if not engines and not auxiliary:
        raise RuntimeError("phased GPU driver cleanup plan has no live ownership")
    for identity in auxiliary:
        if (
            not isinstance(identity, (tuple, list))
            or len(identity) != 2
            or not all(isinstance(value, int) and value > 0 for value in identity)
        ):
            raise RuntimeError(
                "phased GPU driver cleanup plan has a malformed auxiliary identity"
            )
    for item in engines:
        if not isinstance(item, dict) or item.get("engine") is None:
            raise RuntimeError("phased GPU driver cleanup plan has a malformed engine")
        closure = item.get("process_identity_closure")
        if not isinstance(closure, (tuple, list)) or not closure:
            raise RuntimeError(
                "phased GPU driver cleanup plan has no process closure"
            )
        for identity in closure:
            if (
                not isinstance(identity, (tuple, list))
                or len(identity) != 2
                or not all(isinstance(value, int) and value > 0 for value in identity)
            ):
                raise RuntimeError(
                    "phased GPU driver cleanup plan has a malformed process identity"
                )
    return plan


def _execute_gpu_phased_driver_cleanup_plan(plan) -> None:
    """Fail-stop rollout engines even when their manager is unresponsive."""

    from openevolve_adapted.examples.gpu_mode.local_worker_supervisor import (
        cleanup_external_process_closure,
    )

    plan = _validate_gpu_phased_driver_cleanup_plan(plan)
    failures = []
    engine_identities = sorted(
        {
            tuple(identity)
            for item in plan["engines"]
            for identity in item["process_identity_closure"]
        }
    )
    if engine_identities:
        try:
            remaining = cleanup_external_process_closure(
                engine_identities,
                deadline_monotonic=(
                    time.monotonic()
                    + GPU_PHASED_ENGINE_CLEANUP_TIMEOUT_SECONDS
                ),
            )
            if remaining:
                failures.append(
                    f"engine processes remaining={remaining}"
                )
        except Exception as exc:
            failures.append(
                "engine process cleanup failed: "
                f"{type(exc).__name__}: {exc}"
            )

    # Actor termination must never be skipped because one external process or
    # another actor resisted cleanup.
    for item in plan["engines"]:
        try:
            ray.kill(item["engine"], no_restart=True)
        except Exception as exc:
            failures.append(
                f"engine {item.get('index')} actor kill failed: "
                f"{type(exc).__name__}: {exc}"
            )

    # The router is CPU-only and must not consume the bounded GPU cleanup
    # window.  Give its independently owned closure a separate budget after
    # every rollout engine has been handled.
    auxiliary_identities = [
        tuple(identity)
        for identity in plan["auxiliary_process_identity_closure"]
    ]
    if auxiliary_identities:
        try:
            auxiliary_remaining = cleanup_external_process_closure(
                auxiliary_identities,
                deadline_monotonic=(
                    time.monotonic()
                    + GPU_PHASED_ENGINE_CLEANUP_TIMEOUT_SECONDS
                ),
            )
            if auxiliary_remaining:
                failures.append(
                    f"auxiliary processes remaining={auxiliary_remaining}"
                )
        except Exception as exc:
            failures.append(
                "auxiliary process cleanup failed: "
                f"{type(exc).__name__}: {exc}"
            )
    if failures:
        raise RuntimeError(
            "driver failed to prove phased rollout-engine cleanup: "
            + "; ".join(failures)
        )


def _fail_stop_gpu_phased_rollout_manager(manager, plan=None) -> None:
    """Use any published process plan, then terminate the manager actor.

    Before activation the guarded SGLang processes are GPU-cold.  If plan
    publication itself fails, killing the manager still closes its owned actor
    tree and the guardians' parent-death sentinels without requiring a plan.
    """

    failures = []
    if plan is not None:
        try:
            _execute_gpu_phased_driver_cleanup_plan(plan)
        except Exception as exc:
            failures.append(("engine cleanup", exc))
    try:
        ray.kill(manager, no_restart=True)
    except Exception as exc:
        failures.append(("manager kill", exc))
    if failures:
        raise RuntimeError(
            "phased driver fail-stop was incomplete: "
            + "; ".join(
                f"{label}: {type(exc).__name__}: {exc}"
                for label, exc in failures
            )
        ) from failures[0][1]


def train(args, *, initial_weight_probe=None):
    configure_logger()
    # Explicit diagnostic callback, not a launch option. Both observations use
    # the same guarded engines and the normal initial Bridge synchronization.
    # A probe run exits before generation/optimization and retains normal cleanup.
    if initial_weight_probe is not None and (
        not callable(initial_weight_probe)
        or not getattr(args, "tt_gpu_phased_verifier", False)
        or getattr(args, "debug_rollout_only", False)
        or getattr(args, "debug_train_only", False)
        or getattr(args, "tt_resume_checkpoint", None)
        or getattr(args, "start_rollout_id", None) not in (None, 0)
    ):
        raise ValueError("Initial-weight probe requires fresh phased production initialization")
    actor_model = None
    critic_model = None
    rollout_manager = None
    gpu_phased_driver_cleanup_plan = None
    rollout_manager_fail_stopped = False
    rollout_manager_requires_fail_stop = False
    actor_model_fail_stopped = False
    train_failed = False
    cleanup_interrupt = None

    def await_gpu_phased_resume(method, *, label: str):
        """Bound one manager resume RPC and execute the pre-held fail-stop."""

        nonlocal rollout_manager_fail_stopped
        resume_ref = method.remote()
        try:
            return ray.get(
                resume_ref,
                timeout=GPU_PHASED_DRIVER_RESUME_TIMEOUT_SECONDS,
            )
        except BaseException:
            try:
                ray.cancel(resume_ref, force=False, recursive=True)
            except Exception:
                logger.exception("Failed to cancel phased %s resume", label)
            try:
                _fail_stop_gpu_phased_rollout_manager(
                    rollout_manager,
                    gpu_phased_driver_cleanup_plan,
                )
                rollout_manager_fail_stopped = True
            except Exception:
                logger.exception(
                    "Failed to complete driver fail-stop after phased %s resume",
                    label,
                )
            raise

    def await_gpu_phased_weight_sync(model, *, label: str):
        """Bound the full training-to-SGLang sync and fail-stop both sides."""

        nonlocal actor_model_fail_stopped, rollout_manager_fail_stopped
        refs = []
        try:
            refs = list(model.async_update_weights())
            if not refs:
                raise RuntimeError(
                    "phased weight sync submitted zero training actors"
                )
            pending = list(refs)
            deadline = (
                time.monotonic()
                + GPU_PHASED_DRIVER_WEIGHT_SYNC_TIMEOUT_SECONDS
            )
            while pending:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"phased {label} weight sync timed out"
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
        except BaseException:
            for ref in refs:
                try:
                    ray.cancel(ref, force=False, recursive=True)
                except Exception:
                    logger.exception(
                        "Failed to cancel phased %s weight-sync ref",
                        label,
                    )
            try:
                model.fail_stop()
            except Exception:
                logger.exception(
                    "Failed to terminate training actors after phased %s weight-sync failure",
                    label,
                )
            actor_model_fail_stopped = True
            try:
                _fail_stop_gpu_phased_rollout_manager(
                    rollout_manager,
                    gpu_phased_driver_cleanup_plan,
                )
                rollout_manager_fail_stopped = True
            except Exception:
                logger.exception(
                    "Failed to complete rollout fail-stop after phased %s weight-sync failure",
                    label,
                )
            raise

    def await_gpu_phased_tracking_close(model, *, label: str):
        """Bound remote tracking cleanup after rollout resources are gone."""

        refs = []
        try:
            refs = list(model.async_close_tracking())
            if not refs:
                raise RuntimeError(
                    f"phased {label} tracking close submitted zero actors"
                )
            pending = list(refs)
            deadline = (
                time.monotonic()
                + GPU_PHASED_DRIVER_TRACKING_CLOSE_TIMEOUT_SECONDS
            )
            while pending:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"phased {label} tracking close timed out"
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
        except BaseException:
            for ref in refs:
                try:
                    ray.cancel(ref, force=False, recursive=True)
                except Exception:
                    logger.exception(
                        "Failed to cancel phased %s tracking-close ref",
                        label,
                    )
            try:
                model.fail_stop()
            except Exception:
                logger.exception(
                    "Failed to terminate %s actors after phased tracking-close failure",
                    label,
                )
            raise

    try:
        # allocate the GPUs
        pgs = create_placement_groups(args)
        init_tracking(args)

        # create the rollout manager, with sglang engines inside.
        # need to initialize rollout manager first to calculate num_rollout
        rollout_manager, num_rollout_per_epoch = create_rollout_manager(
            args,
            pgs["rollout"],
            node_id=pgs.get("node_id"),
            skip_initial_offload=args.debug_rollout_only,
        )
        if args.debug_rollout_only:
            # Without the initial offload RPC, wait for the engines to load
            # native weights before starting the checksum deadline.
            startup_begin = time.monotonic()
            logger.info("TT_ROLLOUT_ONLY_READY_WAIT begin")
            ray.get(rollout_manager.get_rollout_engines_and_lock.remote())
            logger.info(
                "TT_ROLLOUT_ONLY_READY_WAIT end elapsed=%.2fs",
                time.monotonic() - startup_begin,
            )
        if getattr(args, "tt_gpu_phased_verifier", False):
            prepare_plan_ref = (
                rollout_manager.get_gpu_phased_driver_cleanup_plan.remote()
            )
            try:
                gpu_phased_driver_cleanup_plan = (
                    _validate_gpu_phased_driver_cleanup_plan(
                        ray.get(
                            prepare_plan_ref,
                            timeout=GPU_PHASED_DRIVER_PREPARE_TIMEOUT_SECONDS,
                        )
                    )
                )
            except BaseException:
                try:
                    ray.cancel(
                        prepare_plan_ref,
                        force=False,
                        recursive=True,
                    )
                except Exception:
                    logger.exception(
                        "Failed to cancel phased cleanup-plan publication"
                    )
                try:
                    _fail_stop_gpu_phased_rollout_manager(rollout_manager)
                    rollout_manager_fail_stopped = True
                except Exception:
                    logger.exception(
                        "Failed to terminate phased rollout manager after cleanup-plan publication failure"
                    )
                raise
            activate_ref = (
                rollout_manager.activate_gpu_phased_rollout_engines.remote()
            )
            try:
                activated_plan = ray.get(
                    activate_ref,
                    timeout=GPU_PHASED_DRIVER_ACTIVATE_TIMEOUT_SECONDS,
                )
                gpu_phased_driver_cleanup_plan = (
                    _validate_gpu_phased_driver_cleanup_plan(activated_plan)
                )
            except BaseException:
                try:
                    ray.cancel(
                        activate_ref,
                        force=False,
                        recursive=True,
                    )
                except Exception:
                    logger.exception(
                        "Failed to cancel phased rollout activation"
                    )
                try:
                    _fail_stop_gpu_phased_rollout_manager(
                        rollout_manager,
                        gpu_phased_driver_cleanup_plan,
                    )
                    rollout_manager_fail_stopped = True
                except Exception:
                    logger.exception(
                        "Failed to complete driver fail-stop after phased rollout activation failure"
                    )
                raise
            if initial_weight_probe is not None:
                initial_weight_probe(args, rollout_manager, stage="native_hf")
            if not args.debug_rollout_only:
                initial_offload_ref = (
                    rollout_manager.offload_gpu_phased_initial.remote()
                )
                try:
                    ray.get(
                        initial_offload_ref,
                        timeout=GPU_PHASED_DRIVER_INITIAL_OFFLOAD_TIMEOUT_SECONDS,
                    )
                except BaseException:
                    try:
                        ray.cancel(
                            initial_offload_ref,
                            force=False,
                            recursive=True,
                        )
                    except Exception:
                        logger.exception(
                            "Failed to cancel phased initial rollout offload"
                        )
                    try:
                        _fail_stop_gpu_phased_rollout_manager(
                            rollout_manager,
                            gpu_phased_driver_cleanup_plan,
                        )
                        rollout_manager_fail_stopped = True
                    except Exception:
                        logger.exception(
                            "Failed to complete driver fail-stop after phased initial offload failure"
                        )
                    raise

        # create the actor and critic models
        if os.environ.get("TT_RAY_DIAGNOSTICS_DIR"):
            from slime.utils.host_resources import record_host_resources

            record_host_resources("before_training_actors")
        actor_model, critic_model = create_training_models(args, pgs, rollout_manager)

        if args.offload_rollout and not args.debug_rollout_only:
            if getattr(args, "tt_gpu_phased_verifier", False):
                await_gpu_phased_resume(
                    rollout_manager.onload_weights,
                    label="initial weights",
                )
            else:
                ray.get(rollout_manager.onload_weights.remote())

        # always update weight first so that sglang has the loaded weights from training.
        if getattr(args, "tt_gpu_phased_verifier", False):
            if not args.debug_rollout_only:
                await_gpu_phased_weight_sync(actor_model, label="initial")
        else:
            actor_model.update_weights()

        from slime.utils.training_acceptance import enabled as training_acceptance_enabled

        # Fixed-batch replay has no serving engines or weight transfer. Keep
        # optimizer acceptance enabled, but do not require receiver evidence.
        receiver_acceptance = training_acceptance_enabled(args) and not args.debug_train_only
        receiver_before = None
        if receiver_acceptance:
            from slime.utils.training_acceptance import receiver_checksum_proof

            checksum_start = time.monotonic()
            responses = ray.get(rollout_manager.check_weights.remote(action="checksum"), timeout=180)
            receiver_before = receiver_checksum_proof(
                args, responses, stage="initial_sync", elapsed=time.monotonic() - checksum_start,
            )

        if args.check_weight_update_equal:
            ray.get(rollout_manager.check_weights.remote(action="compare"))

        if args.offload_rollout and not args.debug_rollout_only:
            if getattr(args, "tt_gpu_phased_verifier", False):
                await_gpu_phased_resume(
                    rollout_manager.onload_kv,
                    label="initial KV",
                )
            else:
                ray.get(rollout_manager.onload_kv.remote())

        if initial_weight_probe is not None:
            if args.start_rollout_id != 0:
                raise RuntimeError("Initial-weight probe unexpectedly loaded a training checkpoint")
            initial_weight_probe(args, rollout_manager, stage="bridge_initial_sync")
            logger.info("TT_INITIAL_WEIGHT_PROBE_COMPLETE training_executed=False")
            return

        # special case for eval-only
        if args.num_rollout == 0 and args.eval_interval is not None:
            ray.get(rollout_manager.eval.remote(rollout_id=0))

        def offload_train():
            if args.offload_train:
                if args.use_critic:
                    critic_model.offload()
                    if rollout_id >= args.num_critic_only_steps:
                        actor_model.offload()
                else:
                    actor_model.offload()
            else:
                actor_model.clear_memory()

        def save(rollout_id):
            checkpoint_enabled = getattr(args, "tt_checkpoint_enabled", False)
            if not args.debug_rollout_only and ((not args.use_critic) or (rollout_id >= args.num_critic_only_steps)):
                actor_model.save_model(
                    rollout_id,
                    force_sync=checkpoint_enabled or rollout_id == args.num_rollout - 1,
                )
            if args.use_critic:
                critic_model.save_model(
                    rollout_id,
                    force_sync=checkpoint_enabled or rollout_id == args.num_rollout - 1,
                )
            search_paths = None
            if args.rollout_global_dataset or getattr(args, "evolving_gym", False):
                search_paths = ray.get(rollout_manager.save.remote(rollout_id))
            if checkpoint_enabled:
                from slime.utils.tt_checkpoint import publish_checkpoint

                if not isinstance(search_paths, dict):
                    raise RuntimeError("TT datasource save did not return checkpoint search paths")
                if search_paths.get("checkpoint_status") == "unavailable":
                    if search_paths.get("rollout_id") != rollout_id:
                        raise RuntimeError("TT unavailable checkpoint report has the wrong rollout identity")
                    logger.error(
                        "TT_CHECKPOINT_UNAVAILABLE rollout_id=%s reason=%s",
                        rollout_id, search_paths.get("reason"),
                    )
                    return None
                return publish_checkpoint(args, rollout_id, search_paths)
            return None

        # train loop.
        # note that for async training, one can change the position of the sync operation(ray.get).
        for rollout_id in range(args.start_rollout_id, args.num_rollout):
            if args.eval_interval is not None and rollout_id == 0 and not args.skip_eval_before_train:
                ray.get(rollout_manager.eval.remote(rollout_id))

            generate_ref = rollout_manager.generate.remote(rollout_id)
            try:
                rollout_data_ref = ray.get(generate_ref)
            except BaseException:
                # A regular Ray actor task is cooperatively cancelled: the
                # driver must retain the ObjectRef and set the cancellation
                # flag so the phased manager can abort before its first
                # buffer/DB/evidence mutation.  force=True is invalid for
                # actor tasks.
                if getattr(args, "tt_gpu_phased_verifier", False):
                    try:
                        # Only set the regular RolloutManager actor task's
                        # cooperative cancellation flag.  Its verifier
                        # start/wait child refs are pool-owned and must remain
                        # live until the manager closes every verifier actor;
                        # recursively cancelling them would invert that
                        # close-before-cancel ordering.
                        ray.cancel(generate_ref, force=False, recursive=False)
                    except Exception:
                        logger.exception(
                            "Failed to request cooperative cancellation for phased generation"
                        )
                    try:
                        barrier_ref = (
                            rollout_manager.phased_cancellation_barrier.remote()
                        )
                        barrier_status = ray.get(
                            barrier_ref,
                            timeout=GPU_PHASED_DRIVER_BARRIER_TIMEOUT_SECONDS,
                        )
                        if isinstance(barrier_status, dict) and barrier_status.get(
                            "driver_cleanup_plan"
                        ) is not None:
                            gpu_phased_driver_cleanup_plan = (
                                _validate_gpu_phased_driver_cleanup_plan(
                                    barrier_status["driver_cleanup_plan"]
                                )
                            )
                        if (
                            not isinstance(barrier_status, dict)
                            or not barrier_status.get("cleanup_proven", False)
                            or barrier_status.get(
                                "live_captured_rollout_engines"
                            )
                            != 0
                        ):
                            raise RuntimeError(
                                "phased cancellation barrier did not prove "
                                f"rollout-engine cleanup: {barrier_status!r}"
                            )
                    except Exception:
                        logger.exception(
                            "Phased generation did not cross its cancellation barrier; "
                            "running the independent driver fail-stop"
                        )
                        try:
                            _fail_stop_gpu_phased_rollout_manager(
                                rollout_manager,
                                gpu_phased_driver_cleanup_plan,
                            )
                            rollout_manager_fail_stopped = True
                        except Exception:
                            logger.exception(
                                "Failed to complete independent phased driver fail-stop"
                            )
                else:
                    # A failed non-phased generate RPC can leave asyncio tasks
                    # detached from the manager's ordinary registries.  A
                    # successful dispose() is therefore necessary cleanup but
                    # not sufficient closure proof; terminate the actor after
                    # disposal so no detached task can keep running or writing.
                    rollout_manager_requires_fail_stop = True
                raise

            if args.debug_rollout_only:
                manifest_path = None
                if getattr(args, "tt_checkpoint_enabled", False) and should_run_periodic_action(
                    rollout_id, args.save_interval, num_rollout_per_epoch, args.num_rollout,
                ):
                    manifest_path = save(rollout_id)
                logger.info(
                    "TT_ROLLOUT_ONLY_COMPLETE rollout_id=%s completed_at_unix_s=%.6f "
                    "training_executed=False checkpoint_written=%s",
                    rollout_id, time.time(), manifest_path is not None,
                )
                if getattr(args, "tt_checkpoint_stop_after", None) == rollout_id + 1:
                    if manifest_path is None:
                        raise RuntimeError("TT validation stop reached without a committed checkpoint")
                    _record_tt_checkpoint_pause(args, rollout_id, manifest_path)
                    break
                # Phased verification released the native HF serving allocations.
                # Restore their CPU backup only when another rollout needs them;
                # no training model or training-to-serving synchronization occurs.
                if getattr(args, "tt_gpu_phased_verifier", False) and rollout_id + 1 < args.num_rollout:
                    await_gpu_phased_resume(rollout_manager.onload_weights, label="TTS weights")
                    await_gpu_phased_resume(rollout_manager.onload_kv, label="TTS KV")
                continue

            # The phased GPU verifier releases the rollout model inside
            # RolloutManager.generate(), before verifier work starts.  Do not
            # issue the legacy second release after generate() returns.
            if args.offload_rollout and not getattr(args, "tt_gpu_phased_verifier", False):
                ray.get(rollout_manager.offload.remote())

            if args.use_critic:
                critic_train_handle = critic_model.async_train(rollout_id, rollout_data_ref)
                if rollout_id >= args.num_critic_only_steps:
                    ray.get(actor_model.async_train(rollout_id, rollout_data_ref))
                ray.get(critic_train_handle)
            else:
                ray.get(actor_model.async_train(rollout_id, rollout_data_ref))

            manifest_path = None
            if should_run_periodic_action(rollout_id, args.save_interval, num_rollout_per_epoch, args.num_rollout):
                manifest_path = save(rollout_id)

            offload_train()
            checkpoint_stop = getattr(args, "tt_checkpoint_stop_after", None) == rollout_id + 1
            if checkpoint_stop:
                if manifest_path is None:
                    raise RuntimeError("TT validation stop reached without a committed checkpoint")
                if not training_acceptance_enabled(args):
                    _record_tt_checkpoint_pause(args, rollout_id, manifest_path)
                    break
            phased_final_rollout = bool(
                getattr(args, "tt_gpu_phased_verifier", False)
                and rollout_id == args.num_rollout - 1
            )
            if not phased_final_rollout:
                if args.offload_rollout:
                    if getattr(args, "tt_gpu_phased_verifier", False):
                        await_gpu_phased_resume(
                            rollout_manager.onload_weights,
                            label="inter-rollout weights",
                        )
                    else:
                        ray.get(rollout_manager.onload_weights.remote())
                if getattr(args, "tt_gpu_phased_verifier", False):
                    await_gpu_phased_weight_sync(
                        actor_model,
                        label="inter-rollout",
                    )
                else:
                    actor_model.update_weights()
                if receiver_acceptance:
                    checksum_start = time.monotonic()
                    responses = ray.get(rollout_manager.check_weights.remote(action="checksum"), timeout=180)
                    receiver_before = receiver_checksum_proof(
                        args, responses, stage=f"after_rollout_{rollout_id}", previous=receiver_before,
                        elapsed=time.monotonic() - checksum_start,
                    )
                if args.offload_rollout:
                    if getattr(args, "tt_gpu_phased_verifier", False):
                        await_gpu_phased_resume(
                            rollout_manager.onload_kv,
                            label="inter-rollout KV",
                        )
                    else:
                        ray.get(rollout_manager.onload_kv.remote())

            if checkpoint_stop:
                _record_tt_checkpoint_pause(args, rollout_id, manifest_path)
                break

            if should_run_periodic_action(rollout_id, args.eval_interval, num_rollout_per_epoch):
                ray.get(rollout_manager.eval.remote(rollout_id))
    except BaseException:
        train_failed = True
        raise
    finally:
        cleanup_errors = []
        gpu_phased = getattr(args, "tt_gpu_phased_verifier", False)
        from slime.utils.bridge060_runtime import enabled as bridge060_enabled

        bounded_bridge_cleanup = bridge060_enabled(args)
        rollout_manager_disposed = rollout_manager_fail_stopped

        def cleanup_rollout_manager():
            nonlocal cleanup_interrupt
            nonlocal gpu_phased_driver_cleanup_plan
            nonlocal rollout_manager_disposed
            nonlocal rollout_manager_fail_stopped
            nonlocal rollout_manager_requires_fail_stop

            if rollout_manager is not None and not rollout_manager_fail_stopped:
                dispose_ref = None
                try:
                    dispose_ref = rollout_manager.dispose.remote()
                    ray.get(
                        dispose_ref,
                        timeout=GPU_PHASED_DRIVER_DISPOSE_TIMEOUT_SECONDS,
                    )
                    rollout_manager_disposed = True
                except BaseException as exc:
                    cleanup_errors.append(("rollout_manager.dispose", exc))
                    if not isinstance(exc, Exception):
                        cleanup_interrupt = exc
                    if gpu_phased:
                        try:
                            retained_plan = ray.get(
                                rollout_manager.get_gpu_phased_retained_cleanup_plan.remote(),
                                timeout=GPU_PHASED_ENGINE_CLEANUP_TIMEOUT_SECONDS,
                            )
                            if retained_plan is not None:
                                gpu_phased_driver_cleanup_plan = (
                                    _validate_gpu_phased_driver_cleanup_plan(
                                        retained_plan
                                    )
                                )
                        except Exception:
                            logger.exception(
                                "Failed to refresh retained phased cleanup identities after dispose"
                            )
                    else:
                        if dispose_ref is not None:
                            try:
                                ray.cancel(dispose_ref, force=True)
                            except Exception:
                                logger.exception(
                                    "Failed to cancel bounded non-phased RolloutManager disposal"
                                )
                        try:
                            ray.kill(rollout_manager, no_restart=True)
                            rollout_manager_fail_stopped = True
                        except Exception as kill_exc:
                            cleanup_errors.append(
                                ("driver.rollout_manager.fail_stop", kill_exc)
                            )
                if (
                    rollout_manager_disposed
                    and rollout_manager_requires_fail_stop
                    and not gpu_phased
                ):
                    try:
                        ray.kill(rollout_manager, no_restart=True)
                        rollout_manager_fail_stopped = True
                    except Exception as kill_exc:
                        cleanup_errors.append(
                            ("driver.rollout_manager.fail_stop", kill_exc)
                        )
            if (
                gpu_phased
                and rollout_manager is not None
                and not rollout_manager_disposed
            ):
                try:
                    _fail_stop_gpu_phased_rollout_manager(
                        rollout_manager,
                        gpu_phased_driver_cleanup_plan,
                    )
                    rollout_manager_fail_stopped = True
                except Exception as exc:
                    cleanup_errors.append(
                        ("driver.gpu_phased_rollout_manager.fail_stop", exc)
                    )

        # Phased GPU processes and failed non-phased generation actors must be
        # disposed or fail-stopped before any remote tracking callback can
        # delay cleanup.  A normal non-phased exit keeps the historical
        # tracking-before-manager order unchanged.
        if gpu_phased or rollout_manager_requires_fail_stop or bounded_bridge_cleanup:
            cleanup_rollout_manager()
        if actor_model is not None and not actor_model_fail_stopped:
            actor_close = (
                (
                    lambda: await_gpu_phased_tracking_close(
                        actor_model,
                        label="actor model",
                    )
                )
                if gpu_phased or bounded_bridge_cleanup
                else actor_model.close_tracking
            )
            run_cleanup_step(
                "actor_model.close_tracking",
                actor_close,
                cleanup_errors,
            )
        if critic_model is not None:
            critic_close = (
                (
                    lambda: await_gpu_phased_tracking_close(
                        critic_model,
                        label="critic model",
                    )
                )
                if gpu_phased or bounded_bridge_cleanup
                else critic_model.close_tracking
            )
            run_cleanup_step(
                "critic_model.close_tracking",
                critic_close,
                cleanup_errors,
            )
        if not gpu_phased and not rollout_manager_requires_fail_stop and not bounded_bridge_cleanup:
            cleanup_rollout_manager()
        run_cleanup_step("driver.finish_tracking", lambda: finish_tracking(args), cleanup_errors)

        if cleanup_errors:
            for label, exc in cleanup_errors:
                logger.error("Cleanup failed in %s: %s", label, exc, exc_info=exc)

        if cleanup_interrupt is not None and not train_failed:
            raise cleanup_interrupt
        if cleanup_errors and not train_failed:
            logger.error("training completed successfully but tracking cleanup failed")
            raise RuntimeError(
                "tracking cleanup failed after successful training: "
                + "; ".join(f"{label}: {type(exc).__name__}: {exc}" for label, exc in cleanup_errors)
            ) from cleanup_errors[0][1]
        if cleanup_errors and train_failed:
            logger.error("Tracking cleanup failed while preserving the original training error")


if __name__ == "__main__":
    args = parse_args()
    train(args)
