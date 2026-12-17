"""Fixed active deadlines for the fresh-only phased GPU verifier path."""

GPU_PHASED_GENERATION_REQUEST_TIMEOUT_SECONDS = 3600.0
GPU_PHASED_GENERATION_SAMPLE_TIMEOUT_SECONDS = 7200.0
GPU_PHASED_GENERATION_ABORT_TIMEOUT_SECONDS = 30.0
GPU_PHASED_ROLLOUT_RELEASE_TIMEOUT_SECONDS = 180.0
GPU_PHASED_ENGINE_RESUME_TIMEOUT_SECONDS = 900.0
GPU_PHASED_MANAGER_RESUME_TIMEOUT_SECONDS = 915.0
GPU_PHASED_DRIVER_RESUME_TIMEOUT_SECONDS = 930.0
GPU_PHASED_ENGINE_WEIGHT_SYNC_TIMEOUT_SECONDS = 900.0
GPU_PHASED_DRIVER_WEIGHT_SYNC_TIMEOUT_SECONDS = 3600.0
GPU_PHASED_ENGINE_PREPARE_TIMEOUT_SECONDS = 30.0
GPU_PHASED_ENGINE_ACTIVATE_TIMEOUT_SECONDS = 900.0
GPU_PHASED_MANAGER_ACTIVATE_TIMEOUT_SECONDS = 945.0
GPU_PHASED_DRIVER_PREPARE_TIMEOUT_SECONDS = 120.0
GPU_PHASED_DRIVER_ACTIVATE_TIMEOUT_SECONDS = 990.0
GPU_PHASED_DRIVER_INITIAL_OFFLOAD_TIMEOUT_SECONDS = 195.0
GPU_PHASED_ENGINE_CLEANUP_TIMEOUT_SECONDS = 30.0
GPU_PHASED_CANCELLATION_POLL_SECONDS = 0.25
# A cancellation barrier is queued behind the non-cancelable ordered commit.
# Both phased smoke and full rollouts perform sequential CPU/disk commit work.
# The short lifecycle cleanup timeout is therefore not a valid upper bound;
# reuse the largest bounded per-sample window so an activated commit can drain
# before terminal driver fail-stop invalidates the run.
GPU_PHASED_DRIVER_BARRIER_TIMEOUT_SECONDS = (
    GPU_PHASED_GENERATION_SAMPLE_TIMEOUT_SECONDS
)
GPU_PHASED_DRIVER_DISPOSE_TIMEOUT_SECONDS = 75.0
GPU_PHASED_DRIVER_TRACKING_CLOSE_TIMEOUT_SECONDS = 75.0


def gpu_phased_timeout_contract() -> dict[str, int]:
    return {
        "generation_request": int(GPU_PHASED_GENERATION_REQUEST_TIMEOUT_SECONDS),
        "generation_sample": int(GPU_PHASED_GENERATION_SAMPLE_TIMEOUT_SECONDS),
        "generation_abort": int(GPU_PHASED_GENERATION_ABORT_TIMEOUT_SECONDS),
        "rollout_release": int(GPU_PHASED_ROLLOUT_RELEASE_TIMEOUT_SECONDS),
        "engine_resume": int(GPU_PHASED_ENGINE_RESUME_TIMEOUT_SECONDS),
        "manager_resume": int(GPU_PHASED_MANAGER_RESUME_TIMEOUT_SECONDS),
        "driver_resume": int(GPU_PHASED_DRIVER_RESUME_TIMEOUT_SECONDS),
        "engine_weight_sync": int(
            GPU_PHASED_ENGINE_WEIGHT_SYNC_TIMEOUT_SECONDS
        ),
        "driver_weight_sync": int(
            GPU_PHASED_DRIVER_WEIGHT_SYNC_TIMEOUT_SECONDS
        ),
        "engine_prepare": int(GPU_PHASED_ENGINE_PREPARE_TIMEOUT_SECONDS),
        "engine_activate": int(GPU_PHASED_ENGINE_ACTIVATE_TIMEOUT_SECONDS),
        "manager_activate": int(GPU_PHASED_MANAGER_ACTIVATE_TIMEOUT_SECONDS),
        "driver_prepare": int(GPU_PHASED_DRIVER_PREPARE_TIMEOUT_SECONDS),
        "driver_activate": int(GPU_PHASED_DRIVER_ACTIVATE_TIMEOUT_SECONDS),
        "driver_initial_offload": int(
            GPU_PHASED_DRIVER_INITIAL_OFFLOAD_TIMEOUT_SECONDS
        ),
        "engine_cleanup": int(GPU_PHASED_ENGINE_CLEANUP_TIMEOUT_SECONDS),
        "driver_cancellation_barrier": int(
            GPU_PHASED_DRIVER_BARRIER_TIMEOUT_SECONDS
        ),
        "driver_dispose": int(GPU_PHASED_DRIVER_DISPOSE_TIMEOUT_SECONDS),
        "driver_tracking_close": int(
            GPU_PHASED_DRIVER_TRACKING_CLOSE_TIMEOUT_SECONDS
        ),
    }
