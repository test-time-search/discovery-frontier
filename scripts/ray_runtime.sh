#!/bin/bash
# Runtime-only helpers for repository-owned Qwen Ray heads. Sourcing is inert.

snapshot_tt_ray_resources() {
  [ -n "${TT_RAY_DIAGNOSTICS_DIR:-}" ] || return 0
  if ! timeout 10s python3 "$REPO_ROOT/slime/utils/host_resources.py" \
    --output-dir "$TT_RAY_DIAGNOSTICS_DIR" --stage "$1"; then
    echo "[ray-resources] WARNING: snapshot unavailable at $1" >&2
  fi
}

configure_tt_ray_runtime() {
  # Only the directory subsequently created by this launch may be archived.
  RAY_TMP_DIR=""
  # These native RPC/gRPC pools are separate from BLAS/OpenMP and Ray's
  # logical CPU resources. Export before starting the head so workers inherit.
  export RAY_num_server_call_thread="${RAY_num_server_call_thread:-2}"
  export RAY_gcs_server_rpc_server_thread_num="${RAY_gcs_server_rpc_server_thread_num:-4}"
  export RAY_gcs_server_rpc_client_thread_num="${RAY_gcs_server_rpc_client_thread_num:-4}"
  export RAY_object_manager_rpc_threads_num="${RAY_object_manager_rpc_threads_num:-2}"
  export RAY_num_grpc_internal_threads="${RAY_num_grpc_internal_threads:-2}"
  export RAY_worker_num_grpc_internal_threads="${RAY_worker_num_grpc_internal_threads:-2}"
  # Inspect this job's installed Ray, without starting a cluster or importing
  # Torch. Unsupported binaries are reported explicitly, not silently assumed.
  if ! timeout 25s python3 "$REPO_ROOT/slime/utils/ray_thread_limits.py" --check; then
    echo "[ray-thread-controls] WARNING: installed-build check unavailable" >&2
  fi

  TT_RAY_DIAGNOSTICS_DIR=""
  if mkdir -p "$CKPT_DIR/diagnostics" && \
    TT_RAY_DIAGNOSTICS_DIR="$(mktemp -d "$CKPT_DIR/diagnostics/ray.${SLURM_JOB_ID:-local}.XXXXXX")"; then
    export TT_RAY_DIAGNOSTICS_DIR
    echo "[ray-resources] diagnostics=$TT_RAY_DIAGNOSTICS_DIR"
  else
    # Diagnostics must never replace the original launch/training outcome.
    export TT_RAY_DIAGNOSTICS_DIR=""
    echo "[ray-resources] WARNING: cannot create diagnostics directory" >&2
  fi
  snapshot_tt_ray_resources before_ray_start
}

archive_tt_ray_logs() {
  [ -n "${TT_RAY_DIAGNOSTICS_DIR:-}" ] || return 0
  [ -n "${RAY_TMP_DIR:-}" ] || return 0
  local ray_root session_dir
  ray_root="$(readlink -f "$RAY_TMP_DIR" 2>/dev/null)" || return 0
  session_dir="$(readlink -f "$RAY_TMP_DIR/session_latest" 2>/dev/null)" || return 0
  # Never follow another job's session or archive a broad /tmp tree.
  case "$session_dir" in "$ray_root"/*) ;; *) return 0 ;; esac
  [ -d "$session_dir/logs" ] || return 0
  if mkdir -p "$TT_RAY_DIAGNOSTICS_DIR/ray-logs" && \
    timeout 20s cp -a -- "$session_dir/logs/." "$TT_RAY_DIAGNOSTICS_DIR/ray-logs/"; then
    echo "[ray-resources] ray_logs=$TT_RAY_DIAGNOSTICS_DIR/ray-logs"
  else
    echo "[ray-resources] WARNING: Ray log archive incomplete" >&2
  fi
}

finish_tt_ray_runtime() {
  local status=$?
  trap - EXIT
  snapshot_tt_ray_resources "exit_$status" || true
  archive_tt_ray_logs || true
  release_gpu_phased_ray_port_lease || true
  exit "$status"
}
