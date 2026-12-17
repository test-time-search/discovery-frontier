"""Ray resource and process lifecycle for phased local GPU verification.

This module intentionally does not alter the rollout or training loops.  It
provides a synchronous pool client that a colocated ``RolloutManager`` can own:

* a resource-derived set of persistent, GPU-cold Ray actors pinned to matching
  placement-group bundles;
* one active supervisor token per actor;
* manager-visible PID/start-time watchdog cleanup; and
* identity-preserving infra outcomes without discarding completed requests.

One ``dispatch`` accepts the full verifier batch.  It keeps at most one active
request per healthy actor and refills a slot as soon as the manager atomically
adopts the returned attempt directory and calls ``relinquish_runtime``.  Infra
retries explicitly discard the superseded source-owned directory first.

The actors do not import torch or initialize CUDA.  CUDA visibility comes only
from Ray's fractional-GPU assignment and is inherited by the supervised local
worker subprocess.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, NoReturn, Sequence

try:  # Keep pure contract/unit tests importable without the HPC Ray runtime.
    import ray
except ModuleNotFoundError:  # pragma: no cover - exercised in lightweight test envs
    ray = None  # type: ignore[assignment]

from openevolve_adapted.examples.gpu_mode.local_worker_supervisor import (
    SUPERVISOR_LEDGER_SCHEMA,
    process_identity_matches,
    read_proc_stat,
    request_external_cleanup,
)
from slime.utils.gpu_phased_contract import GPU_PHASED_CANCELLATION_POLL_SECONDS


logger = logging.getLogger(__name__)


# This identifies the stable per-actor ``describe()`` record shape.  Pool
# cardinality is an explicit manager/factory contract and is not encoded here.
GPU_PHASED_POOL_SCHEMA = "gpu_phased_verifier_pool_v1"
GPU_PHASED_REQUEST_SCHEMA = "gpu_phased_verifier_request_v1"
GPU_PHASED_OUTCOME_SCHEMA = "gpu_phased_verifier_outcome_v1"
GPU_PHASED_CANARY_SCHEMA = "gpu_phased_verifier_preflight_canary_v1"
DEFAULT_SLOT_COUNT = 4
DEFAULT_ACTOR_GPU_FRACTION = 0.4
DEFAULT_ACTOR_CPUS = 2.0
DEFAULT_WORKER_TIMEOUT_SECONDS = 540
DEFAULT_MANAGER_WATCHDOG_SECONDS = 610.0
DEFAULT_POOL_CREATE_TIMEOUT_SECONDS = 30.0
DEFAULT_POOL_CLOSE_TIMEOUT_SECONDS = 30.0

_CUDA_POLICY_ENV_KEYS = (
    "TT_GPU_BOOTSTRAP_CUDA_VISIBLE_DEVICES",
    "TT_GPU_VERIFIER_CUDA_VISIBLE_DEVICES",
    "TT_GPU_VERIFIER_ALLOW_SHARED_CUDA",
)
_RAY_NOSET_ENV_KEYS = (
    "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES",
    "RAY_EXPERIMENTAL_NOSET_ROCR_VISIBLE_DEVICES",
    "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES",
    "RAY_EXPERIMENTAL_NOSET_HABANA_VISIBLE_MODULES",
    "RAY_EXPERIMENTAL_NOSET_NEURON_RT_VISIBLE_CORES",
    "RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS",
    "RAY_EXPERIMENTAL_NOSET_ONEAPI_DEVICE_SELECTOR",
)


def _verifier_actor_runtime_env() -> dict[str, dict[str, str]]:
    """Let Ray assign one visible accelerator to each verifier child actor.

    The Qwen3.8 RolloutManager deliberately keeps all eight GPUs visible via
    ``RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1``.  Ray merges parent and
    child ``runtime_env.env_vars`` per key, so each verifier child must
    override every NOSET policy before Ray applies its fractional GPU
    assignment.  Empty values are false under Ray's ``env_bool`` handling and
    are removed again inside the actor after startup.
    """

    return {"env_vars": {key: "" for key in _RAY_NOSET_ENV_KEYS}}


class GPUPhasedVerifierError(RuntimeError):
    """Base error for an invalid or unusable phased verifier pool."""


class GPUVerifierContractError(GPUPhasedVerifierError):
    """Identity/cardinality mismatch that must fail the whole rollout."""

    def __init__(self, message: str, *, completed: Sequence["GPUVerifierOutcome"] = ()) -> None:
        super().__init__(message)
        self.completed = tuple(completed)


def _canonical_json_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _code_sha256(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def _normalize_gpu_id(value: Any) -> str:
    """Normalize Ray's integral GPU ids without mangling UUID/MIG ids."""

    text = str(value).strip()
    try:
        numeric = float(text)
    except ValueError:
        return text
    if numeric.is_integer():
        return str(int(numeric))
    return text


def canonical_preflight_payload_sha256(*, problem_id: str, target_id: str) -> str:
    return _canonical_json_sha256(
        {
            "schema_version": GPU_PHASED_CANARY_SCHEMA,
            "mode": "preflight",
            "problem_id": str(problem_id),
            "target_id": str(target_id),
        }
    )


@dataclass(frozen=True)
class VerifierAttemptIdentity:
    rollout_id: int
    child_attempt_id: str
    child_id: str
    code_sha256: str
    retry_index: int = 0

    def __post_init__(self) -> None:
        if self.rollout_id < 0:
            raise ValueError("rollout_id must be non-negative")
        if not self.child_attempt_id:
            raise ValueError("child_attempt_id must be non-empty")
        if not self.child_id:
            raise ValueError("child_id must be non-empty")
        if len(self.code_sha256) != 64:
            raise ValueError("code_sha256 must be a lowercase SHA-256 hex digest")
        try:
            int(self.code_sha256, 16)
        except ValueError as exc:
            raise ValueError("code_sha256 must be a lowercase SHA-256 hex digest") from exc
        if self.code_sha256 != self.code_sha256.lower():
            raise ValueError("code_sha256 must be lowercase")
        if self.retry_index < 0:
            raise ValueError("retry_index must be non-negative")

    @property
    def attempt_key(self) -> str:
        return f"{self.rollout_id}:{self.child_attempt_id}:{self.retry_index}"

    @property
    def logical_child_key(self) -> str:
        return f"{self.rollout_id}:{self.child_id}"

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "VerifierAttemptIdentity":
        return cls(
            rollout_id=int(payload["rollout_id"]),
            child_attempt_id=str(payload["child_attempt_id"]),
            child_id=str(payload["child_id"]),
            code_sha256=str(payload["code_sha256"]),
            retry_index=int(payload.get("retry_index", 0)),
        )


@dataclass(frozen=True)
class GPUVerifierRequest:
    identity: VerifierAttemptIdentity
    problem_id: str
    target_id: str
    mode: Literal["run", "preflight"] = "run"
    code: str | None = None
    gpu_target_source: str = "config"
    worker_timeout_seconds: int = DEFAULT_WORKER_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        if self.mode not in {"run", "preflight"}:
            raise ValueError("mode must be run or preflight")
        if not self.problem_id or not self.target_id:
            raise ValueError("problem_id and target_id must be non-empty")
        if self.worker_timeout_seconds <= 0:
            raise ValueError("worker_timeout_seconds must be positive")
        if self.mode == "run":
            if self.code is None:
                raise ValueError("run request requires code")
            if _code_sha256(self.code) != self.identity.code_sha256:
                raise ValueError("request code does not match identity code_sha256")
        else:
            if self.code not in (None, ""):
                raise ValueError("preflight request must not carry submission code")
            expected = canonical_preflight_payload_sha256(
                problem_id=self.problem_id,
                target_id=self.target_id,
            )
            if self.identity.code_sha256 != expected:
                raise ValueError("preflight identity must use the canonical fixed payload SHA")

    @property
    def payload_sha256(self) -> str:
        if self.mode == "preflight":
            return canonical_preflight_payload_sha256(
                problem_id=self.problem_id,
                target_id=self.target_id,
            )
        return _canonical_json_sha256(
            {
                "schema_version": GPU_PHASED_REQUEST_SCHEMA,
                "mode": self.mode,
                "problem_id": self.problem_id,
                "target_id": self.target_id,
                "code_sha256": self.identity.code_sha256,
                "gpu_target_source": self.gpu_target_source,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": GPU_PHASED_REQUEST_SCHEMA,
            "identity": asdict(self.identity),
            "problem_id": self.problem_id,
            "target_id": self.target_id,
            "mode": self.mode,
            "code": self.code,
            "gpu_target_source": self.gpu_target_source,
            "worker_timeout_seconds": self.worker_timeout_seconds,
            "payload_sha256": self.payload_sha256,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "GPUVerifierRequest":
        request = cls(
            identity=VerifierAttemptIdentity.from_dict(payload["identity"]),
            problem_id=str(payload["problem_id"]),
            target_id=str(payload["target_id"]),
            mode=str(payload.get("mode", "run")),  # type: ignore[arg-type]
            code=payload.get("code"),
            gpu_target_source=str(payload.get("gpu_target_source", "config")),
            worker_timeout_seconds=int(payload.get("worker_timeout_seconds", DEFAULT_WORKER_TIMEOUT_SECONDS)),
        )
        observed_sha = payload.get("payload_sha256")
        if observed_sha is not None and str(observed_sha) != request.payload_sha256:
            raise ValueError("request payload_sha256 mismatch")
        return request


@dataclass(frozen=True)
class SupervisorLedger:
    token: str
    phase: str
    supervisor_pid: int | None = None
    supervisor_pgid: int | None = None
    supervisor_start_time_ticks: int | None = None
    cuda_visible_devices: str | None = None
    spawned_at_ns: int | None = None
    armed_at_ns: int | None = None
    exited_at_ns: int | None = None
    closure_status: str | None = None
    cleanup_reason: str | None = None
    remaining_descendants: tuple[int, ...] = ()
    raw: Mapping[str, Any] = field(default_factory=dict, compare=False, repr=False)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SupervisorLedger":
        return cls(
            token=str(payload.get("token", "")),
            phase=str(payload.get("phase", "unknown")),
            supervisor_pid=(int(payload["supervisor_pid"]) if payload.get("supervisor_pid") is not None else None),
            supervisor_pgid=(
                int(payload["supervisor_pgid"]) if payload.get("supervisor_pgid") is not None else None
            ),
            supervisor_start_time_ticks=(
                int(payload["supervisor_start_time_ticks"])
                if payload.get("supervisor_start_time_ticks") is not None
                else None
            ),
            cuda_visible_devices=(
                str(payload["cuda_visible_devices"])
                if payload.get("cuda_visible_devices") is not None
                else None
            ),
            spawned_at_ns=(int(payload["spawned_at_ns"]) if payload.get("spawned_at_ns") is not None else None),
            armed_at_ns=(int(payload["armed_at_ns"]) if payload.get("armed_at_ns") is not None else None),
            exited_at_ns=(int(payload["exited_at_ns"]) if payload.get("exited_at_ns") is not None else None),
            closure_status=(str(payload["closure_status"]) if payload.get("closure_status") is not None else None),
            cleanup_reason=(str(payload["cleanup_reason"]) if payload.get("cleanup_reason") is not None else None),
            remaining_descendants=tuple(int(pid) for pid in payload.get("remaining_descendants", ())),
            raw=dict(payload),
        )


def _supervisor_proves_closed(
    supervisor: SupervisorLedger | None,
    *,
    expected_token: str | None = None,
) -> bool:
    return bool(
        supervisor is not None
        and supervisor.phase == "exited"
        and supervisor.closure_status == "closed"
        and supervisor.exited_at_ns is not None
        and not supervisor.remaining_descendants
        and supervisor.raw.get("schema_version") == SUPERVISOR_LEDGER_SCHEMA
        and (expected_token is None or supervisor.token == expected_token)
    )


@dataclass(frozen=True)
class SupervisorStarted:
    identity: VerifierAttemptIdentity
    token: str
    supervisor_pid: int
    supervisor_pgid: int
    supervisor_start_time_ticks: int
    ledger_path: str
    output_path: str
    attempt_dir: str
    spawned_at_ns: int

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SupervisorStarted":
        return cls(
            identity=VerifierAttemptIdentity.from_dict(payload["identity"]),
            token=str(payload["token"]),
            supervisor_pid=int(payload["supervisor_pid"]),
            supervisor_pgid=int(payload["supervisor_pgid"]),
            supervisor_start_time_ticks=int(payload["supervisor_start_time_ticks"]),
            ledger_path=str(payload["ledger_path"]),
            output_path=str(payload["output_path"]),
            attempt_dir=str(payload["attempt_dir"]),
            spawned_at_ns=int(payload["spawned_at_ns"]),
        )


@dataclass(frozen=True)
class GPUVerifierOutcome:
    identity: VerifierAttemptIdentity
    slot_index: int
    ray_gpu_id: str
    cuda_visible_devices: str
    status: str
    payload: Mapping[str, Any]
    request_payload_sha256: str
    supervisor: SupervisorLedger | None
    source_runtime_environment_path: str | None
    source_runtime_root: str | None
    ownership_token: str | None
    infra_error: str | None = None
    retryable: bool = False

    def __post_init__(self) -> None:
        runtime_fields = (
            self.source_runtime_environment_path,
            self.source_runtime_root,
            self.ownership_token,
        )
        if any(value is not None for value in runtime_fields) and not all(
            isinstance(value, str) and value for value in runtime_fields
        ):
            raise ValueError(
                "source_runtime_environment_path, source_runtime_root, and ownership_token "
                "must be supplied together"
            )
        if self.retryable and self.infra_error is None:
            raise ValueError("retryable outcome must be an infrastructure failure")

    @property
    def is_infra_failure(self) -> bool:
        return self.infra_error is not None

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "GPUVerifierOutcome":
        supervisor_payload = payload.get("supervisor")
        return cls(
            identity=VerifierAttemptIdentity.from_dict(payload["identity"]),
            slot_index=int(payload["slot_index"]),
            ray_gpu_id=str(payload.get("ray_gpu_id", "")),
            cuda_visible_devices=str(payload.get("cuda_visible_devices", "")),
            status=str(payload["status"]),
            payload=dict(payload.get("payload") or {}),
            request_payload_sha256=str(payload.get("request_payload_sha256", "")),
            supervisor=(
                SupervisorLedger.from_dict(supervisor_payload)
                if isinstance(supervisor_payload, Mapping)
                else None
            ),
            source_runtime_environment_path=(
                str(payload["source_runtime_environment_path"])
                if payload.get("source_runtime_environment_path") is not None
                else None
            ),
            source_runtime_root=(
                str(payload["source_runtime_root"])
                if payload.get("source_runtime_root") is not None
                else None
            ),
            ownership_token=(
                str(payload["ownership_token"])
                if payload.get("ownership_token") is not None
                else None
            ),
            infra_error=(str(payload["infra_error"]) if payload.get("infra_error") is not None else None),
            retryable=bool(payload.get("retryable", False)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": GPU_PHASED_OUTCOME_SCHEMA,
            "identity": asdict(self.identity),
            "slot_index": self.slot_index,
            "ray_gpu_id": self.ray_gpu_id,
            "cuda_visible_devices": self.cuda_visible_devices,
            "status": self.status,
            "payload": dict(self.payload),
            "request_payload_sha256": self.request_payload_sha256,
            "supervisor": dict(self.supervisor.raw) if self.supervisor is not None else None,
            "source_runtime_environment_path": self.source_runtime_environment_path,
            "source_runtime_root": self.source_runtime_root,
            "ownership_token": self.ownership_token,
            "infra_error": self.infra_error,
            "retryable": self.retryable,
        }


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(dict(payload), sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _single_cvd_token() -> str:
    value = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    tokens = tuple(token.strip() for token in value.split(",") if token.strip())
    if len(tokens) != 1:
        raise RuntimeError(f"phased verifier actor requires exactly one Ray CUDA device, got {value!r}")
    return tokens[0]


def _build_local_worker_payload(request: GPUVerifierRequest, *, cache_root: Path) -> dict[str, Any]:
    from openevolve_adapted.examples.gpu_mode.problem_metadata import get_gpu_problem_target

    target = get_gpu_problem_target(request.problem_id, request.target_id)
    payload: dict[str, Any] = {
        "problem_id": target.problem_id,
        "task_yaml": str(target.task_yaml),
        "expected_gpu_type": target.gpu_type,
        "score_scale": target.score_scale,
        "gpu_target_id": target.target_id,
        "formal_closure_target": target.formal_closure,
        "gpu_target_source": request.gpu_target_source,
    }
    if request.mode == "run":
        payload["code"] = request.code
        payload["cache_root"] = str(cache_root)
    return payload


@dataclass
class _ActiveAttempt:
    request: GPUVerifierRequest
    token: str
    attempt_dir: Path
    output_path: Path
    ledger_path: Path
    process: subprocess.Popen[Any]
    started: SupervisorStarted


@dataclass(frozen=True)
class _RuntimeOffer:
    identity: VerifierAttemptIdentity
    ownership_token: str
    path: Path
    source_root: Path


class _GPUPhasedVerifierActor:
    """GPU-cold async Ray actor; methods are wrapped remotely by the factory."""

    def __init__(self, slot_index: int, expected_gpu_id: Any, runtime_root: str) -> None:
        if ray is None:  # pragma: no cover - guarded by factory in production
            raise RuntimeError("Ray is unavailable")
        self.slot_index = int(slot_index)
        self.expected_gpu_id = _normalize_gpu_id(expected_gpu_id)
        for key in (*_CUDA_POLICY_ENV_KEYS, *_RAY_NOSET_ENV_KEYS):
            os.environ.pop(key, None)
        self.cuda_visible_devices = _single_cvd_token()
        gpu_ids = tuple(_normalize_gpu_id(item) for item in ray.get_gpu_ids())
        if len(gpu_ids) != 1:
            raise RuntimeError(f"slot {self.slot_index} expected one Ray GPU id, got {gpu_ids}")
        self.ray_gpu_id = gpu_ids[0]
        if self.ray_gpu_id != self.expected_gpu_id:
            raise RuntimeError(
                f"slot {self.slot_index} Ray GPU id {self.ray_gpu_id!r} does not match "
                f"placement bundle GPU id {self.expected_gpu_id!r}"
            )
        if _normalize_gpu_id(self.cuda_visible_devices) != self.ray_gpu_id:
            raise RuntimeError(
                f"slot {self.slot_index} CUDA_VISIBLE_DEVICES={self.cuda_visible_devices!r} "
                f"does not match Ray GPU id {self.ray_gpu_id!r}"
            )
        self.node_id = str(ray.get_runtime_context().get_node_id())
        self.node_ip = str(ray.util.get_node_ip_address())
        self.pool_runtime_root = Path(runtime_root)
        self.runtime_root = self.pool_runtime_root / f"slot_{self.slot_index}"
        self.runtime_root.mkdir(parents=True, exist_ok=True)
        self.runtime_root.chmod(0o700)
        # Attempt ownership directories are direct children of the pool root.
        # Evaluator places its manager-owned sibling under the pool root's
        # parent, so pool.close() can never recursively delete adopted targets.
        self.attempt_root = self.pool_runtime_root
        self.cache_root = self.runtime_root / "cache"
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix=f"gpu-verifier-{self.slot_index}")
        self._lock = asyncio.Lock()
        self._active: _ActiveAttempt | None = None
        self._starting_token: str | None = None
        self._waiting_token: str | None = None
        self._last_wait_token: str | None = None
        self._last_wait_supervisor: SupervisorLedger | None = None
        self._closing = False
        self._runtime_offer: _RuntimeOffer | None = None
        self._relinquished_runtime_tokens: dict[str, VerifierAttemptIdentity] = {}

    async def describe(self) -> dict[str, Any]:
        return {
            "schema_version": GPU_PHASED_POOL_SCHEMA,
            "slot_index": self.slot_index,
            "expected_gpu_id": self.expected_gpu_id,
            "ray_gpu_id": self.ray_gpu_id,
            "cuda_visible_devices": self.cuda_visible_devices,
            "node_id": self.node_id,
            "node_ip": self.node_ip,
            "runtime_root": str(self.runtime_root),
            "source_runtime_root": str(self.attempt_root),
        }

    async def lifecycle_state(self) -> dict[str, Any]:
        """Return the actor-owned state needed by the manager quiescence barrier."""

        async with self._lock:
            active = self._active
            offer = self._runtime_offer
            return {
                "slot_index": self.slot_index,
                "starting_token": self._starting_token,
                "active_token": active.token if active is not None else None,
                "waiting_token": self._waiting_token,
                "active_identity": (
                    asdict(active.request.identity) if active is not None else None
                ),
                "runtime_offer_token": (
                    offer.ownership_token if offer is not None else None
                ),
                "runtime_offer_identity": (
                    asdict(offer.identity) if offer is not None else None
                ),
            }

    def _spawn_supervisor(
        self,
        request: GPUVerifierRequest,
        token: str,
        attempt_dir: Path,
        not_before_epoch_ns: int | None,
        start_gate_path: str | None,
    ) -> tuple[subprocess.Popen[Any], SupervisorStarted]:
        input_path = attempt_dir / "input.json"
        output_path = attempt_dir / "output.json"
        ledger_path = attempt_dir / "supervisor_ledger.json"
        worker_stdout = attempt_dir / "worker.stdout.log"
        worker_stderr = attempt_dir / "worker.stderr.log"
        payload = _build_local_worker_payload(request, cache_root=self.cache_root)
        _atomic_write_json(input_path, payload)
        command = [
            sys.executable,
            "-m",
            "openevolve_adapted.examples.gpu_mode.local_worker_supervisor",
            "--mode",
            request.mode,
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--ledger",
            str(ledger_path),
            "--worker-stdout",
            str(worker_stdout),
            "--worker-stderr",
            str(worker_stderr),
            "--cwd",
            str(_repo_root()),
            "--token",
            token,
            "--expected-parent-pid",
            str(os.getpid()),
            "--timeout-seconds",
            str(request.worker_timeout_seconds),
        ]
        if not_before_epoch_ns is not None:
            command.extend(("--not-before-epoch-ns", str(not_before_epoch_ns)))
        if start_gate_path is not None:
            command.extend(("--start-gate-path", start_gate_path))
        environment = os.environ.copy()
        for key in (*_CUDA_POLICY_ENV_KEYS, *_RAY_NOSET_ENV_KEYS):
            environment.pop(key, None)
        environment["CUDA_VISIBLE_DEVICES"] = self.cuda_visible_devices
        python_paths = [str(_repo_root()), str(_repo_root() / "openevolve_adapted")]
        if environment.get("PYTHONPATH"):
            python_paths.append(environment["PYTHONPATH"])
        environment["PYTHONPATH"] = os.pathsep.join(python_paths)
        process = subprocess.Popen(
            command,
            cwd=_repo_root(),
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        deadline = time.monotonic() + 10.0
        ledger: dict[str, Any] | None = None
        while time.monotonic() < deadline:
            if ledger_path.exists():
                try:
                    candidate = json.loads(ledger_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    candidate = None
                if candidate and candidate.get("token") == token and candidate.get("armed_at_ns") is not None:
                    ledger = candidate
                    break
            if process.poll() is not None:
                break
            time.sleep(0.02)
        if ledger is None:
            stat = read_proc_stat(process.pid)
            if stat is not None:
                try:
                    request_external_cleanup(
                        supervisor_pid=process.pid,
                        supervisor_start_time_ticks=stat.start_time_ticks,
                        ledger_path=ledger_path,
                        token=token,
                    )
                finally:
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
            raise RuntimeError("supervisor did not publish an armed ledger within 10 seconds")
        started = SupervisorStarted(
            identity=request.identity,
            token=token,
            supervisor_pid=int(ledger["supervisor_pid"]),
            supervisor_pgid=int(ledger["supervisor_pgid"]),
            supervisor_start_time_ticks=int(ledger["supervisor_start_time_ticks"]),
            ledger_path=str(ledger_path),
            output_path=str(output_path),
            attempt_dir=str(attempt_dir),
            spawned_at_ns=int(ledger["spawned_at_ns"]),
        )
        return process, started

    async def start(
        self,
        request_payload: Mapping[str, Any],
        not_before_epoch_ns: int | None = None,
        start_gate_path: str | None = None,
    ) -> dict[str, Any]:
        request = GPUVerifierRequest.from_dict(request_payload)
        async with self._lock:
            if self._closing:
                raise RuntimeError(f"slot {self.slot_index} is closing")
            if self._active is not None or self._starting_token is not None:
                raise RuntimeError(f"slot {self.slot_index} already has an active attempt")
            if self._runtime_offer is not None:
                previous = self._runtime_offer
                is_replacement = (
                    previous.identity.logical_child_key == request.identity.logical_child_key
                    and request.identity.retry_index > previous.identity.retry_index
                )
                if not is_replacement:
                    raise RuntimeError(
                        f"slot {self.slot_index} still owns unacknowledged runtime "
                        f"{previous.ownership_token}"
                    )
                shutil.rmtree(previous.path, ignore_errors=True)
                if previous.path.exists():
                    raise RuntimeError(
                        f"slot {self.slot_index} could not discard replaced runtime "
                        f"{previous.ownership_token}"
                    )
                self._runtime_offer = None
            token = uuid.uuid4().hex
            self._starting_token = token
            attempt_dir = self.attempt_root / token
            try:
                attempt_dir.mkdir(mode=0o700)
            except BaseException:
                self._starting_token = None
                raise
        loop = asyncio.get_running_loop()
        try:
            process, started = await loop.run_in_executor(
                self._executor,
                self._spawn_supervisor,
                request,
                token,
                attempt_dir,
                not_before_epoch_ns,
                start_gate_path,
            )
        except BaseException:
            shutil.rmtree(attempt_dir, ignore_errors=True)
            async with self._lock:
                if self._starting_token == token:
                    self._starting_token = None
            raise
        async with self._lock:
            if self._starting_token != token or self._active is not None:
                # This cannot happen with one token, but clean up fail-closed if
                # actor concurrency is accidentally widened later.
                stat = read_proc_stat(process.pid)
                if stat is not None:
                    await loop.run_in_executor(
                        self._executor,
                        lambda: request_external_cleanup(
                            supervisor_pid=process.pid,
                            supervisor_start_time_ticks=stat.start_time_ticks,
                            ledger_path=started.ledger_path,
                            token=token,
                        ),
                    )
                if self._starting_token == token:
                    self._starting_token = None
                shutil.rmtree(attempt_dir, ignore_errors=True)
                raise RuntimeError(f"slot {self.slot_index} acquired a second active attempt")
            self._starting_token = None
            self._active = _ActiveAttempt(
                request=request,
                token=token,
                attempt_dir=attempt_dir,
                output_path=Path(started.output_path),
                ledger_path=Path(started.ledger_path),
                process=process,
                started=started,
            )
        return {
            **asdict(started),
            "identity": asdict(started.identity),
        }

    def _wait_active(self, active: _ActiveAttempt) -> tuple[int, dict[str, Any] | None, dict[str, Any] | None]:
        exit_code = active.process.wait()
        payload: dict[str, Any] | None = None
        ledger: dict[str, Any] | None = None
        if active.output_path.exists():
            try:
                payload = json.loads(active.output_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                payload = None
        if active.ledger_path.exists():
            try:
                ledger = json.loads(active.ledger_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                ledger = None
        return exit_code, payload, ledger

    async def wait(self, token: str) -> dict[str, Any]:
        async with self._lock:
            active = self._active
            if active is None or active.token != token:
                raise RuntimeError(f"slot {self.slot_index} has no active token {token!r}")
            if self._waiting_token is not None:
                raise RuntimeError(
                    f"slot {self.slot_index} already has a wait for token "
                    f"{self._waiting_token!r}"
                )
            self._waiting_token = token
        loop = asyncio.get_running_loop()
        completed_process = False
        offered_runtime = False
        try:
            exit_code, payload, ledger_payload = await loop.run_in_executor(
                self._executor,
                self._wait_active,
                active,
            )
            completed_process = True
            infra_error: str | None = None
            if payload is None:
                infra_error = "supervisor completed without a valid worker payload"
                payload = {}
            if ledger_payload is None:
                infra_error = infra_error or "supervisor completed without a valid closure ledger"
            elif ledger_payload.get("token") != token:
                infra_error = "supervisor closure ledger token mismatch"
            elif ledger_payload.get("phase") != "exited" or ledger_payload.get("closure_status") != "closed":
                infra_error = "supervisor did not prove descendant closure"
            if exit_code != 0:
                infra_error = infra_error or f"supervisor exited with code {exit_code}"

            supervisor: SupervisorLedger | None = None
            if ledger_payload is not None:
                try:
                    supervisor = SupervisorLedger.from_dict(ledger_payload)
                except (TypeError, ValueError) as exc:
                    infra_error = infra_error or f"invalid supervisor ledger: {exc}"

            runtime_path: Path | None = None
            source_runtime_root: Path | None = None
            ownership_token: str | None = None
            environment = payload.get("environment") if isinstance(payload, Mapping) else None
            if active.request.mode == "run" and isinstance(environment, Mapping) and environment:
                try:
                    _atomic_write_json(
                        active.attempt_dir / "source_runtime_environment.json",
                        environment,
                    )
                except OSError as exc:
                    infra_error = infra_error or f"could not materialize runtime environment: {exc}"
                else:
                    candidate_offer = _RuntimeOffer(
                        identity=active.request.identity,
                        ownership_token=active.token,
                        path=active.attempt_dir,
                        source_root=self.attempt_root,
                    )
                    async with self._lock:
                        if self._closing:
                            raise GPUVerifierContractError(
                                "actor closed before runtime ownership could be offered"
                            )
                        elif self._runtime_offer is not None:
                            raise GPUVerifierContractError(
                                "actor runtime ownership registry was unexpectedly occupied"
                            )
                        else:
                            self._runtime_offer = candidate_offer
                            offered_runtime = True
                    if offered_runtime:
                        runtime_path = candidate_offer.path
                        source_runtime_root = candidate_offer.source_root
                        ownership_token = candidate_offer.ownership_token

            status = str(payload.get("status") or ("infra_failure" if infra_error else "unknown"))
            outcome = GPUVerifierOutcome(
                identity=active.request.identity,
                slot_index=self.slot_index,
                ray_gpu_id=self.ray_gpu_id,
                cuda_visible_devices=self.cuda_visible_devices,
                status=status,
                payload=dict(payload),
                request_payload_sha256=active.request.payload_sha256,
                supervisor=supervisor,
                source_runtime_environment_path=(str(runtime_path) if runtime_path is not None else None),
                source_runtime_root=(str(source_runtime_root) if source_runtime_root is not None else None),
                ownership_token=ownership_token,
                infra_error=infra_error,
                retryable=(
                    infra_error is not None
                    and _supervisor_proves_closed(supervisor, expected_token=token)
                ),
            )
            async with self._lock:
                self._last_wait_token = token
                self._last_wait_supervisor = supervisor
            return outcome.to_dict()
        finally:
            async with self._lock:
                if completed_process:
                    if self._active is active:
                        self._active = None
                if self._waiting_token == token:
                    self._waiting_token = None
            if completed_process and not offered_runtime:
                # Preflight and payloads with no runtime facts are never
                # offered to manager adoption.
                shutil.rmtree(active.attempt_dir, ignore_errors=True)

    async def relinquish_runtime(
        self,
        identity_payload: Mapping[str, Any],
        ownership_token: str,
    ) -> bool:
        """Acknowledge a manager rename without deleting the manager target."""

        identity = VerifierAttemptIdentity.from_dict(identity_payload)
        async with self._lock:
            prior = self._relinquished_runtime_tokens.get(ownership_token)
            if prior is not None:
                return prior == identity
            offer = self._runtime_offer
            if (
                offer is None
                or offer.identity != identity
                or offer.ownership_token != ownership_token
            ):
                return False
            # The evaluator's successful atomic rename is the ownership commit
            # point.  Never clear the actor registry while its source still
            # exists, because close/retry would then leak it.
            if offer.path.exists():
                return False
            self._runtime_offer = None
            self._relinquished_runtime_tokens[ownership_token] = identity
            return True

    async def discard_superseded_runtime(
        self,
        logical_child_key: str,
        retry_index: int,
    ) -> dict[str, Any]:
        """Delete a source-owned older retry before a replacement is launched."""

        async with self._lock:
            offer = self._runtime_offer
            if offer is None or offer.identity.logical_child_key != logical_child_key:
                return {"slot_index": self.slot_index, "discarded": False}
            if int(retry_index) <= offer.identity.retry_index:
                raise RuntimeError(
                    f"retry index {retry_index} does not supersede {offer.identity.retry_index}"
                )
            shutil.rmtree(offer.path, ignore_errors=True)
            if offer.path.exists():
                raise RuntimeError(f"could not discard runtime offer {offer.ownership_token}")
            self._runtime_offer = None
            return {
                "slot_index": self.slot_index,
                "discarded": True,
                "ownership_token": offer.ownership_token,
                "identity": asdict(offer.identity),
            }

    async def cleanup(self, token: str) -> dict[str, Any]:
        async with self._lock:
            active = self._active
            if active is None or active.token != token:
                return {"token": token, "phase": "not_active"}
            started = active.started
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            lambda: request_external_cleanup(
                supervisor_pid=started.supervisor_pid,
                supervisor_start_time_ticks=started.supervisor_start_time_ticks,
                ledger_path=started.ledger_path,
                token=started.token,
            ),
        )

    async def close(self) -> dict[str, Any]:
        # ``start`` performs its bounded supervisor bootstrap in an executor.
        # Do not return while that executor can still publish a new active
        # token behind the caller's cancellation barrier.
        close_deadline = time.monotonic() + 25.0
        async with self._lock:
            self._closing = True
        while True:
            async with self._lock:
                active = self._active
                starting_token = self._starting_token
            if active is not None or starting_token is None:
                break
            if time.monotonic() >= close_deadline:
                raise RuntimeError(
                    f"slot {self.slot_index} could not close starting token "
                    f"{starting_token!r}"
                )
            await asyncio.sleep(0.05)

        supervisor_closure_proven = True
        if active is not None:
            cleanup_payload = await self.cleanup(active.token)
            close_outcome: GPUVerifierOutcome | None = None
            while True:
                async with self._lock:
                    current_active = self._active
                    waiting_token = self._waiting_token
                if current_active is None:
                    break
                remaining = close_deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError(
                        f"slot {self.slot_index} timed out closing token "
                        f"{active.token!r}"
                    )
                if waiting_token == active.token:
                    # A manager-owned wait RPC is already reaping this exact
                    # process.  Await its bounded completion instead of issuing
                    # a second Popen.wait through the actor's second concurrency
                    # lane.
                    await asyncio.sleep(min(0.05, remaining))
                    continue
                raw = await asyncio.wait_for(
                    self.wait(active.token),
                    timeout=remaining,
                )
                close_outcome = GPUVerifierOutcome.from_dict(raw)
                break

            closure_ledgers: list[SupervisorLedger | None] = [
                close_outcome.supervisor if close_outcome is not None else None,
            ]
            async with self._lock:
                if self._last_wait_token == active.token:
                    closure_ledgers.append(self._last_wait_supervisor)
            if isinstance(cleanup_payload, Mapping):
                try:
                    closure_ledgers.append(
                        SupervisorLedger.from_dict(cleanup_payload)
                    )
                except (TypeError, ValueError):
                    pass
            if active.ledger_path.exists():
                try:
                    closure_ledgers.append(
                        SupervisorLedger.from_dict(
                            json.loads(
                                active.ledger_path.read_text(encoding="utf-8")
                            )
                        )
                    )
                except (OSError, json.JSONDecodeError, TypeError, ValueError):
                    pass
            supervisor_closure_proven = any(
                _supervisor_proves_closed(
                    ledger,
                    expected_token=active.token,
                )
                for ledger in closure_ledgers
            )
            if not supervisor_closure_proven:
                raise RuntimeError(
                    f"slot {self.slot_index} did not prove supervisor closure "
                    f"for token {active.token}"
                )
        async with self._lock:
            offer = self._runtime_offer
            self._runtime_offer = None
            live_fields = {
                "starting_token": self._starting_token,
                "active_token": (
                    self._active.token if self._active is not None else None
                ),
                "waiting_token": self._waiting_token,
            }
        if offer is not None:
            shutil.rmtree(offer.path, ignore_errors=True)
        if any(value is not None for value in live_fields.values()):
            raise RuntimeError(
                f"slot {self.slot_index} retained live verifier state after close: "
                f"{live_fields}"
            )
        return {
            "slot_index": self.slot_index,
            "closed": True,
            "supervisor_closure_proven": supervisor_closure_proven,
            **live_fields,
        }


_REMOTE_ACTOR_CLASS: Any | None = None


def _remote_actor_class() -> Any:
    global _REMOTE_ACTOR_CLASS
    if ray is None:
        raise GPUPhasedVerifierError("Ray is required to create a phased GPU verifier pool")
    if _REMOTE_ACTOR_CLASS is None:
        _REMOTE_ACTOR_CLASS = ray.remote(
            num_gpus=DEFAULT_ACTOR_GPU_FRACTION,
            num_cpus=DEFAULT_ACTOR_CPUS,
            max_restarts=0,
            max_task_retries=0,
            max_concurrency=2,
        )(_GPUPhasedVerifierActor)
    return _REMOTE_ACTOR_CLASS


def _infra_outcome(
    request: GPUVerifierRequest,
    *,
    slot_index: int,
    message: str,
    started: SupervisorStarted | None = None,
    retryable: bool | None = None,
) -> GPUVerifierOutcome:
    ledger: SupervisorLedger | None = None
    if started is not None and Path(started.ledger_path).exists():
        try:
            ledger = SupervisorLedger.from_dict(
                json.loads(Path(started.ledger_path).read_text(encoding="utf-8"))
            )
        except (OSError, json.JSONDecodeError, ValueError):
            ledger = None
    closure_proven = _supervisor_proves_closed(
        ledger,
        expected_token=(started.token if started is not None else None),
    )
    return GPUVerifierOutcome(
        identity=request.identity,
        slot_index=slot_index,
        ray_gpu_id="",
        cuda_visible_devices="",
        status="infra_failure",
        payload={},
        request_payload_sha256=request.payload_sha256,
        supervisor=ledger,
        source_runtime_environment_path=None,
        source_runtime_root=None,
        ownership_token=None,
        infra_error=message,
        retryable=(closure_proven if retryable is None else bool(retryable and closure_proven)),
    )


def _best_effort_cleanup(started: SupervisorStarted) -> str | None:
    try:
        request_external_cleanup(
            supervisor_pid=started.supervisor_pid,
            supervisor_start_time_ticks=started.supervisor_start_time_ticks,
            ledger_path=started.ledger_path,
            token=started.token,
        )
    except BaseException as exc:
        return f"cleanup failed: {type(exc).__name__}: {exc}"
    return None


@dataclass
class _PendingStart:
    slot_index: int
    request_index: int
    request: GPUVerifierRequest
    submitted_at: float


@dataclass
class _PendingWait:
    slot_index: int
    request_index: int
    request: GPUVerifierRequest
    started: SupervisorStarted
    deadline: float


@dataclass(frozen=True)
class _PoolRuntimeOffer:
    slot_index: int
    identity: VerifierAttemptIdentity
    ownership_token: str
    path: Path
    source_root: Path


class GPUPhasedVerifierPool:
    def __init__(
        self,
        *,
        actors: Sequence[Any],
        descriptions: Sequence[Mapping[str, Any]],
        runtime_root: Path,
        per_attempt_watchdog_seconds: float,
    ) -> None:
        self._actors = tuple(actors)
        self.descriptions = tuple(dict(item) for item in descriptions)
        self.runtime_root = runtime_root
        self.per_attempt_watchdog_seconds = float(per_attempt_watchdog_seconds)
        self._closed = False
        self._runtime_offers_by_token: dict[str, _PoolRuntimeOffer] = {}
        self._runtime_token_by_logical_child: dict[str, str] = {}
        self._relinquished_runtime_tokens: dict[str, VerifierAttemptIdentity] = {}
        self._quarantined_slots: dict[int, str] = {}
        self._terminally_closed_quarantined_slots: set[int] = set()
        self._unproven_attempt_closures: dict[str, str] = {}
        self._unproven_actor_states: dict[int, str] = {}
        self._closure_proven = False
        self._terminal_close_failures: tuple[str, ...] = ()
        self._dispatch_active = False

    def closure_status(self) -> dict[str, Any]:
        """Return the immutable terminal closure result for driver barriers."""

        return {
            "closed": bool(self._closed),
            "closure_proven": bool(self._closed and self._closure_proven),
            "terminal_close_failures": tuple(self._terminal_close_failures),
        }

    @classmethod
    def create(
        cls,
        *,
        pg_layout: tuple[Any, list[int], list[int]],
        expected_slots: int = DEFAULT_SLOT_COUNT,
        per_attempt_watchdog_seconds: float = DEFAULT_MANAGER_WATCHDOG_SECONDS,
        runtime_root: str | Path | None = None,
    ) -> "GPUPhasedVerifierPool":
        if ray is None:
            raise GPUPhasedVerifierError("Ray is required to create a phased GPU verifier pool")
        if isinstance(expected_slots, bool) or not isinstance(expected_slots, int) or expected_slots <= 0:
            raise GPUPhasedVerifierError("phased verifier expected_slots must be a positive integer")
        if per_attempt_watchdog_seconds <= DEFAULT_WORKER_TIMEOUT_SECONDS:
            raise GPUPhasedVerifierError("manager watchdog must exceed the 540 second local worker timeout")
        placement_group, bundle_indices, gpu_ids = pg_layout
        if len(bundle_indices) < expected_slots or len(gpu_ids) < expected_slots:
            raise GPUPhasedVerifierError(
                "placement-group layout does not expose "
                f"{expected_slots} GPU bundles"
            )
        selected_bundles = tuple(int(item) for item in bundle_indices[:expected_slots])
        selected_gpu_ids = tuple(gpu_ids[:expected_slots])
        if len(set(selected_bundles)) != expected_slots or len(set(map(str, selected_gpu_ids))) != expected_slots:
            raise GPUPhasedVerifierError(
                "phased verifier requires "
                f"{expected_slots} unique bundle and GPU identities"
            )
        if runtime_root is None:
            root = Path(tempfile.mkdtemp(prefix="gpu_phased_verifier_", dir="/tmp"))
        else:
            root = Path(runtime_root)
            root.mkdir(parents=True, exist_ok=False)
        root.chmod(0o700)
        from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

        actor_class = _remote_actor_class()
        actors = []
        for slot_index, (bundle_index, gpu_id) in enumerate(zip(selected_bundles, selected_gpu_ids, strict=True)):
            strategy = PlacementGroupSchedulingStrategy(
                placement_group=placement_group,
                placement_group_bundle_index=bundle_index,
            )
            actors.append(
                actor_class.options(
                    scheduling_strategy=strategy,
                    runtime_env=_verifier_actor_runtime_env(),
                ).remote(
                    slot_index,
                    gpu_id,
                    str(root),
                )
            )
        try:
            descriptions = ray.get(
                [actor.describe.remote() for actor in actors],
                timeout=DEFAULT_POOL_CREATE_TIMEOUT_SECONDS,
            )
        except BaseException:
            for actor in actors:
                try:
                    ray.kill(actor, no_restart=True)
                except Exception:
                    pass
            shutil.rmtree(root, ignore_errors=True)
            raise
        node_ids = {str(item["node_id"]) for item in descriptions}
        ray_gpu_ids = {str(item["ray_gpu_id"]) for item in descriptions}
        cvds = {str(item["cuda_visible_devices"]) for item in descriptions}
        slot_indices = {int(item["slot_index"]) for item in descriptions}
        source_roots = {Path(str(item["source_runtime_root"])) for item in descriptions}
        if (
            len(node_ids) != 1
            or len(ray_gpu_ids) != expected_slots
            or len(cvds) != expected_slots
            or slot_indices != set(range(expected_slots))
            or source_roots != {root}
        ):
            for actor in actors:
                ray.kill(actor, no_restart=True)
            shutil.rmtree(root, ignore_errors=True)
            raise GPUPhasedVerifierError(
                "verifier actor placement mismatch: "
                f"node_ids={sorted(node_ids)}, gpu_ids={sorted(ray_gpu_ids)}, "
                f"cvds={sorted(cvds)}, slots={sorted(slot_indices)}, "
                f"source_roots={sorted(map(str, source_roots))}"
            )
        return cls(
            actors=actors,
            descriptions=descriptions,
            runtime_root=root,
            per_attempt_watchdog_seconds=per_attempt_watchdog_seconds,
        )

    @property
    def node_id(self) -> str:
        return str(self.descriptions[0]["node_id"])

    @property
    def quarantined_slots(self) -> Mapping[int, str]:
        return dict(self._quarantined_slots)

    def _quarantine_slot(
        self,
        slot_index: int,
        reason: str,
        *,
        terminal_closure_proven: bool = False,
    ) -> None:
        """Fence a failed slot and retain any independently proven closure.

        Only paths that have already proved supervisor closure and cleared
        source ownership may mark a slot terminally closed.  Such a slot no
        longer needs an actor acknowledgement during the unified pool close;
        this is what lets a genuinely dead actor degrade capacity instead of
        turning a successfully completed batch into a disposal failure.
        """

        slot_index = int(slot_index)
        self._quarantined_slots.setdefault(slot_index, str(reason))
        if terminal_closure_proven:
            self._terminally_closed_quarantined_slots.add(slot_index)

    def _available_slot_indices(self) -> tuple[int, ...]:
        blocked_slots = {offer.slot_index for offer in self._runtime_offers_by_token.values()}
        return tuple(
            index
            for index in range(len(self._actors))
            if index not in blocked_slots and index not in self._quarantined_slots
        )

    def available_slot_count(self) -> int:
        """Return current capacity after ownership and failure fencing."""

        if self._closed:
            return 0
        return len(self._available_slot_indices())

    def _mark_unproven_closure(
        self,
        request: GPUVerifierRequest,
        reason: str,
    ) -> None:
        self._unproven_attempt_closures.setdefault(
            request.identity.attempt_key,
            str(reason),
        )

    def _record_attempt_closure(
        self,
        request: GPUVerifierRequest,
        outcome: GPUVerifierOutcome,
        *,
        expected_token: str | None,
    ) -> None:
        if not _supervisor_proves_closed(
            outcome.supervisor,
            expected_token=expected_token,
        ):
            self._mark_unproven_closure(
                request,
                outcome.infra_error or "supervisor closure was not proven",
            )

    def _raise_if_operation_canceled(
        self,
        cancellation_requested: Callable[[], bool] | None,
        *,
        operation: str,
        refs: Sequence[Any],
    ) -> None:
        if cancellation_requested is None or not bool(cancellation_requested()):
            return

        closure_failures = self._close_actor_set(operation_refs=refs)
        if closure_failures:
            raise GPUPhasedVerifierError(
                f"{operation} canceled but verifier closure could not be proven: "
                + "; ".join(closure_failures)
            )
        raise GPUPhasedVerifierError(
            f"{operation} canceled after active verifier closure was proven"
        )

    def _close_actor_set(
        self,
        *,
        operation_refs: Sequence[Any] = (),
    ) -> list[str]:
        """Close every actor under one deadline, then cancel and kill all refs."""

        if self._closed:
            return list(self._terminal_close_failures)

        # Close actors before cancelling start/wait refs.  Cancelling ``start``
        # while its executor is spawning a supervisor can clear the actor token
        # before the executor exits; actor.close instead fences new starts and
        # closes that bounded transition itself.
        failures: list[str] = []
        close_by_ref: dict[Any, int] = {}
        for slot_index, actor in enumerate(self._actors):
            if slot_index in self._terminally_closed_quarantined_slots:
                continue
            try:
                close_by_ref[actor.close.remote()] = slot_index
            except BaseException as exc:
                failures.append(
                    f"slot {slot_index}: close submission failed: "
                    f"{type(exc).__name__}: {exc}"
                )
        pending = dict(close_by_ref)
        completed_close_refs: set[Any] = set()
        deadline = time.monotonic() + DEFAULT_POOL_CLOSE_TIMEOUT_SECONDS
        while pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                done, _ = ray.wait(
                    list(pending),
                    num_returns=1,
                    timeout=min(
                        GPU_PHASED_CANCELLATION_POLL_SECONDS,
                        remaining,
                    ),
                )
            except BaseException as exc:
                for slot_index in pending.values():
                    failures.append(
                        f"slot {slot_index}: close wait failed: "
                        f"{type(exc).__name__}: {exc}"
                    )
                pending.clear()
                break
            if not done:
                continue
            ref = done[0]
            slot_index = pending.pop(ref)
            completed_close_refs.add(ref)
            try:
                state = ray.get(ref)
                if (
                    not isinstance(state, Mapping)
                    or int(state.get("slot_index", -1)) != slot_index
                    or state.get("closed") is not True
                    or state.get("supervisor_closure_proven") is not True
                    or state.get("starting_token") is not None
                    or state.get("active_token") is not None
                    or state.get("waiting_token") is not None
                ):
                    raise RuntimeError(f"invalid close acknowledgement {state!r}")
            except BaseException as exc:
                failures.append(
                    f"slot {slot_index}: {type(exc).__name__}: {exc}"
                )
        for slot_index in pending.values():
            failures.append(
                f"slot {slot_index}: close exceeded shared "
                f"{DEFAULT_POOL_CLOSE_TIMEOUT_SECONDS:g}s deadline"
            )

        # Cancel every submitted operation and close ref, including blackholes,
        # before fail-stopping every actor.  A failed acknowledgement remains an
        # explicit disposal error even when ray.kill succeeds.
        unfinished_close_refs = tuple(
            ref for ref in close_by_ref if ref not in completed_close_refs
        )
        for ref in (*operation_refs, *unfinished_close_refs):
            try:
                ray.cancel(ref, force=False, recursive=True)
            except Exception as exc:
                failures.append(
                    f"ref cancel failed: {type(exc).__name__}: {exc}"
                )
        for slot_index, actor in enumerate(self._actors):
            try:
                ray.kill(actor, no_restart=True)
            except Exception as exc:
                failures.append(
                    f"slot {slot_index} actor kill failed: {type(exc).__name__}: {exc}"
                )

        self._runtime_offers_by_token.clear()
        self._runtime_token_by_logical_child.clear()
        shutil.rmtree(self.runtime_root, ignore_errors=True)
        self._terminal_close_failures = tuple(failures)
        self._closure_proven = not failures
        self._closed = True
        return failures

    def assert_quiescent(self) -> None:
        """Fail unless no verifier process or source ownership can affect training."""

        if self._closed:
            raise GPUPhasedVerifierError("cannot prove quiescence after pool close")
        if self._runtime_offers_by_token:
            raise GPUPhasedVerifierError(
                "phased verifier is not quiescent: unacknowledged runtime ownership "
                + ", ".join(sorted(self._runtime_offers_by_token))
            )
        if self._unproven_attempt_closures:
            details = "; ".join(
                f"{key}:{value}"
                for key, value in sorted(self._unproven_attempt_closures.items())
            )
            raise GPUPhasedVerifierError(
                "phased verifier is not quiescent: attempt closure was not proven: "
                + details
            )
        if self._unproven_actor_states:
            details = "; ".join(
                f"slot {slot}:{reason}"
                for slot, reason in sorted(self._unproven_actor_states.items())
            )
            raise GPUPhasedVerifierError(
                "phased verifier is not quiescent: actor state was not proven: "
                + details
            )
        unproven_quarantined_slots = set(self._quarantined_slots).difference(
            self._terminally_closed_quarantined_slots
        )
        if unproven_quarantined_slots:
            raise GPUPhasedVerifierError(
                "phased verifier is not quiescent: quarantined slot closure was "
                "not proven: "
                + ", ".join(map(str, sorted(unproven_quarantined_slots)))
            )
        healthy_slots = self._available_slot_indices()
        refs = [self._actors[index].lifecycle_state.remote() for index in healthy_slots]
        try:
            states = ray.get(refs, timeout=15.0) if refs else []
        except BaseException as exc:
            reason = f"actor lifecycle query failed: {type(exc).__name__}: {exc}"
            for slot_index in healthy_slots:
                self._unproven_actor_states.setdefault(slot_index, reason)
                self._quarantine_slot(slot_index, reason)
            raise GPUPhasedVerifierError(
                "phased verifier actor quiescence could not be proven: " + reason
            ) from exc
        if len(states) != len(healthy_slots):
            for slot_index in healthy_slots:
                self._unproven_actor_states.setdefault(
                    slot_index,
                    "lifecycle query returned wrong cardinality",
                )
            raise GPUPhasedVerifierError(
                "phased verifier actor quiescence query returned wrong cardinality"
            )
        violations = []
        for expected_slot, state in zip(healthy_slots, states, strict=True):
            if int(state.get("slot_index", -1)) != expected_slot:
                self._unproven_actor_states.setdefault(
                    expected_slot,
                    "lifecycle identity mismatch",
                )
                violations.append(f"slot {expected_slot}: identity mismatch")
                continue
            live_fields = {
                key: state.get(key)
                for key in (
                    "starting_token",
                    "active_token",
                    "waiting_token",
                    "runtime_offer_token",
                )
                if state.get(key) is not None
            }
            if live_fields:
                self._unproven_actor_states.setdefault(
                    expected_slot,
                    f"live verifier state {live_fields}",
                )
                violations.append(f"slot {expected_slot}: {live_fields}")
        if violations:
            raise GPUPhasedVerifierError(
                "phased verifier is not quiescent: " + "; ".join(violations)
            )

    def _validate_requests(self, requests: Sequence[GPUVerifierRequest]) -> None:
        keys = [request.identity.attempt_key for request in requests]
        if len(set(keys)) != len(keys):
            raise GPUVerifierContractError("dispatch contains duplicate verifier attempt identities")

    def _record_runtime_offer(self, outcome: GPUVerifierOutcome) -> None:
        if outcome.ownership_token is None:
            return
        token = outcome.ownership_token
        path = Path(outcome.source_runtime_environment_path or "")
        source_root = Path(outcome.source_runtime_root or "")
        if path.name != token or path.parent != source_root:
            raise GPUVerifierContractError("actor runtime ownership path/token mismatch")
        if not path.is_dir():
            raise GPUVerifierContractError("actor runtime ownership directory is missing")
        expected_root = Path(str(self.descriptions[outcome.slot_index]["source_runtime_root"]))
        if source_root != expected_root:
            raise GPUVerifierContractError("actor runtime ownership root mismatch")
        prior = self._runtime_offers_by_token.get(token)
        offer = _PoolRuntimeOffer(
            slot_index=outcome.slot_index,
            identity=outcome.identity,
            ownership_token=token,
            path=path,
            source_root=source_root,
        )
        if prior is not None and prior != offer:
            raise GPUVerifierContractError("duplicate runtime ownership token")
        logical_key = outcome.identity.logical_child_key
        prior_token = self._runtime_token_by_logical_child.get(logical_key)
        if prior_token is not None and prior_token != token:
            raise GPUVerifierContractError("logical child has multiple source-owned runtimes")
        self._runtime_offers_by_token[token] = offer
        self._runtime_token_by_logical_child[logical_key] = token

    def _validate_outcome_binding(
        self,
        outcome: GPUVerifierOutcome,
        *,
        request: GPUVerifierRequest,
        slot_index: int,
        expected_supervisor_token: str | None = None,
    ) -> None:
        if outcome.identity != request.identity:
            raise GPUVerifierContractError("actor outcome identity mismatch")
        if outcome.slot_index != slot_index:
            raise GPUVerifierContractError("actor outcome slot mismatch")
        if outcome.request_payload_sha256 != request.payload_sha256:
            raise GPUVerifierContractError("actor outcome request payload SHA mismatch")
        if outcome.retryable and not (
            outcome.is_infra_failure
            and _supervisor_proves_closed(
                outcome.supervisor,
                expected_token=expected_supervisor_token,
            )
        ):
            raise GPUVerifierContractError(
                "actor marked an attempt retryable without proven supervisor closure"
            )
        synthetic_infra = (
            outcome.is_infra_failure
            and not outcome.ray_gpu_id
            and not outcome.cuda_visible_devices
        )
        if synthetic_infra:
            return
        description = self.descriptions[slot_index]
        if outcome.ray_gpu_id != str(description["ray_gpu_id"]):
            raise GPUVerifierContractError("actor outcome Ray GPU identity mismatch")
        if outcome.cuda_visible_devices != str(description["cuda_visible_devices"]):
            raise GPUVerifierContractError("actor outcome CUDA binding mismatch")

    def _discard_superseded_runtimes(self, requests: Sequence[GPUVerifierRequest]) -> None:
        retry_requests: dict[str, GPUVerifierRequest] = {}
        for request in requests:
            if request.identity.retry_index <= 0:
                continue
            key = request.identity.logical_child_key
            prior_request = retry_requests.get(key)
            if prior_request is not None and prior_request.identity.retry_index != request.identity.retry_index:
                raise GPUVerifierContractError("dispatch contains multiple retry generations for one child")
            retry_requests[key] = request
        for logical_key, request in retry_requests.items():
            token = self._runtime_token_by_logical_child.get(logical_key)
            if token is None:
                continue
            offer = self._runtime_offers_by_token[token]
            if request.identity.retry_index <= offer.identity.retry_index:
                raise GPUVerifierContractError("retry does not supersede the source-owned attempt")
            quarantine_reason: str | None = None
            try:
                acknowledgement = ray.get(
                    self._actors[offer.slot_index].discard_superseded_runtime.remote(
                        logical_key,
                        request.identity.retry_index,
                    ),
                    timeout=15.0,
                )
                if (
                    not isinstance(acknowledgement, Mapping)
                    or int(acknowledgement.get("slot_index", -1))
                    != offer.slot_index
                    or acknowledgement.get("discarded") is not True
                    or acknowledgement.get("ownership_token")
                    != offer.ownership_token
                    or VerifierAttemptIdentity.from_dict(
                        acknowledgement.get("identity") or {}
                    )
                    != offer.identity
                ):
                    raise RuntimeError(
                        "invalid superseded runtime discard acknowledgement"
                    )
            except BaseException as exc:
                # A dead actor cannot clean its registry, but all actors and the
                # manager are hard-pinned to the same node.  Fall back only to
                # this already-validated, token-addressed source directory.
                quarantine_reason = (
                    "runtime discard RPC failed: "
                    f"{type(exc).__name__}: {exc}"
                )
                shutil.rmtree(offer.path, ignore_errors=True)
            if offer.path.exists():
                raise GPUPhasedVerifierError(
                    f"could not discard superseded runtime {offer.ownership_token}"
                )
            self._runtime_offers_by_token.pop(token, None)
            self._runtime_token_by_logical_child.pop(logical_key, None)
            if quarantine_reason is not None:
                self._quarantine_slot(
                    offer.slot_index,
                    quarantine_reason,
                    terminal_closure_proven=True,
                )

    def relinquish_runtime(
        self,
        identity: VerifierAttemptIdentity,
        ownership_token: str,
    ) -> bool:
        """Confirm an evaluator rename and clear only the source registry."""

        prior = self._relinquished_runtime_tokens.get(ownership_token)
        if prior is not None:
            return prior == identity
        offer = self._runtime_offers_by_token.get(ownership_token)
        if offer is None or offer.identity != identity:
            return False
        if offer.path.exists():
            return False
        quarantine_reason: str | None = None
        try:
            relinquished = bool(
                ray.get(
                    self._actors[offer.slot_index].relinquish_runtime.remote(
                        asdict(identity), ownership_token
                    ),
                    timeout=15.0,
                )
            )
        except BaseException as exc:
            # If the actor died after the manager's atomic rename, ownership is
            # nevertheless transferred.  A still-present source directory is
            # the fail-closed distinction.
            quarantine_reason = (
                "runtime relinquish RPC failed: "
                f"{type(exc).__name__}: {exc}"
            )
            relinquished = not offer.path.exists()
        if not relinquished:
            return False
        self._runtime_offers_by_token.pop(ownership_token, None)
        self._runtime_token_by_logical_child.pop(identity.logical_child_key, None)
        self._relinquished_runtime_tokens[ownership_token] = identity
        if quarantine_reason is not None:
            self._quarantine_slot(
                offer.slot_index,
                quarantine_reason,
                terminal_closure_proven=True,
            )
        return True

    def _assert_runtime_relinquished(
        self,
        request: GPUVerifierRequest,
        outcome: GPUVerifierOutcome,
    ) -> None:
        """Prove that a completion callback transferred source ownership."""

        logical_key = request.identity.logical_child_key
        token = outcome.ownership_token
        violations: list[str] = []
        if token is not None and token in self._runtime_offers_by_token:
            violations.append("ownership token remains registered")
        if logical_key in self._runtime_token_by_logical_child:
            violations.append("logical child remains registered")
        source_path = outcome.source_runtime_environment_path
        if source_path is not None and Path(source_path).exists():
            violations.append("source runtime directory still exists")
        if violations:
            raise GPUVerifierContractError(
                "final outcome callback did not relinquish runtime ownership: "
                + "; ".join(violations)
            )

    def _raise_after_closing(
        self,
        error: BaseException,
        *,
        operation_refs: Sequence[Any],
    ) -> NoReturn:
        """Fail-stop the pool before surfacing a terminal dispatch error."""

        failures = self._close_actor_set(operation_refs=operation_refs)
        if failures:
            raise GPUPhasedVerifierError(
                f"{error}; verifier closure could not be proven: "
                + "; ".join(failures)
            ) from error
        raise error

    def dispatch(
        self,
        requests: Sequence[GPUVerifierRequest],
        *,
        on_final_outcome: Callable[
            [int, GPUVerifierRequest, GPUVerifierOutcome],
            None,
        ],
        cancellation_requested: Callable[[], bool] | None = None,
    ) -> list[GPUVerifierOutcome]:
        """Verify a full batch with work-conserving slot refill.

        The callback is the synchronous ownership-transfer boundary.  It is
        called for final outcomes, including closed evaluator infrastructure
        failures after the permitted retry, after the pool has validated and
        registered any source runtime offer.  It must adopt that runtime and
        call :meth:`relinquish_runtime` before returning.  Missing actor terminal
        results, unproven closure, and ownership violations remain fatal.
        """

        if ray is None:
            raise GPUPhasedVerifierError("Ray is unavailable")
        if self._closed:
            raise GPUPhasedVerifierError("phased verifier pool is closed")
        if self._dispatch_active:
            raise GPUPhasedVerifierError("phased verifier dispatch is already active")
        if not callable(on_final_outcome):
            raise TypeError("on_final_outcome must be callable")

        requests = tuple(requests)
        self._validate_requests(requests)
        self._raise_if_operation_canceled(
            cancellation_requested,
            operation="phased verifier dispatch",
            refs=(),
        )
        if not requests:
            return []

        queue: deque[tuple[int, GPUVerifierRequest]] = deque(
            enumerate(requests)
        )
        pending_start: dict[Any, _PendingStart] = {}
        pending_wait: dict[Any, _PendingWait] = {}
        extra_operation_refs: set[Any] = set()
        outcomes: dict[int, GPUVerifierOutcome] = {}
        unique_started: set[int] = set()
        healthy_slots: set[int] = set()
        self._dispatch_active = True

        def operation_refs() -> tuple[Any, ...]:
            return tuple(
                (*pending_start.keys(), *pending_wait.keys(), *extra_operation_refs)
            )

        def ordered_completed() -> tuple[GPUVerifierOutcome, ...]:
            return tuple(outcomes[index] for index in sorted(outcomes))

        def terminal_error(message: str) -> GPUVerifierContractError:
            return GPUVerifierContractError(
                message,
                completed=ordered_completed(),
            )

        def submit_next(slot_index: int) -> None:
            if slot_index not in healthy_slots or not queue:
                return
            if any(
                item.slot_index == slot_index
                for item in (*pending_start.values(), *pending_wait.values())
            ):
                raise terminal_error(
                    f"slot {slot_index} received overlapping verifier requests"
                )
            request_index, request = queue.popleft()
            try:
                ref = self._actors[slot_index].start.remote(
                    request.to_dict(),
                    None,
                    None,
                )
            except BaseException as exc:
                self._mark_unproven_closure(
                    request,
                    f"verifier actor start submission failed: {type(exc).__name__}: {exc}",
                )
                raise GPUPhasedVerifierError(
                    "verifier actor start submission failed for "
                    f"{request.identity.attempt_key}: {type(exc).__name__}: {exc}"
                ) from exc
            unique_started.add(request_index)
            pending_start[ref] = _PendingStart(
                slot_index=slot_index,
                request_index=request_index,
                request=request,
                submitted_at=time.monotonic(),
            )

        def refill_available_slots() -> None:
            occupied_slots = {
                item.slot_index
                for item in (*pending_start.values(), *pending_wait.values())
            }
            for slot_index in sorted(healthy_slots - occupied_slots):
                if not queue:
                    break
                submit_next(slot_index)

        def process_outcome(
            item: _PendingWait,
            outcome: GPUVerifierOutcome,
            *,
            actor_outcome_observed: bool = True,
        ) -> None:
            self._validate_outcome_binding(
                outcome,
                request=item.request,
                slot_index=item.slot_index,
                expected_supervisor_token=item.started.token,
            )
            if actor_outcome_observed and (
                not outcome.ray_gpu_id or not outcome.cuda_visible_devices
            ):
                raise terminal_error("actor terminal outcome omitted GPU binding")
            closure_proven = _supervisor_proves_closed(
                outcome.supervisor,
                expected_token=item.started.token,
            )
            self._record_attempt_closure(
                item.request,
                outcome,
                expected_token=item.started.token,
            )
            if not closure_proven:
                raise terminal_error(
                    "phased verifier supervisor closure was not proven for "
                    f"{item.request.identity.attempt_key}"
                )

            self._record_runtime_offer(outcome)

            if outcome.is_infra_failure:
                can_retry = (
                    outcome.retryable
                    and item.request.identity.retry_index == 0
                )
                if not actor_outcome_observed or item.request.mode != "run":
                    suffix = (
                        "after retry"
                        if item.request.identity.retry_index > 0
                        else "without a permitted retry"
                    )
                    raise terminal_error(
                        "phased verifier infrastructure failure "
                        f"{suffix}: {item.request.identity.attempt_key}:"
                        f"{outcome.infra_error}"
                    )

                if can_retry:
                    retry_request = replace(
                        item.request,
                        identity=replace(
                            item.request.identity,
                            retry_index=1,
                        ),
                    )
                    self._discard_superseded_runtimes((retry_request,))
                    healthy_slots.difference_update(self._quarantined_slots)
                    self._assert_runtime_relinquished(retry_request, outcome)
                    queue.appendleft((item.request_index, retry_request))
                    logger.info(
                        "GPU_PHASED rollout_id=%s stage=verifier_retry "
                        "original_index=%s retry_index=%s slot=%s",
                        item.request.identity.rollout_id,
                        item.request_index,
                        retry_request.identity.retry_index,
                        item.slot_index,
                    )
                    if not healthy_slots:
                        raise terminal_error(
                            "phased verifier retry had no healthy slot"
                        )
                    refill_available_slots()
                    return

            on_final_outcome(item.request_index, item.request, outcome)
            self._assert_runtime_relinquished(item.request, outcome)
            outcomes[item.request_index] = outcome

            # Do not interrupt the short ownership transaction above.  The
            # cancellation check is the boundary before any replacement starts.
            self._raise_if_operation_canceled(
                cancellation_requested,
                operation="phased verifier dispatch",
                refs=operation_refs(),
            )
            healthy_slots.difference_update(self._quarantined_slots)
            refill_available_slots()
            logger.info(
                "GPU_PHASED rollout_id=%s stage=verifier_progress "
                "completed=%s total=%s unique_started=%s active=%s "
                "queued=%s slot=%s",
                item.request.identity.rollout_id,
                len(outcomes),
                len(requests),
                len(unique_started),
                len(pending_start) + len(pending_wait),
                len(queue),
                item.slot_index,
            )

        try:
            self._discard_superseded_runtimes(requests)
            healthy_slots.update(self._available_slot_indices())
            if not healthy_slots:
                raise GPUPhasedVerifierError(
                    "phased verifier dispatch has no healthy slot"
                )

            refill_available_slots()

            while pending_start or pending_wait or queue:
                refs = operation_refs()
                self._raise_if_operation_canceled(
                    cancellation_requested,
                    operation="phased verifier dispatch",
                    refs=refs,
                )
                if not refs:
                    raise terminal_error(
                        "no healthy phased verifier actor remained for queued work"
                    )

                wait_deadline = min(
                    [item.submitted_at + 30.0 for item in pending_start.values()]
                    + [item.deadline for item in pending_wait.values()]
                )
                timeout = max(
                    0.0,
                    min(
                        GPU_PHASED_CANCELLATION_POLL_SECONDS,
                        wait_deadline - time.monotonic(),
                    ),
                )
                try:
                    done, _ = ray.wait(
                        list(refs),
                        num_returns=1,
                        timeout=timeout,
                    )
                except BaseException as exc:
                    raise GPUPhasedVerifierError(
                        f"Ray wait failed: {type(exc).__name__}: {exc}"
                    ) from exc

                if done:
                    ref = done[0]
                    if ref in pending_start:
                        item = pending_start.pop(ref)
                        try:
                            started = SupervisorStarted.from_dict(ray.get(ref))
                        except BaseException as exc:
                            message = (
                                "verifier actor start failed: "
                                f"{type(exc).__name__}: {exc}"
                            )
                            self._mark_unproven_closure(item.request, message)
                            raise GPUPhasedVerifierError(
                                f"{message} for {item.request.identity.attempt_key}"
                            ) from exc
                        if started.identity != item.request.identity:
                            self._mark_unproven_closure(
                                item.request,
                                "actor start identity mismatch",
                            )
                            raise terminal_error(
                                "actor start identity mismatch"
                            )
                        try:
                            wait_ref = self._actors[item.slot_index].wait.remote(
                                started.token
                            )
                        except BaseException as exc:
                            cleanup_error = _best_effort_cleanup(started)
                            outcome = _infra_outcome(
                                item.request,
                                slot_index=item.slot_index,
                                message=(
                                    "verifier actor wait submission failed: "
                                    f"{type(exc).__name__}: {exc}"
                                    + (
                                        f"; {cleanup_error}"
                                        if cleanup_error
                                        else ""
                                    )
                                ),
                                started=started,
                                retryable=False,
                            )
                            process_outcome(
                                _PendingWait(
                                    slot_index=item.slot_index,
                                    request_index=item.request_index,
                                    request=item.request,
                                    started=started,
                                    deadline=time.monotonic(),
                                ),
                                outcome,
                                actor_outcome_observed=False,
                            )
                            continue
                        pending_wait[wait_ref] = _PendingWait(
                            slot_index=item.slot_index,
                            request_index=item.request_index,
                            request=item.request,
                            started=started,
                            deadline=(
                                time.monotonic()
                                + self.per_attempt_watchdog_seconds
                            ),
                        )
                        continue

                    item = pending_wait.pop(ref)
                    actor_outcome_observed = False
                    try:
                        outcome = GPUVerifierOutcome.from_dict(ray.get(ref))
                        actor_outcome_observed = True
                    except BaseException as exc:
                        cleanup_error = _best_effort_cleanup(item.started)
                        outcome = _infra_outcome(
                            item.request,
                            slot_index=item.slot_index,
                            message=(
                                "verifier actor wait failed: "
                                f"{type(exc).__name__}: {exc}"
                                + (
                                    f"; {cleanup_error}"
                                    if cleanup_error
                                    else ""
                                )
                            ),
                            started=item.started,
                            retryable=False,
                        )
                    process_outcome(
                        item, outcome,
                        actor_outcome_observed=actor_outcome_observed,
                    )
                    continue

                now = time.monotonic()
                expired_starts = [
                    (ref, item)
                    for ref, item in pending_start.items()
                    if now >= item.submitted_at + 30.0
                ]
                if expired_starts:
                    ref, item = expired_starts[0]
                    self._mark_unproven_closure(
                        item.request,
                        "verifier actor start exceeded 30 seconds",
                    )
                    raise GPUPhasedVerifierError(
                        "verifier actor start exceeded 30 seconds for "
                        f"{item.request.identity.attempt_key}"
                    )

                expired_waits = [
                    (ref, item)
                    for ref, item in pending_wait.items()
                    if now >= item.deadline
                ]
                if expired_waits:
                    ref, item = expired_waits[0]
                    pending_wait.pop(ref, None)
                    extra_operation_refs.add(ref)
                    cleanup_error = _best_effort_cleanup(item.started)
                    wait_outcome_observed = False
                    try:
                        outcome = GPUVerifierOutcome.from_dict(
                            ray.get(ref, timeout=15.0)
                        )
                    except BaseException as exc:
                        outcome = _infra_outcome(
                            item.request,
                            slot_index=item.slot_index,
                            message=(
                                "manager watchdog expired and actor wait did not "
                                "return a terminal outcome: "
                                f"{type(exc).__name__}: {exc}"
                                + (
                                    f"; {cleanup_error}"
                                    if cleanup_error
                                    else ""
                                )
                            ),
                            started=item.started,
                            # A closed external supervisor is insufficient here:
                            # the Ray actor wait task may still be postprocessing
                            # and publishing a runtime offer.  Without the actual
                            # wait result, fail this rollout and let unified close
                            # prove actor-task termination before any commit.
                            retryable=False,
                        )
                    else:
                        wait_outcome_observed = True
                        extra_operation_refs.discard(ref)
                        self._validate_outcome_binding(
                            outcome,
                            request=item.request,
                            slot_index=item.slot_index,
                            expected_supervisor_token=item.started.token,
                        )
                        outcome = replace(
                            outcome,
                            status="infra_failure",
                            infra_error=(
                                outcome.infra_error
                                or "manager watchdog expired"
                            ),
                            retryable=_supervisor_proves_closed(
                                outcome.supervisor,
                                expected_token=item.started.token,
                            ),
                        )
                    if wait_outcome_observed and outcome.retryable:
                        healthy_slots.discard(item.slot_index)
                    process_outcome(
                        item, outcome,
                        actor_outcome_observed=wait_outcome_observed,
                    )
                    if wait_outcome_observed and outcome.retryable:
                        # process_outcome has transferred the final runtime or
                        # discarded it before queuing a retry on another slot.
                        self._quarantine_slot(
                            item.slot_index,
                            "manager watchdog expired",
                            terminal_closure_proven=True,
                        )
                    if ref in extra_operation_refs:
                        try:
                            ray.cancel(ref, force=False, recursive=True)
                        except BaseException as exc:
                            raise GPUPhasedVerifierError(
                                "timed-out verifier wait ref could not be canceled: "
                                f"{type(exc).__name__}: {exc}"
                            ) from exc
                        else:
                            extra_operation_refs.discard(ref)

            if (
                len(outcomes) != len(requests)
                or set(outcomes) != set(range(len(requests)))
            ):
                raise terminal_error(
                    "dispatch did not close every request identity"
                )
            self._raise_if_operation_canceled(
                cancellation_requested,
                operation="phased verifier dispatch",
                refs=(),
            )
            return [outcomes[index] for index in range(len(requests))]
        except BaseException as exc:
            if self._closed:
                raise
            self._raise_after_closing(
                exc,
                operation_refs=operation_refs(),
            )
        finally:
            self._dispatch_active = False

    def canary(
        self,
        *,
        rollout_id: int,
        problem_id: str,
        target_id: str,
        worker_timeout_seconds: int = DEFAULT_WORKER_TIMEOUT_SECONDS,
        cancellation_requested: Callable[[], bool] | None = None,
    ) -> list[GPUVerifierOutcome]:
        if self._runtime_offers_by_token:
            raise GPUPhasedVerifierError(
                "canary requires an empty runtime ownership registry"
            )
        self._raise_if_operation_canceled(
            cancellation_requested,
            operation="phased verifier canary",
            refs=(),
        )
        payload_sha = canonical_preflight_payload_sha256(problem_id=problem_id, target_id=target_id)
        requests = [
            GPUVerifierRequest(
                identity=VerifierAttemptIdentity(
                    rollout_id=rollout_id,
                    child_attempt_id=f"gpu-preflight-canary-slot-{slot_index}",
                    child_id=f"gpu-preflight-canary-slot-{slot_index}",
                    code_sha256=payload_sha,
                ),
                problem_id=problem_id,
                target_id=target_id,
                mode="preflight",
                worker_timeout_seconds=worker_timeout_seconds,
            )
            for slot_index in range(len(self._actors))
        ]
        # The manager creates this file only after every supervisor has
        # published its armed ledger.  Unlike a future timestamp, this remains
        # a real barrier even when actor startup is slow.
        gate_path = self.runtime_root / f".canary_gate_{uuid.uuid4().hex}.json"
        start_refs = [
            actor.start.remote(request.to_dict(), None, str(gate_path))
            for actor, request in zip(self._actors, requests, strict=True)
        ]
        started_by_slot: dict[int, SupervisorStarted] = {}
        start_failures: list[str] = []
        identity_error: str | None = None
        pending_starts = {
            ref: (slot_index, request, time.monotonic())
            for slot_index, (request, ref) in enumerate(
                zip(requests, start_refs, strict=True)
            )
        }
        while pending_starts:
            self._raise_if_operation_canceled(
                cancellation_requested,
                operation="phased verifier canary",
                refs=tuple(pending_starts),
            )
            nearest_deadline = min(
                submitted_at + 30.0
                for _slot_index, _request, submitted_at in pending_starts.values()
            )
            timeout = max(
                0.0,
                min(
                    GPU_PHASED_CANCELLATION_POLL_SECONDS,
                    nearest_deadline - time.monotonic(),
                ),
            )
            try:
                done, _ = ray.wait(
                    list(pending_starts),
                    num_returns=1,
                    timeout=timeout,
                )
            except BaseException as exc:
                for ref, (slot_index, _request, _submitted_at) in tuple(
                    pending_starts.items()
                ):
                    try:
                        ray.cancel(ref, force=False, recursive=True)
                    except Exception:
                        pass
                    start_failures.append(
                        f"slot {slot_index}: {type(exc).__name__}: {exc}"
                    )
                pending_starts.clear()
                break
            if done:
                ref = done[0]
                slot_index, request, _submitted_at = pending_starts.pop(ref)
                try:
                    item = SupervisorStarted.from_dict(ray.get(ref))
                except BaseException as exc:
                    start_failures.append(
                        f"slot {slot_index}: {type(exc).__name__}: {exc}"
                    )
                    continue
                if item.identity != request.identity:
                    identity_error = (
                        f"canary start identity mismatch on slot {slot_index}"
                    )
                started_by_slot[slot_index] = item
                continue

            now = time.monotonic()
            for ref, (slot_index, _request, submitted_at) in tuple(
                pending_starts.items()
            ):
                if now < submitted_at + 30.0:
                    continue
                pending_starts.pop(ref, None)
                try:
                    ray.cancel(ref, force=False, recursive=True)
                except Exception:
                    pass
                start_failures.append(
                    f"slot {slot_index}: TimeoutError: canary actor start exceeded 30 seconds"
                )

        self._raise_if_operation_canceled(
            cancellation_requested,
            operation="phased verifier canary",
            refs=tuple(start_refs),
        )
        _atomic_write_json(
            gate_path,
            {
                "schema_version": GPU_PHASED_CANARY_SCHEMA,
                "payload_sha256": payload_sha,
                "armed_slots": sorted(started_by_slot),
            },
        )
        wait_refs = {
            slot_index: self._actors[slot_index].wait.remote(item.token)
            for slot_index, item in started_by_slot.items()
        }
        outcomes_by_slot: dict[int, GPUVerifierOutcome] = {}
        wait_deadlines = {
            slot_index: time.monotonic() + self.per_attempt_watchdog_seconds
            for slot_index in started_by_slot
        }
        pending_waits = {
            ref: slot_index for slot_index, ref in wait_refs.items()
        }

        def finish_wait(
            slot_index: int,
            item: SupervisorStarted,
            ref: Any,
            *,
            timed_out: bool = False,
        ) -> None:
            request = requests[slot_index]
            try:
                if timed_out:
                    raise TimeoutError("canary manager watchdog expired")
                raw = ray.get(ref)
                outcome = GPUVerifierOutcome.from_dict(raw)
            except BaseException as exc:
                cleanup_error = _best_effort_cleanup(item)
                outcome = _infra_outcome(
                    request,
                    slot_index=slot_index,
                    message=(
                        f"canary wait failed: {type(exc).__name__}: {exc}"
                        + (f"; {cleanup_error}" if cleanup_error else "")
                    ),
                    started=item,
                )
                try:
                    ray.get(self._actors[slot_index].cleanup.remote(item.token), timeout=15.0)
                    ray.get(self._actors[slot_index].wait.remote(item.token), timeout=15.0)
                except Exception:
                    pass
            # Canary attempts use the same fail-closed supervisor contract as
            # normal verifier attempts.  A syntactically plausible ``exited``
            # ledger is insufficient: schema, token, exit timestamp, and an
            # empty descendant set must all be proven before this slot can be
            # considered reusable or the rollout can proceed.
            self._record_attempt_closure(
                request,
                outcome,
                expected_token=item.token,
            )
            closure_proven = _supervisor_proves_closed(
                outcome.supervisor,
                expected_token=item.token,
            )
            if not closure_proven:
                self._quarantine_slot(
                    slot_index,
                    outcome.infra_error
                    or "canary supervisor closure was not strictly proven",
                )
            # Canary attempts are never adoption inputs.  Once the supervisor
            # is gone/closed, remove any scratch left by a failed actor wait.
            if closure_proven or not process_identity_matches(
                item.supervisor_pid,
                item.supervisor_start_time_ticks,
            ):
                shutil.rmtree(item.attempt_dir, ignore_errors=True)
            outcomes_by_slot[slot_index] = outcome

        while pending_waits:
            operation_refs = tuple((*start_refs, *wait_refs.values()))
            self._raise_if_operation_canceled(
                cancellation_requested,
                operation="phased verifier canary",
                refs=operation_refs,
            )
            nearest_deadline = min(
                wait_deadlines[slot_index]
                for slot_index in pending_waits.values()
            )
            timeout = max(
                0.0,
                min(
                    GPU_PHASED_CANCELLATION_POLL_SECONDS,
                    nearest_deadline - time.monotonic(),
                ),
            )
            try:
                done, _ = ray.wait(
                    list(pending_waits),
                    num_returns=1,
                    timeout=timeout,
                )
            except BaseException as exc:
                for ref, slot_index in tuple(pending_waits.items()):
                    try:
                        ray.cancel(ref, force=False, recursive=True)
                    except Exception:
                        pass
                    finish_wait(
                        slot_index,
                        started_by_slot[slot_index],
                        ref,
                        timed_out=True,
                    )
                pending_waits.clear()
                start_failures.append(
                    f"canary Ray wait failed: {type(exc).__name__}: {exc}"
                )
                break
            if done:
                ref = done[0]
                slot_index = pending_waits.pop(ref)
                finish_wait(slot_index, started_by_slot[slot_index], ref)
                continue

            now = time.monotonic()
            for ref, slot_index in tuple(pending_waits.items()):
                if now < wait_deadlines[slot_index]:
                    continue
                pending_waits.pop(ref, None)
                try:
                    ray.cancel(ref, force=False, recursive=True)
                except Exception:
                    pass
                finish_wait(
                    slot_index,
                    started_by_slot[slot_index],
                    ref,
                    timed_out=True,
                )

        self._raise_if_operation_canceled(
            cancellation_requested,
            operation="phased verifier canary",
            refs=tuple((*start_refs, *wait_refs.values())),
        )
        gate_path.unlink(missing_ok=True)
        if identity_error is not None:
            self.close()
            raise GPUVerifierContractError(
                identity_error,
                completed=tuple(outcomes_by_slot.values()),
            )
        if start_failures:
            self.close()
            raise GPUPhasedVerifierError(
                "canary start failed after cleaning all started slots: " + "; ".join(start_failures)
            )
        outcomes = [outcomes_by_slot[index] for index in range(len(self._actors))]
        failures = []
        for outcome in outcomes:
            if not 0 <= outcome.slot_index < len(requests):
                self.close()
                raise GPUVerifierContractError(
                    "canary outcome slot is out of range",
                    completed=tuple(outcomes),
                )
            try:
                self._validate_outcome_binding(
                    outcome,
                    request=requests[outcome.slot_index],
                    slot_index=outcome.slot_index,
                    expected_supervisor_token=started_by_slot[outcome.slot_index].token,
                )
            except (GPUVerifierContractError, IndexError) as exc:
                self.close()
                raise GPUVerifierContractError(
                    "canary outcome binding mismatch",
                    completed=tuple(outcomes),
                ) from exc
            environment = outcome.payload.get("environment") if isinstance(outcome.payload, Mapping) else None
            descriptor = self.descriptions[outcome.slot_index]
            if (
                outcome.is_infra_failure
                or outcome.status != "preflight_ok"
                or not isinstance(environment, Mapping)
                or len(tuple(environment.get("visible_devices") or ())) != 1
                or not bool(environment.get("gpu_type_match"))
                or outcome.request_payload_sha256 != payload_sha
                or str(environment.get("cuda_visible_devices"))
                != str(descriptor["cuda_visible_devices"])
                or outcome.supervisor is None
                or outcome.supervisor.cuda_visible_devices
                != str(descriptor["cuda_visible_devices"])
                or outcome.source_runtime_environment_path is not None
                or outcome.source_runtime_root is not None
                or outcome.ownership_token is not None
                or not _supervisor_proves_closed(
                    outcome.supervisor,
                    expected_token=started_by_slot[outcome.slot_index].token,
                )
            ):
                failures.append(outcome.identity.attempt_key)
        if failures:
            self.close()
            raise GPUPhasedVerifierError(
                f"{len(self._actors)}-way GPU verifier preflight canary failed: {failures}"
            )
        ray_gpu_ids = {outcome.ray_gpu_id for outcome in outcomes}
        if len(ray_gpu_ids) != len(self._actors):
            self.close()
            raise GPUPhasedVerifierError(
                "canary did not cover "
                f"{len(self._actors)} unique Ray GPUs: {sorted(ray_gpu_ids)}"
            )
        cvds = {outcome.cuda_visible_devices for outcome in outcomes}
        if len(cvds) != len(self._actors):
            self.close()
            raise GPUPhasedVerifierError(
                "canary did not inherit "
                f"{len(self._actors)} unique Ray CUDA bindings: {sorted(cvds)}"
            )
        worker_spawned_ns: list[int] = []
        exited_ns: list[int] = []
        for outcome in outcomes:
            assert outcome.supervisor is not None
            for event in outcome.supervisor.raw.get("events", ()):
                if event.get("phase") == "worker_spawned":
                    worker_spawned_ns.append(int(event["time_ns"]))
            if outcome.supervisor.exited_at_ns is not None:
                exited_ns.append(outcome.supervisor.exited_at_ns)
        if (
            len(worker_spawned_ns) != len(self._actors)
            or len(exited_ns) != len(self._actors)
            or max(worker_spawned_ns) > min(exited_ns)
        ):
            self.close()
            raise GPUPhasedVerifierError(
                f"{len(self._actors)}-way canary workers did not overlap in time"
            )
        if self._runtime_offers_by_token:
            self.close()
            raise GPUPhasedVerifierError("canary left source-owned runtime offers")
        return outcomes

    def close(self) -> None:
        if ray is None:
            return
        if self._closed:
            if self._terminal_close_failures:
                raise GPUPhasedVerifierError(
                    "phased verifier pool close could not prove actor closure: "
                    + "; ".join(self._terminal_close_failures)
                )
            return
        failures = self._close_actor_set()
        if failures:
            raise GPUPhasedVerifierError(
                "phased verifier pool close could not prove actor closure: "
                + "; ".join(failures)
            )


def create_gpu_phased_verifier_pool(
    *,
    pg_layout: tuple[Any, list[int], list[int]],
    expected_slots: int = DEFAULT_SLOT_COUNT,
    per_attempt_watchdog_seconds: float = DEFAULT_MANAGER_WATCHDOG_SECONDS,
    runtime_root: str | Path | None = None,
) -> GPUPhasedVerifierPool:
    return GPUPhasedVerifierPool.create(
        pg_layout=pg_layout,
        expected_slots=expected_slots,
        per_attempt_watchdog_seconds=per_attempt_watchdog_seconds,
        runtime_root=runtime_root,
    )


__all__ = [
    "DEFAULT_ACTOR_CPUS",
    "DEFAULT_ACTOR_GPU_FRACTION",
    "DEFAULT_MANAGER_WATCHDOG_SECONDS",
    "DEFAULT_SLOT_COUNT",
    "DEFAULT_WORKER_TIMEOUT_SECONDS",
    "GPUPhasedVerifierError",
    "GPUPhasedVerifierPool",
    "GPUVerifierContractError",
    "GPUVerifierOutcome",
    "GPUVerifierRequest",
    "SupervisorLedger",
    "SupervisorStarted",
    "VerifierAttemptIdentity",
    "canonical_preflight_payload_sha256",
    "create_gpu_phased_verifier_pool",
]
