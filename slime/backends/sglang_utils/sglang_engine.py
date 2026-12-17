# Modified from the version distributed with ThetaEvolve for Discovery Frontier.
import dataclasses
import ipaddress
import json
import logging
import multiprocessing
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from urllib.parse import quote

import requests
import sglang_router
from packaging.version import parse
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import kill_process_tree
from urllib3.exceptions import NewConnectionError

from slime.backends.sglang_utils.gpu_phased_sglang_guardian import (
    GPU_PHASED_SGLANG_ACTIVATE_GATE_SCHEMA,
    GPU_PHASED_SGLANG_GUARDIAN_LEDGER_SCHEMA,
    GPU_PHASED_SGLANG_PLAN_SCHEMA,
)
from slime.ray.ray_actor import RayActor
from slime.utils.gpu_phased_contract import (
    GPU_PHASED_ENGINE_ACTIVATE_TIMEOUT_SECONDS,
    GPU_PHASED_ENGINE_PREPARE_TIMEOUT_SECONDS,
    GPU_PHASED_ENGINE_WEIGHT_SYNC_TIMEOUT_SECONDS,
)
from slime.utils.http_utils import get_host_info

logger = logging.getLogger(__name__)


def _read_proc_record(pid: int) -> tuple[int, int, int, str] | None:
    """Return ``(pid, ppid, starttime, state)`` from one procfs read."""

    try:
        text = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8")
    except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError):
        return None
    right_paren = text.rfind(")")
    if right_paren < 0:
        return None
    fields = text[right_paren + 2 :].split()
    if len(fields) <= 19:
        return None
    try:
        return int(pid), int(fields[1]), int(fields[19]), fields[0]
    except (TypeError, ValueError):
        return None


def _read_proc_identity(pid: int) -> tuple[int, int, str] | None:
    """Return ``(pid, starttime, state)`` without trusting a reusable PID."""

    record = _read_proc_record(pid)
    if record is None:
        return None
    record_pid, _ppid, start_time_ticks, state = record
    return record_pid, start_time_ticks, state


def _snapshot_process_closure(root_pid: int) -> tuple[dict[str, int], ...]:
    """Freeze the healthy server's initial process closure by PID identity."""

    stats: dict[int, tuple[int, int, int, str]] = {}
    parent_to_children: dict[int, list[int]] = {}
    try:
        proc_entries = tuple(Path("/proc").iterdir())
    except OSError:
        proc_entries = ()
    for entry in proc_entries:
        if not entry.name.isdigit():
            continue
        record = _read_proc_record(int(entry.name))
        if record is None:
            continue
        pid, ppid, _start_time_ticks, _state = record
        stats[pid] = record
        parent_to_children.setdefault(ppid, []).append(pid)

    pending = [int(root_pid)]
    closure: list[dict[str, int]] = []
    seen: set[int] = set()
    while pending:
        pid = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        identity = stats.get(pid)
        if identity is not None and identity[3] != "Z":
            closure.append(
                {"pid": identity[0], "start_time_ticks": identity[2]}
            )
        pending.extend(parent_to_children.get(pid, ()))
    closure.sort(key=lambda item: (item["pid"] != int(root_pid), item["pid"]))
    return tuple(closure)


def _stop_owned_subprocess(process: subprocess.Popen) -> None:
    """Stop and reap a directly owned subprocess after failed initialization."""

    if process.poll() is not None:
        process.wait(timeout=0)
        return
    process.terminate()
    try:
        process.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=2.0)


def _write_private_json(path: Path, payload: dict) -> None:
    encoded = (
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        + "\n"
    ).encode("utf-8")
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
        0o600,
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = -1
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _read_json_diagnostic(path: Path) -> dict | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _read_log_tail(path: Path, *, limit: int = 4000) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return text[-limit:]


def _collect_gpu_phased_guardian_diagnostics(
    *,
    process: subprocess.Popen,
    ledger_path: Path,
    sentinel_ledger_path: Path,
    stdout_path: Path,
    stderr_path: Path,
) -> dict:
    """Snapshot failure evidence before any cleanup mutates or removes it."""

    return {
        "guardian_returncode": process.poll(),
        "guardian_ledger": _read_json_diagnostic(ledger_path),
        "sentinel_ledger": _read_json_diagnostic(sentinel_ledger_path),
        "guardian_stdout_tail": _read_log_tail(stdout_path),
        "guardian_stderr_tail": _read_log_tail(stderr_path),
    }


def _safe_add_exception_note(error: BaseException, note: str) -> None:
    """Attach diagnostics without making cleanup depend on Python 3.11+."""

    try:
        add_note = getattr(error, "add_note", None)
        if callable(add_note):
            add_note(note)
    except BaseException:
        # Exception notes are best-effort diagnostics.  In particular, they
        # must never replace the source error or prevent process cleanup.
        try:
            logger.exception("Failed to attach an exception diagnostic note")
        except BaseException:
            pass


def get_base_gpu_id(args, rank):
    num_gpus = min(args.num_gpus_per_node, args.rollout_num_gpus_per_engine)
    if args.colocate:
        start_index = (rank * num_gpus) % args.num_gpus_per_node
    else:
        num_actor_gpus = 0 if args.debug_rollout_only else args.actor_num_gpus_per_node * args.actor_num_nodes
        start_index = (num_actor_gpus + rank * num_gpus) % args.num_gpus_per_node
        if args.use_critic:
            num_critic_gpus = args.critic_num_gpus_per_node * args.critic_num_nodes
            start_index = (num_actor_gpus + num_critic_gpus + rank * num_gpus) % args.num_gpus_per_node
    return start_index


def _to_local_gpu_id(physical_gpu_id: int | str) -> int:
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not cvd:
        if isinstance(physical_gpu_id, int):
            return physical_gpu_id  # no remapping
        if physical_gpu_id.isdigit():
            return int(physical_gpu_id)
        raise RuntimeError(
            "a UUID GPU identity requires CUDA_VISIBLE_DEVICES for local "
            f"mapping, got {physical_gpu_id!r}"
        )
    tokens = [token.strip() for token in cvd.split(",") if token.strip()]
    if tokens and all(token.startswith("GPU-") for token in tokens):
        # Ray reports the original visible UUID when UUID-valued CVD is in
        # use.  Map that exact identity back to the local CUDA ordinal.  Keep
        # accepting an integer local ordinal for callers that already resolved
        # the placement identity.
        if isinstance(physical_gpu_id, str) and physical_gpu_id in tokens:
            return tokens.index(physical_gpu_id)
        if isinstance(physical_gpu_id, str) and physical_gpu_id.isdigit():
            physical_gpu_id = int(physical_gpu_id)
        if isinstance(physical_gpu_id, int) and 0 <= physical_gpu_id < len(
            tokens
        ):
            return physical_gpu_id
        raise RuntimeError(
            f"GPU id {physical_gpu_id} is not valid under "
            f"CUDA_VISIBLE_DEVICES={cvd}. Expected a local id in "
            f"0..{len(tokens)-1}."
        )
    if not tokens or any(not token.isdigit() for token in tokens):
        raise RuntimeError(
            "CUDA_VISIBLE_DEVICES must contain either numeric GPU ids or "
            f"GPU UUIDs, got {cvd!r}."
        )
    # CUDA_VISIBLE_DEVICES can be like "4,5,6,7".
    visible = [int(token) for token in tokens]
    if isinstance(physical_gpu_id, str):
        if not physical_gpu_id.isdigit():
            raise RuntimeError(
                f"GPU id {physical_gpu_id!r} is not numeric under "
                f"CUDA_VISIBLE_DEVICES={cvd}."
            )
        physical_gpu_id = int(physical_gpu_id)
    # In a remapped process, valid torch device indices are 0..len(visible)-1
    if physical_gpu_id in visible:
        return visible.index(physical_gpu_id)
    # If we're already getting local IDs, allow them
    if 0 <= physical_gpu_id < len(visible):
        return physical_gpu_id
    raise RuntimeError(
        f"GPU id {physical_gpu_id} is not valid under CUDA_VISIBLE_DEVICES={cvd}. "
        f"Expected one of {visible} (physical) or 0..{len(visible)-1} (local)."
    )


def launch_server_process(server_args: ServerArgs) -> multiprocessing.Process:
    from sglang.srt.entrypoints.http_server import launch_server

    if server_args.enable_memory_saver and (
        os.environ.get("SLIME_QWEN38_TMS_PRELOAD") == "1"
        or os.environ.get("SLIME_BRIDGE060_TMS_PRELOAD") == "1"
    ):
        from slime.backends.sglang_utils.qwen38_tms import launch_server

    multiprocessing.set_start_method("spawn", force=True)
    p = multiprocessing.Process(target=launch_server, args=(server_args,))
    p.start()

    if server_args.node_rank != 0:
        return

    _wait_server_healthy(
        base_url=server_args.url(),
        api_key=server_args.api_key,
        is_process_alive=lambda: p.is_alive(),
    )

    return p


def _wait_server_healthy(
    base_url,
    api_key,
    is_process_alive,
    *,
    timeout_seconds: float | None = None,
):
    headers = {
        "Content-Type": "application/json; charset=utf-8",
        "Authorization": f"Bearer {api_key}",
    }

    deadline = (
        None
        if timeout_seconds is None
        else time.monotonic() + max(0.001, float(timeout_seconds))
    )

    def request_kwargs():
        if deadline is None:
            return {}
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Timed out waiting for SGLang server health.")
        return {"timeout": min(5.0, max(0.001, remaining))}

    def bounded_sleep() -> None:
        if deadline is None:
            time.sleep(2)
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Timed out waiting for SGLang server health.")
        time.sleep(min(2.0, remaining))

    with requests.Session() as session:
        while True:
            try:
                response = session.get(
                    f"{base_url}/health_generate",
                    headers=headers,
                    **request_kwargs(),
                )
                if response.status_code == 200:
                    break
            except requests.RequestException:
                pass

            if not is_process_alive():
                raise Exception("Server process terminated unexpectedly.")

            bounded_sleep()

        # use flush_cache to make sure the working queue is empty, so that we can do offload
        while True:
            try:
                response = session.get(
                    f"{base_url}/flush_cache",
                    headers=headers,
                    **request_kwargs(),
                )
                if response.status_code == 200:
                    break

            except requests.RequestException:
                pass

            if not is_process_alive():
                raise Exception("Server process terminated unexpectedly.")

            bounded_sleep()


class SGLangEngine(RayActor):
    def __init__(self, args, rank: int, worker_type: str = "regular", base_gpu_id: int | None = None):
        if getattr(args, "tt_gpu_phased_verifier", False):
            # SGLangEngine runs in its own Ray worker, so the RolloutManager's
            # logging setup does not configure this process.  The phased HPC
            # acceptance contract depends on the guardian-armed INFO marker
            # surviving in Ray/Slurm logs.
            from slime.utils.logging_utils import configure_logger

            configure_logger()
        self.args = args
        self.rank = rank
        self.worker_type = worker_type
        self.base_gpu_id = base_gpu_id

    def init(self, dist_init_addr, port, nccl_port, host=None, disaggregation_bootstrap_port=None):
        self.router_ip = self.args.sglang_router_ip
        self.router_port = self.args.sglang_router_port

        host = host or get_host_info()[1]

        def _format_v6_uri(addr):
            if not addr or addr.startswith("["):
                return addr
            try:
                if ipaddress.ip_address(addr).version == 6:
                    return f"[{addr}]"
            except ValueError:
                pass
            return addr

        host = _format_v6_uri(host)
        ip_part, port_part = dist_init_addr.rsplit(":", 1)
        dist_init_addr = f"{_format_v6_uri(ip_part)}:{port_part}"

        server_args_dict, external_engine_need_check_fields = _compute_server_args(
            self.args,
            self.rank,
            dist_init_addr,
            nccl_port,
            host,
            port,
            self.worker_type,
            disaggregation_bootstrap_port,
            base_gpu_id=self.base_gpu_id,
        )

        self.node_rank = server_args_dict["node_rank"]
        self.server_host = server_args_dict["host"]  # with [] if ipv6
        self.server_port = server_args_dict["port"]

        if self.args.rollout_external:
            self._init_external(server_args_dict, external_engine_need_check_fields=external_engine_need_check_fields)
        else:
            self._init_normal(server_args_dict)

    def _init_external(self, expect_server_args, external_engine_need_check_fields):
        logger.info(f"Use external SGLang engine (rank={self.rank}, expect_server_args={expect_server_args})")

        def _get_actual_server_args():
            response = requests.get(f"http://{self.server_host}:{self.server_port}/get_server_info")
            response.raise_for_status()
            return response.json()

        def _sanity_check_server_args(actual_server_args, expect_server_args):
            for name in external_engine_need_check_fields:
                expect_value = expect_server_args.get(name)
                actual_value = actual_server_args.get(name)
                assert (
                    actual_value == expect_value
                ), f"{name=} {expect_value=} {actual_value=} {expect_server_args=} {actual_server_args=}"

        _wait_server_healthy(
            base_url=f"http://{self.server_host}:{self.server_port}",
            api_key=None,
            is_process_alive=lambda: True,
        )
        actual_server_args = _get_actual_server_args()
        _sanity_check_server_args(actual_server_args, expect_server_args)

    def _init_normal(self, server_args_dict):
        logger.info(f"Launch HttpServerEngineAdapter at: {self.server_host}:{self.server_port}")
        if getattr(self.args, "tt_gpu_phased_verifier", False):
            self._prepare_gpu_phased_guardian(server_args_dict)
            return

        launch_args = dict(server_args_dict)
        launch_host = launch_args.get("host")
        if isinstance(launch_host, str):
            launch_args["host"] = launch_host.strip("[]")
        self.process = launch_server_process(ServerArgs(**launch_args))

        if self.node_rank == 0 and self.router_ip and self.router_port:
            if parse(sglang_router.__version__) <= parse("0.2.1") or self.args.use_slime_router:
                assert (
                    self.worker_type == "regular"
                ), "pd disaggregation is not supported in old router or slime router."
                response = requests.post(
                    f"http://{self.router_ip}:{self.router_port}/add_worker?url=http://{self.server_host}:{self.server_port}"
                )
            else:
                payload = {
                    "url": f"http://{self.server_host}:{self.server_port}",
                    "worker_type": self.worker_type,
                }
                if self.worker_type == "prefill":
                    payload["bootstrap_port"] = server_args_dict["disaggregation_bootstrap_port"]
                response = requests.post(
                    f"http://{self.router_ip}:{self.router_port}/workers",
                    json=payload,
                )
            response.raise_for_status()

    def _prepare_gpu_phased_guardian(self, server_args_dict: dict) -> None:
        """Arm a GPU-cold guardian; SGLang cannot start before activation."""

        if self.args.rollout_external:
            raise RuntimeError("phased SGLang guardian rejects external rollout")
        if hasattr(self, "_gpu_phased_guardian_process"):
            raise RuntimeError("phased SGLang guardian was already prepared")

        prepare_deadline = (
            time.monotonic() + GPU_PHASED_ENGINE_PREPARE_TIMEOUT_SECONDS
        )
        token = uuid.uuid4().hex
        runtime_root = Path(
            tempfile.mkdtemp(prefix=f"gpu_phased_sglang_{self.rank}_", dir="/tmp")
        )
        runtime_root.chmod(0o700)
        gate_path = runtime_root / "activate.gate"
        ledger_path = runtime_root / "guardian_ledger.json"
        sentinel_ledger_path = runtime_root / "server_sentinel_ledger.json"
        plan_path = runtime_root / "server_plan.json"
        stdout_path = runtime_root / "guardian.stdout.log"
        stderr_path = runtime_root / "guardian.stderr.log"
        try:
            _write_private_json(
                plan_path,
                {
                    "schema_version": GPU_PHASED_SGLANG_PLAN_SCHEMA,
                    "token": token,
                    "server_args": dict(server_args_dict),
                },
            )
        except BaseException:
            shutil.rmtree(runtime_root, ignore_errors=True)
            raise

        repo_root = Path(__file__).resolve().parents[3]
        command = [
            sys.executable,
            "-m",
            "slime.backends.sglang_utils.gpu_phased_sglang_guardian",
            "--plan",
            str(plan_path),
            "--gate",
            str(gate_path),
            "--ledger",
            str(ledger_path),
            "--sentinel-ledger",
            str(sentinel_ledger_path),
            "--token",
            token,
            "--expected-parent-pid",
            str(os.getpid()),
            "--prepare-deadline-monotonic",
            repr(prepare_deadline),
        ]
        environment = os.environ.copy()
        python_path_parts = [str(repo_root)]
        if environment.get("PYTHONPATH"):
            python_path_parts.append(environment["PYTHONPATH"])
        environment["PYTHONPATH"] = os.pathsep.join(python_path_parts)
        try:
            with stdout_path.open("wb") as stdout_handle, stderr_path.open(
                "wb"
            ) as stderr_handle:
                process = subprocess.Popen(
                    command,
                    cwd=repo_root,
                    env=environment,
                    stdin=subprocess.DEVNULL,
                    stdout=stdout_handle,
                    stderr=stderr_handle,
                    start_new_session=True,
                )
        except BaseException:
            shutil.rmtree(runtime_root, ignore_errors=True)
            raise

        process_identity = _read_proc_identity(process.pid)
        if process_identity is None or process_identity[2] == "Z":
            diagnostics = _collect_gpu_phased_guardian_diagnostics(
                process=process,
                ledger_path=ledger_path,
                sentinel_ledger_path=sentinel_ledger_path,
                stdout_path=stdout_path,
                stderr_path=stderr_path,
            )
            logger.error(
                "phased SGLang guardian identity unavailable before cleanup: %s",
                json.dumps(diagnostics, sort_keys=True, ensure_ascii=False),
            )
            _stop_owned_subprocess(process)
            shutil.rmtree(runtime_root, ignore_errors=True)
            error = RuntimeError(
                "phased SGLang guardian identity was unavailable"
            )
            _safe_add_exception_note(
                error,
                "pre-cleanup guardian diagnostics: "
                + json.dumps(diagnostics, sort_keys=True, ensure_ascii=False)
            )
            raise error

        ledger = None
        try:
            while time.monotonic() < prepare_deadline:
                if ledger_path.exists():
                    candidate = _read_json_diagnostic(ledger_path)
                    if (
                        candidate is not None
                        and candidate.get("token") == token
                        and candidate.get("phase") == "armed"
                    ):
                        ledger = candidate
                        break
                if process.poll() is not None:
                    break
                time.sleep(0.02)
            if ledger is None:
                raise TimeoutError(
                    "phased SGLang guardian did not arm before its prepare deadline"
                )
            if (
                ledger.get("schema_version")
                != GPU_PHASED_SGLANG_GUARDIAN_LEDGER_SCHEMA
                or int(ledger.get("guardian_pid", -1)) != process.pid
                or int(ledger.get("guardian_start_time_ticks", -1))
                != process_identity[1]
            ):
                raise RuntimeError("phased SGLang guardian ledger identity mismatch")
            sentinel_pid = ledger.get("sentinel_pid")
            sentinel_start_time_ticks = ledger.get(
                "sentinel_start_time_ticks"
            )
            if (
                not isinstance(sentinel_pid, int)
                or sentinel_pid <= 0
                or not isinstance(sentinel_start_time_ticks, int)
                or sentinel_start_time_ticks <= 0
            ):
                raise RuntimeError(
                    "phased SGLang guardian ledger has no sentinel identity"
                )
            sentinel_identity = _read_proc_identity(sentinel_pid)
            if (
                sentinel_identity is None
                or sentinel_identity[1] != sentinel_start_time_ticks
                or sentinel_identity[2] == "Z"
            ):
                raise RuntimeError(
                    "phased SGLang sentinel identity is no longer live"
                )
            if ledger.get("pre_gate_forbidden_modules"):
                raise RuntimeError(
                    "phased SGLang guardian imported forbidden modules before gate"
                )
        except BaseException as exc:
            from openevolve_adapted.examples.gpu_mode.local_worker_supervisor import (
                cleanup_external_process_closure,
            )

            diagnostics = _collect_gpu_phased_guardian_diagnostics(
                process=process,
                ledger_path=ledger_path,
                sentinel_ledger_path=sentinel_ledger_path,
                stdout_path=stdout_path,
                stderr_path=stderr_path,
            )
            diagnostics_text = json.dumps(
                diagnostics,
                sort_keys=True,
                ensure_ascii=False,
            )
            logger.error(
                "phased SGLang guardian prepare failed before cleanup: %s",
                diagnostics_text,
            )
            cleanup_identities = {(process.pid, process_identity[1])}
            for payload, pid_key, start_key in (
                (
                    diagnostics.get("guardian_ledger"),
                    "guardian_pid",
                    "guardian_start_time_ticks",
                ),
                (
                    diagnostics.get("guardian_ledger"),
                    "sentinel_pid",
                    "sentinel_start_time_ticks",
                ),
                (
                    diagnostics.get("sentinel_ledger"),
                    "sentinel_pid",
                    "sentinel_start_time_ticks",
                ),
            ):
                if (
                    isinstance(payload, dict)
                    and payload.get("token") == token
                    and isinstance(payload.get(pid_key), int)
                    and isinstance(payload.get(start_key), int)
                ):
                    cleanup_identities.add(
                        (payload[pid_key], payload[start_key])
                    )
            remaining = cleanup_external_process_closure(
                sorted(cleanup_identities),
            )
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                remaining = tuple(
                    sorted(
                        {
                            *remaining,
                            (process.pid, process_identity[1]),
                        }
                    )
            )
            if remaining:
                _safe_add_exception_note(
                    exc,
                    "pre-cleanup guardian diagnostics: " + diagnostics_text
                )
                raise RuntimeError(
                    "phased SGLang guardian cleanup left live identities: "
                    f"{remaining}; runtime retained at {runtime_root}"
                ) from exc
            shutil.rmtree(runtime_root, ignore_errors=True)
            _safe_add_exception_note(
                exc,
                "pre-cleanup guardian diagnostics: " + diagnostics_text
            )
            raise

        sentinel_ledger = _read_json_diagnostic(sentinel_ledger_path)
        logger.info(
            "GPU_PHASED engine_rank=%s stage=guardian_armed "
            "guardian_phase=%s guardian_pid=%s "
            "guardian_start_time_ticks=%s sentinel_phase=%s "
            "sentinel_pid=%s sentinel_start_time_ticks=%s",
            self.rank,
            ledger.get("phase"),
            process.pid,
            process_identity[1],
            (
                sentinel_ledger.get("phase")
                if isinstance(sentinel_ledger, dict)
                else None
            ),
            sentinel_pid,
            sentinel_start_time_ticks,
        )

        self.process = process
        self._gpu_phased_guardian_process = process
        self._gpu_phased_guardian_token = token
        self._gpu_phased_guardian_gate_path = gate_path
        self._gpu_phased_guardian_ledger_path = ledger_path
        self._gpu_phased_guardian_sentinel_ledger_path = sentinel_ledger_path
        self._gpu_phased_guardian_stdout_path = stdout_path
        self._gpu_phased_guardian_stderr_path = stderr_path
        self._gpu_phased_guardian_runtime_root = runtime_root
        self._gpu_phased_guardian_activated = False
        self._gpu_phased_server_api_key = server_args_dict.get("api_key")
        self._gpu_phased_disaggregation_bootstrap_port = (
            server_args_dict.get("disaggregation_bootstrap_port")
        )
        self._server_process_start_time_ticks = process_identity[1]
        self._server_process_identity_closure = (
            {
                "pid": process.pid,
                "start_time_ticks": process_identity[1],
            },
            {
                "pid": sentinel_pid,
                "start_time_ticks": sentinel_start_time_ticks,
            },
        )
        self._server_host_boot_id = Path(
            "/proc/sys/kernel/random/boot_id"
        ).read_text(encoding="utf-8").strip()

    def activate_gpu_phased_guardian(self):
        """Release the prepared gate, wait boundedly, and freeze the full tree."""

        if not getattr(self.args, "tt_gpu_phased_verifier", False):
            raise RuntimeError("phased SGLang activation is phased-GPU-only")
        if not hasattr(self, "_gpu_phased_guardian_process"):
            raise RuntimeError("phased SGLang guardian was not prepared")
        if self._gpu_phased_guardian_activated:
            raise RuntimeError("phased SGLang guardian was already activated")

        gate_path = self._gpu_phased_guardian_gate_path
        try:
            gate_path.write_text(
                json.dumps(
                    {
                        "schema_version": GPU_PHASED_SGLANG_ACTIVATE_GATE_SCHEMA,
                        "token": self._gpu_phased_guardian_token,
                    },
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            self._gpu_phased_guardian_activated = True
            _wait_server_healthy(
                base_url=f"http://{self.server_host}:{self.server_port}",
                api_key=self._gpu_phased_server_api_key,
                is_process_alive=(
                    lambda: self._gpu_phased_guardian_process.poll() is None
                ),
                timeout_seconds=GPU_PHASED_ENGINE_ACTIVATE_TIMEOUT_SECONDS,
            )
            if self.node_rank == 0 and self.router_ip and self.router_port:
                worker_url = f"http://{self.server_host}:{self.server_port}"
                request_kwargs = {
                    "timeout": min(
                        30.0,
                        GPU_PHASED_ENGINE_ACTIVATE_TIMEOUT_SECONDS,
                    )
                }
                if (
                    parse(sglang_router.__version__) <= parse("0.2.1")
                    or self.args.use_slime_router
                ):
                    if self.worker_type != "regular":
                        raise RuntimeError(
                            "phased SGLang guardian does not support legacy-router disaggregation"
                        )
                    response = requests.post(
                        f"http://{self.router_ip}:{self.router_port}/add_worker?url={worker_url}",
                        **request_kwargs,
                    )
                else:
                    payload = {
                        "url": worker_url,
                        "worker_type": self.worker_type,
                    }
                    if self.worker_type == "prefill":
                        payload["bootstrap_port"] = (
                            self._gpu_phased_disaggregation_bootstrap_port
                        )
                    response = requests.post(
                        f"http://{self.router_ip}:{self.router_port}/workers",
                        json=payload,
                        **request_kwargs,
                    )
                response.raise_for_status()
            closure = _snapshot_process_closure(
                self._gpu_phased_guardian_process.pid
            )
            if (
                not closure
                or closure[0]["pid"]
                != self._gpu_phased_guardian_process.pid
            ):
                raise RuntimeError(
                    "phased SGLang guardian closure was unavailable after activation"
                )
            self._server_process_identity_closure = closure
            return self.get_process_identity()
        except BaseException as original:
            diagnostics = _collect_gpu_phased_guardian_diagnostics(
                process=self._gpu_phased_guardian_process,
                ledger_path=self._gpu_phased_guardian_ledger_path,
                sentinel_ledger_path=(
                    self._gpu_phased_guardian_sentinel_ledger_path
                ),
                stdout_path=self._gpu_phased_guardian_stdout_path,
                stderr_path=self._gpu_phased_guardian_stderr_path,
            )
            diagnostics_text = json.dumps(
                diagnostics,
                sort_keys=True,
                ensure_ascii=False,
            )
            logger.error(
                "phased SGLang guardian activation failed before cleanup: %s",
                diagnostics_text,
            )
            _safe_add_exception_note(
                original,
                "pre-cleanup guardian diagnostics: " + diagnostics_text
            )

            cleanup_error = None
            try:
                self.force_shutdown_local()
            except BaseException as exc:
                cleanup_error = exc
                logger.exception(
                    "phased SGLang guardian cleanup failed after activation "
                    "error; runtime retained at %s",
                    self._gpu_phased_guardian_runtime_root,
                )
            if cleanup_error is not None:
                _safe_add_exception_note(
                    original,
                    "activation cleanup failure: "
                    f"{type(cleanup_error).__name__}: {cleanup_error}; "
                    "runtime retained at "
                    f"{self._gpu_phased_guardian_runtime_root}"
                )
            raise

    def _make_request(
        self,
        endpoint: str,
        payload: dict | None = None,
        *,
        timeout_seconds: float | None = None,
    ):
        """Make a POST request to the specified endpoint with the given payload.

        Args:
            endpoint: The API endpoint to call
            payload: The JSON payload to send (default: empty dict)

        Returns:
            The JSON response from the server
        """
        if self.node_rank != 0:
            return

        url = f"http://{self.server_host}:{self.server_port}/{endpoint}"
        request_kwargs = (
            {} if timeout_seconds is None else {"timeout": timeout_seconds}
        )
        response = requests.post(url, json=payload or {}, **request_kwargs)
        try:
            response.raise_for_status()
        except requests.exceptions.HTTPError as e:
            _safe_add_exception_note(e, f"{response.text=}")
            raise
        return response.json()

    def get_diagnostic_server_info(self, *, timeout_seconds: float = 10.0):
        """Read only fixed diagnostic endpoints; never return credentials.

        ServerArgs describes resolved startup configuration. /model_info is
        also needed because online weight updates can change model identity.
        This does not claim to echo per-request normalized sampling parameters.
        """
        if self.node_rank != 0:
            raise RuntimeError("diagnostic snapshot requires the engine leader")
        if not 0 < timeout_seconds <= 60:
            raise ValueError("diagnostic timeout must be in (0, 60]")
        fields = {
            "server_info": (
                "model_path", "tokenizer_path", "tp_size", "dtype", "kv_cache_dtype",
                "quantization", "context_length", "mem_fraction_static", "sampling_backend",
                "preferred_sampling_params", "sampling_defaults", "random_seed",
                "enable_strict_thinking", "speculative_algorithm", "enable_deterministic_inference",
                "rl_on_policy_target", "enable_fp32_lm_head", "attention_backend",
                "decode_attention_backend", "prefill_attention_backend", "linear_attn_backend",
                "linear_attn_decode_backend", "linear_attn_prefill_backend", "mamba_ssm_dtype",
                "disable_prefill_cuda_graph", "disable_decode_cuda_graph", "load_format", "version",
            ),
            "model_info": (
                "model_path", "tokenizer_path", "served_model_name", "weight_version",
                "load_format", "preferred_sampling_params", "model_type", "architectures",
            ),
        }
        snapshot = {}
        for endpoint, allowed in fields.items():
            response = requests.get(
                f"http://{self.server_host}:{self.server_port}/{endpoint}", timeout=timeout_seconds
            )
            response.raise_for_status()
            body = response.json()
            if not isinstance(body, dict):
                raise ValueError(f"invalid diagnostic {endpoint} response")
            snapshot[endpoint] = {key: body[key] for key in allowed if key in body}
        return snapshot

    def health_generate(self, timeout: float = 5.0) -> bool:
        """Run /health_generate on the underlying SGLang HTTP server.

        Args:
            timeout: Timeout for the health request in seconds.

        Returns:
            True if the server responds with HTTP 200.

        Raises:
            requests.RequestException: If the request fails for any reason, including timeout.
        """
        if self.node_rank != 0:
            return True

        response = requests.get(
            f"http://{self.server_host}:{self.server_port}/health_generate",
            timeout=timeout,
        )
        response.raise_for_status()
        return True

    def update_weights_from_tensor(
        self,
        serialized_named_tensors: list[str],
        load_format: str | None = None,
        flush_cache: bool = False,
        weight_version: str | None = None,
        timeout_seconds: float | None = None,
    ):
        """
        Update model weights from tensor data. The HTTP server will only post meta data, and the real weights will be copied directly from GPUs.

        Note: The model should be on GPUs rather than CPU for this functionality to work properly.
        If you encounter issues, ensure your model is loaded on GPU devices rather than CPU.
        """
        payload = {
            "serialized_named_tensors": serialized_named_tensors,
            "load_format": load_format,
            "flush_cache": flush_cache,
        }
        if weight_version is not None:
            payload["weight_version"] = weight_version
        if (
            timeout_seconds is None
            and getattr(self.args, "tt_gpu_phased_verifier", False)
        ):
            timeout_seconds = GPU_PHASED_ENGINE_WEIGHT_SYNC_TIMEOUT_SECONDS
        return self._make_request(
            "update_weights_from_tensor",
            payload,
            timeout_seconds=timeout_seconds,
        )

    def flush_cache(self, *, timeout_seconds: float | None = None):
        """Flush the cache of the server."""
        if self.node_rank != 0:
            return
        if (
            timeout_seconds is None
            and getattr(self.args, "tt_gpu_phased_verifier", False)
        ):
            timeout_seconds = GPU_PHASED_ENGINE_WEIGHT_SYNC_TIMEOUT_SECONDS
        deadline = (
            None
            if timeout_seconds is None
            else time.monotonic() + max(0.001, float(timeout_seconds))
        )
        # flush cache will not return status_code 200 when there are pending requests
        for _ in range(60):
            request_timeout = (
                None
                if deadline is None
                else max(0.001, deadline - time.monotonic())
            )
            if deadline is not None and request_timeout <= 0.001:
                raise TimeoutError("Timeout while flushing cache.")
            try:
                response = requests.get(
                    f"http://{self.server_host}:{self.server_port}/flush_cache",
                    timeout=request_timeout,
                )
                if response.status_code == 200:
                    break
            except NewConnectionError as e:
                raise e
            except Exception as e:
                logger.info(f"Error flushing cache: {e}")
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("Timeout while flushing cache.") from e
                time.sleep(
                    1
                    if deadline is None
                    else min(1, max(0.0, deadline - time.monotonic()))
                )
                continue
        else:
            if timeout_seconds is None:
                # Preserve the historical best-effort behavior for every
                # non-phased caller.  Only the phased release contract turns
                # cache-drain exhaustion into a terminal timeout.
                return
            raise TimeoutError("Timeout while flushing cache.")

    def shutdown(self, timeout_seconds: float | None = None):
        if self.args.rollout_external:
            return

        logger.info(f"Shutdown engine {self.server_host}:{self.server_port}...")

        def _remove_from_router():
            if self.node_rank == 0:
                worker_url = f"http://{self.server_host}:{self.server_port}"
                response = None
                request_kwargs = (
                    {}
                    if timeout_seconds is None
                    else {"timeout": timeout_seconds}
                )
                if parse(sglang_router.__version__) <= parse("0.2.1") or self.args.use_slime_router:
                    response = requests.post(
                        f"http://{self.router_ip}:{self.router_port}/remove_worker?url=http://{self.server_host}:{self.server_port}",
                        **request_kwargs,
                    )
                elif parse(sglang_router.__version__) < parse("0.3.0"):
                    worker_url = quote(worker_url, safe="")
                    response = requests.delete(
                        f"http://{self.router_ip}:{self.router_port}/workers/{worker_url}",
                        **request_kwargs,
                    )
                else:
                    try:
                        all_workers = requests.get(
                            f"http://{self.router_ip}:{self.router_port}/workers",
                            **request_kwargs,
                        ).json()["workers"]
                        for worker in all_workers:
                            if worker["url"] == worker_url:
                                worker_id = worker["id"]
                                response = requests.delete(
                                    f"http://{self.router_ip}:{self.router_port}/workers/{worker_id}",
                                    **request_kwargs,
                                )
                                break
                        else:
                            logger.warning(f"Worker {worker_url} not found in router during shutdown.")
                    except Exception as e:
                        logger.warning(f"Failed to fetch workers list or remove worker: {e}")

                if response is not None:
                    response.raise_for_status()

        if timeout_seconds is None:
            # This is the pre-existing shutdown contract: a router error is
            # allowed to escape before process teardown.  Phased callers pass
            # an explicit timeout and use the fail-stop finally path below.
            _remove_from_router()
            kill_process_tree(self.process.pid)
            return

        try:
            _remove_from_router()
        finally:
            kill_process_tree(self.process.pid)

    def get_process_identity(self):
        return {
            "actor_pid": os.getpid(),
            "host_boot_id": getattr(
                self,
                "_server_host_boot_id",
                Path("/proc/sys/kernel/random/boot_id")
                .read_text(encoding="utf-8")
                .strip(),
            ),
            "server_pid": (
                None
                if self.args.rollout_external or not hasattr(self, "process")
                else self.process.pid
            ),
            "server_start_time_ticks": getattr(
                self,
                "_server_process_start_time_ticks",
                None,
            ),
            "server_process_identity_closure": list(
                getattr(self, "_server_process_identity_closure", ())
            ),
        }

    def force_shutdown_local(self):
        if self.args.rollout_external or not hasattr(self, "process"):
            return
        if getattr(self.args, "tt_gpu_phased_verifier", False):
            from openevolve_adapted.examples.gpu_mode.local_worker_supervisor import (
                cleanup_external_process_closure,
            )

            identities = [
                (item["pid"], item["start_time_ticks"])
                for item in getattr(
                    self,
                    "_server_process_identity_closure",
                    (),
                )
            ]
            if not identities:
                raise RuntimeError(
                    "phased SGLang process closure was never captured"
                )
            remaining = cleanup_external_process_closure(identities)
            if remaining:
                raise RuntimeError(
                    f"phased SGLang process closure survived cleanup: {remaining}"
                )
            guardian = getattr(
                self,
                "_gpu_phased_guardian_process",
                None,
            )
            if guardian is not None:
                try:
                    guardian.wait(timeout=2.0)
                except subprocess.TimeoutExpired as exc:
                    raise RuntimeError(
                        "phased SGLang guardian was not reaped after closure"
                    ) from exc
            runtime_root = getattr(
                self,
                "_gpu_phased_guardian_runtime_root",
                None,
            )
            if runtime_root is not None:
                shutil.rmtree(runtime_root, ignore_errors=True)
            return
        kill_process_tree(self.process.pid)

    def get_weight_version(self):
        if self.node_rank != 0:
            return
        url = f"http://{self.server_host}:{self.server_port}/get_weight_version"
        response = requests.get(url)
        response.raise_for_status()
        return response.json()["weight_version"]

    def release_memory_occupation(self, timeout_seconds: float | None = None):
        deadline = (
            None
            if timeout_seconds is None
            else time.monotonic() + max(0.001, float(timeout_seconds))
        )
        self.flush_cache(timeout_seconds=timeout_seconds)
        remaining = (
            None
            if deadline is None
            else max(0.001, deadline - time.monotonic())
        )
        return self._make_request(
            "release_memory_occupation",
            timeout_seconds=remaining,
        )

    def resume_memory_occupation(
        self,
        tags: list[str] = None,
        timeout_seconds: float | None = None,
    ):
        """
        Available tags for multi-stage resume: weights, kv_cache
        """
        return self._make_request(
            "resume_memory_occupation",
            {"tags": tags},
            timeout_seconds=timeout_seconds,
        )

    def get_acceptance_endpoint(self):
        if self.node_rank != 0:
            raise RuntimeError("acceptance telemetry requires the engine leader")
        return {"rank": self.rank, "base_gpu_id": self.base_gpu_id,
                "url": f"http://{self.server_host}:{self.server_port}"}

    def check_weights(self, action: str):
        from slime.utils.bridge060_runtime import enabled

        if enabled(self.args):
            return self._make_request("weights_checker", {"action": action}, timeout_seconds=150)
        return self._make_request("weights_checker", {"action": action})

    def init_weights_update_group(
        self,
        master_address,
        master_port,
        rank_offset,
        world_size,
        group_name,
        backend,
        timeout_seconds: float | None = None,
    ):
        if (
            timeout_seconds is None
            and getattr(self.args, "tt_gpu_phased_verifier", False)
        ):
            timeout_seconds = GPU_PHASED_ENGINE_WEIGHT_SYNC_TIMEOUT_SECONDS
        return self._make_request(
            "init_weights_update_group",
            {
                "master_address": master_address,
                "master_port": master_port,
                "rank_offset": rank_offset,
                "world_size": world_size,
                "group_name": group_name,
                "backend": backend,
            },
            timeout_seconds=timeout_seconds,
        )

    def destroy_weights_update_group(
        self,
        group_name,
        timeout_seconds: float | None = None,
    ):
        if (
            timeout_seconds is None
            and getattr(self.args, "tt_gpu_phased_verifier", False)
        ):
            timeout_seconds = GPU_PHASED_ENGINE_WEIGHT_SYNC_TIMEOUT_SECONDS
        try:
            return self._make_request(
                "destroy_weights_update_group",
                {
                    "group_name": group_name,
                },
                timeout_seconds=timeout_seconds,
            )
        except requests.exceptions.RequestException:
            # catch the case there the engine is just created and does not have the group.
            pass

    def update_weights_from_distributed(
        self,
        names,
        dtypes,
        shapes,
        group_name,
        flush_cache=False,
        weight_version: str | None = None,
        timeout_seconds: float | None = None,
    ):
        payload = {
            "names": names,
            "dtypes": [str(dtype).replace("torch.", "") for dtype in dtypes],
            "shapes": shapes,
            "group_name": group_name,
            "flush_cache": flush_cache,
        }
        if weight_version is not None:
            payload["weight_version"] = weight_version
        if (
            timeout_seconds is None
            and getattr(self.args, "tt_gpu_phased_verifier", False)
        ):
            timeout_seconds = GPU_PHASED_ENGINE_WEIGHT_SYNC_TIMEOUT_SECONDS
        return self._make_request(
            "update_weights_from_distributed",
            payload,
            timeout_seconds=timeout_seconds,
        )

    def pause_generation(self, timeout_seconds: float | None = None):
        if (
            timeout_seconds is None
            and getattr(self.args, "tt_gpu_phased_verifier", False)
        ):
            timeout_seconds = GPU_PHASED_ENGINE_WEIGHT_SYNC_TIMEOUT_SECONDS
        request_kwargs = (
            {} if timeout_seconds is None else {"timeout": timeout_seconds}
        )
        response = requests.post(
            f"http://{self.server_host}:{self.server_port}/pause_generation",
            json={},
            **request_kwargs,
        )
        response.raise_for_status()
        return response

    def continue_generation(self, timeout_seconds: float | None = None):
        if (
            timeout_seconds is None
            and getattr(self.args, "tt_gpu_phased_verifier", False)
        ):
            timeout_seconds = GPU_PHASED_ENGINE_WEIGHT_SYNC_TIMEOUT_SECONDS
        request_kwargs = (
            {} if timeout_seconds is None else {"timeout": timeout_seconds}
        )
        response = requests.post(
            f"http://{self.server_host}:{self.server_port}/continue_generation",
            json={},
            **request_kwargs,
        )
        response.raise_for_status()
        return response

    def post_process_weights(
        self,
        restore_weights_before_load: bool = False,
        post_process_quantization: bool = False,
        timeout_seconds: float | None = None,
    ):
        """
        Update model weights from tensor data. The HTTP server will only post meta data, and the real weights will be copied directly from GPUs.
        Note: The model should be on GPUs rather than CPU for this functionality to work properly.
        If you encounter issues, ensure your model is loaded on GPU devices rather than CPU.
        """

        if (
            timeout_seconds is None
            and getattr(self.args, "tt_gpu_phased_verifier", False)
        ):
            timeout_seconds = GPU_PHASED_ENGINE_WEIGHT_SYNC_TIMEOUT_SECONDS
        return self._make_request(
            "post_process_weights",
            {
                "restore_weights_before_load": restore_weights_before_load,
                "post_process_quantization": post_process_quantization,
            },
            timeout_seconds=timeout_seconds,
        )

    def start_profile(
        self,
        # The output directory
        output_dir: str | None = None,
        # If set, it profile as many as this number of steps.
        # If it is set, profiling is automatically stopped after this step, and
        # the caller doesn't need to run stop_profile.
        start_step: int | None = None,
        num_steps: int | None = None,
        activities: list[str] | None = None,
        profile_by_stage: bool = False,
        with_stack: bool | None = None,
        record_shapes: bool | None = None,
    ):
        response = requests.post(
            f"http://{self.server_host}:{self.server_port}/start_profile",
            json={
                "output_dir": output_dir,
                "start_step": start_step,
                "num_steps": num_steps,
                "activities": activities,
                "profile_by_stage": profile_by_stage,
                "with_stack": with_stack,
                "record_shapes": record_shapes,
            },
        )
        response.raise_for_status()
        return response

    def stop_profile(self):
        response = requests.post(f"http://{self.server_host}:{self.server_port}/stop_profile", json={})
        response.raise_for_status()
        return response

    def simulate_crash(self):
        if self.args.rollout_external or not getattr(self, "process", None):
            logger.info(
                "simulate_crash called but no local engine process exists (rollout_external=%s); skip kill",
                self.args.rollout_external,
            )
            return

        logger.info(f"Simulating crash on engine {self.server_host}:{self.server_port}...")
        self.shutdown()


def _compute_server_args(
    args,
    rank,
    dist_init_addr,
    nccl_port,
    host,
    port,
    worker_type: str = "regular",
    disaggregation_bootstrap_port: int | None = None,
    base_gpu_id: int | str | None = None,
):
    nnodes = max(1, args.rollout_num_gpus_per_engine // args.num_gpus_per_node)
    node_rank = rank % nnodes
    base = base_gpu_id if base_gpu_id is not None else get_base_gpu_id(args, rank)
    base = _to_local_gpu_id(base)
    kwargs = {
        "model_path": args.hf_checkpoint,
        "trust_remote_code": True,
        "random_seed": args.seed + rank,
        # memory
        "enable_memory_saver": args.offload_rollout,
        # distributed
        "host": host,
        "port": port,
        "nccl_port": nccl_port,
        "nnodes": nnodes,
        "node_rank": node_rank,
        "dist_init_addr": dist_init_addr,
        "gpu_id_step": 1,
        "base_gpu_id": base,
        # parallel
        "tp_size": args.rollout_num_gpus_per_engine // args.sglang_pp_size,
        "dp_size": args.sglang_dp_size,
        "pp_size": args.sglang_pp_size,
        "ep_size": args.sglang_ep_size,
        # always skip warmup to prevent warmup timeout.
        "skip_server_warmup": True,
        # always enable draft weights cpu backup so that we run training without mtp weights.
        "enable_draft_weights_cpu_backup": True,
    }
    phased_tts = bool(
        getattr(args, "tt_gpu_phased_verifier", False)
        and getattr(args, "debug_rollout_only", False)
    )
    if phased_tts:
        # TTS has no training-side weight sync after the verifier releases GPU
        # memory. Preserve native HF weights across SGLang pause/resume instead.
        kwargs["enable_weights_cpu_backup"] = True

    if worker_type == "prefill":
        kwargs["disaggregation_mode"] = "prefill"
        kwargs["load_balance_method"] = "round_robin"
        assert (
            disaggregation_bootstrap_port is not None
        ), "disaggregation_bootstrap_port must be set for prefill worker"
        kwargs["disaggregation_bootstrap_port"] = disaggregation_bootstrap_port
    elif worker_type == "decode":
        kwargs["disaggregation_mode"] = "decode"
        kwargs["prefill_round_robin_balance"] = True

    if args.use_rollout_routing_replay:
        kwargs["enable_return_routed_experts"] = True
    if args.fp16:
        kwargs["dtype"] = "float16"
    external_engine_need_check_fields = [k for k in kwargs.keys() if k not in _EXTERNAL_ENGINE_SKIP_CHECK_FIELDS]

    unused_keys = set(kwargs.keys())
    for attr in dataclasses.fields(ServerArgs):
        if worker_type == "decode" and attr.name == "enable_hierarchical_cache":
            continue
        if hasattr(args, f"sglang_{attr.name}") and attr.name not in kwargs:
            kwargs[attr.name] = getattr(args, f"sglang_{attr.name}")
        unused_keys.discard(attr.name)

    if phased_tts and "enable_weights_cpu_backup" in unused_keys:
        raise RuntimeError(
            "phased TTS requires SGLang enable_weights_cpu_backup support "
            "to preserve native model weights across GPU offload"
        )

    # for compatibility with old args
    if len(unused_keys) > 0:
        logger.info(f"Warning: The following arguments is not supported in the current sglang: {unused_keys}.")
        for key in unused_keys:
            kwargs.pop(key)

    return kwargs, external_engine_need_check_fields


_EXTERNAL_ENGINE_SKIP_CHECK_FIELDS = [
    "model_path",
    "trust_remote_code",
    "random_seed",
    "nccl_port",
    "dist_init_addr",
    "skip_server_warmup",
    "enable_draft_weights_cpu_backup",
    "mem_fraction_static",
]
