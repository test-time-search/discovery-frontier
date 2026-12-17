from __future__ import annotations

import dataclasses
import importlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


def _module(name: str, **attributes) -> ModuleType:
    module = ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    return module


class _Python310StyleTimeoutError(TimeoutError):
    """Simulate an exception from a runtime without BaseException.add_note."""

    add_note = None


def _import_sglang_engine(monkeypatch):
    class ServerArgs:
        def __init__(self, **kwargs):
            object.__setattr__(self, "_resolved", False)
            for key, value in kwargs.items():
                setattr(self, key, value)
            self.api_key = kwargs.get("api_key")
            object.__setattr__(self, "_resolved", True)

        def __setattr__(self, name, value):
            if getattr(self, "_resolved", False):
                raise AttributeError("resolved ServerArgs is read-only")
            object.__setattr__(self, name, value)

        def url(self):
            return f"http://{self.host}:{self.port}"

    class RayActor:
        pass

    fake_modules = {
        "sglang_router": _module("sglang_router", __version__="0.3.0"),
        "sglang": _module("sglang"),
        "sglang.srt": _module("sglang.srt"),
        "sglang.srt.server_args": _module(
            "sglang.srt.server_args",
            ServerArgs=ServerArgs,
        ),
        "sglang.srt.utils": _module(
            "sglang.srt.utils",
            kill_process_tree=lambda _pid: None,
        ),
        "slime.ray.ray_actor": _module(
            "slime.ray.ray_actor",
            RayActor=RayActor,
        ),
        "slime.utils.http_utils": _module(
            "slime.utils.http_utils",
            get_host_info=lambda: ("host", "127.0.0.1"),
        ),
    }
    for name, module in fake_modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(
        sys.modules,
        "slime.backends.sglang_utils.sglang_engine",
        raising=False,
    )
    return importlib.import_module(
        "slime.backends.sglang_utils.sglang_engine"
    )


def _engine(module, *, phased: bool):
    engine = object.__new__(module.SGLangEngine)
    engine.args = SimpleNamespace(
        tt_gpu_phased_verifier=phased,
        rollout_external=False,
        use_slime_router=False,
    )
    engine.rank = 0
    engine.worker_type = "regular"
    engine.node_rank = 0
    engine.server_host = "127.0.0.1"
    engine.server_port = 30000
    engine.router_ip = None
    engine.router_port = None
    return engine


def _tts_server_kwargs(monkeypatch, *, phased, tts, backup_supported=True, **overrides):
    module = _import_sglang_engine(monkeypatch)
    fields = (
        "model_path trust_remote_code random_seed enable_memory_saver host port "
        "nccl_port nnodes node_rank dist_init_addr gpu_id_step base_gpu_id tp_size "
        "dp_size pp_size ep_size skip_server_warmup enable_draft_weights_cpu_backup"
    ).split()
    if backup_supported:
        fields.append("enable_weights_cpu_backup")
    monkeypatch.setattr(module, "ServerArgs", dataclasses.make_dataclass("ServerArgs", fields))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    args = SimpleNamespace(
        tt_gpu_phased_verifier=phased,
        debug_rollout_only=tts,
        rollout_num_gpus_per_engine=2,
        num_gpus_per_node=4,
        hf_checkpoint="/model",
        seed=42,
        offload_rollout=True,
        sglang_pp_size=1,
        sglang_dp_size=1,
        sglang_ep_size=1,
        use_rollout_routing_replay=False,
        fp16=False,
        **overrides,
    )
    return module._compute_server_args(
        args, 1, "127.0.0.1:30001", 31001, "127.0.0.1", 32001, base_gpu_id=2,
    )


@pytest.mark.parametrize("overrides", [{}, {"sglang_enable_weights_cpu_backup": False}])
def test_phased_tts_preserves_native_weights_without_changing_tp2_layout(monkeypatch, overrides):
    kwargs, checked_fields = _tts_server_kwargs(monkeypatch, phased=True, tts=True, **overrides)
    assert kwargs == {
        "model_path": "/model", "trust_remote_code": True, "random_seed": 43,
        "enable_memory_saver": True, "host": "127.0.0.1", "port": 32001,
        "nccl_port": 31001, "nnodes": 1, "node_rank": 0,
        "dist_init_addr": "127.0.0.1:30001", "gpu_id_step": 1, "base_gpu_id": 2,
        "tp_size": 2, "dp_size": 1, "pp_size": 1, "ep_size": 1,
        "skip_server_warmup": True, "enable_draft_weights_cpu_backup": True,
        "enable_weights_cpu_backup": True,
    }
    assert "enable_weights_cpu_backup" in checked_fields


@pytest.mark.parametrize("phased,tts", [(True, False), (False, True), (False, False)])
def test_other_modes_keep_explicit_main_weight_backup_setting(monkeypatch, phased, tts):
    kwargs, _ = _tts_server_kwargs(
        monkeypatch, phased=phased, tts=tts, sglang_enable_weights_cpu_backup=False,
    )
    assert kwargs["enable_weights_cpu_backup"] is False


def test_phased_tts_rejects_sglang_without_main_weight_backup(monkeypatch):
    with pytest.raises(RuntimeError, match="phased TTS requires SGLang enable_weights_cpu_backup support"):
        _tts_server_kwargs(monkeypatch, phased=True, tts=True, backup_supported=False)


def test_phased_training_keeps_compatibility_with_sglang_without_main_weight_backup(monkeypatch):
    kwargs, _ = _tts_server_kwargs(monkeypatch, phased=True, tts=False, backup_supported=False)
    assert "enable_weights_cpu_backup" not in kwargs


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("preload_flag", ["SLIME_QWEN38_TMS_PRELOAD", "SLIME_BRIDGE060_TMS_PRELOAD"])
def test_normal_launch_uses_qwen38_scheduler_entry_only_when_enabled(monkeypatch, enabled, preload_flag):
    module = _import_sglang_engine(monkeypatch)
    from slime.backends.sglang_utils import qwen38_tms

    upstream = lambda *args: None
    monkeypatch.setitem(sys.modules, "sglang.srt.entrypoints.http_server", _module(
        "sglang.srt.entrypoints.http_server", launch_server=upstream))
    monkeypatch.setenv("SLIME_QWEN38_TMS_PRELOAD", "0")
    monkeypatch.setenv("SLIME_BRIDGE060_TMS_PRELOAD", "0")
    monkeypatch.setenv(preload_flag, "1" if enabled else "0")
    observed = []
    monkeypatch.setattr(module.multiprocessing, "set_start_method", lambda *a, **kw: None)
    monkeypatch.setattr(module.multiprocessing, "Process", lambda **kw: (
        observed.append(kw) or SimpleNamespace(start=lambda: None)))
    args = SimpleNamespace(node_rank=1, enable_memory_saver=True)
    module.launch_server_process(args)
    assert observed[0]["target"] is (qwen38_tms.launch_server if enabled else upstream)


@pytest.mark.parametrize(("phased", "expected_calls"), ((False, 0), (True, 1)))
def test_engine_constructor_configures_logging_only_for_phased_actor(
    monkeypatch,
    phased: bool,
    expected_calls: int,
):
    configured = []
    monkeypatch.setitem(
        sys.modules,
        "slime.utils.logging_utils",
        _module(
            "slime.utils.logging_utils",
            configure_logger=lambda: configured.append("configured"),
        ),
    )
    module = _import_sglang_engine(monkeypatch)

    engine = module.SGLangEngine(
        SimpleNamespace(tt_gpu_phased_verifier=phased),
        rank=2,
    )

    assert engine.rank == 2
    assert len(configured) == expected_calls


def test_phased_init_prepares_guardian_without_launching_sglang(
    monkeypatch,
):
    module = _import_sglang_engine(monkeypatch)
    engine = _engine(module, phased=True)
    observed = []
    engine._prepare_gpu_phased_guardian = (
        lambda server_args: observed.append(server_args)
    )
    monkeypatch.setattr(
        module,
        "launch_server_process",
        lambda _args: pytest.fail("phased prepare launched SGLang"),
    )

    engine._init_normal(
        {
            "host": "127.0.0.1",
            "port": 30000,
            "api_key": None,
        }
    )

    assert len(observed) == 1
    assert observed[0]["port"] == 30000


def test_flag_off_keeps_legacy_one_shot_launch(monkeypatch):
    module = _import_sglang_engine(monkeypatch)
    engine = _engine(module, phased=False)
    process = SimpleNamespace(pid=123)
    calls = []
    monkeypatch.setattr(
        module,
        "launch_server_process",
        lambda server_args: calls.append(server_args) or process,
    )

    engine._init_normal(
        {
            "host": "[::1]",
            "port": 30000,
            "api_key": None,
        }
    )

    assert calls and engine.process is process
    assert calls[0].host == "::1"
    assert not hasattr(engine, "_gpu_phased_guardian_process")


@pytest.mark.parametrize(
    ("cuda_visible_devices", "requested", "expected"),
    (
        ("4,5,6,7", 6, 2),
        ("4,5,6,7", "6", 2),
        ("4,5,6,7", 1, 1),
        ("GPU-a,GPU-b,GPU-c,GPU-d", 3, 3),
        ("GPU-a,GPU-b,GPU-c,GPU-d", "GPU-c", 2),
    ),
)
def test_sglang_gpu_id_mapping_accepts_numeric_and_uuid_visibility(
    monkeypatch,
    cuda_visible_devices,
    requested,
    expected,
):
    module = _import_sglang_engine(monkeypatch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", cuda_visible_devices)

    assert module._to_local_gpu_id(requested) == expected


def test_sglang_gpu_id_mapping_rejects_mixed_visibility(monkeypatch):
    module = _import_sglang_engine(monkeypatch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,GPU-a")

    with pytest.raises(RuntimeError, match="either numeric GPU ids or GPU UUIDs"):
        module._to_local_gpu_id(0)


@pytest.mark.parametrize("phased", (False, True))
def test_weight_sync_http_deadline_is_phased_only(monkeypatch, phased):
    module = _import_sglang_engine(monkeypatch)
    engine = _engine(module, phased=phased)
    post_calls = []
    get_calls = []

    class Response:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"ok": True}

    monkeypatch.setattr(
        module.requests,
        "post",
        lambda url, **kwargs: post_calls.append((url, kwargs)) or Response(),
    )
    monkeypatch.setattr(
        module.requests,
        "get",
        lambda url, **kwargs: get_calls.append((url, kwargs)) or Response(),
    )

    engine.pause_generation()
    engine.flush_cache()
    engine.init_weights_update_group(
        "127.0.0.1",
        12345,
        1,
        2,
        "group",
        "nccl",
    )
    engine.update_weights_from_tensor(["payload"])
    engine.update_weights_from_distributed([], [], [], "group")
    engine.post_process_weights()
    engine.destroy_weights_update_group("group")
    engine.continue_generation()

    expected = (
        module.GPU_PHASED_ENGINE_WEIGHT_SYNC_TIMEOUT_SECONDS
        if phased
        else None
    )
    for _url, kwargs in [*post_calls, *get_calls]:
        if expected is None:
            assert kwargs.get("timeout") is None
        else:
            assert 0.0 < kwargs["timeout"] <= expected
            assert kwargs["timeout"] > expected - 1.0


def test_activation_releases_gate_before_health_and_cleans_blackhole(
    monkeypatch,
    tmp_path: Path,
):
    module = _import_sglang_engine(monkeypatch)
    engine = _engine(module, phased=True)
    gate = tmp_path / "activate.gate"
    engine._gpu_phased_guardian_process = SimpleNamespace(
        pid=321,
        poll=lambda: None,
    )
    engine._gpu_phased_guardian_gate_path = gate
    engine._gpu_phased_guardian_token = "guardian-token"
    engine._gpu_phased_guardian_activated = False
    engine._gpu_phased_server_api_key = None
    engine._gpu_phased_guardian_ledger_path = tmp_path / "guardian.json"
    engine._gpu_phased_guardian_sentinel_ledger_path = (
        tmp_path / "sentinel.json"
    )
    engine._gpu_phased_guardian_stdout_path = tmp_path / "guardian.stdout"
    engine._gpu_phased_guardian_stderr_path = tmp_path / "guardian.stderr"
    engine._gpu_phased_guardian_runtime_root = tmp_path
    cleaned = []
    engine.force_shutdown_local = lambda: cleaned.append("cleanup")

    def blackhole_health(**_kwargs):
        assert gate.exists()
        payload = __import__("json").loads(gate.read_text(encoding="utf-8"))
        assert payload["token"] == "guardian-token"
        raise TimeoutError("health blackhole")

    monkeypatch.setattr(module, "_wait_server_healthy", blackhole_health)

    with pytest.raises(TimeoutError, match="health blackhole"):
        engine.activate_gpu_phased_guardian()

    assert engine._gpu_phased_guardian_activated is True
    assert cleaned == ["cleanup"]


def test_activation_logs_diagnostics_before_cleanup_failure_and_reraises_original(
    monkeypatch,
    tmp_path: Path,
    caplog,
):
    module = _import_sglang_engine(monkeypatch)
    engine = _engine(module, phased=True)
    gate = tmp_path / "activate.gate"
    guardian_ledger = tmp_path / "guardian.json"
    sentinel_ledger = tmp_path / "sentinel.json"
    stdout_path = tmp_path / "guardian.stdout"
    stderr_path = tmp_path / "guardian.stderr"
    guardian_ledger.write_text(
        json.dumps({"phase": "armed", "token": "guardian-token"}),
        encoding="utf-8",
    )
    sentinel_ledger.write_text(
        json.dumps(
            {"phase": "server_spawned", "token": "guardian-token"}
        ),
        encoding="utf-8",
    )
    stdout_path.write_text("guardian stdout marker\n", encoding="utf-8")
    stderr_path.write_text("server stderr marker\n", encoding="utf-8")
    engine._gpu_phased_guardian_process = SimpleNamespace(
        pid=321,
        poll=lambda: 70,
    )
    engine._gpu_phased_guardian_gate_path = gate
    engine._gpu_phased_guardian_token = "guardian-token"
    engine._gpu_phased_guardian_activated = False
    engine._gpu_phased_server_api_key = None
    engine._gpu_phased_guardian_ledger_path = guardian_ledger
    engine._gpu_phased_guardian_sentinel_ledger_path = sentinel_ledger
    engine._gpu_phased_guardian_stdout_path = stdout_path
    engine._gpu_phased_guardian_stderr_path = stderr_path
    engine._gpu_phased_guardian_runtime_root = tmp_path

    activation_error = TimeoutError("health blackhole")

    def blackhole_health(**_kwargs):
        raise activation_error

    def failing_cleanup():
        assert "server_spawned" in caplog.text
        assert "guardian_returncode" in caplog.text
        assert "guardian stdout marker" in caplog.text
        assert "server stderr marker" in caplog.text
        raise RuntimeError("identity cleanup failed")

    monkeypatch.setattr(module, "_wait_server_healthy", blackhole_health)
    engine.force_shutdown_local = failing_cleanup

    with pytest.raises(TimeoutError, match="health blackhole") as exc_info:
        engine.activate_gpu_phased_guardian()

    assert exc_info.value is activation_error
    assert tmp_path.exists()
    notes = getattr(exc_info.value, "__notes__", ())
    assert any("pre-cleanup guardian diagnostics" in note for note in notes)
    assert any("identity cleanup failed" in note for note in notes)
    assert "cleanup failed after activation error" in caplog.text


def test_activation_without_exception_notes_still_cleans_and_reraises_original(
    monkeypatch,
    tmp_path: Path,
):
    module = _import_sglang_engine(monkeypatch)
    engine = _engine(module, phased=True)
    engine._gpu_phased_guardian_process = SimpleNamespace(
        pid=321,
        poll=lambda: None,
    )
    engine._gpu_phased_guardian_gate_path = tmp_path / "activate.gate"
    engine._gpu_phased_guardian_token = "guardian-token"
    engine._gpu_phased_guardian_activated = False
    engine._gpu_phased_server_api_key = None
    engine._gpu_phased_guardian_ledger_path = tmp_path / "guardian.json"
    engine._gpu_phased_guardian_sentinel_ledger_path = (
        tmp_path / "sentinel.json"
    )
    engine._gpu_phased_guardian_stdout_path = tmp_path / "guardian.stdout"
    engine._gpu_phased_guardian_stderr_path = tmp_path / "guardian.stderr"
    engine._gpu_phased_guardian_runtime_root = tmp_path

    activation_error = _Python310StyleTimeoutError("health blackhole")
    cleanup_calls = []

    def fail_health(**_kwargs):
        raise activation_error

    monkeypatch.setattr(module, "_wait_server_healthy", fail_health)
    engine.force_shutdown_local = lambda: cleanup_calls.append("cleanup")

    with pytest.raises(
        _Python310StyleTimeoutError,
        match="health blackhole",
    ) as exc_info:
        engine.activate_gpu_phased_guardian()

    assert exc_info.value is activation_error
    assert cleanup_calls == ["cleanup"]


def test_prepare_ledger_blackhole_cleans_cold_guardian_identity(
    monkeypatch,
    caplog,
):
    module = _import_sglang_engine(monkeypatch)
    from openevolve_adapted.examples.gpu_mode import local_worker_supervisor

    engine = _engine(module, phased=True)

    class BlackholeGuardian:
        pid = 4321

        def __init__(self, command, **kwargs):
            ledger_path = Path(command[command.index("--ledger") + 1])
            sentinel_path = Path(
                command[command.index("--sentinel-ledger") + 1]
            )
            ledger_path.write_text(
                json.dumps(
                    {
                        "schema_version": (
                            module.GPU_PHASED_SGLANG_GUARDIAN_LEDGER_SCHEMA
                        ),
                        "token": command[command.index("--token") + 1],
                        "phase": "sentinel_spawned",
                        "guardian_pid": 4321,
                        "guardian_start_time_ticks": 8765,
                    }
                ),
                encoding="utf-8",
            )
            sentinel_path.write_text(
                json.dumps(
                    {
                        "schema_version": (
                            module.GPU_PHASED_SGLANG_GUARDIAN_LEDGER_SCHEMA
                        ),
                        "token": command[command.index("--token") + 1],
                        "phase": "spawned",
                    }
                ),
                encoding="utf-8",
            )
            kwargs["stderr"].write(b"sentinel startup stalled\n")
            kwargs["stderr"].flush()

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(module.subprocess, "Popen", BlackholeGuardian)
    monkeypatch.setattr(module, "_read_proc_identity", lambda _pid: (4321, 8765, "S"))
    monkeypatch.setattr(module, "GPU_PHASED_ENGINE_PREPARE_TIMEOUT_SECONDS", 0.0)
    cleanup_calls = []
    monkeypatch.setattr(
        local_worker_supervisor,
        "cleanup_external_process_closure",
        lambda identities, **kwargs: cleanup_calls.append((identities, kwargs)) or (),
    )

    with pytest.raises(TimeoutError, match="did not arm"):
        engine._prepare_gpu_phased_guardian(
            {"host": "127.0.0.1", "port": 30000, "api_key": None}
        )

    assert cleanup_calls
    assert cleanup_calls[0][0] == [(4321, 8765)]
    assert not hasattr(engine, "_gpu_phased_guardian_process")
    assert "sentinel_spawned" in caplog.text
    assert "sentinel startup stalled" in caplog.text


def test_prepare_without_exception_notes_still_cleans_and_reraises_original(
    monkeypatch,
):
    module = _import_sglang_engine(monkeypatch)
    from openevolve_adapted.examples.gpu_mode import local_worker_supervisor

    engine = _engine(module, phased=True)
    prepare_error = _Python310StyleTimeoutError("prepare interrupted")

    class WaitingGuardian:
        pid = 4321

        def __init__(self, _command, **_kwargs):
            pass

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

    cleanup_calls = []
    monkeypatch.setattr(module.subprocess, "Popen", WaitingGuardian)
    monkeypatch.setattr(
        module,
        "_read_proc_identity",
        lambda _pid: (4321, 8765, "S"),
    )
    monkeypatch.setattr(
        module.time,
        "sleep",
        lambda _seconds: (_ for _ in ()).throw(prepare_error),
    )
    monkeypatch.setattr(
        local_worker_supervisor,
        "cleanup_external_process_closure",
        lambda identities, **kwargs: cleanup_calls.append(
            (identities, kwargs)
        )
        or (),
    )

    with pytest.raises(
        _Python310StyleTimeoutError,
        match="prepare interrupted",
    ) as exc_info:
        engine._prepare_gpu_phased_guardian(
            {"host": "127.0.0.1", "port": 30000, "api_key": None}
        )

    assert exc_info.value is prepare_error
    assert cleanup_calls
    assert cleanup_calls[0][0] == [(4321, 8765)]
    assert not hasattr(engine, "_gpu_phased_guardian_process")


def test_prepare_plan_freezes_outer_guardian_and_cold_sentinel(
    monkeypatch,
    tmp_path: Path,
    caplog,
):
    module = _import_sglang_engine(monkeypatch)
    engine = _engine(module, phased=True)

    observed = {}

    class ArmedGuardian:
        pid = 4321

        def __init__(self, command, **kwargs):
            observed["command"] = command
            observed["kwargs"] = kwargs
            self._ledger_path = Path(
                command[command.index("--ledger") + 1]
            )
            self._ledger_path.write_text(
                json.dumps(
                    {
                        "schema_version": (
                            module.GPU_PHASED_SGLANG_GUARDIAN_LEDGER_SCHEMA
                        ),
                        "token": "fixed-token",
                        "phase": "armed",
                        "guardian_pid": 4321,
                        "guardian_start_time_ticks": 8765,
                        "sentinel_pid": 4322,
                        "sentinel_start_time_ticks": 8766,
                    }
                ),
                encoding="utf-8",
            )
            sentinel_ledger_path = Path(
                command[command.index("--sentinel-ledger") + 1]
            )
            sentinel_ledger_path.write_text(
                json.dumps(
                    {
                        "schema_version": (
                            module.GPU_PHASED_SGLANG_GUARDIAN_LEDGER_SCHEMA
                        ),
                        "token": "fixed-token",
                        "phase": "armed",
                        "sentinel_pid": 4322,
                        "sentinel_start_time_ticks": 8766,
                    }
                ),
                encoding="utf-8",
            )

        def poll(self):
            return None

    monkeypatch.setattr(module.uuid, "uuid4", lambda: SimpleNamespace(hex="fixed-token"))
    runtime_path = tmp_path / "guardian-runtime"
    runtime_path.mkdir()
    monkeypatch.setattr(
        module.tempfile,
        "mkdtemp",
        lambda **_kwargs: str(runtime_path),
    )
    monkeypatch.setattr(module.subprocess, "Popen", ArmedGuardian)
    monkeypatch.setattr(
        module,
        "_read_proc_identity",
        lambda pid: {
            4321: (4321, 8765, "S"),
            4322: (4322, 8766, "S"),
        }[pid],
    )
    caplog.set_level("INFO", logger=module.__name__)

    engine._prepare_gpu_phased_guardian(
        {"host": "127.0.0.1", "port": 30000, "api_key": None}
    )

    assert engine._server_process_identity_closure == (
        {"pid": 4321, "start_time_ticks": 8765},
        {"pid": 4322, "start_time_ticks": 8766},
    )
    assert observed["kwargs"]["start_new_session"] is True
    assert observed["command"][:3] == [
        sys.executable,
        "-m",
        "slime.backends.sglang_utils.gpu_phased_sglang_guardian",
    ]
    plan_path = Path(
        observed["command"][observed["command"].index("--plan") + 1]
    )
    assert plan_path.stat().st_mode & 0o777 == 0o600
    assert json.loads(plan_path.read_text(encoding="utf-8"))["server_args"] == {
        "api_key": None,
        "host": "127.0.0.1",
        "port": 30000,
    }
    assert "stage=guardian_armed" in caplog.text
    assert "guardian_phase=armed guardian_pid=4321" in caplog.text
    assert "sentinel_phase=armed sentinel_pid=4322" in caplog.text


@pytest.mark.parametrize(
    ("qwen38_preload", "bridge060_preload", "memory_saver", "expected_preload"),
    [(False, False, True, False), (True, False, True, True),
     (False, True, True, True), (True, True, True, True),
     (True, False, False, False), (False, True, False, False)],
)
def test_cold_sentinel_parent_death_after_gate_cleans_spawned_server(
    monkeypatch,
    tmp_path: Path,
    qwen38_preload,
    bridge060_preload,
    memory_saver,
    expected_preload,
):
    _import_sglang_engine(monkeypatch)
    guardian = importlib.import_module(
        "slime.backends.sglang_utils.gpu_phased_sglang_guardian"
    )
    from openevolve_adapted.examples.gpu_mode import local_worker_supervisor
    from slime.backends.sglang_utils import qwen38_tms

    monkeypatch.setenv("SLIME_QWEN38_TMS_PRELOAD", "1" if qwen38_preload else "0")
    monkeypatch.setenv("SLIME_BRIDGE060_TMS_PRELOAD", "1" if bridge060_preload else "0")

    gate_path = tmp_path / "activate.gate"
    ledger_path = tmp_path / "sentinel.json"
    plan_path = tmp_path / "server-plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "schema_version": guardian.GPU_PHASED_SGLANG_PLAN_SCHEMA,
                "token": "sentinel-token",
                "server_args": {
                    "host": "[::1]",
                    "port": 30000,
                    "api_key": None,
                    "enable_memory_saver": memory_saver,
                },
            }
        ),
        encoding="utf-8",
    )
    gate_path.write_text(
        json.dumps(
            {
                "schema_version": (
                    guardian.GPU_PHASED_SGLANG_ACTIVATE_GATE_SCHEMA
                ),
                "token": "sentinel-token",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.entrypoints",
        _module("sglang.srt.entrypoints"),
    )
    upstream_launch_server = lambda _args: None
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.entrypoints.http_server",
        _module(
            "sglang.srt.entrypoints.http_server",
            launch_server=upstream_launch_server,
        ),
    )
    constructed_server_args = []

    class ReadOnlyResolvedServerArgs:
        def __init__(self, **kwargs):
            object.__setattr__(self, "_resolved", False)
            for key, value in kwargs.items():
                setattr(self, key, value)
            object.__setattr__(self, "_resolved", True)
            constructed_server_args.append(self)

        def __setattr__(self, name, value):
            if getattr(self, "_resolved", False):
                raise AttributeError("resolved ServerArgs is read-only")
            object.__setattr__(self, name, value)

    monkeypatch.setattr(
        sys.modules["sglang.srt.server_args"],
        "ServerArgs",
        ReadOnlyResolvedServerArgs,
    )
    cleanup_calls = []
    parent_death_handler = {}

    def arm(**kwargs):
        parent_death_handler["callback"] = kwargs["cleanup_handler"]
        return True

    monkeypatch.setattr(
        local_worker_supervisor,
        "arm_subreaper_parent_death_guardian",
        arm,
    )
    monkeypatch.setattr(
        local_worker_supervisor,
        "read_proc_stat",
        lambda pid: SimpleNamespace(
            pid=pid,
            state="S",
            start_time_ticks=1000 + int(pid),
        ),
    )
    monkeypatch.setattr(
        local_worker_supervisor,
        "cleanup_descendants",
        lambda root_pid, **_kwargs: cleanup_calls.append(root_pid) or (),
    )

    class ServerProcess:
        pid = 777
        exitcode = None

        def start(self):
            parent_death_handler["callback"](signal.SIGUSR1, None)

        def is_alive(self):
            return True

    launch_targets = []

    class SpawnContext:
        def Process(self, **kwargs):
            launch_targets.append(kwargs["target"])
            return ServerProcess()

    monkeypatch.setattr(
        guardian.multiprocessing,
        "get_context",
        lambda method: SpawnContext() if method == "spawn" else None,
    )
    monkeypatch.setattr(
        guardian,
        "_forbidden_pre_gate_modules",
        lambda: [],
    )

    guardian._run_gpu_phased_sglang_server_sentinel(
        plan_path=str(plan_path),
        token="sentinel-token",
        expected_parent_pid=123,
        gate_path=str(gate_path),
        ledger_path=str(ledger_path),
        prepare_deadline_monotonic=time.monotonic() + 30.0,
    )

    payload = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert payload["phase"] == "exited"
    assert payload["cleanup_reason"] == f"signal:{int(signal.SIGUSR1)}"
    assert cleanup_calls == [__import__("os").getpid()]
    assert len(constructed_server_args) == 1
    assert constructed_server_args[0].host == "::1"
    assert launch_targets == [qwen38_tms.launch_server if expected_preload else upstream_launch_server]


@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="the guardian identity contract requires Linux procfs/prctl",
)
def test_eight_cold_guardian_cli_processes_arm_and_close_exactly(
    tmp_path: Path,
):
    guardian = importlib.import_module(
        "slime.backends.sglang_utils.gpu_phased_sglang_guardian"
    )
    from openevolve_adapted.examples.gpu_mode.local_worker_supervisor import (
        cleanup_external_process_closure,
        process_identity_matches,
        read_proc_stat,
    )

    repo_root = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        part
        for part in (str(repo_root), environment.get("PYTHONPATH"))
        if part
    )
    prepare_deadline = time.monotonic() + 30.0
    processes: list[subprocess.Popen] = []
    identities: list[tuple[int, int]] = []
    runtime_records: list[dict] = []

    try:
        for slot_index in range(8):
            runtime_root = tmp_path / f"guardian-{slot_index}"
            runtime_root.mkdir(mode=0o700)
            token = f"cold-guardian-{slot_index}"
            plan_path = runtime_root / "server-plan.json"
            gate_path = runtime_root / "activate.gate"
            ledger_path = runtime_root / "guardian.json"
            sentinel_ledger_path = runtime_root / "sentinel.json"
            stdout_path = runtime_root / "stdout.log"
            stderr_path = runtime_root / "stderr.log"
            plan_path.write_text(
                json.dumps(
                    {
                        "schema_version": (
                            guardian.GPU_PHASED_SGLANG_PLAN_SCHEMA
                        ),
                        "token": token,
                        "server_args": {
                            "host": "127.0.0.1",
                            "port": 30000 + slot_index,
                            "api_key": None,
                        },
                    },
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            plan_path.chmod(0o600)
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
            processes.append(process)
            runtime_records.append(
                {
                    "process": process,
                    "token": token,
                    "ledger_path": ledger_path,
                    "sentinel_ledger_path": sentinel_ledger_path,
                    "stderr_path": stderr_path,
                }
            )

        armed_records: list[tuple[dict, dict, dict]] = []
        while time.monotonic() < prepare_deadline:
            armed_records = []
            for record in runtime_records:
                guardian_payload = (
                    json.loads(
                        record["ledger_path"].read_text(encoding="utf-8")
                    )
                    if record["ledger_path"].exists()
                    else None
                )
                sentinel_payload = (
                    json.loads(
                        record["sentinel_ledger_path"].read_text(
                            encoding="utf-8"
                        )
                    )
                    if record["sentinel_ledger_path"].exists()
                    else None
                )
                if (
                    isinstance(guardian_payload, dict)
                    and guardian_payload.get("phase") == "armed"
                    and isinstance(sentinel_payload, dict)
                    and sentinel_payload.get("phase") == "armed"
                ):
                    armed_records.append(
                        (record, guardian_payload, sentinel_payload)
                    )
            if len(armed_records) == 8:
                break
            if any(process.poll() is not None for process in processes):
                break
            time.sleep(0.02)

        failure_details = [
            {
                "returncode": record["process"].poll(),
                "guardian": (
                    json.loads(
                        record["ledger_path"].read_text(encoding="utf-8")
                    )
                    if record["ledger_path"].exists()
                    else None
                ),
                "sentinel": (
                    json.loads(
                        record["sentinel_ledger_path"].read_text(
                            encoding="utf-8"
                        )
                    )
                    if record["sentinel_ledger_path"].exists()
                    else None
                ),
                "stderr": record["stderr_path"].read_text(
                    encoding="utf-8",
                    errors="replace",
                ),
            }
            for record in runtime_records
        ]
        assert len(armed_records) == 8, failure_details

        for record, guardian_payload, sentinel_payload in armed_records:
            assert guardian_payload["token"] == record["token"]
            assert sentinel_payload["token"] == record["token"]
            assert guardian_payload["guardian_pid"] == record["process"].pid
            assert (
                guardian_payload["guardian_pgid"]
                == guardian_payload["guardian_pid"]
            )
            assert (
                guardian_payload["prepare_deadline_monotonic"]
                == prepare_deadline
            )
            assert (
                sentinel_payload["prepare_deadline_monotonic"]
                == prepare_deadline
            )
            assert guardian_payload["pre_gate_forbidden_modules"] == []
            assert sentinel_payload["pre_gate_forbidden_modules"] == []
            guardian_identity = (
                guardian_payload["guardian_pid"],
                guardian_payload["guardian_start_time_ticks"],
            )
            sentinel_identity = (
                sentinel_payload["sentinel_pid"],
                sentinel_payload["sentinel_start_time_ticks"],
            )
            guardian_stat = read_proc_stat(guardian_identity[0])
            sentinel_stat = read_proc_stat(sentinel_identity[0])
            assert guardian_stat is not None
            assert sentinel_stat is not None
            assert guardian_stat.start_time_ticks == guardian_identity[1]
            assert sentinel_stat.start_time_ticks == sentinel_identity[1]
            identities.extend((guardian_identity, sentinel_identity))

        for process in processes:
            process.terminate()
        for process in processes:
            assert process.wait(timeout=10.0) == 0

        for record in runtime_records:
            guardian_payload = json.loads(
                record["ledger_path"].read_text(encoding="utf-8")
            )
            sentinel_payload = json.loads(
                record["sentinel_ledger_path"].read_text(encoding="utf-8")
            )
            assert guardian_payload["phase"] == "exited"
            assert guardian_payload["closure_status"] == "closed"
            assert sentinel_payload["phase"] == "exited"
            assert sentinel_payload["closure_status"] == "closed"
        assert all(
            not process_identity_matches(pid, start_time_ticks)
            for pid, start_time_ticks in identities
        )
    finally:
        cleanup_identities = list(identities)
        for process in processes:
            stat = read_proc_stat(process.pid)
            if stat is not None:
                cleanup_identities.append(
                    (process.pid, stat.start_time_ticks)
                )
        if cleanup_identities:
            cleanup_external_process_closure(cleanup_identities)
        for process in processes:
            if process.poll() is None:
                process.kill()
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
