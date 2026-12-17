from __future__ import annotations

import asyncio
import json
import os
import shutil
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from slime.ray import gpu_phased_verifier as phased


class _FakeRay:
    def __init__(self, gpu_id=3):
        self._gpu_id = gpu_id
        self.killed = []
        self.canceled = []
        self.util = SimpleNamespace(get_node_ip_address=lambda: "10.0.0.1")

    def get_gpu_ids(self):
        return [self._gpu_id]

    def get_runtime_context(self):
        return SimpleNamespace(get_node_id=lambda: "node-1")

    def kill(self, actor, *, no_restart):
        self.killed.append((actor, no_restart))

    def get(self, value, timeout=None):
        if isinstance(value, _FakeObjectRef):
            if not value.ready:
                raise TimeoutError("blackhole ref")
            return value.value
        return value

    def wait(self, refs, *, num_returns, timeout):
        return list(refs[:num_returns]), list(refs[num_returns:])

    def cancel(self, ref, **kwargs):
        self.canceled.append((ref, kwargs))


class _RemoteValue:
    def __init__(self, value):
        self.value = value

    def remote(self):
        return self.value


class _RemoteCall:
    def __init__(self, fn):
        self.fn = fn

    def remote(self, *args, **kwargs):
        return self.fn(*args, **kwargs)


class _FakeObjectRef:
    def __init__(self, value=None, *, ready=True):
        self.value = value
        self.ready = ready


class _CancellationRay(_FakeRay):
    def __init__(self):
        super().__init__(gpu_id=0)
        self.wait_calls = 0

    def get(self, value, timeout=None):
        if isinstance(value, _FakeObjectRef):
            if not value.ready:
                raise TimeoutError("blackhole ref")
            return value.value
        return value

    def wait(self, refs, *, num_returns, timeout):
        self.wait_calls += 1
        ready = [ref for ref in refs if not isinstance(ref, _FakeObjectRef) or ref.ready]
        done = ready[:num_returns]
        return done, [ref for ref in refs if ref not in done]


class _CancellationActor:
    def __init__(self, runtime_root: Path):
        self.runtime_root = runtime_root
        self.close_calls = 0
        self.wait_ref = _FakeObjectRef(ready=False)
        self.start = _RemoteCall(self._start)
        self.wait = _RemoteCall(lambda _token: self.wait_ref)
        self.close = _RemoteCall(self._close)

    def _start(self, request_payload, _not_before, _gate_path):
        request = phased.GPUVerifierRequest.from_dict(request_payload)
        token = "d" * 32
        attempt_dir = self.runtime_root / token
        attempt_dir.mkdir(mode=0o700, exist_ok=True)
        stat = phased.read_proc_stat(os.getpid())
        assert stat is not None
        started = phased.SupervisorStarted(
            identity=request.identity,
            token=token,
            supervisor_pid=os.getpid(),
            supervisor_pgid=os.getpgrp(),
            supervisor_start_time_ticks=stat.start_time_ticks,
            ledger_path=str(attempt_dir / "supervisor_ledger.json"),
            output_path=str(attempt_dir / "output.json"),
            attempt_dir=str(attempt_dir),
            spawned_at_ns=1,
        )
        return _FakeObjectRef(
            {
                **phased.asdict(started),
                "identity": phased.asdict(started.identity),
            }
        )

    def _close(self):
        self.close_calls += 1
        return _FakeObjectRef(
            {
                "slot_index": 0,
                "closed": True,
                "supervisor_closure_proven": True,
                "starting_token": None,
                "active_token": None,
            }
        )


class _CloseBlackholeActor:
    def __init__(self):
        self.close_ref = _FakeObjectRef(ready=False)
        self.close = _RemoteCall(lambda: self.close_ref)


class _LifecycleActor:
    def __init__(self, state):
        self.lifecycle_state = _RemoteValue(state)


class _CanaryActor:
    def __init__(self, *, runtime_root: Path, ledger_overrides=None):
        self.runtime_root = runtime_root
        self.ledger_overrides = dict(ledger_overrides or {})
        self.request = None
        self.started = None
        self.start = _RemoteCall(
            lambda *args: _FakeObjectRef(self._start(*args))
        )
        self.wait = _RemoteCall(
            lambda *args: _FakeObjectRef(self._wait(*args))
        )
        self.cleanup = _RemoteCall(lambda _token: {"phase": "not_active"})
        self.close = _RemoteCall(
            lambda: _FakeObjectRef(
                {
                    "slot_index": 0,
                    "closed": True,
                    "supervisor_closure_proven": True,
                    "starting_token": None,
                    "active_token": None,
                    "waiting_token": None,
                }
            )
        )

    def _start(self, request_payload, _not_before, _gate_path):
        self.request = phased.GPUVerifierRequest.from_dict(request_payload)
        token = "c" * 32
        attempt_dir = self.runtime_root / token
        attempt_dir.mkdir(mode=0o700)
        stat = phased.read_proc_stat(os.getpid())
        assert stat is not None
        self.started = phased.SupervisorStarted(
            identity=self.request.identity,
            token=token,
            supervisor_pid=os.getpid(),
            supervisor_pgid=os.getpgrp(),
            supervisor_start_time_ticks=stat.start_time_ticks,
            ledger_path=str(attempt_dir / "supervisor_ledger.json"),
            output_path=str(attempt_dir / "output.json"),
            attempt_dir=str(attempt_dir),
            spawned_at_ns=1,
        )
        return {
            **phased.asdict(self.started),
            "identity": phased.asdict(self.started.identity),
        }

    def _wait(self, token):
        assert self.request is not None
        assert self.started is not None
        assert token == self.started.token
        ledger = {
            "schema_version": phased.SUPERVISOR_LEDGER_SCHEMA,
            "token": token,
            "phase": "exited",
            "supervisor_pid": self.started.supervisor_pid,
            "supervisor_pgid": self.started.supervisor_pgid,
            "supervisor_start_time_ticks": self.started.supervisor_start_time_ticks,
            "cuda_visible_devices": "0",
            "spawned_at_ns": 1,
            "armed_at_ns": 2,
            "exited_at_ns": 4,
            "closure_status": "closed",
            "remaining_descendants": [],
            "events": [
                {"phase": "worker_spawned", "time_ns": 3},
                {"phase": "exited", "time_ns": 4},
            ],
            **self.ledger_overrides,
        }
        return phased.GPUVerifierOutcome(
            identity=self.request.identity,
            slot_index=0,
            ray_gpu_id="0",
            cuda_visible_devices="0",
            status="preflight_ok",
            payload={
                "status": "preflight_ok",
                "environment": {
                    "visible_devices": ["NVIDIA H200"],
                    "gpu_type_match": True,
                    "cuda_visible_devices": "0",
                },
            },
            request_payload_sha256=self.request.payload_sha256,
            supervisor=phased.SupervisorLedger.from_dict(ledger),
            source_runtime_environment_path=None,
            source_runtime_root=None,
            ownership_token=None,
        ).to_dict()


class _FinishedProcess:
    pid = 999_999_999

    def wait(self, timeout=None):
        return 0


class _BlockingSingleWaitProcess:
    pid = 999_999_998

    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()
        self.wait_calls = 0

    def wait(self, timeout=None):
        self.wait_calls += 1
        if self.wait_calls != 1:
            raise RuntimeError("process.wait called more than once")
        self.entered.set()
        if not self.release.wait(timeout=5):
            raise TimeoutError("fake process was not released")
        return 0


def _run_request(*, retry_index=0):
    code = "def kernel(x):\n    return x\n"
    return phased.GPUVerifierRequest(
        identity=phased.VerifierAttemptIdentity(
            rollout_id=4,
            child_attempt_id="attempt-7",
            child_id="child-7",
            code_sha256=phased._code_sha256(code),
            retry_index=retry_index,
        ),
        problem_id="trimul",
        target_id="h200",
        code=code,
    )


def _make_actor(monkeypatch, tmp_path, *, gpu_id=3, cvd="3"):
    monkeypatch.setattr(phased, "ray", _FakeRay(gpu_id))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", cvd)
    monkeypatch.setenv("TT_GPU_BOOTSTRAP_CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("TT_GPU_VERIFIER_CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES", "1")
    actor = phased._GPUPhasedVerifierActor(0, gpu_id, str(tmp_path))
    return actor


def _shutdown_actor(actor):
    actor._executor.shutdown(wait=True, cancel_futures=True)


def test_actor_uses_ray_cvd_and_clears_legacy_overrides(monkeypatch, tmp_path):
    actor = _make_actor(monkeypatch, tmp_path)
    try:
        description = asyncio.run(actor.describe())
        assert description["ray_gpu_id"] == "3"
        assert description["cuda_visible_devices"] == "3"
        assert os.environ.get("TT_GPU_BOOTSTRAP_CUDA_VISIBLE_DEVICES") is None
        assert os.environ.get("TT_GPU_VERIFIER_CUDA_VISIBLE_DEVICES") is None
        assert os.environ.get("RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES") is None
    finally:
        _shutdown_actor(actor)


def test_verifier_child_runtime_overrides_inherited_ray_noset_policies():
    runtime_env = phased._verifier_actor_runtime_env()

    assert runtime_env == {
        "env_vars": {key: "" for key in phased._RAY_NOSET_ENV_KEYS}
    }
    assert (
        runtime_env["env_vars"][
            "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES"
        ]
        == ""
    )


def test_pool_factory_applies_verifier_child_runtime_override(monkeypatch, tmp_path):
    captured_options = []

    class FactoryActor:
        def __init__(self, slot_index, gpu_id, runtime_root):
            self.describe = _RemoteValue(
                {
                    "slot_index": slot_index,
                    "ray_gpu_id": str(gpu_id),
                    "cuda_visible_devices": str(gpu_id),
                    "node_id": "node-1",
                    "source_runtime_root": runtime_root,
                }
            )

    class ConfiguredActor:
        def __init__(self, options):
            self.options = options

        def remote(self, *args):
            return FactoryActor(*args)

    class RemoteActorClass:
        @staticmethod
        def options(**options):
            captured_options.append(options)
            return ConfiguredActor(options)

    fake_ray = _FakeRay()
    monkeypatch.setattr(phased, "ray", fake_ray)
    monkeypatch.setattr(phased, "_remote_actor_class", lambda: RemoteActorClass)
    runtime_root = tmp_path / "factory-runtime"

    pool = phased.GPUPhasedVerifierPool.create(
        pg_layout=("pg", [1, 2], [0, 1]),
        expected_slots=2,
        runtime_root=runtime_root,
    )

    assert len(pool.descriptions) == 2
    assert [options["runtime_env"] for options in captured_options] == [
        phased._verifier_actor_runtime_env(),
        phased._verifier_actor_runtime_env(),
    ]
    shutil.rmtree(runtime_root)


def test_actor_rejects_bundle_gpu_identity_mismatch(monkeypatch, tmp_path):
    monkeypatch.setattr(phased, "ray", _FakeRay(4))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4")

    with pytest.raises(RuntimeError, match="does not match placement bundle GPU id"):
        phased._GPUPhasedVerifierActor(0, 3, str(tmp_path))


def test_actor_reserves_token_while_supervisor_is_starting(monkeypatch, tmp_path):
    actor = _make_actor(monkeypatch, tmp_path)
    entered = threading.Event()
    release = threading.Event()

    def fake_spawn(request, token, attempt_dir, _not_before, _start_gate_path):
        entered.set()
        assert release.wait(timeout=5)
        started = phased.SupervisorStarted(
            identity=request.identity,
            token=token,
            supervisor_pid=os.getpid(),
            supervisor_pgid=os.getpgrp(),
            supervisor_start_time_ticks=phased.read_proc_stat(os.getpid()).start_time_ticks,
            ledger_path=str(attempt_dir / "ledger.json"),
            output_path=str(attempt_dir / "output.json"),
            attempt_dir=str(attempt_dir),
            spawned_at_ns=1,
        )
        return _FinishedProcess(), started

    monkeypatch.setattr(actor, "_spawn_supervisor", fake_spawn)

    async def exercise():
        first = asyncio.create_task(actor.start(_run_request().to_dict()))
        deadline = asyncio.get_running_loop().time() + 5.0
        while not entered.is_set():
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError("fake supervisor did not enter")
            await asyncio.sleep(0.01)
        with pytest.raises(RuntimeError, match="already has an active attempt"):
            await actor.start(_run_request(retry_index=1).to_dict())
        release.set()
        deadline = asyncio.get_running_loop().time() + 5.0
        while not first.done():
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError("first actor start did not complete")
            await asyncio.sleep(0.01)
        await first

    try:
        asyncio.run(exercise())
    finally:
        actor._active = None
        _shutdown_actor(actor)


def test_actor_close_joins_inflight_wait_without_second_process_wait(
    monkeypatch,
    tmp_path,
):
    actor = _make_actor(monkeypatch, tmp_path)
    request = _run_request()
    token = "e" * 32
    attempt_dir = actor.attempt_root / token
    attempt_dir.mkdir(mode=0o700)
    output_path = attempt_dir / "output.json"
    ledger_path = attempt_dir / "supervisor_ledger.json"
    output_path.write_text(json.dumps({"status": "success"}), encoding="utf-8")
    process = _BlockingSingleWaitProcess()
    started = phased.SupervisorStarted(
        identity=request.identity,
        token=token,
        supervisor_pid=process.pid,
        supervisor_pgid=process.pid,
        supervisor_start_time_ticks=1,
        ledger_path=str(ledger_path),
        output_path=str(output_path),
        attempt_dir=str(attempt_dir),
        spawned_at_ns=1,
    )
    actor._active = phased._ActiveAttempt(
        request=request,
        token=token,
        attempt_dir=attempt_dir,
        output_path=output_path,
        ledger_path=ledger_path,
        process=process,
        started=started,
    )

    ledger = {
        "schema_version": phased.SUPERVISOR_LEDGER_SCHEMA,
        "token": token,
        "phase": "exited",
        "supervisor_pid": process.pid,
        "supervisor_pgid": process.pid,
        "supervisor_start_time_ticks": 1,
        "cuda_visible_devices": "3",
        "spawned_at_ns": 1,
        "armed_at_ns": 2,
        "exited_at_ns": 3,
        "closure_status": "closed",
        "remaining_descendants": [],
        "events": [],
    }

    async def fake_cleanup(observed_token):
        assert observed_token == token
        ledger_path.write_text(json.dumps(ledger), encoding="utf-8")
        process.release.set()
        return ledger

    monkeypatch.setattr(actor, "cleanup", fake_cleanup)

    async def exercise():
        wait_task = asyncio.create_task(actor.wait(token))
        deadline = asyncio.get_running_loop().time() + 5.0
        while not process.entered.is_set():
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError("actor wait did not enter fake process")
            await asyncio.sleep(0.01)
        close_state = await actor.close()
        outcome = phased.GPUVerifierOutcome.from_dict(await wait_task)
        return close_state, outcome

    try:
        close_state, outcome = asyncio.run(exercise())
        assert process.wait_calls == 1
        assert close_state == {
            "slot_index": 0,
            "closed": True,
            "supervisor_closure_proven": True,
            "starting_token": None,
            "active_token": None,
            "waiting_token": None,
        }
        assert phased._supervisor_proves_closed(
            outcome.supervisor,
            expected_token=token,
        )
        assert actor._active is None
        assert actor._waiting_token is None
    finally:
        process.release.set()
        _shutdown_actor(actor)


def test_runtime_offer_is_directory_and_relinquish_is_clear_only(monkeypatch, tmp_path):
    actor = _make_actor(monkeypatch, tmp_path)
    request = _run_request()
    token = "a" * 32
    attempt_dir = actor.attempt_root / token
    attempt_dir.mkdir(mode=0o700)
    output_path = attempt_dir / "output.json"
    ledger_path = attempt_dir / "supervisor_ledger.json"
    output_path.write_text(
        json.dumps({"status": "success", "environment": {"cuda_visible_devices": "3"}}),
        encoding="utf-8",
    )
    stat = phased.read_proc_stat(os.getpid())
    assert stat is not None
    ledger = {
        "schema_version": phased.SUPERVISOR_LEDGER_SCHEMA,
        "token": token,
        "phase": "exited",
        "supervisor_pid": os.getpid(),
        "supervisor_pgid": os.getpgrp(),
        "supervisor_start_time_ticks": stat.start_time_ticks,
        "cuda_visible_devices": "3",
        "spawned_at_ns": 1,
        "armed_at_ns": 2,
        "exited_at_ns": 3,
        "closure_status": "closed",
        "remaining_descendants": [],
        "events": [],
    }
    ledger_path.write_text(json.dumps(ledger), encoding="utf-8")
    started = phased.SupervisorStarted(
        identity=request.identity,
        token=token,
        supervisor_pid=os.getpid(),
        supervisor_pgid=os.getpgrp(),
        supervisor_start_time_ticks=stat.start_time_ticks,
        ledger_path=str(ledger_path),
        output_path=str(output_path),
        attempt_dir=str(attempt_dir),
        spawned_at_ns=1,
    )
    actor._active = phased._ActiveAttempt(
        request=request,
        token=token,
        attempt_dir=attempt_dir,
        output_path=output_path,
        ledger_path=ledger_path,
        process=_FinishedProcess(),
        started=started,
    )

    async def wait_for_outcome():
        task = asyncio.create_task(actor.wait(token))
        deadline = asyncio.get_running_loop().time() + 5.0
        while not task.done():
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError("actor wait did not complete")
            await asyncio.sleep(0.01)
        return await task

    try:
        outcome = phased.GPUVerifierOutcome.from_dict(asyncio.run(wait_for_outcome()))
        assert outcome.source_runtime_environment_path == str(attempt_dir)
        assert outcome.source_runtime_root == str(actor.attempt_root)
        assert outcome.ownership_token == token
        assert Path(outcome.source_runtime_environment_path).is_dir()
        assert Path(outcome.source_runtime_environment_path).name == token

        manager_target = tmp_path.parent / f"{tmp_path.name}-manager-owned"
        os.replace(attempt_dir, manager_target)
        assert asyncio.run(actor.relinquish_runtime(outcome.to_dict()["identity"], token))
        assert asyncio.run(actor.relinquish_runtime(outcome.to_dict()["identity"], token))
        shutil.rmtree(actor.pool_runtime_root)
        assert manager_target.is_dir()
        shutil.rmtree(manager_target)
    finally:
        _shutdown_actor(actor)


def test_outcome_runtime_ownership_is_all_or_none():
    request = _run_request()
    with pytest.raises(ValueError, match="must be supplied together"):
        phased.GPUVerifierOutcome(
            identity=request.identity,
            slot_index=0,
            ray_gpu_id="0",
            cuda_visible_devices="0",
            status="success",
            payload={},
            request_payload_sha256=request.payload_sha256,
            supervisor=None,
            source_runtime_environment_path="/tmp/source/token",
            source_runtime_root=None,
            ownership_token=None,
        )


def test_pool_rejects_outcome_slot_sha_and_cuda_binding_mismatch(tmp_path):
    request = _run_request()
    pool = phased.GPUPhasedVerifierPool(
        actors=(object(),),
        descriptions=(
            {
                "slot_index": 0,
                "ray_gpu_id": "3",
                "cuda_visible_devices": "3",
                "node_id": "node-1",
                "source_runtime_root": str(tmp_path / "attempts"),
            },
        ),
        runtime_root=tmp_path,
        per_attempt_watchdog_seconds=610,
    )
    outcome = phased.GPUVerifierOutcome(
        identity=request.identity,
        slot_index=0,
        ray_gpu_id="3",
        cuda_visible_devices="3",
        status="success",
        payload={},
        request_payload_sha256=request.payload_sha256,
        supervisor=None,
        source_runtime_environment_path=None,
        source_runtime_root=None,
        ownership_token=None,
    )

    pool._validate_outcome_binding(outcome, request=request, slot_index=0)
    with pytest.raises(phased.GPUVerifierContractError, match="slot mismatch"):
        pool._validate_outcome_binding(replace(outcome, slot_index=1), request=request, slot_index=0)
    with pytest.raises(phased.GPUVerifierContractError, match="payload SHA mismatch"):
        pool._validate_outcome_binding(
            replace(outcome, request_payload_sha256="0" * 64),
            request=request,
            slot_index=0,
        )
    with pytest.raises(phased.GPUVerifierContractError, match="CUDA binding mismatch"):
        pool._validate_outcome_binding(
            replace(outcome, cuda_visible_devices="4"),
            request=request,
            slot_index=0,
        )


def test_quarantined_slot_persists_and_reduces_next_wave_capacity(monkeypatch, tmp_path):
    fake_ray = _FakeRay()
    monkeypatch.setattr(phased, "ray", fake_ray)
    actors = tuple(object() for _ in range(4))
    descriptions = tuple(
        {
            "slot_index": index,
            "ray_gpu_id": str(index),
            "cuda_visible_devices": str(index),
            "node_id": "node-1",
            "source_runtime_root": str(tmp_path / f"slot_{index}" / "attempts"),
        }
        for index in range(4)
    )
    pool = phased.GPUPhasedVerifierPool(
        actors=actors,
        descriptions=descriptions,
        runtime_root=tmp_path,
        per_attempt_watchdog_seconds=610,
    )

    assert phased.DEFAULT_SLOT_COUNT == 4
    assert pool.available_slot_count() == 4
    pool._quarantine_slot(3, "actor died")
    assert pool.available_slot_count() == 3
    assert pool._available_slot_indices() == (0, 1, 2)
    assert pool.quarantined_slots == {3: "actor died"}
    assert fake_ray.killed == []
    with pytest.raises(
        phased.GPUPhasedVerifierError,
        match="quarantined slot closure was not proven: 3",
    ):
        pool.assert_quiescent()


def test_infra_retry_requires_exact_closed_supervisor_ledger(tmp_path):
    request = _run_request()
    token = "b" * 32
    stat = phased.read_proc_stat(os.getpid())
    assert stat is not None
    ledger_path = tmp_path / "ledger.json"
    started = phased.SupervisorStarted(
        identity=request.identity,
        token=token,
        supervisor_pid=os.getpid(),
        supervisor_pgid=os.getpgrp(),
        supervisor_start_time_ticks=stat.start_time_ticks,
        ledger_path=str(ledger_path),
        output_path=str(tmp_path / "output.json"),
        attempt_dir=str(tmp_path),
        spawned_at_ns=1,
    )

    without_started = phased._infra_outcome(
        request,
        slot_index=0,
        message="start failed without ledger",
    )
    assert without_started.retryable is False

    ledger = {
        "schema_version": phased.SUPERVISOR_LEDGER_SCHEMA,
        "token": token,
        "phase": "armed",
        "supervisor_pid": os.getpid(),
        "supervisor_pgid": os.getpgrp(),
        "supervisor_start_time_ticks": stat.start_time_ticks,
        "closure_status": None,
        "remaining_descendants": [],
    }
    ledger_path.write_text(json.dumps(ledger), encoding="utf-8")
    armed = phased._infra_outcome(
        request,
        slot_index=0,
        message="wait failed",
        started=started,
    )
    assert armed.retryable is False

    ledger.update(phase="exited", closure_status="closed")
    ledger["exited_at_ns"] = 3
    ledger_path.write_text(json.dumps(ledger), encoding="utf-8")
    closed = phased._infra_outcome(
        request,
        slot_index=0,
        message="payload was corrupt after clean closure",
        started=started,
    )
    assert closed.retryable is True


def test_unproven_attempt_closure_blocks_quiescence_barrier(monkeypatch, tmp_path):
    fake_ray = _FakeRay()
    monkeypatch.setattr(phased, "ray", fake_ray)
    state = {
        "slot_index": 0,
        "starting_token": None,
        "active_token": None,
        "runtime_offer_token": None,
    }
    pool = phased.GPUPhasedVerifierPool(
        actors=(_LifecycleActor(state),),
        descriptions=(
            {
                "slot_index": 0,
                "ray_gpu_id": "0",
                "cuda_visible_devices": "0",
                "node_id": "node-1",
                "source_runtime_root": str(tmp_path),
            },
        ),
        runtime_root=tmp_path,
        per_attempt_watchdog_seconds=610,
    )
    pool.assert_quiescent()

    request = _run_request()
    pool._mark_unproven_closure(request, "pending_start failed before ledger")
    with pytest.raises(phased.GPUPhasedVerifierError, match="closure was not proven"):
        pool.assert_quiescent()


def test_actor_live_token_blocks_quiescence_barrier(monkeypatch, tmp_path):
    fake_ray = _FakeRay()
    monkeypatch.setattr(phased, "ray", fake_ray)
    state = {
        "slot_index": 0,
        "starting_token": "still-starting",
        "active_token": None,
        "runtime_offer_token": None,
    }
    pool = phased.GPUPhasedVerifierPool(
        actors=(_LifecycleActor(state),),
        descriptions=(
            {
                "slot_index": 0,
                "ray_gpu_id": "0",
                "cuda_visible_devices": "0",
                "node_id": "node-1",
                "source_runtime_root": str(tmp_path),
            },
        ),
        runtime_root=tmp_path,
        per_attempt_watchdog_seconds=610,
    )

    with pytest.raises(phased.GPUPhasedVerifierError, match="starting_token"):
        pool.assert_quiescent()


def _canary_pool(monkeypatch, runtime_root, *, ledger_overrides=None):
    fake_ray = _FakeRay(gpu_id=0)
    monkeypatch.setattr(phased, "ray", fake_ray)
    actor = _CanaryActor(
        runtime_root=runtime_root,
        ledger_overrides=ledger_overrides,
    )
    pool = phased.GPUPhasedVerifierPool(
        actors=(actor,),
        descriptions=(
            {
                "slot_index": 0,
                "ray_gpu_id": "0",
                "cuda_visible_devices": "0",
                "node_id": "node-1",
                "source_runtime_root": str(runtime_root),
            },
        ),
        runtime_root=runtime_root,
        per_attempt_watchdog_seconds=610,
    )
    return pool, fake_ray


def test_canary_accepts_only_strictly_closed_supervisor(monkeypatch, tmp_path):
    runtime_root = tmp_path / "canary-valid"
    runtime_root.mkdir()
    pool, _fake_ray = _canary_pool(monkeypatch, runtime_root)

    outcomes = pool.canary(
        rollout_id=9,
        problem_id="trimul",
        target_id="h200",
    )

    assert len(outcomes) == 1
    assert phased._supervisor_proves_closed(
        outcomes[0].supervisor,
        expected_token="c" * 32,
    )
    assert pool._unproven_attempt_closures == {}
    assert pool.quarantined_slots == {}
    pool.close()


@pytest.mark.parametrize(
    "ledger_overrides",
    [
        {"schema_version": "wrong_supervisor_schema"},
        {"remaining_descendants": [12345]},
    ],
)
def test_canary_rejects_and_records_unproven_supervisor_closure(
    monkeypatch,
    tmp_path,
    ledger_overrides,
):
    runtime_root = tmp_path / "canary-invalid"
    runtime_root.mkdir()
    pool, fake_ray = _canary_pool(
        monkeypatch,
        runtime_root,
        ledger_overrides=ledger_overrides,
    )

    with pytest.raises(phased.GPUPhasedVerifierError, match="canary failed"):
        pool.canary(
            rollout_id=9,
            problem_id="trimul",
            target_id="h200",
        )

    attempt_key = "9:gpu-preflight-canary-slot-0:0"
    assert attempt_key in pool._unproven_attempt_closures
    assert 0 in pool.quarantined_slots
    assert fake_ray.killed


def _indexed_run_request(index: int, *, retry_index: int = 0):
    code = f"def kernel_{index}(x):\n    return x\n"
    return phased.GPUVerifierRequest(
        identity=phased.VerifierAttemptIdentity(
            rollout_id=12,
            child_attempt_id=f"attempt-{index}",
            child_id=f"child-{index}",
            code_sha256=phased._code_sha256(code),
            retry_index=retry_index,
        ),
        problem_id="trimul",
        target_id="h200",
        code=code,
    )


class _DispatchRef(_FakeObjectRef):
    def __init__(self, value, *, kind, original_index=None, retry_index=None):
        super().__init__(value)
        self.kind = kind
        self.original_index = original_index
        self.retry_index = retry_index


class _WorkConservingRay(_FakeRay):
    def __init__(self, completion_order):
        super().__init__(gpu_id=0)
        self.completion_order = list(completion_order)

    def wait(self, refs, *, num_returns, timeout):
        del timeout
        start_refs = [ref for ref in refs if getattr(ref, "kind", None) == "start"]
        if start_refs:
            done = start_refs[:num_returns]
            return done, [ref for ref in refs if ref not in done]
        close_refs = [ref for ref in refs if getattr(ref, "kind", None) == "close"]
        if close_refs:
            done = close_refs[:num_returns]
            return done, [ref for ref in refs if ref not in done]
        if self.completion_order:
            expected = self.completion_order[0]
            if not isinstance(expected, tuple):
                expected = (expected, 0)
            for ref in refs:
                if (
                    getattr(ref, "kind", None) == "wait"
                    and (ref.original_index, ref.retry_index) == expected
                ):
                    self.completion_order.pop(0)
                    return [ref], [item for item in refs if item is not ref]
        return [], list(refs)


class _FirstWaitGetFailureRay(_WorkConservingRay):
    """Make the first wait result unreadable after its supervisor exits."""

    def get(self, value, timeout=None):
        if (
            isinstance(value, _DispatchRef)
            and value.kind == "wait"
            and value.retry_index == 0
        ):
            raise TimeoutError("injected late actor wait")
        return super().get(value, timeout=timeout)


class _WorkConservingActor:
    def __init__(
        self,
        slot_index,
        source_root,
        *,
        infra_attempts=(),
        discard_fails=False,
    ):
        self.slot_index = slot_index
        self.source_root = Path(source_root)
        self.source_root.mkdir(parents=True)
        self.infra_attempts = set(infra_attempts)
        self.noninfra_statuses = {}
        self.discard_fails = discard_fails
        self.starts = []
        self.close_calls = 0
        self._counter = 0
        self._attempts = {}
        self._runtime_offer = None
        self.start = _RemoteCall(self._start)
        self.wait = _RemoteCall(self._wait)
        self.relinquish_runtime = _RemoteCall(self._relinquish_runtime)
        self.discard_superseded_runtime = _RemoteCall(
            self._discard_superseded_runtime
        )
        self.close = _RemoteCall(self._close)

    @staticmethod
    def _request_index(request):
        return int(request.identity.child_id.rsplit("-", 1)[1])

    def _start(self, request_payload, _not_before, _gate_path):
        request = phased.GPUVerifierRequest.from_dict(request_payload)
        original_index = self._request_index(request)
        if self._runtime_offer is not None:
            raise RuntimeError("fake actor still owns a runtime")
        self.starts.append((original_index, request.identity.retry_index))
        self._counter += 1
        token = f"{self.slot_index:02x}{self._counter:030x}"
        attempt_dir = self.source_root / token
        attempt_dir.mkdir(mode=0o700)
        started = phased.SupervisorStarted(
            identity=request.identity,
            token=token,
            supervisor_pid=os.getpid(),
            supervisor_pgid=os.getpgrp(),
            supervisor_start_time_ticks=1,
            ledger_path=str(attempt_dir / "supervisor_ledger.json"),
            output_path=str(attempt_dir / "output.json"),
            attempt_dir=str(attempt_dir),
            spawned_at_ns=1,
        )
        self._attempts[token] = (request, attempt_dir, started)
        return _DispatchRef(
            {
                **phased.asdict(started),
                "identity": phased.asdict(started.identity),
            },
            kind="start",
            original_index=original_index,
            retry_index=request.identity.retry_index,
        )

    def _wait(self, token):
        request, attempt_dir, started = self._attempts.pop(token)
        original_index = self._request_index(request)
        ledger = phased.SupervisorLedger.from_dict(
            {
                "schema_version": phased.SUPERVISOR_LEDGER_SCHEMA,
                "token": token,
                "phase": "exited",
                "supervisor_pid": started.supervisor_pid,
                "supervisor_pgid": started.supervisor_pgid,
                "supervisor_start_time_ticks": started.supervisor_start_time_ticks,
                "cuda_visible_devices": str(self.slot_index),
                "spawned_at_ns": 1,
                "armed_at_ns": 2,
                "exited_at_ns": 3,
                "closure_status": "closed",
                "remaining_descendants": [],
                "events": [],
            }
        )
        attempt_key = (original_index, request.identity.retry_index)
        infra = attempt_key in self.infra_attempts
        status = (
            "infra_failure"
            if infra
            else self.noninfra_statuses.get(attempt_key, "completed")
        )
        outcome = phased.GPUVerifierOutcome(
            identity=request.identity,
            slot_index=self.slot_index,
            ray_gpu_id=str(self.slot_index),
            cuda_visible_devices=str(self.slot_index),
            status=status,
            payload={
                "status": status,
                "environment": {"cuda_visible_devices": str(self.slot_index)},
            },
            request_payload_sha256=request.payload_sha256,
            supervisor=ledger,
            source_runtime_environment_path=str(attempt_dir),
            source_runtime_root=str(self.source_root),
            ownership_token=token,
            infra_error="injected infrastructure failure" if infra else None,
            retryable=infra,
        )
        self._runtime_offer = (request.identity, token, attempt_dir)
        return _DispatchRef(
            outcome.to_dict(),
            kind="wait",
            original_index=original_index,
            retry_index=request.identity.retry_index,
        )

    def _relinquish_runtime(self, identity_payload, token):
        identity = phased.VerifierAttemptIdentity.from_dict(identity_payload)
        if self._runtime_offer is None:
            return _FakeObjectRef(False)
        offered_identity, offered_token, path = self._runtime_offer
        accepted = (
            identity == offered_identity
            and token == offered_token
            and not path.exists()
        )
        if accepted:
            self._runtime_offer = None
        return _FakeObjectRef(accepted)

    def _discard_superseded_runtime(self, logical_child_key, retry_index):
        if self.discard_fails:
            raise RuntimeError("injected discard RPC failure")
        if self._runtime_offer is None:
            return _FakeObjectRef(
                {"slot_index": self.slot_index, "discarded": False}
            )
        identity, token, path = self._runtime_offer
        assert identity.logical_child_key == logical_child_key
        assert retry_index > identity.retry_index
        shutil.rmtree(path)
        self._runtime_offer = None
        return _FakeObjectRef(
            {
                "slot_index": self.slot_index,
                "discarded": True,
                "ownership_token": token,
                "identity": phased.asdict(identity),
            }
        )

    def _close(self):
        self.close_calls += 1
        if self.discard_fails:
            raise RuntimeError("injected dead actor close failure")
        if self._runtime_offer is not None:
            shutil.rmtree(self._runtime_offer[2], ignore_errors=True)
            self._runtime_offer = None
        for _request, path, _started in self._attempts.values():
            shutil.rmtree(path, ignore_errors=True)
        self._attempts.clear()
        return _DispatchRef(
            {
                "slot_index": self.slot_index,
                "closed": True,
                "supervisor_closure_proven": True,
                "starting_token": None,
                "active_token": None,
                "waiting_token": None,
            },
            kind="close",
        )


def _work_conserving_pool(
    monkeypatch,
    runtime_root,
    *,
    slot_count,
    completion_order,
    infra_attempts=(),
    discard_failure_slots=(),
):
    fake_ray = _WorkConservingRay(completion_order)
    monkeypatch.setattr(phased, "ray", fake_ray)
    actors = tuple(
        _WorkConservingActor(
            slot_index,
            runtime_root / f"slot-{slot_index}",
            infra_attempts=infra_attempts,
            discard_fails=slot_index in set(discard_failure_slots),
        )
        for slot_index in range(slot_count)
    )
    pool = phased.GPUPhasedVerifierPool(
        actors=actors,
        descriptions=tuple(
            {
                "slot_index": slot_index,
                "ray_gpu_id": str(slot_index),
                "cuda_visible_devices": str(slot_index),
                "node_id": "node-1",
                "source_runtime_root": str(actor.source_root),
            }
            for slot_index, actor in enumerate(actors)
        ),
        runtime_root=runtime_root,
        per_attempt_watchdog_seconds=610,
    )
    return pool, actors, fake_ray


def _adopting_callback(pool, manager_root, observed):
    manager_root.mkdir()

    def callback(original_index, request, outcome):
        observed.append((original_index, request.identity.retry_index))
        if outcome.ownership_token is None:
            return
        source = Path(outcome.source_runtime_environment_path)
        target = manager_root / outcome.ownership_token
        os.replace(source, target)
        assert pool.relinquish_runtime(
            outcome.identity,
            outcome.ownership_token,
        )

    return callback


def _materialize_closed_supervisor_ledger(started):
    Path(started.ledger_path).write_text(
        json.dumps(
            {
                "schema_version": phased.SUPERVISOR_LEDGER_SCHEMA,
                "token": started.token,
                "phase": "exited",
                "supervisor_pid": started.supervisor_pid,
                "supervisor_pgid": started.supervisor_pgid,
                "supervisor_start_time_ticks": started.supervisor_start_time_ticks,
                "cuda_visible_devices": "0",
                "spawned_at_ns": 1,
                "armed_at_ns": 2,
                "exited_at_ns": 3,
                "closure_status": "closed",
                "remaining_descendants": [],
                "events": [],
            }
        ),
        encoding="utf-8",
    )
    return None


def test_dispatch_refills_early_and_returns_original_order(monkeypatch, tmp_path, caplog):
    runtime_root = tmp_path / "work-conserving"
    runtime_root.mkdir()
    pool, actors, _fake_ray = _work_conserving_pool(
        monkeypatch,
        runtime_root,
        slot_count=2,
        completion_order=[1, 2, 3, 0],
    )
    requests = [_indexed_run_request(index) for index in range(4)]
    observed = []
    callback = _adopting_callback(pool, tmp_path / "manager", observed)

    with caplog.at_level("INFO", logger=phased.__name__):
        outcomes = pool.dispatch(requests, on_final_outcome=callback)

    assert [outcome.identity.child_id for outcome in outcomes] == [
        f"child-{index}" for index in range(4)
    ]
    assert [index for index, _retry in observed] == [1, 2, 3, 0]
    assert (2, 0) in [item for actor in actors for item in actor.starts]
    assert any(
        "completed=1 total=4 unique_started=3 active=2 queued=1" in record.message
        for record in caplog.records
    )
    pool.close()


def test_dispatch_retries_once_at_same_original_index(monkeypatch, tmp_path):
    runtime_root = tmp_path / "retry-once"
    runtime_root.mkdir()
    pool, actors, _fake_ray = _work_conserving_pool(
        monkeypatch,
        runtime_root,
        slot_count=1,
        completion_order=[(0, 0), (0, 1)],
        infra_attempts={(0, 0)},
    )
    observed = []

    outcomes = pool.dispatch(
        [_indexed_run_request(0)],
        on_final_outcome=_adopting_callback(
            pool,
            tmp_path / "retry-manager",
            observed,
        ),
    )

    assert actors[0].starts == [(0, 0), (0, 1)]
    assert observed == [(0, 1)]
    assert outcomes[0].identity.retry_index == 1
    assert not pool._runtime_offers_by_token
    assert not pool._runtime_token_by_logical_child
    pool.close()


def test_dispatch_retry_refills_a_different_idle_healthy_slot(monkeypatch, tmp_path):
    runtime_root = tmp_path / "retry-other-slot"
    runtime_root.mkdir()
    pool, actors, fake_ray = _work_conserving_pool(
        monkeypatch,
        runtime_root,
        slot_count=2,
        completion_order=[1, (0, 0), (0, 1)],
        infra_attempts={(0, 0)},
        discard_failure_slots={0},
    )
    observed = []

    outcomes = pool.dispatch(
        [_indexed_run_request(0), _indexed_run_request(1)],
        on_final_outcome=_adopting_callback(
            pool,
            tmp_path / "retry-other-manager",
            observed,
        ),
    )

    assert actors[0].starts == [(0, 0)]
    assert actors[1].starts == [(1, 0), (0, 1)]
    assert observed == [(1, 0), (0, 1)]
    assert [outcome.identity.child_id for outcome in outcomes] == [
        "child-0",
        "child-1",
    ]
    assert pool.quarantined_slots == {
        0: "runtime discard RPC failed: RuntimeError: injected discard RPC failure"
    }
    assert pool._terminally_closed_quarantined_slots == {0}
    assert fake_ray.killed == []
    pool.close()
    assert [actor.close_calls for actor in actors] == [0, 1]
    assert fake_ray.killed == [(actor, True) for actor in actors]
    assert pool.closure_status()["closure_proven"] is True


def test_dispatch_noninfra_worker_timeout_is_final(monkeypatch, tmp_path):
    runtime_root = tmp_path / "worker-timeout"
    runtime_root.mkdir()
    pool, actors, _fake_ray = _work_conserving_pool(
        monkeypatch,
        runtime_root,
        slot_count=1,
        completion_order=[0],
    )
    actors[0].noninfra_statuses[(0, 0)] = "worker_timeout"
    observed = []

    outcomes = pool.dispatch(
        [_indexed_run_request(0)],
        on_final_outcome=_adopting_callback(
            pool,
            tmp_path / "timeout-manager",
            observed,
        ),
    )

    assert actors[0].starts == [(0, 0)]
    assert observed == [(0, 0)]
    assert outcomes[0].status == "worker_timeout"
    assert outcomes[0].is_infra_failure is False
    pool.close()


def test_wait_submission_failure_fail_closes_before_retry(monkeypatch, tmp_path):
    runtime_root = tmp_path / "wait-submit-failure"
    runtime_root.mkdir()
    pool, actors, _fake_ray = _work_conserving_pool(
        monkeypatch,
        runtime_root,
        slot_count=2,
        completion_order=[(0, 1)],
    )

    def fail_wait_submission(_token):
        raise RuntimeError("injected wait submission failure")

    actors[0].wait = _RemoteCall(fail_wait_submission)
    monkeypatch.setattr(
        phased,
        "_best_effort_cleanup",
        _materialize_closed_supervisor_ledger,
    )

    with pytest.raises(
        phased.GPUVerifierContractError,
        match="infrastructure failure without a permitted retry",
    ):
        pool.dispatch(
            [_indexed_run_request(0)],
            on_final_outcome=_adopting_callback(
                pool,
                tmp_path / "wait-submit-manager",
                [],
            ),
        )

    assert actors[0].starts == [(0, 0)]
    assert actors[1].starts == []
    assert [actor.close_calls for actor in actors] == [1, 1]
    assert pool._terminally_closed_quarantined_slots == set()
    assert pool.closure_status()["closure_proven"] is True
    assert pool._closed is True
    assert not runtime_root.exists()


def test_done_wait_get_failure_fail_closes_before_retry(monkeypatch, tmp_path):
    runtime_root = tmp_path / "done-wait-get-failure"
    runtime_root.mkdir()
    pool, actors, _initial_ray = _work_conserving_pool(
        monkeypatch,
        runtime_root,
        slot_count=2,
        completion_order=[],
    )
    fake_ray = _FirstWaitGetFailureRay(
        completion_order=[(0, 0), (0, 1)]
    )
    monkeypatch.setattr(phased, "ray", fake_ray)
    monkeypatch.setattr(
        phased,
        "_best_effort_cleanup",
        _materialize_closed_supervisor_ledger,
    )

    with pytest.raises(
        phased.GPUVerifierContractError,
        match="infrastructure failure without a permitted retry",
    ):
        pool.dispatch(
            [_indexed_run_request(0)],
            on_final_outcome=_adopting_callback(
                pool,
                tmp_path / "done-wait-manager",
                [],
            ),
        )

    assert actors[0].starts == [(0, 0)]
    assert actors[1].starts == []
    assert [actor.close_calls for actor in actors] == [1, 1]
    assert pool._terminally_closed_quarantined_slots == set()
    assert pool.closure_status()["closure_proven"] is True
    assert pool._closed is True
    assert not runtime_root.exists()


def test_manager_watchdog_without_wait_outcome_fail_closes_before_retry(
    monkeypatch,
    tmp_path,
):
    runtime_root = tmp_path / "watchdog-late-wait"
    runtime_root.mkdir()
    pool, actors, _initial_ray = _work_conserving_pool(
        monkeypatch,
        runtime_root,
        slot_count=2,
        completion_order=[],
    )
    pool.per_attempt_watchdog_seconds = 0.0
    fake_ray = _FirstWaitGetFailureRay(completion_order=[(0, 1)])
    monkeypatch.setattr(phased, "ray", fake_ray)
    monkeypatch.setattr(
        phased,
        "_best_effort_cleanup",
        _materialize_closed_supervisor_ledger,
    )

    with pytest.raises(
        phased.GPUVerifierContractError,
        match="infrastructure failure without a permitted retry",
    ):
        pool.dispatch(
            [_indexed_run_request(0)],
            on_final_outcome=_adopting_callback(
                pool,
                tmp_path / "watchdog-manager",
                [],
            ),
        )

    assert actors[0].starts == [(0, 0)]
    assert actors[1].starts == []
    assert [actor.close_calls for actor in actors] == [1, 1]
    assert pool._terminally_closed_quarantined_slots == set()
    assert pool.closure_status()["closure_proven"] is True
    assert pool._closed is True
    assert not runtime_root.exists()


def test_dispatch_second_infra_failure_is_final_after_ownership_transfer(monkeypatch, tmp_path):
    runtime_root = tmp_path / "retry-terminal"
    runtime_root.mkdir()
    pool, actors, fake_ray = _work_conserving_pool(
        monkeypatch,
        runtime_root,
        slot_count=1,
        completion_order=[(0, 0), (0, 1)],
        infra_attempts={(0, 0), (0, 1)},
    )

    observed = []
    outcomes = pool.dispatch(
        [_indexed_run_request(0)],
        on_final_outcome=_adopting_callback(pool, tmp_path / "manager", observed),
    )

    assert observed == [(0, 1)]
    assert actors[0].starts == [(0, 0), (0, 1)]
    assert outcomes[0].is_infra_failure is True
    assert outcomes[0].infra_error == "injected infrastructure failure"
    assert not pool._runtime_offers_by_token
    assert not pool._runtime_token_by_logical_child
    assert actors[0].close_calls == 0
    assert fake_ray.killed == []
    assert pool._closed is False
    pool.close()


def test_dispatch_closed_nonretryable_infra_refills_remaining_work(monkeypatch, tmp_path):
    runtime_root = tmp_path / "nonretryable-closed"
    runtime_root.mkdir()
    pool, actors, _fake_ray = _work_conserving_pool(
        monkeypatch, runtime_root, slot_count=1,
        completion_order=[0, 1], infra_attempts={(0, 0)},
    )
    original_wait = actors[0]._wait

    def nonretryable_wait(token):
        ref = original_wait(token)
        ref.value["retryable"] = False
        return ref

    actors[0].wait = _RemoteCall(nonretryable_wait)
    observed = []
    outcomes = pool.dispatch(
        [_indexed_run_request(0), _indexed_run_request(1)],
        on_final_outcome=_adopting_callback(pool, tmp_path / "manager", observed),
    )
    assert observed == [(0, 0), (1, 0)]
    assert actors[0].starts == [(0, 0), (1, 0)]
    assert [outcome.is_infra_failure for outcome in outcomes] == [True, False]
    pool.close()


@pytest.mark.parametrize("corruption", ["closure", "identity", "gpu_binding", "ownership"])
def test_dispatch_final_infra_still_rejects_unproven_contract(monkeypatch, tmp_path, corruption):
    runtime_root = tmp_path / corruption
    runtime_root.mkdir()
    pool, actors, _fake_ray = _work_conserving_pool(
        monkeypatch, runtime_root, slot_count=1,
        completion_order=[(0, 1)], infra_attempts={(0, 1)},
    )
    original_wait = actors[0]._wait

    def corrupt_wait(token):
        ref = original_wait(token)
        if corruption == "closure":
            ref.value["supervisor"]["closure_status"] = "unknown"
            ref.value["retryable"] = False
        elif corruption == "identity":
            ref.value["identity"]["child_id"] = "different-child"
        elif corruption == "gpu_binding":
            ref.value["ray_gpu_id"] = ""
            ref.value["cuda_visible_devices"] = ""
        else:
            ref.value["source_runtime_root"] = str(tmp_path / "wrong-root")
        return ref

    actors[0].wait = _RemoteCall(corrupt_wait)
    with pytest.raises(phased.GPUVerifierContractError):
        pool.dispatch(
            [_indexed_run_request(0, retry_index=1)],
            on_final_outcome=lambda *_args: pytest.fail("unsafe outcome reached callback"),
        )
    assert pool._closed is True


def test_dispatch_callback_must_relinquish_before_refill(monkeypatch, tmp_path):
    runtime_root = tmp_path / "callback-postcondition"
    runtime_root.mkdir()
    pool, actors, fake_ray = _work_conserving_pool(
        monkeypatch,
        runtime_root,
        slot_count=2,
        completion_order=[0],
    )

    with pytest.raises(
        phased.GPUVerifierContractError,
        match="did not relinquish runtime ownership",
    ):
        pool.dispatch(
            [_indexed_run_request(0), _indexed_run_request(1)],
            on_final_outcome=lambda *_args: None,
        )

    assert [actor.starts for actor in actors] == [[(0, 0)], [(1, 0)]]
    assert [actor.close_calls for actor in actors] == [1, 1]
    assert any(
        getattr(ref, "kind", None) == "wait" and ref.original_index == 1
        for ref, _kwargs in fake_ray.canceled
    )
    assert pool._closed is True
    assert not runtime_root.exists()


def test_dispatch_callback_exception_closes_pending_refs(monkeypatch, tmp_path):
    runtime_root = tmp_path / "callback-error"
    runtime_root.mkdir()
    pool, actors, fake_ray = _work_conserving_pool(
        monkeypatch,
        runtime_root,
        slot_count=2,
        completion_order=[0],
    )

    def callback(*_args):
        raise RuntimeError("injected callback error")

    with pytest.raises(RuntimeError, match="injected callback error"):
        pool.dispatch(
            [_indexed_run_request(0), _indexed_run_request(1)],
            on_final_outcome=callback,
        )

    assert [actor.close_calls for actor in actors] == [1, 1]
    assert any(
        getattr(ref, "kind", None) == "wait" and ref.original_index == 1
        for ref, _kwargs in fake_ray.canceled
    )
    assert pool._closed is True
    assert not runtime_root.exists()


def test_dispatch_cancellation_after_callback_prevents_refill(monkeypatch, tmp_path):
    runtime_root = tmp_path / "callback-cancel"
    runtime_root.mkdir()
    pool, actors, _fake_ray = _work_conserving_pool(
        monkeypatch,
        runtime_root,
        slot_count=1,
        completion_order=[0],
    )
    canceled = False
    observed = []
    adopt = _adopting_callback(pool, tmp_path / "cancel-manager", observed)

    def callback(original_index, request, outcome):
        nonlocal canceled
        adopt(original_index, request, outcome)
        canceled = True

    with pytest.raises(
        phased.GPUPhasedVerifierError,
        match="canceled after active verifier closure was proven",
    ):
        pool.dispatch(
            [_indexed_run_request(0), _indexed_run_request(1)],
            on_final_outcome=callback,
            cancellation_requested=lambda: canceled,
        )

    assert observed == [(0, 0)]
    assert actors[0].starts == [(0, 0)]
    assert actors[0].close_calls == 1
    assert pool._closed is True


def _cancellation_pool(monkeypatch, runtime_root):
    fake_ray = _CancellationRay()
    monkeypatch.setattr(phased, "ray", fake_ray)
    actor = _CancellationActor(runtime_root)
    pool = phased.GPUPhasedVerifierPool(
        actors=(actor,),
        descriptions=(
            {
                "slot_index": 0,
                "ray_gpu_id": "0",
                "cuda_visible_devices": "0",
                "node_id": "node-1",
                "source_runtime_root": str(runtime_root),
            },
        ),
        runtime_root=runtime_root,
        per_attempt_watchdog_seconds=610,
    )
    return pool, actor, fake_ray


def test_dispatch_cancellation_closes_blackhole_before_raising(monkeypatch, tmp_path):
    runtime_root = tmp_path / "dispatch-cancel"
    runtime_root.mkdir()
    pool, actor, fake_ray = _cancellation_pool(monkeypatch, runtime_root)

    with pytest.raises(
        phased.GPUPhasedVerifierError,
        match="canceled after active verifier closure was proven",
    ):
        pool.dispatch(
            [_run_request()],
            on_final_outcome=lambda *_args: None,
            cancellation_requested=lambda: fake_ray.wait_calls >= 1,
        )

    assert actor.close_calls == 1
    assert any(ref is actor.wait_ref for ref, _kwargs in fake_ray.canceled)
    assert fake_ray.killed == [(actor, True)]
    assert pool._closed is True
    assert not runtime_root.exists()


def test_canary_cancellation_closes_blackhole_before_raising(monkeypatch, tmp_path):
    runtime_root = tmp_path / "canary-cancel"
    runtime_root.mkdir()
    pool, actor, fake_ray = _cancellation_pool(monkeypatch, runtime_root)

    with pytest.raises(
        phased.GPUPhasedVerifierError,
        match="canceled after active verifier closure was proven",
    ):
        pool.canary(
            rollout_id=9,
            problem_id="trimul",
            target_id="h200",
            cancellation_requested=lambda: fake_ray.wait_calls >= 2,
        )

    assert actor.close_calls == 1
    assert any(ref is actor.wait_ref for ref, _kwargs in fake_ray.canceled)
    assert fake_ray.killed == [(actor, True)]
    assert pool._closed is True
    assert not runtime_root.exists()


def test_pool_close_uses_one_deadline_and_surfaces_blackhole(monkeypatch, tmp_path):
    runtime_root = tmp_path / "close-blackhole"
    runtime_root.mkdir()
    fake_ray = _CancellationRay()
    monkeypatch.setattr(phased, "ray", fake_ray)
    monkeypatch.setattr(phased, "DEFAULT_POOL_CLOSE_TIMEOUT_SECONDS", 0.01)
    actors = (_CloseBlackholeActor(), _CloseBlackholeActor())
    pool = phased.GPUPhasedVerifierPool(
        actors=actors,
        descriptions=tuple(
            {
                "slot_index": slot_index,
                "ray_gpu_id": str(slot_index),
                "cuda_visible_devices": str(slot_index),
                "node_id": "node-1",
                "source_runtime_root": str(runtime_root),
            }
            for slot_index in range(len(actors))
        ),
        runtime_root=runtime_root,
        per_attempt_watchdog_seconds=610,
    )

    with pytest.raises(
        phased.GPUPhasedVerifierError,
        match="pool close could not prove actor closure.*shared 0.01s deadline",
    ):
        pool.close()

    first_status = pool.closure_status()
    first_canceled = list(fake_ray.canceled)
    first_killed = list(fake_ray.killed)
    with pytest.raises(
        phased.GPUPhasedVerifierError,
        match="pool close could not prove actor closure.*shared 0.01s deadline",
    ):
        pool.close()

    assert {ref for ref, _kwargs in fake_ray.canceled} == {
        actor.close_ref for actor in actors
    }
    assert fake_ray.killed == [(actor, True) for actor in actors]
    assert fake_ray.canceled == first_canceled
    assert fake_ray.killed == first_killed
    assert first_status["closed"] is True
    assert first_status["closure_proven"] is False
    assert first_status["terminal_close_failures"]
    assert pool.closure_status() == first_status
    assert pool._closed is True
    assert not runtime_root.exists()
