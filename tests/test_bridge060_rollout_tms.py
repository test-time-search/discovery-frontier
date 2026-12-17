from contextlib import contextmanager
import multiprocessing
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import ModuleType, SimpleNamespace

import pytest

from slime.backends.sglang_utils import qwen38_tms as helper


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def scheduler(monkeypatch, tmp_path):
    saver = SimpleNamespace(_impl=None, hook_mode="torch")
    seen = []

    class RealAdapter:
        @contextmanager
        def region(self, tag, **kwargs):
            if saver._impl is None:
                saver._impl = SimpleNamespace(_hook_mode=saver.hook_mode)
            seen.append((tag, saver._impl._hook_mode))
            yield "region"

        @contextmanager
        def cuda_graph(self, **kwargs):
            seen.append(("graph", saver._impl._hook_mode))
            yield "graph"

    adapter = ModuleType("sglang.srt.utils.torch_memory_saver_adapter")
    adapter._memory_saver = saver
    adapter._TorchMemorySaverAdapterReal = RealAdapter
    utils = ModuleType("sglang.srt.utils")
    utils.torch_memory_saver_adapter = adapter
    tms_utils = ModuleType("torch_memory_saver.utils")
    preload = str(tmp_path / "torch_memory_saver_hook_mode_preload_cu12.abi3.so")
    tms_utils.get_binary_path_from_package = lambda _: preload
    for name, module in (("sglang", ModuleType("sglang")), ("sglang.srt", ModuleType("sglang.srt")),
                         ("sglang.srt.utils", utils), (adapter.__name__, adapter),
                         ("torch_memory_saver", ModuleType("torch_memory_saver")),
                         (tms_utils.__name__, tms_utils)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setenv("LD_PRELOAD", preload)
    return SimpleNamespace(saver=saver, cls=RealAdapter, seen=seen, preload=preload)


def test_scheduler_reselects_preload_at_first_region_after_lazy_import(scheduler):
    helper.configure_scheduler_tms()
    assert scheduler.saver.hook_mode == "preload"
    assert scheduler.saver._impl is None
    scheduler.saver.hook_mode = "torch"  # MCore imported after scheduler wrapper.
    adapter = scheduler.cls()
    with adapter.region("weights") as result:
        assert result == "region"
    with adapter.cuda_graph(cuda_graph=object()):
        pass
    assert scheduler.seen == [("weights", "preload"), ("graph", "preload")]


@pytest.mark.parametrize("mode", ["preload", "torch"])
def test_live_scheduler_controller_is_never_replaced(scheduler, mode):
    impl = scheduler.saver._impl = SimpleNamespace(_hook_mode=mode)
    if mode == "preload":
        helper.configure_scheduler_tms()
    else:
        with pytest.raises(RuntimeError, match="already initialized"):
            helper.configure_scheduler_tms()
    assert scheduler.saver._impl is impl


@pytest.mark.parametrize("duplicate", [False, True])
def test_missing_or_duplicate_preload_fails_before_controller_init(scheduler, monkeypatch, duplicate):
    monkeypatch.setenv("LD_PRELOAD", f"{scheduler.preload}:{scheduler.preload}" if duplicate else "")
    with pytest.raises(RuntimeError, match="exactly one"):
        helper.configure_scheduler_tms()
    assert scheduler.saver._impl is None


def test_guard_installation_is_idempotent(scheduler):
    helper.configure_scheduler_tms()
    first = scheduler.cls.region
    helper.configure_scheduler_tms()
    assert scheduler.cls.region is first


def test_http_wrapper_injects_child_callback_without_configuring_http_tms(monkeypatch):
    calls = []
    http = ModuleType("sglang.srt.entrypoints.http_server")
    http.launch_server = lambda *a, **kw: calls.append((a, kw))
    monkeypatch.setitem(sys.modules, http.__name__, http)
    monkeypatch.setattr(helper, "configure_scheduler_tms", lambda: pytest.fail("HTTP process selected TMS"))
    args = object()
    helper.launch_server(args)
    assert calls == [((args,), {"run_scheduler_process_func": helper.run_scheduler_process})]


def test_scheduler_callback_sets_controller_before_delegating(monkeypatch, scheduler_parent):
    calls = []
    scheduler = ModuleType("sglang.srt.managers.scheduler")
    scheduler.run_scheduler_process = lambda *a, **kw: calls.append((a, kw))
    monkeypatch.setitem(sys.modules, scheduler.__name__, scheduler)
    monkeypatch.setattr(helper, "configure_scheduler_tms", lambda: calls.append("preload"))
    helper.run_scheduler_process("args", rank=2)
    assert calls == ["preload", (("args",), {"rank": 2})]
    assert not scheduler_parent.signals


@pytest.fixture
def scheduler_parent(monkeypatch):
    signals = []
    parent = SimpleNamespace(send_signal=signals.append)
    class ParentError(Exception):
        pass
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(
        Process=lambda: SimpleNamespace(parent=lambda: parent), Error=ParentError))
    return SimpleNamespace(parent=parent, signals=signals, error=ParentError)


@pytest.mark.parametrize("failure", ["missing", "duplicate", "initialized", "import"])
def test_scheduler_bootstrap_failure_notifies_parent(scheduler, scheduler_parent, monkeypatch, failure):
    upstream = ModuleType("sglang.srt.managers.scheduler")
    upstream.run_scheduler_process = lambda *a, **kw: pytest.fail("delegated after bootstrap failure")
    monkeypatch.setitem(sys.modules, upstream.__name__, upstream if failure != "import" else None)
    if failure == "missing":
        monkeypatch.delenv("LD_PRELOAD")
    elif failure == "duplicate":
        monkeypatch.setenv("LD_PRELOAD", f"{scheduler.preload}:{scheduler.preload}")
    elif failure == "initialized":
        scheduler.saver._impl = SimpleNamespace(_hook_mode="torch")
    with pytest.raises(ImportError if failure == "import" else RuntimeError):
        helper.run_scheduler_process()
    assert scheduler_parent.signals == [signal.SIGQUIT]


def test_notification_failure_preserves_original_error(scheduler_parent, monkeypatch):
    upstream = ModuleType("sglang.srt.managers.scheduler")
    upstream.run_scheduler_process = lambda: pytest.fail("delegated after bootstrap failure")
    monkeypatch.setitem(sys.modules, upstream.__name__, upstream)
    original = RuntimeError("guard rejected preload")
    def reject():
        raise original
    def failed_send(_signal):
        raise scheduler_parent.error("parent already gone")
    monkeypatch.setattr(helper, "configure_scheduler_tms", reject)
    scheduler_parent.parent.send_signal = failed_send
    with pytest.raises(RuntimeError) as caught:
        helper.run_scheduler_process()
    assert caught.value is original


def test_upstream_errors_keep_their_existing_cleanup_owner(scheduler_parent, monkeypatch):
    original = RuntimeError("upstream owns this failure")
    upstream = ModuleType("sglang.srt.managers.scheduler")
    def fail():
        raise original
    upstream.run_scheduler_process = fail
    monkeypatch.setitem(sys.modules, upstream.__name__, upstream)
    monkeypatch.setattr(helper, "configure_scheduler_tms", lambda: None)
    with pytest.raises(RuntimeError) as caught:
        helper.run_scheduler_process()
    assert caught.value is original
    assert not scheduler_parent.signals


def test_scheduler_thread_check_failure_uses_existing_cleanup(scheduler_parent, monkeypatch):
    from slime.utils import qwen38_resource_probe as probe

    monkeypatch.setenv(probe.RESOURCE_DIR_ENV, "/tmp/qwen38-resources-test")
    monkeypatch.setenv("OMP_NUM_THREADS", "32")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(get_num_threads=lambda: 32))
    stages = []
    monkeypatch.setattr(probe, "record", lambda stage: stages.append(stage))
    upstream = ModuleType("sglang.srt.managers.scheduler")
    upstream.run_scheduler_process = lambda *a, **kw: pytest.fail("delegated with wrong thread limits")
    monkeypatch.setitem(sys.modules, upstream.__name__, upstream)
    with pytest.raises(RuntimeError, match="thread limits"):
        helper.run_scheduler_process()
    assert stages == ["sglang_scheduler_start"]
    assert scheduler_parent.signals == [signal.SIGQUIT]


def _guard_failure_worker():
    """Run the real callback in a spawned child, without loading GPU packages."""
    # The CPU test environment need not install SGLang's psutil dependency.
    # Keep the parent lookup and signal real; only adapt their psutil facade.
    parent_pid = os.getppid()
    sys.modules["psutil"] = SimpleNamespace(
        Process=lambda: SimpleNamespace(parent=lambda: SimpleNamespace(
            send_signal=lambda sig: os.kill(parent_pid, sig))), Error=OSError)
    upstream = ModuleType("sglang.srt.managers.scheduler")
    upstream.run_scheduler_process = lambda: None
    sys.modules[upstream.__name__] = upstream
    def reject():
        raise RuntimeError("synthetic preload rejection")
    helper.configure_scheduler_tms = reject
    try:
        helper.run_scheduler_process()
    except RuntimeError:
        pass


def _http_cleanup_parent(connection):
    context = multiprocessing.get_context("spawn")
    notified = False
    def on_sigquit(_signal, _frame):
        nonlocal notified
        notified = True
    signal.signal(signal.SIGQUIT, on_sigquit)
    children = [context.Process(target=time.sleep, args=(30,)),
                context.Process(target=_guard_failure_worker)]
    try:
        for child in children:
            child.start()
        connection.send([child.pid for child in children])
        deadline = time.monotonic() + 5
        while not notified and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        for child in children:
            if child.pid is not None:
                if child.is_alive():
                    child.terminate()
                child.join(timeout=2)
                if child.is_alive():
                    child.kill()
                    child.join(timeout=2)
    connection.send(notified)
    connection.close()


def test_spawned_guard_failure_reaches_http_cleanup_without_hanging():
    context = multiprocessing.get_context("spawn")
    reader, writer = context.Pipe(duplex=False)
    parent = context.Process(target=_http_cleanup_parent, args=(writer,))
    parent.start()
    writer.close()
    child_pids = []
    try:
        assert reader.poll(10), "HTTP stub did not start its children"
        child_pids = reader.recv()
        assert reader.poll(10), "HTTP stub hung after scheduler guard failure"
        assert reader.recv() is True, "scheduler never notified its own HTTP parent"
        parent.join(timeout=5)
        assert parent.exitcode == 0
        for pid in child_pids:
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)
    finally:
        if parent.is_alive():
            # Exact test-owned children only, including timeout/failure paths.
            for pid in child_pids:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            parent.join(timeout=6)
            if parent.is_alive():
                parent.kill()
                parent.join(timeout=3)
        reader.close()


def test_helper_is_cold_and_prefill_stays_disabled():
    subprocess.run([sys.executable, "-c", "from slime.backends.sglang_utils import qwen38_tms; "
                    "import sys; assert not {'torch', 'sglang', 'ray'} & sys.modules.keys()"],
                   cwd=ROOT, check=True)
    assert "--sglang-disable-prefill-cuda-graph" in (ROOT / "scripts/tt_train.sh").read_text()
    guardian = (ROOT / "slime/backends/sglang_utils/gpu_phased_sglang_guardian.py").read_text()
    assert guardian.index('write("gate_released")') < guardian.index("from slime.backends.sglang_utils.qwen38_tms import")
