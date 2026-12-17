"""Qwen3.8 scheduler-local preload selection; safe to import before GPU gates.

SGLang already injects LD_PRELOAD via TMS.configure_subprocess when spawning its
schedulers. Never inject it again in Ray/HTTP/guardian processes.
"""

from contextlib import contextmanager
from functools import wraps
import logging
import signal


def _select_preload(memory_saver):
    impl = memory_saver._impl
    if impl is None:
        memory_saver.hook_mode = "preload"
    elif getattr(impl, "_hook_mode", None) != "preload":
        raise RuntimeError("Qwen3.8 scheduler TMS is already initialized without preload; restart the engine")


def configure_scheduler_tms():
    import os
    from pathlib import Path
    from torch_memory_saver.utils import get_binary_path_from_package
    from sglang.srt.utils import torch_memory_saver_adapter as adapter

    preload = Path(get_binary_path_from_package("torch_memory_saver_hook_mode_preload")).resolve()
    paths = [Path(p).resolve() for p in os.environ.get("LD_PRELOAD", "").replace(":", " ").split()
             if "torch_memory_saver" in p]
    if paths != [preload]:
        raise RuntimeError("Qwen3.8 scheduler requires exactly one SGLang-injected TMS preload library")
    saver = adapter._memory_saver
    _select_preload(saver)
    cls = adapter._TorchMemorySaverAdapterReal
    if getattr(cls, "_qwen38_preload_guard", False):
        return

    def guard(method):
        @wraps(method)
        @contextmanager
        def guarded(self, *args, **kwargs):
            # MCore lazy imports can set hook_mode='torch' after scheduler
            # startup. Select the matching controller immediately before the
            # first allocation, not only when graph capture is reached.
            _select_preload(saver)
            with method(self, *args, **kwargs) as result:
                yield result
        return guarded

    cls.region = guard(cls.region)
    cls.cuda_graph = guard(cls.cuda_graph)
    cls._qwen38_preload_guard = True
    logging.getLogger(__name__).info("[qwen38-tms] scheduler hook_mode=preload; graph saver enabled")


def run_scheduler_process(*args, **kwargs):
    import psutil

    parent_process = psutil.Process().parent()
    try:
        from sglang.srt.managers.scheduler import run_scheduler_process as upstream
        from slime.utils.qwen38_resource_probe import check_thread_environment

        check_thread_environment("sglang_scheduler_start")
        configure_scheduler_tms()
    except Exception:
        # Match the pinned scheduler's failure notification. Otherwise HTTP
        # can remain alive joining its other children after this worker exits,
        # leaving the normal launch health check waiting indefinitely.
        logging.getLogger(__name__).exception("[qwen38-tms] scheduler initialization failed")
        if parent_process is not None:
            try:
                parent_process.send_signal(signal.SIGQUIT)
            except psutil.Error:
                logging.getLogger(__name__).exception("[qwen38-tms] parent failure notification failed")
        raise
    # The upstream function owns its own runtime error/cleanup handling.
    return upstream(*args, **kwargs)


def launch_server(server_args):
    from sglang.srt.entrypoints.http_server import launch_server as upstream

    return upstream(server_args, run_scheduler_process_func=run_scheduler_process)
