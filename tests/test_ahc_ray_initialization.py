"""Exercise the real AHC utility module without optional packages or a Ray cluster."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


UTILS_PATH = (
    Path(__file__).resolve().parents[1]
    / "openevolve_adapted/examples/ahc/lib/utils.py"
)


@pytest.fixture
def ahc_utils(monkeypatch):
    calls = []
    state = SimpleNamespace(initialized=False)
    ray = ModuleType("ray")

    def init(**kwargs):
        calls.append(("init", kwargs))
        state.initialized = True

    def remote(function):
        def submit(**kwargs):
            assert state.initialized
            calls.append(("submit", kwargs))
            return (7, "remote-output", "remote-error")

        return SimpleNamespace(remote=submit)

    ray.init = init
    ray.is_initialized = lambda: state.initialized
    ray.remote = remote
    ray.get = lambda value: value
    monkeypatch.setitem(sys.modules, "ray", ray)
    monkeypatch.setitem(sys.modules, "cairosvg", ModuleType("cairosvg"))
    pil = ModuleType("PIL")
    pil.Image = SimpleNamespace(Image=object)
    monkeypatch.setitem(sys.modules, "PIL", pil)
    keywordtree = ModuleType("ahocorapy.keywordtree")
    keywordtree.KeywordTree = object
    monkeypatch.setitem(sys.modules, "ahocorapy", ModuleType("ahocorapy"))
    monkeypatch.setitem(sys.modules, "ahocorapy.keywordtree", keywordtree)

    # Avoid executing the AHC package's unrelated __init__ dependency imports.
    package = ModuleType("ahc_utils_test")
    package.__path__ = [str(UTILS_PATH.parent)]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    constants = ModuleType("ahc_utils_test.constants")
    constants.DEFAULT_CACHE_DIR = Path("/unused-test-cache")
    monkeypatch.setitem(sys.modules, constants.__name__, constants)
    spec = importlib.util.spec_from_file_location("ahc_utils_test.utils", UTILS_PATH)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module, calls, state


def test_import_and_cache_inspection_do_not_initialize_ray(ahc_utils, monkeypatch, tmp_path):
    module, calls, state = ahc_utils
    monkeypatch.delenv("AHC_CACHE_DIR", raising=False)
    monkeypatch.setenv("ALE_BENCH_CACHE", str(tmp_path))
    assert module.get_cache_dir() == tmp_path
    monkeypatch.setenv("AHC_CACHE_DIR", str(tmp_path / "override"))
    assert module.get_cache_dir() == tmp_path / "override"
    assert calls == []
    assert not state.initialized


def test_direct_execution_does_not_initialize_ray(ahc_utils, tmp_path):
    module, calls, state = ahc_utils

    assert module.run_command_direct(
        command="printf 'direct-output'",
        volumes={},
        working_dir=str(tmp_path),
        timeout=5,
    ) == (0, "direct-output", "")
    assert calls == []
    assert not state.initialized


@pytest.mark.parametrize("already_initialized", [False, True])
def test_ray_execution_initializes_lazily_and_reuses_connection(ahc_utils, already_initialized):
    module, calls, state = ahc_utils
    state.initialized = already_initialized

    with module.docker_client() as client:
        container = client.containers.run(
            command="/bin/sh -c 'echo remote'",
            volumes={"/host/test": {"bind": "/workdir/test"}},
            working_dir="/workdir",
            timeout=20,
            mem_limit=1024,
        )
        assert calls == []  # Constructing a client/container is not execution.
        container.wait(timeout=3)
        assert container.attrs == {"State": {"ExitCode": 7}}
        assert container.logs(stdout=True, stderr=False) == b"remote-output"
        assert container.logs(stdout=False, stderr=True) == b"remote-error"
        assert calls[-1] == (
            "submit",
            {
                "command": "echo remote",
                "volumes": {"/host/test": {"bind": "/workdir/test"}},
                "working_dir": "/tmp",
                "timeout": 3,
                "mem_limit": 1024,
            },
        )
        client.containers.run(command="true").wait()

    assert [call for call in calls if call[0] == "init"] == (
        [] if already_initialized else [("init", {"ignore_reinit_error": True})]
    )
    assert len([call for call in calls if call[0] == "submit"]) == 2
