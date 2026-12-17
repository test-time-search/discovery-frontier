from __future__ import annotations

import builtins
import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import scripts.probe_ahc_env as probe_ahc_env
from openevolve_adapted.examples.ahc import problem_assets as assets


def _cache(root: Path, problem_id: str) -> Path:
    cache = root / "cache"
    tester = cache / "tester_binaries" / f"{problem_id}_tester"
    tester.parent.mkdir(parents=True)
    tester.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    tester.chmod(0o755)
    inputs = cache / "public_inputs_150"
    inputs.mkdir(parents=True)
    (inputs / f"{problem_id}_full.json").write_text(
        json.dumps(
            {
                "problem_id": problem_id,
                "lite_version": False,
                "inputs": ["probe"] * probe_ahc_env.EXPECTED_PUBLIC_CASES,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    input_files = inputs / f"{problem_id}_inputs"
    input_files.mkdir()
    for index in range(probe_ahc_env.EXPECTED_PUBLIC_CASES):
        (input_files / f"{problem_id}_{index:06d}_input.txt").write_text(
            "probe\n",
            encoding="utf-8",
        )
    return cache


def test_preflight_requires_exact_problem_cache_and_isolated_import(
    tmp_path: Path,
    monkeypatch,
):
    cache = _cache(tmp_path, "ahc039")
    shim = tmp_path / "shim"
    shim.mkdir()
    (shim / "g++-12").write_text("", encoding="utf-8")

    def fake_shim():
        monkeypatch.setenv("AHC_GXX12_COMPILER", "/usr/bin/g++")
        monkeypatch.setenv("AHC_GXX12_SHIM_DIR", str(shim))
        return shim

    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(probe_ahc_env, "ensure_gpp12_shim", fake_shim)
    monkeypatch.setattr(probe_ahc_env.subprocess, "run", fake_run)
    assert probe_ahc_env._preflight_only(
        ahc_python=Path("/usr/bin/python3"),
        cache_dir=cache,
        problem_id="ahc039",
        timeout=540,
    ) == 0
    assert calls[0][0][0] == "/usr/bin/python3"
    assert calls[0][0][1:3] == ["-u", "-c"]
    assert calls[0][1]["timeout"] == 60
    assert calls[0][1]["env"]["AHC_CACHE_DIR"] == str(cache)
    assert calls[0][1]["env"]["AHC_GXX12_SHIM_DIR"] == str(shim)
    assert "get_cached_input_file_path" in calls[0][0][3]
    assert "len(inputs) == 150" in calls[0][0][3]


def test_preflight_rejects_cache_for_a_different_problem(tmp_path: Path):
    cache = _cache(tmp_path, "ahc039")
    assert probe_ahc_env._preflight_only(
        ahc_python=Path("/usr/bin/python3"),
        cache_dir=cache,
        problem_id="ahc058",
        timeout=540,
    ) == 1


def test_preflight_rejects_an_incomplete_case_file_set(tmp_path: Path):
    cache = _cache(tmp_path, "ahc039")
    (cache / "public_inputs_150/ahc039_inputs/ahc039_000149_input.txt").unlink()
    assert probe_ahc_env._preflight_only(
        ahc_python=Path("/usr/bin/python3"),
        cache_dir=cache,
        problem_id="ahc039",
        timeout=540,
    ) == 1


def test_preflight_rejects_lite_only_metadata(tmp_path: Path):
    cache = _cache(tmp_path, "ahc039")
    metadata = cache / "public_inputs_150/ahc039_full.json"
    payload = json.loads(metadata.read_text(encoding="utf-8"))
    payload["lite_version"] = True
    metadata.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    assert probe_ahc_env._preflight_only(
        ahc_python=Path("/usr/bin/python3"),
        cache_dir=cache,
        problem_id="ahc039",
        timeout=540,
    ) == 1


@pytest.fixture
def ready_cache(tmp_path, monkeypatch):
    cache = _cache(tmp_path, "ahc058")
    directory = tmp_path / "ahc058"
    monkeypatch.setattr(assets, "PROMPT_FILE", directory / "prompt.txt")
    monkeypatch.setattr(assets, "PROBLEM_DIR", directory / "problem")
    (directory / "problem").mkdir(parents=True)
    (directory / "prompt.txt").write_bytes(b"fixture prompt")
    (directory / "problem" / "data.json").write_bytes(b"{}")
    monkeypatch.setattr(assets, "PROMPT_SHA256", hashlib.sha256(b"fixture prompt").hexdigest())
    tree = hashlib.sha256(b"data.json\0" + hashlib.sha256(b"{}").digest()).hexdigest()
    monkeypatch.setattr(assets, "PROBLEM_TREE_SHA256", tree)
    shim = tmp_path / "shim"
    monkeypatch.setenv("AHC_GXX12_COMPILER", "/usr/bin/g++")
    monkeypatch.setenv("AHC_GXX12_SHIM_DIR", str(shim))
    monkeypatch.setattr(probe_ahc_env, "ensure_gpp12_shim", lambda: shim)
    return cache


@pytest.mark.parametrize("failure", ["timeout", "nonzero", "oserror"])
def test_preflight_keeps_failure_stages_and_traceback(ready_cache, monkeypatch, capsys, failure):
    def fake_run(command, **kwargs):
        if failure == "timeout":
            raise subprocess.TimeoutExpired(
                command, kwargs["timeout"],
                output=b"stage=import_eval_task_begin\npartial-byte=\xff\n",
                stderr=b"Timeout (0:00:15)!\nThread: eval_task.py line 12\n",
            )
        if failure == "oserror":
            raise OSError("interpreter unavailable")
        return subprocess.CompletedProcess(
            command, 1, "stage=cache_load_begin\n", "Traceback: broken import\n"
        )

    monkeypatch.setattr(probe_ahc_env.subprocess, "run", fake_run)
    assert probe_ahc_env._preflight_only(
        ahc_python=Path("/usr/bin/python3"), cache_dir=ready_cache,
        problem_id="ahc058", timeout=540,
    ) == 1
    captured = capsys.readouterr()
    assert "stage=cache_check_passed" in captured.out
    assert "stage=compiler_probe_passed" in captured.out
    assert "stage=isolated_import_begin" in captured.out
    assert "stage=preflight_passed" not in captured.out
    if failure == "timeout":
        assert "stage=import_eval_task_begin" in captured.err
        assert "partial-byte=\ufffd" in captured.err
        assert "eval_task.py line 12" in captured.err
        assert "timed out after 60s" in captured.err
    elif failure == "nonzero":
        assert "stage=cache_load_begin" in captured.err
        assert "Traceback: broken import" in captured.err
        assert "exit_code=1" in captured.err
    else:
        assert "interpreter unavailable" in captured.err


@pytest.mark.parametrize("timeout", [6, 540])
@pytest.mark.parametrize("missing_case", [None, 149])
def test_generated_import_probe_runs_checks_and_cancels_tracebacks(
    ready_cache, monkeypatch, capsys, timeout, missing_case,
):
    events = []
    checked_cases = []

    def load_inputs(problem_id, *, lite_version):
        assert problem_id == "ahc058" and lite_version is False
        return ["case"] * 150

    def case_path(problem_id, index):
        assert problem_id == "ahc058"
        checked_cases.append(index)
        return None if index == missing_case else Path("cached-case.txt")

    modules = {
        "faulthandler": SimpleNamespace(
            enable=lambda: events.append("enable"),
            dump_traceback_later=lambda seconds, *, repeat: events.append((seconds, repeat)),
            cancel_dump_traceback_later=lambda: events.append("cancel"),
        ),
        "openevolve_adapted.examples.ahc.lib.eval_task": SimpleNamespace(
            load_cached_public_inputs=load_inputs, run_ale_bench_task=lambda: None,
        ),
        "openevolve_adapted.examples.ahc.lib.tool_wrappers.case_runner": SimpleNamespace(
            get_cached_input_file_path=case_path,
        ),
    }

    def fake_import(name, *args, **kwargs):
        return modules[name] if name in modules else builtins.__import__(name, *args, **kwargs)

    def fake_run(command, **kwargs):
        assert command[1:3] == ["-u", "-c"]
        assert kwargs["timeout"] == min(timeout, 60)
        namespace = {"__builtins__": {**vars(builtins), "__import__": fake_import}}
        if missing_case is not None:
            with pytest.raises(AssertionError):
                exec(command[3], namespace)
            return subprocess.CompletedProcess(command, 1, "", "missing case")
        exec(command[3], namespace)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(probe_ahc_env.subprocess, "run", fake_run)
    assert probe_ahc_env._preflight_only(
        ahc_python=Path("/usr/bin/python3"), cache_dir=ready_cache,
        problem_id="ahc058", timeout=timeout,
    ) == (0 if missing_case is None else 1)
    assert checked_cases == list(range(150))
    assert events == ["enable", (min(15.0, min(timeout, 60) / 2), True), "cancel"]
    captured = capsys.readouterr()
    assert "stage=case_files_begin" in captured.out
    assert ("stage=preflight_passed" in captured.out) is (missing_case is None)


def test_probe_output_preserves_both_streams_and_bounds_noise(capsys):
    probe_ahc_env._print_import_probe_output("start" + "x" * 20000 + "last-stage", "stack")
    output = capsys.readouterr().err
    assert "start" not in output
    assert "last-stage" in output
    assert "stack" in output
    assert len(output) < 12200


@pytest.mark.parametrize("path", ["prompt.txt", "problem/data.json"])
@pytest.mark.parametrize("missing", [False, True])
def test_ahc058_preflight_rejects_invalid_assets_before_compiler(ready_cache, tmp_path, monkeypatch, capsys, path, missing):
    file = tmp_path / "ahc058" / path
    if missing:
        file.unlink()
    else:
        file.write_bytes(b"changed")
    monkeypatch.setattr(probe_ahc_env, "ensure_gpp12_shim", lambda: pytest.fail("unexpected compiler probe"))
    assert probe_ahc_env._preflight_only(
        ahc_python=Path("/usr/bin/python3"), cache_dir=ready_cache, problem_id="ahc058", timeout=60,
    ) == 1
    assert "invalid AHC058 assets" in capsys.readouterr().err


def test_standalone_ahc058_verifier_preflights_its_problem_tree(ready_cache, tmp_path):
    from openevolve_adapted.examples.ahc.run_real_verifier import preflight_ahc_environment

    (tmp_path / "ahc058/prompt.txt").unlink()
    assert preflight_ahc_environment("ahc058", cache_dir=ready_cache)["ok"]
    (tmp_path / "ahc058/problem/data.json").write_bytes(b"damaged")
    failed = preflight_ahc_environment("ahc058", cache_dir=ready_cache)
    assert not failed["ok"]
    assert "problem tree differs" in failed["error"]
