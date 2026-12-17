"""CPU-only binding of the optional 27B Mamba/KV pool ratio."""

import os
from pathlib import Path

import pytest

from tools.tt_launch import core

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/ahc/qwen38_27b/ahc058.yaml"
KEY = "TT_SGLANG_MAMBA_FULL_MEMORY_RATIO"
FLAG = "--sglang-mamba-full-memory-ratio"
FORMAL_27B_CONFIGS = tuple(sorted(ROOT.glob("configs/*/qwen38_27b/*.yaml")))


def _build(monkeypatch, overrides=None, *, ambient=None, config=CONFIG):
    monkeypatch.setattr(core, "repository_revision", lambda root: "a" * 40)
    return core.build_launch_artifacts(
        config=config, method=ROOT / "configs/methods/dft.yaml",
        purpose="full", run_label="repMamba",
        launch_run_id="00000000-0000-4000-8000-000000000001",
        run_timestamp_utc="20260912T1200Z",
        source_env={"USER": "tester", "PATH": os.environ["PATH"], **(ambient or {})},
        overrides=overrides or {},
    )


@pytest.mark.parametrize("ratio", ["0.3", "1.2"])
def test_ratio_and_tp4_global_256_are_frozen_in_actual_shell(monkeypatch, ratio):
    spec, payload = _build(monkeypatch, {
        KEY: ratio, "ROLLOUT_NUM_GPUS_PER_ENGINE": "4",
        "TT_SGLANG_SERVER_CONCURRENCY": "128", "TT_SGLANG_MEM_FRACTION_STATIC": "0.85",
    })
    argv, env = payload["train_argv"], payload["base_job_env"]
    for flag, value in {FLAG: ratio, "--rollout-num-gpus-per-engine": "4",
                        "--sglang-server-concurrency": "128",
                        "--sglang-mem-fraction-static": "0.85"}.items():
        assert core._arg_values(argv, flag) == [value]
    assert int(env["TT_SGLANG_SERVER_CONCURRENCY"]) * (8 // 4) == 256
    assert env[KEY] == ratio and spec["winning_sources"][KEY] == "cli_override"
    assert KEY in spec["ownership_registry"]["spec_owned"]
    core._assert_canonical_argv(argv, values=env)


def test_unset_omits_flag_and_ambient_value_cannot_opt_in(monkeypatch):
    original = core.render_config_values

    def without_ratio(path, **kwargs):
        values = original(path, **kwargs)
        if path == CONFIG:
            values.pop(KEY, None)
        return values

    monkeypatch.setattr(core, "render_config_values", without_ratio)
    expected = _build(monkeypatch)
    assert _build(monkeypatch, ambient={KEY: "0.9"}) == expected
    assert KEY not in expected[1]["base_job_env"]
    assert FLAG not in expected[1]["train_argv"]


def test_ambient_value_cannot_override_configured_ratio(monkeypatch):
    expected = _build(monkeypatch)
    assert _build(monkeypatch, ambient={KEY: "0.9"}) == expected
    assert core._arg_values(expected[1]["train_argv"], FLAG) == ["0.3"]


def test_yaml_export_reaches_canonical_argv(monkeypatch, tmp_path):
    configured = tmp_path / "ahc058.yaml"
    source = "\n".join(line for line in CONFIG.read_text().splitlines()
                       if not line.startswith(f"{KEY}:"))
    configured.write_text(source + f"\n{KEY}: 0.4\n")
    original = core.render_config_values
    monkeypatch.setattr(core, "render_config_values", lambda path, **kwargs:
                        original(configured if path == CONFIG else path, **kwargs))
    spec, payload = _build(monkeypatch)
    assert core._arg_values(payload["train_argv"], FLAG) == ["0.4"]
    assert spec["winning_sources"][KEY] == "task_profile:configs/ahc/qwen38_27b/ahc058.yaml"


@pytest.mark.parametrize("config", FORMAL_27B_CONFIGS, ids=lambda path: str(path.relative_to(ROOT)))
def test_all_formal_27b_yaml_ratios_are_frozen_without_cli_overrides(monkeypatch, config):
    assert len(FORMAL_27B_CONFIGS) == 10
    concurrency = core.render_config_values(config)["TT_SGLANG_SERVER_CONCURRENCY"]
    spec, payload = _build(monkeypatch, config=config)
    argv, env = payload["train_argv"], payload["base_job_env"]
    assert env[KEY] == "0.3"
    assert spec["winning_sources"][KEY] == f"task_profile:{config.relative_to(ROOT)}"
    assert KEY in spec["ownership_registry"]["spec_owned"]
    for flag, value in {FLAG: "0.3", "--sglang-mem-fraction-static": "0.85",
                        "--sglang-server-concurrency": concurrency}.items():
        assert core._arg_values(argv, flag) == [value]
    core._assert_canonical_argv(argv, values=env)


@pytest.mark.parametrize("task", ["ahc039", "ahc058"])
def test_8b_ahc_profiles_do_not_receive_mamba_ratio(monkeypatch, task):
    _, payload = _build(monkeypatch, config=ROOT / f"configs/ahc/qwen3_8b/{task}.yaml")
    assert KEY not in payload["base_job_env"]
    assert FLAG not in payload["train_argv"]


@pytest.mark.parametrize("ratio", ["0", "-1", "nan", "inf"])
def test_invalid_ratio_fails_before_shell_compilation(monkeypatch, ratio):
    monkeypatch.setattr(core.subprocess, "run", lambda *args, **kwargs:
                        pytest.fail("invalid ratio reached shell compilation"))
    with pytest.raises(core.LaunchError, match=KEY):
        _build(monkeypatch, {KEY: ratio})


@pytest.mark.parametrize("mutation", ["missing", "different", "duplicate"])
def test_frozen_ratio_rejects_argv_tampering(monkeypatch, mutation):
    _, payload = _build(monkeypatch, {KEY: "0.3"})
    argv = list(payload["train_argv"])
    index = argv.index(FLAG)
    if mutation == "missing":
        del argv[index:index + 2]
    elif mutation == "different":
        argv[index + 1] = "0.9"
    else:
        argv.extend([FLAG, "0.3"])
    with pytest.raises(core.LaunchError, match=KEY):
        core._assert_qwen_trial_argv(argv, values=payload["base_job_env"])
