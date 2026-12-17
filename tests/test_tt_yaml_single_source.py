"""YAML settings for fresh and frozen launches."""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

from tools.tt_launch import core
from tools.tt_launch.purpose_profiles import load_smoke_profile

ROOT = Path(__file__).resolve().parents[1]
CPU = "configs/circle_packing/qwen3_8b/n26.yaml"
GPU = "configs/gpu_mode/qwen3_8b/trimul.yaml"


def build(monkeypatch, *, config=CPU, purpose="full", changes=None, overrides=None,
          compiler=core.compile_train_argv):
    render = core.render_config_values
    monkeypatch.setattr(core, "repository_revision", lambda _: "a" * 40)
    if changes:
        monkeypatch.setattr(core, "render_config_values", lambda *args, **kwargs: {
            **render(*args, **kwargs), **changes})
    return core.build_launch_artifacts(
        config=ROOT / config, method=ROOT / "configs/methods/dft.yaml",
        purpose=purpose, run_label="repYAML", source_env={"USER": "tester", "PATH": os.environ["PATH"]},
        overrides=overrides, compiler=compiler,
    )


@pytest.mark.parametrize("bucket", ["EXTRA_SLIME_ARGS", "OPTIMIZER_SLIME_ARGS", "ROLLOUT_SLIME_ARGS"])
@pytest.mark.parametrize("flag,owner", list(core.CONTROLLED_FLAG_TO_ENV.items()))
def test_raw_owned_flags_are_rejected_even_if_the_value_matches(monkeypatch, bucket, flag, owner):
    original = core.render_config_values(ROOT / CPU, expansion_env={"USER": "tester", "DISCOVERY_DATA_ROOT": "/data/test"}, allowed_variables=frozenset({"USER", "DISCOVERY_DATA_ROOT"}))
    with pytest.raises(core.LaunchError, match=owner):
        build(monkeypatch, changes={bucket: original.get(bucket, "") + f" {flag}={original.get(owner, '')}"})


@pytest.mark.parametrize("bucket", ["EXTRA_SLIME_ARGS", "OPTIMIZER_SLIME_ARGS", "ROLLOUT_SLIME_ARGS"])
@pytest.mark.parametrize("flag", ["--custom-config-path", "--yaml-cfg"])
@pytest.mark.parametrize("separator", [" ", "="])
def test_secondary_raw_config_rejected_before_read_or_compilation(
    monkeypatch, tmp_path, bucket, flag, separator,
):
    secondary = tmp_path / "secondary.yaml"
    secondary.write_text("lr: 99\ncolocate: false\n")
    original = core.render_config_values(
        ROOT / CPU, expansion_env={"USER": "tester", "DISCOVERY_DATA_ROOT": "/data/test"}, allowed_variables=frozenset({"USER", "DISCOVERY_DATA_ROOT"}))
    open_path = Path.open

    def deny_secondary_read(path, *args, **kwargs):
        if path == secondary:
            pytest.fail("resolver opened the forbidden secondary configuration")
        return open_path(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", deny_secondary_read)
    with pytest.raises(core.LaunchError, match=flag):
        build(monkeypatch,
              changes={bucket: original.get(bucket, "") + f" {flag}{separator}{secondary}"},
              compiler=lambda *_a, **_kw: pytest.fail("secondary configuration reached compiler"))


@pytest.mark.parametrize("flag", ["--custom-config-path", "--yaml-cfg"])
@pytest.mark.parametrize("separator", [" ", "="])
def test_lora_targets_cannot_inject_secondary_config_after_real_shell(
    monkeypatch, tmp_path, flag, separator,
):
    targets = ["linear_qkv", "linear_proj", "linear_fc1", "linear_fc2"]
    secondary = tmp_path / "late-override.yaml"
    secondary.write_text("lr: 0.123\n")
    shell_outputs = []
    run = core.subprocess.run

    def record_real_shell(command, *args, **kwargs):
        result = run(command, *args, **kwargs)
        if command[:2] == ["bash", str(ROOT / "scripts/tt_train.sh")]:
            assert result.returncode == 0
            shell_outputs.append(result.stdout.split(b"\0"))
        return result

    monkeypatch.setattr(core.subprocess, "run", record_real_shell)

    def compile_injected_list(root, values, derived, *, source_env):
        # The resolver sees a valid list. Inject only at the compiler seam to
        # exercise the independent final-argv guard after actual shell work.
        compiler_values = dict(values)
        compiler_values["LORA_TARGET_MODULES"] = " ".join(targets) + f" {flag}{separator}{secondary}"
        return core.compile_train_argv(root, compiler_values, derived, source_env=source_env)

    with pytest.raises(core.LaunchError, match=flag + ".*secondary configuration"):
        build(monkeypatch, changes={"LORA_TARGET_MODULES": " ".join(targets)},
              compiler=compile_injected_list)
    # Actual shell compilation completed before the final boundary rejected it.
    assert len(shell_outputs) == 1
    tokens = shell_outputs[0]
    assert b"TT_LAUNCH_ARGV_V1" in tokens
    start = tokens.index(b"--lora-target-modules") + 1
    assert tokens[start:start + len(targets)] == [target.encode() for target in targets]
    expected = flag if separator == " " else f"{flag}={secondary}"
    assert tokens[start + len(targets)] == expected.encode()


@pytest.mark.parametrize("token", ["--colocate", "--use-lora", "--yaml-cfg=/tmp/x"])
def test_lora_targets_reject_options_before_compilation(monkeypatch, token):
    targets = "linear_qkv linear_proj linear_fc1 linear_fc2 " + token
    with pytest.raises(core.LaunchError, match="LORA_TARGET_MODULES") as caught:
        build(monkeypatch, changes={"LORA_TARGET_MODULES": targets},
              compiler=lambda *_a, **_kw: pytest.fail("LoRA option injection reached compiler"))
    assert token in str(caught.value)


def test_normal_lora_targets_survive_real_shell_unchanged(monkeypatch):
    targets = ["linear_qkv", "linear_proj", "linear_fc1", "linear_fc2"]
    _, payload = build(monkeypatch, changes={"LORA_TARGET_MODULES": " ".join(targets)})
    argv = payload["train_argv"]
    start = argv.index("--lora-target-modules") + 1
    assert argv[start:start + len(targets)] == targets
    assert argv[start + len(targets)].startswith("--")
    assert payload["base_job_env"]["LORA_TARGET_MODULES"].split() == targets


@pytest.mark.parametrize("bucket", ["EXTRA_SLIME_ARGS", "OPTIMIZER_SLIME_ARGS", "ROLLOUT_SLIME_ARGS"])
@pytest.mark.parametrize("owner,flag", [
    ("LORA_ENABLED", "--use-lora"),
    ("COLOCATE", "--colocate"),
    ("SEQUENCE_PARALLEL_ENABLED", "--sequence-parallel"),
])
def test_raw_boolean_cannot_enable_a_disabled_yaml_setting(monkeypatch, bucket, owner, flag):
    original = core.render_config_values(
        ROOT / CPU, expansion_env={"USER": "tester", "DISCOVERY_DATA_ROOT": "/data/test"}, allowed_variables=frozenset({"USER", "DISCOVERY_DATA_ROOT"}))
    # A false structural boolean emits no flag, so duplicate detection alone
    # cannot protect it. Exercise the complete resolve and shell entrypoint.
    with pytest.raises(core.LaunchError, match=owner + "|" + flag):
        build(monkeypatch, changes={owner: "False", bucket: original.get(bucket, "") + " " + flag})


def test_raw_debug_rollout_cannot_disable_yaml_training(monkeypatch):
    with pytest.raises(core.LaunchError, match="IS_TRAINING|debug-rollout-only"):
        build(monkeypatch, changes={"IS_TRAINING": "True", "ROLLOUT_SLIME_ARGS": "--debug-rollout-only"})


@pytest.mark.parametrize("owner,flag,value", [
    ("TT_SGLANG_MAMBA_FULL_MEMORY_RATIO", "--sglang-mamba-full-memory-ratio", "0.5"),
    ("SAVE_HF_PATH", "--save-hf", "/tmp/forbidden-raw-save"),
])
def test_raw_cannot_replace_an_explicit_yaml_null(monkeypatch, tmp_path, owner, flag, value):
    profile = "configs/circle_packing/qwen38_27b/n26.yaml"
    data = yaml.safe_load((ROOT / profile).read_text())
    data[owner] = None
    data["ROLLOUT_SLIME_ARGS"] = f"{flag} {value}"
    config = tmp_path / "null-owner.yaml"
    config.write_text(yaml.safe_dump(data))
    render = core.render_config_values
    monkeypatch.setattr(core, "render_config_values", lambda _path, **kwargs: render(config, **kwargs))
    with pytest.raises(core.LaunchError, match=owner):
        build(monkeypatch, config=profile)


@pytest.mark.parametrize("value", ["missing", "null"])
def test_kl_coef_missing_or_null_is_rejected_before_shell_compilation(monkeypatch, tmp_path, value):
    data = yaml.safe_load((ROOT / CPU).read_text())
    if value == "missing":
        data.pop("KL_COEF")
    else:
        data["KL_COEF"] = None
    config = tmp_path / "scientific.yaml"
    config.write_text(yaml.safe_dump(data))
    render = core.render_config_values
    monkeypatch.setattr(core, "render_config_values", lambda _path, **kwargs: render(config, **kwargs))
    with pytest.raises(core.LaunchError, match="KL_COEF"):
        build(monkeypatch, compiler=lambda *_a, **_kw: pytest.fail("missing KL_COEF reached shell"))


@pytest.mark.parametrize("purpose", ["full", "smoke"])
@pytest.mark.parametrize("source", ["yaml", "cli"])
def test_qwen38_phased_four_gpus_rejected_before_shell(monkeypatch, purpose, source):
    settings = {"ACTOR_NUM_GPUS_PER_NODE": "4"}
    with pytest.raises(core.LaunchError, match="Qwen3.8|qwen38|8 GPU|8 actor"):
        build(monkeypatch, config="configs/gpu_mode/qwen38_27b/trimul.yaml", purpose=purpose,
              **{"changes" if source == "yaml" else "overrides": settings},
              compiler=lambda *_a, **_kw: pytest.fail("unsupported 27B pool reached shell"))


@pytest.mark.parametrize("model,gpus", [("qwen3_8b", 4), ("qwen38_27b", 8)])
def test_supported_phased_gpu_counts_reach_real_shell_and_contract(monkeypatch, model, gpus):
    _, payload = build(monkeypatch, config=f"configs/gpu_mode/{model}/trimul.yaml",
                       overrides={"ACTOR_NUM_GPUS_PER_NODE": str(gpus)})
    assert payload["gpu_phased_verifier"]["resources"]["gpus_per_node"] == gpus
    assert core._arg_values(payload["train_argv"], "--actor-num-gpus-per-node") == [str(gpus)]
    assert core._arg_values(payload["train_argv"], "--rollout-num-gpus") == [str(gpus)]
    core._validate_method_binding(payload)


@pytest.mark.parametrize("tp,sp,accepted", [("1", "True", False), ("2", "False", True), ("2", "True", True)])
def test_sequence_parallel_is_explicit_not_inferred_from_tp(monkeypatch, tp, sp, accepted):
    if not accepted:
        with pytest.raises(core.LaunchError, match="TP1 requires"):
            build(monkeypatch, changes={"TENSOR_MODEL_PARALLEL_SIZE": tp, "SEQUENCE_PARALLEL_ENABLED": sp})
        return
    _, payload = build(monkeypatch, changes={"TENSOR_MODEL_PARALLEL_SIZE": tp, "SEQUENCE_PARALLEL_ENABLED": sp})
    assert payload["base_job_env"]["SEQUENCE_PARALLEL_ENABLED"] == sp
    assert payload["train_argv"].count("--sequence-parallel") == int(sp == "True")


def test_full_gpu_resources_follow_yaml_and_explicit_cli_without_overwrite(monkeypatch):
    _, payload = build(monkeypatch, config=GPU, changes={"TT_GPU_PHASED_CPUS_PER_TASK": "128"},
                       overrides={"ACTOR_NUM_GPUS_PER_NODE": "4"})
    assert payload["base_job_env"]["ACTOR_NUM_GPUS_PER_NODE"] == "4"
    assert payload["gpu_phased_verifier"]["resources"]["gpus_per_node"] == 4
    assert payload["gpu_phased_verifier"]["resources"]["cpus_per_task"] == 128
    core._validate_method_binding(payload)


def test_changed_scientific_yaml_values_reach_the_real_shell_argv(monkeypatch):
    changes = {
        "TRAIN_LR": "9e-6", "TRAIN_EPS_CLIP": "0.05",
        "TRAIN_ENTROPY_COEF": "0.15", "TT_GROUPS_PER_BATCH": "4",
    }
    spec, payload = build(monkeypatch, changes=changes)
    for flag, key in {
        "--lr": "TRAIN_LR", "--eps-clip": "TRAIN_EPS_CLIP",
        "--entropy-coef": "TRAIN_ENTROPY_COEF",
        "--rollout-batch-size": "TT_GROUPS_PER_BATCH",
    }.items():
        assert core._arg_values(payload["train_argv"], flag) == [changes[key]]
        assert spec["winning_sources"][key].startswith("task_profile:")
    assert payload["sampling"]["parent_count"] == 4


@pytest.mark.parametrize("extra", ["--attention-backend=auto", "--use-tis", "--native-new-field a --native-new-field=b"])
def test_fresh_final_argv_rejects_any_duplicate_flag(monkeypatch, extra):
    original = core.render_config_values(ROOT / CPU, expansion_env={"USER": "tester", "DISCOVERY_DATA_ROOT": "/data/test"}, allowed_variables=frozenset({"USER", "DISCOVERY_DATA_ROOT"}))
    with pytest.raises(core.LaunchError, match="duplicate argument"):
        build(monkeypatch, changes={"EXTRA_SLIME_ARGS": original["EXTRA_SLIME_ARGS"] + " " + extra})


@pytest.mark.parametrize("field", ["random_seed", "database.random_seed", "evaluator.parallel_evaluations"])
def test_new_task_yaml_cannot_shadow_experiment_seed_or_concurrency(monkeypatch, field):
    data = yaml.safe_load((ROOT / "openevolve_adapted/examples/circle_packing/configs/n26.yaml").read_text())
    section = data
    names = field.split(".")
    for name in names[:-1]:
        section = section.setdefault(name, {})
    section[names[-1]] = 1
    monkeypatch.setattr(core, "load_unique_yaml", lambda _: data)
    with pytest.raises(core.LaunchError, match="duplicates experiment-owned settings"):
        build(monkeypatch)


def test_smoke_preset_is_the_only_smoke_parameter_source(tmp_path):
    target = tmp_path / "configs/purposes/smoke.yaml"
    target.parent.mkdir(parents=True)
    data = yaml.safe_load((ROOT / "configs/purposes/smoke.yaml").read_text())
    data["values"]["NUM_ROLLOUT"] = 3
    target.write_text(yaml.safe_dump(data))
    contract = load_smoke_profile(tmp_path, model_id="qwen38_27b", gpu_phased=True, is_puct=False)
    assert contract["values"]["NUM_ROLLOUT"] == "3"
    assert "ACTOR_NUM_GPUS_PER_NODE" not in contract["values"]
    assert "TT_GROUP_SIZE" not in contract["values"]


def test_two_rollout_smoke_requires_explicit_preset(monkeypatch):
    def two_rollouts(*args, **kwargs):
        profile = load_smoke_profile(*args, **kwargs)
        profile["values"]["NUM_ROLLOUT"] = "2"
        return profile

    monkeypatch.setattr(core, "load_smoke_profile", two_rollouts)
    spec, payload = build(monkeypatch, config=GPU, purpose="smoke")
    assert payload["invariants"]["num_rollout"] == 2
    core._validate_purpose_binding(spec, payload)
    for artifact in (spec, payload):
        artifact.pop("purpose_profile")
    with pytest.raises(core.LaunchError, match="smoke"):
        core._validate_purpose_binding(spec, payload)


def test_phased_contract_requires_explicit_cpu_count(monkeypatch):
    _, payload = build(monkeypatch, config=GPU, purpose="full")
    core._validate_method_binding(payload)
    payload["base_job_env"].pop("TT_GPU_PHASED_CPUS_PER_TASK")
    with pytest.raises(core.LaunchError):
        core._validate_method_binding(payload)
