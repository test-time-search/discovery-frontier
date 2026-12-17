"""CPU-only budget parity; no claim of tokenizer or GPU capacity equivalence."""

import ast
import os
from pathlib import Path

import pytest

from upstream_reference_support import reference_root

from scripts.config.yaml_to_shell_exports import load_config_mapping
from tools.tt_launch import core
from tools.tt_launch.experiment_profiles import (
    EXPERIMENT_PROFILE_SPECS,
    OFFICIAL_MODEL_IDS,
    UPSTREAM_PHASE1_MAX_TOKENS_BY_PROFILE,
    resolve_registered_experiment_profile,
    validate_registered_profile_values,
)


ROOT = Path(__file__).resolve().parents[1]


def _class_default(relative, class_name, field):
    tree = ast.parse((reference_root() / relative).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    node = next(n for n in cls.body if isinstance(n, ast.AnnAssign) and n.target.id == field)
    return ast.literal_eval(node.value)


def _upstream_phase1(spec):
    default = _class_default("ttt_discover/discovery.py", "DiscoverConfig", "phase1_max_tokens")
    tree = ast.parse((reference_root() / "examples" / spec.family / "env.py").read_text())
    function = {
        "ac_inequalities": "discover_ac", "circle_packing": "discover_circle_packing",
        "erdos_min_overlap": "discover_erdos_min_overlap", "denoising": "discover_denoising",
        "gpu_mode": "discover_gpu_mode", "ahc": f"discover_{spec.profile}",
    }[spec.family]
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function)
    call = next(n for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "DiscoverConfig")
    override = next((k.value for k in call.keywords if k.arg == "phase1_max_tokens"), None)
    return default if override is None else ast.literal_eval(override)


@pytest.mark.parametrize("spec", EXPERIMENT_PROFILE_SPECS, ids=lambda spec: spec.profile)
def test_registered_budget_matches_independent_upstream(spec):
    upstream = _upstream_phase1(spec)
    assert UPSTREAM_PHASE1_MAX_TOKENS_BY_PROFILE[spec.profile] == upstream
    completer = "ttt_discover/tinker_utils/completers.py"
    context = _class_default(completer, "TwoPhaseTokenCompleter", "context_window")
    buffer = _class_default(completer, "TwoPhaseTokenCompleter", "context_buffer")
    path = ROOT / spec.config_relative_path("qwen3_8b")
    values = load_config_mapping(path)
    assert values["TT_PHASE1_MAX_TOKENS"] == upstream
    assert values["TT_CONTEXT_WINDOW"] == context == 32768
    assert values["TT_CONTEXT_BUFFER"] == buffer == 50
    assert values["ROLLOUT_MAX_RESPONSE_LEN"] == context


@pytest.mark.parametrize("spec", EXPERIMENT_PROFILE_SPECS, ids=lambda spec: spec.profile)
@pytest.mark.parametrize("purpose", ["full", "smoke"])
def test_real_launch_argv_preserves_each_upstream_budget(monkeypatch, spec, purpose):
    monkeypatch.setattr(core, "repository_revision", lambda _: "a" * 40)
    _, payload = core.build_launch_artifacts(
        config=ROOT / spec.config_relative_path("qwen3_8b"),
        method=ROOT / "configs/methods/dft.yaml", purpose=purpose, run_label="repBudget",
        launch_run_id="00000000-0000-4000-8000-000000000001",
        run_timestamp_utc="20260911T1200Z",
        source_env={"USER": "tester", "PATH": os.environ["PATH"]},
    )
    for key, flag, value in (
        ("TT_CONTEXT_WINDOW", "--tt-context-window", 32768),
        ("TT_CONTEXT_BUFFER", "--tt-context-buffer", 50),
        ("TT_PHASE1_MAX_TOKENS", "--tt-phase1-max-tokens", UPSTREAM_PHASE1_MAX_TOKENS_BY_PROFILE[spec.profile]),
        ("ROLLOUT_MAX_RESPONSE_LEN", "--rollout-max-response-len", 32768),
    ):
        assert payload["base_job_env"][key] == str(value)
        assert core._arg_values(payload["train_argv"], flag) == [str(value)]
    assert "--tt-enable-two-phase" in payload["train_argv"]


@pytest.mark.parametrize("model", OFFICIAL_MODEL_IDS)
@pytest.mark.parametrize("key,configured", [
    ("TT_CONTEXT_WINDOW", "25000"),
    ("TT_CONTEXT_BUFFER", "16"),
    ("TT_PHASE1_MAX_TOKENS", "20000"),
    ("ROLLOUT_MAX_RESPONSE_LEN", "24000"),
])
def test_profile_identity_check_does_not_pin_budget_defaults(model, key, configured):
    path = ROOT / f"configs/erdos_min_overlap/{model}/erdos.yaml"
    registered = resolve_registered_experiment_profile(path, repository_root=ROOT)
    values = {k: str(v) for k, v in load_config_mapping(path).items()}
    validate_registered_profile_values(registered, values)
    values[key] = configured
    validate_registered_profile_values(registered, values)


def test_retired_gpt_oss_configuration_is_absent():
    assert OFFICIAL_MODEL_IDS == ("qwen3_8b", "qwen38_27b")
    assert not (ROOT / "configs/models/gpt_oss_120b.yaml").exists()
    assert not list((ROOT / "configs").glob("*/gpt_oss_120b/*.yaml"))
