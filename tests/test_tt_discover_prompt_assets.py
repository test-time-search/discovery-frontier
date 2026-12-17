import asyncio
import ast
import hashlib
import importlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from upstream_reference_support import reference_root
import yaml
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OPENEVOLVE_ROOT = ROOT / "openevolve_adapted"
for path in (ROOT, OPENEVOLVE_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from openevolve.config import Config, LLMModelConfig, PromptConfig
from openevolve.database import Program, ProgramDatabase
from openevolve.evolving_gym.single_task_gym import (
    SingleTaskEvolvingGym,
    _is_fenced_code_block as _gym_is_fenced_code_block,
)
from openevolve.evolving_gym.tt_sampler import (
    TTSamplerConfig,
    TTStateSampler,
    TT_SAMPLER_SCHEMA_VERSION,
    TT_UPSTREAM_CONSTRUCTION_LENGTH_LIMITS,
    TT_UPSTREAM_MAX_CONSTRUCTION_LEN,
)
from openevolve.evolving_gym.tt_state import TTState, _is_fenced_code_block as _state_is_fenced_code_block
from openevolve.llm.openai import OpenAILLM
from openevolve.prompt.builder_context import PromptBuilderContext
from openevolve.prompt.sampler import PromptSampler
from openevolve_adapted.examples.ac_inequalities import reference as ac_reference
from openevolve_adapted.examples.ac_inequalities.prompt_builder import build_ac1_prompt, build_ac2_prompt
from tools.upstream_prompt_reference import _normalize, extract_upstream_circle_validate_packing_source


PROFILE_CONFIGS = {
    "ac1": ROOT / "openevolve_adapted" / "examples" / "ac_inequalities" / "configs" / "ac1.yaml",
    "ac2": ROOT / "openevolve_adapted" / "examples" / "ac_inequalities" / "configs" / "ac2.yaml",
    "circle_packing_n26": ROOT / "openevolve_adapted" / "examples" / "circle_packing" / "configs" / "n26.yaml",
    "circle_packing_n32": ROOT / "openevolve_adapted" / "examples" / "circle_packing" / "configs" / "n32.yaml",
    "erdos": ROOT / "openevolve_adapted" / "examples" / "erdos_min_overlap" / "configs" / "erdos.yaml",
    "ahc039": ROOT / "openevolve_adapted" / "examples" / "ahc" / "configs" / "ahc039.yaml",
    "ahc058": ROOT / "openevolve_adapted" / "examples" / "ahc" / "configs" / "ahc058.yaml",
    "trimul": ROOT / "openevolve_adapted" / "examples" / "gpu_mode" / "configs" / "trimul.yaml",
    "mla_decode_nvidia": ROOT / "openevolve_adapted" / "examples" / "gpu_mode" / "configs" / "mla_decode_nvidia.yaml",
    "denoising_pancreas": ROOT / "openevolve_adapted" / "examples" / "denoising" / "configs" / "pancreas.yaml",
}

FIXTURE_DIR = ROOT / "tests" / "fixtures" / "prompt_golden"


def _candidate_module_source(wrapper: str) -> str:
    """Extract the Python module the isolated wrapper writes before running it."""
    calls = [
        node for node in ast.walk(ast.parse(wrapper))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and node.func.attr == "write" and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "_tt_module_file"
    ]
    assert len(calls) == 1
    return ast.literal_eval(calls[0].args[0])


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").replace("\r\n", "\n").lstrip("\ufeff")


def _load_yaml(path: Path):
    return yaml.safe_load(_read_text(path))


def _load_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def cpu_backend_construction_without_execution(monkeypatch):
    """Initial-state tests exercise Gym setup, without needing a Slurm runtime."""
    def construct(config):
        assert config["type"] == "slurm_bwrap"
        assert isinstance(config["slurm_bwrap"], dict)

        def forbidden(*_args, **_kwargs):
            raise AssertionError("initial-state fixture must not execute a candidate")

        return SimpleNamespace(run_program=forbidden, run_pipeline=forbidden)

    monkeypatch.setattr(
        "openevolve.evolving_gym.single_task_gym.create_execution_backend", construct,
    )


def _install_scientific_pipeline_adapter(monkeypatch):
    """Run real wrappers and generated scorers; this does not test containment."""
    from openevolve.modular_utils import evaluation_controller as controller_module
    from openevolve.modular_utils.execution_result import ExecutionResult

    def run_pipeline(phases, *, timeout_seconds):
        assert [phase["name"] for phase in phases] == ["candidate", "score"]
        for phase in phases:
            completed = subprocess.run(
                [sys.executable, phase["program_path"]],
                cwd=phase["working_directory"],
                env={**os.environ, **phase["env_vars"]},
                capture_output=True, text=True,
                timeout=phase.get("timeout_seconds", timeout_seconds),
            )
            if completed.returncode:
                break
        return ExecutionResult(
            success=completed.returncode == 0, exit_code=completed.returncode,
            stdout=completed.stdout, stderr=completed.stderr,
            runtime_seconds=0.0, timeout_occurred=False,
            resource_telemetry={"failed_phase": phase["name"]} if completed.returncode else {},
        )

    monkeypatch.setattr(
        controller_module, "create_execution_backend",
        lambda _config: SimpleNamespace(run_pipeline=run_pipeline),
    )


def _extract_upstream_class_attr(path: Path, class_name: str, attr_name: str):
    tree = ast.parse(_read_text(path), filename=str(path))
    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or node.name != class_name:
            continue
        for stmt in node.body:
            if not isinstance(stmt, ast.Assign):
                continue
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id == attr_name:
                    return ast.literal_eval(stmt.value)
    raise AssertionError(f"Missing {class_name}.{attr_name} in {path}")


def _fixture(profile: str) -> dict:
    return json.loads(_read_text(FIXTURE_DIR / f"{profile}.json"))


def _context_for_profile(profile: str) -> PromptBuilderContext:
    cfg = Config.from_yaml(PROFILE_CONFIGS[profile])
    fixture = _fixture(profile)
    state = TTState.from_dict(fixture["state_case"])
    target = cfg.template_variables.get("core_parameters", {}).get("target_value")
    optimize_mode = "maximize"
    if profile in {"ac1", "erdos", "trimul", "mla_decode_nvidia"}:
        optimize_mode = "minimize"
    return PromptBuilderContext(
        task=profile,
        problem_type=str(cfg.template_variables.get("PROBLEM_TYPE", profile)),
        core_parameters=dict(cfg.template_variables.get("core_parameters", {}) or {}),
        language=cfg.language or "python",
        tt_state=state,
        tt_target_metric=target,
        tt_optimize_mode=optimize_mode,
        current_program=state.code,
        program_metrics={"combined_score": state.value},
        template_variables=dict(cfg.template_variables or {}),
    )


def _build_prompt(profile: str) -> dict:
    cfg = Config.from_yaml(PROFILE_CONFIGS[profile])
    sampler = PromptSampler(cfg.prompt)
    ctx = _context_for_profile(profile)
    language = cfg.language or "python"
    current_program = ctx.current_program or (
        "int main() { return 0; }\n" if language == "cpp" else "def current_program():\n    return None\n"
    )
    return sampler.build_prompt(
        current_program=current_program,
        parent_program=current_program,
        program_metrics=ctx.program_metrics,
        previous_programs=[],
        top_programs=[],
        inspirations=[],
        language=language,
        evolution_round=0,
        diff_based_evolution=True,
        program_artifacts=None,
        builder_context=ctx,
    )


def _extract_function_source(path: Path, function_name: str) -> str:
    lines = _read_text(path).splitlines()
    start = None
    for idx, line in enumerate(lines):
        if line.startswith(f"def {function_name}("):
            start = idx
            break
    assert start is not None, f"missing function {function_name} in {path}"

    end = len(lines)
    for idx in range(start + 1, len(lines)):
        if lines[idx].startswith("def ") or lines[idx].startswith("EVALUATE_"):
            end = idx
            break
    return "\n".join(lines[start:end]).strip()


def _strip_evolve_markers(text: str) -> str:
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped in {
            "# EVOLVE-BLOCK-START",
            "# EVOLVE-BLOCK-END",
            "// EVOLVE-BLOCK-START",
            "// EVOLVE-BLOCK-END",
        }:
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def _extract_from_function(text: str, function_name: str) -> str:
    pattern = rf"(def {re.escape(function_name)}\(.*)"
    match = re.search(pattern, text, re.DOTALL)
    assert match is not None, f"missing function {function_name}"
    return match.group(1).strip()


def test_upstream_prompt_asset_layout():
    upstream_with_prompt_py = {
        reference_root() / "examples" / "ac_inequalities" / "prompt.py",
        reference_root() / "examples" / "ahc" / "prompt.py",
        reference_root() / "examples" / "denoising" / "prompt.py",
        reference_root() / "examples" / "gpu_mode" / "prompt.py",
    }
    for path in upstream_with_prompt_py:
        assert path.exists(), path

    assert not (reference_root() / "examples" / "circle_packing" / "prompt.py").exists()
    assert not (reference_root() / "examples" / "erdos_min_overlap" / "prompt.py").exists()


def test_phase2_prompt_refs_match_plan():
    expected_builder_refs = {
        PROFILE_CONFIGS["ac1"]: "openevolve_adapted.examples.ac_inequalities.prompt_builder:build_ac1_prompt",
        PROFILE_CONFIGS["ac2"]: "openevolve_adapted.examples.ac_inequalities.prompt_builder:build_ac2_prompt",
        PROFILE_CONFIGS["circle_packing_n26"]: "openevolve_adapted.examples.circle_packing.prompt_builder:build_circle_packing_prompt",
        PROFILE_CONFIGS["circle_packing_n32"]: "openevolve_adapted.examples.circle_packing.prompt_builder:build_circle_packing_prompt",
        PROFILE_CONFIGS["erdos"]: "openevolve_adapted.examples.erdos_min_overlap.prompt_builder:build_erdos_prompt",
        PROFILE_CONFIGS["ahc039"]: "openevolve_adapted.examples.ahc.prompt_builder:build_ahc039_prompt",
        PROFILE_CONFIGS["ahc058"]: "openevolve_adapted.examples.ahc.prompt_builder:build_ahc058_prompt",
        PROFILE_CONFIGS["trimul"]: "openevolve_adapted.examples.gpu_mode.prompt_builder:build_trimul_prompt",
        PROFILE_CONFIGS["mla_decode_nvidia"]: "openevolve_adapted.examples.gpu_mode.prompt_builder:build_mla_decode_prompt",
        ROOT
        / "openevolve_adapted"
        / "examples"
        / "denoising"
        / "configs"
        / "pancreas.yaml": "openevolve_adapted.examples.denoising.prompt_builder:build_denoising_prompt",
    }
    for path, builder_ref in expected_builder_refs.items():
        assert _load_yaml(path)["prompt"]["builder_ref"] == builder_ref


def test_prompt_golden_exporter_uses_independent_reference_module():
    exporter = _read_text(ROOT / "tools" / "export_upstream_prompt_goldens.py")
    assert "from tools.upstream_prompt_reference import render_reference_prompt" in exporter
    assert "prompt_builder import" not in exporter
    assert "from openevolve_adapted.examples.ac_inequalities.prompt_builder import" not in exporter
    assert "build_circle_packing_prompt" not in exporter


def test_reference_export_reproduces_shipped_fixtures(monkeypatch, tmp_path):
    reference_root()
    from tools import export_upstream_prompt_goldens as exporter

    monkeypatch.setattr(exporter, "FIXTURE_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["export_upstream_prompt_goldens"])
    exporter.main()
    expected = {path.name: path.read_bytes() for path in FIXTURE_DIR.glob("*.json")}
    assert {path.name: path.read_bytes() for path in tmp_path.glob("*.json")} == expected


def test_ac_reference_renderer_does_not_call_production_builder():
    reference_tool = _read_text(ROOT / "tools" / "upstream_prompt_reference.py")
    assert "openevolve_adapted.examples.ac_inequalities.prompt_builder" not in reference_tool
    assert "build_ac1_prompt" not in reference_tool
    assert "build_ac2_prompt" not in reference_tool


def test_ac_canonical_initial_programs_are_self_contained_and_canonical():
    for filename, problem_type in [
        ("initial_program_ac1.py", "first_autocorrelation_inequality"),
        ("initial_program_ac2.py", "second_autocorrelation_inequality"),
    ]:
        path = ROOT / "openevolve_adapted" / "examples" / "ac_inequalities" / "initial_programs" / filename
        source = _read_text(path)
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert node.module is None or not node.module.startswith("ref"), filename
            if isinstance(node, ast.Import):
                assert all(not alias.name.startswith("ref") for alias in node.names), filename
        assert "first_autocorr_inequality" not in source
        assert "second_autocorr_inequality" not in source
        assert problem_type in source


def test_ac_canonical_initial_programs_import_smoke_or_skip_non_core_dependencies():
    for filename in ["initial_program_ac1.py", "initial_program_ac2.py"]:
        path = ROOT / "openevolve_adapted" / "examples" / "ac_inequalities" / "initial_programs" / filename
        module_name = f"ac_initial_import_smoke_{path.stem}"
        spec = importlib.util.spec_from_file_location(module_name, path)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        try:
            spec.loader.exec_module(module)
        except ModuleNotFoundError as exc:
            if exc.name in {"scipy", "tqdm"}:
                pytest.skip(f"{filename} optional dependency missing: {exc.name}")
            raise


def test_ac_configs_do_not_copy_legacy_ref_folders():
    for profile in ["ac1", "ac2"]:
        config = _load_yaml(PROFILE_CONFIGS[profile])
        assert "copy_folders" not in config.get("sandbox", {})
        raw = _read_text(PROFILE_CONFIGS[profile])
        assert "copy_folders" not in raw
        assert "initial_programs/ref" not in raw


def test_ac2_config_and_golden_are_utf8_without_mojibake():
    mojibake_markers = ["\ufeff", "\ufffd", "鈥", "脳", "绛", "鍗", "彲"]
    for path in [
        PROFILE_CONFIGS["ac2"],
        FIXTURE_DIR / "ac2.json",
    ]:
        raw = path.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), path
        text = raw.decode("utf-8")
        for marker in mojibake_markers:
            assert marker not in text, (path, marker)


def test_ahc039_shipped_prompt_matches_independent_upstream():
    ahc_current = ROOT / "openevolve_adapted" / "examples" / "ahc" / "prompt.py"
    ahc_upstream = reference_root() / "examples" / "ahc" / "prompt.py"
    assert _load_module("df_ahc039_prompt", ahc_current).AHC039_PROMPT == (
        _load_module("ref_ahc039_prompt", ahc_upstream).AHC039_PROMPT
    )


def test_gpu_prompt_assets_match_optional_upstream():
    upstream_path = reference_root() / "examples" / "gpu_mode" / "prompt.py"

    current_gpu = _load_module(
        "gpu_prompt_current",
        ROOT / "openevolve_adapted" / "examples" / "gpu_mode" / "prompt.py",
    )
    upstream_gpu = _load_module(
        "gpu_prompt_upstream",
        upstream_path,
    )
    assert current_gpu.TRIMUL_PROMPT == upstream_gpu.TRIMUL_PROMPT
    upstream_h100_tail = "\n".join(
        [
            "Rules:",
            "- The tensors arguments passed in will be already on your cuda device.",
            "- Define all of your code in one final ```python ``` block.",
            "- We will test the correctness of your kernel on multiple input shapes, make sure to support different potential test cases.",
            "- You are allowed to use mixed precision computations, but make sure your final output is in float32.",
            "- You must use trition 3.3.1 and these kernels will be run on an H100.",
            "- You do not have to implement everything in triton, you may choose to have some of the operations done in pytorch. However, you must implement at least part of the operations in a kernel.",
            "- Include a short docstring at the top summarizing your algorithm.",
        ]
    )
    assert current_gpu.TRIMUL_RULES_TAIL_UPSTREAM_H100 == upstream_h100_tail
    assert current_gpu.trimul_rules_tail_for_target("h100_compat") == upstream_h100_tail
    assert current_gpu.trimul_rules_tail_for_target("h200_local") == upstream_h100_tail.replace("H100", "H200")
    with pytest.raises(ValueError, match="Unknown trimul GPU verifier target"):
        current_gpu.trimul_rules_tail_for_target("h200_native")
    assert current_gpu.MLA_DECODE_PROMPT == upstream_gpu.MLA_DECODE_PROMPT
    assert current_gpu.MLA_DECODE_PROMPT_END == upstream_gpu.MLA_DECODE_PROMPT_END


@pytest.mark.parametrize(
    "profile",
    [
        "ac1",
        "ac2",
        "circle_packing_n26",
        "circle_packing_n32",
        "erdos",
        "ahc039",
        "ahc058",
        "trimul",
        "mla_decode_nvidia",
    ],
)
def test_phase2_builder_prompts_match_committed_goldens(profile: str):
    fixture = _fixture(profile)
    prompt = _build_prompt(profile)
    assert prompt["system"] is None
    if profile in {"ahc039", "ahc058"}:
        assert hashlib.sha256(prompt["user"].encode()).hexdigest() == fixture["reference_prompt_sha256"]
        return
    expected = fixture["reference_prompt"]
    if profile.startswith("circle_packing_"):
        # Keep the upstream golden frozen; the local protocol tightens only
        # the four boundary comparisons and the pairwise comparison.
        assert expected.count("1e-12") == 5
        expected = expected.replace("1e-12", "1e-14")
    assert prompt["user"] == expected


@pytest.mark.parametrize("profile", ["circle_packing_n26", "circle_packing_n32"])
def test_circle_prompt_goldens_use_upstream_unit_square_and_fenced_state_code(profile: str):
    fixture = _fixture(profile)
    assert "unit square [0,1]×[0,1]" in fixture["reference_prompt"]
    assert fixture["state_case"]["code"].startswith("```python\n")
    assert fixture["state_case"]["code"].endswith("\n```")


def test_ac1_prompt_regression_does_not_reintroduce_height_sequence_import_rule():
    prompt = _build_prompt("ac1")
    assert "Do not import height_sequence_1 yourself" not in prompt["user"]


def test_circle_packing_frozen_reference_tracks_upstream_validate_source():
    reference_root()
    reference_module = importlib.import_module("tools.upstream_prompt_reference")
    frozen = getattr(reference_module, "_FROZEN_CIRCLE_VALIDATE_PACKING")
    assert _normalize(frozen) == _normalize(extract_upstream_circle_validate_packing_source())


def test_builder_ref_fail_fast_on_invalid_symbol():
    sampler = PromptSampler(PromptConfig(builder_ref="not.a.module:missing"))
    with pytest.raises((ImportError, ModuleNotFoundError, ValueError, AttributeError)):
        sampler.build_prompt(builder_context=_context_for_profile("ac1"))


def _load_upstream_state_class():
    import types

    tt_pkg = types.ModuleType("ttt_discover")
    tt_pkg.__path__ = []  # type: ignore[attr-defined]
    rl_pkg = types.ModuleType("ttt_discover.rl")
    rl_pkg.__path__ = []  # type: ignore[attr-defined]
    types_mod = types.ModuleType("ttt_discover.rl.types")

    class StepResult:
        def __init__(self, reward=None, episode_done=False, next_observation=None, next_stop_condition=None, metrics=None):
            self.reward = reward
            self.episode_done = episode_done
            self.next_observation = next_observation
            self.next_stop_condition = next_stop_condition
            self.metrics = metrics or {}

    types_mod.Action = object
    types_mod.StepResult = StepResult
    sys.modules.setdefault("ttt_discover", tt_pkg)
    sys.modules.setdefault("ttt_discover.rl", rl_pkg)
    sys.modules["ttt_discover.rl.types"] = types_mod
    upstream_state_module = _load_module(
        "upstream_tt_state",
        reference_root() / "ttt_discover" / "tinker_utils" / "state.py",
    )
    return upstream_state_module.State


def test_tt_state_to_prompt_matches_upstream_state():
    UpstreamState = _load_upstream_state_class()

    state = TTState(
        program_id="program",
        timestep=3,
        value=-1.507321,
        raw_score=1.507321,
        code="def foo():\n    return 1\n",
        construction=[0.1, 0.2, 0.3],
        parent_values=[-1.512844, -1.515992],
        observation="stdout fragment",
    )
    upstream_state = UpstreamState(
        timestep=3,
        construction=[0.1, 0.2, 0.3],
        code="def foo():\n    return 1\n",
        value=-1.507321,
        parent_values=[-1.512844, -1.515992],
        observation="stdout fragment",
    )

    current = state.to_prompt(1.5030, metric_name="C1 score", maximize=False, language="python")
    reference = upstream_state.to_prompt(1.5030, metric_name="C1 score", maximize=False, language="python")
    assert current == reference


def test_tt_state_no_parent_minimize_prompt_keeps_directional_wording():
    state = TTState(
        program_id="program",
        timestep=-1,
        value=-1.507321,
        raw_score=1.507321,
        code="def foo():\n    return 1\n",
        construction=[0.1, 0.2, 0.3],
        parent_values=[],
    )

    prompt = state.to_prompt(1.5030, metric_name="C1 score", maximize=False, language="python")

    assert "Current C1 score (lower is better): 1.507321" in prompt
    assert "Current C1 score (higher is better)" not in prompt


@pytest.mark.parametrize(
    "construction,expects_delta",
    [
        ([], False),
        (None, False),
        ([1.0, 2.0, 3.0], True),
        ({"centers": [[0.1, 0.1]], "radii": [0.2]}, True),
    ],
)
def test_tt_state_circle_prompt_branches_match_upstream_state(construction, expects_delta):
    UpstreamState = _load_upstream_state_class()
    base = {
        "timestep": 3,
        "value": 2.611,
        "code": "def run_packing():\n    return None\n",
        "parent_values": [2.604],
    }
    local_state = TTState(
        program_id="program",
        raw_score=2.611,
        construction=construction,
        **base,
    )
    upstream_state = UpstreamState(construction=construction, **base)

    current = local_state.to_prompt(2.636, metric_name="sum of radii", maximize=True, language="python")
    reference = upstream_state.to_prompt(2.636, metric_name="sum of radii", maximize=True, language="python")
    assert current == reference
    assert ("before and after" in current) is expects_delta


def test_tt_state_circle_empty_construction_uses_value_only_prompt_branch():
    base = {
        "program_id": "program",
        "timestep": 3,
        "value": 2.611,
        "raw_score": 2.611,
        "code": "def run_packing():\n    return None\n",
        "parent_values": [2.604],
    }
    for construction in ([], None):
        prompt = TTState(construction=construction, **base).to_prompt(
            2.636,
            metric_name="sum of radii",
            maximize=True,
        )
        assert "Current sum of radii" in prompt
        assert "before and after" not in prompt
        assert " -> " not in prompt

    retained_prompt = TTState(construction=[1.0, 2.0, 3.0], **base).to_prompt(
        2.636,
        metric_name="sum of radii",
        maximize=True,
    )
    assert "before and after" in retained_prompt
    assert "2.604000 -> 2.611000" in retained_prompt

    legacy_circle_prompt = TTState(
        construction={"centers": [[0.1, 0.1]], "radii": [0.2]},
        **base,
    ).to_prompt(2.636, metric_name="sum of radii", maximize=True)
    assert "before and after" in legacy_circle_prompt
    assert "2.604000 -> 2.611000" in legacy_circle_prompt


def _pancreas_builder_context() -> PromptBuilderContext:
    fixture = _fixture("pancreas")
    state = TTState.from_dict(fixture["state_case"])
    return PromptBuilderContext(
        task="pancreas",
        problem_type="denoising_pancreas",
        core_parameters={
            "dataset": "pancreas",
            "target_value": 0.2316,
            "mse": 0.2316,
            "poisson": 0.0370,
        },
        language="python",
        tt_state=state,
        tt_target_metric=0.2316,
        tt_optimize_mode="minimize",
        current_program=state.code,
        program_metrics={"combined_score": state.value},
        template_variables={"MAX_RUNTIME": 530, "OPTIMIZE_MODE": "minimize"},
    )


def test_pancreas_upstream_reference_golden_remains_stable():
    """Upstream-reference drift guard for the pancreas profile.

    Scope: this test ONLY locks the output of
    ``tools.upstream_prompt_reference.render_pancreas_reference`` against the
    committed fixture. It is the pancreas-side analog of what
    ``test_phase2_builder_prompts_match_committed_goldens`` does for the nine
    builder profiles: it catches drift in the **upstream** prompt module as
    re-rendered by our reference tool.

    It does NOT assert that the local canonical ``asset_ref`` path produces
    the same string — that divergence is known (the local sampler assembles
    state/code context through the AlphaEvolve user template rather than
    inlining it inside ``get_question()`` the way upstream does) and is
    guarded separately by
    ``test_asset_ref_pancreas_canonical_path_embeds_render_system_prompt``.
    """
    import importlib

    from tools.upstream_prompt_reference import render_reference_prompt

    fixture = _fixture("pancreas")
    ctx = _pancreas_builder_context()

    reference_root()
    rerendered = render_reference_prompt("pancreas", ctx)
    assert rerendered == fixture["reference_prompt"], (
        "Upstream denoising prompt drifted from committed pancreas golden"
    )

    # Anchor assertions on the upstream reference shape.
    assert "<<<EVALUATE_MSE_FUNC>>>" not in rerendered
    assert "<<<EVALUATE_POISSON_FUNC>>>" not in rerendered
    assert "## Budget & Resources" in rerendered
    assert "**Time budget**: 400s" in rerendered
    assert "Write your improved `magic_denoise` function." in rerendered

    # Lock the fixture's source-of-truth with the currently vendored upstream
    # prompt module so we notice if TTT-discover/examples/denoising/prompt.py
    # is re-imported from a different upstream revision.
    reference_module = importlib.import_module("tools.upstream_prompt_reference")
    upstream_prompt_mod = reference_module._upstream_denoising_prompt()
    assert "## Problem" in upstream_prompt_mod.SYSTEM_PROMPT
    assert "Your task is to develop a denoising algorithm" in upstream_prompt_mod.SYSTEM_PROMPT


def test_denoising_builder_canonical_path_matches_upstream_reference():
    """Canonical denoising builder path should render the upstream get_question shape."""

    denoising_cfg_path = (
        ROOT
        / "openevolve_adapted"
        / "examples"
        / "denoising"
        / "configs"
        / "pancreas.yaml"
    )
    cfg = Config.from_yaml(denoising_cfg_path)
    sampler = PromptSampler(cfg.prompt)
    ctx = _pancreas_builder_context()
    state = ctx.tt_state
    fixture = _fixture("pancreas")

    prompt = sampler.build_prompt(
        current_program=state.code,
        parent_program=state.code,
        program_metrics=ctx.program_metrics,
        previous_programs=[],
        top_programs=[],
        inspirations=[],
        language="python",
        evolution_round=0,
        diff_based_evolution=True,
        program_artifacts=None,
        builder_context=ctx,
    )

    assert prompt["system"] is None
    assert prompt["user"] == fixture["reference_prompt"]
    assert "Adaptive MAGIC-style baseline" not in prompt["user"]
    assert "EVOLVE-BLOCK-START" not in prompt["user"]
    assert "save_search_results" not in prompt["user"]
    assert "## Budget & Resources" in prompt["user"]
    assert "**Time budget**: 400s" in prompt["user"]


def test_denoising_prompt_renderer_injects_local_eval_functions_and_budget():
    current_prompt = _load_module(
        "denoising_prompt_current",
        ROOT / "openevolve_adapted" / "examples" / "denoising" / "prompt.py",
    )

    current_utils_path = ROOT / "openevolve_adapted" / "examples" / "denoising" / "utils.py"
    upstream_utils_path = OPENEVOLVE_ROOT / "examples" / "denoising" / "reference" / "utils.py"
    assert _extract_function_source(current_utils_path, "evaluate_mse") == _extract_function_source(
        upstream_utils_path,
        "evaluate_mse",
    )
    assert _extract_function_source(current_utils_path, "evaluate_poisson") == _extract_function_source(
        upstream_utils_path,
        "evaluate_poisson",
    )

    rendered = current_prompt.render_system_prompt()
    assert "<<<EVALUATE_MSE_FUNC>>>" not in rendered
    assert "<<<EVALUATE_POISSON_FUNC>>>" not in rendered
    assert "Your task is to develop a denoising algorithm" in rendered
    assert "**Time budget**: 400s" in rendered
    assert "**CPUs**: 2 available" in rendered


def test_circle_packing_profiles_select_distinct_official_seeds():
    n26_cfg = _load_yaml(ROOT / "configs" / "circle_packing" / "qwen3_8b" / "n26.yaml")
    n32_cfg = _load_yaml(ROOT / "configs" / "circle_packing" / "qwen3_8b" / "n32.yaml")
    assert n26_cfg["INITIAL_PROGRAM_POSTFIX"] == "_n26"
    assert n32_cfg["INITIAL_PROGRAM_POSTFIX"] == "_n32"

    n26_initial = _read_text(
        ROOT / "openevolve_adapted" / "examples" / "circle_packing" / "initial_programs" / "initial_program_n26.py"
    )
    n32_initial = _read_text(
        ROOT / "openevolve_adapted" / "examples" / "circle_packing" / "initial_programs" / "initial_program_n32.py"
    )
    for needle in [
        "def run_packing():",
        "r_initial = 0.102",
        "result = minimize(",
    ]:
        assert needle in _strip_evolve_markers(n26_initial)
    assert "return centers, radii, sum_radii" in _strip_evolve_markers(n26_initial)

    for needle in [
        "def run_packing():",
        "r_initial = 1.0 / (2.0 + 5.0 * np.sqrt(3))",
        "def constraint_overlap(x):",
    ]:
        assert needle in _strip_evolve_markers(n32_initial)
    assert "return np.asarray(centers_opt, dtype=float), np.asarray(radii_opt, dtype=float), sum_radii" in _strip_evolve_markers(n32_initial)


def test_official_initial_programs_still_align_with_upstream_or_paper_sources():
    ahc_initial = _read_text(
        ROOT / "openevolve_adapted" / "examples" / "ahc" / "initial_programs" / "initial_program_ahc039.cpp"
    )
    ahc_prompt = _load_module(
        "ahc_prompt_current",
        ROOT / "openevolve_adapted" / "examples" / "ahc" / "prompt.py",
    )
    ahc_initial_norm = _strip_evolve_markers(ahc_initial)
    ahc_best_norm = _strip_evolve_markers(ahc_prompt.AHC039_BEST_CODE)
    for needle in [
        "#include <iostream>",
        "const int MAX_COORD_VAL = 100000;",
        "delete_kdtree(fish_kdtree_root);",
        "return 0;",
    ]:
        assert needle in ahc_best_norm
        assert needle in ahc_initial_norm

    mla_initial = _read_text(
        ROOT / "openevolve_adapted" / "examples" / "gpu_mode" / "initial_programs" / "initial_program_mla_decode_nvidia.py"
    )
    gpu_prompt = _load_module(
        "gpu_prompt_current_again",
        ROOT / "openevolve_adapted" / "examples" / "gpu_mode" / "prompt.py",
    )
    assert _strip_evolve_markers(mla_initial) == _strip_evolve_markers(gpu_prompt.MLA_DECODE_INITIAL_STATE)

    trimul_bootstrap = _read_text(
        ROOT
        / "openevolve_adapted"
        / "examples"
        / "gpu_mode"
        / "initial_programs"
        / "initial_program_trimul.py"
    )
    assert "@triton.jit" not in trimul_bootstrap
    assert "custom_kernel" not in trimul_bootstrap
    bootstrap_module = ast.parse(trimul_bootstrap)
    assert len(bootstrap_module.body) == 2
    assert isinstance(bootstrap_module.body[0], ast.Expr)
    assert isinstance(bootstrap_module.body[1], ast.ImportFrom)
    assert bootstrap_module.body[1].module == "__future__"


def test_single_task_gym_extracts_construction_per_family_contract():
    gym = object.__new__(SingleTaskEvolvingGym)

    def _extract(problem_type: str, data):
        gym.config = SimpleNamespace(template_variables={"PROBLEM_TYPE": problem_type})
        return gym._extract_tt_construction({"current_solution": {"data": data}})

    assert _extract("first_autocorrelation_inequality", [1.0, 2.0]) == [1.0, 2.0]
    assert _extract("second_autocorrelation_inequality", [3.0, 4.0]) == [3.0, 4.0]
    assert _extract("circle_packing_n26", ([[0.1, 0.2]], [0.3])) == []
    assert _extract("circle_packing_n32", ([[0.1, 0.2]], [0.3])) == []
    assert _extract("denoising_pancreas", (0.2316, 0.0370)) == []
    assert _extract("denoising_pancreas", [0.2316, 0.0370]) == []
    assert _extract("denoising_pancreas", [0.2316]) is None
    assert _extract("erdos_min_overlap", ([0.2, 0.3], 0.381, 64)) == [0.2, 0.3]
    assert _extract("ahc039", {"ignored": True}) == []
    assert _extract("ahc058", {"ignored": True}) == []
    assert _extract("trimul", {"ignored": True}) == []
    gym.config = SimpleNamespace(template_variables={"PROBLEM_TYPE": "mla_decode_nvidia"})
    assert gym._extract_tt_construction(None) == []


def test_single_task_gym_error_correctness_is_tt_discover_only():
    gym = object.__new__(SingleTaskEvolvingGym)
    gym.evolving_gym_mode = "tt_discover"
    assert gym._tt_error_metric_kwargs() == {"correctness": 0.0, "reward": 0.0, "raw_score": None}

    gym.config = SimpleNamespace(
        prompt=SimpleNamespace(builder_ref="openevolve_adapted.examples.circle_packing.prompt_builder:build_circle_packing_prompt"),
        template_variables={"PROBLEM_TYPE": "circle_packing_n26"},
    )
    assert gym._tt_error_metric_kwargs() == {"correctness": 0.0, "reward": 0.0, "raw_score": None}

    gym.evolving_gym_mode = "classic"
    assert gym._tt_error_metric_kwargs() == {}


def test_ac_reference_verifier_source_exports_expected_alias_structure():
    for mode, renamed in [
        ("ac1", "_tt_vendored_evaluate_sequence_ac1"),
        ("ac2", "_tt_vendored_evaluate_sequence_ac2"),
    ]:
        renamed_source = ac_reference.verifier_source_for_mode(mode, renamed)
        renamed_tree = ast.parse(renamed_source)
        function_names = [node.name for node in renamed_tree.body if isinstance(node, ast.FunctionDef)]
        assert function_names == [renamed]
        assert "def evaluate_sequence" not in renamed_source

        namespace = {"np": np}
        exec(renamed_source, namespace)
        assert callable(namespace[renamed])
        if mode == "ac1":
            assert namespace[renamed]([]) == np.inf
        else:
            with pytest.raises(ValueError, match="Empty sequence"):
                namespace[renamed]([])


@pytest.mark.parametrize(
    ("builder_ref", "problem_type", "child_code", "alias_name"),
    [
        (
            "openevolve_adapted.examples.ac_inequalities.prompt_builder:build_ac1_prompt",
            "first_autocorrelation_inequality",
            "def propose_candidate():\n    return list(height_sequence_1)\n",
            "evaluate_sequence_ac1",
        ),
        (
            "openevolve_adapted.examples.ac_inequalities.prompt_builder:build_ac2_prompt",
            "second_autocorrelation_inequality",
            "def construct_function():\n    return list(height_sequence_1)\n",
            "evaluate_sequence_ac2",
        ),
    ],
)
def test_ac_wrapper_preamble_exports_vendored_verifier_symbols(
    builder_ref: str,
    problem_type: str,
    child_code: str,
    alias_name: str,
):
    gym = object.__new__(SingleTaskEvolvingGym)
    gym.config = SimpleNamespace(
        prompt=SimpleNamespace(builder_ref=builder_ref),
        template_variables={"PROBLEM_TYPE": problem_type},
    )
    gym._tt_sampler = None
    construction = [0.2, 0.5, 0.7]
    wrapper = SingleTaskEvolvingGym._build_ac_evaluation_code(
        gym,
        child_code,
        {"construction": construction},
    )
    assert wrapper.count(f"def _tt_vendored_{alias_name}") == 1
    assert "_tt_trusted_evaluate_sequence" not in wrapper
    assert f"evaluate_sequence = _tt_vendored_{alias_name}" in wrapper
    namespace = {}
    exec(_candidate_module_source(wrapper), namespace)

    assert namespace["evaluate_sequence"] is namespace["evaluate_sequence_1"]
    mode = "ac1" if alias_name == "evaluate_sequence_ac1" else "ac2"
    assert namespace["evaluate_sequence"](construction) == pytest.approx(
        ac_reference.evaluate_sequence_for_mode(mode, construction)
    )
    assert "openevolve_adapted.examples" not in wrapper


def test_ac_local_raw_score_uses_frozen_reference_source():
    construction = [0.2, 0.5, 0.7, 0.1]
    gym = object.__new__(SingleTaskEvolvingGym)

    for ac_mode in ["ac1", "ac2"]:
        assert SingleTaskEvolvingGym._evaluate_ac_construction(gym, ac_mode, construction) == pytest.approx(
            ac_reference.evaluate_sequence_for_mode(ac_mode, construction)
        )


def test_ac_wrapper_render_and_execute_does_not_require_pythonpath(tmp_path: Path):
    script = f"""
import os
import sys
from pathlib import Path

repo = Path({str(ROOT)!r})
sys.path.insert(0, str(repo))
sys.path.insert(0, str(repo / "openevolve_adapted"))
from types import SimpleNamespace
from openevolve.evolving_gym.single_task_gym import SingleTaskEvolvingGym

os.chdir({str(tmp_path)!r})
gym = object.__new__(SingleTaskEvolvingGym)
gym.config = SimpleNamespace(
    prompt=SimpleNamespace(
        builder_ref="openevolve_adapted.examples.ac_inequalities.prompt_builder:build_ac1_prompt"
    ),
    template_variables={{"PROBLEM_TYPE": "first_autocorrelation_inequality"}},
)
gym._tt_sampler = None
code = SingleTaskEvolvingGym._build_ac_evaluation_code(
    gym,
    "def propose_candidate():\\n    return [1.0, 2.0, 3.0]\\n",
    {{"construction": [1.0, 2.0, 3.0]}},
)
assert "openevolve_adapted.examples" not in code
exec(code, {{}})
"""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(ROOT),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr + completed.stdout


def test_ac_wrapper_does_not_require_vendored_upstream_env(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("TT_DISCOVER_VENDORED_DIR", raising=False)
    gym = object.__new__(SingleTaskEvolvingGym)
    gym.config = SimpleNamespace(
        prompt=SimpleNamespace(
            builder_ref="openevolve_adapted.examples.ac_inequalities.prompt_builder:build_ac1_prompt"
        ),
        template_variables={"PROBLEM_TYPE": "first_autocorrelation_inequality"},
    )
    gym._tt_sampler = None

    wrapper = SingleTaskEvolvingGym._build_ac_evaluation_code(
        gym,
        "def propose_candidate():\n    return [1.0]\n",
        {"construction": [1.0]},
    )
    assert "openevolve_adapted.examples" not in wrapper
    assert "_tt_vendored_evaluate_sequence_ac1" in wrapper


def _circle_wrapper_gym(problem_type: str = "circle_packing_n26"):
    gym = object.__new__(SingleTaskEvolvingGym)
    gym.evolving_gym_mode = "tt_discover"
    gym.config = SimpleNamespace(
        prompt=SimpleNamespace(
            builder_ref="openevolve_adapted.examples.circle_packing.prompt_builder:build_circle_packing_prompt"
        ),
        template_variables={"PROBLEM_TYPE": problem_type},
    )
    return gym


def _write_circle_eval_config(tmp_path: Path, *, problem_type: str = "circle_packing_n26", n_circles: int = 2) -> Path:
    config_path = tmp_path / "circle_eval.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "variables": {
                    "PROBLEM_TYPE": problem_type,
                    "MAX_RUNTIME": 10,
                    "core_parameters": {"n_circles": n_circles},
                },
                "evaluator": {"timeout": 20},
                "execution_backend": {"type": "slurm_bwrap", "slurm_bwrap": {}},
            }
        )
    )
    return config_path


def test_circle_wrapper_calls_run_packing_and_writes_current_solution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    config_path = _write_circle_eval_config(tmp_path)
    monkeypatch.setenv("OPENEVOLVE_CONFIG_PATH", str(config_path))
    monkeypatch.chdir(tmp_path)

    child_code = """
import numpy as np
import sys
import program

if __name__ == "__main__":
    raise RuntimeError("main guard must not run")

def run_packing():
    assert __name__ == "program"
    assert sys.modules["program"] is program
    return np.array([[0.25, 0.25], [0.75, 0.75]]), np.array([0.1, 0.1]), 0.2
"""
    wrapper = SingleTaskEvolvingGym._build_circle_packing_evaluation_code(
        _circle_wrapper_gym(),
        child_code,
    )

    had_program = "program" in sys.modules
    previous_program = sys.modules.get("program")
    old_program = types.ModuleType("program")
    sys.modules["program"] = old_program
    try:
        exec(wrapper, {})
        assert sys.modules["program"] is old_program
    finally:
        if had_program:
            sys.modules["program"] = previous_program
        else:
            sys.modules.pop("program", None)

    search_info_path = tmp_path / "circle_packing_n26_search_data" / "search_info.json"
    with search_info_path.open() as f:
        search_info = json.load(f)
    assert search_info["current_solution"]["data"] == [
        [[0.25, 0.25], [0.75, 0.75]],
        [0.1, 0.1],
    ]


@pytest.mark.parametrize(
    ("child_code", "error_kind"),
    [
        ("x = 1\n", "missing_run_packing"),
        ("raise ValueError('top-level boom')\n", "model_exec_exception"),
        ("def run_packing():\n    raise ValueError('entrypoint boom')\n", "entrypoint_exception"),
        ("def run_packing():\n    return None\n", "none_return"),
        ("def run_packing():\n    return 'bad'\n", "string_return"),
        ("def run_packing():\n    return 42\n", "wrong_return_arity"),
        ("def run_packing():\n    return ([], [])\n", "wrong_return_arity"),
        ("def run_packing():\n    return (object(), [], 0.0)\n", "nonnumeric_solution"),
    ],
)
def test_circle_wrapper_fails_fast_on_entrypoint_contract_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    child_code: str,
    error_kind: str,
):
    config_path = _write_circle_eval_config(tmp_path)
    monkeypatch.setenv("OPENEVOLVE_CONFIG_PATH", str(config_path))
    monkeypatch.chdir(tmp_path)
    wrapper = SingleTaskEvolvingGym._build_circle_packing_evaluation_code(
        _circle_wrapper_gym(),
        child_code,
    )

    previous_program = sys.modules.pop("program", None)
    try:
        marker = f"[CIRCLE_WRAPPER_ERROR] kind={error_kind}"
        with pytest.raises(RuntimeError, match=re.escape(marker)):
            exec(wrapper, {})
        assert "program" not in sys.modules
    finally:
        if previous_program is not None:
            sys.modules["program"] = previous_program


def test_circle_wrapper_allows_verifier_to_score_valid_and_invalid_children(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    _install_scientific_pipeline_adapter(monkeypatch)
    config_path = _write_circle_eval_config(tmp_path)
    monkeypatch.setenv("OPENEVOLVE_CONFIG_PATH", str(config_path))
    existing_pythonpath = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join([str(ROOT), str(OPENEVOLVE_ROOT), existing_pythonpath]).rstrip(os.pathsep),
    )

    for name in ("verify", "evaluator_modular"):
        sys.modules.pop(name, None)
    evaluator_path = ROOT / "openevolve_adapted" / "examples" / "circle_packing" / "evaluators" / "evaluator_modular.py"
    spec = importlib.util.spec_from_file_location("circle_evaluator_modular_test", evaluator_path)
    evaluator_mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(evaluator_mod)

    valid_wrapper = SingleTaskEvolvingGym._build_circle_packing_evaluation_code(
        _circle_wrapper_gym(),
        "def run_packing():\n"
        "    return [[0.25, 0.25], [0.75, 0.75]], [0.1, 0.1], 0.2\n",
    )
    valid_program = tmp_path / "valid_program.py"
    valid_program.write_text(valid_wrapper)
    valid_run_dir = tmp_path / "valid_run"
    valid_run_dir.mkdir()
    valid_result = evaluator_mod.evaluate(str(valid_program), temp_dir=str(valid_run_dir))

    assert valid_result.metrics["combined_score"] == pytest.approx(0.2)
    assert valid_result.metrics["validity"] == pytest.approx(1.0)
    assert valid_result.metrics["correctness"] == pytest.approx(1.0)

    invalid_wrapper = SingleTaskEvolvingGym._build_circle_packing_evaluation_code(
        _circle_wrapper_gym(),
        "def run_packing():\n"
        "    return [[0.25, 0.25], [0.26, 0.25]], [0.1, 0.1], 0.2\n",
    )
    invalid_program = tmp_path / "invalid_program.py"
    invalid_program.write_text(invalid_wrapper)
    invalid_run_dir = tmp_path / "invalid_run"
    invalid_run_dir.mkdir()
    invalid_result = evaluator_mod.evaluate(str(invalid_program), temp_dir=str(invalid_run_dir))

    assert invalid_result.artifacts["error_type"] == "validation_failed"
    assert invalid_result.artifacts["error"] != "No solution found in program output"
    sys.modules.pop("verify", None)
    sys.modules.pop("evaluator_modular", None)


def test_circle_wrapper_error_marker_reaches_evaluator_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    _install_scientific_pipeline_adapter(monkeypatch)
    config_path = _write_circle_eval_config(tmp_path)
    monkeypatch.setenv("OPENEVOLVE_CONFIG_PATH", str(config_path))
    existing_pythonpath = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join([str(ROOT), str(OPENEVOLVE_ROOT), existing_pythonpath]).rstrip(os.pathsep),
    )

    for name in ("verify", "evaluator_modular"):
        sys.modules.pop(name, None)
    evaluator_path = ROOT / "openevolve_adapted" / "examples" / "circle_packing" / "evaluators" / "evaluator_modular.py"
    spec = importlib.util.spec_from_file_location("circle_evaluator_modular_error_marker_test", evaluator_path)
    evaluator_mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(evaluator_mod)

    wrapper = SingleTaskEvolvingGym._build_circle_packing_evaluation_code(
        _circle_wrapper_gym(),
        "x = 1\n",
    )
    program = tmp_path / "missing_entrypoint_program.py"
    program.write_text(wrapper)
    run_dir = tmp_path / "missing_entrypoint_run"
    run_dir.mkdir()
    result = evaluator_mod.evaluate(str(program), temp_dir=str(run_dir))

    assert result.artifacts["error_type"] == "execution_failed"
    assert "[CIRCLE_WRAPPER_ERROR] kind=missing_run_packing" in result.artifacts["error"]
    sys.modules.pop("verify", None)
    sys.modules.pop("evaluator_modular", None)


def test_circle_wrapper_routing_is_limited_to_active_tt_discover_circle_profiles():
    assert SingleTaskEvolvingGym._circle_builder_mode(_circle_wrapper_gym("circle_packing_n26"))
    assert SingleTaskEvolvingGym._circle_builder_mode(_circle_wrapper_gym("circle_packing_n32"))

    modular = _circle_wrapper_gym("circle_packing_modular_n26")
    assert not SingleTaskEvolvingGym._circle_builder_mode(modular)

    classic = _circle_wrapper_gym("circle_packing_n26")
    classic.evolving_gym_mode = "classic"
    assert not SingleTaskEvolvingGym._circle_builder_mode(classic)

    wrong_builder = _circle_wrapper_gym("circle_packing_n26")
    wrong_builder.config.prompt.builder_ref = "archive.circle_packing.prompt_builder:build_circle_packing_prompt"
    assert not SingleTaskEvolvingGym._circle_builder_mode(wrong_builder)


def _erdos_wrapper_gym():
    gym = object.__new__(SingleTaskEvolvingGym)
    gym.evolving_gym_mode = "tt_discover"
    gym.config = SimpleNamespace(
        prompt=SimpleNamespace(
            builder_ref="openevolve_adapted.examples.erdos_min_overlap.prompt_builder:build_erdos_prompt"
        ),
        template_variables={"PROBLEM_TYPE": "erdos_min_overlap"},
    )
    gym._tt_sampler = None
    return gym


def _write_erdos_eval_config(tmp_path: Path) -> Path:
    config_path = tmp_path / "erdos_eval.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "variables": {
                    "PROBLEM_TYPE": "erdos_min_overlap",
                    "MAX_RUNTIME": 10,
                    "core_parameters": {"target_value": 0.3808},
                }
            }
        )
    )
    return config_path


def _erdos_upstream_initial_gym(tmp_path: Path, *, batch_size: int = 3):
    gym = object.__new__(SingleTaskEvolvingGym)
    gym.evolving_gym_mode = "tt_discover"
    gym.config = SimpleNamespace(
        language="python",
        prompt=SimpleNamespace(
            builder_ref="openevolve_adapted.examples.erdos_min_overlap.prompt_builder:build_erdos_prompt"
        ),
        template_variables={
            "PROBLEM_TYPE": "erdos_min_overlap",
            "tt_discover_initial_state": "upstream_erdos",
        },
    )
    gym.tt_batch_size = batch_size
    gym.database = ProgramDatabase(Config().database)
    gym._tt_sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(tmp_path / "erdos_sampler.json"),
            batch_size=batch_size,
            initial_state_code_source="tt_discover_erdos_initial",
        )
    )
    gym._initial_program_id = "placeholder-initial-id"
    return gym


def test_erdos_upstream_initial_mode_requires_explicit_gate():
    gym = _erdos_wrapper_gym()
    gym.config.template_variables["tt_discover_initial_state"] = "upstream_erdos"
    assert SingleTaskEvolvingGym._erdos_upstream_initial_mode(gym)

    no_gate = _erdos_wrapper_gym()
    assert not SingleTaskEvolvingGym._erdos_upstream_initial_mode(no_gate)

    classic = _erdos_wrapper_gym()
    classic.evolving_gym_mode = "classic"
    classic.config.template_variables["tt_discover_initial_state"] = "upstream_erdos"
    assert not SingleTaskEvolvingGym._erdos_upstream_initial_mode(classic)


def test_erdos_upstream_initial_creates_independent_json_safe_roots(tmp_path: Path):
    gym = _erdos_upstream_initial_gym(tmp_path, batch_size=4)

    SingleTaskEvolvingGym._initialize_erdos_upstream_initial(gym)

    states = gym._tt_sampler.iter_states()
    assert len(states) == 4
    assert len(gym.database.programs) == 4
    assert len({state.program_id for state in states}) == 4
    assert gym._initial_program_id == states[0].program_id

    for expected_index, state in enumerate(states):
        program = gym.database.programs[state.program_id]
        assert state.timestep == -1
        assert state.code == ""
        assert state.parent_values == []
        assert state.metadata["source"] == "tt_discover_erdos_initial"
        assert state.metadata["tt_discover_erdos_initial"] is True
        assert state.metadata["tt_discover_initial_unverified"] is True
        assert state.metadata["problem_type"] == "erdos_min_overlap"
        assert state.metadata["initial_index"] == expected_index
        assert isinstance(state.metadata["initial_index"], int)
        assert isinstance(state.metadata["n_points"], int)
        assert 40 <= state.metadata["n_points"] <= 99
        assert isinstance(state.raw_score, float)
        assert isinstance(state.value, float)
        assert state.value == pytest.approx(-state.raw_score)

        construction = state.construction
        assert isinstance(construction, list)
        assert len(construction) == state.metadata["n_points"]
        assert all(isinstance(x, float) for x in construction)
        arr = np.asarray(construction, dtype=float)
        assert float(np.mean(arr)) == pytest.approx(0.5)
        expected_c5 = float(np.max(np.correlate(arr, 1.0 - arr, mode="full") * (2.0 / len(arr))))
        assert state.raw_score == pytest.approx(expected_c5)
        assert program.metrics["raw_score"] == pytest.approx(expected_c5)
        assert "combined_score" not in program.metrics
        assert program.metadata["tt_bootstrap"] is True
        assert program.metrics["reward"] == pytest.approx(1.0 / (1e-8 + expected_c5))
        assert program.metrics["validity"] == pytest.approx(0.0)
        assert program.metrics["correctness"] == pytest.approx(0.0)

    json.dumps([state.to_dict() for state in states], allow_nan=False)


def test_erdos_config_drives_upstream_initial_initialize_without_seed_evaluation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cpu_backend_construction_without_execution,
):
    async def _forbidden_initial_eval(self):
        raise AssertionError("Erdos upstream initial path must not evaluate the local initial program")

    erdos_eval_dir = ROOT / "openevolve_adapted" / "examples" / "erdos_min_overlap" / "evaluators"
    monkeypatch.syspath_prepend(str(erdos_eval_dir))
    monkeypatch.delitem(sys.modules, "verify", raising=False)
    monkeypatch.setattr(SingleTaskEvolvingGym, "_evaluate_initial_program_async", _forbidden_initial_eval)

    config = Config.from_yaml(PROFILE_CONFIGS["erdos"])
    gym = SingleTaskEvolvingGym(
        initial_program_path=str(
            ROOT / "openevolve_adapted" / "examples" / "erdos_min_overlap" / "initial_programs" / "initial_program.py"
        ),
        evaluation_file=str(
            ROOT / "openevolve_adapted" / "examples" / "erdos_min_overlap" / "evaluators" / "evaluator_modular.py"
        ),
        config=config,
        max_concurrent_evaluations=1,
        log_prompts=False,
        evolving_gym_mode="tt_discover",
        reward_process_type="task_reward",
        tt_state_sampler_path=str(tmp_path / "erdos_sampler.json"),
    )

    assert gym._erdos_upstream_initial_mode() is True
    assert gym._tt_initial_state_code_source() == "tt_discover_erdos_initial"
    asyncio.run(gym.initialize())

    assert len(gym.database.programs) == 1
    program = next(iter(gym.database.programs.values()))
    state = gym._tt_sampler.iter_states()[0]
    assert state.program_id == program.id
    assert state.timestep == -1
    assert state.code == ""
    assert state.parent_values == []
    assert state.value == pytest.approx(-state.raw_score)
    assert state.metadata["source"] == "tt_discover_erdos_initial"
    assert state.metadata["tt_discover_initial_unverified"] is True
    assert state.metadata["problem_type"] == "erdos_min_overlap"
    assert program.metadata["tt_discover_erdos_initial"] is True
    assert program.metrics["raw_score"] == pytest.approx(state.raw_score)
    assert "combined_score" not in program.metrics
    assert program.metadata["tt_bootstrap"] is True
    assert gym.database.get_best_program() is None


def test_active_tt_discover_initial_failure_is_fail_fast_and_retryable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cpu_backend_construction_without_execution,
):
    monkeypatch.setenv("EVAL_CPUS_PER_TASK", "2")
    config = Config.from_yaml(PROFILE_CONFIGS["ac1"])
    gym = SingleTaskEvolvingGym(
        initial_program_path=str(
            ROOT / "openevolve_adapted" / "examples" / "ac_inequalities" / "initial_programs" / "initial_program_ac1.py"
        ),
        evaluation_file=str(
            ROOT / "openevolve_adapted" / "examples" / "ac_inequalities" / "evaluators" / "evaluator_modular.py"
        ),
        config=config,
        max_concurrent_evaluations=1,
        log_prompts=False,
        evolving_gym_mode="tt_discover",
        reward_process_type="task_reward",
        tt_optimize_mode="minimize",
        tt_state_sampler_path=str(tmp_path / "ac_sampler.json"),
    )

    async def failed_initial_eval():
        return {"correctness": 0.0, "reward": 0.0, "raw_score": None}

    async def valid_initial_eval():
        return {"correctness": 1.0, "reward": 2.0, "raw_score": 0.5}

    gym._evaluate_initial_program_async = failed_initial_eval
    with pytest.raises(RuntimeError, match="initial program evaluation failed"):
        asyncio.run(gym.initialize())
    assert gym.database.programs == {}
    assert gym._tt_sampler.is_empty()

    gym._evaluate_initial_program_async = valid_initial_eval
    asyncio.run(gym.initialize())
    assert len(gym.database.programs) == 1
    assert not gym._tt_sampler.is_empty()
    gym.shutdown()


@pytest.mark.parametrize(
    ("profile", "bad_mode", "message"),
    [
        ("ac1", "maximize", "AC1 TTT-discover runs must use --tt-optimize-mode minimize"),
        ("ac2", "minimize", "AC2 TTT-discover runs must use --tt-optimize-mode maximize"),
    ],
)
def test_ac_tt_discover_optimize_mode_guard(
    profile: str,
    bad_mode: str,
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cpu_backend_construction_without_execution,
):
    monkeypatch.setenv("EVAL_CPUS_PER_TASK", "2")
    config = Config.from_yaml(PROFILE_CONFIGS[profile])

    with pytest.raises(ValueError, match=message):
        SingleTaskEvolvingGym(
            initial_program_path=str(
                ROOT / "openevolve_adapted" / "examples" / "ac_inequalities" / "initial_programs" / f"initial_program_{profile}.py"
            ),
            evaluation_file=str(
                ROOT / "openevolve_adapted" / "examples" / "ac_inequalities" / "evaluators" / "evaluator_modular.py"
            ),
            config=config,
            max_concurrent_evaluations=1,
            log_prompts=False,
            evolving_gym_mode="tt_discover",
            reward_process_type="task_reward",
            tt_optimize_mode=bad_mode,
            tt_state_sampler_path=str(tmp_path / f"{profile}_sampler.json"),
        )

    gym = SingleTaskEvolvingGym(
        initial_program_path=str(
            ROOT / "openevolve_adapted" / "examples" / "ac_inequalities" / "initial_programs" / f"initial_program_{profile}.py"
        ),
        evaluation_file=str(
            ROOT / "openevolve_adapted" / "examples" / "ac_inequalities" / "evaluators" / "evaluator_modular.py"
        ),
        config=config,
        max_concurrent_evaluations=1,
        log_prompts=False,
        evolving_gym_mode="tt_discover",
        reward_process_type="task_reward",
        tt_optimize_mode=("minimize" if profile == "ac1" else "maximize"),
        tt_state_sampler_path=str(tmp_path / f"{profile}_ok_sampler.json"),
    )
    gym.shutdown()


def test_erdos_wrapper_calls_run_and_writes_json_safe_current_solution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    config_path = _write_erdos_eval_config(tmp_path)
    monkeypatch.setenv("OPENEVOLVE_CONFIG_PATH", str(config_path))
    monkeypatch.chdir(tmp_path)

    child_code = """
import numpy as np
import sys
import program

if __name__ == "__main__":
    raise RuntimeError("main guard must not run")

def run(seed=42, budget_s=1000, **kwargs):
    assert __name__ == "program"
    assert sys.modules["program"] is program
    assert "np" in globals()
    assert initial_h_values.shape == (4,)
    dx = 2.0 / len(initial_h_values)
    c5 = float(np.max(np.correlate(initial_h_values, 1 - initial_h_values, mode="full") * dx))
    reported_c5 = c5 + 5e-5
    try:
        evaluate_erdos_solution(initial_h_values, len(initial_h_values))
    except TypeError:
        pass
    else:
        raise AssertionError("2-argument evaluate_erdos_solution must fail")
    assert evaluate_erdos_solution(initial_h_values, reported_c5, len(initial_h_values)) == c5
    return np.asarray(initial_h_values), np.float64(reported_c5), np.int64(len(initial_h_values))
"""
    wrapper = SingleTaskEvolvingGym._build_erdos_evaluation_code(
        _erdos_wrapper_gym(),
        child_code,
        {"construction": [0.5, 0.5, 0.5, 0.5]},
    )

    had_program = "program" in sys.modules
    previous_program = sys.modules.get("program")
    old_program = types.ModuleType("program")
    sys.modules["program"] = old_program
    try:
        exec(wrapper, {})
        assert sys.modules["program"] is old_program
    finally:
        if had_program:
            sys.modules["program"] = previous_program
        else:
            sys.modules.pop("program", None)

    search_info_path = tmp_path / "erdos_min_overlap_search_data" / "search_info.json"
    with search_info_path.open() as f:
        search_info = json.load(f)
    data = search_info["current_solution"]["data"]
    assert data[0] == [0.5, 0.5, 0.5, 0.5]
    assert isinstance(data[1], float)
    assert data[1] == pytest.approx(0.50005)
    assert isinstance(data[2], int)
    assert data[2] == 4


@pytest.mark.parametrize(
    ("child_code", "message"),
    [
        ("x = 1\n", "missing required entrypoint"),
        ("def run():\n    return None\n", "returned None"),
        ("def run():\n    return 'bad'\n", "returned a string"),
        ("def run():\n    return ([0.5], 0.1)\n", "exactly"),
        ("def run():\n    return (object(), 0.1, 1)\n", "could not serialize"),
    ],
)
def test_erdos_wrapper_fails_fast_on_entrypoint_contract_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    child_code: str,
    message: str,
):
    config_path = _write_erdos_eval_config(tmp_path)
    monkeypatch.setenv("OPENEVOLVE_CONFIG_PATH", str(config_path))
    monkeypatch.chdir(tmp_path)
    wrapper = SingleTaskEvolvingGym._build_erdos_evaluation_code(
        _erdos_wrapper_gym(),
        child_code,
        {"construction": [0.5, 0.5, 0.5, 0.5]},
    )

    previous_program = sys.modules.pop("program", None)
    try:
        with pytest.raises(RuntimeError, match=message):
            exec(wrapper, {})
        assert "program" not in sys.modules
    finally:
        if previous_program is not None:
            sys.modules["program"] = previous_program


def test_erdos_wrapper_allows_verifier_to_score_valid_child(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from openevolve.modular_utils.evaluation_controller import (
        ObjectiveBasedProblemEvaluator,
        create_evaluation_controller,
    )
    from openevolve_adapted.examples.erdos_min_overlap.evaluators import verify

    config_path = _write_erdos_eval_config(tmp_path)
    monkeypatch.setenv("OPENEVOLVE_CONFIG_PATH", str(config_path))
    monkeypatch.chdir(tmp_path)

    evaluator = ObjectiveBasedProblemEvaluator(
        validate_func=verify.validate_solution,
        compute_objective_func=verify.compute_objective_value,
        maximize=False,
        reward_func=verify.upstream_reward,
    )
    _install_scientific_pipeline_adapter(monkeypatch)
    controller = create_evaluation_controller(
        evaluator,
        {
            "time_limit": 5,
            "evaluator_timeout": 10,
            "problem_type": "erdos_min_overlap",
            "target_value": 0.3808,
            "variables": _load_yaml(config_path)["variables"],
            "execution_backend": {"type": "slurm_bwrap", "slurm_bwrap": {}},
        },
    )
    wrapper = SingleTaskEvolvingGym._build_erdos_evaluation_code(
        _erdos_wrapper_gym(),
        "def run(seed=42, budget_s=1000, **kwargs):\n"
        "    c5 = float(np.max(np.correlate(initial_h_values, 1 - initial_h_values, mode='full') * (2.0 / len(initial_h_values))))\n"
        "    return initial_h_values, c5, len(initial_h_values)\n",
        {"construction": [0.5, 0.5, 0.5, 0.5]},
    )
    program = tmp_path / "program.py"
    program.write_text(wrapper, encoding="utf-8")

    result = controller.evaluate(str(program), temp_dir=str(tmp_path))

    assert result.metrics["validity"] == pytest.approx(1.0)
    assert result.metrics["correctness"] == pytest.approx(1.0)
    assert result.metrics["objective_value"] > 0
    assert result.artifacts.get("error") != "No solution found in program output"


def test_erdos_wrapper_routing_and_setup_failure(monkeypatch):
    parent = Program(
        id="parent",
        code="def parent():\n    return 1\n",
        language="python",
        parent_id=None,
        generation=0,
        iteration_found=0,
        metrics={},
        metadata={},
    )
    gym = _minimal_response_scorer_gym(
        builder_ref="openevolve_adapted.examples.erdos_min_overlap.prompt_builder:build_erdos_prompt",
        problem_type="erdos_min_overlap",
    )

    assert SingleTaskEvolvingGym._erdos_builder_mode(gym)
    result = asyncio.run(
        gym.response_scorer(
            "```python\ndef run(seed=42, budget_s=1000, **kwargs):\n    return None\n```",
            parent,
            {"state_id": "s"},
        )
    )

    assert result.child_metrics["correctness"] == 0.0
    assert result.artifacts["error_type"] == "erdos_evaluation_wrapper_setup_failed"


def _minimal_response_scorer_gym(*, builder_ref: str | None = None, problem_type: str = ""):
    gym = object.__new__(SingleTaskEvolvingGym)
    gym.evolving_gym_mode = "tt_discover"
    gym.config = SimpleNamespace(
        language="python",
        diff_based_evolution=True,
        max_code_length=10000,
        evaluator=SimpleNamespace(timeout_s=1),
        prompt=SimpleNamespace(builder_ref=builder_ref),
        template_variables={"PROBLEM_TYPE": problem_type},
    )
    gym.score_transform_config = None
    gym.log_prompts = False
    gym.database = SimpleNamespace(programs={})
    gym._evaluation_semaphore = asyncio.Semaphore(1)
    gym._tt_sampler = None
    gym._tt_record_failure = lambda _tt_context, **_kwargs: None
    return gym


def test_response_scorer_tt_discover_error_paths_emit_correctness(monkeypatch):
    import openevolve.evolving_gym.single_task_gym as single_task_gym_module

    def assert_canonical_hard_failure(result):
        assert result.child_metrics["correctness"] == 0.0
        assert result.child_metrics["reward"] == 0.0
        assert result.child_metrics["raw_score"] is None

    parent = Program(
        id="parent",
        code="def parent():\n    return 1\n",
        language="python",
        parent_id=None,
        generation=0,
        iteration_found=0,
        metrics={},
        metadata={},
    )

    no_code_gym = _minimal_response_scorer_gym(
        builder_ref="openevolve_adapted.examples.circle_packing.prompt_builder:build_circle_packing_prompt",
        problem_type="circle_packing_n26",
    )
    no_code = asyncio.run(no_code_gym.response_scorer("no python block", parent, {"state_id": "s"}))
    assert_canonical_hard_failure(no_code)

    no_diff_gym = _minimal_response_scorer_gym(problem_type="first_autocorrelation_inequality")
    no_diff = asyncio.run(no_diff_gym.response_scorer("plain text", parent, {"state_id": "s"}))
    assert_canonical_hard_failure(no_diff)

    monkeypatch.setattr(single_task_gym_module, "extract_diffs", lambda _response: ["diff"])
    monkeypatch.setattr(single_task_gym_module, "apply_diff", lambda code, _response: code)
    monkeypatch.setattr(single_task_gym_module, "format_diff_summary", lambda _blocks: "no change")
    no_change_gym = _minimal_response_scorer_gym(problem_type="first_autocorrelation_inequality")
    no_change = asyncio.run(no_change_gym.response_scorer("diff", parent, {"state_id": "s"}))
    assert_canonical_hard_failure(no_change)

    ac_gym = _minimal_response_scorer_gym(
        builder_ref="openevolve_adapted.examples.ac_inequalities.prompt_builder:build_ac1_prompt",
        problem_type="first_autocorrelation_inequality",
    )
    ac_gym._build_ac_evaluation_code = lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("bad wrapper"))
    wrapper_setup = asyncio.run(
        ac_gym.response_scorer("```python\ndef propose_candidate():\n    return [1.0]\n```", parent, {"state_id": "s"})
    )
    assert_canonical_hard_failure(wrapper_setup)

    async def timeout_evaluate_program(_code, _child_id):
        await asyncio.sleep(1)
        return {"combined_score": 1.0}

    timeout_gym = _minimal_response_scorer_gym(
        builder_ref="openevolve_adapted.examples.circle_packing.prompt_builder:build_circle_packing_prompt",
        problem_type="circle_packing_n26",
    )
    timeout_gym.config.evaluator.timeout_s = 0.001
    timeout_gym.evaluator = SimpleNamespace(
        evaluate_program=timeout_evaluate_program,
        get_pending_artifacts=lambda _child_id: {},
    )
    timeout_result = asyncio.run(
        timeout_gym.response_scorer("```python\ndef run_packing():\n    return None\n```", parent, {"state_id": "s"})
    )
    assert_canonical_hard_failure(timeout_result)


def test_erdos_response_scorer_preserves_executable_program_and_fenced_state_code():
    parent = Program(
        id="parent",
        code="def parent():\n    return 1\n",
        language="python",
        parent_id=None,
        generation=0,
        iteration_found=0,
        metrics={},
        metadata={},
    )
    gym = _minimal_response_scorer_gym(
        builder_ref="openevolve_adapted.examples.erdos_min_overlap.prompt_builder:build_erdos_prompt",
        problem_type="erdos_min_overlap",
    )

    async def evaluate_program(_code, _child_id):
        return {"correctness": 1.0, "reward": 2.5, "raw_score": 0.4, "combined_score": -0.4}

    gym.evaluator = SimpleNamespace(
        evaluate_program=evaluate_program,
        get_pending_artifacts=lambda _child_id: {"current_solution": {"data": ([0.5, 0.5], 0.4, 2)}},
    )
    gym._tt_update_from_result = lambda *_args, **_kwargs: "skipped_test"

    result = asyncio.run(
        gym.response_scorer(
            "analysis\n```python\ndef run(seed=42, budget_s=1000, **kwargs):\n    return [0.5, 0.5], 0.4, 2\n```",
            parent,
            {"state_id": "s", "parent_value": -0.5, "construction": [0.5, 0.5]},
        )
    )

    assert result.child_program.code.startswith("def run(")
    assert "```" not in result.child_program.code
    assert result.child_program.metadata["tt_state_code"].startswith("```python\n")
    assert result.child_program.metadata["tt_state_code"].endswith("\n```")


def test_circle_response_scorer_preserves_executable_program_and_fenced_state_code():
    parent = Program(
        id="parent",
        code="def parent():\n    return 1\n",
        language="python",
        parent_id=None,
        generation=0,
        iteration_found=0,
        metrics={},
        metadata={},
    )
    gym = _minimal_response_scorer_gym(
        builder_ref="openevolve_adapted.examples.circle_packing.prompt_builder:build_circle_packing_prompt",
        problem_type="circle_packing_n26",
    )

    async def evaluate_program(_code, _child_id):
        return {"correctness": 1.0, "reward": 0.5, "raw_score": 0.5, "combined_score": 0.5}

    gym.evaluator = SimpleNamespace(
        evaluate_program=evaluate_program,
        get_pending_artifacts=lambda _child_id: {
            "current_solution": {"data": [[[0.5, 0.5]], [0.1]]},
            "program_output": "plain output without fences",
        },
    )
    gym._tt_update_from_result = lambda *_args, **_kwargs: "skipped_test"

    result = asyncio.run(
        gym.response_scorer(
            "analysis\n```python\ndef run_packing():\n    return [[0.5, 0.5]], [0.1], 0.1\n```",
            parent,
            {"state_id": "s", "parent_value": 0.4, "construction": []},
        )
    )

    assert result.child_program.code.startswith("def run_packing(")
    assert "```" not in result.child_program.code
    assert result.child_program.metadata["tt_state_code"].startswith("```python\n")
    assert result.child_program.metadata["tt_state_code"].endswith("\n```")


def test_denoising_response_scorer_preserves_executable_program_and_fenced_state_code():
    parent = Program(
        id="parent",
        code="def magic_denoise(X, **kwargs):\n    return X\n",
        language="python",
        parent_id=None,
        generation=0,
        iteration_found=0,
        metrics={},
        metadata={},
    )
    gym = _minimal_response_scorer_gym(
        builder_ref="openevolve_adapted.examples.denoising.prompt_builder:build_denoising_prompt",
        problem_type="denoising_pancreas",
    )

    evaluation_programs = []

    async def evaluate_program(_code, _child_id):
        evaluation_programs.append(_code)
        return {"correctness": 1.0, "reward": 5.0, "raw_score": 0.2, "combined_score": -0.2}

    gym.evaluator = SimpleNamespace(
        evaluate_program=evaluate_program,
        get_pending_artifacts=lambda _child_id: {
            "current_solution": {"data": [0.2, 0.04]},
            "program_output": "plain output without fences",
        },
    )
    gym._tt_update_from_result = lambda *_args, **_kwargs: "skipped_test"

    result = asyncio.run(
        gym.response_scorer(
            "analysis\n```python\ndef magic_denoise(X, **kwargs):\n    return X + 1\n```",
            parent,
            {"state_id": "s", "parent_value": -0.25, "construction": []},
        )
    )

    assert result.child_program.code == "def magic_denoise(X, **kwargs):\n    return X + 1"
    assert "```" not in result.child_program.code
    assert result.child_program.metadata["tt_state_code"] == (
        "```python\ndef magic_denoise(X, **kwargs):\n    return X + 1\n```"
    )
    assert len(evaluation_programs) == 1
    wrapper = evaluation_programs[0]
    assert result.child_program.code in _candidate_module_source(wrapper)
    assert '"DENOISING_TRAIN_PATH"' in wrapper
    assert '"denoised.npy"' in wrapper
    assert '"post_train.npy"' in wrapper
    assert '"post_train_layout.json"' in wrapper
    assert "search_info.json" not in wrapper
    assert "def run_denoising_eval" not in wrapper


def test_erdos_prompt_with_fenced_state_code_contains_one_code_block():
    from openevolve_adapted.examples.erdos_min_overlap.prompt_builder import build_erdos_prompt

    state = TTState(
        code="```python\ndef run(seed=42, budget_s=1000, **kwargs):\n    return initial_h_values, 0.4, len(initial_h_values)\n```",
        construction=[0.5, 0.5],
        value=-0.4,
        raw_score=0.4,
        parent_values=[-0.5],
        observation="plain output without fences",
    )
    ctx = PromptBuilderContext(
        task="erdos",
        problem_type="erdos_min_overlap",
        core_parameters={"target_value": 0.3808},
        language="python",
        tt_state=state,
        tt_target_metric=0.3808,
        tt_optimize_mode="minimize",
        current_program="",
        program_metrics={},
        template_variables={},
    )

    prompt = build_erdos_prompt(ctx)
    assert prompt.count("```python") == 1
    assert prompt.count("```") == 2


def test_denoising_prompt_with_fenced_state_code_does_not_nest_fences():
    from openevolve_adapted.examples.denoising.prompt_builder import build_denoising_prompt

    fenced_code = (
        "```python\n"
        "def magic_denoise(X, **kwargs):\n"
        "    import numpy as np\n"
        "    return np.sqrt(X)\n"
        "```"
    )
    state = TTState(
        code=fenced_code,
        construction=[],
        value=-0.2,
        raw_score=0.2,
        parent_values=[-0.25],
        observation="plain output without fences",
        metadata={"mse": 0.2, "poisson": 0.04},
    )
    ctx = PromptBuilderContext(
        task="denoising",
        problem_type="denoising_pancreas",
        core_parameters={"target_value": 0.2316},
        language="python",
        tt_state=state,
        tt_target_metric=0.2316,
        tt_optimize_mode="minimize",
        current_program="",
        program_metrics={},
        template_variables={},
    )

    prompt = build_denoising_prompt(ctx)
    assert "```python\n```python" not in prompt
    assert prompt.count("return np.sqrt(X)") == 1
    assert (
        "Here is the current implementation:\n"
        "```python\n"
        "def magic_denoise(X, **kwargs):\n"
        "    import numpy as np\n"
        "    return np.sqrt(X)\n"
        "```"
    ) in prompt


def test_circle_prompt_with_fenced_state_code_contains_validator_and_last_code_blocks():
    from openevolve_adapted.examples.circle_packing.prompt_builder import build_circle_packing_prompt

    state = TTState(
        code="```python\ndef run_packing():\n    return [[0.5, 0.5]], [0.1], 0.1\n```",
        construction=[],
        value=0.5,
        raw_score=0.5,
        parent_values=[0.4],
        observation="plain output without fences",
    )
    ctx = PromptBuilderContext(
        task="circle_packing",
        problem_type="circle_packing_n26",
        core_parameters={"n_circles": 26, "target_value": 2.636},
        language="python",
        tt_state=state,
        tt_target_metric=2.636,
        tt_optimize_mode="maximize",
        current_program="",
        program_metrics={},
        template_variables={},
    )

    prompt = build_circle_packing_prompt(ctx)
    assert "unit square [0,1]×[0,1]" in prompt
    assert len(re.findall(r"^```python$", prompt, flags=re.MULTILINE)) == 2
    assert len(re.findall(r"^```$", prompt, flags=re.MULTILINE)) == 2


@pytest.mark.parametrize(
    "code",
    [
        "",
        "def run():\n    return None\n",
        "```python\ndef run():\n    return None\n```",
        "  ```python\ndef run():\n    return None\n```  ",
        "```python\ndef run():\n    return None\n```\nextra",
    ],
)
def test_fenced_code_block_helpers_stay_in_sync(code: str):
    assert _gym_is_fenced_code_block(code) is _state_is_fenced_code_block(code)


def test_legacy_tt_context_does_not_nest_already_fenced_state_code():
    gym = object.__new__(SingleTaskEvolvingGym)
    gym.tt_optimize_mode = "minimize"
    gym.tt_target_metric = None
    state = TTState(
        code="```python\ndef run():\n    return None\n```",
        raw_score=0.4,
        observation="plain output without fences",
    )

    context = SingleTaskEvolvingGym._render_tt_prompt_context(gym, state)

    assert context.count("```python") == 1
    assert context.count("```") == 2


def test_active_tt_metrics_normalization_preserves_success_and_diagnostics():
    gym = _minimal_response_scorer_gym(
        builder_ref="openevolve_adapted.examples.gpu_mode.prompt_builder:build_trimul_prompt",
        problem_type="trimul",
    )

    failure = SingleTaskEvolvingGym._finalize_tt_child_metrics(
        gym,
        {
            "correctness": 0.0,
            "reward": 123.0,
            "raw_score": 456.0,
            "combined_score": -1e15,
            "program_exit_code": 1,
        },
    )
    assert failure["correctness"] == 0.0
    assert failure["reward"] == 0.0
    assert failure["raw_score"] is None
    assert "combined_score" not in failure
    assert failure["program_exit_code"] == 1

    success = SingleTaskEvolvingGym._finalize_tt_child_metrics(
        gym,
        {"correctness": 1.0, "reward": 0.5, "raw_score": 2000.0, "combined_score": -2000.0},
    )
    assert success["correctness"] == 1.0
    assert success["reward"] == pytest.approx(0.5)
    assert success["raw_score"] == pytest.approx(2000.0)
    assert "combined_score" not in success

    missing_raw = SingleTaskEvolvingGym._finalize_tt_child_metrics(
        gym,
        {"correctness": 1.0, "reward": 0.5, "combined_score": -1e15},
    )
    assert missing_raw["correctness"] == 0.0
    assert missing_raw["reward"] == 0.0
    assert missing_raw["raw_score"] is None


def test_ahc_scored_non_parent_requires_explicit_execution_marker():
    gym = _minimal_response_scorer_gym(
        builder_ref="openevolve_adapted.examples.ahc.prompt_builder:build_ahc039_prompt",
        problem_type="ahc039",
    )

    scored = SingleTaskEvolvingGym._finalize_tt_child_metrics(
        gym,
        {
            "correctness": 0.0,
            "reward": 0.0,
            "raw_score": 0.0,
            "combined_score": 0.0,
            "ahc_ale_bench_executed": True,
            "accepted_fraction": 0.0,
        },
    )
    assert scored["reward"] == pytest.approx(0.0)
    assert scored["raw_score"] is None
    assert scored["ahc_executed_raw_score"] == pytest.approx(0.0)
    assert scored["ahc_ale_bench_executed"] is True

    hard_error = SingleTaskEvolvingGym._finalize_tt_child_metrics(
        gym,
        {"correctness": 0.0, "reward": 2.5, "raw_score": 4000.0, "combined_score": 4000.0},
    )
    assert hard_error["reward"] == 0.0
    assert hard_error["raw_score"] is None


def test_tt_update_from_result_chains_parent_values(tmp_path: Path):
    gym = object.__new__(SingleTaskEvolvingGym)
    gym._tt_sampler = TTStateSampler(TTSamplerConfig(file_path=str(tmp_path / "sampler.json")))
    gym.database = SimpleNamespace(programs={1: None, 2: None, 3: None})
    gym.tt_optimize_mode = "maximize"
    gym._extract_raw_score = lambda metrics: float(metrics["raw_score"])
    gym._tt_value = lambda raw_score: raw_score
    gym._extract_tt_construction = lambda artifacts: artifacts["current_solution"]["data"]
    parent = TTState(program_id="parent-program", timestep=0, value=2.5, parent_values=[2.0, 1.5])
    gym._tt_sampler.add_initial_state(parent, save=False)

    child_program = SimpleNamespace(id="child-program", code="def child():\n    return 1\n")
    gym._tt_update_from_result(
        {"state_id": parent.id},
        child_program,
        {"raw_score": 2.8, "validity": 1.0},
        {"program_output": "ok", "current_solution": {"data": [1, 2, 3]}},
    )

    child = next(state for state in gym._tt_sampler._states if state.program_id == "child-program")
    assert child.parent_values == [2.5, 2.0, 1.5]
    assert child.construction == [1, 2, 3]


def test_tt_discover_failure_metrics_include_parent_snapshot_initial_raw_score():
    gym = _minimal_response_scorer_gym(
        builder_ref="openevolve_adapted.examples.erdos_min_overlap.prompt_builder:build_erdos_prompt",
        problem_type="erdos_min_overlap",
    )
    parent = Program(
        id="parent",
        code="",
        language="python",
        parent_id=None,
        generation=0,
        iteration_found=0,
        metrics={},
        metadata={},
    )

    result = gym._make_tt_failure_result(
        parent,
        {"state_id": "dropped-parent", "parent_value": -0.42},
        combined_score=-1.0,
        error_message="bad child",
        error_type="test_failure",
    )

    assert result.child_metrics["raw_score"] is None
    assert result.child_metrics["initial_raw_score"] == pytest.approx(-0.42)


def test_tt_discover_success_metrics_include_parent_snapshot_when_parent_dropped(tmp_path: Path):
    gym = _minimal_response_scorer_gym(
        builder_ref="openevolve_adapted.examples.erdos_min_overlap.prompt_builder:build_erdos_prompt",
        problem_type="erdos_min_overlap",
    )
    gym._tt_sampler = TTStateSampler(TTSamplerConfig(file_path=str(tmp_path / "sampler.json")))
    gym.database = SimpleNamespace(programs={1: None, 2: None})
    gym.tt_optimize_mode = "minimize"
    gym._tt_value = lambda raw_score: -raw_score

    child_program = SimpleNamespace(id="erdos-child", code="def run():\n    return [], 0.39, 0\n", metadata={})
    metrics = {"raw_score": 0.39, "correctness": 1.0, "reward": 2.0}
    status = gym._tt_update_from_result(
        {"state_id": "dropped-parent", "parent_value": -0.5, "parent_timestep": 2},
        child_program,
        metrics,
        {"current_solution": {"data": ([0.5, 0.5], 0.39, 2)}},
    )

    assert status == "update_attempted:added"
    assert metrics["initial_raw_score"] == pytest.approx(-0.5)


def test_tt_discover_evaluator_rejected_metrics_include_initial_raw_score(tmp_path: Path):
    gym = _minimal_response_scorer_gym(
        builder_ref="openevolve_adapted.examples.erdos_min_overlap.prompt_builder:build_erdos_prompt",
        problem_type="erdos_min_overlap",
    )
    gym._tt_sampler = TTStateSampler(TTSamplerConfig(file_path=str(tmp_path / "sampler.json")))
    gym.database = SimpleNamespace(programs={"parent-program": object()})
    parent = TTState(
        id="parent",
        program_id="parent-program",
        timestep=-1,
        value=-0.7,
        raw_score=0.7,
    )
    gym._tt_sampler.add_initial_state(parent, save=False)

    metrics = {"raw_score": None, "correctness": 0.0, "reward": 0.0}
    status = gym._tt_update_from_result(
        {"state_id": parent.id},
        SimpleNamespace(id="rejected-child", code="", metadata={}),
        metrics,
        {},
    )

    assert status == "rejected_recorded"
    assert metrics["initial_raw_score"] == pytest.approx(-0.7)


def test_tt_discover_rejected_metrics_allow_missing_parent_initial_raw_score(tmp_path: Path):
    gym = _minimal_response_scorer_gym(
        builder_ref="openevolve_adapted.examples.erdos_min_overlap.prompt_builder:build_erdos_prompt",
        problem_type="erdos_min_overlap",
    )
    gym._tt_sampler = TTStateSampler(TTSamplerConfig(file_path=str(tmp_path / "sampler.json")))
    gym.database = SimpleNamespace(programs={})

    metrics = {"raw_score": None, "correctness": 0.0, "reward": 0.0}
    status = gym._tt_update_from_result(
        {"state_id": "missing-parent"},
        SimpleNamespace(id="rejected-child", code="", metadata={}),
        metrics,
        {},
    )

    assert status == "rejected_recorded"
    assert metrics["initial_raw_score"] is None


def test_tt_update_from_result_aligns_denoising_child_state(tmp_path: Path):
    gym = object.__new__(SingleTaskEvolvingGym)
    gym._tt_sampler = TTStateSampler(TTSamplerConfig(file_path=str(tmp_path / "sampler.json")))
    gym.database = SimpleNamespace(programs={1: None, 2: None})
    gym.tt_optimize_mode = "minimize"
    gym._extract_raw_score = lambda metrics: float(metrics["raw_score"])
    gym._tt_value = lambda raw_score: -raw_score
    gym._ac_builder_mode = lambda: None
    gym._denoising_builder_mode = lambda: True
    gym._current_problem_type = lambda: "denoising_pancreas"
    parent = TTState(id="parent", program_id="parent-program", timestep=-1, value=0.24)
    gym._tt_sampler.add_initial_state(parent, save=False)

    fenced_code = "```python\ndef magic_denoise(X, **kwargs):\n    return X\n```"
    child_program = SimpleNamespace(
        id="denoise-child",
        code="def magic_denoise(X, **kwargs):\n    return X\n",
        metadata={"tt_state_code": fenced_code},
    )
    gym._tt_update_from_result(
        {"state_id": parent.id},
        child_program,
        {"raw_score": 0.2, "correctness": 1.0},
        {"current_solution": {"data": (0.2, 0.04)}},
    )

    child = next(state for state in gym._tt_sampler.iter_states() if state.program_id == "denoise-child")
    assert child.timestep == 0
    assert child.code == fenced_code
    assert child.construction == []
    assert child.value == pytest.approx(-0.2)
    assert child.metadata["mse"] == pytest.approx(0.2)
    assert child.metadata["poisson"] == pytest.approx(0.04)


def test_tt_update_from_result_prefers_correctness_over_legacy_validity(tmp_path: Path):
    gym = object.__new__(SingleTaskEvolvingGym)
    gym._tt_sampler = TTStateSampler(TTSamplerConfig(file_path=str(tmp_path / "sampler.json")))
    gym.database = SimpleNamespace(programs={1: None, 2: None})
    gym.tt_optimize_mode = "maximize"
    gym._extract_raw_score = lambda metrics: float(metrics["raw_score"])
    gym._tt_value = lambda raw_score: raw_score
    gym._extract_tt_construction = lambda artifacts: artifacts["current_solution"]["data"]
    parent = TTState(program_id="parent-program", timestep=0, value=2.5)
    gym._tt_sampler.add_initial_state(parent, save=False)

    child_program = SimpleNamespace(id="child-program", code="def child():\n    return 1\n")
    gym._tt_update_from_result(
        {"state_id": parent.id},
        child_program,
        {"raw_score": 2.8, "correctness": 0.0, "validity": 1.0},
        {"current_solution": {"data": [1, 2, 3]}},
    )

    assert all(state.program_id != "child-program" for state in gym._tt_sampler._states)
    assert gym._tt_sampler._n[parent.id] == 1


def test_tt_update_from_result_keeps_validity_as_legacy_fallback(tmp_path: Path):
    gym = object.__new__(SingleTaskEvolvingGym)
    gym._tt_sampler = TTStateSampler(TTSamplerConfig(file_path=str(tmp_path / "sampler.json")))
    gym.database = SimpleNamespace(programs={1: None, 2: None})
    gym.tt_optimize_mode = "maximize"
    gym._extract_raw_score = lambda metrics: float(metrics["raw_score"])
    gym._tt_value = lambda raw_score: raw_score
    gym._extract_tt_construction = lambda artifacts: artifacts["current_solution"]["data"]
    parent = TTState(program_id="parent-program", timestep=0, value=2.5)
    gym._tt_sampler.add_initial_state(parent, save=False)

    child_program = SimpleNamespace(id="legacy-child", code="def child():\n    return 1\n")
    gym._tt_update_from_result(
        {"state_id": parent.id},
        child_program,
        {"raw_score": 2.8, "validity": 1.0},
        {"current_solution": {"data": [1, 2, 3]}},
    )

    child = next(state for state in gym._tt_sampler._states if state.program_id == "legacy-child")
    assert child.value == pytest.approx(2.8)
    assert child.construction == [1, 2, 3]


def test_tt_update_from_result_rejects_ac_child_without_construction(tmp_path: Path):
    gym = object.__new__(SingleTaskEvolvingGym)
    gym._tt_sampler = TTStateSampler(TTSamplerConfig(file_path=str(tmp_path / "sampler.json")))
    gym.database = SimpleNamespace(programs={1: None, 2: None})
    gym.tt_optimize_mode = "maximize"
    gym._extract_raw_score = lambda metrics: float(metrics["raw_score"])
    gym._tt_value = lambda raw_score: raw_score
    gym._extract_tt_construction = lambda _artifacts: None
    gym._ac_builder_mode = lambda: "ac1"
    gym._denoising_builder_mode = lambda: False
    gym._current_problem_type = lambda: "first_autocorrelation_inequality"
    parent = TTState(id="parent", program_id="parent-program", timestep=0, value=2.5)
    gym._tt_sampler.add_initial_state(parent, save=False)

    child_program = SimpleNamespace(id="bad-child", code="def propose_candidate():\n    return None\n")
    gym._tt_update_from_result(
        {"state_id": parent.id},
        child_program,
        {"raw_score": -0.2, "correctness": 1.0},
        {},
    )

    assert all(state.program_id != "bad-child" for state in gym._tt_sampler.iter_states())
    assert gym._tt_sampler.get_visit_count(parent.id) == 1


def test_tt_update_from_result_rejects_denoising_child_without_construction(tmp_path: Path):
    gym = object.__new__(SingleTaskEvolvingGym)
    gym._tt_sampler = TTStateSampler(TTSamplerConfig(file_path=str(tmp_path / "sampler.json")))
    gym.database = SimpleNamespace(programs={1: None, 2: None})
    gym.tt_optimize_mode = "minimize"
    gym._extract_raw_score = lambda metrics: float(metrics["raw_score"])
    gym._tt_value = lambda raw_score: -raw_score
    gym._ac_builder_mode = lambda: None
    gym._denoising_builder_mode = lambda: True
    gym._current_problem_type = lambda: "denoising_pancreas"
    parent = TTState(id="parent", program_id="parent-program", timestep=-1, value=0.24)
    gym._tt_sampler.add_initial_state(parent, save=False)

    child_program = SimpleNamespace(id="bad-denoise-child", code="def magic_denoise(X, **kwargs):\n    return X\n")
    gym._tt_update_from_result(
        {"state_id": parent.id},
        child_program,
        {"raw_score": 0.2, "correctness": 1.0},
        {"current_solution": {"data": [0.2]}},
    )

    assert all(state.program_id != "bad-denoise-child" for state in gym._tt_sampler.iter_states())
    assert gym._tt_sampler.get_visit_count(parent.id) == 1


def test_ac_construction_nonempty_check_rejects_strings_and_scalars():
    gym = object.__new__(SingleTaskEvolvingGym)
    assert not SingleTaskEvolvingGym._has_nonempty_construction(gym, "abc")
    assert not SingleTaskEvolvingGym._has_nonempty_construction(gym, b"abc")
    assert not SingleTaskEvolvingGym._has_nonempty_construction(gym, np.float64(1.0))
    assert SingleTaskEvolvingGym._has_nonempty_construction(gym, np.array([1.0]))


def test_tt_update_from_result_accepts_numpy_ac_construction(tmp_path: Path):
    gym = object.__new__(SingleTaskEvolvingGym)
    gym._tt_sampler = TTStateSampler(TTSamplerConfig(file_path=str(tmp_path / "sampler.json")))
    gym.database = SimpleNamespace(programs={1: None, 2: None})
    gym.tt_optimize_mode = "maximize"
    gym._extract_raw_score = lambda metrics: float(metrics["raw_score"])
    gym._tt_value = lambda raw_score: raw_score
    gym._extract_tt_construction = lambda _artifacts: np.ones(1000)
    gym._ac_builder_mode = lambda: "ac1"
    gym._denoising_builder_mode = lambda: False
    gym._current_problem_type = lambda: "first_autocorrelation_inequality"
    parent = TTState(id="parent", program_id="parent-program", timestep=0, value=2.5)
    gym._tt_sampler.add_initial_state(parent, save=False)

    child_program = SimpleNamespace(id="array-child", code="def propose_candidate():\n    return [1, 2, 3]\n")
    gym._tt_update_from_result(
        {"state_id": parent.id},
        child_program,
        {"raw_score": 1.23, "correctness": 1.0},
        {"current_solution": {"data": [1.0] * 1000}},
    )

    child = next(state for state in gym._tt_sampler.iter_states() if state.program_id == "array-child")
    assert child.construction == [1.0] * 1000


def test_active_tt_update_rejects_missing_raw_score_without_combined_fallback(tmp_path: Path):
    gym = object.__new__(SingleTaskEvolvingGym)
    gym.evolving_gym_mode = "tt_discover"
    gym.config = SimpleNamespace(
        prompt=SimpleNamespace(builder_ref="openevolve_adapted.examples.gpu_mode.prompt_builder:build_trimul_prompt"),
        template_variables={"PROBLEM_TYPE": "trimul"},
    )
    gym._tt_sampler = TTStateSampler(TTSamplerConfig(file_path=str(tmp_path / "gpu_sampler.json")))
    gym.database = SimpleNamespace(programs={"parent-program": object(), "child-program": object()})
    gym.tt_optimize_mode = "minimize"
    parent = TTState(id="parent", program_id="parent-program", timestep=-1, value=-1_000_000.0)
    gym._tt_sampler.add_initial_state(parent, save=False)

    child_program = SimpleNamespace(id="child-program", code="def child():\n    return None\n")
    status = SingleTaskEvolvingGym._tt_update_from_result(
        gym,
        {"state_id": parent.id},
        child_program,
        {"correctness": 1.0, "reward": 0.5, "combined_score": -1e15},
        {"current_solution": {"data": []}},
    )

    assert status == "rejected_recorded"
    assert all(state.program_id != "child-program" for state in gym._tt_sampler.iter_states())
    assert gym._tt_sampler.get_visit_count(parent.id) == 1


def test_ahc_scored_non_parent_keeps_reward_but_not_parent_state(tmp_path: Path):
    gym = object.__new__(SingleTaskEvolvingGym)
    gym.evolving_gym_mode = "tt_discover"
    gym.config = SimpleNamespace(
        prompt=SimpleNamespace(builder_ref="openevolve_adapted.examples.ahc.prompt_builder:build_ahc039_prompt"),
        template_variables={"PROBLEM_TYPE": "ahc039"},
    )
    gym._tt_sampler = TTStateSampler(TTSamplerConfig(file_path=str(tmp_path / "ahc_sampler.json")))
    gym.database = SimpleNamespace(programs={"parent-program": object(), "child-program": object()})
    gym.tt_optimize_mode = "maximize"
    parent = TTState(id="parent", program_id="parent-program", timestep=-1, value=3755.4)
    gym._tt_sampler.add_initial_state(parent, save=False)

    child_metrics = {
        "correctness": 0.0,
        "reward": 4000.0 / 1500.0,
        "raw_score": 4000.0,
        "ahc_ale_bench_executed": True,
        "accepted_fraction": 0.5,
    }
    finalized = SingleTaskEvolvingGym._finalize_tt_child_metrics(gym, child_metrics)
    assert finalized["reward"] == pytest.approx(4000.0 / 1500.0)
    assert finalized["raw_score"] is None
    assert finalized["ahc_executed_raw_score"] == pytest.approx(4000.0)

    status = SingleTaskEvolvingGym._tt_update_from_result(
        gym,
        {"state_id": parent.id},
        SimpleNamespace(id="child-program", code="int main() { return 0; }\n"),
        finalized,
        {"program_output": "partial"},
    )

    assert status == "rejected_recorded"
    assert all(state.program_id != "child-program" for state in gym._tt_sampler.iter_states())
    assert gym._tt_sampler.get_visit_count(parent.id) == 1


def test_tt_sampler_update_reports_outcome(tmp_path: Path):
    sampler = TTStateSampler(TTSamplerConfig(file_path=str(tmp_path / "outcome_sampler.json")))
    parent = TTState(id="parent", program_id="parent-program", timestep=-1, value=0.0)
    sampler.add_initial_state(parent, save=False)

    child = TTState(id="child", program_id="child-program", parent_state_id=parent.id, timestep=0, value=1.0)
    assert sampler.update(child, parent.id, save=False) == "added"
    assert sampler.update(child, parent.id, save=False) == "not_added_duplicate"


def test_tt_builder_prompt_uses_state_code_and_omits_database_context():
    captured = {}

    def _raise_top_programs(*_args, **_kwargs):
        raise AssertionError("ProgramDatabase top programs must not drive TT builder prompts")

    gym = object.__new__(SingleTaskEvolvingGym)
    gym.evolving_gym_mode = "tt_discover"
    gym.config = SimpleNamespace(
        language="python",
        diff_based_evolution=True,
        prompt=SimpleNamespace(
            builder_ref="openevolve_adapted.examples.ac_inequalities.prompt_builder:build_ac1_prompt",
            include_artifacts_for_all_programs=False,
            include_top_program_artifacts=False,
            include_inspiration_artifacts=False,
        ),
        template_variables={"PROBLEM_TYPE": "first_autocorrelation_inequality"},
    )
    gym.tt_target_metric = 1.503
    gym.tt_optimize_mode = "minimize"
    gym.log_prompts = False
    gym._current_core_parameters = lambda: {}
    gym.database = SimpleNamespace(
        current_island=0,
        get_artifacts=lambda _program_id: {"ledger": "artifact"},
        get_top_programs=_raise_top_programs,
    )
    gym.prompt_sampler = SimpleNamespace(
        build_prompt=lambda **kwargs: (captured.update(kwargs) or {"system": None, "user": "prompt"})
    )

    parent = Program(
        id="ledger-parent",
        code="def ledger_code():\n    return 0\n",
        language="python",
        metrics={"raw_score": 9.0},
        metadata={"island": 0},
    )
    state = TTState(
        id="state-parent",
        program_id="ledger-parent",
        timestep=-1,
        code="def state_code():\n    return height_sequence_1\n",
        raw_score=1.5,
        value=-1.5,
        construction=[1.0, 2.0],
    )

    prompt, _parent, tt_context = SingleTaskEvolvingGym._build_problem_from_parent(
        gym, parent, [Program(id="inspiration", code="bad", language="python")], state
    )

    assert prompt["user"] == "prompt"
    assert captured["current_program"] == state.code
    assert captured["parent_program"] == state.code
    assert captured["program_metrics"]["raw_score"] == pytest.approx(1.5)
    assert captured["previous_programs"] == []
    assert captured["top_programs"] == []
    assert captured["inspirations"] == []
    assert captured["evolution_round"] == 0
    assert captured["program_artifacts"] == {"ledger": "artifact"}
    assert tt_context["state_id"] == "state-parent"


def test_tt_sampler_ledger_linkage_validation_fails_on_missing_program(tmp_path: Path):
    sampler = TTStateSampler(TTSamplerConfig(file_path=str(tmp_path / "sampler.json")))
    sampler.add_initial_state(TTState(id="state", program_id="missing-program"), save=False)
    gym = object.__new__(SingleTaskEvolvingGym)
    gym._tt_sampler = sampler
    gym.database = SimpleNamespace(programs={})

    with pytest.raises(ValueError, match="missing ledger programs"):
        SingleTaskEvolvingGym._validate_tt_sampler_ledger_linkage(gym)


def test_tt_sampler_ledger_linkage_validation_allows_missing_retained_parent(tmp_path: Path):
    sampler = TTStateSampler(TTSamplerConfig(file_path=str(tmp_path / "sampler.json")))
    sampler.add_initial_state(TTState(id="child", program_id="program", parent_state_id="ghost"), save=False)
    gym = object.__new__(SingleTaskEvolvingGym)
    gym._tt_sampler = sampler
    gym.database = SimpleNamespace(programs={"program": SimpleNamespace(metadata={}, metrics={})})

    SingleTaskEvolvingGym._validate_tt_sampler_ledger_linkage(gym)


def test_openai_llm_omits_system_message_when_none(monkeypatch):
    cfg = LLMModelConfig(
        name="dummy-model",
        api_base="https://example.com/v1",
        api_key="EMPTY",
        temperature=0.1,
        top_p=0.9,
        max_tokens=32,
        timeout=1,
        retries=0,
        retry_delay=0,
    )
    llm = OpenAILLM(cfg)
    captured = {}

    async def fake_call_api(params):
        captured["params"] = params
        return "ok"

    monkeypatch.setattr(llm, "_call_api", fake_call_api)
    asyncio.run(llm.generate_with_context(None, [{"role": "user", "content": "hello"}]))
    assert captured["params"]["messages"] == [{"role": "user", "content": "hello"}]


def test_tt_sampler_persists_initial_states_with_schema(tmp_path: Path):
    sampler_path = tmp_path / "tt_state_sampler.json"
    sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(sampler_path),
            batch_size=8,
            initial_state_code_source="upstream_template",
        )
    )
    sampler.add_initial_states(
        [
            TTState(
                program_id="initial-program",
                parent_state_id=None,
                value=1.0,
                raw_score=1.0,
                code="```python\npass\n```",
                construction=[0.5, 0.5],
                metadata={"source": "initial_program"},
            )
            for _ in range(8)
        ]
    )

    payload = json.loads(_read_text(sampler_path))
    assert payload["schema_version"] == TT_SAMPLER_SCHEMA_VERSION
    assert payload["tt_initial_state_code_source"] == "upstream_template"
    assert len(payload["initial_states"]) == 8
    assert all(isinstance(entry, dict) for entry in payload["initial_states"])
    assert {entry["id"] for entry in payload["initial_states"]} == {state.id for state in sampler._initial_states}


def test_tt_sampler_resume_fail_fast_on_unsupported_schema(tmp_path: Path):
    sampler_path = tmp_path / "tt_state_sampler.json"
    bad_payload = {
        "schema_version": 999,
        "tt_initial_state_code_source": "upstream_template",
        "states": [
            TTState(
                id="only-state",
                program_id="initial-program",
                parent_state_id=None,
                metadata={"source": "initial_program"},
            ).to_dict()
        ],
        "initial_states": [
            TTState(
                id="only-state",
                program_id="initial-program",
                parent_state_id=None,
                metadata={"source": "initial_program"},
            ).to_dict()
        ],
        "n": {},
        "m": {},
        "T": 0,
    }
    sampler_path.write_text(json.dumps(bad_payload), encoding="utf-8")

    with pytest.raises(ValueError, match=str(sampler_path).replace("\\", "\\\\")):
        TTStateSampler(
            TTSamplerConfig(
                file_path=str(sampler_path),
                batch_size=1,
                initial_state_code_source="upstream_template",
            )
        )


def test_tt_sampler_rejects_old_denoising_initial_source(tmp_path: Path):
    sampler_path = tmp_path / "tt_state_sampler.json"
    state = TTState(
        id="denoise-root",
        program_id="initial-denoise",
        parent_state_id=None,
        timestep=0,
        code="def magic_denoise(X, **kwargs):\n    return X\n",
        construction=[],
        value=0.24,
        raw_score=0.2316,
        metadata={"source": "initial_program", "problem_type": "denoising_pancreas"},
    )
    sampler_path.write_text(
        json.dumps(
            {
                "schema_version": TT_SAMPLER_SCHEMA_VERSION,
                "tt_initial_state_code_source": "tt_discover_denoising_magic",
                "states": [state.to_dict()],
                "initial_states": [state.to_dict()],
                "n": {},
                "m": {},
                "T": 0,
                "last_scale": 1.0,
                "last_sampled_id": None,
                "topk_children": 2,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Incompatible TT sampler state file"):
        TTStateSampler(
            TTSamplerConfig(
                file_path=str(sampler_path),
                batch_size=1,
                initial_state_code_source="tt_discover_denoising_magic_v2",
            )
        )


def test_tt_sampler_resume_fail_fast_on_initial_state_count_mismatch(tmp_path: Path):
    sampler_path = tmp_path / "tt_state_sampler.json"
    state = TTState(
        id="only-state",
        program_id="initial-program",
        parent_state_id=None,
        metadata={"source": "initial_program"},
    )
    _write_sampler_payload(
        sampler_path,
        [state],
        schema_version=TT_SAMPLER_SCHEMA_VERSION,
        code_source="upstream_template",
    )

    with pytest.raises(ValueError, match="expected 8 initial states"):
        TTStateSampler(
            TTSamplerConfig(
                file_path=str(sampler_path),
                batch_size=8,
                initial_state_code_source="upstream_template",
            )
        )


def test_tt_sampler_rejects_legacy_circle_local_program_source_for_empty_initial(tmp_path: Path):
    sampler_path = tmp_path / "tt_state_sampler.json"
    state = TTState(
        id="circle-state",
        program_id="warm-start-program",
        value=2.6,
        raw_score=2.6,
        code="def seed():\n    pass\n",
        construction=[],
        metadata={"problem_type": "circle_packing_n26"},
    )
    _write_sampler_payload(sampler_path, [state], code_source="local_program")

    with pytest.raises(ValueError, match="Incompatible TT sampler state file"):
        TTStateSampler(
            TTSamplerConfig(
                file_path=str(sampler_path),
                batch_size=1,
                initial_state_code_source="tt_discover_empty_initial",
            )
        )


@pytest.mark.parametrize("problem_type", ["trimul", "mla_decode_nvidia"])
def test_tt_sampler_rejects_legacy_gpu_local_program_source_for_upstream_initial(
    tmp_path: Path,
    problem_type: str,
):
    sampler_path = tmp_path / "tt_state_sampler.json"
    state = TTState(
        id=f"{problem_type}-state",
        program_id="evaluated-local-program",
        timestep=0,
        value=-1234.0,
        raw_score=1234.0,
        code="@triton.jit\ndef custom_kernel(data):\n    return data\n",
        construction=[],
        metadata={"problem_type": problem_type},
    )
    _write_sampler_payload(sampler_path, [state], code_source="local_program")

    with pytest.raises(ValueError, match="Incompatible TT sampler state file"):
        TTStateSampler(
            TTSamplerConfig(
                file_path=str(sampler_path),
                batch_size=1,
                initial_state_code_source="tt_discover_gpu_initial",
            )
        )


@pytest.mark.parametrize("problem_type", ["ahc039", "ahc058"])
def test_tt_sampler_rejects_legacy_ahc_local_program_source_for_upstream_initial(
    tmp_path: Path,
    problem_type: str,
):
    sampler_path = tmp_path / "tt_state_sampler.json"
    state = TTState(
        id=f"{problem_type}-state",
        program_id="evaluated-local-program",
        timestep=0,
        value=123.0,
        raw_score=123.0,
        code="int main() { return 0; }\n",
        construction=None,
        metadata={"problem_type": problem_type},
    )
    _write_sampler_payload(sampler_path, [state], code_source="local_program")

    with pytest.raises(ValueError, match="Incompatible TT sampler state file"):
        TTStateSampler(
            TTSamplerConfig(
                file_path=str(sampler_path),
                batch_size=1,
                initial_state_code_source="tt_discover_ahc_initial",
            )
        )


def test_tt_sampler_rejects_legacy_erdos_local_program_source_for_upstream_initial(tmp_path: Path):
    sampler_path = tmp_path / "tt_state_sampler.json"
    state = TTState(
        id="erdos-state",
        program_id="evaluated-local-program",
        timestep=0,
        value=-0.4,
        raw_score=0.4,
        code="def run(seed=42, budget_s=1000, **kwargs):\n    return [], 1.0, 0\n",
        construction=[0.5] * 64,
        metadata={"problem_type": "erdos_min_overlap"},
    )
    _write_sampler_payload(sampler_path, [state], code_source="local_program")

    with pytest.raises(ValueError, match="Incompatible TT sampler state file"):
        TTStateSampler(
            TTSamplerConfig(
                file_path=str(sampler_path),
                batch_size=1,
                initial_state_code_source="tt_discover_erdos_initial",
            )
        )


def _write_sampler_payload(
    path: Path,
    states: list[TTState],
    *,
    schema_version: int = 2,
    code_source: str = "local_program",
    n: dict | None = None,
    m: dict | None = None,
) -> None:
    payload = {
        "schema_version": schema_version,
        "tt_initial_state_code_source": code_source,
        "states": [state.to_dict() for state in states],
        "initial_states": [states[0].to_dict()],
        "n": n or {},
        "m": m or {},
        "T": 0,
        "last_scale": 1.0,
        "last_sampled_id": None,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.mark.parametrize(("problem_type", "construction"), [
    ("circle_packing_n26", {"centers": [[0.1, 0.1]], "radii": [0.2]}),
    (None, {"centers": [[0.1, 0.1]], "radii": [0.2]}),
    ("first_autocorrelation_inequality", [0.1] * 1000),
    ("erdos_min_overlap", [0.2, 0.3]),
])
def test_tt_sampler_rejects_v2_without_rewriting_checkpoint(tmp_path, problem_type, construction):
    path = tmp_path / "tt_state_sampler.json"
    state = TTState(
        id="old-state", program_id="program", value=2.6, raw_score=2.6,
        construction=construction, metadata={"problem_type": problem_type} if problem_type else {},
    )
    _write_sampler_payload(path, [state], schema_version=2)
    checkpoint = path.read_bytes()
    with pytest.raises(ValueError, match="Incompatible TT sampler state file"):
        TTStateSampler(TTSamplerConfig(file_path=str(path), batch_size=1))
    assert path.read_bytes() == checkpoint
    assert list(tmp_path.iterdir()) == [path]


def test_tt_sampler_resume_reinjects_refresh_hook_and_preserves_identity(tmp_path: Path):
    sampler_path = tmp_path / "tt_state_sampler.json"
    created = TTState(
        id="initial-state",
        program_id="initial-program",
        parent_state_id=None,
        value=1.0,
        raw_score=1.0,
        code="```python\npass\n```",
        construction=[0.1, 0.1],
        metadata={"source": "initial_program"},
    )
    sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(sampler_path),
            batch_size=1,
            initial_state_code_source="upstream_template",
        )
    )
    sampler.add_initial_state(created)

    def _refresh(state: TTState) -> None:
        state.construction = [0.9, 0.9]
        state.value = 3.14

    resumed = TTStateSampler(
        TTSamplerConfig(
            file_path=str(sampler_path),
            batch_size=1,
            initial_state_code_source="upstream_template",
            refresh_initial_hook=_refresh,
        )
    )

    [picked] = resumed.sample_batch(1)
    assert picked.id == "initial-state"
    assert picked.construction == [0.9, 0.9]
    assert picked.value == pytest.approx(3.14)


def test_tt_sampler_scale_excludes_initial_states_when_children_exist(tmp_path: Path):
    sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(tmp_path / "sampler_scale.json"),
            batch_size=1,
            topk_children=0,
        )
    )
    initial = TTState(id="initial", program_id="program", value=100.0, raw_score=100.0)
    sampler.add_initial_state(initial, save=False)
    sampler.update(
        TTState(id="child-a", parent_state_id="initial", value=10.0, raw_score=10.0),
        "initial",
        save=False,
    )
    sampler.update(
        TTState(id="child-b", parent_state_id="initial", value=20.0, raw_score=20.0),
        "initial",
        save=False,
    )

    sampler.sample_batch(1, lineage_blocking=False)

    assert sampler.get_stats()["tt_sampler/scale_last"] == pytest.approx(10.0)


def test_vendored_environment_step_updates_sampler_per_trajectory():
    source = (reference_root() / "ttt_discover" / "tinker_utils" / "dataset_builder.py").read_text(encoding="utf-8")
    module = ast.parse(source)
    env_class = next(
        node
        for node in module.body
        if isinstance(node, ast.ClassDef) and node.name == "Environment"
    )
    step_fn = next(
        node
        for node in env_class.body
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "step"
    )

    def _self_initial_state(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Attribute)
            and node.attr == "initial_state"
            and isinstance(node.value, ast.Name)
            and node.value.id == "self"
        )

    update_calls = [
        node
        for node in ast.walk(step_fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "update_states"
    ]
    assert any(
        len(call.args) >= 2
        and isinstance(call.args[0], ast.List)
        and len(call.args[0].elts) == 1
        and isinstance(call.args[0].elts[0], ast.Name)
        and call.args[0].elts[0].id == "next_state"
        and isinstance(call.args[1], ast.List)
        and len(call.args[1].elts) == 1
        and _self_initial_state(call.args[1].elts[0])
        for call in update_calls
    )

    failure_calls = [
        node
        for node in ast.walk(step_fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "record_failed_rollout"
    ]
    assert any(call.args and _self_initial_state(call.args[0]) for call in failure_calls)


def test_tt_sampler_visit_counts_match_vendored_runtime_per_trajectory(tmp_path: Path):
    sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(tmp_path / "sampler_per_trajectory.json"),
            batch_size=1,
            topk_children=0,
        )
    )
    parent = TTState(id="parent", program_id="program", value=1.0, raw_score=1.0)
    sampler.add_initial_state(parent, save=False)

    sampler.update(TTState(id="child-a", parent_state_id=parent.id, value=2.0, raw_score=2.0), parent.id, save=False)
    sampler.update(TTState(id="child-b", parent_state_id=parent.id, value=3.0, raw_score=3.0), parent.id, save=False)

    assert sampler.get_visit_count(parent.id) == 2
    assert sampler._m[parent.id] == pytest.approx(3.0)
    assert sampler.get_stats()["tt_sampler/T"] == pytest.approx(2.0)


def test_tt_sampler_updates_visit_counts_for_parent_ancestors(tmp_path: Path):
    sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(tmp_path / "sampler_ancestors.json"),
            batch_size=1,
            topk_children=0,
        )
    )
    initial = TTState(id="initial", program_id="program", value=1.0, raw_score=1.0)
    child = TTState(id="child", parent_state_id="initial", value=2.0, raw_score=2.0)
    grandchild = TTState(id="grandchild", parent_state_id="child", value=3.0, raw_score=3.0)
    sampler.add_initial_state(initial, save=False)

    sampler.update(child, "initial", save=False)
    sampler.update(grandchild, "child", save=False)

    assert sampler._n["initial"] == 2
    assert sampler._n["child"] == 1
    assert sampler._m["initial"] == pytest.approx(2.0)
    assert sampler._m["child"] == pytest.approx(3.0)
    assert sampler.get_stats()["tt_sampler/T"] == pytest.approx(2.0)


def test_tt_sampler_failed_rollout_updates_parent_ancestors(tmp_path: Path):
    sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(tmp_path / "sampler_failed.json"),
            batch_size=1,
            topk_children=0,
        )
    )
    initial = TTState(id="initial", program_id="program", value=1.0, raw_score=1.0)
    child = TTState(id="child", parent_state_id="initial", value=2.0, raw_score=2.0)
    sampler.add_initial_state(initial, save=False)
    sampler.update(child, "initial", save=False)

    sampler.record_failed_rollout("child")

    assert sampler._n["initial"] == 2
    assert sampler._n["child"] == 1
    assert sampler.get_stats()["tt_sampler/T"] == pytest.approx(2.0)


def test_tt_sampler_dedups_and_filters_construction_lengths(tmp_path: Path):
    sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(tmp_path / "sampler_filters.json"),
            batch_size=1,
            topk_children=0,
        )
    )
    initial = TTState(id="initial", program_id="program", value=1.0, raw_score=1.0)
    sampler.add_initial_state(initial, save=False)
    metadata = {"problem_type": "first_autocorrelation_inequality"}
    valid = [0.1] * 1000
    sampler.update(
        TTState(
            id="child-a",
            parent_state_id="initial",
            value=2.0,
            raw_score=2.0,
            construction=valid,
            metadata=metadata,
        ),
        "initial",
        save=False,
    )
    sampler.update(
        TTState(
            id="child-dup",
            parent_state_id="initial",
            value=3.0,
            raw_score=3.0,
            construction=list(valid),
            metadata=metadata,
        ),
        "initial",
        save=False,
    )
    sampler.update(
        TTState(
            id="child-short",
            parent_state_id="initial",
            value=4.0,
            raw_score=4.0,
            construction=[0.2] * 999,
            metadata=metadata,
        ),
        "initial",
        save=False,
    )
    sampler.update(
        TTState(
            id="erdos-too-long",
            parent_state_id="initial",
            value=5.0,
            raw_score=5.0,
            construction=[0.3] * 1001,
            metadata={"problem_type": "erdos_min_overlap"},
        ),
        "initial",
        save=False,
    )

    assert {state.id for state in sampler._states} == {"initial", "child-a"}


def test_tt_sampler_length_limit_registry_matches_upstream_env_classes():
    upstream_erdos_max = _extract_upstream_class_attr(
        reference_root() / "examples" / "erdos_min_overlap" / "env.py",
        "ErdosMinOverlapEnv",
        "max_construction_len",
    )

    assert TT_UPSTREAM_CONSTRUCTION_LENGTH_LIMITS["first_autocorrelation_inequality"] == ac_reference.CONSTRUCTION_LENGTH_LIMITS
    assert TT_UPSTREAM_CONSTRUCTION_LENGTH_LIMITS["second_autocorrelation_inequality"] == ac_reference.CONSTRUCTION_LENGTH_LIMITS
    assert TT_UPSTREAM_MAX_CONSTRUCTION_LEN["erdos_min_overlap"] == upstream_erdos_max


def test_ac_reference_accepts_arbitrary_sequence_lengths_without_n_steps_gate():
    for mode in ("ac1", "ac2"):
        for length in (1, 7, 1001):
            score = ac_reference.evaluate_sequence_for_mode(mode, [1.0] * length)
            assert math.isfinite(score)


def _expected_ac_seed12345_construction() -> list[float]:
    rng = np.random.default_rng(12345)
    return [rng.random()] * rng.integers(1000, 8000)


def test_single_task_gym_initializes_ac1_batch_states_from_upstream_template(tmp_path: Path):
    gym = object.__new__(SingleTaskEvolvingGym)
    gym.config = SimpleNamespace(
        prompt=SimpleNamespace(
            builder_ref="openevolve_adapted.examples.ac_inequalities.prompt_builder:build_ac1_prompt"
        ),
        template_variables={"PROBLEM_TYPE": "first_autocorrelation_inequality"},
        language="python",
    )
    gym.tt_batch_size = 8
    gym.database = SimpleNamespace(programs={"initial-program": SimpleNamespace(metadata={}, metrics={})})
    gym._tt_sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(tmp_path / "sampler.json"),
            batch_size=8,
            initial_state_code_source="upstream_template",
            refresh_initial_hook=SingleTaskEvolvingGym._build_refresh_initial_hook(gym),
        )
    )

    initial_program = SimpleNamespace(id="initial-program", code="def local_initial():\n    return 0\n")
    gym._initialize_tt_sampler_if_needed(initial_program, {}, None)

    states = gym._tt_sampler._initial_states
    assert len(states) == 8
    assert len({state.id for state in states}) == 8
    assert {state.program_id for state in states} == {"initial-program"}
    assert {state.timestep for state in states} == {-1}
    assert all(state.metadata["source"] == "initial_program" for state in states)
    assert len({tuple(state.construction) for state in states}) == 1
    assert len({state.code for state in states}) == 1
    assert states[0].code == SingleTaskEvolvingGym._build_ac_initial_code(gym, "ac1")
    assert "def local_initial" not in states[0].code
    expected_construction = _expected_ac_seed12345_construction()
    expected_raw = ac_reference.evaluate_sequence_for_mode("ac1", expected_construction)
    assert states[0].construction == expected_construction
    assert 1000 <= len(states[0].construction) < 8000
    assert states[0].raw_score == pytest.approx(expected_raw)
    assert states[0].value == pytest.approx(-expected_raw)


def test_single_task_gym_initializes_ac2_batch_states_from_upstream_template(tmp_path: Path):
    gym = object.__new__(SingleTaskEvolvingGym)
    gym.config = SimpleNamespace(
        prompt=SimpleNamespace(
            builder_ref="openevolve_adapted.examples.ac_inequalities.prompt_builder:build_ac2_prompt"
        ),
        template_variables={"PROBLEM_TYPE": "second_autocorrelation_inequality"},
        language="python",
    )
    gym.tt_batch_size = 8
    gym.database = SimpleNamespace(programs={"initial-program": SimpleNamespace(metadata={}, metrics={})})
    gym._tt_sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(tmp_path / "sampler_ac2.json"),
            batch_size=8,
            initial_state_code_source="upstream_template",
            refresh_initial_hook=SingleTaskEvolvingGym._build_refresh_initial_hook(gym),
        )
    )

    initial_program = SimpleNamespace(id="initial-program", code="def local_initial():\n    return [0.0]\n")
    gym._initialize_tt_sampler_if_needed(initial_program, {}, None)

    states = gym._tt_sampler._initial_states
    assert len(states) == 8
    assert len({state.id for state in states}) == 8
    assert {state.program_id for state in states} == {"initial-program"}
    assert {state.timestep for state in states} == {-1}
    assert all(state.metadata["source"] == "initial_program" for state in states)
    assert len({tuple(state.construction) for state in states}) == 1
    assert len({state.code for state in states}) == 1
    assert states[0].code == SingleTaskEvolvingGym._build_ac_initial_code(gym, "ac2")
    assert "def local_initial" not in states[0].code
    expected_construction = _expected_ac_seed12345_construction()
    expected_raw = ac_reference.evaluate_sequence_for_mode("ac2", expected_construction)
    assert states[0].construction == expected_construction
    assert 1000 <= len(states[0].construction) < 8000
    assert states[0].raw_score == pytest.approx(expected_raw)
    assert states[0].value == pytest.approx(expected_raw)


@pytest.mark.parametrize(
    ("builder_ref", "problem_type", "mode", "value_sign"),
    [
        (
            "openevolve_adapted.examples.ac_inequalities.prompt_builder:build_ac1_prompt",
            "first_autocorrelation_inequality",
            "ac1",
            -1.0,
        ),
        (
            "openevolve_adapted.examples.ac_inequalities.prompt_builder:build_ac2_prompt",
            "second_autocorrelation_inequality",
            "ac2",
            1.0,
        ),
    ],
)
def test_ac_refresh_initial_hook_preserves_identity_and_recomputes_value(
    builder_ref: str,
    problem_type: str,
    mode: str,
    value_sign: float,
):
    gym = object.__new__(SingleTaskEvolvingGym)
    gym.config = SimpleNamespace(
        prompt=SimpleNamespace(builder_ref=builder_ref),
        template_variables={"PROBLEM_TYPE": problem_type},
        language="python",
    )
    hook = SingleTaskEvolvingGym._build_refresh_initial_hook(gym)
    assert hook is not None
    state = TTState(
        id="ac-root",
        code="```python\ndef previous():\n    return [1.0]\n```",
        construction=[0.5],
        value=123.0,
        raw_score=123.0,
    )
    original_id = state.id
    original_code = state.code

    hook(state)

    assert state.id == original_id
    assert state.code == original_code
    assert 1000 <= len(state.construction) < 8000
    expected_raw = ac_reference.evaluate_sequence_for_mode(mode, state.construction)
    assert state.raw_score == pytest.approx(expected_raw)
    assert state.value == pytest.approx(value_sign * expected_raw)


@pytest.mark.parametrize(
    ("builder", "problem_type", "target", "maximize"),
    [
        (build_ac1_prompt, "first_autocorrelation_inequality", 1.5030, False),
        (build_ac2_prompt, "second_autocorrelation_inequality", 0.9700, True),
    ],
)
def test_ac_fenced_state_code_prompt_does_not_nest_code_fence(builder, problem_type: str, target: float, maximize: bool):
    fenced_code = "```python\ndef propose_candidate():\n    return [0.1, 0.2]\n```"
    state = TTState(
        timestep=1,
        code=fenced_code,
        construction=[0.1, 0.2],
        value=(-1.0 if not maximize else 1.0),
        raw_score=1.0,
        parent_values=[-1.1 if not maximize else 0.9],
        observation="plain observation",
    )
    ctx = PromptBuilderContext(
        task="ac_inequalities",
        problem_type=problem_type,
        core_parameters={"target_value": target},
        language="python",
        tt_state=state,
        template_variables={"MAX_RUNTIME": 1000},
    )

    prompt = builder(ctx)

    assert prompt.count("Here is the last code we ran:") == 1
    assert fenced_code in prompt
    assert "```python\n```python" not in prompt
    assert "```\n```" not in prompt


def test_single_task_gym_initializes_circle_empty_state_from_upstream_default(tmp_path: Path):
    class _Ledger:
        def __init__(self):
            self.programs = {}
            self.added = []

        def add(self, program, iteration=0):
            self.programs[program.id] = program
            self.added.append((program, iteration))
            return program.id

    gym = object.__new__(SingleTaskEvolvingGym)
    gym.config = SimpleNamespace(
        prompt=SimpleNamespace(
            builder_ref="openevolve_adapted.examples.circle_packing.prompt_builder:build_circle_packing_prompt"
        ),
        template_variables={
            "PROBLEM_TYPE": "circle_packing_n26",
            "tt_discover_initial_state": "empty",
        },
        language="python",
    )
    gym.evolving_gym_mode = "tt_discover"
    gym.tt_batch_size = 1
    gym._initial_program_id = "synthetic-circle"
    gym.score_transform_config = None
    gym.database = _Ledger()
    gym._tt_sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(tmp_path / "sampler_circle_empty.json"),
            batch_size=1,
            initial_state_code_source="tt_discover_empty_initial",
        )
    )

    SingleTaskEvolvingGym._initialize_circle_empty_initial(gym)

    assert [iteration for _program, iteration in gym.database.added] == [0]
    program = gym.database.programs["synthetic-circle"]
    assert program.code == ""
    assert program.metadata["tt_discover_empty_initial"] is True
    assert "combined_score" not in program.metrics
    assert program.metadata["tt_bootstrap"] is True
    assert program.metrics["validity"] == pytest.approx(0.0)
    assert program.metrics["correctness"] == pytest.approx(0.0)
    assert program.metrics["raw_score"] == pytest.approx(0.0)
    assert program.metrics["reward"] == pytest.approx(0.0)

    states = gym._tt_sampler.iter_states()
    assert len(states) == 1
    state = states[0]
    assert state.program_id == "synthetic-circle"
    assert state.timestep == -1
    assert state.code == ""
    assert state.construction is None
    assert state.value == pytest.approx(0.0)
    assert state.raw_score == pytest.approx(0.0)
    assert state.parent_values == []
    assert state.metadata["tt_discover_empty_initial"] is True


def test_circle_empty_initial_fails_when_sampler_empty_but_ledger_nonempty(tmp_path: Path):
    gym = object.__new__(SingleTaskEvolvingGym)
    gym.config = SimpleNamespace(
        prompt=SimpleNamespace(
            builder_ref="openevolve_adapted.examples.circle_packing.prompt_builder:build_circle_packing_prompt"
        ),
        template_variables={
            "PROBLEM_TYPE": "circle_packing_n26",
            "tt_discover_initial_state": "empty",
        },
        language="python",
    )
    gym.evolving_gym_mode = "tt_discover"
    gym.database = SimpleNamespace(programs={"old-program": object()})
    gym._tt_sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(tmp_path / "sampler_circle_empty_missing.json"),
            batch_size=1,
            initial_state_code_source="tt_discover_empty_initial",
        )
    )

    with pytest.raises(ValueError, match="non-empty ProgramDatabase"):
        SingleTaskEvolvingGym._initialize_circle_empty_initial(gym)


def test_circle_empty_initial_resume_reuses_existing_state(tmp_path: Path):
    database = ProgramDatabase(Config().database)
    program = Program(
        id="synthetic-circle",
        code="",
        metrics={
            "combined_score": 0.0,
            "validity": 0.0,
            "correctness": 0.0,
            "raw_score": 0.0,
            "reward": 0.0,
        },
        metadata={"tt_discover_empty_initial": True},
    )
    database.add(program, iteration=0)
    sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(tmp_path / "sampler_circle_empty_resume.json"),
            batch_size=1,
            initial_state_code_source="tt_discover_empty_initial",
        )
    )
    sampler.add_initial_states(
        [
            TTState(
                id="root",
                program_id="synthetic-circle",
                timestep=-1,
                code="",
                construction=None,
                value=0.0,
                raw_score=0.0,
                parent_values=[],
                metadata={"tt_discover_empty_initial": True},
            )
        ],
        save=True,
    )

    gym = object.__new__(SingleTaskEvolvingGym)
    gym.config = SimpleNamespace(
        template_variables={
            "PROBLEM_TYPE": "circle_packing_n26",
            "tt_discover_initial_state": "empty",
        },
        language="python",
    )
    gym.evolving_gym_mode = "tt_discover"
    gym.database = database
    gym._tt_sampler = sampler

    SingleTaskEvolvingGym._initialize_circle_empty_initial(gym)

    assert sampler.iter_states()[0].program_id == program.id


@pytest.mark.parametrize("problem_type", ["trimul", "mla_decode_nvidia"])
def test_gpu_upstream_initial_fails_when_sampler_empty_but_ledger_nonempty(
    tmp_path: Path,
    problem_type: str,
):
    gym = object.__new__(SingleTaskEvolvingGym)
    gym.config = SimpleNamespace(
        template_variables={
            "PROBLEM_TYPE": problem_type,
            "GPU_VERIFIER_TARGET": "h200_native" if problem_type == "mla_decode_nvidia" else "h200_local",
            "tt_discover_initial_state": "upstream_gpu",
        },
        language="python",
    )
    gym.evolving_gym_mode = "tt_discover"
    gym.database = SimpleNamespace(programs={"old-program": object()})
    gym._tt_sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(tmp_path / f"{problem_type}_sampler_missing.json"),
            batch_size=1,
            initial_state_code_source="tt_discover_gpu_initial",
        )
    )

    with pytest.raises(ValueError, match="non-empty ProgramDatabase"):
        SingleTaskEvolvingGym._initialize_gpu_upstream_initial(gym)


def test_gpu_modal_preflight_disabled_by_default_does_not_call(monkeypatch):
    monkeypatch.delenv("TT_GPU_MODAL_PREFLIGHT", raising=False)
    monkeypatch.setattr(
        "openevolve_adapted.examples.gpu_mode.modal_preflight.preflight_gpu_environment",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("preflight should be disabled by default")),
    )
    gym = object.__new__(SingleTaskEvolvingGym)
    gym.config = SimpleNamespace(template_variables={"PROBLEM_TYPE": "trimul"})

    SingleTaskEvolvingGym._run_gpu_modal_preflight_if_enabled(gym)


def test_gpu_modal_preflight_enabled_uses_training_side_relaxed_python_check(monkeypatch):
    calls = []

    def _fake_preflight(problem_type, *, strict_python):
        calls.append((problem_type, strict_python))
        return {"ok": True, "error": None}

    monkeypatch.setenv("TT_GPU_MODAL_PREFLIGHT", "true")
    monkeypatch.setattr(
        "openevolve_adapted.examples.gpu_mode.modal_preflight.preflight_gpu_environment",
        _fake_preflight,
    )
    gym = object.__new__(SingleTaskEvolvingGym)
    gym.config = SimpleNamespace(template_variables={"PROBLEM_TYPE": "trimul"})

    SingleTaskEvolvingGym._run_gpu_modal_preflight_if_enabled(gym)

    assert calls == [("trimul", False)]


def test_gpu_modal_preflight_failure_blocks_initialization_before_writes(
    monkeypatch,
    tmp_path: Path,
):
    monkeypatch.setenv("TT_GPU_VERIFIER_BACKEND", "modal")
    monkeypatch.setenv("TT_GPU_MODAL_PREFLIGHT", "true")
    monkeypatch.setattr(
        "openevolve_adapted.examples.gpu_mode.modal_preflight.preflight_gpu_environment",
        lambda problem_type, *, strict_python: {
            "ok": False,
            "error_kind": "lookup_missing",
            "lookup_status": "missing",
            "error": "missing modal app",
            "app_name": "missing-app",
            "function_name": "run_pytorch_script_h100",
        },
    )
    gym = object.__new__(SingleTaskEvolvingGym)
    gym.config = SimpleNamespace(
        template_variables={
            "PROBLEM_TYPE": "trimul",
            "tt_discover_initial_state": "upstream_gpu",
        },
        language="python",
    )
    gym.evolving_gym_mode = "tt_discover"
    gym.database = ProgramDatabase(Config().database)
    gym._tt_sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(tmp_path / "gpu_sampler_preflight_fail.json"),
            batch_size=1,
            initial_state_code_source="tt_discover_gpu_initial",
        )
    )

    with pytest.raises(RuntimeError, match="lookup_missing"):
        SingleTaskEvolvingGym._initialize_gpu_upstream_initial(gym)

    assert not gym.database.programs
    assert gym._tt_sampler.is_empty()


@pytest.mark.parametrize(
    ("problem_type", "program_code", "value", "raw_score"),
    [
        ("trimul", "", -1_000_000.0, 1_000_000.0),
        ("mla_decode_nvidia", None, None, None),
    ],
)
def test_gpu_upstream_initial_resume_reuses_existing_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    problem_type: str,
    program_code: str | None,
    value: float | None,
    raw_score: float | None,
):
    from openevolve_adapted.examples.gpu_mode import prompt as local_gpu_prompt

    if problem_type == "mla_decode_nvidia":
        program_code = local_gpu_prompt.MLA_DECODE_INITIAL_STATE
        value = float(local_gpu_prompt.MLA_DECODE_INITIAL_VALUE)
        raw_score = -value

    assert program_code is not None
    assert value is not None
    assert raw_score is not None

    database = ProgramDatabase(Config().database)
    program = Program(
        id=f"synthetic-{problem_type}",
        code=program_code,
        metrics={
            "combined_score": -1e15 if problem_type == "trimul" else -raw_score,
            "validity": 0.0 if problem_type == "trimul" else 1.0,
            "correctness": 0.0 if problem_type == "trimul" else 1.0,
            "raw_score": raw_score,
            "reward": 0.0,
        },
        metadata={"tt_discover_gpu_initial": True, "problem_type": problem_type},
    )
    database.add(program, iteration=0)
    sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(tmp_path / f"{problem_type}_sampler_resume.json"),
            batch_size=1,
            initial_state_code_source="tt_discover_gpu_initial",
        )
    )
    sampler.add_initial_states(
        [
            TTState(
                id="root",
                program_id=program.id,
                timestep=-1,
                code=program_code,
                construction=None,
                value=value,
                raw_score=raw_score,
                parent_values=[],
                metadata={"tt_discover_gpu_initial": True, "problem_type": problem_type},
            )
        ],
        save=True,
    )

    gym = object.__new__(SingleTaskEvolvingGym)
    gym.config = SimpleNamespace(
        template_variables={
            "PROBLEM_TYPE": problem_type,
            "GPU_VERIFIER_TARGET": "h200_native" if problem_type == "mla_decode_nvidia" else "h200_local",
            "tt_discover_initial_state": "upstream_gpu",
        },
        language="python",
    )
    gym.evolving_gym_mode = "tt_discover"
    gym.database = database
    gym._tt_sampler = sampler
    preflight_calls = []

    def _fake_local_preflight(
        problem_id,
        *,
        cuda_visible_devices=None,
        timeout_seconds=1200,
        target_id=None,
        gpu_target_source=None,
    ):
        preflight_calls.append((problem_id, cuda_visible_devices, timeout_seconds, target_id, gpu_target_source))
        return {
            "status": "preflight_ok",
            "message": "ok",
            "environment": {"gpu_type_match": True, "cuda_visible_devices": cuda_visible_devices},
            "normalized_metrics": {},
        }

    monkeypatch.setenv("TT_GPU_VERIFIER_CUDA_VISIBLE_DEVICES", "7")
    monkeypatch.setenv("TT_GPU_VERIFIER_TARGET", "h200_native" if problem_type == "mla_decode_nvidia" else "h200_local")
    monkeypatch.setenv("TT_GPU_LOCAL_WORKER_TIMEOUT_SECONDS", "540")
    monkeypatch.setattr(
        "openevolve_adapted.examples.gpu_mode.local_backend.preflight_local_environment",
        _fake_local_preflight,
    )

    SingleTaskEvolvingGym._initialize_gpu_upstream_initial(gym)

    assert preflight_calls == [
        (problem_type, "7", 540, "h200_native" if problem_type == "mla_decode_nvidia" else "h200_local", "config")
    ]
    assert sampler.iter_states()[0].program_id == program.id


@pytest.mark.parametrize(
    ("profile", "initial_program"),
    [
        ("circle_packing_n26", "initial_program_n26.py"),
        ("circle_packing_n32", "initial_program_n32.py"),
    ],
)
def test_circle_config_drives_empty_initial_initialize_without_seed_evaluation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    profile: str,
    initial_program: str,
    cpu_backend_construction_without_execution,
):
    async def _forbidden_initial_eval(self):
        raise AssertionError("circle empty initial path must not evaluate the paper seed")

    monkeypatch.setattr(SingleTaskEvolvingGym, "_evaluate_initial_program_async", _forbidden_initial_eval)

    config = Config.from_yaml(PROFILE_CONFIGS[profile])
    gym = SingleTaskEvolvingGym(
        initial_program_path=str(
            ROOT / "openevolve_adapted" / "examples" / "circle_packing" / "initial_programs" / initial_program
        ),
        evaluation_file=str(
            ROOT / "openevolve_adapted" / "examples" / "circle_packing" / "evaluators" / "evaluator_modular.py"
        ),
        config=config,
        max_concurrent_evaluations=1,
        log_prompts=False,
        evolving_gym_mode="tt_discover",
        reward_process_type="task_reward",
        tt_state_sampler_path=str(tmp_path / f"{profile}_sampler.json"),
    )

    assert gym._circle_empty_initial_mode() is True
    asyncio.run(gym.initialize())

    assert len(gym.database.programs) == 1
    program = next(iter(gym.database.programs.values()))
    assert program.code == ""
    assert program.metadata["tt_discover_empty_initial"] is True
    state = gym._tt_sampler.iter_states()[0]
    assert state.program_id == program.id
    assert state.timestep == -1
    assert state.code == ""
    assert state.construction is None
    assert state.raw_score == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("profile", "initial_program", "problem_type"),
    [
        ("trimul", "initial_program_trimul.py", "trimul"),
        ("mla_decode_nvidia", "initial_program_mla_decode_nvidia.py", "mla_decode_nvidia"),
    ],
)
def test_gpu_config_drives_upstream_initial_initialize_without_seed_evaluation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    profile: str,
    initial_program: str,
    problem_type: str,
):
    async def _forbidden_initial_eval(self):
        raise AssertionError("gpu upstream initial path must not evaluate the local initial program")

    monkeypatch.setattr(SingleTaskEvolvingGym, "_evaluate_initial_program_async", _forbidden_initial_eval)
    preflight_calls = []

    def _fake_local_preflight(
        problem_id,
        *,
        cuda_visible_devices=None,
        timeout_seconds=1200,
        target_id=None,
        gpu_target_source=None,
    ):
        preflight_calls.append((problem_id, cuda_visible_devices, timeout_seconds, target_id, gpu_target_source))
        return {
            "status": "preflight_ok",
            "message": "ok",
            "environment": {"gpu_type_match": True, "cuda_visible_devices": cuda_visible_devices},
            "normalized_metrics": {},
        }

    monkeypatch.setenv("TT_GPU_VERIFIER_CUDA_VISIBLE_DEVICES", "7")
    monkeypatch.setenv("TT_GPU_VERIFIER_TARGET", "h200_native" if problem_type == "mla_decode_nvidia" else "h200_local")
    monkeypatch.setenv("TT_GPU_LOCAL_WORKER_TIMEOUT_SECONDS", "540")
    monkeypatch.setattr(
        "openevolve_adapted.examples.gpu_mode.local_backend.preflight_local_environment",
        _fake_local_preflight,
    )

    config = Config.from_yaml(PROFILE_CONFIGS[profile])
    gym = SingleTaskEvolvingGym(
        initial_program_path=str(
            ROOT / "openevolve_adapted" / "examples" / "gpu_mode" / "initial_programs" / initial_program
        ),
        evaluation_file=str(
            ROOT / "openevolve_adapted" / "examples" / "gpu_mode" / "evaluators" / "evaluator_modular.py"
        ),
        config=config,
        max_concurrent_evaluations=1,
        log_prompts=False,
        evolving_gym_mode="tt_discover",
        reward_process_type="task_reward",
        tt_optimize_mode="minimize",
        tt_state_sampler_path=str(tmp_path / f"{profile}_sampler.json"),
    )

    assert gym._gpu_upstream_initial_mode() is True
    assert gym._tt_initial_state_code_source() == "tt_discover_gpu_initial"
    asyncio.run(gym.initialize())
    assert preflight_calls == [
        (problem_type, "7", 540, "h200_native" if problem_type == "mla_decode_nvidia" else "h200_local", "config")
    ]

    assert len(gym.database.programs) == 1
    program = next(iter(gym.database.programs.values()))
    state = gym._tt_sampler.iter_states()[0]
    assert state.program_id == program.id
    assert state.timestep == -1
    assert state.construction is None
    assert state.parent_values == []
    assert program.metadata["tt_discover_gpu_initial"] is True
    assert program.metadata["tt_bootstrap"] is True
    assert program.metadata["problem_type"] == problem_type
    assert "combined_score" not in program.metrics
    assert gym.database.get_best_program() is None

    from openevolve_adapted.examples.gpu_mode import prompt as local_gpu_prompt

    if problem_type == "trimul":
        assert state.code == ""
        assert state.value == pytest.approx(-1_000_000.0)
        assert state.raw_score == pytest.approx(1_000_000.0)
        assert program.metrics["correctness"] == pytest.approx(0.0)
        legal_child = Program(
            id="legal-child",
            code="@triton.jit\ndef kernel():\n    pass\n",
            metrics={"raw_score": 10000.0, "correctness": 1.0, "reward": 0.15},
        )
        gym.database.add(legal_child, iteration=1)
        assert gym.database.get_best_program().id == "legal-child"
    else:
        expected_value = float(local_gpu_prompt.MLA_DECODE_INITIAL_VALUE)
        expected_raw = -expected_value
        assert state.code == local_gpu_prompt.MLA_DECODE_INITIAL_STATE
        assert state.value == pytest.approx(expected_value)
        assert state.raw_score == pytest.approx(expected_raw)
        assert program.metrics["correctness"] == pytest.approx(1.0)
        slower_child = Program(
            id="slower-child",
            code="@triton.jit\ndef kernel():\n    pass\n",
            metrics={"raw_score": expected_raw + 1000.0, "correctness": 1.0, "reward": 5000.0 / (expected_raw + 1000.0)},
        )
        gym.database.add(slower_child, iteration=1)
        # The unmeasured warm reference is not an incumbent measured result.
        assert gym.database.get_best_program().id == "slower-child"
        faster_child = Program(
            id="faster-child",
            code="@triton.jit\ndef kernel():\n    pass\n",
            metrics={"raw_score": expected_raw - 1000.0, "correctness": 1.0, "reward": 5000.0 / (expected_raw - 1000.0)},
        )
        gym.database.add(faster_child, iteration=2)
        assert gym.database.get_best_program().id == "faster-child"


def test_denoising_config_drives_upstream_initial_initialize_without_seed_evaluation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cpu_backend_construction_without_execution,
):
    async def _forbidden_initial_eval(self):
        raise AssertionError("denoising upstream initial path must not evaluate the local initial program")

    monkeypatch.setenv("DENOISING_PYTHON", sys.executable)
    monkeypatch.setenv("OPENPROBLEMS_CACHE_DIR", str(tmp_path / "openproblems-cache"))
    denoising_eval_dir = ROOT / "openevolve_adapted" / "examples" / "denoising" / "evaluators"
    monkeypatch.syspath_prepend(str(denoising_eval_dir))
    monkeypatch.delitem(sys.modules, "verify", raising=False)
    monkeypatch.setattr(SingleTaskEvolvingGym, "_evaluate_initial_program_async", _forbidden_initial_eval)

    config = Config.from_yaml(PROFILE_CONFIGS["denoising_pancreas"])
    gym = SingleTaskEvolvingGym(
        initial_program_path=str(
            ROOT / "openevolve_adapted" / "examples" / "denoising" / "initial_programs" / "initial_program.py"
        ),
        evaluation_file=str(
            ROOT / "openevolve_adapted" / "examples" / "denoising" / "evaluators" / "evaluator_modular.py"
        ),
        config=config,
        max_concurrent_evaluations=1,
        log_prompts=False,
        evolving_gym_mode="tt_discover",
        reward_process_type="task_reward",
        tt_optimize_mode="minimize",
        tt_state_sampler_path=str(tmp_path / "denoising_sampler.json"),
    )

    assert gym._denoising_builder_mode() is True
    assert gym._denoising_upstream_initial_mode() is True
    assert gym._tt_initial_state_code_source() == "tt_discover_denoising_magic_v2"
    asyncio.run(gym.initialize())

    from openevolve_adapted.examples.denoising.upstream_source import MAGIC_FUNC

    assert len(gym.database.programs) == 1
    program = next(iter(gym.database.programs.values()))
    state = gym._tt_sampler.iter_states()[0]
    assert state.program_id == program.id
    assert state.timestep == -1
    assert state.code == MAGIC_FUNC
    assert state.construction == []
    assert state.value == pytest.approx(0.24)
    assert state.raw_score == pytest.approx(0.2316)
    assert state.metadata == {
        "source": "tt_discover_denoising_magic_v2",
        "problem_type": "denoising_pancreas",
        "mse": 0.2316,
        "poisson": 0.0370,
    }
    assert program.code == MAGIC_FUNC
    assert program.metrics["validity"] == pytest.approx(1.0)
    assert program.metrics["correctness"] == pytest.approx(1.0)
    assert program.metrics["raw_score"] == pytest.approx(0.2316)
    assert program.metrics["reward"] == pytest.approx(1.0 / 0.2316)
    assert "combined_score" not in program.metrics
    assert program.metadata["tt_bootstrap"] is True
    assert gym.database.get_best_program() is None
    assert program.metadata["tt_discover_denoising_initial"] is True


def test_ahc_prompt_constants_match_vendored_upstream():
    local_ahc = _load_module(
        "ahc_prompt_local_constants",
        ROOT / "openevolve_adapted" / "examples" / "ahc" / "prompt.py",
    )
    upstream_ahc = _load_module(
        "ahc_prompt_upstream_constants",
        reference_root() / "examples" / "ahc" / "prompt.py",
    )

    assert local_ahc.AHC039_BEST_CODE == upstream_ahc.AHC039_BEST_CODE
    assert local_ahc.AHC039_BEST_CODE_VALUE == pytest.approx(upstream_ahc.AHC039_BEST_CODE_VALUE)


@pytest.mark.parametrize(
    ("problem_type", "raw_score", "expected_reward"),
    [
        ("ahc039", 4000.0, 4000.0 / 1500.0),
        ("ahc058", 4000.0, 4000.0 / (1500.0 * 2000.0)),
        ("unknown", 4000.0, 4000.0 / 1500.0),
    ],
)
@pytest.mark.parametrize(
    ("module_name", "module_path"),
    [
        ("worker", ROOT / "openevolve_adapted" / "examples" / "ahc" / "evaluators" / "_evaluator_worker.py"),
        ("modular", ROOT / "openevolve_adapted" / "examples" / "ahc" / "evaluators" / "evaluator_modular.py"),
    ],
)
def test_ahc_evaluator_reward_scale_matches_upstream(
    module_name: str,
    module_path: Path,
    problem_type: str,
    raw_score: float,
    expected_reward: float,
):
    evaluator = _load_module(
        f"ahc_evaluator_{module_name}_reward_scale_{problem_type}",
        module_path,
    )

    assert evaluator._ahc_reward(problem_type, raw_score) == pytest.approx(expected_reward)


@pytest.mark.parametrize(
    ("profile", "initial_program", "problem_type", "expected_value"),
    [
        ("ahc039", "initial_program_ahc039.cpp", "ahc039", 3755.4),
        ("ahc058", "initial_program_ahc058.cpp", "ahc058", 0.0),
    ],
)
def test_ahc_config_drives_upstream_initial_initialize_without_seed_evaluation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    profile: str,
    initial_program: str,
    problem_type: str,
    expected_value: float,
):
    async def _forbidden_initial_eval(self):
        raise AssertionError("AHC upstream initial path must not evaluate the local initial program")

    monkeypatch.setattr(SingleTaskEvolvingGym, "_evaluate_initial_program_async", _forbidden_initial_eval)

    config = Config.from_yaml(PROFILE_CONFIGS[profile])
    gym = SingleTaskEvolvingGym(
        initial_program_path=str(
            ROOT / "openevolve_adapted" / "examples" / "ahc" / "initial_programs" / initial_program
        ),
        evaluation_file=str(
            ROOT / "openevolve_adapted" / "examples" / "ahc" / "evaluators" / "evaluator_modular.py"
        ),
        config=config,
        max_concurrent_evaluations=1,
        log_prompts=False,
        evolving_gym_mode="tt_discover",
        reward_process_type="task_reward",
        tt_state_sampler_path=str(tmp_path / f"{profile}_sampler.json"),
    )

    assert gym._ahc_upstream_initial_mode() is True
    assert gym._tt_initial_state_code_source() == "tt_discover_ahc_initial"
    asyncio.run(gym.initialize())

    assert len(gym.database.programs) == 1
    program = next(iter(gym.database.programs.values()))
    state = gym._tt_sampler.iter_states()[0]

    assert state.program_id == program.id
    assert state.timestep == -1
    assert state.construction is None
    assert state.parent_values == []
    assert state.value == pytest.approx(expected_value)
    assert state.raw_score == pytest.approx(expected_value)
    assert state.metadata["source"] == "tt_discover_ahc_initial"
    assert state.metadata["tt_discover_ahc_initial"] is True
    assert state.metadata["problem_type"] == problem_type
    assert program.metadata["tt_discover_ahc_initial"] is True
    assert program.metadata["problem_type"] == problem_type
    assert program.metrics["validity"] == pytest.approx(0.0)
    assert program.metrics["correctness"] == pytest.approx(0.0)
    assert program.metrics["raw_score"] == pytest.approx(expected_value)
    assert "combined_score" not in program.metrics
    assert program.metadata["tt_bootstrap"] is True
    assert gym.database.get_best_program() is None
    if problem_type == "ahc039":
        upstream_ahc = _load_module(
            "ahc_prompt_packaged_initial_ahc039",
            OPENEVOLVE_ROOT / "examples" / "ahc" / "prompt.py",
        )
        assert state.code == upstream_ahc.AHC039_BEST_CODE
        assert program.code == upstream_ahc.AHC039_BEST_CODE
        assert "EVOLVE-BLOCK" not in state.code
        assert program.metrics["reward"] == pytest.approx(expected_value / 1500.0)
    else:
        assert state.code == ""
        assert program.code == ""
        assert program.metrics["reward"] == pytest.approx(0.0)
        from openevolve_adapted.examples.ahc import prompt_builder

        monkeypatch.setattr(prompt_builder, "read_prompt", lambda: "AHC058 test problem")
        rendered = prompt_builder.build_ahc058_prompt(
            PromptBuilderContext(
                task="ahc058",
                problem_type="ahc058",
                language="cpp",
                tt_state=state,
                tt_target_metric=6_500_000,
                tt_optimize_mode="maximize",
                template_variables={"PROBLEM_TYPE": "ahc058"},
            )
        )
        assert "Current performance (higher is better): 0.000000" in rendered
        assert "No previous code available." in rendered
        assert "Here is the last code we ran:" not in rendered


@pytest.mark.parametrize("problem_type", ["ahc039", "ahc058"])
def test_ahc_upstream_initial_fails_when_sampler_empty_but_ledger_nonempty(
    tmp_path: Path,
    problem_type: str,
):
    gym = object.__new__(SingleTaskEvolvingGym)
    gym.config = SimpleNamespace(
        template_variables={
            "PROBLEM_TYPE": problem_type,
            "tt_discover_initial_state": "upstream_ahc",
        },
        language="cpp",
    )
    gym.evolving_gym_mode = "tt_discover"
    gym.database = SimpleNamespace(programs={"old-program": object()})
    gym._tt_sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(tmp_path / f"{problem_type}_sampler_missing.json"),
            batch_size=1,
            initial_state_code_source="tt_discover_ahc_initial",
        )
    )

    with pytest.raises(ValueError, match="non-empty ProgramDatabase"):
        SingleTaskEvolvingGym._initialize_ahc_upstream_initial(gym)


@pytest.mark.parametrize(
    ("problem_type", "program_code", "value"),
    [
        ("ahc039", None, 3755.4),
        ("ahc058", "", 0.0),
    ],
)
def test_ahc_upstream_initial_resume_reuses_existing_state(
    tmp_path: Path,
    problem_type: str,
    program_code: str | None,
    value: float,
):
    if problem_type == "ahc039":
        upstream_ahc = _load_module(
            "ahc_prompt_resume_ahc039",
            OPENEVOLVE_ROOT / "examples" / "ahc" / "prompt.py",
        )
        program_code = upstream_ahc.AHC039_BEST_CODE

    assert program_code is not None
    database = ProgramDatabase(Config().database)
    program = Program(
        id=f"synthetic-{problem_type}",
        code=program_code,
        language="cpp",
        metrics={
            "combined_score": value,
            "validity": 0.0,
            "correctness": 0.0,
            "raw_score": value,
            "reward": value / 1500.0 if problem_type == "ahc039" else 0.0,
        },
        metadata={"tt_discover_ahc_initial": True, "problem_type": problem_type},
    )
    database.add(program, iteration=0)
    sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(tmp_path / f"{problem_type}_sampler_resume.json"),
            batch_size=1,
            initial_state_code_source="tt_discover_ahc_initial",
        )
    )
    sampler.add_initial_states(
        [
            TTState(
                id="root",
                program_id=program.id,
                timestep=-1,
                code=program_code,
                construction=None,
                value=value,
                raw_score=value,
                parent_values=[],
                metadata={"tt_discover_ahc_initial": True, "problem_type": problem_type},
            )
        ],
        save=True,
    )

    gym = object.__new__(SingleTaskEvolvingGym)
    gym.config = SimpleNamespace(
        template_variables={
            "PROBLEM_TYPE": problem_type,
            "tt_discover_initial_state": "upstream_ahc",
        },
        language="cpp",
    )
    gym.evolving_gym_mode = "tt_discover"
    gym.database = database
    gym._tt_sampler = sampler

    SingleTaskEvolvingGym._initialize_ahc_upstream_initial(gym)

    assert sampler.iter_states()[0].program_id == program.id


def test_ahc_success_child_uses_empty_construction_and_step_zero(tmp_path: Path):
    gym = object.__new__(SingleTaskEvolvingGym)
    gym.config = SimpleNamespace(
        prompt=SimpleNamespace(builder_ref="openevolve_adapted.examples.ahc.prompt_builder:build_ahc039_prompt"),
        template_variables={"PROBLEM_TYPE": "ahc039"},
    )
    gym._tt_sampler = TTStateSampler(TTSamplerConfig(file_path=str(tmp_path / "ahc_child_sampler.json")))
    gym.database = SimpleNamespace(programs={"root-program": object(), "child-program": object()})
    gym.tt_optimize_mode = "maximize"
    parent = TTState(
        id="root-state",
        program_id="root-program",
        timestep=-1,
        value=3755.4,
        raw_score=3755.4,
        code="int main() { return 0; }\n",
        construction=None,
        parent_values=[],
        metadata={"tt_discover_ahc_initial": True, "problem_type": "ahc039"},
    )
    gym._tt_sampler.add_initial_state(parent, save=False)
    child_program = Program(
        id="child-program",
        code="int main() { return 1; }\n",
        language="cpp",
        metrics={"raw_score": 4000.0},
    )

    SingleTaskEvolvingGym._tt_update_from_result(
        gym,
        {"state_id": parent.id},
        child_program,
        {"raw_score": 4000.0, "correctness": 1.0},
        {"program_output": "accepted"},
    )

    child = next(state for state in gym._tt_sampler.iter_states() if state.program_id == "child-program")
    assert child.timestep == 0
    assert child.construction == []
    assert child.parent_values[0] == pytest.approx(3755.4)
    assert child.metadata["problem_type"] == "ahc039"


@pytest.mark.parametrize(
    ("problem_type", "builder_name", "target"),
    [
        ("trimul", "build_trimul_prompt", 1000),
        ("mla_decode_nvidia", "build_mla_decode_prompt", 1700),
    ],
)
def test_gpu_upstream_initial_prompt_renders_root_trajectory(
    problem_type: str,
    builder_name: str,
    target: int,
):
    from openevolve_adapted.examples.gpu_mode import prompt as local_gpu_prompt
    from openevolve_adapted.examples.gpu_mode import prompt_builder as local_gpu_builder

    if problem_type == "trimul":
        code = ""
        value = -1_000_000.0
        raw_score = 1_000_000.0
        prompt_prefix = local_gpu_prompt.TRIMUL_PROMPT
        prompt_suffix = local_gpu_prompt.TRIMUL_RULES_TAIL
        expected_current = "Current runtime (microseconds) (lower is better): 1000000.000000"
    else:
        code = local_gpu_prompt.MLA_DECODE_INITIAL_STATE
        value = float(local_gpu_prompt.MLA_DECODE_INITIAL_VALUE)
        raw_score = -value
        prompt_prefix = local_gpu_prompt.MLA_DECODE_PROMPT
        prompt_suffix = local_gpu_prompt.MLA_DECODE_PROMPT_END
        expected_current = f"Current runtime (microseconds) (lower is better): {-value:.6f}"

    state = TTState(
        timestep=-1,
        value=value,
        raw_score=raw_score,
        code=code,
        construction=None,
        parent_values=[],
        metadata={"tt_discover_gpu_initial": True, "problem_type": problem_type},
    )
    ctx = PromptBuilderContext(
        task=problem_type,
        problem_type=problem_type,
        language="python",
        tt_state=state,
        tt_target_metric=target,
        tt_optimize_mode="minimize",
        template_variables={"PROBLEM_TYPE": problem_type},
    )

    rendered = getattr(local_gpu_builder, builder_name)(ctx)
    expected_state_ctx = state.to_prompt(
        target,
        metric_name="runtime (microseconds)",
        maximize=False,
        language="python",
    )
    expected = f"""{prompt_prefix}

{expected_state_ctx}

{prompt_suffix}
"""

    assert rendered == expected
    assert expected_current in rendered
    assert "before and after running the code above" not in rendered
    if problem_type == "trimul":
        assert "No previous code available." in rendered
        assert "Here is the last code we ran:" not in rendered
    else:
        assert local_gpu_prompt.MLA_DECODE_INITIAL_STATE in rendered
        assert "Here is the last code we ran:" in rendered


def test_single_task_gym_validates_initial_states_after_fresh_add(tmp_path: Path):
    gym = object.__new__(SingleTaskEvolvingGym)
    gym.config = SimpleNamespace(
        prompt=SimpleNamespace(
            builder_ref="openevolve_adapted.examples.ac_inequalities.prompt_builder:build_ac1_prompt"
        ),
        template_variables={"PROBLEM_TYPE": "first_autocorrelation_inequality"},
        language="python",
    )
    gym.tt_batch_size = 1
    gym.database = SimpleNamespace(programs={})
    gym._tt_sampler = TTStateSampler(
        TTSamplerConfig(
            file_path=str(tmp_path / "sampler_fresh.json"),
            batch_size=1,
            initial_state_code_source="upstream_template",
            refresh_initial_hook=SingleTaskEvolvingGym._build_refresh_initial_hook(gym),
        )
    )

    initial_program = SimpleNamespace(id="initial-program", code="def local_initial():\n    return 0\n")
    with pytest.raises(ValueError, match="missing ledger programs"):
        gym._initialize_tt_sampler_if_needed(initial_program, {}, None)


class _PromptBatchSampler:
    """Minimal sampler double for the current execution-context interface."""

    def __init__(self, states):
        self.states = states
        self.calls = []

    def sample_batch_with_context(
        self, num_states, lineage_blocking, execution_context,
        parent_selector=None,
    ):
        self.calls.append((num_states, lineage_blocking))
        assert execution_context["rollout_id"] == 0
        assert execution_context["requested_parent_batch_size"] == num_states
        assert execution_context["selection_call_index"] == 0
        assert parent_selector is None
        picked = self.states[:num_states]
        return picked, {
            "parent_selections": [
                {
                    "state_id": state.id,
                    "program_id": state.program_id,
                    "slot": slot,
                    "selection_batch_id": execution_context["selection_batch_id"],
                    "parent_selection_id": f"{execution_context['selection_batch_id']}:slot_{slot}",
                }
                for slot, state in enumerate(picked)
            ],
        }


def test_problem_generator_batch_uses_sample_batch_with_context_for_single_parent():
    dummy_sampler = _PromptBatchSampler([TTState(id="state-1", program_id="program-1")])
    gym = object.__new__(SingleTaskEvolvingGym)
    gym.evolving_gym_mode = "tt_discover"
    gym.tt_lineage_blocking = True
    gym._tt_sampler = dummy_sampler
    gym.config = SimpleNamespace(prompt=SimpleNamespace(builder_ref="builder"))
    gym._resolve_parent_from_tt_state = lambda state: (SimpleNamespace(id="program-1"), [])
    gym._build_problem_from_parent = lambda parent, inspirations, tt_state: (
        {"system": None, "user": "prompt"},
        parent,
        {"state_id": tt_state.id},
    )
    gym.begin_tt_execution_rollout(rollout_id=0, requested_parent_batch_size=1)

    outputs = SingleTaskEvolvingGym.problem_generator_batch(gym, 1)

    assert dummy_sampler.calls == [(1, True)]
    assert outputs[0][2] == {"state_id": "state-1"}
    selected = gym._tt_execution.selected_context_for_state("state-1")
    assert selected["selected_program_id"] == "program-1"
    assert selected["selector_slot"] == 0


def test_problem_generator_batch_builder_path_returns_stateful_full_batch():
    gym = object.__new__(SingleTaskEvolvingGym)
    gym.evolving_gym_mode = "tt_discover"
    gym.tt_lineage_blocking = True
    gym._tt_sampler = _PromptBatchSampler([
        TTState(id=f"state-{idx}", program_id=f"program-{idx}") for idx in range(8)
    ])
    gym.config = SimpleNamespace(prompt=SimpleNamespace(builder_ref="builder"))
    gym._resolve_parent_from_tt_state = lambda state: (SimpleNamespace(id=state.program_id), [])
    gym._build_problem_from_parent = lambda parent, inspirations, tt_state: (
        {"system": None, "user": parent.id},
        parent,
        {"state_id": tt_state.id},
    )
    gym.begin_tt_execution_rollout(rollout_id=0, requested_parent_batch_size=8)

    outputs = SingleTaskEvolvingGym.problem_generator_batch(gym, 8)

    assert len(outputs) == 8
    assert [item[2]["state_id"] for item in outputs] == [f"state-{idx}" for idx in range(8)]
    assert len(gym._tt_execution.selection_rows()) == 8


def test_problem_generator_batch_preserves_legacy_fallback_when_builder_ref_is_none():
    calls = []
    gym = object.__new__(SingleTaskEvolvingGym)
    gym.evolving_gym_mode = "tt_discover"
    gym.tt_lineage_blocking = True
    gym._tt_sampler = _PromptBatchSampler([])
    gym.config = SimpleNamespace(prompt=SimpleNamespace(builder_ref=None, num_inspiration_programs=0))
    gym.database = SimpleNamespace(
        sample=lambda _n: (calls.append("fallback") or SimpleNamespace(id="fallback-program"), [])
    )
    gym._build_problem_from_parent = lambda parent, inspirations, tt_state: (
        {"system": None, "user": "fallback"},
        parent,
        None,
    )
    gym.begin_tt_execution_rollout(rollout_id=0, requested_parent_batch_size=1)

    outputs = SingleTaskEvolvingGym.problem_generator_batch(gym, 1)

    assert calls == ["fallback"]
    assert outputs[0][1].id == "fallback-program"


def test_problem_generator_batch_builder_path_fails_without_tt_states():
    gym = object.__new__(SingleTaskEvolvingGym)
    gym.evolving_gym_mode = "tt_discover"
    gym.tt_lineage_blocking = True
    gym._tt_sampler = _PromptBatchSampler([])
    gym.config = SimpleNamespace(prompt=SimpleNamespace(builder_ref="builder"))
    gym.begin_tt_execution_rollout(rollout_id=0, requested_parent_batch_size=1)

    with pytest.raises(ValueError, match="No database fallback is allowed for builder_ref tasks"):
        SingleTaskEvolvingGym.problem_generator_batch(gym, 1)
