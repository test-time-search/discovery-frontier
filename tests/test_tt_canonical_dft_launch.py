from __future__ import annotations

import ast
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "hpc_bash" / "tt_submit_helpers.sh"


def _find_usable_bash() -> str | None:
    candidates = [
        shutil.which("bash"),
        r"C:\Program Files\Git\bin\bash.exe",
        r"C:\Program Files\Git\usr\bin\bash.exe",
    ]
    for candidate in candidates:
        if not candidate or not Path(candidate).is_file():
            continue
        try:
            probe = subprocess.run(
                [candidate, "--version"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if probe.returncode == 0:
            return candidate
    return None


BASH = _find_usable_bash()


def _load_slime_lambda_policy_validator():
    path = ROOT / "slime" / "utils" / "arguments.py"
    module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    function = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_validate_allocation_lambda_policy_json"
    )
    namespace = {"Any": Any, "json": json, "math": math}
    exec(
        compile(
            ast.Module(body=[function], type_ignores=[]),
            filename=str(path),
            mode="exec",
        ),
        namespace,
    )
    return namespace["_validate_allocation_lambda_policy_json"]


def _load_execution_evidence_v2_validator():
    path = ROOT / "slime" / "utils" / "arguments.py"
    module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    function = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_validate_tt_execution_evidence_v2_args"
    )
    namespace: dict[str, Any] = {}
    exec(
        compile(
            ast.Module(body=[function], type_ignores=[]),
            filename=str(path),
            mode="exec",
        ),
        namespace,
    )
    return namespace["_validate_tt_execution_evidence_v2_args"]


@pytest.mark.parametrize(
    "policy_type",
    ("centered_sigmoid_v1", "reverse_centered_sigmoid_v1"),
)
def test_slime_accepts_only_fixed_parameterless_policy_schema(
    policy_type: str,
) -> None:
    validate = _load_slime_lambda_policy_validator()

    assert validate(f'{{"type":"{policy_type}"}}') == {"type": policy_type}
    for extra_field in ('"midpoint":0.5', '"steepness":12', '"value":0.5'):
        with pytest.raises(ValueError, match="invalid policy schema"):
            validate(f'{{"type":"{policy_type}",{extra_field}}}')


def test_slime_accepts_explicit_reverse_linear_policy() -> None:
    validate = _load_slime_lambda_policy_validator()

    assert validate(
        '{"type":"linear_progress","start":1.0,"end":0.0}'
    ) == {"type": "linear_progress", "start": 1.0, "end": 0.0}


def test_execution_evidence_v2_argument_contract_is_explicit_and_fail_closed() -> None:
    validate = _load_execution_evidence_v2_validator()
    disabled = SimpleNamespace(tt_execution_evidence_v2_enabled=False)
    assert validate(disabled) is None
    valid = SimpleNamespace(
        tt_execution_evidence_v2_enabled=True,
        tt_batch_audit_enabled=False,
        tt_parent_selector="dft",
        evolving_gym_mode="tt_discover",
        num_rollout=50,
        partial_rollout=False,
    )
    assert validate(valid) is None
    valid_puct = SimpleNamespace(**vars(valid))
    valid_puct.tt_parent_selector = "puct_no_lineage"
    assert validate(valid_puct) is None
    for field, value, expected in (
        ("tt_batch_audit_enabled", True, "Legacy evidence writing is retired"),
        ("tt_parent_selector", "lc_ftba", "supported canonical"),
        ("evolving_gym_mode", "classic", "requires --evolving-gym-mode"),
        ("num_rollout", None, "positive"),
        ("partial_rollout", True, "incompatible"),
    ):
        invalid = SimpleNamespace(**vars(valid))
        setattr(invalid, field, value)
        with pytest.raises(ValueError, match=expected):
            validate(invalid)


def test_yaml_export_accepts_task_owned_experiment_identity(tmp_path: Path) -> None:
    config = tmp_path / "task.yaml"
    config.write_text(
        "EXPERIMENT_SHORT_NAME: erdos\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "config" / "yaml_to_shell_exports.py"), str(config)],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "export EXPERIMENT_SHORT_NAME=erdos" in result.stdout


def test_general_launcher_forwards_canonical_dft_flags() -> None:
    launcher = (ROOT / "scripts" / "tt_train.sh").read_text(
        encoding="utf-8"
    )
    assert '--tt-dft-r-target "${TT_DFT_R_TARGET}"' in launcher
    assert '--tt-allocation-type "${TT_ALLOCATION_TYPE}"' in launcher
    assert '--tt-lc-lambda "${TT_LC_LAMBDA}"' in launcher
    assert (
        '--tt-allocation-lambda-policy-json "${TT_ALLOCATION_LAMBDA_POLICY_JSON}"'
        in launcher
    )
    assert '--tt-dft-frontier-prior-c "${TT_DFT_FRONTIER_PRIOR_C}"' in launcher
    assert (
        '--tt-dft-candidate-pool-multiplier'
        not in launcher
    )


def test_runtime_chain_keeps_dft_r_target_separate_from_sampling_count() -> None:
    arguments = (ROOT / "slime" / "utils" / "arguments.py").read_text(encoding="utf-8")
    data_source = (ROOT / "slime" / "rollout" / "data_source.py").read_text(
        encoding="utf-8"
    )
    rollout = (ROOT / "slime" / "rollout" / "sglang_rollout.py").read_text(
        encoding="utf-8"
    )
    gym = (
        ROOT / "openevolve_adapted" / "openevolve" / "evolving_gym" / "single_task_gym.py"
    ).read_text(encoding="utf-8")
    sampler = (
        ROOT / "openevolve_adapted" / "openevolve" / "evolving_gym" / "tt_sampler.py"
    ).read_text(encoding="utf-8")
    assert 'parser.add_argument("--tt-dft-r-target", type=int, default=None)' in arguments
    assert '"--tt-execution-evidence-v2-enabled"' in arguments
    assert '"tt_execution_evidence_v2_enabled",' in data_source
    assert "Legacy evidence writing is retired" in arguments
    assert "requires a supported canonical" in arguments
    assert '{"dft", "puct_hard_lineage", "puct_no_lineage", "lc_puct"}' in arguments
    assert "requires an explicit positive" in arguments
    assert "incompatible with \"" in arguments
    assert '"--partial-rollout in the per-rollout evidence layout."' in arguments
    assert 'tt_dft_r_target=getattr(args, "tt_dft_r_target", None)' in data_source
    assert 'tt_allocation_type=getattr(args, "tt_allocation_type", None)' in data_source
    assert 'tt_lc_lambda=getattr(args, "tt_lc_lambda", None)' in data_source
    assert 'args, "tt_allocation_lambda_policy_json", None' in data_source
    assert 'tt_total_rollouts=getattr(args, "num_rollout", None)' in data_source
    assert "tt_allocation_type: Optional[str] = None" in gym
    assert "tt_lc_lambda: Optional[float] = None" in gym
    assert "tt_allocation_lambda_policy_json: Optional[str] = None" in gym
    assert "tt_total_rollouts: Optional[int] = None" in gym
    assert "allocation_type=self.tt_allocation_type" in gym
    assert "dft_r_target=self.tt_dft_r_target" in gym
    assert "r_target = self.cfg.dft_r_target" in sampler
    assert 'sampling_count = audit_context.get("expected_rollouts_per_parent")' in sampler
    assert "dft requires --tt-batch-audit-enabled" not in arguments
    assert "def begin_tt_execution_rollout(" in data_source
    assert "self.gym.begin_tt_execution_rollout(" in data_source
    assert "def build_tt_execution_sample_metadata(" in data_source
    assert "return self.gym.build_tt_execution_sample_metadata(" in data_source
    assert 'if getattr(data_source, "evolving_gym_manager", None):' in rollout
    assert "evolving_gym_manager.begin_tt_execution_rollout(rollout_id)" in rollout
    assert "gym.flush_tt_sampler_execution(rollout_id)" in rollout
    assert "gym.abort_tt_execution_rollout(" in rollout
    assert (
        'if getattr(args, "tt_batch_audit_enabled", False) and getattr(data_source, '
        '"evolving_gym_manager", None):'
        not in rollout
    )


def test_legacy_submit_helper_is_removed() -> None:
    assert not HELPER.exists()


def test_resolved_launch_cli_exposes_formal_submit_command() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "tools.tt_launch", "--help"],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "{dry-run,resolve,execute,submit,resume}" in result.stdout
    resolve_help = subprocess.run(
        [sys.executable, "-m", "tools.tt_launch", "resolve", "--help"],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    assert resolve_help.returncode == 0, resolve_help.stderr
    assert "--method METHOD" in resolve_help.stdout
    launch_sources = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted((ROOT / "tools" / "tt_launch").glob("*.py"))
    )
    assert "sbatch" in launch_sources


def test_run_sh_is_resolved_only_and_requires_launch_provenance() -> None:
    run_script = (ROOT / "run.sh").read_text(encoding="utf-8")
    launcher = (ROOT / "scripts" / "tt_train.sh").read_text(
        encoding="utf-8"
    )
    assert "run.sh only accepts a validated resolved-launch payload" in run_script
    assert (
        "--tt-parent-selector=dft|"
        "--tt-parent-selector=puct_hard_lineage|"
        "--tt-parent-selector=puct_no_lineage"
    ) in launcher
    assert 'if [ "${TT_LAUNCH_FAMILY:-}" != "tt_launch_v1" ]' in run_script
    assert "TT_LAUNCH_PAYLOAD_HASH" in run_script


def test_slurm_dispatches_resolved_payload_without_legacy_yaml_entrypoint() -> None:
    slurm = (ROOT / "hpc_bash" / "submit_tt.slurm").read_text(encoding="utf-8")
    assert 'if [ "$#" -ne 2 ] || [ "$1" != "--payload" ]' in slurm
    assert '[[ "$PAYLOAD_PATH" != /* ]]' in slurm
    assert 'export PYTHONPATH="$BASE_DIR:$BASE_DIR/openevolve_adapted:${BRIDGE_MEGATRON_DIR}"' in slurm
    assert 'python3 -m tools.tt_launch execute --payload "${PAYLOAD_PATH}"' in slurm
    assert "EXPERIMENT_CONFIG" not in slurm
    assert "run_tt.sh --config" not in slurm
    assert "scontrol update" not in slurm


@pytest.mark.skipif(BASH is None, reason="Bash is unavailable")
@pytest.mark.parametrize(
    "args",
    (
        (),
        ("--payload", "relative.json"),
        ("--payload", "/tmp/one.json", "--payload", "/tmp/two.json"),
        ("--unknown", "/tmp/payload.json"),
        ("--payload", "/tmp/payload.json", "extra"),
        ("--payload", "/tmp/tt-launch-definitely-missing-payload.json"),
    ),
)
def test_slurm_rejects_invalid_payload_arguments(args: tuple[str, ...]) -> None:
    result = subprocess.run(
        [str(BASH), str(ROOT / "hpc_bash" / "submit_tt.slurm"), *args],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    assert result.returncode == 2
