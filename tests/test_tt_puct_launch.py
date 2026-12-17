from __future__ import annotations

import ast
import math
import os
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from typing import Any

import pytest

import tools.tt_launch.core as launch_core
from tools.tt_launch.core import LaunchError, build_launch_artifacts
from tools.tt_launch.method_profiles import (
    MethodProfileError,
    load_method_profile,
    method_profile_hash,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/erdos_min_overlap/qwen3_8b/erdos.yaml"
PUCT_METHODS = {
    "puct_no_lineage": ROOT / "configs/methods/puct_no_lineage.yaml",
    "puct_hard_lineage": ROOT / "configs/methods/puct_hard_lineage.yaml",
}
FIXED_ID = "00000000-0000-4000-8000-000000000011"
FIXED_RUN_TIMESTAMP = "20260819T1200Z"


@pytest.fixture(autouse=True)
def _fast_repository_revision(monkeypatch):
    monkeypatch.setattr(
        launch_core,
        "repository_revision",
        lambda _root: "a" * 40,
    )


def _build(method: Path, *, purpose: str = "smoke", evidence_enabled: bool = True):
    render = launch_core.render_config_values
    with patch.object(launch_core, "render_config_values", side_effect=lambda *a, **kw: {
        **render(*a, **kw), "TT_EVIDENCE_ENABLED": str(evidence_enabled),
    }):
        return build_launch_artifacts(
            config=CONFIG, method=method, purpose=purpose, run_label="repA",
            launch_run_id=FIXED_ID, run_timestamp_utc=FIXED_RUN_TIMESTAMP,
            source_env={"USER": "tester", "PATH": os.environ.get("PATH", "")},
        )


def _arg_values(argv: list[str], flag: str) -> list[str]:
    values: list[str] = []
    for index, token in enumerate(argv):
        if token == flag:
            values.append(argv[index + 1])
        elif token.startswith(flag + "="):
            values.append(token.split("=", 1)[1])
    return values


@pytest.mark.parametrize(
    ("method_id", "allocation_type", "lineage_policy", "profile_hash"),
    (
        (
            "puct_no_lineage",
            "ranked_topk",
            "none",
            "78599637666f79e9fc04dcf2aec64cd1fc5df7dacbc10ba85d06fe0167174e0a",
        ),
        (
            "puct_hard_lineage",
            "ranked_greedy_hard_lineage",
            "historical_self_ancestor_descendant_exclusion_v1",
            "e94e5f08c97ff5d7365cd717c600dbd1a25475424e94889ec2d658b973372a5c",
        ),
    ),
)
def test_v5_puct_profiles_are_strict_and_semantically_hashed(
    method_id: str,
    allocation_type: str,
    lineage_policy: str,
    profile_hash: str,
) -> None:
    path, profile = load_method_profile(PUCT_METHODS[method_id], repository_root=ROOT)

    assert path == PUCT_METHODS[method_id].resolve()
    assert profile.schema_version == "tt_method_profile_v5"
    assert profile.is_puct is True
    assert profile.method_id == method_id
    assert profile.runtime_parent_selector == method_id
    assert profile.selector_family == "canonical_puct"
    assert profile.selector_schema_version == f"{method_id}_selector_v1"
    assert profile.formula_id == "canonical_puct_rank_prior_visit_bonus_v1"
    assert profile.quality.puct_c == 1.0
    assert profile.allocation.type == allocation_type
    assert profile.allocation.candidate_pool_policy == "full_source"
    assert profile.allocation.lineage_policy == lineage_policy
    assert method_profile_hash(profile) == profile_hash


@pytest.mark.parametrize(
    ("puct_c", "message"),
    ((".nan", "finite"), ("-1.0", "finite"), ("0.5", "requires quality.puct_c=1.0")),
)
def test_registered_puct_profiles_pin_finite_one(
    tmp_path: Path,
    puct_c: str,
    message: str,
) -> None:
    method = tmp_path / "puct.yaml"
    method.write_text(
        "schema_version: tt_method_profile_v5\n"
        "method_id: puct_no_lineage\n"
        f"quality: {{type: puct, puct_c: {puct_c}}}\n"
        "allocation:\n"
        "  type: ranked_topk\n"
        "  candidate_pool_policy: full_source\n"
        "  lineage_policy: none\n",
        encoding="utf-8",
    )

    with pytest.raises(MethodProfileError, match=message):
        load_method_profile(method, repository_root=tmp_path)


@pytest.mark.parametrize(
    "extra",
    (
        "quality:\n  type: puct\n  puct_c: 1.0\n  r_target: 64\n"
        "allocation:\n  type: ranked_topk\n"
        "  candidate_pool_policy: full_source\n  lineage_policy: none\n",
        "quality: {type: puct, puct_c: 1.0}\n"
        "allocation:\n  type: ranked_topk\n"
        "  candidate_pool_policy: full_source\n  lineage_policy: none\n"
        "  candidate_pool_multiplier: 8\n",
    ),
)
def test_v5_puct_profiles_reject_dft_fields(tmp_path: Path, extra: str) -> None:
    method = tmp_path / "puct.yaml"
    method.write_text(
        "schema_version: tt_method_profile_v5\n"
        "method_id: puct_no_lineage\n"
        + extra,
        encoding="utf-8",
    )

    with pytest.raises(MethodProfileError, match="keys mismatch"):
        load_method_profile(method, repository_root=tmp_path)


@pytest.mark.parametrize("method_id", tuple(PUCT_METHODS))
def test_resolved_puct_argv_contains_no_dft_method_flags(method_id: str) -> None:
    spec, payload = _build(PUCT_METHODS[method_id])
    argv = payload["train_argv"]
    env = payload["base_job_env"]

    assert payload["invariants"]["evidence_enabled"] is True
    assert payload["sampling"]["samples_per_parent"] == 64
    assert payload["method"]["quality"] == {"type": "puct", "puct_c": 1.0}
    assert env["TT_PARENT_SELECTOR"] == method_id
    assert env["TT_PUCT_C"] == "1.0"
    assert _arg_values(argv, "--tt-parent-selector") == [method_id]
    assert _arg_values(argv, "--tt-puct-c") == ["1.0"]
    assert argv.count("--tt-execution-evidence-v2-enabled") == 1
    for flag in (
        "--tt-dft-r-target",
        "--tt-dft-frontier-prior-c",
        "--tt-dft-candidate-pool-multiplier",
        "--tt-dft-candidate-pool-policy",
        "--tt-allocation-type",
        "--tt-lc-lambda",
        "--tt-allocation-lambda-policy-json",
    ):
        assert flag not in argv
    assert not any(key.startswith("TT_DFT_") for key in env)
    assert "TT_ALLOCATION_TYPE" not in env
    assert "TT_PUCT_C" in spec["ownership_registry"]["spec_owned"]
    assert "TT_PUCT_C" not in spec["ownership_registry"]["explicitly_absent"]


@pytest.mark.parametrize("method_id", tuple(PUCT_METHODS))
def test_resolved_puct_allows_evidence_off_smoke_and_full(
    method_id: str,
) -> None:
    method = PUCT_METHODS[method_id]
    for purpose in ("smoke", "full"):
        with pytest.warns(UserWarning, match="checkpoint/resume"):
            _spec, payload = _build(method, purpose=purpose, evidence_enabled=False)
        assert payload["invariants"]["evidence_enabled"] is False
        assert "--tt-execution-evidence-v2-enabled" not in payload["train_argv"]


def _load_argument_validator(name: str):
    path = ROOT / "slime/utils/arguments.py"
    module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    function = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    namespace: dict[str, Any] = {"math": math}
    exec(
        compile(
            ast.Module(body=[function], type_ignores=[]),
            filename=str(path),
            mode="exec",
        ),
        namespace,
    )
    return namespace[name]


def test_slime_puct_argument_contract_is_explicit_and_fail_closed() -> None:
    validate = _load_argument_validator("_validate_canonical_puct_args")
    assert validate(
        SimpleNamespace(
            tt_parent_selector="puct_no_lineage",
            tt_puct_c=1.0,
            tt_allocation_type=None,
        )
    ) is None
    for selector in ("puct_no_lineage", "puct_hard_lineage"):
        for value, message in (
            (None, "requires an explicit"),
            (float("nan"), "finite"),
            (-1.0, "finite"),
        ):
            with pytest.raises(ValueError, match=message):
                validate(
                    SimpleNamespace(
                        tt_parent_selector=selector,
                        tt_puct_c=value,
                        tt_allocation_type=None,
                    )
                )
    with pytest.raises(ValueError, match="allocation-type is forbidden"):
        validate(
            SimpleNamespace(
                tt_parent_selector="puct_hard_lineage",
                tt_puct_c=1.0,
                tt_allocation_type="ranked_greedy_hard_lineage",
            )
        )
    with pytest.raises(ValueError, match="only valid"):
        validate(
            SimpleNamespace(
                tt_parent_selector="lc_ftba",
                tt_puct_c=1.0,
                tt_allocation_type=None,
            )
        )


def test_puct_parameter_chain_and_resolved_shell_gates_are_explicit() -> None:
    arguments = (ROOT / "slime/utils/arguments.py").read_text(encoding="utf-8")
    data_source = (ROOT / "slime/rollout/data_source.py").read_text(
        encoding="utf-8"
    )
    launcher = (ROOT / "scripts/tt_train.sh").read_text(encoding="utf-8")

    assert 'parser.add_argument("--tt-puct-c", type=float, default=None)' in arguments
    assert 'tt_puct_c=getattr(args, "tt_puct_c", None)' in data_source
    assert 'ROLLOUT_ARGS+=(--tt-puct-c "${TT_PUCT_C}")' in launcher
    assert "dft|puct_hard_lineage|puct_no_lineage" in launcher
    assert '[ "$TT_LAUNCH_COMPILE_ONLY" != "1" ]' in launcher
    assert "--tt-parent-selector=puct_hard_lineage" in launcher
    assert "--tt-parent-selector=puct_no_lineage" in launcher
