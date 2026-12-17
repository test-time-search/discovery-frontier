from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
ARGUMENTS_SOURCE = ROOT / "slime" / "utils" / "arguments.py"


def _load_hf_validate_args():
    tree = ast.parse(
        ARGUMENTS_SOURCE.read_text(encoding="utf-8"),
        filename=str(ARGUMENTS_SOURCE),
    )
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "hf_validate_args"
    )
    namespace: dict[str, object] = {}
    exec(
        compile(
            ast.Module(body=[function], type_ignores=[]),
            filename=str(ARGUMENTS_SOURCE),
            mode="exec",
        ),
        namespace,
    )
    return namespace["hf_validate_args"]


def test_hf_validate_args_accepts_megatron_019_layernorm_epsilon():
    validate = _load_hf_validate_args()

    validate(
        SimpleNamespace(layernorm_epsilon=1e-6),
        SimpleNamespace(rms_norm_eps=1e-6),
    )


def test_hf_validate_args_keeps_legacy_norm_epsilon_compatibility():
    validate = _load_hf_validate_args()

    validate(
        SimpleNamespace(norm_epsilon=1e-6),
        SimpleNamespace(rms_norm_eps=1e-6),
    )


def test_hf_validate_args_rejects_layernorm_epsilon_mismatch():
    validate = _load_hf_validate_args()

    with pytest.raises(AssertionError, match="layernorm_epsilon 1e-05"):
        validate(
            SimpleNamespace(layernorm_epsilon=1e-5),
            SimpleNamespace(rms_norm_eps=1e-6),
        )


def test_hf_validate_args_reports_missing_epsilon_attribute():
    validate = _load_hf_validate_args()

    with pytest.raises(
        AttributeError,
        match=r"expected one of \('layernorm_epsilon', 'norm_epsilon'\)",
    ):
        validate(SimpleNamespace(), SimpleNamespace(rms_norm_eps=1e-6))


def test_hf_validate_args_reads_nested_rope_theta():
    validate = _load_hf_validate_args()

    validate(
        SimpleNamespace(rotary_base=10_000_000),
        SimpleNamespace(
            rope_theta=1_000_000,
            rope_parameters={"rope_theta": 10_000_000},
        ),
    )


def test_hf_validate_args_rejects_nested_rope_theta_mismatch():
    validate = _load_hf_validate_args()

    with pytest.raises(AssertionError, match="rope_theta in hf config 10000000"):
        validate(
            SimpleNamespace(rotary_base=1_000_000),
            SimpleNamespace(rope_parameters={"rope_theta": 10_000_000}),
        )


def test_hf_validate_args_keeps_top_level_rope_theta_fallback():
    validate = _load_hf_validate_args()

    validate(
        SimpleNamespace(rotary_base=1_000_000),
        SimpleNamespace(rope_theta=1_000_000),
    )
