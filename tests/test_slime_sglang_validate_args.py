from __future__ import annotations

import ast
import argparse
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
ARGUMENTS_SOURCE = ROOT / "slime" / "backends" / "sglang_utils" / "arguments.py"


class _PinnedServerArgs:
    @staticmethod
    def add_cli_args(parser):
        parser.add_argument("--dp-size", "--data-parallel-size", type=int, default=1)
        parser.add_argument("--pp-size", "--pipeline-parallel-size", type=int, default=1)
        parser.add_argument("--ep-size", "--expert-parallel-size", type=int, default=1)


def _load_argument_functions():
    tree = ast.parse(
        ARGUMENTS_SOURCE.read_text(encoding="utf-8"),
        filename=str(ARGUMENTS_SOURCE),
    )
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name
        in {"add_sglang_router_arguments", "add_sglang_arguments", "validate_args"}
    ]
    namespace: dict[str, object] = {"ServerArgs": _PinnedServerArgs}
    exec(
        compile(
            ast.Module(body=functions, type_ignores=[]),
            filename=str(ARGUMENTS_SOURCE),
            mode="exec",
        ),
        namespace,
    )
    return namespace["add_sglang_arguments"], namespace["validate_args"]


def _base_args(**values):
    defaults = {
        "rollout_num_gpus_per_engine": 4,
        "sglang_enable_dp_attention": False,
        "sglang_router_ip": None,
    }
    defaults.update(values)
    return SimpleNamespace(**defaults)


def test_validate_args_accepts_current_sglang_parallel_size_defaults():
    add_arguments, validate = _load_argument_functions()
    parser = add_arguments(argparse.ArgumentParser())
    args = parser.parse_args([])
    args.rollout_num_gpus_per_engine = 4
    args.sglang_enable_dp_attention = False

    validate(args)

    assert args.sglang_dp_size == 1
    assert args.sglang_pp_size == 1
    assert args.sglang_ep_size == 1
    assert args.sglang_tp_size == 4


def test_validate_args_accepts_current_sglang_parallel_size_aliases():
    add_arguments, validate = _load_argument_functions()
    parser = add_arguments(argparse.ArgumentParser())
    args = parser.parse_args(
        [
            "--sglang-data-parallel-size",
            "1",
            "--sglang-pipeline-parallel-size",
            "2",
            "--sglang-expert-parallel-size",
            "1",
        ]
    )
    args.rollout_num_gpus_per_engine = 4
    args.sglang_enable_dp_attention = False

    validate(args)

    assert args.sglang_dp_size == 1
    assert args.sglang_pp_size == 2
    assert args.sglang_ep_size == 1
    assert args.sglang_tp_size == 2
    assert not hasattr(args, "sglang_data_parallel_size")
    assert not hasattr(args, "sglang_pipeline_parallel_size")
    assert not hasattr(args, "sglang_expert_parallel_size")


def test_validate_args_keeps_legacy_sglang_parallel_size_compatibility():
    _, validate = _load_argument_functions()
    args = _base_args(
        sglang_data_parallel_size=1,
        sglang_pipeline_parallel_size=2,
        sglang_expert_parallel_size=1,
    )

    validate(args)

    assert args.sglang_dp_size == 1
    assert args.sglang_pp_size == 2
    assert args.sglang_ep_size == 1
    assert args.sglang_tp_size == 2


def test_validate_args_fails_closed_when_parallel_size_names_are_missing():
    _, validate = _load_argument_functions()

    with pytest.raises(AttributeError, match="sglang_data_parallel_size"):
        validate(_base_args())
