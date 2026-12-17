"""Exercise the actual resource normalization without importing the GPU stack."""
import ast
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest


def normalize_resources(args):
    source = Path(__file__).resolve().parents[1] / "slime/utils/arguments.py"
    function = next(node for node in ast.parse(source.read_text()).body
                    if isinstance(node, ast.FunctionDef) and node.name == "slime_validate_args")
    start = next(i for i, node in enumerate(function.body)
                 if isinstance(node, ast.If) and ast.unparse(node.test) == "args.offload")
    end = next(i for i, node in enumerate(function.body)
               if isinstance(node, ast.If) and ast.unparse(node.test) == "args.eval_function_path is None")
    program = ast.Module(body=function.body[start:end], type_ignores=[])
    exec(compile(program, str(source), "exec"), {"args": args, "logger": logging.getLogger(__name__)})


@pytest.mark.parametrize("tts, phased, pool, expected", [
    (True, True, 4, (True, False, True)),
    (True, True, None, (True, False, True)),
    (True, False, 4, (False, False, False)),
    (False, True, 4, (True, True, True)),
])
def test_phased_gpu_reuse_is_independent_of_training(tts, phased, pool, expected):
    args = SimpleNamespace(
        debug_rollout_only=tts, debug_train_only=False, tt_gpu_phased_verifier=phased,
        colocate=True, offload=False, offload_train=None, offload_rollout=None,
        actor_num_nodes=1, actor_num_gpus_per_node=4, rollout_num_gpus=pool,
        rollout_num_gpus_per_engine=2, train_memory_margin_bytes=1024, use_critic=False,
    )
    normalize_resources(args)
    assert (args.colocate, args.offload_train, args.offload_rollout) == expected
    assert args.rollout_num_gpus == args.actor_num_gpus_per_node == 4
    assert args.rollout_num_gpus_per_engine == 2
    assert args.actor_num_nodes == 1
    if tts:
        assert args.train_memory_margin_bytes == 0
