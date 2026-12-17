"""CPU-only checks of the opt-in evidence gate and real driver stop ordering."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from slime.utils.bridge060_runtime import enabled as bridge060_enabled
from slime.utils.training_acceptance import enabled


ROOT = Path(__file__).resolve().parents[1]
QWEN38_ENV = {"BRIDGE060_QWEN38_IPC_PRIVATE_POOL": "1"}


@pytest.mark.parametrize("value", [None, "0", 1, True])
def test_qwen38_without_exact_frozen_opt_in_remains_disabled(monkeypatch, value):
    monkeypatch.setenv("TT_TRAINING_ACCEPTANCE", "1")
    env = {**QWEN38_ENV, "TT_TRAINING_ACCEPTANCE": value}
    assert not enabled(SimpleNamespace(train_env_vars=env))
    assert not enabled(SimpleNamespace())


def test_qwen38_acceptance_does_not_select_bridge_runtime():
    args = SimpleNamespace(train_env_vars={**QWEN38_ENV, "TT_TRAINING_ACCEPTANCE": "1"})
    assert enabled(args)
    assert not bridge060_enabled(args)


def test_existing_8b_bridge_acceptance_is_unchanged():
    args = SimpleNamespace(train_env_vars={"TT_BRIDGE060_RUNTIME": "1"})
    assert bridge060_enabled(args) and enabled(args)
    args.train_env_vars["TT_TRAINING_ACCEPTANCE"] = "0"
    assert enabled(args)


def _checkpoint_tail():
    """Execute the production post-training statements without importing Ray."""
    tree = ast.parse((ROOT / "train.py").read_text())
    rollout_loop = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name)
        and node.target.id == "rollout_id"
    )
    start = next(
        index for index, node in enumerate(rollout_loop.body)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "manifest_path" for target in node.targets)
    )
    stops = [
        index for index, node in enumerate(rollout_loop.body)
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name)
        and node.test.id == "checkpoint_stop"
    ]
    assert len(stops) == 2
    receiver_gate = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "receiver_acceptance" for target in node.targets)
    )
    loop = ast.For(
        target=ast.Name(id="rollout_id", ctx=ast.Store()),
        iter=ast.List(elts=[ast.Constant(0)], ctx=ast.Load()),
        body=rollout_loop.body[start:stops[-1] + 1], orelse=[],
    )
    return compile(ast.fix_missing_locations(ast.Module(body=[receiver_gate, loop], type_ignores=[])), "train.py", "exec")


@pytest.mark.parametrize("actor_env,expects_sync", [
    (QWEN38_ENV, False),
    ({**QWEN38_ENV, "TT_TRAINING_ACCEPTANCE": "1"}, True),
    ({"TT_BRIDGE060_RUNTIME": "1"}, True),
])
def test_actual_checkpoint_stop_tail_syncs_before_pause_only_when_enabled(actor_env, expects_sync):
    events = []
    args = SimpleNamespace(
        train_env_vars=actor_env, save_interval=1, num_rollout=50,
        tt_checkpoint_stop_after=1, tt_gpu_phased_verifier=False,
        offload_rollout=True, debug_train_only=False,
    )

    def event(name, result=None):
        def record(*_args, **_kwargs):
            events.append(name)
            return result
        return record

    def remote(name):
        return SimpleNamespace(remote=event(name))

    def receiver_proof(_args, _responses, *, stage, previous, elapsed):
        assert stage == "after_rollout_0" and previous == "initial-checksums"
        events.append("receiver_proof")
        return "updated-checksums"

    namespace = {
        "args": args, "num_rollout_per_epoch": None,
        "should_run_periodic_action": lambda *_args: True,
        "save": event("save", "committed-manifest"),
        "offload_train": event("offload_train"),
        "training_acceptance_enabled": enabled,
        "_record_tt_checkpoint_pause": event("pause"),
        "actor_model": SimpleNamespace(update_weights=event("update_weights")),
        "rollout_manager": SimpleNamespace(
            onload_weights=remote("onload_weights"), check_weights=remote("checksum_rpc"),
            onload_kv=remote("onload_kv"),
        ),
        "ray": SimpleNamespace(get=lambda value, **_kwargs: value),
        "time": SimpleNamespace(monotonic=lambda: 0.0),
        "receiver_checksum_proof": receiver_proof,
        "receiver_before": "initial-checksums",
    }
    exec(_checkpoint_tail(), namespace)
    expected = ["save", "offload_train"]
    if expects_sync:
        expected += ["onload_weights", "update_weights", "checksum_rpc", "receiver_proof", "onload_kv"]
    assert events == [*expected, "pause"]


def test_evidence_hooks_use_opt_in_but_runtime_cleanup_remains_separate():
    train_source = (ROOT / "train.py").read_text()
    # The initial sync and the post-update checksums share the serving-receiver gate.
    tree = ast.parse(train_source)
    guarded_stages = {
        ast.unparse(kw.value)
        for condition in ast.walk(tree) if isinstance(condition, ast.If)
        and isinstance(condition.test, ast.Name) and condition.test.id == "receiver_acceptance"
        for body in condition.body for call in ast.walk(body) if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name) and call.func.id == "receiver_checksum_proof"
        for kw in call.keywords if kw.arg == "stage"
    }
    assert guarded_stages == {"'initial_sync'", "f'after_rollout_{rollout_id}'"}
    assert "bounded_bridge_cleanup = bridge060_enabled(args)" in train_source
    model_source = (ROOT / "slime/backends/megatron_utils/model.py").read_text()
    assert "if training_acceptance_enabled(args):" in model_source
    rollout_source = (ROOT / "slime/ray/rollout.py").read_text()
    assert "if training_acceptance_enabled(args) and not args.debug_train_only:" in rollout_source
    assert 'env_vars["SLIME_BRIDGE060_TMS_PRELOAD"] = "1" if enabled(args) else "0"' in rollout_source
