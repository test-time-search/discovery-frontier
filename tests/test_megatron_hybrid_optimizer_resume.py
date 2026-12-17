"""CPU regression for nonpersistent bucket steps overwriting restored Adam state."""

import ast
import copy
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
SOURCE = Path(__file__).resolve().parents[1] / "slime/backends/megatron_utils/checkpoint.py"


def helpers():
    tree = ast.parse(SOURCE.read_text())
    names = {
        "_load_dp_reshardable_preserving_steps", "_preserve_hybrid_optimizer_steps",
        "_hash_training_value", "_training_value_fingerprint", "_optimizer_group_proof",
        "_optimizer_step_values", "_training_state_proof_mismatches",
        "_training_state_tensor_count", "training_state_proof",
    }
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    import hashlib
    import json

    namespace = {"contextmanager": contextmanager, "partial": partial, "hashlib": hashlib, "json": json}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace


class HybridFixture:
    def __init__(self, adam):
        self.adam = adam
        self.state = {parameter: dict(state) for parameter, state in adam.state.items()}
        self.param_groups = adam.param_groups
        self.sub_optimizers = [adam]
        self.sync_calls = 0

    def _sync_hdo_state_to_sub_optimizers(self):
        self.adam.state.update(self.state)
        self.sync_calls += 1


class DistributedFixture:
    def __init__(self, inner, *, replace):
        self.optimizer = inner
        self.replace = replace

    def load_parameter_state_from_dp_reshardable(self, bucket):
        # Native precision-aware loads rebind tensors; other loads copy in place.
        for parameter, tensors in bucket.items():
            for name, tensor in tensors.items():
                if self.replace:
                    self.optimizer.state[parameter][name] = tensor
                else:
                    self.optimizer.state[parameter][name].copy_(tensor)
        return "native result"


@pytest.mark.parametrize("saved_steps", [1, 25, 50])
@pytest.mark.parametrize("replace", [False, True])
def test_real_adam_next_update_matches_uninterrupted_training(saved_steps, replace):
    parameter = torch.nn.Parameter(torch.tensor([1.25, -0.75]))
    adam = torch.optim.AdamW([parameter], lr=0.01)
    for step in range(saved_steps):
        parameter.grad = torch.tensor([0.1 + step * 0.01, -0.2])
        adam.step()
    saved = copy.deepcopy(adam.state_dict())
    resumed_parameter = torch.nn.Parameter(parameter.detach().clone())
    resumed_adam = torch.optim.AdamW([resumed_parameter], lr=0.01)
    resumed_adam.load_state_dict(saved)
    inner = HybridFixture(resumed_adam)
    wrapper = DistributedFixture(inner, replace=replace)
    namespace = helpers()
    fingerprint = namespace["_training_value_fingerprint"]
    group_proof = namespace["_optimizer_group_proof"]
    expected = fingerprint(group_proof(inner.param_groups[0], inner.state))
    bucket = {resumed_parameter: {key: value.clone() for key, value in inner.state[resumed_parameter].items()}}
    bucket[resumed_parameter]["step"] = torch.tensor(1.)  # local, NOT persisted

    with namespace["_preserve_hybrid_optimizer_steps"](wrapper):
        assert wrapper.load_parameter_state_from_dp_reshardable(bucket) == "native result"
    assert "load_parameter_state_from_dp_reshardable" not in vars(wrapper)
    assert inner.sync_calls == 1
    assert inner.state[resumed_parameter]["step"].item() == saved_steps
    assert fingerprint(group_proof(inner.param_groups[0], inner.state)) == expected
    assert resumed_adam.state[resumed_parameter] is inner.state[resumed_parameter]

    # The next actual Adam update must agree, not just the proof metadata.
    for current, optimizer in ((parameter, adam), (resumed_parameter, resumed_adam)):
        current.grad = torch.tensor([0.33, -0.17])
        optimizer.step()
    torch.testing.assert_close(resumed_parameter, parameter, rtol=0, atol=0)
    for key, value in adam.state[parameter].items():
        torch.testing.assert_close(resumed_adam.state[resumed_parameter][key], value, rtol=0, atol=0)
    # Neither a changed moment nor a changed canonical step may pass the proof.
    before = fingerprint(group_proof(inner.param_groups[0], inner.state))
    inner.state[resumed_parameter]["exp_avg"].add_(1)
    assert fingerprint(group_proof(inner.param_groups[0], inner.state)) != before
    before = fingerprint(group_proof(inner.param_groups[0], inner.state))
    inner.state[resumed_parameter]["step"].add_(1)
    assert fingerprint(group_proof(inner.param_groups[0], inner.state)) != before


@pytest.mark.parametrize("replace", [False, True])
def test_unpatched_loader_reproduces_25_to_1_overwrite(replace):
    inner = SimpleNamespace(state={"p": {"step": torch.tensor(25.)}})
    wrapper = DistributedFixture(inner, replace=replace)
    wrapper.load_parameter_state_from_dp_reshardable({"p": {"step": torch.tensor(1.)}})
    assert inner.state["p"]["step"].item() == 1


def test_context_captures_steps_after_native_group_restore_and_handles_chains():
    namespace = helpers()
    inners = [HybridFixture(SimpleNamespace(state={"p": {"step": torch.tensor(1.)}}, param_groups=[])) for _ in range(2)]
    parts = [DistributedFixture(inner, replace=True) for inner in inners]
    chain = SimpleNamespace(chained_optimizers=parts)
    with namespace["_preserve_hybrid_optimizer_steps"](chain):
        for index, part in enumerate(parts):
            # Restored during native load_state_dict, after entering our context.
            part.optimizer.state["p"]["step"] = torch.tensor(25. + index)
            part.load_parameter_state_from_dp_reshardable({"p": {"step": torch.tensor(1.)}})
    assert [inner.state["p"]["step"].item() for inner in inners] == [25., 26.]
    assert all("load_parameter_state_from_dp_reshardable" not in vars(part) for part in parts)


def test_context_restores_existing_method_on_failure_and_leaves_non_hybrid_alone():
    namespace = helpers()
    inner = SimpleNamespace(state={"p": {"step": 25}}, _sync_hdo_state_to_sub_optimizers=lambda: None)
    wrapper = SimpleNamespace(optimizer=inner)

    def fail(_):
        raise ValueError("native checkpoint failure")

    wrapper.load_parameter_state_from_dp_reshardable = fail
    with pytest.raises(ValueError, match="native checkpoint failure"):
        with namespace["_preserve_hybrid_optimizer_steps"](wrapper):
            wrapper.load_parameter_state_from_dp_reshardable({})
    assert wrapper.load_parameter_state_from_dp_reshardable is fail
    plain = SimpleNamespace(optimizer=SimpleNamespace(state={}), load_parameter_state_from_dp_reshardable=fail)
    with namespace["_preserve_hybrid_optimizer_steps"](plain):
        assert plain.load_parameter_state_from_dp_reshardable is fail
    with namespace["_preserve_hybrid_optimizer_steps"](None):
        pass


def test_preserves_scalar_steps_without_inventing_absent_steps():
    namespace = helpers()
    inner = HybridFixture(SimpleNamespace(state={"a": {"step": 25}, "b": {}}, param_groups=[]))
    part = DistributedFixture(inner, replace=True)
    with namespace["_preserve_hybrid_optimizer_steps"](part):
        part.load_parameter_state_from_dp_reshardable({"a": {"step": torch.tensor(1.)}})
    assert inner.state == {"a": {"step": 25}, "b": {}}


def test_native_checkpoint_entry_uses_context():
    tree = ast.parse(SOURCE.read_text())
    entry = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "load_checkpoint")
    guard = next(node for node in ast.walk(entry) if isinstance(node, ast.With))
    assert guard.items[0].context_expr.func.id == "_preserve_hybrid_optimizer_steps"
    assert any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
               and node.func.id == "_load_checkpoint_megatron" for node in ast.walk(guard))


@pytest.mark.parametrize("first_round,second_round", [(20, 40), (15, 30)])
def test_repeated_adam_resume_accepts_only_redundant_legacy_steps(monkeypatch, first_round, second_round):
    namespace = helpers()
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    compare = namespace["_training_state_proof_mismatches"]

    def proof(parameter, adam, count):
        wrapper = DistributedFixture(HybridFixture(adam), replace=True)
        model = SimpleNamespace(named_parameters=lambda: [("weight", parameter)])
        scheduler = SimpleNamespace(state_dict=lambda: {"num_steps": count}, num_steps=count)
        return namespace["training_state_proof"]([model], wrapper, scheduler, count - 1), wrapper

    def advance(parameter, adam, start, end):
        for step in range(start, end):
            parameter.grad = torch.tensor([0.1 + step * 0.01, -0.2])
            adam.step()

    def resume(parameter, adam, count):
        state = copy.deepcopy(adam.state_dict())
        # Megatron derives group counters from canonical per-parameter steps.
        for group in state["param_groups"]:
            group["step"] = count
        restored = torch.nn.Parameter(parameter.detach().clone())
        restored_adam = torch.optim.AdamW([restored], lr=0.01)
        restored_adam.load_state_dict(state)
        return restored, restored_adam

    parameter = torch.nn.Parameter(torch.tensor([1.25, -0.75]))
    adam = torch.optim.AdamW([parameter], lr=0.01)
    advance(parameter, adam, 0, first_round)
    first_saved, _ = proof(parameter, adam, first_round)
    parameter, adam = resume(parameter, adam, first_round)
    first_actual, wrapper = proof(parameter, adam, first_round)
    assert compare(first_actual, first_saved, wrapper) == []

    advance(parameter, adam, first_round, second_round)
    saved, _ = proof(parameter, adam, second_round)
    assert adam.param_groups[0]["step"] == first_round
    assert saved["optimizer_steps"] == [float(second_round)]
    legacy_saved = {**saved, "optimizer_steps": [float(first_round), float(second_round)]}
    legacy_before = copy.deepcopy(legacy_saved)
    restored, restored_adam = resume(parameter, adam, second_round)
    actual, wrapper = proof(restored, restored_adam, second_round)
    assert actual == saved
    assert compare(actual, legacy_saved, wrapper) == []
    assert legacy_saved == legacy_before  # Existing checkpoint proof is untouched.
    for field in ["model", "scheduler", "fixed_reference"]:
        assert field in compare({**actual, field: "changed"}, legacy_saved, wrapper)
    assert "unexpected" in compare(actual, {**legacy_saved, "unexpected": None}, wrapper)

    assert compare(actual, {**legacy_saved, "optimizer_steps": [float(first_round)]}, wrapper) == ["optimizer_steps"]
    assert compare(actual, {**legacy_saved, "optimizer_steps": [float(second_round), float(second_round + 1)]}, wrapper) == ["optimizer_steps"]
    for key in ["step", "exp_avg", "exp_avg_sq"]:
        value = restored_adam.state[restored][key].clone()
        restored_adam.state[restored][key].add_(1)
        changed, changed_wrapper = proof(restored, restored_adam, second_round)
        assert "optimizer" in compare(changed, legacy_saved, changed_wrapper)
        restored_adam.state[restored][key].copy_(value)

    advance(parameter, adam, second_round, second_round + 1)
    advance(restored, restored_adam, second_round, second_round + 1)
    torch.testing.assert_close(restored, parameter, rtol=0, atol=0)
    for key, value in adam.state[parameter].items():
        torch.testing.assert_close(restored_adam.state[restored][key], value, rtol=0, atol=0)


def test_group_step_only_optimizers_still_fail_on_counter_changes():
    namespace = helpers()
    gpu = SimpleNamespace(state={}, param_groups=[{"step": 20}])
    hybrid = SimpleNamespace(state={}, param_groups=[{"step": 1}], sub_optimizers=[gpu])
    wrapper = SimpleNamespace(optimizer=hybrid)
    assert namespace["_optimizer_step_values"](hybrid) == {20.0}
    gpu.param_groups[0]["step"] = 40
    assert namespace["_optimizer_step_values"](hybrid) == {40.0}
    actual = {"optimizer": "same-moments", "optimizer_steps": [40.0]}
    saved = {"optimizer": "same-moments", "optimizer_steps": [20.0, 40.0]}
    assert namespace["_training_state_proof_mismatches"](actual, saved, wrapper) == ["optimizer_steps"]


def test_resume_verifier_uses_step_compatibility_without_skipping_proof():
    tree = ast.parse(SOURCE.read_text())
    entry = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == "verify_resumed_training_state")
    calls = [node.func.id for node in ast.walk(entry)
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)]
    assert "training_state_proof" in calls
    assert "_training_state_proof_mismatches" in calls
