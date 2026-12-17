"""Isolated proof-code contracts; no training or checkpoint save/load simulation."""

from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace


SOURCE = Path(__file__).resolve().parents[1] / "slime/backends/megatron_utils/checkpoint.py"


def _load_proof_helpers(monkeypatch):
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
    functions = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {
            "_hash_training_value",
            "_training_value_fingerprint",
            "_optimizer_group_proof",
            "_optimizer_step_values",
        }
    ]
    namespace = {"hashlib": hashlib, "json": json}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(SOURCE), "exec"), namespace)
    # The scalar/class branch only needs isinstance(..., torch.Tensor).
    # Do not import Megatron, Transformer Engine or real tensor runtimes here.
    torch_module = ModuleType("torch")
    torch_module.Tensor = type("Tensor", (), {})
    torch_module.optim = SimpleNamespace(Adam=type("Adam", (), {}), AdamW=type("AdamW", (), {}))
    monkeypatch.setitem(sys.modules, "torch", torch_module)
    return namespace


def test_optimizer_class_options_have_stable_value_fingerprints(monkeypatch):
    fingerprint = _load_proof_helpers(monkeypatch)["_training_value_fingerprint"]
    adamw = type("AdamW", (), {"__module__": "torch.optim.adamw"})
    fused_adam = type("FusedAdam", (), {"__module__": "transformer_engine.pytorch.optimizers.fused_adam"})
    options = {"cpu_optimizer_cls": adamw, "gpu_optimizer_cls": fused_adam, "lr": 1e-5}
    observed = fingerprint(options)
    assert observed["tensors"] == {"count": 0, "bytes": 0}
    assert len(observed["sha256"]) == 64
    equivalent_adamw = type("AdamW", (), {"__module__": "torch.optim.adamw"})
    assert observed == fingerprint({**options, "cpu_optimizer_cls": equivalent_adamw})
    assert observed != fingerprint({**options, "cpu_optimizer_cls": fused_adam})
    assert fingerprint(adamw) != fingerprint("torch.optim.adamw.AdamW")


def test_group_step_representation_does_not_hide_parameter_state_changes(monkeypatch):
    helpers = _load_proof_helpers(monkeypatch)
    group_proof = helpers["_optimizer_group_proof"]
    fingerprint = helpers["_training_value_fingerprint"]
    # Symbolic parameter identity isolates metadata representation, without
    # constructing a model, an optimizer, tensors, or checkpoint files.
    group = {"params": ["parameter"], "lr": 1e-5}
    state = {"parameter": {"step": 7, "exp_avg": 0.25}}
    expected = fingerprint(group_proof(group, state))
    assert expected == fingerprint(group_proof({**group, "step": 7}, state))
    assert expected != fingerprint(group_proof(group, {"parameter": {"step": 8, "exp_avg": 0.25}}))
    assert expected != fingerprint(group_proof(group, {"parameter": {"step": 7, "exp_avg": 0.5}}))
    assert group == {"params": ["parameter"], "lr": 1e-5}


def test_optimizer_step_proof_includes_gpu_subgroup_counters(monkeypatch):
    step_values = _load_proof_helpers(monkeypatch)["_optimizer_step_values"]
    cpu = SimpleNamespace(state={"parameter": {"step": 7}}, param_groups=[{}])
    gpu = SimpleNamespace(state={}, param_groups=[{"step": 7}])
    inner = SimpleNamespace(state=cpu.state, param_groups=[{}], sub_optimizers=[cpu, gpu])
    assert step_values(inner) == {7.0}
    gpu.param_groups[0]["step"] = 8
    assert step_values(inner) == {7.0, 8.0}
    assert step_values(SimpleNamespace(state={}, param_groups=[])) == set()
    assert step_values(SimpleNamespace(state={}, param_groups=[{"step": 3}])) == {3.0}
