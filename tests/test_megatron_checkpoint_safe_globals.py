from __future__ import annotations

import ast
import builtins
import sys
from pathlib import Path
from types import ModuleType


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_SOURCE = ROOT / "slime" / "backends" / "megatron_utils" / "checkpoint.py"


class _FakeLogger:
    def __init__(self):
        self.warnings: list[tuple[object, ...]] = []

    def warning(self, *args):
        self.warnings.append(args)


def _load_register_function():
    source = CHECKPOINT_SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(source)
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_register_checkpoint_safe_globals"
    )
    module = ast.Module(body=[function], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {"_SAFE_GLOBALS_REGISTERED": False, "logger": _FakeLogger()}
    exec(compile(module, str(CHECKPOINT_SOURCE), "exec"), namespace)
    return namespace


def _package(name: str) -> ModuleType:
    module = ModuleType(name)
    module.__path__ = []  # type: ignore[attr-defined]
    return module


def _install_fake_torch(monkeypatch):
    class AdamW:
        pass

    calls: list[list[type]] = []

    torch = _package("torch")
    torch_optim = _package("torch.optim")
    adamw_module = ModuleType("torch.optim.adamw")
    adamw_module.AdamW = AdamW

    class _Serialization:
        @staticmethod
        def add_safe_globals(values):
            calls.append(list(values))

    torch.serialization = _Serialization
    torch.optim = torch_optim
    torch_optim.adamw = adamw_module

    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.optim", torch_optim)
    monkeypatch.setitem(sys.modules, "torch.optim.adamw", adamw_module)
    return AdamW, calls


def _install_fake_transformer_engine(monkeypatch):
    class FusedAdam:
        pass

    te = _package("transformer_engine")
    te_pytorch = _package("transformer_engine.pytorch")
    te_optimizers = _package("transformer_engine.pytorch.optimizers")
    fused_adam = ModuleType("transformer_engine.pytorch.optimizers.fused_adam")
    fused_adam.FusedAdam = FusedAdam

    te.pytorch = te_pytorch
    te_pytorch.optimizers = te_optimizers
    te_optimizers.fused_adam = fused_adam

    monkeypatch.setitem(sys.modules, "transformer_engine", te)
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch", te_pytorch)
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch.optimizers", te_optimizers)
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch.optimizers.fused_adam", fused_adam)
    return FusedAdam


def test_register_checkpoint_safe_globals_keeps_adamw_when_transformer_engine_missing(monkeypatch):
    namespace = _load_register_function()
    AdamW, calls = _install_fake_torch(monkeypatch)
    real_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name.startswith("transformer_engine"):
            raise ModuleNotFoundError("No module named 'transformer_engine'")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded_import)

    namespace["_register_checkpoint_safe_globals"]()

    assert calls == [[AdamW]]
    assert namespace["_SAFE_GLOBALS_REGISTERED"] is True
    assert any("FusedAdam" in str(warning) for warning in namespace["logger"].warnings)


def test_register_checkpoint_safe_globals_registers_adamw_and_fusedadam(monkeypatch):
    namespace = _load_register_function()
    AdamW, calls = _install_fake_torch(monkeypatch)
    FusedAdam = _install_fake_transformer_engine(monkeypatch)

    namespace["_register_checkpoint_safe_globals"]()

    assert calls == [[AdamW, FusedAdam]]
    assert namespace["_SAFE_GLOBALS_REGISTERED"] is True


def test_register_checkpoint_safe_globals_is_idempotent(monkeypatch):
    namespace = _load_register_function()
    AdamW, calls = _install_fake_torch(monkeypatch)

    namespace["_register_checkpoint_safe_globals"]()
    namespace["_register_checkpoint_safe_globals"]()

    assert calls == [[AdamW]]


def test_checkpoint_loader_does_not_disable_weights_only():
    source = CHECKPOINT_SOURCE.read_text(encoding="utf-8")
    assert "weights_only=False" not in source
