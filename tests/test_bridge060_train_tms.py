"""CPU initialization-order checks; actual CUDA IPC still requires the HPC smoke."""

import ast
import logging
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest


SOURCE = Path(__file__).resolve().parents[1] / "slime/backends/megatron_utils/actor.py"
PROVIDER = "tools.qwen38_27b_bridge.qwen38_27b_bridge_model_provider"


class FakeTMS:
    """The fixed TMS fork's configure-before-initialize contract, without CUDA."""

    def __init__(self, mode="torch"):
        self._impl = None
        self._impl_ctor_kwargs = {"hook_mode": mode}
        self.mode_writes = []
        self.margins = []

    @property
    def hook_mode(self):
        raise AttributeError("The pinned TMS API has no public mode getter")

    @hook_mode.setter
    def hook_mode(self, mode):
        self._impl_ctor_kwargs["hook_mode"] = mode
        self.mode_writes.append(mode)

    def initialize(self):
        if self._impl is None:
            self._impl = SimpleNamespace(_hook_mode=self._impl_ctor_kwargs["hook_mode"])
            del self._impl_ctor_kwargs

    @property
    def memory_margin_bytes(self):
        raise NotImplementedError

    @memory_margin_bytes.setter
    def memory_margin_bytes(self, value):
        self.initialize()
        self.margins.append((self._impl._hook_mode, value))


def _load_helper(tms):
    tree = ast.parse(SOURCE.read_text())
    helper = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                  and node.name == "_configure_qwen38_train_tms")
    namespace = {"torch_memory_saver": tms, "logger": logging.getLogger(__name__)}
    exec(compile(ast.Module(body=[helper], type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace


def _args(**overrides):
    values = {"offload_train": True, "custom_model_provider_path": PROVIDER}
    values.update(overrides)
    return Namespace(**values)


@pytest.mark.parametrize("import_selected_mode", ["torch", "preload"])
def test_restore_preload_after_mcore_import_without_initializing_tms(import_selected_mode):
    tms = FakeTMS(import_selected_mode)
    configure = _load_helper(tms)["_configure_qwen38_train_tms"]

    configure(_args())

    assert tms._impl is None
    assert tms._impl_ctor_kwargs == {"hook_mode": "preload"}
    assert tms.mode_writes == ["preload"]
    # This is the first controller initialization in the actor's normal path.
    tms.memory_margin_bytes = 1024
    assert tms.margins == [("preload", 1024)]


def test_correct_live_controller_is_preserved_without_reconfiguration():
    tms = FakeTMS("preload")
    tms.initialize()
    original = tms._impl
    configure = _load_helper(tms)["_configure_qwen38_train_tms"]

    configure(_args())
    configure(_args())

    assert tms._impl is original
    assert tms.mode_writes == []


@pytest.mark.parametrize("mode", ["torch", None, "unknown"])
def test_wrong_live_controller_is_never_reset(mode):
    tms = FakeTMS(mode)
    tms.initialize()
    original = tms._impl

    with pytest.raises(RuntimeError, match="Restart the actor"):
        _load_helper(tms)["_configure_qwen38_train_tms"](_args())

    assert tms._impl is original
    assert tms._impl._hook_mode == mode
    assert tms.mode_writes == []


@pytest.mark.parametrize("args", [
    Namespace(),
    _args(offload_train=False),
    _args(custom_model_provider_path=None),
    _args(custom_model_provider_path="tools.qwen3_bridge.provider"),
    _args(custom_model_provider_path=PROVIDER + "_other"),
])
def test_other_models_and_nonoffloaded_runs_do_not_touch_tms(args):
    class UntouchableTMS:
        def __getattr__(self, name):
            raise AssertionError(f"Unexpected TMS access: {name}")

    _load_helper(UntouchableTMS())["_configure_qwen38_train_tms"](args)


def _load_actor_init(tms, events):
    """Execute the real init method with CPU stubs through the model-build boundary."""
    namespace = _load_helper(tms)
    tree = ast.parse(SOURCE.read_text())
    actor = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                 and node.name == "MegatronTrainRayActor")
    init_method = next(node for node in actor.body if isinstance(node, ast.FunctionDef)
                       and node.name == "init")
    init_method.decorator_list = []  # The timer does not participate in TMS configuration.
    actor.body = [init_method]

    class BaseActor:
        def init(self, args, role, with_ref, with_opd_teacher):
            assert tms._impl_ctor_kwargs["hook_mode"] == "preload"
            events.append("base_init")
            self.args = args

    def megatron_init(args):
        assert tms._impl is None
        assert tms._impl_ctor_kwargs["hook_mode"] == "preload"
        events.append("megatron_init")

    def build_model(args, role):
        assert tms.margins == [("preload", 1024)]
        events.append("model_build")
        raise ModelBuildReached

    namespace.update({
        "Namespace": Namespace,
        "TrainRayActor": BaseActor,
        "monkey_patch_torch_dist": lambda: events.append("patch_dist"),
        "os": SimpleNamespace(getenv=lambda *args: "0"),
        "init": megatron_init,
        "is_megatron_main_rank": lambda: False,
        "TrainProfiler": lambda args: None,
        "AutoConfig": SimpleNamespace(from_pretrained=lambda *args, **kwargs: object()),
        "AutoTokenizer": SimpleNamespace(from_pretrained=lambda *args, **kwargs: object()),
        "dist": SimpleNamespace(get_rank=lambda: 0, barrier=lambda **kwargs: None),
        "get_gloo_group": lambda: None,
        "mpu": SimpleNamespace(get_data_parallel_world_size=lambda **kwargs: 2),
        "initialize_model_and_optimizer": build_model,
    })
    exec(compile(ast.Module(body=[actor], type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace["MegatronTrainRayActor"]()


class ModelBuildReached(Exception):
    pass


def test_actor_restores_mode_before_distributed_init_and_first_tms_use():
    # Both fixed-MCore import sites assign this mode before actor.py finishes importing.
    tms = FakeTMS()
    tms.hook_mode = "torch"
    tms.hook_mode = "torch"
    events = []
    actor = _load_actor_init(tms, events)
    args = _args(use_critic=False, colocate=True, num_gpus_per_node=1,
                 hf_checkpoint="unused", train_memory_margin_bytes=1024,
                 debug_rollout_only=False)

    with pytest.raises(ModelBuildReached):
        actor.init(args, "actor")

    assert events == ["patch_dist", "base_init", "megatron_init", "model_build"]
    assert tms._impl._hook_mode == "preload"
    assert tms.mode_writes == ["torch", "torch", "preload"]


def test_actor_rejects_wrong_live_controller_before_distributed_work():
    tms = FakeTMS()
    tms.initialize()
    events = []
    actor = _load_actor_init(tms, events)

    with pytest.raises(RuntimeError, match="already initialized"):
        actor.init(_args(), "actor")

    assert events == []
    assert tms._impl._hook_mode == "torch"
