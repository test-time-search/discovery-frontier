"""CPU export-contract tests; real offload/TP validation still requires HPC."""

import ast
from contextlib import nullcontext
import dataclasses
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "slime/backends/megatron_utils/update_weight/hf_weight_iterator_bridge.py"
PROVIDER = "tools.qwen38_27b_bridge.qwen38_27b_bridge_model_provider"


def load_iterator():
    # Exercise the real iterator and chunking bodies without importing MCore/CUDA.
    nodes = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)]
    nodes += [n for n in ast.parse(SOURCE.read_text()).body if isinstance(n, (ast.ClassDef, ast.FunctionDef))]
    nodes += [n for n in ast.parse((ROOT / "slime/utils/misc.py").read_text()).body
              if isinstance(n, ast.FunctionDef) and n.name in {"chunk_named_params_by_size", "_chunk_by_size"}]
    namespace = {
        "dataclasses": dataclasses,
        "HfWeightIteratorBase": object,
        "logger": logging.getLogger(__name__),
        "megatron_bridge_utils": SimpleNamespace(patch_megatron_model=lambda model: nullcontext()),
        "is_bridge_lora_enabled": lambda args: args.use_lora,
        "is_lora_param_name": lambda name: "adapter" in name,
        "strip_param_name_prefix": lambda name: name.removeprefix("module."),
        "postprocess_hf_param": lambda **kwargs: kwargs["param"],
    }
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(SOURCE), "exec"), namespace)
    return namespace


@dataclasses.dataclass(frozen=True)
class WeightTask:
    param_name: str
    param_weight: object
    vp_stage: int = 0
    pp_rank: int = 0
    mapping: object = None
    megatron_module: object = None


@dataclasses.dataclass(frozen=True)
class AdapterTask:
    linear_in_task: WeightTask
    linear_out_task: WeightTask
    alpha: int = 4
    dim: int = 2
    global_base_prefix: str = "decoder.layers.0.mlp.linear_fc1"
    adapter_key: str = "default"
    requires_expert_splits: bool = False


class Backup:
    def __init__(self, value):
        self.value = value
        self.transfers = 0

    def cuda(self):
        self.transfers += 1
        return self.value.clone()


def make_export(*, overrides=None, error=None, instance_override=False):
    namespace = load_iterator()
    # These stand in for inaccessible, paused GPU tensors. Arithmetic on them fails.
    original_in, original_out = object(), object()
    module, mapping = object(), object()
    task = AdapterTask(
        WeightTask("adapter.linear_in.weight", original_in, mapping=mapping, megatron_module=module),
        WeightTask("adapter.linear_out.weight", original_out, mapping=mapping, megatron_module=module),
    )
    backups = {
        "vp_stages.0.base": Backup(torch.eye(2)),
        "vp_stages.0.adapter.linear_in.weight": Backup(torch.tensor([[1., 2.], [3., 4.]])),
        "vp_stages.0.adapter.linear_out.weight": Backup(torch.tensor([[2., 0.], [1., 2.]])),
        "vp_stages.0.unused.adapter.weight": Backup(torch.zeros(2, 2)),
    }
    instances = []

    class ModelBridge:
        def materialize_adapter_weights(self, tasks):
            self.materialized = tasks
            item = tasks[0]
            return (item.alpha / item.dim) * (item.linear_out_task.param_weight @ item.linear_in_task.param_weight)

        def stream_weights_megatron_to_hf(self, model, hf, **kwargs):
            self.options = kwargs
            self.inputs = (model, hf)
            base = next(iter(kwargs["conversion_tasks"])).param_weight
            try:
                yield "base0", base
                yield "base1", base
                delta = self.materialize_adapter_weights([task])
                yield "merged0", base + delta
                if error is not None:
                    raise error
                yield "merged1", base + delta
            finally:
                self.closed = True

    class AutoBridge:
        hf_pretrained = object()

        @property
        def _model_bridge(self):
            # The pinned API creates a NEW instance on every property access.
            instance = ModelBridge()
            if instance_override:
                instance.materialize_adapter_weights = instance.materialize_adapter_weights
                instance.original_override = instance.materialize_adapter_weights
            instances.append(instance)
            return instance

        def get_conversion_tasks(self, model):
            return [WeightTask("base", object())]

        def export_hf_weights(self, *args, **kwargs):
            return iter([("legacy", torch.ones(1))])

    args = dict(custom_model_provider_path=PROVIDER, offload_train=True, use_lora=True, update_weight_buffer_size=1)
    args.update(overrides or {})
    iterator = object.__new__(namespace["HfWeightIteratorBridge"])
    iterator.args = SimpleNamespace(**args)
    iterator.model = object()
    iterator._bridge = AutoBridge()
    return namespace, iterator, backups, instances, task


def test_export_uses_current_cpu_backups_and_preserves_official_merge_inputs():
    _, iterator, backups, instances, original = make_export()
    chunks = iterator.get_hf_weight_chunks(backups)
    assert instances == []
    assert next(chunks)[0][0] == "base0"
    assert backups["vp_stages.0.adapter.linear_in.weight"].transfers == 0
    rows = [row for chunk in chunks for row in chunk]
    expected = torch.eye(2) + 2 * torch.tensor([[2., 0.], [1., 2.]]) @ torch.tensor([[1., 2.], [3., 4.]])
    assert torch.equal(dict(rows)["merged0"], expected)
    assert len(instances) == 1  # The patched instance is the exporting instance.
    bridge = instances[0]
    assert bridge.closed
    assert "materialize_adapter_weights" not in vars(bridge)
    assert bridge.options["cpu"] is False
    assert bridge.options["merge_adapter_weights"] is True
    assert bridge.options["show_progress"] is True
    assert bridge.options["weight_dtype"] is None
    assert bridge.inputs == (iterator.model, iterator._bridge.hf_pretrained)
    remapped = bridge.materialized[0]
    assert dataclasses.replace(remapped, linear_in_task=original.linear_in_task,
                               linear_out_task=original.linear_out_task) == original
    for new, old in ((remapped.linear_in_task, original.linear_in_task),
                     (remapped.linear_out_task, original.linear_out_task)):
        assert new.mapping is old.mapping
        assert new.megatron_module is old.megatron_module
        assert new.param_weight is not old.param_weight
        assert (new.vp_stage, new.pp_rank, new.param_name) == (old.vp_stage, old.pp_rank, old.param_name)
    assert backups["vp_stages.0.unused.adapter.weight"].transfers == 0
    assert backups["vp_stages.0.adapter.linear_in.weight"].transfers == 1
    # A later update must use the NEW backup, not an adapter cache from last export.
    backups["vp_stages.0.adapter.linear_in.weight"].value.zero_()
    second = dict(row for chunk in iterator.get_hf_weight_chunks(backups) for row in chunk)
    assert torch.equal(second["merged0"], torch.eye(2))
    assert len(instances) == 2


@pytest.mark.parametrize("mode", ["close", "export_error", "postprocess_error"])
@pytest.mark.parametrize("instance_override", [False, True])
def test_outer_generator_restores_hook_without_gc(mode, instance_override):
    failure = RuntimeError("original export failure")
    namespace, iterator, backups, instances, _ = make_export(
        error=failure if mode == "export_error" else None, instance_override=instance_override,
    )
    stream = iterator.get_hf_weight_chunks(backups)
    next(stream)
    if mode == "postprocess_error":
        def fail(**kwargs):
            raise failure
        namespace["postprocess_hf_param"] = fail
    if mode == "close":
        stream.close()
    else:
        with pytest.raises(RuntimeError) as caught:
            list(stream)
        assert caught.value is failure
    bridge = instances[0]
    assert bridge.closed
    if instance_override:
        assert vars(bridge)["materialize_adapter_weights"] is bridge.original_override
    else:
        assert "materialize_adapter_weights" not in vars(bridge)


def test_missing_adapter_backup_rejects_instead_of_reading_paused_tensor():
    _, iterator, backups, instances, _ = make_export()
    del backups["vp_stages.0.adapter.linear_out.weight"]
    with pytest.raises(AssertionError, match="adapter.linear_out.weight"):
        list(iterator.get_hf_weight_chunks(backups))
    assert not hasattr(instances[0], "materialized")
    assert "materialize_adapter_weights" not in vars(instances[0])


def test_non_owner_pp_task_keeps_none_without_requesting_backup():
    namespace = load_iterator()
    task = WeightTask("not-local", None, vp_stage=2, pp_rank=1)
    assert list(namespace["_process_conversion_tasks"]([task], {}))[0] is task


@pytest.mark.parametrize("overrides", [
    {"custom_model_provider_path": "qwen3"},
    {"custom_model_provider_path": None},
    {"offload_train": False},
    {"use_lora": False},
])
def test_other_paths_do_not_access_or_patch_concrete_bridge(overrides):
    _, iterator, backups, instances, _ = make_export(overrides=overrides)
    assert [row[0] for chunk in iterator.get_hf_weight_chunks(backups) for row in chunk] == ["legacy"]
    assert instances == []
    assert all(backup.transfers == 0 for backup in backups.values())
