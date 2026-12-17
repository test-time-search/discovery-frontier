import logging
import dataclasses

from slime.utils import megatron_bridge_utils
from slime.utils.megatron_bridge_lora import import_autobridge, is_bridge_lora_enabled, is_lora_param_name
from slime.utils.misc import chunk_named_params_by_size

from ..megatron_to_hf import postprocess_hf_param
from ..misc_utils import strip_param_name_prefix
from .hf_weight_iterator_base import HfWeightIteratorBase

logger = logging.getLogger(__name__)


class HfWeightIteratorBridge(HfWeightIteratorBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        AutoBridge = import_autobridge()
        self._bridge = AutoBridge.from_hf_pretrained(self.args.hf_checkpoint, trust_remote_code=True)

    def get_hf_weight_chunks(self, megatron_local_weights):
        from slime.utils.bridge060_runtime import enabled

        # TODO support quantization (e.g. modify megatron-bridge to provide megatron param name)
        renamed_megatron_local_weights = {strip_param_name_prefix(k): v for k, v in megatron_local_weights.items()}
        if is_bridge_lora_enabled(self.args):
            lora_keys = [k for k in renamed_megatron_local_weights if is_lora_param_name(k)]
            if lora_keys:
                logger.info(
                    "Bridge LoRA export sees adapter parameters in Megatron local weights (sample=%s, total=%s).",
                    lora_keys[:8],
                    len(lora_keys),
                )
        with megatron_bridge_utils.patch_megatron_model(self.model):
            use_adapter_backups = (
                (enabled(self.args) or getattr(self.args, "custom_model_provider_path", None)
                 == "tools.qwen38_27b_bridge.qwen38_27b_bridge_model_provider")
                and getattr(self.args, "offload_train", False)
                and is_bridge_lora_enabled(self.args)
            )
            try:
                conversion_tasks = self._bridge.get_conversion_tasks(self.model)
                conversion_tasks = _process_conversion_tasks(conversion_tasks, renamed_megatron_local_weights)
                if use_adapter_backups:
                    named_weights = _export_with_adapter_backups(
                        self._bridge, self.model, conversion_tasks, renamed_megatron_local_weights
                    )
                else:
                    named_weights = self._bridge.export_hf_weights(self.model, cpu=False, conversion_tasks=conversion_tasks)
            except Exception as exc:
                if is_bridge_lora_enabled(self.args):
                    raise RuntimeError(
                        "Bridge LoRA export failed while converting Megatron weights to HF weights. "
                        "This is a Phase 4 gate failure for rollout/export compatibility."
                    ) from exc
                raise

            raw_named_weights = named_weights
            try:
                named_weights = (
                    _postprocess_named_weight_entry(self.args, named_weight)
                    for named_weight in raw_named_weights
                )
                yield from chunk_named_params_by_size(named_weights, chunk_size=self.args.update_weight_buffer_size)
            finally:
                if use_adapter_backups:
                    # The postprocess/chunk iterators do not forward close().
                    raw_named_weights.close()


def _export_with_adapter_backups(auto_bridge, model, conversion_tasks, weight_backups):
    # Bridge 0.6 builds adapter tasks separately from the supplied base tasks.
    # Their GPU parameters are paused during offloaded export. Remap each pair
    # lazily from the same CPU snapshot, retaining Bridge's TP/LoRA merge logic.
    # _model_bridge is NOT cached: use this one instance for the entire stream.
    model_bridge = auto_bridge._model_bridge
    materialize = model_bridge.materialize_adapter_weights
    missing = object()
    previous = vars(model_bridge).get("materialize_adapter_weights", missing)

    def materialize_from_backups(adapter_tasks):
        remapped = []
        for task in adapter_tasks:
            linear_in, linear_out = _process_conversion_tasks(
                (task.linear_in_task, task.linear_out_task), weight_backups
            )
            remapped.append(dataclasses.replace(task, linear_in_task=linear_in, linear_out_task=linear_out))
        return materialize(remapped)

    model_bridge.materialize_adapter_weights = materialize_from_backups
    try:
        # Match AutoBridge.export_hf_weights defaults with provided base tasks;
        # calling AutoBridge again would create a different, unpatched instance.
        yield from model_bridge.stream_weights_megatron_to_hf(
            model, auto_bridge.hf_pretrained, cpu=False, show_progress=True,
            conversion_tasks=conversion_tasks, merge_adapter_weights=True, weight_dtype=None,
        )
    finally:
        if previous is missing:
            del model_bridge.materialize_adapter_weights
        else:
            model_bridge.materialize_adapter_weights = previous


def _process_conversion_tasks(vanilla_conversion_tasks, new_weight_dict):
    def _handle_one(task):
        if task.param_weight is None:
            return task

        weight_dict_key = f"vp_stages.{task.vp_stage}.{task.param_name}"
        assert (
            weight_dict_key in new_weight_dict
        ), f"{weight_dict_key=} not in new_weight_dict ({task.vp_stage=}, {task.param_name=}, {list(new_weight_dict)=})"

        new_param_weight = new_weight_dict[weight_dict_key]
        new_param_weight = new_param_weight.cuda()
        return dataclasses.replace(task, param_weight=new_param_weight)

    return _MapWithLen(_handle_one, vanilla_conversion_tasks)


class _MapWithLen:
    def __init__(self, fn, xs):
        self.fn = fn
        self.xs = xs

    def __len__(self):
        return len(self.xs)

    def __iter__(self):
        for x in self.xs:
            yield self.fn(x)


def _postprocess_named_weight_entry(args, named_weight):
    hf_param_name, weight, megatron_param_name = _normalize_named_weight_entry(named_weight)
    return (
        hf_param_name,
        postprocess_hf_param(
            args=args,
            megatron_param_name=megatron_param_name,
            hf_param_name=hf_param_name,
            param=weight,
        ),
    )


def _normalize_named_weight_entry(named_weight):
    if len(named_weight) == 3:
        hf_param_name, weight, megatron_param_name = named_weight
        return hf_param_name, weight, megatron_param_name
    if len(named_weight) == 2:
        hf_param_name, weight = named_weight
        return hf_param_name, weight, _infer_megatron_param_name_from_hf_name(hf_param_name)
    raise ValueError(
        f"Unsupported Megatron Bridge export entry shape: expected 2 or 3 values, got {len(named_weight)} "
        f"for entry {named_weight!r}"
    )


def _infer_megatron_param_name_from_hf_name(hf_param_name: str) -> str:
    if hf_param_name == "lm_head.weight":
        return "module.module.output_layer.weight"
    if hf_param_name in {"model.embed_tokens.weight", "model.language_model.embed_tokens.weight"}:
        return "module.module.embedding.word_embeddings.weight"
    return hf_param_name
