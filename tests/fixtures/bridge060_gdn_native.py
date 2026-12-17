# Copyright (c) 2022-2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# CPU-only AST extracts: docstrings/comments removed, execution bodies unchanged.
# MCore cd4afffa648426a959dc7cb1e24b5ce7d0c3ff54:
#   megatron/core/dist_checkpointing/mapping.py (three sharding classes)
#   megatron/core/ssm/utils.py (_split_tensor_factory)
# Bridge 0f113aba4bf625ab31c3a99f771ee24aa97d6dfd:
#   src/megatron/bridge/peft/adapter_wrapper.py (forward/state methods)
#   src/megatron/bridge/peft/lora_layers.py (LoRALinear.forward only)
# This does not substitute for native CUDA, TE, FLA or distributed I/O tests.
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from itertools import chain
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
from torch import nn

ReplicaId = Union[int, Tuple[int, ...]]
FactoryBuildFn = Callable
FactoryMergeFn = Callable


class CheckpointingException(Exception):
    pass


# CPU test replacement for the allocation fallback, never exercised under OOM.
def cat_with_oom_fallback(values):
    return torch.cat(values)


class ShardedBase(ABC):
    key: str
    data: object
    replica_id: ReplicaId

    @abstractmethod
    def validate_metadata_integrity(self):
        pass

    @abstractmethod
    def without_data(self) -> 'ShardedBase':
        raise NotImplementedError


@dataclass
class ShardedTensor(ShardedBase):
    key: str
    data: Optional[torch.Tensor] = field(repr=False)
    dtype: torch.dtype
    local_shape: Tuple[int, ...]
    global_shape: Tuple[int, ...]
    global_offset: Tuple[int, ...]
    axis_fragmentations: Optional[Tuple[int, ...]]
    replica_id: ReplicaId = 0
    prepend_axis_num: int = 0
    allow_shape_mismatch: bool = False
    flattened_range: Optional[slice] = None

    def __post_init__(self):
        self.validate_metadata_integrity()

    def validate_metadata_integrity(self) -> None:
        has_flattened_range = self.flattened_range is not None
        if self.data is not None:
            if self.data.dtype != self.dtype:
                raise CheckpointingException(f'Data dtype should match `dtype` attribute for {self}')
            if not has_flattened_range and self.data.shape != self.local_shape:
                raise CheckpointingException(f'Data shape should match `local_shape` attribute for {self}')
        if len(self.global_shape) != len(self.global_offset):
            raise CheckpointingException(f'Global offset dimensions should be equal to global shape dimensions for {self}')
        if len(self.local_shape) + self.prepend_axis_num != len(self.global_shape):
            raise CheckpointingException(f'Local shape together with `prepend_axis_num` dimensions should be equal to global shape dimensions for {self}')
        if self.axis_fragmentations is not None:
            for off, sh in zip(self.global_offset[self.prepend_axis_num:], self.local_shape):
                if sh != 0 and off % sh != 0:
                    raise CheckpointingException(f'Global offset ({off}) must be divisible by local shape ({sh}) for {self}.')
        if self.flattened_range is not None:
            raise CheckpointingException('ShardedTensor.flattened_range is not supported.')

    @property
    def has_regular_grid(self):
        return self.axis_fragmentations is not None

    def global_slice(self) -> Tuple[Union[int, slice], ...]:
        assert len(self.global_offset) == len(self.local_shape) + self.prepend_axis_num
        return tuple(chain((off for off in self.global_offset[:self.prepend_axis_num]), (slice(off, off + sh) for off, sh in zip(self.global_offset[self.prepend_axis_num:], self.local_shape))))

    def local_chunk_offset_in_global(self) -> Tuple[int, ...]:
        assert len(self.global_offset) == len(self.local_shape) + self.prepend_axis_num
        chunk_offset = list(self.global_offset[:self.prepend_axis_num])
        for off, sh in zip(self.global_offset[self.prepend_axis_num:], self.local_shape):
            assert off % sh == 0, str(self)
            chunk_offset.append(off // sh)
        return tuple(chunk_offset)

    def max_allowed_chunks(self) -> Tuple[int, ...]:
        chunks = []
        for axis_sh, axis_fragm in zip(self.global_shape, self.axis_fragmentations):
            if not self.allow_shape_mismatch and axis_sh % axis_fragm != 0:
                raise CheckpointingException(f'Axis shape ({axis_sh}) not divisible by axis fragmentation ({axis_fragm}')
            axis_chunk_size = axis_sh // axis_fragm
            chunks.append(axis_chunk_size)
        return tuple(chunks)

    def without_data(self):
        return replace(self, data=None)

    @classmethod
    def from_rank_offsets(cls, key: str, data: torch.Tensor, *rank_offsets: Tuple[int, int, int], replica_id: ReplicaId=0, prepend_axis_num: int=0, flattened_range: None=None, **init_kwargs):
        if flattened_range is not None:
            raise ValueError('Cannot instantiate a flat ShardedTensor with `from_rank_offsets` method. Use `from_rank_offsets_flat` instead')
        global_offset = [0] * (data.ndim + prepend_axis_num)
        global_shape = [1] * prepend_axis_num + list(data.shape)
        axis_fragmentations = [1] * (data.ndim + prepend_axis_num)
        _seen_axis = set()
        for axis, axis_rank_offset, axis_fragm in rank_offsets:
            if axis < 0 or axis_rank_offset < 0 or axis_fragm < 1 or (axis_rank_offset >= axis_fragm):
                raise CheckpointingException(f'Invalid rank offsets: {rank_offsets} for key {key}.')
            _seen_axis.add(axis)
            local_axis_shape = 1 if axis < prepend_axis_num else data.shape[axis - prepend_axis_num]
            global_shape[axis] = axis_fragm * local_axis_shape
            global_offset[axis] = axis_rank_offset * local_axis_shape
            axis_fragmentations[axis] = axis_fragm
        return cls(key, data, data.dtype, tuple(data.shape), tuple(global_shape), tuple(global_offset), tuple(axis_fragmentations), replica_id, prepend_axis_num, flattened_range=flattened_range, **init_kwargs)

    def init_data(self, device: Union[str, torch.device], init_fn=torch.empty):
        if self.data is not None:
            return
        self.data = init_fn(self.local_shape, dtype=self.dtype, device=device)

    def narrow(self, dim: int, start: int, length: int) -> List['ShardedTensor']:
        prepended_dim = dim + self.prepend_axis_num
        local_length_along_dim = self.local_shape[dim]

        def _update_tuple(x, ind, val):
            x = list(x)
            x[ind] = val
            return tuple(x)

        def _safe_div(x, y):
            assert x % y == 0, (x, y)
            return x // y
        assert self.global_shape[prepended_dim] % local_length_along_dim == 0, f'Only regular grid of local tensors is supported for narrowing, got: {self}'
        assert self.global_offset[prepended_dim] % local_length_along_dim == 0, f'Only regular grid of local tensors is supported for narrowing, got: {self}'
        global_shape = _update_tuple(self.global_shape, prepended_dim, _safe_div(self.global_shape[prepended_dim] * length, local_length_along_dim))
        global_offset = _update_tuple(self.global_offset, prepended_dim, _safe_div(self.global_offset[prepended_dim] * length, local_length_along_dim))
        new_data = self.data.narrow(dim, start, length)
        return [replace(self, data=new_data, local_shape=new_data.shape, global_shape=global_shape, global_offset=global_offset)]


@dataclass
class ShardedTensorFactory(ShardedBase):
    key: str
    data: torch.Tensor
    build_fn: FactoryBuildFn
    merge_fn: FactoryMergeFn
    replica_id: ReplicaId = 0
    flattened_range: Optional[slice] = None

    def build(self):
        return self.build_fn(self.key, self.data, self.replica_id, self.flattened_range)

    def validate_metadata_integrity(self):
        pass

    def without_data(self):
        return replace(self, data=None)


def _split_tensor_factory(orig_sh_ten: ShardedTensor, split_sections: list[int], split_names: list[str], split_dim: int) -> ShardedTensorFactory:
    assert isinstance(orig_sh_ten, ShardedTensor), type(orig_sh_ten)
    orig_sh_ten_no_data = orig_sh_ten.without_data()
    if sum(split_sections) != orig_sh_ten_no_data.local_shape[split_dim]:
        raise ValueError(f'Split sections must cover the whole dimension size, got split_sections={split_sections!r} vs dimensions size {orig_sh_ten_no_data.local_shape[split_dim]}')
    assert not isinstance(split_sections, int), 'Splitting into predefined section sizes is supported (`split_sections` must be a list)'
    assert len(split_sections) == len(split_names), (len(split_sections), len(split_names))

    @torch.no_grad()
    def sh_ten_build_fn(key: str, t: torch.Tensor, replica_id: ReplicaId, flattened_range: Optional[slice]):
        factory_sh_ten = replace(orig_sh_ten_no_data, key=key, data=t, dtype=t.dtype, replica_id=replica_id, flattened_range=flattened_range)
        chunk_sh_tens = []
        split_start = 0
        for split_size, split_name in zip(split_sections, split_names):
            split_chunks = factory_sh_ten.narrow(split_dim, split_start, split_size)
            for sh_ten in split_chunks:
                sh_ten.key = f'{sh_ten.key}.{split_name}'
            chunk_sh_tens.extend(split_chunks)
            split_start += split_size
        assert split_start == orig_sh_ten_no_data.local_shape[split_dim], (split_start, orig_sh_ten_no_data.local_shape[split_dim])
        assert sum((sh_ten.data.numel() for sh_ten in chunk_sh_tens)) == t.numel(), (chunk_sh_tens, t.shape)
        return chunk_sh_tens
    return ShardedTensorFactory(orig_sh_ten.key, orig_sh_ten.data, sh_ten_build_fn, cat_with_oom_fallback, orig_sh_ten.replica_id)


class AdapterWrapper(nn.Module):

    def __init__(self, to_wrap: nn.Module, adapter: nn.Module) -> None:
        super(AdapterWrapper, self).__init__()
        self.to_wrap = to_wrap
        self.adapter = adapter
        self._adapter_enabled = True

    def base_linear_forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        linear_output = self.to_wrap(x, *args, **kwargs)
        assert isinstance(linear_output, tuple), f'{self.to_wrap} should return a tuple but instead returns {linear_output}'
        bias = None
        layernorm_output = x
        if len(linear_output) == 2:
            linear_output, bias = linear_output
            if isinstance(linear_output, tuple) and len(linear_output) == 2:
                linear_output, layernorm_output = linear_output
        elif len(linear_output) == 3:
            linear_output, bias, layernorm_output = linear_output
        return (linear_output, bias, layernorm_output)

    def adapter_forward(self, adapter: nn.Module, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        return adapter(x, *args, **kwargs)

    def state_dict(self, destination: Optional[Dict[str, Any]]=None, prefix: str='', keep_vars: bool=False) -> Dict[str, Any]:
        if destination is None:
            destination = {}
        self.to_wrap.state_dict(destination=destination, prefix=prefix, keep_vars=keep_vars)
        self.adapter.state_dict(destination=destination, prefix=f'{prefix}adapter.', keep_vars=keep_vars)
        return destination


class LoRALinear(AdapterWrapper):

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        linear_output, bias, layernorm_output = self.base_linear_forward(x, *args, **kwargs)
        if not self._adapter_enabled:
            return (linear_output, bias)
        adapter_output = self.adapter_forward(self.adapter, layernorm_output.contiguous(), *args, **kwargs)
        adapter_output = adapter_output.reshape(linear_output.shape)
        return (linear_output + adapter_output, bias)
