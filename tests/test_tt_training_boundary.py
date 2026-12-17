import ast
import math
import textwrap
from argparse import Namespace
from pathlib import Path
from typing import List

import numpy as np
import pytest

from upstream_reference_support import reference_root


ROOT = Path(__file__).resolve().parents[1]


def _exec_function_from_source(path: Path, function_name: str, namespace: dict):
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == function_name:
            function_source = ast.get_source_segment(source, node)
            assert function_source is not None
            exec(function_source, namespace)
            return namespace[function_name]
    raise AssertionError(f"{function_name} not found in {path}")


def _exec_method_from_source(path: Path, class_name: str, method_name: str, namespace: dict):
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    method_source = ast.get_source_segment(source, item)
                    assert method_source is not None
                    exec(textwrap.dedent(method_source), namespace)
                    return namespace[method_name]
    raise AssertionError(f"{class_name}.{method_name} not found in {path}")


class _TrajectoryGroup:
    def __init__(self, rewards):
        self._rewards = list(rewards)

    def get_total_rewards(self):
        return self._rewards


class _FakeTensor:
    def __init__(self, value):
        self.array = np.asarray(value, dtype=np.float64)

    @property
    def shape(self):
        return self.array.shape

    @property
    def device(self):
        return "cpu"

    @property
    def dtype(self):
        return "float64"

    def numel(self):
        return int(self.array.size)

    def float(self):
        return self

    def to(self, *args, **kwargs):
        del args, kwargs
        return self

    def detach(self):
        return self

    def new_tensor(self, value, **kwargs):
        del kwargs
        return _FakeTensor(value)

    def max(self, dim=None, keepdim=False):
        if dim is None:
            values = np.max(self.array)
        else:
            values = np.max(self.array, axis=dim, keepdims=keepdim)

        class _MaxResult:
            def __init__(self, max_values):
                self.values = _FakeTensor(max_values)

            def __getitem__(self, index):
                if index != 0:
                    raise IndexError(index)
                return self.values

        return _MaxResult(values)

    def sum(self, dim=None, keepdim=False):
        axis = dim
        return _FakeTensor(np.sum(self.array, axis=axis, keepdims=keepdim))

    def mean(self):
        return _FakeTensor(np.mean(self.array))

    def item(self):
        return float(np.asarray(self.array).item())

    def tolist(self):
        return self.array.tolist()

    def squeeze(self, dim=None):
        axis = dim
        return _FakeTensor(np.squeeze(self.array, axis=axis))

    def __getitem__(self, index):
        return _FakeTensor(self.array[index])

    def __float__(self):
        return self.item()

    def _coerce(self, other):
        return other.array if isinstance(other, _FakeTensor) else other

    def __add__(self, other):
        return _FakeTensor(self.array + self._coerce(other))

    def __radd__(self, other):
        return _FakeTensor(self._coerce(other) + self.array)

    def __sub__(self, other):
        return _FakeTensor(self.array - self._coerce(other))

    def __rsub__(self, other):
        return _FakeTensor(self._coerce(other) - self.array)

    def __mul__(self, other):
        return _FakeTensor(self.array * self._coerce(other))

    def __rmul__(self, other):
        return _FakeTensor(self._coerce(other) * self.array)

    def __truediv__(self, other):
        return _FakeTensor(self.array / self._coerce(other))

    def __rtruediv__(self, other):
        return _FakeTensor(self._coerce(other) / self.array)


class _FakeTorch:
    Tensor = _FakeTensor
    float32 = "float32"

    class cuda:
        @staticmethod
        def is_available():
            return False

        @staticmethod
        def current_device():
            return 0

    @staticmethod
    def tensor(value, dtype=None, device=None):
        del dtype, device
        return _FakeTensor(value)

    @staticmethod
    def zeros(value, dtype=None, device=None):
        del dtype, device
        return _FakeTensor(np.zeros(value))

    @staticmethod
    def exp(value):
        return _FakeTensor(np.exp(value.array))

    @staticmethod
    def zeros_like(value):
        return _FakeTensor(np.zeros_like(value.array))

    @staticmethod
    def logsumexp(value, dim=0, keepdim=False):
        arr = value.array
        max_value = np.max(arr, axis=dim, keepdims=True)
        out = np.log(np.sum(np.exp(arr - max_value), axis=dim, keepdims=True)) + max_value
        if not keepdim:
            out = np.squeeze(out, axis=dim)
        return _FakeTensor(out)


class _RewardSample:
    def __init__(self, reward, group_index):
        self.reward = reward
        self.group_index = group_index

    def get_reward_value(self, _args):
        return self.reward


def _group_by(items, key):
    grouped = {}
    for item in items:
        grouped.setdefault(key(item), []).append(item)
    return grouped


def _local_masked_mean_or_none(sum_delta, sum_mask, *, process_group=None):
    del process_group
    if sum_mask.item() <= 0:
        return None
    return sum_delta / sum_mask


def _expected_tt_discover_kl_advantages(advantages, sampled_log_probs, ref_log_probs, loss_masks, kl_coef):
    deltas = []
    masked_sum = 0.0
    mask_sum = 0.0
    for sampled, ref, mask in zip(sampled_log_probs, ref_log_probs, loss_masks, strict=False):
        delta = (np.asarray(sampled) - np.asarray(ref)) * np.asarray(mask)
        deltas.append(delta)
        masked_sum += float(delta.sum())
        mask_sum += float(np.asarray(mask).sum())
    avg_delta = masked_sum / mask_sum
    return [
        (np.asarray(adv) + kl_coef * np.asarray(mask) * (avg_delta - delta)).tolist()
        for adv, mask, delta in zip(advantages, loss_masks, deltas, strict=False)
    ], avg_delta


def _flatten(nested):
    return [item for row in nested for item in row]


def test_tt_entropic_advantages_group_by_group_index_even_when_samples_interleaved():
    fake_torch = _FakeTorch()
    adv_fn = _exec_function_from_source(
        ROOT / "slime" / "ray" / "rollout.py",
        "_compute_entropic_adaptive_beta_advantages",
        {"math": math, "torch": fake_torch},
    )
    post_process = _exec_method_from_source(
        ROOT / "slime" / "ray" / "rollout.py",
        "RolloutManager",
        "_post_process_rewards",
        {
            "Sample": _RewardSample,
            "torch": fake_torch,
            "group_by": _group_by,
            "_compute_entropic_adaptive_beta_advantages": adv_fn,
        },
    )
    manager = Namespace(
        custom_reward_post_process_func=None,
        args=Namespace(evolving_gym_mode="tt_discover", tt_adv_estimator="entropic_adaptive_beta", n_samples_per_prompt=2),
    )
    samples = [
        _RewardSample(0.0, 10),
        _RewardSample(10.0, 20),
        _RewardSample(1.0, 10),
        _RewardSample(20.0, 20),
    ]

    raw_rewards, advantages = post_process(manager, samples)
    expected_g10 = adv_fn(fake_torch.tensor([0.0, 1.0], dtype=fake_torch.float32)).tolist()
    expected_g20 = adv_fn(fake_torch.tensor([10.0, 20.0], dtype=fake_torch.float32)).tolist()

    assert raw_rewards == [0.0, 10.0, 1.0, 20.0]
    assert advantages == pytest.approx([expected_g10[0], expected_g20[0], expected_g10[1], expected_g20[1]])


def test_tt_entropic_advantages_fallback_chunks_when_group_index_missing():
    fake_torch = _FakeTorch()
    adv_fn = _exec_function_from_source(
        ROOT / "slime" / "ray" / "rollout.py",
        "_compute_entropic_adaptive_beta_advantages",
        {"math": math, "torch": fake_torch},
    )
    post_process = _exec_method_from_source(
        ROOT / "slime" / "ray" / "rollout.py",
        "RolloutManager",
        "_post_process_rewards",
        {
            "Sample": _RewardSample,
            "torch": fake_torch,
            "group_by": _group_by,
            "_compute_entropic_adaptive_beta_advantages": adv_fn,
        },
    )
    manager = Namespace(
        custom_reward_post_process_func=None,
        args=Namespace(evolving_gym_mode="tt_discover", tt_adv_estimator="entropic_adaptive_beta", n_samples_per_prompt=2),
    )
    samples = [
        _RewardSample(0.0, None),
        _RewardSample(1.0, None),
        _RewardSample(10.0, None),
        _RewardSample(20.0, None),
    ]

    _raw_rewards, advantages = post_process(manager, samples)
    expected_0 = adv_fn(fake_torch.tensor([0.0, 1.0], dtype=fake_torch.float32)).tolist()
    expected_1 = adv_fn(fake_torch.tensor([10.0, 20.0], dtype=fake_torch.float32)).tolist()

    assert advantages == pytest.approx(expected_0 + expected_1)


def test_entropic_adaptive_beta_advantages_match_tt_discover_fixed_vectors():
    fake_torch = _FakeTorch()
    local_fn = _exec_function_from_source(
        ROOT / "slime" / "ray" / "rollout.py",
        "_compute_entropic_adaptive_beta_advantages",
        {"math": math, "torch": fake_torch},
    )
    upstream_compute_advantages = _exec_function_from_source(
        reference_root() / "ttt_discover" / "rl" / "train.py",
        "compute_advantages",
        {
            "math": math,
            "np": np,
            "torch": fake_torch,
            "List": List,
            "TrajectoryGroup": _TrajectoryGroup,
        },
    )

    reward_vectors = [
        [1.0],
        [0.1, 0.2],
        [0.1, 0.2, 0.9, 1.7],
        [-3.0, 0.0, 1.0, 4.0, 4.5],
    ]
    for rewards in reward_vectors:
        local = local_fn(fake_torch.tensor(rewards, dtype=fake_torch.float32))
        upstream = upstream_compute_advantages(
            [_TrajectoryGroup(rewards)],
            "entropic_adaptive_beta",
            adv_estimator_beta=2.0,
        )[0]
        assert local.tolist() == pytest.approx(upstream.tolist(), rel=1e-6, abs=1e-6)


def test_advantage_side_kl_penalty_matches_tt_discover_fixed_vectors():
    fake_torch = _FakeTorch()
    local_fn = _exec_function_from_source(
        ROOT / "slime" / "backends" / "megatron_utils" / "loss.py",
        "apply_tt_kl_to_advantages",
        {
            "Namespace": Namespace,
            "RolloutBatch": dict,
            "torch": fake_torch,
            "distributed_masked_mean_or_none": _local_masked_mean_or_none,
        },
    )

    cases = [
        {
            "advantages": [[0.5, 0.5, 0.5]],
            "sampled": [[-0.2, -0.5, -0.7]],
            "ref": [[-0.3, -0.4, -0.9]],
            "masks": [[1, 1, 1]],
            "kl_coef": 0.1,
        },
        {
            "advantages": [[0.1, -0.3, 0.4], [1.2, 0.0]],
            "sampled": [[-1.0, -0.2, -2.0], [-0.4, -0.9]],
            "ref": [[-1.2, -0.1, -1.7], [-0.7, -0.3]],
            "masks": [[1, 0, 1], [1, 1]],
            "kl_coef": 0.05,
        },
    ]

    for case in cases:
        advantages = [fake_torch.tensor(values) for values in case["advantages"]]
        rollout_data = {
            "ref_log_probs": [fake_torch.tensor(values) for values in case["ref"]],
            "loss_masks": [fake_torch.tensor(values) for values in case["masks"]],
        }
        sampled = [fake_torch.tensor(values) for values in case["sampled"]]
        args = Namespace(kl_coef=case["kl_coef"])

        local_fn(args, rollout_data, advantages, sampled)
        expected, avg_delta = _expected_tt_discover_kl_advantages(
            case["advantages"],
            case["sampled"],
            case["ref"],
            case["masks"],
            case["kl_coef"],
        )

        assert _flatten([adv.tolist() for adv in advantages]) == pytest.approx(
            _flatten(expected), rel=1e-6, abs=1e-6
        )
        assert rollout_data["tt_kl_policy_base"] == pytest.approx([avg_delta], rel=1e-6, abs=1e-6)


def test_tt_kl_helper_uses_distributed_global_average():
    fake_torch = _FakeTorch()

    class _FakeReduceOp:
        SUM = "sum"

    class _FakeDist:
        ReduceOp = _FakeReduceOp

        def __init__(self):
            self.calls = []

        @staticmethod
        def is_available():
            return True

        @staticmethod
        def is_initialized():
            return True

        @staticmethod
        def get_world_size(group=None):
            del group
            return 2

        def all_reduce(self, tensor, op=None, group=None):
            self.calls.append((op, group))
            tensor.array[:] = [6.0, 12.0]

    fake_dist = _FakeDist()
    helper = _exec_function_from_source(
        ROOT / "slime" / "utils" / "tt_kl_utils.py",
        "distributed_masked_mean_or_none",
        {"torch": fake_torch, "dist": fake_dist},
    )

    avg = helper(fake_torch.tensor(2.0), fake_torch.tensor(4.0), process_group="dp")

    assert avg.item() == pytest.approx(0.5)
    assert fake_dist.calls == [("sum", "dp")]


def test_tt_kl_helper_allows_local_zero_mask_rank_to_participate():
    fake_torch = _FakeTorch()

    class _FakeReduceOp:
        SUM = "sum"

    class _FakeDist:
        ReduceOp = _FakeReduceOp

        @staticmethod
        def is_available():
            return True

        @staticmethod
        def is_initialized():
            return True

        @staticmethod
        def get_world_size(group=None):
            del group
            return 2

        @staticmethod
        def all_reduce(tensor, op=None, group=None):
            del op, group
            tensor.array[:] = [3.0, 6.0]

    helper = _exec_function_from_source(
        ROOT / "slime" / "utils" / "tt_kl_utils.py",
        "distributed_masked_mean_or_none",
        {"torch": fake_torch, "dist": _FakeDist},
    )

    avg = helper(fake_torch.tensor(0.0), fake_torch.tensor(0.0), process_group="dp")

    assert avg.item() == pytest.approx(0.5)


def test_tt_kl_helper_returns_none_for_global_zero_mask():
    fake_torch = _FakeTorch()

    class _FakeDist:
        @staticmethod
        def is_available():
            return False

        @staticmethod
        def is_initialized():
            return False

    helper = _exec_function_from_source(
        ROOT / "slime" / "utils" / "tt_kl_utils.py",
        "distributed_masked_mean_or_none",
        {"torch": fake_torch, "dist": _FakeDist},
    )

    assert helper(fake_torch.tensor(0.0), fake_torch.tensor(0.0), process_group=None) is None


def test_tt_kl_megatron_path_leaves_advantages_when_global_mask_zero():
    fake_torch = _FakeTorch()
    local_fn = _exec_function_from_source(
        ROOT / "slime" / "backends" / "megatron_utils" / "loss.py",
        "apply_tt_kl_to_advantages",
        {
            "Namespace": Namespace,
            "RolloutBatch": dict,
            "torch": fake_torch,
            "distributed_masked_mean_or_none": _local_masked_mean_or_none,
        },
    )
    advantages = [fake_torch.tensor([0.5, 0.5])]
    rollout_data = {
        "ref_log_probs": [fake_torch.tensor([-0.3, -0.4])],
        "loss_masks": [fake_torch.tensor([0, 0])],
    }
    sampled = [fake_torch.tensor([-0.2, -0.5])]
    args = Namespace(kl_coef=0.1)

    local_fn(args, rollout_data, advantages, sampled)

    assert advantages[0].tolist() == pytest.approx([0.5, 0.5])
    assert "tt_kl_policy_base" not in rollout_data


def test_tt_kl_megatron_path_calls_helper_for_empty_local_partition():
    fake_torch = _FakeTorch()
    seen = {}

    class _FakeMpu:
        @staticmethod
        def get_context_parallel_world_size():
            return 1

        @staticmethod
        def get_data_parallel_group(with_context_parallel=False):
            seen["with_context_parallel"] = with_context_parallel
            return "dp"

    def _recording_mean(sum_delta, sum_mask, *, process_group=None):
        seen["called"] = True
        seen["process_group"] = process_group
        seen["sum_delta"] = sum_delta.item()
        seen["sum_mask"] = sum_mask.item()
        return None

    local_fn = _exec_function_from_source(
        ROOT / "slime" / "backends" / "megatron_utils" / "loss.py",
        "apply_tt_kl_to_advantages",
        {
            "Namespace": Namespace,
            "RolloutBatch": dict,
            "torch": fake_torch,
            "mpu": _FakeMpu,
            "distributed_masked_mean_or_none": _recording_mean,
        },
    )
    rollout_data = {"ref_log_probs": [], "loss_masks": []}
    args = Namespace(kl_coef=0.1, evolving_gym_mode="tt_discover")

    local_fn(args, rollout_data, [], [])

    assert seen == {
        "with_context_parallel": False,
        "called": True,
        "process_group": "dp",
        "sum_delta": 0.0,
        "sum_mask": 0.0,
    }
    assert "tt_kl_policy_base" not in rollout_data


def test_tt_kl_megatron_path_rejects_mismatched_sample_counts():
    fake_torch = _FakeTorch()
    local_fn = _exec_function_from_source(
        ROOT / "slime" / "backends" / "megatron_utils" / "loss.py",
        "apply_tt_kl_to_advantages",
        {
            "Namespace": Namespace,
            "RolloutBatch": dict,
            "torch": fake_torch,
            "distributed_masked_mean_or_none": _local_masked_mean_or_none,
        },
    )
    rollout_data = {
        "ref_log_probs": [fake_torch.tensor([-0.3])],
        "loss_masks": [fake_torch.tensor([1])],
    }
    args = Namespace(kl_coef=0.1)

    with pytest.raises(ValueError, match="same sample count"):
        local_fn(args, rollout_data, [], [fake_torch.tensor([0.5])])


def test_tt_kl_megatron_path_rejects_context_parallel():
    fake_torch = _FakeTorch()

    class _FakeMpu:
        @staticmethod
        def get_context_parallel_world_size():
            return 2

        @staticmethod
        def get_data_parallel_group(with_context_parallel=False):
            del with_context_parallel
            return "dp"

    local_fn = _exec_function_from_source(
        ROOT / "slime" / "backends" / "megatron_utils" / "loss.py",
        "apply_tt_kl_to_advantages",
        {
            "Namespace": Namespace,
            "RolloutBatch": dict,
            "torch": fake_torch,
            "mpu": _FakeMpu,
            "distributed_masked_mean_or_none": _local_masked_mean_or_none,
        },
    )
    advantages = [fake_torch.tensor([0.5, 0.5])]
    rollout_data = {
        "ref_log_probs": [fake_torch.tensor([-0.3, -0.4])],
        "loss_masks": [fake_torch.tensor([1, 1])],
    }
    sampled = [fake_torch.tensor([-0.2, -0.5])]
    args = Namespace(kl_coef=0.1, evolving_gym_mode="tt_discover")

    with pytest.raises(NotImplementedError, match="context_parallel_size > 1"):
        local_fn(args, rollout_data, advantages, sampled)


def test_tt_kl_megatron_path_uses_dp_group_for_tt_mode():
    fake_torch = _FakeTorch()
    seen = {}

    class _FakeMpu:
        @staticmethod
        def get_context_parallel_world_size():
            return 1

        @staticmethod
        def get_data_parallel_group(with_context_parallel=False):
            seen["with_context_parallel"] = with_context_parallel
            return "dp"

    def _recording_mean(sum_delta, sum_mask, *, process_group=None):
        seen["process_group"] = process_group
        return sum_delta / sum_mask

    local_fn = _exec_function_from_source(
        ROOT / "slime" / "backends" / "megatron_utils" / "loss.py",
        "apply_tt_kl_to_advantages",
        {
            "Namespace": Namespace,
            "RolloutBatch": dict,
            "torch": fake_torch,
            "mpu": _FakeMpu,
            "distributed_masked_mean_or_none": _recording_mean,
        },
    )
    advantages = [fake_torch.tensor([0.5, 0.5])]
    rollout_data = {
        "ref_log_probs": [fake_torch.tensor([-0.3, -0.4])],
        "loss_masks": [fake_torch.tensor([1, 1])],
    }
    sampled = [fake_torch.tensor([-0.2, -0.5])]
    args = Namespace(kl_coef=0.1, evolving_gym_mode="tt_discover")

    local_fn(args, rollout_data, advantages, sampled)

    assert seen == {"with_context_parallel": False, "process_group": "dp"}


def test_tt_kl_fsdp_path_uses_shared_dp_helper():
    source = (ROOT / "slime" / "backends" / "fsdp_utils" / "actor.py").read_text(encoding="utf-8")

    assert "from slime.utils.tt_kl_utils import distributed_masked_mean_or_none" in source
    assert "distributed_masked_mean_or_none(delta_sum, mask_sum, process_group=self.dp_group)" in source
    assert "if mask_sum is not None and mask_sum.item() > 0:" not in source


def test_megatron_policy_loss_skips_train_entropy_when_coef_zero():
    source = (ROOT / "slime" / "backends" / "megatron_utils" / "loss.py").read_text(encoding="utf-8")

    assert "compute_train_entropy = args.entropy_coef != 0" in source
    assert "with_entropy=compute_train_entropy" in source
    assert "entropy_loss = pg_loss.detach().new_zeros(())" in source
    assert "entropy_loss_skipped = pg_loss.detach().new_tensor(1.0)" in source


def test_fsdp_logprob_helper_skips_entropy_softmax_when_disabled():
    calls = {"softmax": 0, "log_softmax": 0}

    class _FakeTorchForEntropy(_FakeTorch):
        Tensor = _FakeTensor

        @staticmethod
        def softmax(*args, **kwargs):
            del args, kwargs
            calls["softmax"] += 1
            raise AssertionError("softmax should not be called when with_entropy=False")

        @staticmethod
        def log_softmax(*args, **kwargs):
            del args, kwargs
            calls["log_softmax"] += 1
            raise AssertionError("log_softmax should not be called when with_entropy=False")

    def _gather_log_probs_packed(*args, **kwargs):
        del args, kwargs
        return _FakeTensor([0.0, 0.0])

    fn = _exec_function_from_source(
        ROOT / "slime" / "backends" / "fsdp_utils" / "actor.py",
        "get_logprob_and_entropy",
        {
            "torch": _FakeTorchForEntropy,
            "gather_log_probs_packed": _gather_log_probs_packed,
        },
    )

    log_probs, entropy = fn(
        logits=_FakeTensor([[0.1, 0.2], [0.2, 0.3], [0.3, 0.4]]),
        target_tokens=_FakeTensor([1, 1, 1]),
        allow_compile=False,
        with_entropy=False,
    )

    assert log_probs.tolist() == [0.0, 0.0]
    assert entropy is None
    assert calls == {"softmax": 0, "log_softmax": 0}


def test_fsdp_logprob_only_entropy_follows_rollout_flag():
    source = (ROOT / "slime" / "backends" / "fsdp_utils" / "actor.py").read_text(encoding="utf-8")

    assert "with_entropy=self.args.use_rollout_entropy" in source
    assert 'if store_prefix == "" and entropy_result is not None:' in source


def test_tt_kl_fsdp_path_calls_helper_for_empty_local_partition():
    fake_torch = _FakeTorch()
    seen = {}

    class _StopAfterKl(Exception):
        pass

    class _FakeTorchForFsdp(_FakeTorch):
        @staticmethod
        def cat(values, dim=0):
            del values, dim
            raise _StopAfterKl()

    def _get_logprob_and_entropy(**kwargs):
        del kwargs
        return fake_torch.tensor([0.0]), None

    def _unpack_sequences(_packed_batch):
        return []

    def _recording_mean(sum_delta, sum_mask, *, process_group=None):
        seen["called"] = True
        seen["process_group"] = process_group
        seen["sum_delta"] = sum_delta.item()
        seen["sum_mask"] = sum_mask.item()
        return None

    train_step = _exec_method_from_source(
        ROOT / "slime" / "backends" / "fsdp_utils" / "actor.py",
        "FSDPTrainRayActor",
        "_train_step",
        {
            "torch": _FakeTorchForFsdp,
            "get_logprob_and_entropy": _get_logprob_and_entropy,
            "unpack_sequences": _unpack_sequences,
            "distributed_masked_mean_or_none": _recording_mean,
        },
    )
    actor = Namespace(
        args=Namespace(
            true_on_policy_mode=False,
            rollout_temperature=1.0,
            use_rollout_logprobs=True,
            evolving_gym_mode="tt_discover",
            kl_coef=0.1,
            entropy_coef=0.0,
            advantage_estimator="grpo",
        ),
        dp_group="dp",
        model=lambda **_kwargs: Namespace(logits=fake_torch.tensor([[0.0]])),
        _get_model_inputs_args=lambda _packed_batch: {},
    )

    with pytest.raises(_StopAfterKl):
        train_step(actor, {"tokens": fake_torch.tensor([1])}, reported_accum=None, mbs_id=0, grad_accum=1)

    assert seen == {
        "called": True,
        "process_group": "dp",
        "sum_delta": 0.0,
        "sum_mask": 0.0,
    }


def test_evolving_gym_rollout_flushes_tt_sampler_after_temp_database_update():
    source = (ROOT / "slime" / "rollout" / "sglang_rollout.py").read_text(encoding="utf-8")

    update_idx = source.index("gym.database.update_database_from_temp(verbose=True)")
    flush_idx = source.index("gym.flush_tt_sampler_execution(", update_idx)
    success_idx = source.index('print(f"[SUCCESS] Rollout {rollout_id} database update")', update_idx)

    assert update_idx < flush_idx < success_idx


def test_rollout_checkpoint_save_flushes_tt_sampler_after_database_save():
    source = (ROOT / "slime" / "rollout" / "data_source.py").read_text(encoding="utf-8")

    save_idx = source.index("gym.database.save(database_path, rollout_id)")
    flush_idx = source.index("tt_sampler.flush()", save_idx)
    state_dict_idx = source.index("state_dict = {", save_idx)

    assert save_idx < flush_idx < state_dict_idx
