# Modified from the version distributed with ThetaEvolve for Discovery Frontier.
import abc
import logging
import os
import random
from datetime import timedelta

import ray
import torch
import torch.distributed as dist

import slime.utils.eval_config
from slime.ray.ray_actor import RayActor
from slime.utils.distributed_utils import init_gloo_group
from slime.utils.logging_utils import configure_logger, finish_tracking
from slime.utils.memory_utils import clear_memory, print_memory

logger = logging.getLogger(__name__)
_GPU_PHASED_TRAIN_MASTER_PORT_ENV = "TT_GPU_PHASED_TRAIN_MASTER_PORT"
_QWEN38_27B_PROVIDER_PATH = (
    "tools.qwen38_27b_bridge.qwen38_27b_bridge_model_provider"
)


def _local_gpu_ordinal(raw_gpu_id, visible_devices):
    raw = str(raw_gpu_id)
    if isinstance(raw_gpu_id, float) and raw_gpu_id.is_integer():
        raw = str(int(raw_gpu_id))
    if raw in visible_devices:
        return visible_devices.index(raw)
    if raw.isdigit() and 0 <= int(raw) < len(visible_devices):
        return int(raw)
    raise RuntimeError(
        "Ray GPU identity is absent from CUDA_VISIBLE_DEVICES: "
        f"gpu={raw!r} visible={visible_devices}"
    )


def get_local_gpu_id():
    raw_gpu_id = ray.get_gpu_ids()[0]
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is None:
        return raw_gpu_id
    visible_devices = [token.strip() for token in cvd.split(",") if token.strip()]
    return _local_gpu_ordinal(raw_gpu_id, visible_devices)


def _validate_qwen38_rank_device(args, *, rank: int, local_rank: int) -> None:
    if getattr(args, "custom_model_provider_path", None) != _QWEN38_27B_PROVIDER_PATH:
        return
    expected = rank % int(args.num_gpus_per_node)
    if int(args.num_gpus_per_node) != 8 or local_rank != expected:
        raise RuntimeError(
            "Qwen3.8 training rank/GPU placement mismatch: "
            f"rank={rank} local_rank={local_rank} expected={expected} "
            f"num_gpus_per_node={args.num_gpus_per_node}"
        )


class TrainRayActor(RayActor):
    def __init__(self, world_size, rank, master_addr, master_port):
        configure_logger()

        self._world_size = world_size
        self._rank = rank
        if master_addr:
            self.master_addr, self.master_port = master_addr, master_port
        else:
            phased_master_port = os.environ.get(
                _GPU_PHASED_TRAIN_MASTER_PORT_ENV,
                "",
            )
            if phased_master_port:
                if not phased_master_port.isdigit() or not (
                    0 < int(phased_master_port) <= 65535
                ):
                    raise RuntimeError(
                        "phased training master port lease is invalid: "
                        f"{phased_master_port!r}"
                    )
                expected_port = int(phased_master_port)
                self.master_addr, self.master_port = (
                    self._get_current_node_ip_and_free_port(
                        start_port=expected_port
                    )
                )
                if self.master_port != expected_port:
                    raise RuntimeError(
                        "phased training master port is unavailable inside "
                        f"its job-scoped lease: expected {expected_port}, "
                        f"got {self.master_port}"
                    )
            else:
                self.master_addr, self.master_port = (
                    self._get_current_node_ip_and_free_port(
                        start_port=random.randint(20000, 21000)
                    )
                )

        os.environ["MASTER_ADDR"] = self.master_addr
        os.environ["MASTER_PORT"] = str(self.master_port)
        os.environ["WORLD_SIZE"] = str(self._world_size)
        os.environ["RANK"] = str(self._rank)
        # TODO: currently this doesn't work as ray has already set torch.cuda.device_count().
        # os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        # os.environ["LOCAL_RANK"] = str(ray.get_gpu_ids()[0])
        os.environ["LOCAL_RANK"] = str(get_local_gpu_id())

    def init(self, args, role, with_ref=False, with_opd_teacher=False):
        self.args = args
        self.role = role
        self.with_ref = with_ref
        self.with_opd_teacher = with_opd_teacher

        torch.serialization.add_safe_globals([slime.utils.eval_config.EvalDatasetConfig])

        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        _validate_qwen38_rank_device(
            args,
            rank=self._rank,
            local_rank=local_rank,
        )
        torch.cuda.set_device(f"cuda:{local_rank}")

        # Use hybrid backend when FSDP CPU offload is enabled with a CPU backend
        backend = args.distributed_backend
        if getattr(args, "fsdp_cpu_offload", False) and getattr(args, "fsdp_cpu_backend", None):
            cpu_backend = args.fsdp_cpu_backend
            backend = f"cpu:{cpu_backend},cuda:{args.distributed_backend}"
            logger.info(f"FSDP CPU offload enabled, using hybrid backend: {backend}")

        dist.init_process_group(
            backend=backend,
            timeout=timedelta(minutes=args.distributed_timeout_minutes),
        )
        init_gloo_group()

        args.rank = dist.get_rank()
        args.world_size = dist.get_world_size()

        try:
            if torch.version.hip is not None:
                logger.info("Detected ROCm/HIP environment, skipping NUMA affinity setup")
                # will find the coresponding API to implement ROCm version as below
            else:
                import pynvml

                pynvml.nvmlInit()

                local_rank = int(os.environ["RANK"]) % args.num_gpus_per_node

                handle = pynvml.nvmlDeviceGetHandleByIndex(local_rank)
                pynvml.nvmlDeviceSetCpuAffinity(handle)

                logger.info(f"Set NUMA affinity for GPU {local_rank}")
                pynvml.nvmlShutdown()

        except ImportError:
            logger.info("Warning: pynvml not available, skipping NUMA affinity setup")
        except Exception as e:
            logger.info(f"Warning: Failed to set NUMA affinity: {e}")

    def clear_memory(self):
        print_memory("before TrainRayActor.clear_memory")
        clear_memory()
        print_memory("after TrainRayActor.clear_memory")

    def close_tracking(self):
        args = getattr(self, "args", None)
        if args is None:
            return
        finish_tracking(args)

    @abc.abstractmethod
    def sleep(self, tags):
        raise NotImplementedError

    @abc.abstractmethod
    def wake_up(self, tags):
        raise NotImplementedError

    @abc.abstractmethod
    def train(self, rollout_id, rollout_data_ref):
        raise NotImplementedError

    @abc.abstractmethod
    def save_model(self, rollout_id, force_sync=False):
        raise NotImplementedError

    @abc.abstractmethod
    def update_weights(self):
        raise NotImplementedError

    @abc.abstractmethod
    def connect_actor_critic(self, critic_group):
        raise NotImplementedError

    @abc.abstractmethod
    def _get_parallel_config(self):
        raise NotImplementedError

    def set_rollout_manager(self, rollout_manager):
        self.rollout_manager = rollout_manager
        if self.args.rank == 0:
            ray.get(self.rollout_manager.set_train_parallel_config.remote(self.train_parallel_config))
