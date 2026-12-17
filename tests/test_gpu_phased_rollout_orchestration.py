from __future__ import annotations

import asyncio
import importlib
import json
import signal
import sys
from dataclasses import dataclass, replace
from types import ModuleType, SimpleNamespace

import pytest


def _module(name: str, **attributes) -> ModuleType:
    module = ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    return module


def _import_rollout_manager_class(monkeypatch):
    """Import the undecorated manager with GPU/runtime packages stubbed out."""

    ray = _module("ray")

    def remote(value=None, **_resources):
        if value is None:
            return lambda wrapped: wrapped
        return value

    ray.remote = remote
    ray.get = lambda value: value
    ray.get_gpu_ids = lambda: []
    ray_util = _module("ray.util", get_node_ip_address=lambda: "127.0.0.1")
    ray.util = ray_util
    scheduling = _module(
        "ray.util.scheduling_strategies",
        PlacementGroupSchedulingStrategy=object,
    )
    constants = _module(
        "sglang.srt.constants",
        GPU_MEMORY_TYPE_CUDA_GRAPH="cuda_graph",
        GPU_MEMORY_TYPE_KV_CACHE="kv_cache",
        GPU_MEMORY_TYPE_WEIGHTS="weights",
    )

    class _Lock:
        @classmethod
        def options(cls, **_options):
            return SimpleNamespace(remote=lambda: object())

    fake_modules = {
        "ray": ray,
        "ray.util": ray_util,
        "ray.util.scheduling_strategies": scheduling,
        "sglang.srt.constants": constants,
        "slime.backends.sglang_utils.sglang_engine": _module(
            "slime.backends.sglang_utils.sglang_engine",
            SGLangEngine=object,
        ),
        "slime.rollout.base_types": _module(
            "slime.rollout.base_types",
            call_rollout_fn=lambda *args, **kwargs: None,
        ),
        "slime.utils.async_utils": _module(
            "slime.utils.async_utils",
            run=asyncio.run,
        ),
        "slime.utils.logging_utils": _module(
            "slime.utils.logging_utils",
            configure_logger=lambda: None,
            finish_tracking=lambda *_args, **_kwargs: None,
            init_tracking=lambda *args, **kwargs: None,
        ),
        "slime.utils.health_monitor": _module(
            "slime.utils.health_monitor",
            RolloutHealthMonitor=object,
        ),
        "slime.utils.http_utils": _module(
            "slime.utils.http_utils",
            _wrap_ipv6=lambda value: value,
            find_available_port=lambda *args, **kwargs: 1,
            get_host_info=lambda: ("127.0.0.1", "host"),
            init_http_client=lambda _args: None,
            is_port_available=lambda _port: True,
        ),
        "slime.utils.metric_utils": _module(
            "slime.utils.metric_utils",
            MetricChecker=object,
            compute_pass_rate=lambda *args, **kwargs: 0.0,
            compute_rollout_step=lambda *args, **kwargs: 0,
            compute_statistics=lambda *args, **kwargs: {},
            dict_add_prefix=lambda value, _prefix: value,
            has_repetition=lambda *_args, **_kwargs: False,
        ),
        "slime.utils.misc": _module(
            "slime.utils.misc",
            Box=dict,
            group_by=lambda values, _key: values,
            load_function=lambda _path: None,
        ),
        "slime.utils.seqlen_balancing": _module(
            "slime.utils.seqlen_balancing",
            get_seqlen_balanced_partitions=lambda *args, **kwargs: [],
        ),
        "slime.ray.utils": _module(
            "slime.ray.utils",
            NOSET_VISIBLE_DEVICES_ENV_VARS_LIST=(),
            Lock=_Lock,
        ),
    }
    for name, module in fake_modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, "slime.ray.rollout", raising=False)
    rollout = importlib.import_module("slime.ray.rollout")
    return rollout.RolloutManager, rollout


def _import_train_actor_module(monkeypatch):
    """Import train_actor without depending on a local Ray or Torch runtime."""

    class RayActor:
        pass

    torch = _module("torch")
    torch.__path__ = []
    torch_distributed = _module("torch.distributed")
    torch.distributed = torch_distributed
    fake_modules = {
        "ray": _module("ray", get_gpu_ids=lambda: [0]),
        "torch": torch,
        "torch.distributed": torch_distributed,
        "slime.utils.eval_config": _module(
            "slime.utils.eval_config",
            EvalDatasetConfig=object,
        ),
        "slime.ray.ray_actor": _module(
            "slime.ray.ray_actor",
            RayActor=RayActor,
        ),
        "slime.utils.distributed_utils": _module(
            "slime.utils.distributed_utils",
            init_gloo_group=lambda: None,
        ),
        "slime.utils.logging_utils": _module(
            "slime.utils.logging_utils",
            configure_logger=lambda: None,
            finish_tracking=lambda _args: None,
        ),
        "slime.utils.memory_utils": _module(
            "slime.utils.memory_utils",
            clear_memory=lambda: None,
            print_memory=lambda _message: None,
        ),
    }
    for name, module in fake_modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, "slime.ray.train_actor", raising=False)
    return importlib.import_module("slime.ray.train_actor")


@pytest.mark.parametrize("inherited", ("true", "false"))
def test_qwen38_rollout_restores_pauseable_cuda_graph_with_scheduler_guard(
    monkeypatch,
    inherited,
):
    _manager_class, rollout_module = _import_rollout_manager_class(monkeypatch)
    monkeypatch.setenv("SGLANG_MEMORY_SAVER_CUDA_GRAPH", inherited)

    env_vars = rollout_module._rollout_engine_env_vars(
        SimpleNamespace(
            custom_model_provider_path=rollout_module.QWEN38_27B_PROVIDER_PATH,
        )
    )

    assert env_vars["SGLANG_MEMORY_SAVER_CUDA_GRAPH"] == "true"
    assert env_vars["SLIME_QWEN38_TMS_PRELOAD"] == "1"
    assert "LD_PRELOAD" not in env_vars
    assert "TMS_INIT_ENABLE" not in env_vars


@pytest.mark.parametrize("inherited", ("true", "false"))
def test_non_qwen38_rollout_preserves_memory_saver_cuda_graph(
    monkeypatch,
    inherited,
):
    _manager_class, rollout_module = _import_rollout_manager_class(monkeypatch)
    monkeypatch.setenv("SGLANG_MEMORY_SAVER_CUDA_GRAPH", inherited)

    env_vars = rollout_module._rollout_engine_env_vars(
        SimpleNamespace(custom_model_provider_path=None)
    )

    assert env_vars["SGLANG_MEMORY_SAVER_CUDA_GRAPH"] == inherited
    assert env_vars["SLIME_QWEN38_TMS_PRELOAD"] == "0"


@pytest.mark.parametrize("qwen38", [False, True])
def test_resource_probe_environment_is_explicit_and_qwen38_only(monkeypatch, qwen38):
    from slime.utils.qwen38_resource_probe import RESOURCE_DIR_ENV, THREAD_ENV

    _manager_class, rollout_module = _import_rollout_manager_class(monkeypatch)
    monkeypatch.setenv(RESOURCE_DIR_ENV, "/tmp/qwen38-smoke-resources")
    for key in THREAD_ENV:
        monkeypatch.setenv(key, "32")
    env = rollout_module._rollout_engine_env_vars(SimpleNamespace(
        custom_model_provider_path=rollout_module.QWEN38_27B_PROVIDER_PATH if qwen38 else None))
    if qwen38:
        assert all(env[key] == "1" for key in THREAD_ENV)
        assert env[RESOURCE_DIR_ENV] == "/tmp/qwen38-smoke-resources"
        assert env["NCCL_DEBUG_FILE"].endswith("/nccl.%h.%p.log")
        assert env["TORCH_SHOW_CPP_STACKTRACES"] == "1"
        assert env["SGLANG_MEMORY_SAVER_CUDA_GRAPH"] == "true"
    else:
        assert not set(THREAD_ENV).intersection(env)
        assert RESOURCE_DIR_ENV not in env


@dataclass(frozen=True)
class _PreparedExternalEvaluation:
    preparation_id: str
    child_program_id: str
    evaluation_code: str


@dataclass(frozen=True)
class _ExternalEvaluationPayload:
    result_id: str
    preparation_id: str
    child_program_id: str
    metrics: dict
    artifacts: dict
    runtime_environment_path: str | None = None
    source_runtime_root: str | None = None
    ownership_token: str | None = None


@dataclass(frozen=True)
class _PhasedEvaluationBatch:
    rollout_id: int
    adoptions: tuple = ()


@dataclass(frozen=True)
class _VerifierAttemptIdentity:
    rollout_id: int
    child_attempt_id: str
    child_id: str
    code_sha256: str
    retry_index: int = 0

    @property
    def attempt_key(self):
        return f"{self.rollout_id}:{self.child_attempt_id}:{self.retry_index}"


@dataclass(frozen=True)
class _GPUVerifierRequest:
    identity: _VerifierAttemptIdentity
    problem_id: str
    target_id: str
    code: str
    gpu_target_source: str
    worker_timeout_seconds: int


@dataclass(frozen=True)
class _Adopted:
    result_id: str
    preparation_id: str
    child_program_id: str
    ownership_token: str | None


def _install_phased_runtime_fakes(
    monkeypatch,
    *,
    events,
    generate,
    static_code_gate=lambda _code, _problem: None,
    payload_evaluator=None,
):
    phased_contract = _module(
        "openevolve.phased_verifier",
        ExternalEvaluationPayload=_ExternalEvaluationPayload,
        PhasedEvaluationBatch=_PhasedEvaluationBatch,
        PreparedExternalEvaluation=_PreparedExternalEvaluation,
    )
    backend = _module(
        "openevolve_adapted.examples.gpu_mode.backend_config",
        LOCAL_BACKEND="local_hpc",
        resolve_training_gpu_target_id=lambda *_args, **_kwargs: ("h200", "config"),
        resolve_training_worker_timeout_seconds=lambda: 540,
    )
    evaluator_modular = _module(
        "openevolve_adapted.examples.gpu_mode.evaluators.evaluator_modular",
        _evaluation_result_from_local_payload=payload_evaluator or (lambda payload, _code: SimpleNamespace(
            metrics={"combined_score": payload["score"]},
            artifacts={"verifier_status": "success"},
        )),
        evaluate_static_code_gate=static_code_gate,
    )
    verifier = _module(
        "slime.ray.gpu_phased_verifier",
        GPUVerifierRequest=_GPUVerifierRequest,
        VerifierAttemptIdentity=_VerifierAttemptIdentity,
    )

    def apply_result(_args, sample, result, **_kwargs):
        events.append(("apply", result.child_program.id))
        return {"reward": 1.0}

    def finalize(_args, rollout_id, _data_source, generated):
        events.append(("rollout_commit", rollout_id))
        return SimpleNamespace(samples=generated.groups, metrics={"committed": True})

    reward_module = _module(
        "slime.rollout.rm_hub.evolving_gym_rm",
        apply_evolving_gym_result=apply_result,
    )
    rollout_module = _module(
        "slime.rollout.sglang_rollout",
        generate_phased_rollout=generate,
        finalize_phased_rollout=finalize,
    )
    for name, module in {
        "openevolve.phased_verifier": phased_contract,
        "openevolve_adapted.examples.gpu_mode.backend_config": backend,
        "openevolve_adapted.examples.gpu_mode.evaluators.evaluator_modular": evaluator_modular,
        "slime.ray.gpu_phased_verifier": verifier,
        "slime.rollout.rm_hub.evolving_gym_rm": reward_module,
        "slime.rollout.sglang_rollout": rollout_module,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)


class _SuccessfulPool:
    def __init__(self, events, *, capacity=4, completion_order=None):
        self.events = events
        self.capacity = capacity
        self.completion_order = completion_order
        self.dispatch_sizes = []
        self.closed = False

    def canary(self, **kwargs):
        assert callable(kwargs.get("cancellation_requested"))
        self.events.append(("canary",))

    def available_slot_count(self):
        return self.capacity

    def assert_quiescent(self):
        self.events.append(("quiescent",))

    @staticmethod
    def _outcome(index, request):
        return SimpleNamespace(
            identity=request.identity,
            is_infra_failure=False,
            retryable=False,
            infra_error=None,
            payload={"score": float(index + 1)},
            source_runtime_environment_path=f"/actor/{request.identity.child_id}",
            source_runtime_root="/actor",
            ownership_token=f"token-{request.identity.child_id}",
        )

    def dispatch(
        self,
        requests,
        *,
        on_final_outcome,
        cancellation_requested=None,
    ):
        assert callable(cancellation_requested)
        assert callable(on_final_outcome)
        self.dispatch_sizes.append(len(requests))
        self.events.append(("dispatch", tuple(item.identity.child_id for item in requests)))
        outcomes = [
            self._outcome(index, request)
            for index, request in enumerate(requests)
        ]
        completion_order = (
            tuple(range(len(requests)))
            if self.completion_order is None
            else tuple(self.completion_order)
        )
        assert sorted(completion_order) == list(range(len(requests)))
        for index in completion_order:
            on_final_outcome(index, requests[index], outcomes[index])
        return outcomes

    def relinquish_runtime(self, identity, token):
        self.events.append(("relinquish", identity.child_id, token))
        return True

    def close(self):
        self.closed = True
        self.events.append(("pool_close",))

    def closure_status(self):
        return {
            "closed": self.closed,
            "closure_proven": self.closed,
            "terminal_close_failures": (),
        }


class _NonQuiescentPool(_SuccessfulPool):
    def assert_quiescent(self):
        self.events.append(("quiescent_failed",))
        raise RuntimeError("attempt closure was not proven")


class _MidDispatchFailurePool(_SuccessfulPool):
    def dispatch(
        self,
        requests,
        *,
        on_final_outcome,
        cancellation_requested=None,
    ):
        assert callable(cancellation_requested)
        assert callable(on_final_outcome)
        self.dispatch_sizes.append(len(requests))
        self.events.append(("dispatch", tuple(item.identity.child_id for item in requests)))
        outcomes = [
            self._outcome(index, request)
            for index, request in enumerate(requests)
        ]
        for index in range(min(4, len(requests))):
            on_final_outcome(index, requests[index], outcomes[index])
        self.events.append(("dispatch_failed",))
        raise RuntimeError("injected mid-dispatch verifier failure")


class _RelinquishFailurePool(_SuccessfulPool):
    def relinquish_runtime(self, identity, token):
        self.events.append(("relinquish_failed", identity.child_id, token))
        return False


class _RetrySuccessPool(_SuccessfulPool):
    def dispatch(
        self,
        requests,
        *,
        on_final_outcome,
        cancellation_requested=None,
    ):
        assert len(requests) == 1
        assert callable(cancellation_requested)
        assert callable(on_final_outcome)
        self.dispatch_sizes.append(len(requests))
        retry_request = replace(
            requests[0],
            identity=replace(requests[0].identity, retry_index=1),
        )
        outcome = self._outcome(0, retry_request)
        self.events.append(("retry_callback", outcome.identity.retry_index))
        on_final_outcome(0, retry_request, outcome)
        return [outcome]


class _FakeGym:
    def __init__(self, events):
        self.events = events
        self.config = SimpleNamespace(template_variables={"GPU_VERIFIER_TARGET": "h200"})
        self.evaluator = SimpleNamespace(
            adopt_external_evaluation=self._adopt,
            release_external_evaluation=self._release,
        )
        self.abort_calls = []
        self.released = []

    def _current_problem_type(self):
        return "trimul"

    def prepare_response_for_external_verifier(self, _response, _parent, context):
        index = int(context["child_attempt_id"].split("-")[-1])
        self.events.append(("prepare", index))
        return _PreparedExternalEvaluation(
            preparation_id=f"preparation-{index}",
            child_program_id=f"child-{index}",
            evaluation_code=f"code-{index}",
        )

    def _adopt(self, payload):
        self.events.append(("adopt", payload.child_program_id))
        return _Adopted(
            result_id=payload.result_id,
            preparation_id=payload.preparation_id,
            child_program_id=payload.child_program_id,
            ownership_token=payload.ownership_token,
        )

    def _release(self, adopted):
        self.events.append(("release", adopted.child_program_id))
        self.released.append(adopted)
        return True

    async def finalize_prepared_response(self, prepared, adopted, **kwargs):
        assert kwargs == {"sampler_save": False, "strict_core_mutations": True}
        assert adopted.child_program_id == prepared.child_program_id
        self.events.append(("finalize", prepared.child_program_id))
        return SimpleNamespace(
            child_program=SimpleNamespace(id=prepared.child_program_id),
            child_metrics={"combined_score": 1.0},
        )

    def abort_phased_tt_execution(self, **kwargs):
        self.events.append(("abort", kwargs["rollout_id"], kwargs["reason"]))
        self.abort_calls.append(kwargs)

    def activate_phased_tt_execution_commit(self, rollout_id):
        self.events.append(("selection_commit", rollout_id))


def _sample(index: int):
    return SimpleNamespace(
        index=index,
        response=f"response-{index}",
        reward=None,
        metadata={
            "parent_program": object(),
            "tt_context": {"child_attempt_id": f"attempt-{index}"},
            "tt_gpu_phased_enqueue_sequence": index,
        },
    )


def _manager_for_phased_test(manager_class, *, gym, pool, events):
    manager = object.__new__(manager_class)
    manager.args = SimpleNamespace(save="/tmp/test-output", hf_checkpoint="model")
    manager.data_source = SimpleNamespace(
        evolving_gym_manager=SimpleNamespace(gym=gym),
    )
    manager._gpu_phased_verifier_pool = pool
    manager._gpu_phased_canary_complete = False
    manager._gpu_phased_expected_rollout_id = 0
    manager._gpu_phased_poisoned = False
    manager._validate_gpu_phased_contract = lambda: None
    manager._gpu_phased_cancellation_requested = lambda: False
    manager._offload_gpu_phased_rollout_engines = lambda: events.append(("offload",))
    manager._gpu_phased_engine_processes = []
    manager.all_rollout_engines = []
    return manager


def _manager_for_contract_test(manager_class, **overrides):
    values = {
        "evolving_gym": True,
        "evolving_gym_mode": "tt_discover",
        "rm_type": "evolving-gym",
        "rollout_function_path": "slime.rollout.sglang_rollout.generate_rollout",
        "colocate": True,
        "offload_train": True,
        "offload_rollout": True,
        "actor_num_nodes": 1,
        "actor_num_gpus_per_node": 4,
        "num_gpus_per_node": 4,
        "rollout_num_gpus": 4,
        "rollout_num_gpus_per_engine": 1,
        "sglang_dp_size": 1,
        "sglang_pp_size": 1,
        "prefill_num_servers": None,
        "partial_rollout": False,
        "rollout_global_dataset": False,
        "group_rm": False,
        "rollout_external": False,
        "use_distributed_post": False,
        "use_fault_tolerance": False,
        "tt_batch_audit_enabled": False,
        "use_critic": False,
        "debug_train_only": False,
        "debug_rollout_only": False,
        "load_debug_rollout_data": None,
        "buffer_filter_path": None,
        "custom_generate_function_path": None,
        "custom_rm_path": None,
        "custom_rollout_log_function_path": None,
        "custom_eval_rollout_log_function_path": None,
        "dynamic_sampling_filter_path": None,
        "rollout_sample_filter_path": None,
        "rollout_all_samples_process_path": None,
        "eval_interval": None,
    }
    values.update(overrides)
    manager = object.__new__(manager_class)
    manager.args = SimpleNamespace(**values)
    manager.custom_reward_post_process_func = None
    manager.custom_convert_samples_to_train_data_func = None
    return manager


@pytest.mark.parametrize(
    ("override", "expected"),
    [
        ({"eval_interval": 1}, "eval_interval"),
        ({"rollout_global_dataset": True}, "rollout_global_dataset"),
        ({"rollout_external": True}, "rollout_external"),
        ({"use_distributed_post": True}, "use_distributed_post"),
        ({"use_fault_tolerance": True}, "use_fault_tolerance"),
        (
            {"check_weight_update_equal": True},
            "check_weight_update_equal",
        ),
        ({"tt_batch_audit_enabled": True}, "legacy_evidence"),
    ],
)
def test_runtime_contract_rejects_incompatible_data_modes(
    monkeypatch,
    override,
    expected,
):
    manager_class, _rollout_module = _import_rollout_manager_class(monkeypatch)
    manager = _manager_for_contract_test(manager_class, **override)

    with pytest.raises(ValueError, match=expected):
        manager._validate_gpu_phased_contract()


def test_runtime_contract_derives_four_single_gpu_engines_and_slots(monkeypatch):
    manager_class, _rollout_module = _import_rollout_manager_class(monkeypatch)
    manager = _manager_for_contract_test(manager_class)

    slot_count = manager._validate_gpu_phased_contract()

    assert slot_count == 4
    assert manager.args.rollout_num_gpus // manager.args.rollout_num_gpus_per_engine == 4


def test_tts_phased_contract_shares_four_gpus_without_training_offload(monkeypatch):
    manager_class, _module = _import_rollout_manager_class(monkeypatch)
    manager = _manager_for_contract_test(
        manager_class, debug_rollout_only=True, offload_train=False,
        rollout_num_gpus_per_engine=2,
    )
    assert manager._validate_gpu_phased_contract() == 4
    manager.args.offload_rollout = False
    with pytest.raises(ValueError, match="requires rollout offload"):
        manager._validate_gpu_phased_contract()
    manager.args.offload_rollout = True
    manager.args.debug_rollout_only = False
    with pytest.raises(ValueError, match="requires train offload"):
        manager._validate_gpu_phased_contract()


@pytest.mark.parametrize("gpu_count", [4, 8])
@pytest.mark.parametrize("width", [1, 2, 4, 8])
def test_qwen3_phased_engine_width_uses_gpu_pool_not_tp1_whitelist(
    monkeypatch, gpu_count, width,
):
    manager_class, _module = _import_rollout_manager_class(monkeypatch)
    manager = _manager_for_contract_test(
        manager_class, actor_num_gpus_per_node=gpu_count,
        num_gpus_per_node=gpu_count, rollout_num_gpus=gpu_count,
        rollout_num_gpus_per_engine=width,
    )
    if gpu_count % width:
        with pytest.raises(ValueError, match="dividing the GPU pool"):
            manager._validate_gpu_phased_contract()
    else:
        assert manager._validate_gpu_phased_contract() == gpu_count
        assert manager.args.rollout_num_gpus // width == gpu_count // width


@pytest.mark.parametrize("width", [1, 2, 4])
@pytest.mark.parametrize(("train_tp", "train_dp"), [(2, 4), (4, 2)])
def test_qwen38_tp2_or_tp4_engines_keep_eight_verifier_slots(
    monkeypatch, width, train_tp, train_dp,
):
    manager_class, module = _import_rollout_manager_class(monkeypatch)
    manager = _manager_for_contract_test(
        manager_class, custom_model_provider_path=module.QWEN38_27B_PROVIDER_PATH,
        actor_num_gpus_per_node=8, num_gpus_per_node=8, rollout_num_gpus=8,
        rollout_num_gpus_per_engine=width, tensor_model_parallel_size=train_tp,
        pipeline_model_parallel_size=1, context_parallel_size=1,
        expert_model_parallel_size=1, expert_tensor_parallel_size=1,
    )
    if width not in {2, 4}:
        with pytest.raises(ValueError, match="rollout engine width 2 or 4"):
            manager._validate_gpu_phased_contract()
    else:
        assert manager._validate_gpu_phased_contract() == 8
        assert manager.args.rollout_num_gpus // width == 8 // width
        assert manager.args.tensor_model_parallel_size == train_tp
        assert manager.args.actor_num_gpus_per_node // train_tp == train_dp


@pytest.mark.parametrize("train_tp", [1, 3, 8])
def test_qwen38_phased_contract_rejects_unsupported_training_tp(monkeypatch, train_tp):
    manager_class, module = _import_rollout_manager_class(monkeypatch)
    manager = _manager_for_contract_test(
        manager_class, custom_model_provider_path=module.QWEN38_27B_PROVIDER_PATH,
        actor_num_gpus_per_node=8, num_gpus_per_node=8, rollout_num_gpus=8,
        rollout_num_gpus_per_engine=2, tensor_model_parallel_size=train_tp,
        pipeline_model_parallel_size=1, context_parallel_size=1,
        expert_model_parallel_size=1, expert_tensor_parallel_size=1,
    )

    with pytest.raises(ValueError, match="tensor_model_parallel_size=2 or 4"):
        manager._validate_gpu_phased_contract()


def test_runtime_contract_derives_eight_single_gpu_engines_and_slots_for_full(
    monkeypatch,
):
    manager_class, _rollout_module = _import_rollout_manager_class(monkeypatch)
    manager = _manager_for_contract_test(
        manager_class,
        actor_num_gpus_per_node=8,
        num_gpus_per_node=8,
        rollout_num_gpus=8,
    )

    slot_count = manager._validate_gpu_phased_contract()

    assert slot_count == 8
    assert (
        manager.args.rollout_num_gpus
        // manager.args.rollout_num_gpus_per_engine
        == 8
    )


@pytest.mark.parametrize(
    ("override", "expected"),
    [
        ({"actor_num_nodes": 2}, "actor_num_nodes=1"),
        ({"actor_num_gpus_per_node": 8}, "exactly 4 or 8 matching"),
        ({"num_gpus_per_node": 8}, "exactly 4 or 8 matching"),
        ({"rollout_num_gpus": 8}, "exactly 4 or 8 matching"),
        (
            {
                "actor_num_gpus_per_node": 6,
                "num_gpus_per_node": 6,
                "rollout_num_gpus": 6,
            },
            "exactly 4 or 8 matching",
        ),
        ({"rollout_num_gpus_per_engine": 3}, "dividing the GPU pool"),
        ({"rollout_num_gpus_per_engine": 0}, "positive rollout engine width"),
        ({"rollout_num_gpus_per_engine": -2}, "positive rollout engine width"),
        ({"rollout_num_gpus_per_engine": 16}, "dividing the GPU pool"),
        ({"sglang_dp_size": 2}, "sglang_dp_size=1"),
        ({"sglang_pp_size": 2}, "sglang_pp_size=1"),
        ({"prefill_num_servers": 1}, "disaggregated prefill"),
    ],
)
def test_runtime_contract_rejects_unsupported_or_mixed_topology(
    monkeypatch,
    override,
    expected,
):
    manager_class, _rollout_module = _import_rollout_manager_class(monkeypatch)
    manager = _manager_for_contract_test(manager_class, **override)

    with pytest.raises(ValueError, match=expected):
        manager._validate_gpu_phased_contract()


def test_phased_dispose_closes_pool_then_explicitly_shuts_down_data_source(
    monkeypatch,
):
    manager_class, _rollout_module = _import_rollout_manager_class(monkeypatch)
    events = []
    manager = object.__new__(manager_class)
    manager.args = SimpleNamespace(tt_gpu_phased_verifier=True)
    manager._gpu_phased_verifier_pool = SimpleNamespace(
        close=lambda: events.append(("pool_close",))
    )
    manager.data_source = SimpleNamespace(
        shutdown=lambda: events.append(("data_source_shutdown",))
    )
    manager._metric_checker = None
    manager._health_monitor = None
    manager._terminate_gpu_phased_rollout_engines = lambda: events.append(
        ("rollout_engines_terminate",)
    )
    manager._terminate_gpu_phased_router = lambda: events.append(
        ("router_terminate",)
    )

    manager.dispose()

    assert events == [
        ("pool_close",),
        ("data_source_shutdown",),
        ("rollout_engines_terminate",),
        ("router_terminate",),
    ]


def test_nonphased_evolving_dispose_also_shuts_down_data_source(monkeypatch):
    manager_class, _rollout_module = _import_rollout_manager_class(monkeypatch)
    events = []
    manager = object.__new__(manager_class)
    manager.args = SimpleNamespace(
        evolving_gym=True,
        tt_gpu_phased_verifier=False,
    )
    manager._gpu_phased_verifier_pool = None
    manager.data_source = SimpleNamespace(
        shutdown=lambda: events.append(("data_source_shutdown",))
    )
    manager._metric_checker = None
    manager._health_monitor = None

    manager.dispose()

    assert events == [("data_source_shutdown",)]


def test_phased_driver_plan_contains_router_guardian_closure(monkeypatch):
    manager_class, _rollout_module = _import_rollout_manager_class(monkeypatch)
    engine = object()
    manager = object.__new__(manager_class)
    manager.args = SimpleNamespace(tt_gpu_phased_verifier=True)
    manager._gpu_phased_driver_plan_published = False
    manager._gpu_phased_router_process = {
        "process_identity_closure": ((41, 401), (42, 402)),
    }
    manager._gpu_phased_engine_processes = [
        {
            "index": 0,
            "engine": engine,
            "process_identity_closure": ((51, 501),),
        }
    ]
    manager._capture_gpu_phased_engine_processes = lambda **_kwargs: None

    plan = manager.get_gpu_phased_driver_cleanup_plan()

    assert plan["auxiliary_process_identity_closure"] == (
        (41, 401),
        (42, 402),
    )
    assert plan["engines"][0]["engine"] is engine
    assert manager._gpu_phased_driver_plan_published is True


def test_phased_manager_dispose_proves_router_closure(monkeypatch, tmp_path):
    manager_class, _rollout_module = _import_rollout_manager_class(monkeypatch)
    from openevolve_adapted.examples.gpu_mode import local_worker_supervisor

    joins = []
    process = SimpleNamespace(join=lambda **kwargs: joins.append(kwargs))
    runtime_root = tmp_path / "router"
    runtime_root.mkdir()
    manager = object.__new__(manager_class)
    manager._gpu_phased_router_process = {
        "process": process,
        "runtime_root": runtime_root,
        "process_identity_closure": ((41, 401), (42, 402)),
    }
    observed = []
    monkeypatch.setattr(
        local_worker_supervisor,
        "cleanup_external_process_closure",
        lambda identities, **_kwargs: observed.append(tuple(identities)) or (),
    )

    manager._terminate_gpu_phased_router()

    assert observed == [((41, 401), (42, 402))]
    assert joins == [{"timeout": 0}]
    assert not runtime_root.exists()
    assert manager._gpu_phased_router_process is None


def test_phased_router_guardian_parent_death_closes_router_tree(
    monkeypatch,
    tmp_path,
):
    _manager_class, rollout_module = _import_rollout_manager_class(monkeypatch)
    from openevolve_adapted.examples.gpu_mode import local_worker_supervisor

    handlers = {}
    cleanup = []

    def arm(**kwargs):
        handlers["parent_death"] = kwargs["cleanup_handler"]
        return True

    def waitpid(_pid, _flags):
        handlers["parent_death"](signal.SIGUSR1, None)
        return 0, 0

    monkeypatch.setattr(
        local_worker_supervisor,
        "arm_subreaper_parent_death_guardian",
        arm,
    )
    monkeypatch.setattr(
        local_worker_supervisor,
        "read_proc_stat",
        lambda pid: SimpleNamespace(
            pid=pid,
            state="S",
            start_time_ticks=1000 + int(pid),
        ),
    )
    monkeypatch.setattr(
        local_worker_supervisor,
        "cleanup_descendants",
        lambda root_pid, **_kwargs: cleanup.append(root_pid) or (),
    )
    monkeypatch.setattr(rollout_module.os, "setsid", lambda: None)
    monkeypatch.setattr(rollout_module.os, "fork", lambda: 777)
    monkeypatch.setattr(rollout_module.os, "waitpid", waitpid)
    monkeypatch.setattr(rollout_module.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(signal, "signal", lambda *_args, **_kwargs: None)
    ledger_path = tmp_path / "router_guardian.json"

    rollout_module._run_gpu_phased_router_guardian(
        lambda _args: None,
        object(),
        expected_parent_pid=123,
        ledger_path=str(ledger_path),
    )

    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert ledger["phase"] == "exited"
    assert ledger["cleanup_reason"] == f"signal:{int(signal.SIGUSR1)}"
    assert ledger["router_pid"] == 777
    assert cleanup == [rollout_module.os.getpid()]


def test_phased_start_router_returns_frozen_guardian_plan(monkeypatch):
    _manager_class, rollout_module = _import_rollout_manager_class(monkeypatch)
    from openevolve_adapted.examples.gpu_mode import local_worker_supervisor

    resolved_router_args = SimpleNamespace()

    class RouterArgs:
        @classmethod
        def from_cli_args(cls, _args, *, use_router_prefix):
            assert use_router_prefix is True
            return resolved_router_args

    monkeypatch.setitem(
        sys.modules,
        "sglang_router.launch_router",
        _module("sglang_router.launch_router", RouterArgs=RouterArgs),
    )
    sys.modules["slime.utils.http_utils"].run_router = lambda _args: None

    class GuardianProcess:
        pid = 4321
        daemon = False

        def __init__(self, process_kwargs):
            self.process_kwargs = process_kwargs

        def start(self):
            Path = __import__("pathlib").Path
            Path(self.process_kwargs["ledger_path"]).write_text(
                json.dumps(
                    {
                        "schema_version": "gpu_phased_router_guardian_v1",
                        "phase": "armed",
                        "guardian_pid": 4321,
                        "guardian_start_time_ticks": 8765,
                        "router_pid": 4322,
                        "router_start_time_ticks": 8766,
                    }
                ),
                encoding="utf-8",
            )

        def is_alive(self):
            return True

    monkeypatch.setattr(
        rollout_module.multiprocessing,
        "get_context",
        lambda _mode: SimpleNamespace(
            Process=lambda **kwargs: GuardianProcess(kwargs["kwargs"])
        ),
    )
    monkeypatch.setattr(
        local_worker_supervisor,
        "read_proc_stat",
        lambda pid: {
            4321: SimpleNamespace(state="S", start_time_ticks=8765),
            4322: SimpleNamespace(state="S", start_time_ticks=8766),
        }[pid],
    )
    clock = iter((0.0, 0.0, 0.0, 4.0))
    monkeypatch.setattr(
        rollout_module.time,
        "monotonic",
        lambda: next(clock, 4.0),
    )
    monkeypatch.setattr(rollout_module.time, "sleep", lambda _seconds: None)
    monkeypatch.setenv("TT_GPU_PHASED_APP_PORT_MIN", "21010")
    monkeypatch.setenv("TT_GPU_PHASED_APP_PORT_MAX", "21254")
    args = SimpleNamespace(
        tt_gpu_phased_verifier=True,
        sglang_router_ip=None,
        sglang_router_port=None,
        sglang_router_request_timeout_secs=30,
        sglang_router_policy=None,
        use_slime_router=False,
        prefill_num_servers=None,
    )

    plan = rollout_module._start_router(args)

    assert plan["process_identity_closure"] == (
        (4321, 8765),
        (4322, 8766),
    )
    assert plan["process"].daemon is True
    assert args.sglang_router_port == 21010
    assert resolved_router_args.prometheus_port == 21011


def test_phased_sglang_ports_use_disjoint_application_lease(monkeypatch):
    _manager_class, rollout_module = _import_rollout_manager_class(monkeypatch)
    monkeypatch.setenv("TT_GPU_PHASED_APP_PORT_MIN", "21010")
    monkeypatch.setenv("TT_GPU_PHASED_APP_PORT_MAX", "21254")
    calls = []

    class FreePort:
        def remote(self, **kwargs):
            calls.append(dict(kwargs))
            return ("127.0.0.1", kwargs.get("start_port", 40000))

    engine = SimpleNamespace(_get_current_node_ip_and_free_port=FreePort())
    args = SimpleNamespace(
        tt_gpu_phased_verifier=True,
        num_gpus_per_node=4,
        rollout_num_gpus=4,
        rollout_num_gpus_per_engine=1,
        prefill_num_servers=None,
        sglang_dp_size=1,
    )

    allocated = rollout_module._allocate_rollout_engine_addr_and_ports_normal(
        args=args,
        num_engines=4,
        rollout_engines=[(index, engine) for index in range(4)],
    )

    assert [item["port"] for item in allocated] == [21012, 21014, 21016, 21018]
    assert [item["nccl_port"] for item in allocated] == [21013, 21015, 21017, 21019]
    assert [item["dist_init_addr"] for item in allocated] == [
        "127.0.0.1:21020",
        "127.0.0.1:21051",
        "127.0.0.1:21082",
        "127.0.0.1:21113",
    ]
    reserved = set()
    for item in allocated:
        reserved.update((item["port"], item["nccl_port"]))
        dist_start = int(item["dist_init_addr"].rsplit(":", 1)[1])
        reserved.update(range(dist_start, dist_start + 31))
    assert len(reserved) == 132
    assert min(reserved) == 21012
    assert max(reserved) == 21143
    assert reserved.isdisjoint({21010, 21011, 21255})
    assert calls
    assert all("start_port" in call for call in calls)
    assert all(call["start_port"] >= 21012 for call in calls)


@pytest.mark.parametrize("engine_width,phased", [
    (2, True), (2, False), (1, False), (4, True), (4, False),
])
@pytest.mark.parametrize("gpu_count,node_capacity", [(8, 8), (4, 4), (4, 8)])
@pytest.mark.parametrize("rollout_only", [False, True])
def test_qwen38_engine_creation_preserves_uuid_and_runtime_env(monkeypatch, engine_width, phased, gpu_count, node_capacity, rollout_only):
    _manager_class, rollout_module = _import_rollout_manager_class(monkeypatch)
    monkeypatch.setenv("TT_GPU_PHASED_APP_PORT_MIN", "21010")
    monkeypatch.setenv("TT_GPU_PHASED_APP_PORT_MAX", "21254")
    gpu_uuids = [f"GPU-{letter}" for letter in "abcdefgh"[:gpu_count]]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ",".join(gpu_uuids))
    monkeypatch.setenv("SGLANG_MEMORY_SAVER_CUDA_GRAPH", "true")
    observed_base_gpu_ids = []
    observed_runtime_envs = []
    observed_bundle_indices = []

    class RemoteMethod:
        def __init__(self, function):
            self.function = function

        def remote(self, *args, **kwargs):
            return self.function(*args, **kwargs)

    class EngineHandle:
        def __init__(self):
            self._get_current_node_ip_and_free_port = RemoteMethod(
                lambda **kwargs: (
                    "127.0.0.1",
                    kwargs.get("start_port", 40000),
                )
            )
            self.init = RemoteMethod(lambda **_kwargs: None)

    class RolloutActor:
        @classmethod
        def options(cls, **options):
            observed_runtime_envs.append(options["runtime_env"])
            observed_bundle_indices.append(options["scheduling_strategy"]["placement_group_bundle_index"])
            return SimpleNamespace(
                remote=lambda _args, rank, worker_type, base_gpu_id: (
                    observed_base_gpu_ids.append(base_gpu_id)
                    or EngineHandle()
                )
            )

    monkeypatch.setattr(rollout_module, "SGLangEngine", RolloutActor)
    monkeypatch.setattr(rollout_module.ray, "remote", lambda value: value)
    monkeypatch.setattr(
        rollout_module,
        "PlacementGroupSchedulingStrategy",
        lambda **kwargs: kwargs,
    )
    args = SimpleNamespace(
        custom_model_provider_path=rollout_module.QWEN38_27B_PROVIDER_PATH,
        debug_train_only=False,
        debug_rollout_only=rollout_only,
        actor_num_nodes=1,
        actor_num_gpus_per_node=gpu_count,
        rollout_num_gpus=gpu_count,
        rollout_num_gpus_per_engine=engine_width,
        num_gpus_per_node=node_capacity,
        prefill_num_servers=None,
        rollout_external=False,
        tt_gpu_phased_verifier=phased,
        sglang_dp_size=1,
        train_env_vars={},
    )
    engine_count = gpu_count // engine_width
    all_rollout_engines = [None] * engine_count

    created = rollout_module.init_rollout_engines(
        args,
        ("pg", list(range(gpu_count)), gpu_uuids),
        all_rollout_engines,
    )

    assert created == engine_count
    expected_bases = list(range(0, gpu_count, engine_width))
    assert observed_base_gpu_ids == [gpu_uuids[index] for index in expected_bases]
    assert observed_bundle_indices == expected_bases
    assert [gpu for base in expected_bases for gpu in range(base, base + engine_width)] == list(range(gpu_count))
    assert all(engine is not None for engine in all_rollout_engines)
    assert len(observed_runtime_envs) == engine_count
    assert all(
        runtime_env["env_vars"]["SGLANG_MEMORY_SAVER_CUDA_GRAPH"] == "true"
        for runtime_env in observed_runtime_envs
    )


@pytest.mark.parametrize(
    "engine_width,rollout_gpus,error",
    [
        (8, 8, "rollout engine width must be 1, 2, or 4"),
        (4, 4, "placement must match"),
        (1, 4, "placement must match"),
        (2, 4, "placement must match"),
    ],
)
def test_qwen38_engine_creation_rejects_unsupported_width_and_incomplete_layout(
    monkeypatch, engine_width, rollout_gpus, error
):
    _manager_class, rollout_module = _import_rollout_manager_class(monkeypatch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    args = SimpleNamespace(
        custom_model_provider_path=rollout_module.QWEN38_27B_PROVIDER_PATH,
        debug_train_only=False,
        rollout_num_gpus=rollout_gpus,
        rollout_num_gpus_per_engine=engine_width,
        num_gpus_per_node=8,
        prefill_num_servers=None,
    )
    with pytest.raises(RuntimeError, match=error):
        rollout_module.init_rollout_engines(
            args,
            ("pg", list(range(8)), list(range(8))),
            [None] * (rollout_gpus // engine_width),
        )


@pytest.mark.parametrize("args_update", [
    {"actor_num_nodes": 2},
    {"actor_num_gpus_per_node": 4},
    {"num_gpus_per_node": 4},
    {"sglang_pp_size": 2},
    {"sglang_dp_size": 2},
    {"prefill_num_servers": 1},
    {"rollout_num_gpus_per_engine": 8},
])
def test_qwen38_engine_creation_tp4_requires_supported_structure(monkeypatch, args_update):
    _, rollout_module = _import_rollout_manager_class(monkeypatch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    args = SimpleNamespace(**{
        "custom_model_provider_path": rollout_module.QWEN38_27B_PROVIDER_PATH,
        "debug_train_only": False, "rollout_num_gpus": 8, "rollout_num_gpus_per_engine": 4,
        "num_gpus_per_node": 8, "prefill_num_servers": None, "train_env_vars": {}, **args_update,
    })
    monkeypatch.setattr(rollout_module.ray, "remote", lambda *_args: pytest.fail("invalid TP4 scope created an actor"))
    with pytest.raises(RuntimeError, match="TP4 requires"):
        rollout_module.init_rollout_engines(args, ("pg", list(range(8)), list(range(8))),
                                           [None] * (8 // args.rollout_num_gpus_per_engine))


@pytest.mark.parametrize("gpu_count,node_capacity", [(8, 8), (4, 4), (4, 8)])
def test_qwen38_tp4_server_config_uses_disjoint_full_width_engines(monkeypatch, gpu_count, node_capacity):
    """Execute actual server-argument and UUID mapping code without SGLang/CUDA."""
    import ast
    import dataclasses
    import os
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "slime/backends/sglang_utils/sglang_engine.py"
    tree = ast.parse(path.read_text())
    names = {"get_base_gpu_id", "_to_local_gpu_id", "_compute_server_args"}
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    nodes += [node for node in tree.body if isinstance(node, ast.Assign)
              and any(isinstance(target, ast.Name) and target.id == "_EXTERNAL_ENGINE_SKIP_CHECK_FIELDS" for target in node.targets)]
    server_fields = ("model_path trust_remote_code random_seed enable_memory_saver host port nccl_port nnodes node_rank "
                     "dist_init_addr gpu_id_step base_gpu_id tp_size dp_size pp_size ep_size skip_server_warmup "
                     "enable_draft_weights_cpu_backup context_length mem_fraction_static").split()
    namespace = {"os": os, "dataclasses": dataclasses,
                 "ServerArgs": dataclasses.make_dataclass("ServerArgs", server_fields),
                 "logger": SimpleNamespace(info=lambda *_args: None)}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    uuids = [f"GPU-{index}" for index in range(gpu_count)]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ",".join(uuids))
    args = SimpleNamespace(rollout_num_gpus_per_engine=4, num_gpus_per_node=node_capacity,
                           hf_checkpoint="/model", seed=42, offload_rollout=True,
                           sglang_pp_size=1, sglang_dp_size=1, sglang_ep_size=1,
                           use_rollout_routing_replay=False, fp16=False,
                           sglang_context_length=65536, sglang_mem_fraction_static=.85)
    configurations = [namespace["_compute_server_args"](
        args, rank, f"127.0.0.1:{30000 + rank * 100}", 31000 + rank,
        "127.0.0.1", 32000 + rank, base_gpu_id=uuids[rank * 4],
    )[0] for rank in range(gpu_count // 4)]
    assert [item["base_gpu_id"] for item in configurations] == list(range(0, gpu_count, 4))
    assert [item["tp_size"] for item in configurations] == [4] * (gpu_count // 4)
    assert [gpu for item in configurations
            for gpu in range(item["base_gpu_id"], item["base_gpu_id"] + item["tp_size"], item["gpu_id_step"])] == list(range(gpu_count))
    assert all(item["nnodes"] == 1 and item["node_rank"] == 0 and item["dp_size"] == item["pp_size"] == 1
               and item["context_length"] == 65536 and item["mem_fraction_static"] == .85 for item in configurations)
    assert [item["random_seed"] for item in configurations] == list(range(42, 42 + gpu_count // 4))


def test_phased_train_actor_uses_exact_job_scoped_master_port(monkeypatch):
    train_actor = _import_train_actor_module(monkeypatch)

    calls = []
    actor = SimpleNamespace(
        _get_current_node_ip_and_free_port=lambda *, start_port: (
            calls.append(start_port) or "127.0.0.1",
            start_port,
        )
    )
    monkeypatch.setattr(train_actor, "configure_logger", lambda: None)
    monkeypatch.setattr(train_actor, "get_local_gpu_id", lambda: 0)
    monkeypatch.setenv("TT_GPU_PHASED_TRAIN_MASTER_PORT", "21255")

    train_actor.TrainRayActor.__init__(
        actor,
        world_size=4,
        rank=0,
        master_addr=None,
        master_port=None,
    )

    assert calls == [21255]
    assert actor.master_addr == "127.0.0.1"
    assert actor.master_port == 21255


def test_phased_train_actor_rejects_shifted_master_port(monkeypatch):
    train_actor = _import_train_actor_module(monkeypatch)

    actor = SimpleNamespace(
        _get_current_node_ip_and_free_port=lambda *, start_port: (
            "127.0.0.1",
            start_port + 1,
        )
    )
    monkeypatch.setattr(train_actor, "configure_logger", lambda: None)
    monkeypatch.setenv("TT_GPU_PHASED_TRAIN_MASTER_PORT", "21255")

    with pytest.raises(RuntimeError, match="master port is unavailable"):
        train_actor.TrainRayActor.__init__(
            actor,
            world_size=4,
            rank=0,
            master_addr=None,
            master_port=None,
        )


class _ReleaseEngine:
    def __init__(self, ref, calls):
        self.release_memory_occupation = _RemoteMethod(
            lambda **kwargs: calls.append(kwargs) or ref
        )


class _ResumeEngine:
    def __init__(self, ref, calls):
        self.resume_memory_occupation = _RemoteMethod(
            lambda **kwargs: calls.append(kwargs) or ref
        )


def test_phased_release_waits_for_every_engine_once(monkeypatch):
    manager_class, rollout_module = _import_rollout_manager_class(monkeypatch)
    refs = [object() for _ in range(8)]
    calls = []
    manager = object.__new__(manager_class)
    manager.nodes_per_engine = 1
    manager.all_rollout_engines = [
        _ReleaseEngine(ref, calls) for ref in refs
    ]
    manager._health_monitor = None
    manager._gpu_phased_cancellation_requested = lambda: False
    observed = []

    def wait(pending, **_kwargs):
        return [pending[0]], pending[1:]

    rollout_module.ray.wait = wait
    rollout_module.ray.get = lambda ref: observed.append(ref)

    manager._offload_gpu_phased_rollout_engines()

    assert observed == refs
    assert calls == [{"timeout_seconds": 180.0}] * 8


def test_phased_release_partial_blackhole_times_out_and_cancels(monkeypatch):
    manager_class, rollout_module = _import_rollout_manager_class(monkeypatch)
    refs = [object() for _ in range(8)]
    blackhole = refs[-1]
    calls = []
    manager = object.__new__(manager_class)
    manager.nodes_per_engine = 1
    manager.all_rollout_engines = [
        _ReleaseEngine(ref, calls) for ref in refs
    ]
    manager._health_monitor = None
    manager._gpu_phased_cancellation_requested = lambda: False
    completed = []
    canceled = []
    monkeypatch.setattr(
        rollout_module,
        "GPU_PHASED_ROLLOUT_RELEASE_TIMEOUT_SECONDS",
        0.01,
    )

    def wait(pending, **_kwargs):
        for ref in pending:
            if ref is not blackhole:
                return [ref], [item for item in pending if item is not ref]
        return [], pending

    rollout_module.ray.wait = wait
    rollout_module.ray.get = lambda ref: completed.append(ref)
    rollout_module.ray.cancel = lambda ref, **_kwargs: canceled.append(ref)

    with pytest.raises(TimeoutError, match="release timed out"):
        manager._offload_gpu_phased_rollout_engines()

    assert completed == refs[:-1]
    assert canceled == [blackhole]
    assert len(calls) == 8


def test_phased_resume_waits_for_every_engine_with_nested_deadline(monkeypatch):
    manager_class, rollout_module = _import_rollout_manager_class(monkeypatch)
    refs = [object() for _ in range(8)]
    calls = []
    manager = object.__new__(manager_class)
    manager.args = SimpleNamespace(tt_gpu_phased_verifier=True)
    manager.nodes_per_engine = 1
    manager.all_rollout_engines = [_ResumeEngine(ref, calls) for ref in refs]
    manager._gpu_phased_expected_rollout_id = 1
    manager._gpu_phased_cancellation_requested = lambda: False
    observed = []
    info_calls = []
    rollout_module.ray.wait = (
        lambda pending, **_kwargs: ([pending[0]], pending[1:])
    )
    rollout_module.ray.get = lambda ref: observed.append(ref)
    monkeypatch.setattr(
        rollout_module.logger,
        "info",
        lambda message, *args: info_calls.append(message % args),
    )

    manager.onload(tags=["weights"])

    assert observed == refs
    assert calls == [
        {"tags": ["weights"], "timeout_seconds": 900.0}
    ] * 8
    assert info_calls == [
        "GPU_PHASED rollout_id=1 stage=rollout_engines_onloaded "
        "tags=weights engines=8"
    ]


def test_phased_resume_partial_blackhole_times_out_and_cancels(monkeypatch):
    manager_class, rollout_module = _import_rollout_manager_class(monkeypatch)
    refs = [object(), object()]
    blackhole = refs[-1]
    calls = []
    manager = object.__new__(manager_class)
    manager.args = SimpleNamespace(tt_gpu_phased_verifier=True)
    manager.nodes_per_engine = 1
    manager.all_rollout_engines = [_ResumeEngine(ref, calls) for ref in refs]
    manager._gpu_phased_cancellation_requested = lambda: False
    monkeypatch.setattr(
        rollout_module,
        "GPU_PHASED_MANAGER_RESUME_TIMEOUT_SECONDS",
        0.01,
    )
    completed = []
    canceled = []

    def wait(pending, **_kwargs):
        for ref in pending:
            if ref is not blackhole:
                return [ref], [item for item in pending if item is not ref]
        return [], pending

    rollout_module.ray.wait = wait
    rollout_module.ray.get = lambda ref: completed.append(ref)
    rollout_module.ray.cancel = lambda ref, **_kwargs: canceled.append(ref)

    with pytest.raises(TimeoutError, match="resume timed out"):
        manager.onload(tags=["kv_cache"])

    assert completed == refs[:-1]
    assert canceled == [blackhole]


def test_engine_fail_stop_uses_one_fair_cleanup_and_retains_late_identity(
    monkeypatch,
):
    manager_class, rollout_module = _import_rollout_manager_class(monkeypatch)
    from openevolve_adapted.examples.gpu_mode import local_worker_supervisor

    engines = [object(), object()]
    manager = object.__new__(manager_class)
    manager.all_rollout_engines = list(engines)
    manager._gpu_phased_engine_processes = [
        {
            "index": 0,
            "engine": engines[0],
            "server_pid": 10,
            "server_start_time_ticks": 100,
            "process_identity_closure": ((10, 100),),
        },
        {
            "index": 1,
            "engine": engines[1],
            "server_pid": 20,
            "server_start_time_ticks": 200,
            "process_identity_closure": ((20, 200),),
        },
    ]
    manager._capture_gpu_phased_engine_processes = lambda **_kwargs: list(
        manager._gpu_phased_engine_processes
    )
    late = (11, 110)
    cleanup_calls = []

    def cleanup(identities, **_kwargs):
        cleanup_calls.append(tuple(identities))
        return (late,)

    monkeypatch.setattr(
        local_worker_supervisor,
        "cleanup_external_process_closure",
        cleanup,
    )
    killed = []
    rollout_module.ray.kill = lambda engine, **_kwargs: killed.append(engine)

    with pytest.raises(RuntimeError, match="processes remaining"):
        manager._terminate_gpu_phased_rollout_engines()

    assert cleanup_calls == [((10, 100), (20, 200))]
    assert killed == engines
    assert manager.all_rollout_engines == [None, None]
    assert len(manager._gpu_phased_engine_processes) == 2
    assert all(
        late in item["process_identity_closure"]
        for item in manager._gpu_phased_engine_processes
    )


def test_engine_fail_stop_cleans_uncaptured_engines_concurrently(monkeypatch):
    manager_class, rollout_module = _import_rollout_manager_class(monkeypatch)

    refs = [object(), object()]

    class Engine:
        def __init__(self, ref):
            self.force_shutdown_local = _RemoteMethod(lambda: ref)

    engines = [Engine(ref) for ref in refs]
    manager = object.__new__(manager_class)
    manager.all_rollout_engines = list(engines)
    manager._gpu_phased_engine_processes = []
    manager._capture_gpu_phased_engine_processes = lambda **_kwargs: []

    wait_calls = []

    def wait(pending, **_kwargs):
        wait_calls.append(tuple(pending))
        if refs[1] in pending:
            return [refs[1]], [ref for ref in pending if ref is not refs[1]]
        return [], pending

    rollout_module.ray.wait = wait
    rollout_module.ray.get = lambda ref: ref
    rollout_module.ray.cancel = lambda *_args, **_kwargs: None
    killed = []
    rollout_module.ray.kill = lambda engine, **_kwargs: killed.append(engine)
    times = iter((100.0, 200.0, 201.0, 231.0))
    monkeypatch.setattr(rollout_module.time, "monotonic", lambda: next(times))

    with pytest.raises(RuntimeError, match="source cleanup timed out"):
        manager._terminate_gpu_phased_rollout_engines()

    assert wait_calls[0] == tuple(refs)
    assert killed == engines
    assert manager.all_rollout_engines == [None, None]


def test_partial_phased_activation_failure_cleans_prepared_guardians(
    monkeypatch,
):
    manager_class, rollout_module = _import_rollout_manager_class(monkeypatch)
    failed_ref = object()
    pending_ref = object()

    class Engine:
        def __init__(self, ref):
            self.activate_gpu_phased_guardian = _RemoteMethod(lambda: ref)

    engines = [Engine(failed_ref), Engine(pending_ref)]
    manager = object.__new__(manager_class)
    manager.args = SimpleNamespace(tt_gpu_phased_verifier=True)
    manager.all_rollout_engines = engines
    manager._gpu_phased_rollout_activated = False
    manager._gpu_phased_driver_plan_published = True
    manager._gpu_phased_engine_processes = [
        {
            "index": index,
            "engine": engine,
            "server_pid": index + 10,
            "server_start_time_ticks": index + 100,
            "process_identity_closure": ((index + 10, index + 100),),
        }
        for index, engine in enumerate(engines)
    ]
    manager._gpu_phased_cancellation_requested = lambda: False
    cleanup = []
    manager._terminate_gpu_phased_rollout_engines = (
        lambda: cleanup.append("guardians")
    )
    canceled = []
    rollout_module.ray.wait = (
        lambda pending, **_kwargs: ([failed_ref], [pending_ref])
    )

    def get(ref):
        if ref is failed_ref:
            raise RuntimeError("activate failed")
        return ref

    rollout_module.ray.get = get
    rollout_module.ray.cancel = (
        lambda ref, **kwargs: canceled.append((ref, kwargs))
    )

    with pytest.raises(RuntimeError, match="activate failed"):
        manager.activate_gpu_phased_rollout_engines()

    assert cleanup == ["guardians"]
    assert canceled == [
        (pending_ref, {"force": False, "recursive": True})
    ]
    assert manager._gpu_phased_rollout_activated is False


def test_phased_activation_rejects_unpublished_driver_plan(monkeypatch):
    manager_class, _rollout_module = _import_rollout_manager_class(monkeypatch)
    manager = object.__new__(manager_class)
    manager.args = SimpleNamespace(tt_gpu_phased_verifier=True)
    manager._gpu_phased_rollout_activated = False
    manager._gpu_phased_driver_plan_published = False
    manager._gpu_phased_engine_processes = [object()]

    with pytest.raises(RuntimeError, match="driver-published cleanup plan"):
        manager.activate_gpu_phased_rollout_engines()


def test_more_than_four_requests_use_one_dispatch_and_close_ownership_before_commit(
    monkeypatch,
):
    manager_class, _rollout_module = _import_rollout_manager_class(monkeypatch)
    events = []
    samples = [_sample(index) for index in range(17)]
    generated = SimpleNamespace(rollout_id=0, groups=[[sample] for sample in samples])
    _install_phased_runtime_fakes(
        monkeypatch,
        events=events,
        generate=lambda *_args: generated,
    )
    gym = _FakeGym(events)
    pool = _SuccessfulPool(events, completion_order=reversed(range(17)))
    manager = _manager_for_phased_test(
        manager_class,
        gym=gym,
        pool=pool,
        events=events,
    )

    info_calls = []
    monkeypatch.setattr(
        _rollout_module.logger,
        "info",
        lambda message, *args: info_calls.append(message % args),
    )

    result = manager._get_gpu_phased_rollout_data(0)

    assert result.metrics == {"committed": True}
    assert pool.dispatch_sizes == [17]
    assert sum(event[0] == "adopt" for event in events) == 17
    assert sum(event[0] == "relinquish" for event in events) == 17
    assert [event[1] for event in events if event[0] == "adopt"] == [
        f"child-{index}" for index in reversed(range(17))
    ]
    assert [event[1] for event in events if event[0] == "finalize"] == [
        f"child-{index}" for index in reversed(range(17))
    ]
    first_finalize = next(index for index, event in enumerate(events) if event[0] == "finalize")
    last_adoption = max(index for index, event in enumerate(events) if event[0] == "adopt")
    last_relinquish = max(index for index, event in enumerate(events) if event[0] == "relinquish")
    quiescent = next(index for index, event in enumerate(events) if event[0] == "quiescent")
    assert first_finalize > last_adoption
    assert first_finalize > last_relinquish
    assert first_finalize > quiescent > last_relinquish
    assert not any(event[0] in {"finalize", "apply", "rollout_commit"} for event in events[:last_relinquish])
    assert manager._gpu_phased_expected_rollout_id == 1
    assert manager._gpu_phased_poisoned is False
    assert info_calls == [
        "GPU_PHASED rollout_id=0 stage=generation_complete children=17",
        "GPU_PHASED rollout_id=0 stage=rollout_engines_unloaded engines=0",
        "GPU_PHASED rollout_id=0 stage=canary_complete slots=4",
        "GPU_PHASED rollout_id=0 stage=quiescence_complete verified=17",
        "GPU_PHASED rollout_id=0 stage=commit_complete children=17",
    ]


def test_preparation_failure_precedes_out_of_order_verifier_results(monkeypatch):
    manager_class, _rollout_module = _import_rollout_manager_class(monkeypatch)
    events = []
    generated = SimpleNamespace(rollout_id=0, groups=[[_sample(index) for index in range(3)]])
    _install_phased_runtime_fakes(
        monkeypatch,
        events=events,
        generate=lambda *_args: generated,
    )

    class ParseFailureGym(_FakeGym):
        def prepare_response_for_external_verifier(self, response, parent, context):
            prepared = super().prepare_response_for_external_verifier(response, parent, context)
            if prepared.child_program_id == "child-1":
                return SimpleNamespace(
                    preparation_id=prepared.preparation_id,
                    child_program_id=prepared.child_program_id,
                )
            return prepared

        async def finalize_prepared_response(self, prepared, adopted, **kwargs):
            if prepared.child_program_id == "child-1":
                assert adopted is None
                events.append(("finalize", prepared.child_program_id))
                return SimpleNamespace(child_program=SimpleNamespace(id=prepared.child_program_id))
            return await super().finalize_prepared_response(prepared, adopted, **kwargs)

    pool = _SuccessfulPool(events, completion_order=[1, 0])
    manager = _manager_for_phased_test(
        manager_class,
        gym=ParseFailureGym(events),
        pool=pool,
        events=events,
    )

    manager._get_gpu_phased_rollout_data(0)

    assert pool.dispatch_sizes == [2]
    assert [event[1] for event in events if event[0] == "finalize"] == [
        "child-1", "child-2", "child-0",
    ]
    assert all(sample.reward is not None for sample in generated.groups[0])


def test_sixty_four_real_requests_use_one_four_slot_dispatch(
    monkeypatch,
):
    manager_class, _rollout_module = _import_rollout_manager_class(monkeypatch)
    events = []
    samples = [_sample(index) for index in range(64)]
    generated = SimpleNamespace(rollout_id=0, groups=[samples])
    _install_phased_runtime_fakes(
        monkeypatch,
        events=events,
        generate=lambda *_args: generated,
    )
    gym = _FakeGym(events)
    pool = _SuccessfulPool(events, capacity=4)
    manager = _manager_for_phased_test(
        manager_class,
        gym=gym,
        pool=pool,
        events=events,
    )
    manager._validate_gpu_phased_contract = lambda: 4

    result = manager._get_gpu_phased_rollout_data(0)

    assert result.metrics == {"committed": True}
    assert pool.dispatch_sizes == [64]
    assert sum(event[0] == "relinquish" for event in events) == 64
    assert ("selection_commit", 0) in events
    assert ("rollout_commit", 0) in events


def test_full_five_hundred_twelve_requests_use_one_eight_slot_dispatch(
    monkeypatch,
):
    manager_class, _rollout_module = _import_rollout_manager_class(monkeypatch)
    events = []
    samples = [_sample(index) for index in range(512)]
    generated = SimpleNamespace(
        rollout_id=0,
        groups=[samples[start : start + 64] for start in range(0, 512, 64)],
    )
    _install_phased_runtime_fakes(
        monkeypatch,
        events=events,
        generate=lambda *_args: generated,
    )
    gym = _FakeGym(events)
    pool = _SuccessfulPool(events, capacity=8)
    manager = _manager_for_phased_test(
        manager_class,
        gym=gym,
        pool=pool,
        events=events,
    )
    manager._validate_gpu_phased_contract = lambda: 8

    result = manager._get_gpu_phased_rollout_data(0)

    assert result.metrics == {"committed": True}
    assert pool.dispatch_sizes == [512]
    assert sum(event[0] == "finalize" for event in events) == 512
    assert sum(event[0] == "relinquish" for event in events) == 512
    assert ("selection_commit", 0) in events
    assert ("rollout_commit", 0) in events


def test_full_all_static_rejections_commit_without_a_real_verifier_dispatch(
    monkeypatch,
):
    manager_class, _rollout_module = _import_rollout_manager_class(monkeypatch)
    events = []
    samples = [_sample(index) for index in range(8)]
    generated = SimpleNamespace(rollout_id=0, groups=[samples])

    def static_gate(_code, _problem_type):
        return SimpleNamespace(
            metrics={"combined_score": -1e15, "correctness": 0.0},
            artifacts={"error": "injected static rejection"},
        )

    _install_phased_runtime_fakes(
        monkeypatch,
        events=events,
        generate=lambda *_args: generated,
        static_code_gate=static_gate,
    )
    gym = _FakeGym(events)
    pool = _SuccessfulPool(events, capacity=8)
    manager = _manager_for_phased_test(
        manager_class,
        gym=gym,
        pool=pool,
        events=events,
    )
    manager._validate_gpu_phased_contract = lambda: 8

    result = manager._get_gpu_phased_rollout_data(0)

    assert result.metrics == {"committed": True}
    assert pool.dispatch_sizes == []
    assert sum(event[0] == "finalize" for event in events) == 8
    assert events.count(("quiescent",)) == 1
    assert ("selection_commit", 0) in events
    assert ("rollout_commit", 0) in events


def test_four_slot_static_gate_shortfall_commits_partial_real_dispatch(
    monkeypatch,
):
    manager_class, _rollout_module = _import_rollout_manager_class(monkeypatch)
    events = []
    samples = [_sample(index) for index in range(64)]
    generated = SimpleNamespace(rollout_id=0, groups=[samples])

    def static_gate(code, _problem_type):
        index = int(code.split("-")[-1])
        if index < 3:
            return None
        return SimpleNamespace(
            metrics={"combined_score": -1e15, "correctness": 0.0},
            artifacts={"error": "injected static rejection"},
        )

    _install_phased_runtime_fakes(
        monkeypatch,
        events=events,
        generate=lambda *_args: generated,
        static_code_gate=static_gate,
    )
    gym = _FakeGym(events)
    pool = _SuccessfulPool(events, capacity=4)
    manager = _manager_for_phased_test(
        manager_class,
        gym=gym,
        pool=pool,
        events=events,
    )
    manager._validate_gpu_phased_contract = lambda: 4

    result = manager._get_gpu_phased_rollout_data(0)

    assert result.metrics == {"committed": True}
    assert pool.dispatch_sizes == [3]
    assert sum(event[0] == "finalize" for event in events) == 64
    assert [event[1] for event in events if event[0] == "finalize"] == [
        f"child-{index}" for index in [*range(3, 64), 0, 1, 2]
    ]
    assert ("selection_commit", 0) in events
    assert ("rollout_commit", 0) in events
    assert manager._gpu_phased_poisoned is False
    assert gym.abort_calls == []


def test_static_gate_rejections_skip_gpu_but_preserve_order(monkeypatch):
    manager_class, _rollout_module = _import_rollout_manager_class(monkeypatch)
    events = []
    samples = [_sample(index) for index in range(3)]
    generated = SimpleNamespace(rollout_id=0, groups=[[sample] for sample in samples])

    def static_gate(code, problem_type):
        assert problem_type == "trimul"
        if code == "code-0":
            message = "Code must contain @triton.jit."
        elif code == "code-1":
            message = "Identity kernel is not allowed."
        else:
            return None
        events.append(("static_reject", code))
        return SimpleNamespace(
            metrics={"combined_score": -1e15, "correctness": 0.0},
            artifacts={"error": message},
        )

    _install_phased_runtime_fakes(
        monkeypatch,
        events=events,
        generate=lambda *_args: generated,
        static_code_gate=static_gate,
    )
    gym = _FakeGym(events)
    pool = _SuccessfulPool(events, capacity=8)
    manager = _manager_for_phased_test(
        manager_class,
        gym=gym,
        pool=pool,
        events=events,
    )
    manager._validate_gpu_phased_contract = lambda: 8

    manager._get_gpu_phased_rollout_data(0)

    assert [event for event in events if event[0] == "static_reject"] == [
        ("static_reject", "code-0"),
        ("static_reject", "code-1"),
    ]
    assert pool.dispatch_sizes == [1]
    assert [event for event in events if event[0] == "dispatch"] == [
        ("dispatch", ("child-2",)),
    ]
    assert [event[1] for event in events if event[0] == "finalize"] == [
        "child-0",
        "child-1",
        "child-2",
    ]
    assert sum(event[0] == "relinquish" for event in events) == 1


def test_quiescence_failure_poison_precedes_all_core_mutation(monkeypatch):
    manager_class, _rollout_module = _import_rollout_manager_class(monkeypatch)
    events = []
    sample = _sample(0)
    generated = SimpleNamespace(rollout_id=0, groups=[[sample]])
    _install_phased_runtime_fakes(
        monkeypatch,
        events=events,
        generate=lambda *_args: generated,
    )
    gym = _FakeGym(events)
    manager = _manager_for_phased_test(
        manager_class,
        gym=gym,
        pool=_NonQuiescentPool(events),
        events=events,
    )

    with pytest.raises(RuntimeError, match="closure was not proven"):
        manager._get_gpu_phased_rollout_data(0)

    assert ("quiescent_failed",) in events
    assert not any(event[0] in {"finalize", "apply", "rollout_commit"} for event in events)
    assert manager._gpu_phased_poisoned is True
    assert len(gym.abort_calls) == 1


def test_mid_dispatch_failure_precedes_all_core_mutation(monkeypatch):
    manager_class, _rollout_module = _import_rollout_manager_class(monkeypatch)
    events = []
    samples = [_sample(index) for index in range(9)]
    generated = SimpleNamespace(rollout_id=0, groups=[[sample] for sample in samples])
    _install_phased_runtime_fakes(
        monkeypatch,
        events=events,
        generate=lambda *_args: generated,
    )
    gym = _FakeGym(events)
    pool = _MidDispatchFailurePool(events, capacity=4)
    manager = _manager_for_phased_test(
        manager_class,
        gym=gym,
        pool=pool,
        events=events,
    )

    with pytest.raises(RuntimeError, match="mid-dispatch verifier failure"):
        manager._get_gpu_phased_rollout_data(0)

    assert pool.dispatch_sizes == [9]
    assert sum(event[0] == "adopt" for event in events) == 4
    assert sum(event[0] == "relinquish" for event in events) == 4
    assert ("dispatch_failed",) in events
    assert not any(
        event[0] in {"selection_commit", "finalize", "apply", "rollout_commit"}
        for event in events
    )
    assert manager._gpu_phased_poisoned is True
    assert len(gym.abort_calls) == 1
    assert len(gym.abort_calls[0]["batch"].adoptions) == 4


def test_relinquish_failure_ledgers_adoption_for_outer_abort(monkeypatch):
    manager_class, _rollout_module = _import_rollout_manager_class(monkeypatch)
    events = []
    sample = _sample(0)
    generated = SimpleNamespace(rollout_id=0, groups=[[sample]])
    _install_phased_runtime_fakes(
        monkeypatch,
        events=events,
        generate=lambda *_args: generated,
    )
    gym = _FakeGym(events)
    manager = _manager_for_phased_test(
        manager_class,
        gym=gym,
        pool=_RelinquishFailurePool(events),
        events=events,
    )

    with pytest.raises(RuntimeError, match="ownership relinquishment failed"):
        manager._get_gpu_phased_rollout_data(0)

    assert not any(
        event[0] in {"selection_commit", "finalize", "apply", "rollout_commit"}
        for event in events
    )
    assert manager._gpu_phased_poisoned is True
    assert len(gym.abort_calls) == 1
    assert len(gym.abort_calls[0]["batch"].adoptions) == 1


def test_successful_infra_retry_callback_preserves_original_child_mapping(
    monkeypatch,
):
    manager_class, _rollout_module = _import_rollout_manager_class(monkeypatch)
    events = []
    sample = _sample(0)
    generated = SimpleNamespace(rollout_id=0, groups=[[sample]])
    _install_phased_runtime_fakes(
        monkeypatch,
        events=events,
        generate=lambda *_args: generated,
    )
    gym = _FakeGym(events)
    pool = _RetrySuccessPool(events)
    manager = _manager_for_phased_test(
        manager_class,
        gym=gym,
        pool=pool,
        events=events,
    )

    result = manager._get_gpu_phased_rollout_data(0)

    assert result.metrics == {"committed": True}
    assert pool.dispatch_sizes == [1]
    assert ("retry_callback", 1) in events
    assert [event for event in events if event[0] == "adopt"] == [
        ("adopt", "child-0")
    ]
    assert [event[1] for event in events if event[0] == "finalize"] == [
        "child-0"
    ]
    assert gym.abort_calls == []


@pytest.mark.parametrize("has_runtime", [True, False])
def test_final_infra_callback_uses_actual_zero_reward_converter(monkeypatch, has_runtime):
    from openevolve_adapted.examples.gpu_mode.evaluators.evaluator_modular import (
        _evaluation_result_from_local_payload,
    )

    manager_class, _rollout_module = _import_rollout_manager_class(monkeypatch)
    events = []
    sample = _sample(0)
    generated = SimpleNamespace(rollout_id=0, groups=[[sample]])
    _install_phased_runtime_fakes(
        monkeypatch, events=events, generate=lambda *_args: generated,
        payload_evaluator=_evaluation_result_from_local_payload,
    )

    class FinalInfraPool(_RetrySuccessPool):
        @staticmethod
        def _outcome(index, request):
            outcome = _SuccessfulPool._outcome(index, request)
            outcome.is_infra_failure = True
            outcome.infra_error = "closed worker payload failed validation"
            outcome.payload = {
                "status": "success", "message": "partial success",
                "normalized_metrics": {
                    "reward": 9.0, "raw_score": 3.0,
                    "correctness": 1.0, "validity": 1.0, "combined_score": 9.0,
                },
            }
            if not has_runtime:
                outcome.source_runtime_environment_path = None
                outcome.source_runtime_root = None
                outcome.ownership_token = None
            return outcome

    gym = _FakeGym(events)
    payloads = []

    def capture_adoption(payload):
        payloads.append(payload)
        return gym._adopt(payload)

    gym.evaluator.adopt_external_evaluation = capture_adoption
    manager = _manager_for_phased_test(
        manager_class, gym=gym, pool=FinalInfraPool(events), events=events,
    )
    result = manager._get_gpu_phased_rollout_data(0)

    assert result.metrics == {"committed": True}
    assert len(payloads) == 1
    payload = payloads[0]
    assert payload.metrics["reward"] == 0.0
    assert payload.metrics["raw_score"] is None
    assert payload.metrics["correctness"] == payload.metrics["validity"] == 0.0
    assert payload.metrics["combined_score"] == -1e15
    assert payload.artifacts["infrastructure_status"] == "failed"
    assert payload.artifacts["error_type"] == "gpu_phased_evaluator_infrastructure_error"
    assert payload.artifacts["verifier_message"] == "closed worker payload failed validation"
    assert payload.artifacts["verifier_details"]["retry_index"] == 1
    assert payload.artifacts["verifier_details"]["worker_payload"]["normalized_metrics"]["reward"] == 9.0
    assert gym.abort_calls == []
    assert events.index(("quiescent",)) < events.index(("finalize", "child-0"))
    assert any(event[0] == "relinquish" for event in events) is has_runtime


@pytest.mark.parametrize(
    "cancellation_event",
    ("before_generation", "offload", "canary", "dispatch", "quiescent"),
)
def test_cooperative_cancellation_aborts_before_core_commit(
    monkeypatch,
    cancellation_event,
):
    manager_class, _rollout_module = _import_rollout_manager_class(monkeypatch)
    events = []
    sample = _sample(0)
    generated = SimpleNamespace(rollout_id=0, groups=[[sample]])
    _install_phased_runtime_fakes(
        monkeypatch,
        events=events,
        generate=lambda *_args: generated,
    )
    gym = _FakeGym(events)
    manager = _manager_for_phased_test(
        manager_class,
        gym=gym,
        pool=_SuccessfulPool(events),
        events=events,
    )
    manager._gpu_phased_cancellation_requested = lambda: (
        cancellation_event == "before_generation"
        or any(event[0] == cancellation_event for event in events)
    )

    with pytest.raises(RuntimeError, match="canceled before core commit"):
        manager._get_gpu_phased_rollout_data(0)

    assert manager._gpu_phased_poisoned is True
    assert len(gym.abort_calls) == 1
    assert not any(
        event[0] in {"finalize", "apply", "rollout_commit"} for event in events
    )
    assert ("pool_close",) in events
    barrier = manager.phased_cancellation_barrier()
    assert barrier["cleanup_proven"] is True
    assert barrier["verifier_closure"] == {
        "closed": True,
        "closure_proven": True,
        "terminal_close_failures": (),
    }


def test_cancellation_barrier_rejects_unproven_verifier_closure(monkeypatch):
    manager_class, _rollout_module = _import_rollout_manager_class(monkeypatch)
    manager = object.__new__(manager_class)
    manager._gpu_phased_poisoned = True
    manager._gpu_phased_engine_processes = []
    manager._gpu_phased_verifier_pool = SimpleNamespace(
        closure_status=lambda: {
            "closed": True,
            "closure_proven": False,
            "terminal_close_failures": ("slot 0: close blackhole",),
        }
    )

    status = manager.phased_cancellation_barrier()

    assert status["cleanup_proven"] is False
    assert status["live_captured_rollout_engines"] == 0
    assert status["verifier_closure"] == {
        "closed": True,
        "closure_proven": False,
        "terminal_close_failures": ("slot 0: close blackhole",),
    }


def test_cancellation_barrier_closes_an_idle_open_verifier_pool(monkeypatch):
    manager_class, _rollout_module = _import_rollout_manager_class(monkeypatch)
    events = []
    pool = _SuccessfulPool(events)
    manager = object.__new__(manager_class)
    manager._gpu_phased_poisoned = True
    manager._gpu_phased_engine_processes = []
    manager._gpu_phased_verifier_pool = pool

    status = manager.phased_cancellation_barrier()

    assert events == [("pool_close",)]
    assert status["cleanup_proven"] is True
    assert status["verifier_closure"]["closure_proven"] is True


def test_cancellation_after_commit_boundary_does_not_create_partial_commit(monkeypatch):
    manager_class, _rollout_module = _import_rollout_manager_class(monkeypatch)
    events = []
    samples = [_sample(index) for index in range(3)]
    generated = SimpleNamespace(rollout_id=0, groups=[[sample] for sample in samples])
    _install_phased_runtime_fakes(
        monkeypatch,
        events=events,
        generate=lambda *_args: generated,
    )
    gym = _FakeGym(events)
    manager = _manager_for_phased_test(
        manager_class,
        gym=gym,
        pool=_SuccessfulPool(events),
        events=events,
    )
    manager._gpu_phased_cancellation_requested = lambda: any(
        event[0] == "finalize" for event in events
    )

    result = manager._get_gpu_phased_rollout_data(0)

    assert result.metrics == {"committed": True}
    assert [event[1] for event in events if event[0] == "finalize"] == [
        "child-0",
        "child-1",
        "child-2",
    ]
    assert ("rollout_commit", 0) in events
    assert manager._gpu_phased_poisoned is False


def test_rollout_id_gate_and_failure_poison_prevent_reentry(monkeypatch):
    manager_class, _rollout_module = _import_rollout_manager_class(monkeypatch)
    events = []
    generate_calls = []

    def fail_generation(*_args):
        generate_calls.append("generate")
        raise RuntimeError("generation failed")

    _install_phased_runtime_fakes(
        monkeypatch,
        events=events,
        generate=fail_generation,
    )
    gym = _FakeGym(events)
    manager = _manager_for_phased_test(
        manager_class,
        gym=gym,
        pool=_SuccessfulPool(events),
        events=events,
    )

    with pytest.raises(RuntimeError, match="expected 0, got 1"):
        manager._get_gpu_phased_rollout_data(1)
    assert generate_calls == []
    assert manager._gpu_phased_poisoned is False

    with pytest.raises(RuntimeError, match="generation failed"):
        manager._get_gpu_phased_rollout_data(0)
    assert generate_calls == ["generate"]
    assert manager._gpu_phased_poisoned is True
    assert len(gym.abort_calls) == 1

    with pytest.raises(RuntimeError, match="poisoned after an earlier failure"):
        manager._get_gpu_phased_rollout_data(0)
    assert generate_calls == ["generate"]
    assert len(gym.abort_calls) == 1


class _RemoteMethod:
    def __init__(self, function):
        self.remote = function


def _import_train_module(
    monkeypatch,
    *,
    events,
    phased: bool,
    check_weight_update_equal: bool = False,
    prepare_plan_error: BaseException | None = None,
    generate_error: BaseException | None = None,
    initial_offload_error: BaseException | None = None,
    initial_weights_error: BaseException | None = None,
    initial_kv_error: BaseException | None = None,
    inter_weights_error: BaseException | None = None,
    inter_kv_error: BaseException | None = None,
    initial_weight_sync_error: BaseException | None = None,
    inter_weight_sync_error: BaseException | None = None,
    activate_error: BaseException | None = None,
    dispose_error: BaseException | None = None,
    num_rollout: int = 1,
    generate_results: dict[int, object] | None = None,
    inference_only: bool = False,
):
    prepare_plan_ref = object() if prepare_plan_error is not None else None
    generate_ref = object() if generate_error is not None else "batch"
    initial_offload_ref = (
        object() if initial_offload_error is not None else "initial-offloaded"
    )
    activate_ref = object() if activate_error is not None else None
    dispose_ref = object() if dispose_error is not None else "disposed"
    initial_weights_ref = (
        object() if initial_weights_error is not None else "initial-weights"
    )
    initial_kv_ref = object() if initial_kv_error is not None else "initial-kv"
    inter_weights_ref = (
        object() if inter_weights_error is not None else "inter-weights"
    )
    inter_kv_ref = object() if inter_kv_error is not None else "inter-kv"
    initial_weight_sync_ref = (
        object()
        if initial_weight_sync_error is not None
        else "initial-weight-sync"
    )
    inter_weight_sync_ref = (
        object()
        if inter_weight_sync_error is not None
        else "inter-weight-sync"
    )
    def ray_get(value, **_kwargs):
        if value is prepare_plan_ref and prepare_plan_error is not None:
            raise prepare_plan_error
        if value is generate_ref and generate_error is not None:
            raise generate_error
        if value is initial_offload_ref and initial_offload_error is not None:
            raise initial_offload_error
        if value is activate_ref and activate_error is not None:
            raise activate_error
        if value is dispose_ref and dispose_error is not None:
            raise dispose_error
        if value is initial_weights_ref and initial_weights_error is not None:
            raise initial_weights_error
        if value is initial_kv_ref and initial_kv_error is not None:
            raise initial_kv_error
        if value is inter_weights_ref and inter_weights_error is not None:
            raise inter_weights_error
        if value is inter_kv_ref and inter_kv_error is not None:
            raise inter_kv_error
        if (
            value is initial_weight_sync_ref
            and initial_weight_sync_error is not None
        ):
            raise initial_weight_sync_error
        if (
            value is inter_weight_sync_ref
            and inter_weight_sync_error is not None
        ):
            raise inter_weight_sync_error
        return value

    def ray_wait(refs, **_kwargs):
        refs = list(refs)
        return refs[:1], refs[1:]

    ray = _module(
        "ray",
        get=ray_get,
        wait=ray_wait,
        cancel=lambda ref, **kwargs: events.append(("cancel", ref, kwargs)),
        kill=lambda actor, **kwargs: events.append(("kill", actor, kwargs)),
    )

    cleanup_plan = {
        "schema": "gpu_phased_driver_cleanup_plan_v1",
        "host_boot_id": __import__("pathlib").Path(
            "/proc/sys/kernel/random/boot_id"
        ).read_text(encoding="utf-8").strip(),
        "auxiliary_process_identity_closure": ((999999, 1),),
        "engines": (
            {
                "index": 0,
                "engine": "engine-0",
                "process_identity_closure": ((1, 1),),
            },
        ),
    }
    if prepare_plan_error is None:
        prepare_plan_ref = cleanup_plan
    if activate_error is None:
        activate_ref = cleanup_plan

    onload_counts = {"weights": 0, "kv": 0}
    native_state = {"weights": "native_hf", "kv": True}

    def onload_weights_impl():
        onload_counts["weights"] += 1
        if inference_only:
            assert native_state["weights"] == "released"
            native_state["weights"] = "native_hf"
        events.append(("onload_weights",))
        return (
            initial_weights_ref
            if onload_counts["weights"] == 1
            else inter_weights_ref
        )

    def onload_kv_impl():
        onload_counts["kv"] += 1
        if inference_only:
            assert native_state["weights"] == "native_hf"
            native_state["kv"] = True
        events.append(("onload_kv",))
        return initial_kv_ref if onload_counts["kv"] == 1 else inter_kv_ref

    def generate_impl(rollout_id):
        if inference_only:
            assert native_state == {"weights": "native_hf", "kv": True}
        events.append(("generate", rollout_id))
        if inference_only and phased:
            native_state.update(weights="released", kv=False)
            events.extend([("release_native", rollout_id), ("evaluate", rollout_id)])
        return generate_results[rollout_id] if generate_results is not None else generate_ref

    class Manager:
        generate = _RemoteMethod(generate_impl)
        get_rollout_engines_and_lock = _RemoteMethod(lambda: events.append(("native_ready",)))
        offload = _RemoteMethod(lambda: events.append(("manager_offload",)))
        onload_weights = _RemoteMethod(onload_weights_impl)
        onload_kv = _RemoteMethod(onload_kv_impl)
        eval = _RemoteMethod(lambda rollout_id: events.append(("eval", rollout_id)))
        save = _RemoteMethod(lambda rollout_id: events.append(("save", rollout_id)))
        dispose = _RemoteMethod(
            lambda: events.append(("dispose",)) or dispose_ref
        )
        get_gpu_phased_driver_cleanup_plan = _RemoteMethod(
            lambda: events.append(("guardian_plan",)) or prepare_plan_ref
        )
        get_gpu_phased_retained_cleanup_plan = _RemoteMethod(
            lambda: cleanup_plan
        )
        check_weights = _RemoteMethod(
            lambda *, action: events.append(("check_weights", action))
            or action
        )
        activate_gpu_phased_rollout_engines = _RemoteMethod(
            lambda: events.append(("phased_activate",)) or activate_ref
        )
        offload_gpu_phased_initial = _RemoteMethod(
            lambda: events.append(("phased_initial_offload",))
            or initial_offload_ref
        )
        phased_cancellation_barrier = _RemoteMethod(
            lambda: events.append(("barrier",))
            or {
                "poisoned": True,
                "cleanup_proven": True,
                "live_captured_rollout_engines": 0,
            }
        )

    manager = Manager()

    class Actor:
        def __init__(self):
            self.weight_sync_count = 0

        def update_weights(self):
            events.append(("update_weights",))

        def async_update_weights(self):
            self.weight_sync_count += 1
            events.append(("update_weights",))
            return [
                initial_weight_sync_ref
                if self.weight_sync_count == 1
                else inter_weight_sync_ref
            ]

        def fail_stop(self):
            events.append(("actor_fail_stop",))

        def async_train(self, rollout_id, batch):
            events.append(("train", rollout_id, batch))
            return "train-complete"

        def offload(self):
            events.append(("actor_offload",))

        def clear_memory(self):
            events.append(("actor_clear",))

        def save_model(self, *_args, **_kwargs):
            events.append(("save_model",))

        def close_tracking(self):
            events.append(("actor_close",))

        def async_close_tracking(self):
            events.append(("actor_close_submit",))
            return ["actor-close"]

    actor = Actor()

    placement = _module(
        "slime.ray.placement_group",
        create_placement_groups=lambda _args: {"rollout": "pg", "node_id": "node"},
        create_rollout_manager=lambda _args, _pg, node_id=None, **_kwargs: (manager, 1),
        create_training_models=lambda _args, _pgs, _manager: (actor, None),
    )

    def cleanup(label, action, errors):
        try:
            action()
        except Exception as exc:  # pragma: no cover - test fakes do not fail cleanup
            errors.append((label, exc))

    fake_modules = {
        "ray": ray,
        "slime.ray.placement_group": placement,
        "slime.utils.arguments": _module("slime.utils.arguments", parse_args=lambda: None),
        "slime.utils.cleanup_utils": _module(
            "slime.utils.cleanup_utils",
            run_cleanup_step=cleanup,
        ),
        "slime.utils.logging_utils": _module(
            "slime.utils.logging_utils",
            configure_logger=lambda: None,
            finish_tracking=lambda _args: events.append(("finish_tracking",)),
            init_tracking=lambda _args: events.append(("init_tracking",)),
        ),
        "slime.utils.misc": _module(
            "slime.utils.misc",
            should_run_periodic_action=lambda *_args: False,
        ),
    }
    for name, module in fake_modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, "train", raising=False)
    train_module = importlib.import_module("train")
    args = SimpleNamespace(
        check_weight_update_equal=check_weight_update_equal,
        debug_rollout_only=inference_only,
        eval_interval=None,
        evolving_gym=False,
        num_critic_only_steps=0,
        num_rollout=num_rollout,
        offload_rollout=True,
        offload_train=not inference_only,
        rollout_global_dataset=False,
        save_interval=None,
        skip_eval_before_train=True,
        start_rollout_id=0,
        tt_gpu_phased_verifier=phased,
        use_critic=False,
    )
    return train_module, args


@pytest.mark.parametrize(
    ("phased", "expected_manager_offloads"),
    [(False, 1), (True, 0)],
)
def test_train_skips_only_the_phased_post_generate_rollout_offload(
    monkeypatch,
    phased,
    expected_manager_offloads,
):
    events = []
    train_module, args = _import_train_module(monkeypatch, events=events, phased=phased)

    train_module.train(args)

    assert sum(event[0] == "manager_offload" for event in events) == expected_manager_offloads
    assert sum(event[0] == "phased_initial_offload" for event in events) == int(
        phased
    )
    assert sum(event[0] == "phased_activate" for event in events) == int(
        phased
    )
    if phased:
        assert events.index(("guardian_plan",)) < events.index(
            ("phased_activate",)
        )
        assert events.index(("phased_activate",)) < events.index(
            ("phased_initial_offload",)
        )
    assert sum(event[0] == "generate" for event in events) == 1
    assert sum(event[0] == "train" for event in events) == 1
    expected_resumes = 1 if phased else 2
    assert sum(event[0] == "onload_weights" for event in events) == expected_resumes
    assert sum(event[0] == "onload_kv" for event in events) == expected_resumes
    if phased:
        # There is no next generation or eval in the strict phased contract, so
        # the final trained rollout must remain released instead of performing
        # an unnecessary last weights/KV resume.
        assert sum(event[0] == "update_weights" for event in events) == 1
        assert events.index(("dispose",)) < events.index(
            ("actor_close_submit",)
        )
        assert ("actor_close",) not in events
    else:
        assert events.index(("actor_close",)) < events.index(("dispose",))
        assert ("actor_close_submit",) not in events


def test_phased_training_submission_failure_closes_after_generation(monkeypatch):
    events = []
    train_module, args = _import_train_module(
        monkeypatch, events=events, phased=True, num_rollout=2,
        generate_results={0: "captured-batch", 1: "must-not-generate"},
    )
    create_training_models = train_module.create_training_models

    def fail_training_submission(rollout_id, batch):
        assert (rollout_id, batch) == (0, "captured-batch")
        raise RuntimeError("training submission failed")

    def create_failing_training_models(*arguments, **kwargs):
        actor, critic = create_training_models(*arguments, **kwargs)
        monkeypatch.setattr(actor, "async_train", fail_training_submission)
        return actor, critic

    monkeypatch.setattr(train_module, "create_training_models", create_failing_training_models)
    with pytest.raises(RuntimeError, match="training submission failed"):
        train_module.train(args)
    assert [e for e in events if e[0] == "generate"] == [("generate", 0)]
    assert sum(e[0] == "update_weights" for e in events) == 1
    assert events.index(("update_weights",)) < events.index(("generate", 0))
    assert not [e for e in events if e[0] in ("train", "save_model")]
    assert events.index(("dispose",)) < events.index(("actor_close_submit",))


def test_initial_weight_probe_brackets_real_sync_and_exits_before_rollout(monkeypatch):
    events = []
    module, args = _import_train_module(monkeypatch, events=events, phased=True)
    module.train(args, initial_weight_probe=lambda _args, _manager, *, stage: events.append((stage,)))
    order = [e[0] for e in events]
    assert order.index("phased_activate") < order.index("native_hf")
    assert order.index("native_hf") < order.index("phased_initial_offload")
    assert order.index("phased_initial_offload") < order.index("update_weights")
    assert order.index("update_weights") < order.index("onload_kv")
    assert order.index("onload_kv") < order.index("bridge_initial_sync")
    assert order.count("update_weights") == 1
    assert not set(order) & {"generate", "train", "save_model", "eval", "save"}
    assert order.index("bridge_initial_sync") < order.index("dispose") < order.index("actor_close_submit")


@pytest.mark.parametrize("failed_stage", ["native_hf", "bridge_initial_sync"])
def test_initial_weight_probe_failure_keeps_cleanup(monkeypatch, failed_stage):
    events = []
    module, args = _import_train_module(monkeypatch, events=events, phased=True)

    def fail(_args, _manager, *, stage):
        if stage == failed_stage:
            raise RuntimeError("probe scoring failed")

    with pytest.raises(RuntimeError, match="probe scoring failed"):
        module.train(args, initial_weight_probe=fail)
    assert ("dispose",) in events
    assert not [e for e in events if e[0] in ("generate", "train", "save_model")]


def test_phased_driver_runs_two_complete_rollouts_with_inter_rollout_reload(
    monkeypatch,
):
    events = []
    train_module, args = _import_train_module(
        monkeypatch,
        events=events,
        phased=True,
        num_rollout=2,
        generate_results={0: "rollout-zero-batch", 1: "rollout-one-batch"},
    )

    train_module.train(args)

    assert [event for event in events if event[0] == "generate"] == [
        ("generate", 0),
        ("generate", 1),
    ]
    assert [event for event in events if event[0] == "train"] == [
        ("train", 0, "rollout-zero-batch"),
        ("train", 1, "rollout-one-batch"),
    ]
    weight_reloads = [
        index
        for index, event in enumerate(events)
        if event == ("onload_weights",)
    ]
    kv_reloads = [
        index for index, event in enumerate(events) if event == ("onload_kv",)
    ]
    assert len(weight_reloads) == len(kv_reloads) == 2
    assert (
        events.index(("train", 0, "rollout-zero-batch"))
        < weight_reloads[1]
        < kv_reloads[1]
        < events.index(("generate", 1))
        < events.index(("train", 1, "rollout-one-batch"))
    )


def test_driver_cleanup_prioritizes_all_engines_before_auxiliary(monkeypatch):
    events = []
    train_module, _args = _import_train_module(
        monkeypatch,
        events=events,
        phased=True,
    )
    from openevolve_adapted.examples.gpu_mode import local_worker_supervisor

    calls = []

    def cleanup(identities, **kwargs):
        calls.append((tuple(identities), kwargs["deadline_monotonic"]))
        if identities[0] == (10, 100):
            raise RuntimeError("one engine resisted cleanup")
        return ()

    monkeypatch.setattr(
        local_worker_supervisor,
        "cleanup_external_process_closure",
        cleanup,
    )
    times = iter((100.0, 200.0))
    monkeypatch.setattr(train_module.time, "monotonic", lambda: next(times))
    boot_id = __import__("pathlib").Path(
        "/proc/sys/kernel/random/boot_id"
    ).read_text(encoding="utf-8").strip()
    plan = {
        "schema": "gpu_phased_driver_cleanup_plan_v1",
        "host_boot_id": boot_id,
        "auxiliary_process_identity_closure": ((30, 300),),
        "engines": (
            {
                "index": 0,
                "engine": "engine-0",
                "process_identity_closure": ((10, 100),),
            },
            {
                "index": 1,
                "engine": "engine-1",
                "process_identity_closure": ((20, 200),),
            },
        ),
    }

    with pytest.raises(RuntimeError, match="one engine resisted cleanup"):
        train_module._execute_gpu_phased_driver_cleanup_plan(plan)

    assert calls == [
        (((10, 100), (20, 200)), 130.0),
        (((30, 300),), 230.0),
    ]
    assert ("kill", "engine-0", {"no_restart": True}) in events
    assert ("kill", "engine-1", {"no_restart": True}) in events


def test_driver_cancels_running_phased_generate_before_dispose(monkeypatch):
    events = []
    interrupt = KeyboardInterrupt("stop")
    train_module, args = _import_train_module(
        monkeypatch,
        events=events,
        phased=True,
        generate_error=interrupt,
    )

    with pytest.raises(KeyboardInterrupt, match="stop"):
        train_module.train(args)

    cancel = next(event for event in events if event[0] == "cancel")
    assert cancel[2] == {"force": False, "recursive": False}
    assert events.index(cancel) < events.index(("dispose",))
    assert not any(event[0] == "train" for event in events)


def test_driver_fail_stops_before_training_when_initial_phased_offload_times_out(
    monkeypatch,
):
    events = []
    timeout = TimeoutError("initial offload blackhole")
    train_module, args = _import_train_module(
        monkeypatch,
        events=events,
        phased=True,
        initial_offload_error=timeout,
    )

    with pytest.raises(TimeoutError, match="initial offload blackhole"):
        train_module.train(args)

    assert any(event[0] == "cancel" for event in events)
    assert ("kill", "engine-0", {"no_restart": True}) in events
    assert any(
        event[0] == "kill" and not isinstance(event[1], str)
        for event in events
    )
    assert not any(event[0] in {"generate", "train", "dispose"} for event in events)


@pytest.mark.parametrize(
    ("error_field", "num_rollout", "expected_trains"),
    (
        ("initial_weights_error", 1, 0),
        ("initial_kv_error", 1, 0),
        ("inter_weights_error", 2, 1),
        ("inter_kv_error", 2, 1),
    ),
)
def test_driver_bounds_every_phased_resume_and_fail_stops(
    monkeypatch,
    error_field,
    num_rollout,
    expected_trains,
):
    events = []
    timeout = TimeoutError(f"{error_field} blackhole")
    train_module, args = _import_train_module(
        monkeypatch,
        events=events,
        phased=True,
        num_rollout=num_rollout,
        **{error_field: timeout},
    )

    with pytest.raises(TimeoutError, match="blackhole"):
        train_module.train(args)

    assert any(event[0] == "cancel" for event in events)
    assert ("kill", "engine-0", {"no_restart": True}) in events
    assert any(
        event[0] == "kill" and not isinstance(event[1], str)
        for event in events
    )
    assert sum(event[0] == "train" for event in events) == expected_trains
    assert not any(event[0] == "dispose" for event in events)


@pytest.mark.parametrize(
    ("error_field", "num_rollout", "expected_trains"),
    (
        ("initial_weight_sync_error", 1, 0),
        ("inter_weight_sync_error", 2, 1),
    ),
)
def test_driver_bounds_phased_weight_sync_and_fail_stops_both_sides(
    monkeypatch,
    error_field,
    num_rollout,
    expected_trains,
):
    events = []
    timeout = TimeoutError(f"{error_field} blackhole")
    train_module, args = _import_train_module(
        monkeypatch,
        events=events,
        phased=True,
        num_rollout=num_rollout,
        **{error_field: timeout},
    )

    with pytest.raises(TimeoutError, match="blackhole"):
        train_module.train(args)

    assert ("actor_fail_stop",) in events
    assert ("kill", "engine-0", {"no_restart": True}) in events
    assert any(
        event[0] == "cancel"
        and event[2] == {"force": False, "recursive": True}
        for event in events
    )
    assert sum(event[0] == "train" for event in events) == expected_trains
    assert not any(event[0] in {"dispose", "actor_close"} for event in events)


def test_driver_weight_sync_deadline_fail_stops_both_sides(monkeypatch):
    events = []
    train_module, args = _import_train_module(
        monkeypatch,
        events=events,
        phased=True,
    )
    monkeypatch.setattr(
        train_module,
        "GPU_PHASED_DRIVER_WEIGHT_SYNC_TIMEOUT_SECONDS",
        0.0,
    )

    with pytest.raises(
        TimeoutError,
        match="phased initial weight sync timed out",
    ):
        train_module.train(args)

    assert ("actor_fail_stop",) in events
    assert ("kill", "engine-0", {"no_restart": True}) in events
    assert any(
        event[0] == "cancel"
        and event[2] == {"force": False, "recursive": True}
        for event in events
    )
    assert not any(event[0] in {"train", "dispose", "actor_close"} for event in events)


def test_phased_disposes_manager_before_bounded_actor_tracking_close(
    monkeypatch,
):
    events = []
    train_module, args = _import_train_module(
        monkeypatch,
        events=events,
        phased=True,
    )
    monkeypatch.setattr(
        train_module,
        "GPU_PHASED_DRIVER_TRACKING_CLOSE_TIMEOUT_SECONDS",
        0.0,
    )

    with pytest.raises(RuntimeError, match="tracking cleanup failed"):
        train_module.train(args)

    assert events.index(("dispose",)) < events.index(
        ("actor_close_submit",)
    )
    assert ("actor_fail_stop",) in events
    assert any(
        event[0] == "cancel"
        and event[1] == "actor-close"
        and event[2] == {"force": False, "recursive": True}
        for event in events
    )
    assert ("actor_close",) not in events


def test_driver_kills_gpu_cold_manager_when_cleanup_plan_publication_times_out(
    monkeypatch,
):
    events = []
    timeout = TimeoutError("cleanup plan blackhole")
    train_module, args = _import_train_module(
        monkeypatch,
        events=events,
        phased=True,
        prepare_plan_error=timeout,
    )

    with pytest.raises(TimeoutError, match="cleanup plan blackhole"):
        train_module.train(args)

    cancel = next(event for event in events if event[0] == "cancel")
    assert cancel[2] == {"force": False, "recursive": True}
    assert any(
        event[0] == "kill" and not isinstance(event[1], str)
        for event in events
    )
    assert not any(
        event[0]
        in {
            "phased_activate",
            "phased_initial_offload",
            "generate",
            "train",
            "dispose",
        }
        for event in events
    )


def test_driver_uses_preheld_guardian_plan_when_phased_activate_blackholes(
    monkeypatch,
):
    events = []
    timeout = TimeoutError("activate blackhole")
    train_module, args = _import_train_module(
        monkeypatch,
        events=events,
        phased=True,
        activate_error=timeout,
    )

    with pytest.raises(TimeoutError, match="activate blackhole"):
        train_module.train(args)

    assert events.index(("guardian_plan",)) < events.index(
        ("phased_activate",)
    )
    assert any(event[0] == "cancel" for event in events)
    assert ("kill", "engine-0", {"no_restart": True}) in events
    assert any(
        event[0] == "kill" and not isinstance(event[1], str)
        for event in events
    )
    assert not any(
        event[0] in {
            "phased_initial_offload",
            "generate",
            "train",
            "dispose",
        }
        for event in events
    )


def test_driver_uses_retained_plan_when_phased_dispose_times_out(monkeypatch):
    events = []
    timeout = TimeoutError("dispose blackhole")
    train_module, args = _import_train_module(
        monkeypatch,
        events=events,
        phased=True,
        dispose_error=timeout,
    )

    with pytest.raises(RuntimeError, match="tracking cleanup failed"):
        train_module.train(args)

    assert ("dispose",) in events
    assert ("kill", "engine-0", {"no_restart": True}) in events
    assert any(
        event[0] == "kill" and not isinstance(event[1], str)
        for event in events
    )


def test_nonphased_dispose_timeout_is_bounded_and_kills_rollout_manager(
    monkeypatch,
):
    events = []
    generation_error = RuntimeError("synthetic nonphased rollout fatal")
    dispose_timeout = TimeoutError("nonphased dispose blackhole")
    train_module, args = _import_train_module(
        monkeypatch,
        events=events,
        phased=False,
        generate_error=generation_error,
        dispose_error=dispose_timeout,
    )

    with pytest.raises(RuntimeError, match="synthetic nonphased rollout fatal"):
        train_module.train(args)

    assert ("dispose",) in events
    assert any(
        event[0] == "cancel"
        and event[2].get("force") is True
        for event in events
    )
    assert any(
        event[0] == "kill"
        and event[2].get("no_restart") is True
        for event in events
    )


def test_nonphased_generate_failure_kills_manager_after_successful_dispose(
    monkeypatch,
):
    events = []
    generation_error = RuntimeError("synthetic detached-task fatal")
    train_module, args = _import_train_module(
        monkeypatch,
        events=events,
        phased=False,
        generate_error=generation_error,
    )

    with pytest.raises(RuntimeError, match="synthetic detached-task fatal"):
        train_module.train(args)

    kill = next(
        event
        for event in events
        if event[0] == "kill"
        and event[2].get("no_restart") is True
    )
    assert events.index(("dispose",)) < events.index(kill)
    assert events.index(kill) < events.index(("actor_close",))
    assert events.index(kill) < events.index(("finish_tracking",))
