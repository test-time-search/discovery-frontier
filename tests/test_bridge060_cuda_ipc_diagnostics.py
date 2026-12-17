"""CPU contract tests for opt-in diagnostics, not CUDA runtime validation."""

import ast
import __future__
import json
import logging
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "slime/backends/megatron_utils/update_weight/update_weight_from_tensor.py"


@pytest.mark.parametrize("rank", range(8))
@pytest.mark.parametrize("train_tp,rollout_tp", [(4, 2), (2, 2), (1, 1)])
def test_train_ranks_map_to_colocated_rollout_engines(rank, train_tp, rollout_tp):
    tree = ast.parse(SOURCE.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "UpdateWeightFromTensor")
    methods = [node for node in cls.body if isinstance(node, ast.FunctionDef)
               and node.name in {"__init__", "connect_rollout_engines"}]
    groups = []

    def new_group(*, ranks, backend):
        assert backend == "gloo"
        groups.append(ranks)
        return ranks

    namespace = {
        "dist": SimpleNamespace(get_world_size=lambda: 8, get_rank=lambda: rank, new_group=new_group),
        "HfWeightIteratorBase": SimpleNamespace(create=lambda **kw: object()),
    }
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(SOURCE), "exec",
                 flags=__future__.annotations.compiler_flag), namespace)
    updater = SimpleNamespace()
    args = SimpleNamespace(actor_num_nodes=1, actor_num_gpus_per_node=8,
                           tensor_model_parallel_size=train_tp, rollout_num_gpus_per_engine=rollout_tp)
    namespace["__init__"](updater, args, [], lambda: {}, model_name="qwen3_5", quantization_config=None)
    engines = [object() for _ in range(8 // rollout_tp)]
    namespace["connect_rollout_engines"](updater, engines, object())
    assert groups == [list(range(start, start + rollout_tp)) for start in range(0, 8, rollout_tp)]
    assert updater._ipc_gather_group == groups[rank // rollout_tp]
    assert updater._ipc_gather_src == (rank // rollout_tp) * rollout_tp
    assert updater._ipc_engine is engines[rank // rollout_tp]
    assert updater.use_distribute is False
    assert args.tensor_model_parallel_size == train_tp


def load_diagnostics(enabled="1", sync_error=None, serialize_error=None, log_error=False, metadata_error=None):
    calls = []
    records = []
    payload = {"flattened_tensor": SimpleNamespace(
        device="cuda:7", dtype="torch.uint8", shape=(8192,), numel=lambda: 8192,
        element_size=lambda: 1, data_ptr=lambda: 123,
        untyped_storage=lambda: SimpleNamespace(data_ptr=lambda: 123, nbytes=lambda: 8192),
    )}

    def sync(device):
        calls.append(("sync", device))
        if sync_error:
            raise sync_error

    def current_device():
        if metadata_error is not None:
            raise metadata_error
        return 0

    def serialize(value, *, output_str):
        calls.append(("serialize", value, output_str))
        if serialize_error:
            raise serialize_error
        return "wire"

    def details(flat):
        calls.append(("details", flat))
        return {"legacy_ipc_capable": 1, "tms_interesting_region": False}

    def log(fmt, record):
        if log_error:
            raise RuntimeError("logger unavailable")
        assert fmt == "[qwen38-ipc] %s"
        records.append(json.loads(record))

    namespace = {
        "os": SimpleNamespace(environ={"BRIDGE060_QWEN38_IPC_DIAGNOSTICS": enabled}),
        "json": json, "threading": SimpleNamespace(get_ident=lambda: 42),
        "dist": SimpleNamespace(get_rank=lambda: 7),
        "logger": SimpleNamespace(warning=log, error=log),
        "MultiprocessingSerializer": SimpleNamespace(serialize=serialize),
        "_ipc_memory_details": details,
        "torch": SimpleNamespace(cuda=SimpleNamespace(
            current_device=current_device, synchronize=sync,
            memory=SimpleNamespace(get_allocator_backend=lambda: "native"),
        )),
    }
    tree = ast.parse(SOURCE.read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in {"_serialize_ipc_payload", "_log_ipc_diagnostic"}]
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace["_serialize_ipc_payload"], payload, calls, records


@pytest.mark.parametrize("flag", [None, "", "0", "true"])
def test_disabled_preserves_original_serializer_call(flag):
    serialize, _, calls, records = load_diagnostics(enabled=flag)
    original = object()  # Must not inspect even the payload without opt-in.
    assert serialize(original) == "wire"
    assert calls == [("serialize", original, True)]
    assert records == []


def test_opt_in_syncs_tensor_device_before_inspection_and_serialization():
    serialize, payload, calls, records = load_diagnostics()
    assert serialize(payload) == "wire"
    assert [call[0] for call in calls] == ["sync", "details", "serialize"]
    assert calls[0] == ("sync", "cuda:7")
    assert [row["stage"] for row in records] == ["before_sync", "before_serialize", "serialize_pass"]
    assert records[1]["legacy_ipc_capable"] == 1
    assert records[1]["tms_interesting_region"] is False
    assert records[1]["nbytes"] == 8192
    assert records[1]["current_device"] == 0
    assert records[1]["device"] == "cuda:7"


def test_sync_failure_stops_before_serializer_and_preserves_exception():
    failure = RuntimeError("upstream async CUDA failure")
    serialize, payload, calls, records = load_diagnostics(sync_error=failure)
    with pytest.raises(RuntimeError) as result:
        serialize(payload)
    assert result.value is failure
    assert calls == [("sync", "cuda:7")]
    assert records[-1]["stage"] == "sync_failed"


def test_serializer_failure_is_distinct_and_not_retried():
    failure = RuntimeError("invalid argument")
    serialize, payload, calls, records = load_diagnostics(serialize_error=failure)
    with pytest.raises(RuntimeError) as result:
        serialize(payload)
    assert result.value is failure
    assert [call[0] for call in calls].count("serialize") == 1
    assert records[-1]["stage"] == "serialize_failed"


@pytest.mark.parametrize("failure_stage", ["sync", "serialize"])
def test_logging_failure_does_not_replace_original_exception(failure_stage):
    failure = RuntimeError("original CUDA error")
    serialize, payload, _, _ = load_diagnostics(
        **{f"{failure_stage}_error": failure}, log_error=True,
    )
    with pytest.raises(RuntimeError) as result:
        serialize(payload)
    assert result.value is failure


def test_logging_failure_does_not_block_success():
    serialize, payload, calls, _ = load_diagnostics(log_error=True)
    assert serialize(payload) == "wire"
    assert [call[0] for call in calls] == ["sync", "details", "serialize"]


def test_metadata_query_failure_does_not_skip_sync_boundary():
    failure = RuntimeError("sync failed")
    serialize, payload, calls, records = load_diagnostics(
        metadata_error=RuntimeError("device query failed"), sync_error=failure,
    )
    with pytest.raises(RuntimeError) as result:
        serialize(payload)
    assert result.value is failure
    assert calls == [("sync", "cuda:7")]
    assert "device query failed" in records[0]["metadata_query_error"]
    assert records[-1]["stage"] == "sync_failed"


def test_metadata_query_failure_does_not_block_serialization():
    serialize, payload, calls, records = load_diagnostics(metadata_error=RuntimeError("metadata unavailable"))
    assert serialize(payload) == "wire"
    assert [call[0] for call in calls] == ["sync", "details", "serialize"]
    assert records[-1]["stage"] == "serialize_pass"


def test_memory_queries_are_optional_without_cuda_or_tms(monkeypatch):
    import builtins

    original_import = builtins.__import__

    def missing_optional(name, *args, **kwargs):
        if name in {"torch_memory_saver", "cuda.bindings"}:
            raise ImportError("unavailable diagnostic module")
        return original_import(name, *args, **kwargs)

    tree = ast.parse(SOURCE.read_text())
    func = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_ipc_memory_details")
    namespace = {}
    exec(compile(ast.Module(body=[func], type_ignores=[]), str(SOURCE), "exec"), namespace)
    monkeypatch.setattr(builtins, "__import__", missing_optional)
    result = namespace["_ipc_memory_details"](object())
    assert "ImportError" in result["tms_query_error"]
    assert "ImportError" in result["pointer_query_error"]


@pytest.mark.parametrize("pointer,found", [(1024, True), (1100, True), (2048, False)])
def test_segment_lookup_matches_device_and_half_open_allocation(pointer, found):
    calls = []
    segment = {
        "device": 7, "address": 1024, "total_size": 1024,
        "stream": 42, "segment_pool_id": (0, 9), "is_expandable": False,
        "blocks": [{"address": 1024, "size": 1024, "requested_size": 512, "state": "active_allocated"}],
    }

    def snapshot(**kwargs):
        calls.append(kwargs)
        return [{**segment, "device": 0, "segment_pool_id": (0, 0)}, segment]

    namespace = {"torch": SimpleNamespace(cuda=SimpleNamespace(memory_snapshot=snapshot))}
    tree = ast.parse(SOURCE.read_text())
    func = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_ipc_segment_details")
    exec(compile(ast.Module(body=[func], type_ignores=[]), str(SOURCE), "exec"), namespace)
    flat = SimpleNamespace(device=SimpleNamespace(index=7), data_ptr=lambda: pointer)
    result = namespace["_ipc_segment_details"](flat)
    assert calls == [{"include_traces": False}]
    assert result["segment_found"] is found
    if found:
        assert result["allocation_segment_pool_id"] == (0, 9)
        assert result["allocation_block"]["requested_size"] == 512
    else:
        assert result == {"segment_found": False}


@pytest.mark.parametrize("query_result,capable", [(0, 0), (0, 1), (1, 0)])
@pytest.mark.parametrize("snapshot_error", [False, True])
def test_segment_query_only_for_non_ipc_allocations_and_cannot_mask_error(query_result, capable, snapshot_error):
    calls = []

    def segment_details(flat):
        calls.append(flat)
        if snapshot_error:
            raise RuntimeError("snapshot unavailable")
        return {"segment_found": True, "allocation_segment_pool_id": (0, 9)}

    driver = SimpleNamespace(
        CUpointer_attribute=SimpleNamespace(CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE=10),
        cuPointerGetAttribute=lambda *_: (query_result, capable),
    )

    def import_optional(name, *args, **kwargs):
        if name == "torch_memory_saver":
            return SimpleNamespace(torch_memory_saver=SimpleNamespace(_impl=None))
        if name == "cuda.bindings":
            return SimpleNamespace(driver=driver)
        raise ImportError(name)

    import builtins

    namespace = {
        "__builtins__": {**vars(builtins), "__import__": import_optional},
        "_ipc_segment_details": segment_details,
    }
    tree = ast.parse(SOURCE.read_text())
    func = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_ipc_memory_details")
    exec(compile(ast.Module(body=[func], type_ignores=[]), str(SOURCE), "exec"), namespace)
    flat = SimpleNamespace(data_ptr=lambda: 123)
    result = namespace["_ipc_memory_details"](flat)
    should_query = query_result == 0 and capable == 0
    assert calls == ([flat] if should_query else [])
    assert ("segment_query_error" in result) is (should_query and snapshot_error)
    assert result["pointer_query_result"] == query_result
    assert result["legacy_ipc_capable"] == (capable if query_result == 0 else None)


def test_real_sender_uses_diagnostic_wrapper():
    tree = ast.parse(SOURCE.read_text())
    sender = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_send_to_colocated_engine")
    assert any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_serialize_ipc_payload"
               for node in ast.walk(sender))
    assert any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_build_ipc_bucket"
               for node in ast.walk(sender))
    updater = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "UpdateWeightFromTensor")
    send = next(node for node in updater.body if isinstance(node, ast.FunctionDef) and node.name == "_send_hf_params")
    assert any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_new_ipc_mem_pool"
               for node in ast.walk(send))


@pytest.mark.parametrize("tms_state", [None, True])
def test_private_pool_creation_rejects_outside_disabled_tms_region(tms_state):
    namespace = {
        "_ipc_bucket_context": lambda: {"tms_interesting_region": tms_state},
        "torch": SimpleNamespace(cuda=SimpleNamespace(MemPool=lambda: pytest.fail("pool created"))),
        "dist": SimpleNamespace(get_rank=lambda: 0),
        "_log_ipc_diagnostic": lambda *_: pytest.fail("diagnostic logged"),
    }
    tree = ast.parse(SOURCE.read_text())
    func = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_new_ipc_mem_pool")
    exec(compile(ast.Module(body=[func], type_ignores=[]), str(SOURCE), "exec"), namespace)
    with pytest.raises(RuntimeError, match=r"torch_memory_saver\.disable"):
        namespace["_new_ipc_mem_pool"]()


def test_private_pool_helper_records_auditable_context():
    records = []
    pool = SimpleNamespace(id=(3, 9))
    context = {
        "tms_interesting_region": False,
        "current_device": 7,
        "current_stream": 42,
        "thread_id": 123,
    }
    namespace = {
        "_ipc_bucket_context": lambda: context,
        "torch": SimpleNamespace(cuda=SimpleNamespace(MemPool=lambda: pool)),
        "dist": SimpleNamespace(get_rank=lambda: 7),
        "_log_ipc_diagnostic": lambda info, stage: records.append((stage, info)),
    }
    tree = ast.parse(SOURCE.read_text())
    func = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_new_ipc_mem_pool")
    exec(compile(ast.Module(body=[func], type_ignores=[]), str(SOURCE), "exec"), namespace)
    assert namespace["_new_ipc_mem_pool"]() is pool
    assert records == [("private_pool_created", {"rank": 7, "pool_id": [3, 9], **context})]


def load_update_lifecycle(*, enabled="1", chunks=("chunk-a", "chunk-b"), fail_receive_at=None,
                          qwen38=False, log_error=False):
    calls = []
    pools = []
    failure = RuntimeError("receiver failed")

    def new_pool():
        pool = object()
        pools.append(pool)
        calls.append(("new_pool", pool))
        return pool

    def send(hf_named_tensors, **kwargs):
        calls.append(("send", hf_named_tensors, kwargs["ipc_mem_pool"]))
        return [f"ref-{hf_named_tensors}"], {"chunk": hf_named_tensors}

    def ray_get(refs):
        calls.append(("ray_get", refs))
        if (
            fail_receive_at is not None
            and sum(call[0] == "ray_get" for call in calls) == fail_receive_at
        ):
            raise failure

    def log_failure(message):
        calls.append(("original_failure", sys.exc_info()[1], updater._ipc_mem_pool))
        if log_error:
            raise RuntimeError("logger failed")
        logging.getLogger(__name__).exception(message)

    tree = ast.parse(SOURCE.read_text())
    source_class = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "UpdateWeightFromTensor"
    )
    methods = [
        node for node in source_class.body
        if isinstance(node, ast.FunctionDef) and node.name in {"update_weights", "_send_hf_params"}
    ]
    next(node for node in methods if node.name == "update_weights").decorator_list = []
    lifecycle_class = ast.ClassDef(
        name="LifecycleUpdater",
        bases=[],
        keywords=[],
        body=methods,
        decorator_list=[],
    )
    module = ast.fix_missing_locations(ast.Module(body=[lifecycle_class], type_ignores=[]))
    environment = {} if enabled is None else {"BRIDGE060_QWEN38_IPC_PRIVATE_POOL": enabled}
    namespace = {
        "Any": object,
        "ObjectRef": object,
        "os": SimpleNamespace(environ=environment),
        "dist": SimpleNamespace(
            get_rank=lambda: 1,
            barrier=lambda **kwargs: calls.append(("barrier", kwargs)),
        ),
        "get_gloo_group": lambda: "gloo",
        "ray": SimpleNamespace(get=ray_get),
        "torch": SimpleNamespace(cuda=SimpleNamespace(
            ipc_collect=lambda: calls.append(("ipc_collect",)),
        )),
        "_new_ipc_mem_pool": new_pool,
        "_send_to_colocated_engine": send,
        "logger": SimpleNamespace(exception=log_failure),
    }
    exec(compile(module, str(SOURCE), "exec"), namespace)
    updater = namespace["LifecycleUpdater"]()
    updater.args = SimpleNamespace(custom_model_provider_path=(
        "tools.qwen38_27b_bridge.qwen38_27b_bridge_model_provider" if qwen38 else None
    ))
    updater.weight_version = 0
    updater.rollout_engines = []
    updater.quantization_config = None
    updater.weights_getter = lambda: "weights"
    updater._hf_weight_iterator = SimpleNamespace(
        get_hf_weight_chunks=lambda weights: chunks,
    )
    updater._ipc_mem_pool = None
    updater._ipc_engine = object()
    updater._ipc_gather_src = 0
    updater._ipc_gather_group = object()
    updater.use_distribute = False
    return updater, calls, pools, failure


def test_private_pool_is_created_once_per_update_reused_across_chunks_and_released():
    updater, calls, pools, _ = load_update_lifecycle()
    updater.update_weights()
    assert updater._ipc_mem_pool is None
    updater.update_weights()
    sent_pools = [call[2] for call in calls if call[0] == "send"]
    assert len(pools) == 2
    assert sent_pools == [pools[0], pools[0], pools[1], pools[1]]
    assert updater.weight_version == 2
    assert updater._ipc_mem_pool is None


def test_private_pool_is_released_when_receiver_fails():
    updater, calls, pools, failure = load_update_lifecycle(fail_receive_at=2)
    with pytest.raises(RuntimeError) as result:
        updater.update_weights()
    assert result.value is failure
    assert len(pools) == 1
    assert [call[2] for call in calls if call[0] == "send"] == [pools[0], pools[0]]
    assert updater._ipc_mem_pool is None
    assert not any(call[0] == "original_failure" for call in calls)


@pytest.mark.parametrize("log_error", [False, True])
def test_qwen38_logs_original_traceback_before_pool_cleanup(caplog, log_error):
    updater, calls, pools, failure = load_update_lifecycle(
        fail_receive_at=2, qwen38=True, log_error=log_error,
    )
    with pytest.raises(RuntimeError) as caught:
        updater.update_weights()
    assert caught.value is failure
    assert ("original_failure", failure, pools[0]) in calls
    assert updater._ipc_mem_pool is None
    if not log_error:
        assert "before pool cleanup" in caplog.text
        assert "RuntimeError: receiver failed" in caplog.text
        assert caplog.records[-1].exc_info[1] is failure


@pytest.mark.parametrize("enabled", [None, "", "0", "true"])
def test_private_pool_disabled_never_creates_pool(enabled):
    updater, calls, pools, _ = load_update_lifecycle(enabled=enabled)
    updater.update_weights()
    assert pools == []
    assert [call[2] for call in calls if call[0] == "send"] == [None, None]
    assert updater._ipc_mem_pool is None


def load_bucket_observer(*, enabled="1", existed=True, snapshot_error=None, creation_error=None, native_error=None):
    calls, records = [], []
    segment = {
        "device": 7, "address": 1024, "total_size": 2048, "stream": 42,
        "segment_pool_id": (0, 0), "is_expandable": False,
        "blocks": [{"address": 1024, "size": 2048, "state": "inactive"}],
    }
    flat = SimpleNamespace(device=SimpleNamespace(index=7), data_ptr=lambda: 1100)
    bucket = SimpleNamespace(get_flattened_tensor=lambda: flat)

    def snapshot(**kwargs):
        calls.append(("snapshot", kwargs))
        number = sum(call[0] == "snapshot" for call in calls)
        if number == snapshot_error:
            raise RuntimeError("snapshot unavailable")
        if number == 1:
            return [segment] if existed else []
        return [{**segment, "blocks": [{"address": 1100, "size": 100, "state": "active_allocated"}]}]

    def create(*, named_tensors):
        calls.append(("create", named_tensors))
        if creation_error is not None:
            raise creation_error
        return bucket

    def context():
        calls.append(("context",))
        return {"current_stream": 42, "current_device": 7,
                "thread_id": 123, "tms_interesting_region": False}

    def native_details():
        calls.append(("native_details",))
        if native_error is not None:
            raise native_error
        return {"process_default_symbols": {}}

    class PoolContext:
        def __init__(self, pool):
            self.pool = pool

        def __enter__(self):
            calls.append(("pool_enter", self.pool))

        def __exit__(self, *_):
            calls.append(("pool_exit", self.pool))

    def use_mem_pool(pool):
        calls.append(("use_mem_pool", pool))
        return PoolContext(pool)

    namespace = {
        "_ipc_bucket_observed": False,
        "os": SimpleNamespace(environ={"BRIDGE060_QWEN38_IPC_DIAGNOSTICS": enabled}),
        "dist": SimpleNamespace(get_rank=lambda: 7), "_ipc_bucket_context": context,
        "_ipc_native_library_details": native_details,
        "torch": SimpleNamespace(cuda=SimpleNamespace(
            memory_snapshot=snapshot,
            use_mem_pool=use_mem_pool,
        )),
        "FlattenedTensorBucket": create,
        "_log_ipc_diagnostic": lambda info, stage, error=None: records.append({**info, "stage": stage, "error": error}),
    }
    tree = ast.parse(SOURCE.read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in {"_build_ipc_bucket", "_ipc_segment_details"}]
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace["_build_ipc_bucket"], bucket, calls, records


@pytest.mark.parametrize("enabled", [None, "", "0", "true"])
def test_bucket_observer_disabled_is_direct_constructor_only(enabled):
    build, bucket, calls, records = load_bucket_observer(enabled=enabled)
    inputs = object()  # A diagnostic-off path must not inspect inputs.
    assert build(inputs) is bucket
    assert calls == [("create", inputs)]
    assert records == []


def test_private_pool_routes_bucket_without_touching_default_cached_segments():
    build, bucket, calls, records = load_bucket_observer(enabled="0")
    inputs = object()
    pool = object()
    assert build(inputs, ipc_mem_pool=pool) is bucket
    assert calls == [
        ("use_mem_pool", pool),
        ("pool_enter", pool),
        ("create", inputs),
        ("pool_exit", pool),
    ]
    assert records == []


@pytest.mark.parametrize("existed", [False, True])
def test_first_actual_bucket_observed_once_without_changing_output(existed):
    build, bucket, calls, records = load_bucket_observer(existed=existed)
    inputs = object()
    assert build(inputs) is bucket
    assert [call[0] for call in calls] == ["native_details", "context", "snapshot", "create", "context", "snapshot"]
    record = records[0]
    assert record["native_libraries"] == {"process_default_symbols": {}}
    assert record["segment_address_seen_before"] is existed
    assert record["segment_before"]["segment_found"] is existed
    assert record["segment_after"]["allocation_block"]["state"] == "active_allocated"
    assert record["before_context"] == record["after_context"]
    assert record["rank"] == 7 and record["output_ptr"] == 1100
    if existed:
        assert record["segment_before"]["allocation_block"]["state"] == "inactive"
    calls.clear()
    assert build(inputs) is bucket
    assert calls == [("create", inputs)]
    assert len(records) == 1


@pytest.mark.parametrize("snapshot_error", [1, 2])
def test_bucket_snapshot_failure_does_not_change_constructor_result(snapshot_error):
    build, bucket, calls, records = load_bucket_observer(snapshot_error=snapshot_error)
    assert build(object()) is bucket
    assert sum(call[0] == "create" for call in calls) == 1
    error_key = "before_query_error" if snapshot_error == 1 else "after_query_error"
    assert "snapshot unavailable" in records[0][error_key]
    assert "segment_address_seen_before" not in records[0]


def test_bucket_creation_failure_is_not_retried_or_replaced_by_diagnostics():
    error = RuntimeError("original allocation failure")
    build, _, calls, records = load_bucket_observer(creation_error=error)
    with pytest.raises(RuntimeError) as result:
        build(object())
    assert result.value is error
    assert [call[0] for call in calls] == ["native_details", "context", "snapshot", "create"]
    assert records[0]["stage"] == "bucket_creation_failed"
    assert records[0]["error"] is error


@pytest.mark.parametrize("creation_fails", [False, True])
def test_native_library_diagnostic_failure_does_not_change_bucket_behavior(creation_fails):
    error = RuntimeError("original allocation failure") if creation_fails else None
    build, bucket, calls, records = load_bucket_observer(
        native_error=OSError("dladdr unavailable"), creation_error=error,
    )
    if creation_fails:
        with pytest.raises(RuntimeError) as result:
            build(object())
        assert result.value is error
    else:
        assert build(object()) is bucket
    assert sum(call[0] == "create" for call in calls) == 1
    assert "dladdr unavailable" in records[0]["native_library_query_error"]


@pytest.mark.parametrize("global_symbols_available", [False, True])
@pytest.mark.parametrize("maps_available", [False, True])
@pytest.mark.parametrize("dladdr_available", [False, True])
def test_native_library_details_are_read_only_and_distinguish_controller_state(
    monkeypatch, global_symbols_available, maps_available, dladdr_available,
):
    import ctypes
    import sys

    namespace = {}
    tree = ast.parse(SOURCE.read_text())
    func = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name == "_ipc_native_library_details")
    exec(compile(ast.Module(body=[func], type_ignores=[]), str(SOURCE), "exec"), namespace)
    calls = []
    process = ctypes.CDLL(None)
    fake_process = SimpleNamespace(**({"dladdr": process.dladdr} if dladdr_available else {}))
    # Exercise real dladdr/ctypes ABI using libc without needing CUDA. The
    # malloc/setter symbols must only be inspected, never called.
    global_getter = ctypes.CFUNCTYPE(ctypes.c_bool)(lambda: True)
    controller_getter = ctypes.CFUNCTYPE(ctypes.c_bool)(lambda: False)
    setter = ctypes.CFUNCTYPE(None, ctypes.c_bool)(lambda _: calls.append("setter"))
    controller = SimpleNamespace(
        _name="/runtime/torch_memory_saver_preload.so", cudaMalloc=process.malloc,
        tms_get_interesting_region=controller_getter, tms_set_interesting_region=setter,
    )
    if global_symbols_available:
        fake_process.cudaMalloc = process.malloc
        fake_process.tms_get_interesting_region = global_getter
        fake_process.tms_set_interesting_region = setter
    signatures_before = (controller_getter.argtypes, controller_getter.restype)
    monkeypatch.setitem(sys.modules, "torch_memory_saver", SimpleNamespace(
        torch_memory_saver=SimpleNamespace(_impl=SimpleNamespace(
            _hook_mode="preload", _binary_wrapper=SimpleNamespace(cdll=controller),
        )),
    ))

    def cdll(name):
        calls.append(("CDLL", name))
        assert name is None  # Never load another CUDA/TMS library.
        return fake_process

    maps = (
        "100-200 r-xp 0 08:01 11 /runtime/torch_memory_saver_preload.so\n"
        "200-300 rw-p 0 08:01 11 /runtime/torch_memory_saver_preload.so\n"
        "300-400 r-xp 0 08:01 12 /runtime/torch_memory_saver_preload.so (deleted)\n"
        "400-500 r-xp 0 08:01 13 /runtime/libcudart.so.12\n"
        "500-600 r-xp 0 08:01 14 /runtime/libc10_cuda.so\n"
        "600-700 r-xp 0 08:01 15 /unrelated/private_file\n"
        "700-800 rw-p 0 00:00 0\n"
    )

    def read_maps(path, *args, **kwargs):
        assert str(path) == "/proc/self/maps"
        if not maps_available:
            raise OSError("maps unavailable")
        return maps

    monkeypatch.setattr(ctypes, "CDLL", cdll)
    monkeypatch.setattr(Path, "read_text", read_maps)
    details = namespace["_ipc_native_library_details"]()
    assert calls == [("CDLL", None)]
    assert (controller_getter.argtypes, controller_getter.restype) == signatures_before
    assert details["controller_symbols"]["tms_get_interesting_region"]["interesting_region"] is False
    assert details["lookup_scope"] == "RTLD_DEFAULT_not_libtorch_PLT"
    assert details["controller_initialized"] is True
    if dladdr_available:
        assert details["controller_symbols"]["cudaMalloc"]["provider"]
    else:
        assert "provider_query_error" in details["controller_symbols"]["cudaMalloc"]
    if global_symbols_available:
        assert details["process_default_symbols"]["tms_get_interesting_region"]["interesting_region"] is True
    else:
        assert "error" in details["process_default_symbols"]["tms_get_interesting_region"]
    if maps_available:
        assert {row["inode"] for row in details["mapped_libraries"]} == {"11", "12", "13", "14"}
    else:
        assert "maps unavailable" in details["maps_query_error"]

    # Broken/missing controller metadata must not discard global/maps evidence.
    sys.modules["torch_memory_saver"].torch_memory_saver._impl = SimpleNamespace()
    broken = namespace["_ipc_native_library_details"]()
    assert "controller_query_error" in broken
    assert broken["process_default_symbols"] == details["process_default_symbols"]
    if maps_available:
        assert broken["mapped_libraries"] == details["mapped_libraries"]

    # Also exercise no loaded TMS, and a CUDA-named symbol that traps any call.
    fake_process.cudaMalloc = ctypes.CFUNCTYPE(ctypes.c_int)(lambda: calls.append("malloc") or 0)
    monkeypatch.delitem(sys.modules, "torch_memory_saver")
    unloaded = namespace["_ipc_native_library_details"]()
    assert unloaded["controller_initialized"] is False
    assert "controller_symbols" not in unloaded
    assert calls == [("CDLL", None)] * 3
