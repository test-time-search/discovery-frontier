"""Pancreas training evaluation with candidate-independent metric computation.

Fixed preparation runs once in a verified Slurm step per evaluator/input identity.
Each request then shares one Slurm step across cached-input checks, candidate,
and score. A cold request subtracts preparation runtime from the existing total
timeout. Short-lived workers without an evaluator scope keep all three phases
in one step. Only the candidate phase imports model code; it sees training counts,
and the scorer receives a checked numeric NPY construction rather than metrics.
The legacy local evaluator and PBMC/Tabula postrun pipeline are unchanged.
"""

from __future__ import annotations

import copy
import inspect
import json
import os
from pathlib import Path
from typing import Any

from openevolve.modular_utils.candidate_module import wrap_candidate_module
from openevolve.modular_utils.evaluation_controller import UniversalEvaluationController
from openevolve.modular_utils.file_io_controller import (
    DEFAULT_MAX_RESULT_BYTES,
    extract_solution_data_universal,
    open_candidate_result,
)
from openevolve.modular_utils.resource_containment import ResourceContainmentFatal
from openevolve.modular_utils.execution_diagnostics import execution_failure_diagnostics
from openevolve.modular_utils.slurm_bwrap_backend import current_execution_cancellation_scope
from openevolve.modular_utils.trusted_temporary_directory import TrustedTemporaryDirectory
from openevolve_adapted.examples.denoising.preparation_cache import (
    get_prepared_inputs, preparation_identity, publish_inputs, trusted_io_failure,
)
from openevolve_adapted.examples.denoising.upstream_source import (
    DENOISING_IMPORTS,
    EVALUATE_MSE_FUNC,
    EVALUATE_POISSON_FUNC,
    RUN_DENOISING_EVAL_FUNC,
)


def build_candidate_wrapper(child_code: str) -> str:
    """Keep the candidate function contract and export predictions/input state."""
    module_source = f'''# Denoising isolated candidate wrapper; model source is unchanged.
{DENOISING_IMPORTS}

{EVALUATE_MSE_FUNC}

{EVALUATE_POISSON_FUNC}

# === MODEL CODE START ===
{child_code}
# === MODEL CODE END ===
'''
    invocation = '''import json as _tt_json
import os as _tt_os
import numpy as _tt_numpy
_tt_train = _tt_numpy.load(_tt_os.environ["DENOISING_TRAIN_PATH"], allow_pickle=False)
_tt_denoised = _tt_program.magic_denoise(_tt_train, random_state=42)
_tt_numpy.save("denoised.npy", _tt_numpy.asarray(_tt_denoised), allow_pickle=False)
_tt_numpy.save("post_train.npy", _tt_train, allow_pickle=False)
with open("post_train_layout.json", "w", encoding="utf-8") as _tt_layout:
    _tt_json.dump({
        "strides": list(_tt_train.strides),
        "alignment_mod": int(_tt_train.ctypes.data % max(1, _tt_train.dtype.alignment)),
    }, _tt_layout)
'''
    return wrap_candidate_module(module_source, invocation)


def copy_candidate_matrix(directory, destination, expected_shape, *, name="denoised.npy",
                          max_bytes=None, allowed_kinds="buif", max_scalar_bytes=16):
    """Validate an NPY header before allocation and copy a bounded numeric array.

    This function is also embedded into the separate trusted scoring program.
    No pickle, object dtype, or unchecked candidate-provided dimensions reach
    numpy.load. Predictions retain the original shape/real-dtype contract.
    Post-call input state may change shape/dtype and instead uses the configured
    file-byte limit. Its numeric scalar width is not capped by the Y transport.
    """
    import math
    import os
    import struct
    import numpy as np

    expected_shape = None if expected_shape is None else tuple(expected_shape)
    max_header_bytes = 10000
    if max_bytes is None:
        if expected_shape is None or max_scalar_bytes is None:
            raise ValueError("an unconstrained shape requires an explicit byte limit")
        max_bytes = math.prod(expected_shape) * max_scalar_bytes + max_header_bytes + 12
    with open_candidate_result(directory, name, max_bytes=max_bytes) as source:
        version = np.lib.format.read_magic(source)
        # numpy checks max_header_size after reading the declared header. Bound
        # the length field first so a forged v2 header cannot request gigabytes.
        header_position = source.tell()
        length_format = { (1, 0): "<H", (2, 0): "<I" }.get(version)
        if length_format is None:
            raise ValueError("unsupported candidate NPY format")
        length_bytes = source.read(struct.calcsize(length_format))
        if len(length_bytes) != struct.calcsize(length_format):
            raise ValueError("truncated candidate NPY header")
        if struct.unpack(length_format, length_bytes)[0] > max_header_bytes:
            raise ValueError("candidate NPY header exceeds its byte limit")
        source.seek(header_position)
        if version == (1, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(
                source, max_header_size=max_header_bytes,
            )
        elif version == (2, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(
                source, max_header_size=max_header_bytes,
            )
        else:
            raise ValueError("unsupported candidate NPY format")
        if any(type(size) is not int or size < 0 for size in shape):
            raise ValueError("candidate NPY dimensions must be nonnegative integers")
        if expected_shape is not None and tuple(shape) != expected_shape:
            raise ValueError("denoised matrix shape differs from the training input")
        if (
            dtype.hasobject or dtype.fields or dtype.kind not in allowed_kinds
            or (max_scalar_bytes is not None and dtype.itemsize > max_scalar_bytes)
        ):
            raise ValueError("candidate matrix must use an allowed non-object numeric dtype")
        expected_bytes = source.tell() + math.prod(shape) * dtype.itemsize
        if os.fstat(source.fileno()).st_size != expected_bytes:
            raise ValueError("denoised matrix has truncated or trailing bytes")
        source.seek(0)
        with open(destination, "xb") as target:
            # Size was checked above; backend phase closure makes it immutable.
            remaining = expected_bytes
            while remaining:
                chunk = source.read(min(1024 * 1024, remaining))
                if not chunk:
                    raise ValueError("denoised matrix changed while copying")
                target.write(chunk)
                remaining -= len(chunk)
            if source.read(1):
                raise ValueError("denoised matrix grew while copying")


def load_post_call_train(directory, destination, *, max_file_bytes, max_memory_bytes):
    """Restore numeric post-call state, including its reduction-relevant layout.

    The auxiliary array is candidate-controlled state, not a claimed score. A
    fresh trusted process computes its sum. Bounds derive from the configured
    file and memory resources; the original task imposes no post-call X shape.
    """
    import json
    import numpy as np

    copy_candidate_matrix(
        directory, destination, None, name="post_train.npy",
        max_bytes=max_file_bytes, allowed_kinds="buifc", max_scalar_bytes=None,
    )
    with open_candidate_result(directory, "post_train_layout.json", max_bytes=10000) as stream:
        payload = stream.read(10001)
    if len(payload) > 10000:
        raise ValueError("post-call input layout exceeds its byte limit")
    layout = json.loads(payload)
    if not isinstance(layout, dict):
        raise ValueError("post-call input layout must be an object")
    values = np.load(destination, allow_pickle=False)
    strides = layout.get("strides")
    address_limit = np.iinfo(np.intp).max
    if (
        not isinstance(strides, list) or len(strides) != values.ndim
        or any(type(stride) is not int or not -address_limit <= stride <= address_limit for stride in strides)
    ):
        raise ValueError("invalid post-call input strides")
    alignment = max(1, values.dtype.alignment)
    alignment_mod = layout.get("alignment_mod")
    if type(alignment_mod) is not int or not 0 <= alignment_mod < alignment:
        raise ValueError("invalid post-call input alignment")
    if values.size == 0:
        return values
    # Honest C/F-contiguous exports already have the right reduction layout.
    # Dimensions of length one do not contribute to iteration addresses.
    if (
        all(size <= 1 or stride == loaded for size, stride, loaded in zip(values.shape, strides, values.strides))
        and values.ctypes.data % alignment == alignment_mod
    ):
        return values
    lower = sum(min(0, (size - 1) * stride) for size, stride in zip(values.shape, strides))
    upper = sum(max(0, (size - 1) * stride) for size, stride in zip(values.shape, strides))
    span = upper - lower + values.dtype.itemsize
    allocation = span + alignment - 1
    if allocation > max_memory_bytes or allocation > address_limit:
        raise ValueError("post-call input layout exceeds the configured memory bound")
    backing = np.zeros(allocation, dtype=np.uint8)
    offset = -lower
    offset += (alignment_mod - (backing.ctypes.data + offset) % alignment) % alignment
    restored = np.ndarray(values.shape, dtype=values.dtype, buffer=backing,
                          offset=offset, strides=tuple(strides))
    restored[...] = values
    # Overlapping/unaligned layouts are legal only when the claimed logical
    # values describe a consistent shared byte buffer. Compare bounded chunks
    # byte-for-byte, retaining signed zero, NaN payloads, and complex components.
    chunks = np.nditer([restored, values], flags=["external_loop", "buffered", "zerosize_ok"],
                      op_flags=[["readonly"], ["readonly"]], order="C", buffersize=8192)
    for reconstructed, claimed in chunks:
        if reconstructed.tobytes() != claimed.tobytes():
            raise ValueError("post-call input values contradict their overlapping layout")
    return restored


def _preparation_program() -> str:
    # Reuse the exact upstream preprocessing statements through X_test creation.
    prefix, separator, _ = RUN_DENOISING_EVAL_FUNC.partition(
        "    Y_denoised = magic_denoise_fn(X_train, random_state=seed)"
    )
    if not separator:
        raise RuntimeError("upstream denoising preparation contract changed")
    prefix = prefix.replace(
        "def run_denoising_eval(magic_denoise_fn, seed=42):",
        "def _prepare(seed=42):",
        1,
    )
    prefix = prefix.replace('    adata = load_pancreas(', '    _tt_stage("load")\n    adata = load_pancreas(', 1)
    prefix = prefix.replace('    adata = split_data(', '    _tt_stage("split")\n    adata = split_data(', 1)
    prefix = prefix.replace('    X_train = ', '    _tt_stage("dense")\n    X_train = ', 1)
    return _preparation_progress_program() + DENOISING_IMPORTS + "\n" + prefix + '''    _tt_stage("save")
    np.save("train.npy", X_train, allow_pickle=False)
    np.save("test.npy", X_test, allow_pickle=False)
    _tt_stage("complete")

_prepare(seed=42)
'''


def _preparation_progress_program() -> str:
    return '''import json as _tt_json
import os as _tt_os
import time as _tt_time
_tt_started = _tt_time.monotonic()
_tt_stage_started = _tt_started
_tt_current_stage = None
_tt_completed = {}
def _tt_stage(name):
    global _tt_current_stage, _tt_stage_started
    now = _tt_time.monotonic()
    if _tt_current_stage is not None:
        _tt_completed[_tt_current_stage] = now - _tt_stage_started
    _tt_current_stage, _tt_stage_started = name, now
    with open("preparation_progress.json.tmp", "w", encoding="utf-8") as output:
        _tt_json.dump({"stage": name, "completed_seconds": _tt_completed,
                       "elapsed_seconds": now - _tt_started}, output)
    _tt_os.replace("preparation_progress.json.tmp", "preparation_progress.json")
_tt_stage("imports")
'''


def _cached_preparation_program(prepared) -> str:
    # No scientific imports, RNG, array copies, or shared writable cache mount.
    return _preparation_progress_program() + f'''
import ast
import struct
_tt_stage("cached_inputs")
_headers = []
_expected_headers = {prepared.headers!r}
for _name, _identity in {prepared.files!r}.items():
    _path = _tt_os.path.join({str(prepared.directory)!r}, _name)
    _stat = _tt_os.stat(_path, follow_symlinks=False)
    if [_stat.st_dev, _stat.st_ino, _stat.st_size, _stat.st_mtime_ns, _stat.st_ctime_ns] != _identity:
        raise RuntimeError("Trusted prepared input identity changed")
    with open(_path, "rb") as _stream:
        if _stream.read(6) != b"\\x93NUMPY":
            raise RuntimeError("Invalid trusted prepared NPY magic")
        _version = tuple(_stream.read(2))
        _format = {{(1, 0): "<H", (2, 0): "<I"}}[_version]
        _length = struct.unpack(_format, _stream.read(struct.calcsize(_format)))[0]
        if _length > 10000:
            raise RuntimeError("Invalid trusted prepared NPY header length")
        _header = ast.literal_eval(_stream.read(_length).decode("latin1"))
        _shape = _header["shape"]
        _expected = _expected_headers[_name]
        if any(_header.get(_key) != _expected[_key] for _key in ("shape", "descr", "fortran_order")):
            raise RuntimeError("Invalid trusted prepared NPY shape/dtype")
        if _stream.tell() + _shape[0] * _shape[1] * _expected["itemsize"] != _stat.st_size:
            raise RuntimeError("Truncated trusted prepared NPY")
        _headers.append(_shape)
if len(_headers) != 2 or _headers[0] != _headers[1]:
    raise RuntimeError("Trusted train/test shapes differ")
_tt_stage("complete")
'''


def _scoring_program(preparation_directory: str, candidate_directory: str, *,
                     auxiliary_max_bytes: int, auxiliary_memory_bytes: int) -> str:
    # Bubblewrap deliberately exposes no cgroup filesystem. In shared-allocation
    # mode, the trusted supervisor injects the effective memory.max after reading
    # containment, overriding user environment values. Resolve it outside the
    # candidate-format error handler: an absent limit is an infrastructure error.
    memory_expression = repr(auxiliary_memory_bytes)
    shared_memory_setup = ""
    if auxiliary_memory_bytes == 0:
        memory_expression = "_shared_memory_max_bytes"
        shared_memory_setup = '''_shared_memory_max_bytes = int(os.environ["OPENEVOLVE_CGROUP_MEMORY_MAX_BYTES"])
if _shared_memory_max_bytes <= 0:
    raise RuntimeError("Trusted supervisor did not provide a finite positive memory limit")
'''
    return f'''{DENOISING_IMPORTS}
import json
import os
import stat
from contextlib import contextmanager

{inspect.getsource(open_candidate_result)}

{inspect.getsource(copy_candidate_matrix)}

{inspect.getsource(load_post_call_train)}

{EVALUATE_MSE_FUNC}

{EVALUATE_POISSON_FUNC}

{shared_memory_setup}
_original_shape = np.load({str(Path(preparation_directory) / 'train.npy')!r}, allow_pickle=False, mmap_mode="r").shape
X_test = np.load({str(Path(preparation_directory) / 'test.npy')!r}, allow_pickle=False)
_invalid_reason = None
try:
    copy_candidate_matrix({candidate_directory!r}, "verified_denoised.npy", _original_shape)
    Y_denoised = np.load("verified_denoised.npy", allow_pickle=False)
    X_train = load_post_call_train({candidate_directory!r}, "verified_post_train.npy",
                                  max_file_bytes={auxiliary_max_bytes!r}, max_memory_bytes={memory_expression})
except (ValueError, OSError, EOFError, TypeError, OverflowError, RecursionError) as _exc:
    _invalid_reason = str(_exc)[:1000]
    Y_denoised = None

if Y_denoised is None:
    mse, poisson = np.inf, np.inf
elif not np.isfinite(Y_denoised).all() or np.any(Y_denoised < 0) or Y_denoised.max() > X_train.sum():
    mse, poisson = np.inf, np.inf
else:
    try:
        mse = evaluate_mse(X_test, Y_denoised)
        poisson = evaluate_poisson(X_train, X_test, Y_denoised)
    except (ValueError, TypeError, FloatingPointError) as _exc:
        _invalid_reason = str(_exc)[:1000]
        mse, poisson = np.inf, np.inf
os.mkdir("denoising_pancreas_search_data")
with open("denoising_pancreas_search_data/search_info.json", "x") as _output:
    json.dump({{
        "problem_type": "denoising_pancreas",
        "best_perfect_solution": None,
        "current_solution": {{"data": [float(mse), float(poisson)], "data_file": None}},
        "trusted_scoring": "independent_pancreas_metrics_v2_post_call_input",
        "invalid_matrix_reason": _invalid_reason,
    }}, _output)
'''


class IsolatedDenoisingEvaluationController(UniversalEvaluationController):
    """Use the ordinary evaluator's validation, reward, and evidence contracts."""

    @staticmethod
    def _trusted_failure(result, programs, *, reason="denoising_trusted_phase_failed", progress=None,
                         progress_directory=None):
        telemetry = result.resource_telemetry or {}
        diagnostics = execution_failure_diagnostics(result, trusted_programs=programs)
        if progress is not None:
            diagnostics["preparation_progress"] = progress
        if progress_directory is not None:
            diagnostics["preparation_progress_path"] = str(Path(progress_directory) / "preparation_progress.json")
        return ResourceContainmentFatal(
            reason,
            "Trusted Pancreas preparation or scoring failed "
            f"(phase={telemetry.get('failed_phase')}, "
            f"status={telemetry.get('terminal_status', telemetry.get('resource_status'))}, "
            f"exit_code={result.exit_code}, timeout={result.timeout_occurred}, "
            f"runtime_seconds={getattr(result, 'runtime_seconds', None)}): " + str(getattr(result, "stderr", ""))[-2000:],
            diagnostics=diagnostics,
        )

    @staticmethod
    def _read_preparation_progress(directory):
        try:
            with (Path(directory) / "preparation_progress.json").open("rb") as stream:
                payload = stream.read(16385)
            return json.loads(payload) if len(payload) <= 16384 else {"error": "oversized progress record"}
        except (OSError, ValueError):
            return {}

    def _prepare_inputs(self, settings, environment, cache_path, program):
        try:
            return self._prepare_cached_inputs(settings, environment, cache_path, program)
        except OSError as exc:
            raise trusted_io_failure(exc, operation="acquire_prepared_inputs") from exc

    def _execution_scope(self):
        return getattr(self.execution_backend, "execution_scope", None) or current_execution_cancellation_scope()

    def _prepare_cached_inputs(self, settings, environment, cache_path, program):
        key = preparation_identity(settings, cache_path, program)
        scope = self._execution_scope()
        trusted_readonly = list(settings.get("readonly_paths", []))
        if str(cache_path) not in trusted_readonly:
            trusted_readonly.append(str(cache_path))

        def build(owner):
            directory = Path(owner.name)
            source = directory / "prepare.py"
            source.write_text(program, encoding="utf-8")
            try:
                result = self.execution_backend.run_pipeline([
                    {"name": "prepare", "program_path": str(source),
                     "working_directory": str(directory), "readonly_paths": trusted_readonly,
                     "env_vars": {**environment, "OPENPROBLEMS_CACHE_DIR": str(cache_path)}},
                ], timeout_seconds=self.config["time_limit"])
            except ResourceContainmentFatal as exc:
                exc.diagnostics["trusted_programs"] = {"prepare": program[:65536]}
                exc.diagnostics["preparation_progress_path"] = str(directory / "preparation_progress.json")
                raise
            if not result.success or result.timeout_occurred or result.exit_code != 0:
                raise self._trusted_failure(result, {"prepare": program}, progress_directory=directory)
            progress = self._read_preparation_progress(directory)
            try:
                if preparation_identity(settings, cache_path, program) != key:
                    raise ValueError("Pancreas source/runtime identity changed during preparation")
                return publish_inputs(
                    owner, key, result, progress,
                    max_file_bytes=settings.get("file_size_limit_mb", 1024) * 1024 * 1024,
                )
            except (OSError, ValueError, ResourceContainmentFatal) as exc:
                fatal = self._trusted_failure(
                    result, {"prepare": program}, reason="denoising_preparation_unverified", progress=progress,
                )
                fatal.diagnostics["preparation_validation_error"] = str(exc)[:2000]
                raise fatal from exc

        return get_prepared_inputs(
            key, build, scope=scope,
            wait_seconds=(settings.get("scheduling_timeout_seconds", 3600) + self.config["time_limit"]
                          + settings.get("startup_timeout_seconds", 120)
                          + 2 * settings.get("cleanup_timeout_seconds", 60)),
        )

    def _run_program(self, program_path: str, temp_dir: str):
        self._active_prepared_inputs = None
        try:
            return self._run_trusted_program(program_path, temp_dir)
        except BaseException as exc:
            prepared = self._active_prepared_inputs
            if prepared is not None:
                prepared.owner.preserve_for_failure(exc)
            cached = getattr(self._execution_scope(), "_pancreas_preparation_cache", None)
            if cached is not None:
                cached.preserve_for_failure(exc)
            # All parent-side filesystem work is trusted orchestration. The
            # candidate runs in a separate phase and reports an ExecutionResult.
            # Never let UniversalEvaluationController penalize these host errors.
            if isinstance(exc, OSError):
                raise trusted_io_failure(exc, operation="trusted_pipeline_files") from exc
            raise
        finally:
            self._active_prepared_inputs = None

    def _run_trusted_program(self, program_path: str, temp_dir: str):
        self._trusted_full_data: dict[str, Any] = {}
        settings = copy.deepcopy(self.config["execution_backend"]["slurm_bwrap"])
        environment = {
            key: os.path.expandvars(str(value))
            for key, value in (settings.get("env_vars") or {}).items()
        }
        cache = environment.get("OPENPROBLEMS_CACHE_DIR") or os.environ.get("OPENPROBLEMS_CACHE_DIR")
        if not cache or "$" in cache:
            raise ResourceContainmentFatal(
                "denoising_cache_unconfigured", "Isolated Pancreas requires OPENPROBLEMS_CACHE_DIR",
            )
        cache_path = Path(cache).resolve()
        for runtime_root in settings.get("runtime_roots", []):
            root = Path(os.path.expandvars(str(runtime_root))).resolve()
            if root == cache_path or root in cache_path.parents:
                raise ResourceContainmentFatal(
                    "denoising_targets_exposed",
                    f"runtime_roots entry {root} would expose Pancreas held-out data to the candidate",
                )

        full_prepare_program = _preparation_program()
        prepared, cold_seconds = None, 0.0
        if self._execution_scope() is not None:
            prepared, cold_seconds = self._prepare_inputs(settings, environment, cache_path, full_prepare_program)
            self._active_prepared_inputs = prepared
        remaining = self.config["time_limit"] - cold_seconds
        if remaining <= 0:
            from openevolve.modular_utils.execution_result import ExecutionResult
            exhausted = ExecutionResult(
                success=False, exit_code=-9, timeout_occurred=True, runtime_seconds=cold_seconds,
                stdout="", stderr="Trusted preparation consumed the entire execution budget",
                resource_telemetry={**prepared.telemetry, "failed_phase": "prepare",
                                    "resource_status": "timeout", "terminal_status": "timeout"},
            )
            raise self._trusted_failure(exhausted, {"prepare": full_prepare_program}, progress=prepared.timings)

        with TrustedTemporaryDirectory(prefix="openevolve_denoising_trusted_") as staging:
            prepare = Path(staging) / "prepare"
            score = Path(staging) / "score"
            prepare.mkdir()
            score.mkdir()
            prepare_program = prepare / "prepare.py"
            score_program = score / "score.py"
            prepared_directory = prepared.directory if prepared is not None else prepare
            prepare_source = _cached_preparation_program(prepared) if prepared is not None else full_prepare_program
            score_source = _scoring_program(
                str(prepared_directory), str(Path(temp_dir).absolute()),
                auxiliary_max_bytes=settings.get("file_size_limit_mb", 1024) * 1024 * 1024,
                auxiliary_memory_bytes=settings["memory_mb"] * 1024 * 1024,
            )
            prepare_program.write_text(prepare_source, encoding="utf-8")
            score_program.write_text(score_source, encoding="utf-8")
            candidate_environment = dict(environment)
            candidate_environment["OPENPROBLEMS_CACHE_DIR"] = str(Path(temp_dir).absolute() / ".openproblems_cache")
            candidate_environment["DENOISING_TRAIN_PATH"] = str(prepared_directory / "train.npy")
            prepared_paths = [str(prepared_directory / name) for name in ("train.npy", "test.npy")]
            prepare_readonly = prepared_paths if prepared is not None else list(settings.get("readonly_paths", []))
            if prepared is None and str(cache_path) not in prepare_readonly:
                prepare_readonly.append(str(cache_path))
            phases = [
                {
                    "name": "prepare", "program_path": str(prepare_program),
                    "working_directory": str(prepare), "readonly_paths": prepare_readonly,
                    "env_vars": {**environment, "OPENPROBLEMS_CACHE_DIR": str(cache_path)},
                },
                {
                    "name": "candidate", "program_path": str(Path(program_path).absolute()),
                    "working_directory": str(Path(temp_dir).absolute()),
                    "readonly_paths": [str(prepared_directory / "train.npy")],
                    "env_vars": candidate_environment,
                },
                {
                    "name": "score", "program_path": str(score_program),
                    "working_directory": str(score),
                    "readonly_paths": [*prepared_paths, str(Path(temp_dir).absolute())],
                    "env_vars": environment,
                },
            ]
            try:
                result = self.execution_backend.run_pipeline(phases, timeout_seconds=remaining)
            except ResourceContainmentFatal as exc:
                exc.diagnostics["trusted_programs"] = {
                    "prepare": prepare_source[:65536], "score": score_source[:65536],
                }
                exc.diagnostics["preparation_progress_path"] = str(prepare / "preparation_progress.json")
                if cold_seconds:
                    exc.diagnostics["cold_preparation"] = prepared.telemetry
                    exc.diagnostics["cold_preparation_seconds"] = cold_seconds
                raise
            # Keep cold-start execution inside the original total budget and
            # preserve both steps' telemetry for accounting and diagnosis.
            result.runtime_seconds = getattr(result, "runtime_seconds", 0.0) + cold_seconds
            telemetry = result.resource_telemetry = dict(result.resource_telemetry or {})
            telemetry["preparation_cache_enabled"] = prepared is not None
            if prepared is not None:
                telemetry["preparation_cache_key"] = prepared.key
                telemetry["preparation_cache_hit"] = cold_seconds == 0
            if cold_seconds:
                telemetry["cold_preparation"] = prepared.telemetry
                telemetry["cold_preparation_seconds"] = cold_seconds
                telemetry["cold_preparation_progress"] = prepared.timings
            if result.success and not result.timeout_occurred and result.exit_code == 0:
                self._trusted_full_data = extract_solution_data_universal(
                    str(score), problem_type="denoising_pancreas",
                    max_bytes=settings.get("max_result_bytes", DEFAULT_MAX_RESULT_BYTES),
                )
                if not self._trusted_full_data:
                    raise self._trusted_failure(
                        result, {"prepare": prepare_source, "score": score_source},
                        reason="denoising_trusted_result_missing",
                    )
            elif (
                (result.resource_telemetry or {}).get("failed_phase") in {"prepare", "score"}
                and not self._is_closed_scoring_resource_failure(result)
            ):
                raise self._trusted_failure(
                    result, {"prepare": prepare_source, "score": score_source},
                    progress_directory=prepare,
                )
            return result

    def _extract_solution_data(self, temp_dir: str) -> dict[str, Any]:
        return self._trusted_full_data
