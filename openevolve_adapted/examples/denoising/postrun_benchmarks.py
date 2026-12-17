from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import importlib.util
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Iterable

from openevolve_adapted.examples.denoising.evaluators.verify import (
    BASELINES,
    POISSON_HARD_CONSTRAINT,
)


DatasetRunner = Callable[[Path, str], tuple[float, float]]
SPLIT_SEED = 42
SPLIT_PROTOCOL = "openproblems_denoising_split_data"
SUBPROCESS_TAIL_CHARS = 4000
OPENPROBLEMS_BENCHMARK_SCHEMA_VERSION = "denoising_openproblems_benchmark_v1"
OPENPROBLEMS_BENCHMARK_MANIFESTS = {
    "pbmc": {
        "canonical_name": "tenx_1k_pbmc",
        "dataset_name_aliases": {"1k_pbmcs", "tenx_1k_pbmc"},
    },
    "tabula": {
        "canonical_name": "tabula_muris_senis_lung",
        "dataset_name_aliases": {"tabula_muris_senis_lung"},
    },
}


def _load_program_module(program_path: Path):
    spec = importlib.util.spec_from_file_location("denoising_candidate", program_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load program module from {program_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _default_runner(program_path: Path, dataset_name: str) -> tuple[float, float]:
    module = _load_program_module(program_path)
    if dataset_name != "pancreas":
        raise LookupError(f"Dataset loader for {dataset_name} is not frozen yet")
    return module.run_denoising_eval(module.magic_denoise, dataset_name=dataset_name, seed=SPLIT_SEED)


class _FrozenResourceError(Exception):
    def __init__(self, row: dict[str, Any]):
        super().__init__(row.get("error") or row.get("reason") or "frozen resource error")
        self.row = row


def _read_h5ad(path: Path):
    import anndata

    return anndata.read_h5ad(path)


def _split_data(adata: Any, seed: int):
    from openproblems.tasks.denoising.datasets.utils import split_data

    return split_data(adata, seed=seed)


def _to_array(value: Any):
    import scprep

    return scprep.utils.toarray(value)


def _normalize_identity(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def _resource_error_row(dataset_name: str, reason: str, error: str, **fields: Any) -> dict[str, Any]:
    row = {
        "dataset": dataset_name,
        "status": "error",
        "reason": reason,
        "error": error,
    }
    row.update(fields)
    return row


def _missing_frozen_resource_row(dataset_name: str, resource_path: Path | str) -> dict[str, Any]:
    return _resource_error_row(
        dataset_name,
        "missing_frozen_resource",
        f"Frozen resource not found for {dataset_name}",
        expected_resource_path=str(resource_path),
    )


def _load_manifest(dataset_name: str, manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.exists():
        raise _FrozenResourceError(
            _resource_error_row(
                dataset_name,
                "missing_resource_manifest",
                f"Frozen resource manifest not found for {dataset_name}",
                expected_manifest_path=str(manifest_path),
            )
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise _FrozenResourceError(
            _resource_error_row(
                dataset_name,
                "missing_resource_manifest",
                f"Could not read frozen resource manifest: {exc}",
                expected_manifest_path=str(manifest_path),
            )
        ) from exc
    return manifest


def _validate_openproblems_benchmark_manifest(dataset_name: str, manifest: dict[str, Any], manifest_path: Path) -> str:
    expected = OPENPROBLEMS_BENCHMARK_MANIFESTS[dataset_name]["canonical_name"]
    actual_dataset_key = manifest.get("dataset_key")
    actual_canonical = manifest.get("canonical_name")
    if actual_dataset_key != dataset_name or actual_canonical != expected:
        raise _FrozenResourceError(
            _resource_error_row(
                dataset_name,
                "canonical_name_mismatch",
                "Frozen resource manifest does not match the requested dataset",
                manifest_path=str(manifest_path),
                expected_canonical_name=expected,
                actual_value=actual_canonical if actual_dataset_key == dataset_name else actual_dataset_key,
                identity_source="manifest",
            )
        )
    actual_seed = manifest.get("split_seed")
    actual_protocol = manifest.get("split_protocol")
    if actual_seed != SPLIT_SEED or actual_protocol != SPLIT_PROTOCOL:
        raise _FrozenResourceError(
            _resource_error_row(
                dataset_name,
                "split_protocol_mismatch",
                "Frozen resource split metadata does not match the benchmark contract",
                manifest_path=str(manifest_path),
                expected_split_seed=SPLIT_SEED,
                actual_split_seed=actual_seed,
                expected_split_protocol=SPLIT_PROTOCOL,
                actual_split_protocol=actual_protocol,
            )
        )
    return expected


def _ann_data_identity_status(
    dataset_name: str,
    adata: Any,
    canonical_name: str | None,
    manifest_path: Path | None,
) -> str:
    if dataset_name not in OPENPROBLEMS_BENCHMARK_MANIFESTS:
        return "not_applicable"

    uns = getattr(adata, "uns", {}) or {}
    expected = canonical_name or OPENPROBLEMS_BENCHMARK_MANIFESTS[dataset_name]["canonical_name"]
    dataset_id = uns.get("dataset_id")
    if dataset_id:
        actual = str(dataset_id).split("/")[-1]
        if _normalize_identity(actual) != _normalize_identity(expected):
            raise _FrozenResourceError(
                _resource_error_row(
                    dataset_name,
                    "canonical_name_mismatch",
                    "AnnData dataset_id does not match the frozen resource manifest",
                    manifest_path=str(manifest_path) if manifest_path else None,
                    expected_canonical_name=expected,
                    actual_value=dataset_id,
                    identity_source="adata.uns.dataset_id",
                )
            )
        return "dataset_id_matched"

    dataset_name_value = uns.get("dataset_name")
    if dataset_name_value:
        aliases = OPENPROBLEMS_BENCHMARK_MANIFESTS[dataset_name]["dataset_name_aliases"]
        if _normalize_identity(dataset_name_value) in aliases:
            return "dataset_name_alias_matched"
        return "dataset_name_unverified"
    return "no_identity_field"


def _extract_split_arrays(
    dataset_name: str,
    adata: Any,
    resource_path: Path,
    split_seed: int,
) -> tuple[Any, Any, str]:
    obsm = getattr(adata, "obsm", {}) or {}
    if "train" in obsm and "test" in obsm:
        return _to_array(obsm["train"]), _to_array(obsm["test"]), "precomputed_obsm"

    if getattr(adata, "X", None) is not None:
        adata = _split_data(adata, seed=split_seed)
        return _to_array(adata.obsm["train"]), _to_array(adata.obsm["test"]), "X"

    layers = getattr(adata, "layers", {}) or {}
    if "counts" in layers:
        adata.X = layers["counts"].copy()
        adata = _split_data(adata, seed=split_seed)
        return _to_array(adata.obsm["train"]), _to_array(adata.obsm["test"]), "counts_to_X"

    raise _FrozenResourceError(
        _resource_error_row(
            dataset_name,
            "missing_data_layer",
            "adata.X is None and layers['counts'] is missing",
            resource_path=str(resource_path),
        )
    )


def _load_frozen_resource(dataset_name: str, data_root: Path) -> tuple[Any, Any, dict[str, Any]]:
    resource_path = data_root / dataset_name / "adata.h5ad"
    manifest_path = data_root / dataset_name / "manifest.json"

    manifest: dict[str, Any] | None = None
    canonical_name: str | None = None
    split_seed = SPLIT_SEED
    split_protocol = SPLIT_PROTOCOL
    if dataset_name in OPENPROBLEMS_BENCHMARK_MANIFESTS:
        manifest = _load_manifest(dataset_name, manifest_path)
        canonical_name = _validate_openproblems_benchmark_manifest(dataset_name, manifest, manifest_path)
        split_seed = int(manifest["split_seed"])
        split_protocol = str(manifest["split_protocol"])

    adata = _read_h5ad(resource_path)
    identity_status = _ann_data_identity_status(dataset_name, adata, canonical_name, manifest_path if manifest else None)
    x_train, x_test, split_input_layer = _extract_split_arrays(dataset_name, adata, resource_path, split_seed)
    metadata = {
        "resource_kind": "frozen_h5ad",
        "resource_path": str(resource_path),
        "manifest_path": str(manifest_path) if manifest is not None else None,
        "canonical_name": canonical_name,
        "split_seed": split_seed,
        "split_protocol": split_protocol,
        "split_input_layer": split_input_layer,
        "ann_data_identity_status": identity_status,
    }
    if manifest is not None and isinstance(manifest.get("preparation"), dict):
        metadata["preparation"] = manifest["preparation"]
    return x_train, x_test, metadata


def _validate_openproblems_reference_metrics(
    dataset_name: str,
    manifest: dict[str, Any],
    manifest_path: Path,
) -> dict[str, float]:
    references = manifest.get("openproblems_reference_metrics")
    if not isinstance(references, dict):
        raise _FrozenResourceError(
            _resource_error_row(
                dataset_name,
                "missing_openproblems_reference_metrics",
                "Frozen OpenProblems benchmark manifest is missing openproblems_reference_metrics",
                manifest_path=str(manifest_path),
            )
        )
    no_denoise = references.get("no_denoise")
    perfect = references.get("perfect")
    if not isinstance(no_denoise, dict) or not isinstance(perfect, dict):
        raise _FrozenResourceError(
            _resource_error_row(
                dataset_name,
                "missing_openproblems_reference_metrics",
                "Frozen OpenProblems benchmark manifest must contain no_denoise and perfect reference metrics",
                manifest_path=str(manifest_path),
            )
        )
    try:
        parsed = {
            "no_denoise_mse": float(no_denoise["mse"]),
            "no_denoise_poisson": float(no_denoise["poisson"]),
            "perfect_mse": float(perfect["mse"]),
            "perfect_poisson": float(perfect["poisson"]),
        }
    except Exception as exc:
        raise _FrozenResourceError(
            _resource_error_row(
                dataset_name,
                "missing_openproblems_reference_metrics",
                f"Frozen OpenProblems benchmark reference metrics are incomplete: {exc}",
                manifest_path=str(manifest_path),
            )
        ) from exc
    if not all(math.isfinite(value) for value in parsed.values()):
        raise _FrozenResourceError(
            _resource_error_row(
                dataset_name,
                "invalid_openproblems_reference_metrics",
                "Frozen OpenProblems benchmark reference metrics must be finite",
                manifest_path=str(manifest_path),
            )
        )
    if parsed["no_denoise_mse"] <= parsed["perfect_mse"] or (
        parsed["no_denoise_poisson"] <= parsed["perfect_poisson"]
    ):
        raise _FrozenResourceError(
            _resource_error_row(
                dataset_name,
                "invalid_openproblems_reference_metrics",
                "Frozen OpenProblems benchmark reference metrics must define positive normalization ranges",
                manifest_path=str(manifest_path),
            )
        )
    return parsed


def _require_precomputed_split_arrays(
    dataset_name: str,
    adata: Any,
    resource_path: Path,
) -> tuple[Any, Any]:
    obsm = getattr(adata, "obsm", {}) or {}
    if "train" not in obsm or "test" not in obsm:
        raise _FrozenResourceError(
            _resource_error_row(
                dataset_name,
                "missing_precomputed_split",
                "Frozen PBMC/Tabula resources must contain precomputed obsm['train'] and obsm['test']",
                resource_path=str(resource_path),
            )
        )
    return _to_array(obsm["train"]), _to_array(obsm["test"])


def _load_openproblems_benchmark_resource(
    dataset_name: str,
    data_root: Path,
) -> tuple[Any, Any, Any, dict[str, Any], dict[str, float]]:
    resource_path = data_root / dataset_name / "adata.h5ad"
    manifest_path = data_root / dataset_name / "manifest.json"
    manifest = _load_manifest(dataset_name, manifest_path)
    canonical_name = _validate_openproblems_benchmark_manifest(dataset_name, manifest, manifest_path)
    references = _validate_openproblems_reference_metrics(dataset_name, manifest, manifest_path)
    adata = _read_h5ad(resource_path)
    identity_status = _ann_data_identity_status(dataset_name, adata, canonical_name, manifest_path)
    x_train, x_test = _require_precomputed_split_arrays(dataset_name, adata, resource_path)
    metadata = {
        "resource_kind": "frozen_h5ad",
        "resource_path": str(resource_path),
        "manifest_path": str(manifest_path),
        "canonical_name": canonical_name,
        "split_seed": int(manifest["split_seed"]),
        "split_protocol": str(manifest["split_protocol"]),
        "split_input_layer": "precomputed_obsm",
        "ann_data_identity_status": identity_status,
        "openproblems_reference_metrics": manifest["openproblems_reference_metrics"],
    }
    if isinstance(manifest.get("preparation"), dict):
        metadata["preparation"] = manifest["preparation"]
    return adata, x_train, x_test, metadata, references


def _online_pancreas_metadata() -> dict[str, Any]:
    return {
        "resource_kind": "online_openproblems_pancreas",
        "resource_path": None,
        "manifest_path": None,
        "canonical_name": "pancreas",
        "split_seed": SPLIT_SEED,
        "split_protocol": SPLIT_PROTOCOL,
        "split_input_layer": "online_openproblems_pancreas",
        "ann_data_identity_status": "not_applicable",
    }


def _require_callable(module: Any, name: str):
    value = getattr(module, name, None)
    if not callable(value):
        raise AttributeError(f"Candidate module is missing callable {name}")
    return value


def _copy_adata(adata: Any) -> Any:
    if hasattr(adata, "copy"):
        return adata.copy()
    return copy.deepcopy(adata)


def _call_magic_denoise_for_openproblems_benchmark(magic_denoise: Callable[..., Any], x_train: Any) -> Any:
    try:
        signature = inspect.signature(magic_denoise)
        supports_verbose = "verbose" in signature.parameters or any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in signature.parameters.values()
        )
    except (TypeError, ValueError):
        supports_verbose = False
    if supports_verbose:
        return magic_denoise(x_train, verbose=False)
    return magic_denoise(x_train)


def _compute_openproblems_metrics(dataset_name: str, adata: Any) -> tuple[float, float]:
    try:
        from openproblems.tasks.denoising.metrics.mse import mse as mse_metric
        from openproblems.tasks.denoising.metrics.poisson import poisson as poisson_metric
    except Exception as exc:
        raise _FrozenResourceError(
            _resource_error_row(
                dataset_name,
                "openproblems_metric_unavailable",
                f"Could not import OpenProblems denoising metrics: {exc}",
            )
        ) from exc
    try:
        return float(mse_metric(adata)), float(poisson_metric(adata))
    except Exception as exc:
        raise _FrozenResourceError(
            _resource_error_row(
                dataset_name,
                "openproblems_metric_failed",
                f"OpenProblems denoising metric failed: {exc}",
            )
        ) from exc


def _evaluate_openproblems_benchmark_resource(
    program_path: Path,
    dataset_name: str,
    data_root: Path,
) -> tuple[float, float, dict[str, Any], dict[str, float]]:
    module = _load_program_module(program_path)
    magic_denoise = _require_callable(module, "magic_denoise")
    adata, x_train, _x_test, metadata, references = _load_openproblems_benchmark_resource(dataset_name, data_root)

    denoised = _call_magic_denoise_for_openproblems_benchmark(magic_denoise, x_train)
    adata_eval = _copy_adata(adata)
    adata_eval.obsm["denoised"] = denoised
    mse, poisson = _compute_openproblems_metrics(dataset_name, adata_eval)
    return mse, poisson, metadata, references


def _evaluate_frozen_resource(program_path: Path, dataset_name: str, data_root: Path) -> tuple[float, float, dict[str, Any]]:
    import numpy as np

    module = _load_program_module(program_path)
    magic_denoise = _require_callable(module, "magic_denoise")
    evaluate_mse = _require_callable(module, "evaluate_mse")
    evaluate_poisson = _require_callable(module, "evaluate_poisson")
    x_train, x_test, metadata = _load_frozen_resource(dataset_name, data_root)

    denoised = magic_denoise(x_train, random_state=SPLIT_SEED)
    denoised_array = np.asarray(denoised)
    if not np.isfinite(denoised_array).all():
        return float("inf"), float("inf"), metadata
    if np.any(denoised_array < 0):
        return float("inf"), float("inf"), metadata
    if denoised_array.max() > x_train.sum():
        return float("inf"), float("inf"), metadata

    mse = evaluate_mse(x_test, denoised_array)
    poisson = evaluate_poisson(x_train, x_test, denoised_array)
    return float(mse), float(poisson), metadata


def _run_default_dataset_with_metadata(
    program_path: Path,
    dataset_name: str,
    data_root: Path | None,
) -> tuple[float, float, dict[str, Any] | None]:
    if data_root is not None and (data_root / dataset_name / "adata.h5ad").exists():
        return _evaluate_frozen_resource(program_path, dataset_name, data_root)
    mse, poisson = _default_runner(program_path, dataset_name)
    metadata = _online_pancreas_metadata() if dataset_name == "pancreas" else None
    return mse, poisson, metadata


def _clamp_unit(value: float) -> float:
    return max(0.0, min(1.0, value))


def _metric_repr(value: float) -> str:
    return str(float(value))


def build_denoising_metric_result(dataset_name: str, mse: float, poisson: float) -> dict[str, Any]:
    """Build a post-run benchmark row from raw denoising metrics.

    This helper intentionally remains the legacy pancreas diagnostic path.
    PBMC/Tabula benchmark rows use build_openproblems_benchmark_metric_result().
    """
    if dataset_name in OPENPROBLEMS_BENCHMARK_MANIFESTS:
        raise ValueError("PBMC/Tabula benchmark scores require frozen OpenProblems reference metrics")
    mse = float(mse)
    poisson = float(poisson)
    if not math.isfinite(mse) or not math.isfinite(poisson):
        return {
            "dataset": dataset_name,
            "status": "error",
            "reason": "nonfinite_metrics",
            "mse": None,
            "poisson": None,
            "mse_repr": _metric_repr(mse),
            "poisson_repr": _metric_repr(poisson),
        }

    baseline = BASELINES[dataset_name]
    mse_range = baseline["baseline_mse"] - baseline["perfect_mse"]
    poisson_range = baseline["baseline_poisson"] - baseline["perfect_poisson"]
    mse_norm = (baseline["baseline_mse"] - mse) / mse_range if mse_range > 0 else 0.0
    poisson_norm = (
        (baseline["baseline_poisson"] - poisson) / poisson_range if poisson_range > 0 else 0.0
    )
    mse_clamped = _clamp_unit(mse_norm)
    poisson_clamped = _clamp_unit(poisson_norm)
    return {
        "dataset": dataset_name,
        "status": "ok",
        "mse": mse,
        "poisson": poisson,
        "mse_normalized": float(mse_norm),
        "poisson_normalized": float(poisson_norm),
        "mse_normalized_raw": float(mse_norm),
        "poisson_normalized_raw": float(poisson_norm),
        "mse_normalized_clamped": float(mse_clamped),
        "poisson_normalized_clamped": float(poisson_clamped),
        "score": float((mse_clamped + poisson_clamped) / 2.0),
        "passes_poisson_constraint": bool(poisson_norm >= POISSON_HARD_CONSTRAINT),
        "paper_eligible": bool(
            POISSON_HARD_CONSTRAINT <= poisson_norm <= 1.0
        ),
        "raw_score": mse,
    }


def build_openproblems_benchmark_metric_result(
    dataset_name: str,
    mse: float,
    poisson: float,
    reference_metrics: dict[str, float],
) -> dict[str, Any]:
    mse = float(mse)
    poisson = float(poisson)
    if not math.isfinite(mse) or not math.isfinite(poisson):
        return {
            "dataset": dataset_name,
            "status": "error",
            "reason": "nonfinite_metrics",
            "mse": None,
            "poisson": None,
            "mse_repr": _metric_repr(mse),
            "poisson_repr": _metric_repr(poisson),
        }

    mse_range = reference_metrics["no_denoise_mse"] - reference_metrics["perfect_mse"]
    poisson_range = reference_metrics["no_denoise_poisson"] - reference_metrics["perfect_poisson"]
    mse_norm = (reference_metrics["no_denoise_mse"] - mse) / mse_range
    poisson_norm = (reference_metrics["no_denoise_poisson"] - poisson) / poisson_range
    return {
        "dataset": dataset_name,
        "status": "ok",
        "schema_version": OPENPROBLEMS_BENCHMARK_SCHEMA_VERSION,
        "score_source": "openproblems_reference_metrics",
        "openproblems_benchmark_aligned": True,
        "mse": mse,
        "poisson": poisson,
        "mse_normalized": float(mse_norm),
        "poisson_normalized": float(poisson_norm),
        "score": float((mse_norm + poisson_norm) / 2.0),
    }


def _dataset_result(dataset_name: str, mse: float, poisson: float) -> dict[str, Any]:
    return build_denoising_metric_result(dataset_name, mse, poisson)


def _custom_runner_not_supported_row(dataset_name: str) -> dict[str, Any]:
    return _resource_error_row(
        dataset_name,
        "custom_runner_not_supported_for_openproblems_benchmark",
        "PBMC/Tabula OpenProblems benchmarks require frozen OpenProblems resources",
        openproblems_benchmark_aligned=False,
    )


def _run_openproblems_benchmark_dataset_row(
    program_path: Path,
    dataset_name: str,
    data_root: Path,
) -> dict[str, Any]:
    mse, poisson, resource_metadata, references = _evaluate_openproblems_benchmark_resource(
        program_path,
        dataset_name,
        data_root,
    )
    row = build_openproblems_benchmark_metric_result(dataset_name, mse, poisson, references)
    if row.get("status") == "ok":
        row["resource_metadata"] = resource_metadata
    return row


def _run_default_dataset_row(
    program_path: Path,
    dataset_name: str,
    data_root: Path | str | None,
    allow_missing_datasets: bool,
) -> dict[str, Any]:
    data_root_path = Path(data_root) if data_root is not None else None
    if dataset_name not in BASELINES and dataset_name not in OPENPROBLEMS_BENCHMARK_MANIFESTS:
        return {
            "dataset": dataset_name,
            "status": "skipped",
            "reason": "unknown dataset",
        }
    try:
        resource_metadata = None
        if dataset_name in OPENPROBLEMS_BENCHMARK_MANIFESTS and (
            data_root_path is None or not (data_root_path / dataset_name / "adata.h5ad").exists()
        ):
            expected_path = (
                data_root_path / dataset_name / "adata.h5ad"
                if data_root_path is not None
                else f"<data_root>/{dataset_name}/adata.h5ad"
            )
            row = _missing_frozen_resource_row(dataset_name, expected_path)
            if allow_missing_datasets:
                return {
                    "dataset": dataset_name,
                    "status": "skipped",
                    "reason": row["error"],
                }
            return row
        if dataset_name in OPENPROBLEMS_BENCHMARK_MANIFESTS and data_root_path is not None:
            return _run_openproblems_benchmark_dataset_row(program_path, dataset_name, data_root_path)
        mse, poisson, resource_metadata = _run_default_dataset_with_metadata(
            program_path,
            dataset_name,
            data_root_path,
        )
        row = _dataset_result(dataset_name, mse, poisson)
        if row.get("status") == "ok" and resource_metadata is not None:
            row["resource_metadata"] = resource_metadata
        return row
    except _FrozenResourceError as exc:
        return exc.row
    except LookupError as exc:
        return {
            "dataset": dataset_name,
            "status": "skipped",
            "reason": str(exc),
        }
    except Exception as exc:
        return {
            "dataset": dataset_name,
            "status": "error",
            "reason": "exception",
            "error": str(exc),
        }


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _env_with_repo_pythonpath() -> dict[str, str]:
    env = os.environ.copy()
    repo_root = _repo_root()
    pythonpath_roots = [
        str(repo_root),
        str(repo_root / "openevolve_adapted"),
    ]
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        os.pathsep.join(pythonpath_roots)
        if not existing
        else os.pathsep.join([*pythonpath_roots, existing])
    )
    return env


def _tail(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    return value[-SUBPROCESS_TAIL_CHARS:]


def _missing_denoising_python_row(dataset_name: str) -> dict[str, Any]:
    return {
        "dataset": dataset_name,
        "status": "error",
        "reason": "missing_denoising_python",
        "error": "DENOISING_PYTHON is required for subprocess denoising benchmarks",
    }


def _kill_process_tree(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        except Exception:
            process.kill()
        return

    if os.name == "nt":
        try:
            process.send_signal(signal.CTRL_BREAK_EVENT)
            process.wait(timeout=2)
            return
        except Exception:
            pass
        try:
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(process.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        except Exception:
            process.kill()
        return

    process.kill()


def _subprocess_transport_row(
    dataset_name: str,
    reason: str,
    error: str,
    stdout: str | bytes | None,
    stderr: str | bytes | None,
    **fields: Any,
) -> dict[str, Any]:
    row = {
        "dataset": dataset_name,
        "status": "error",
        "reason": reason,
        "error": error,
        "captured_stdout_tail": _tail(stdout),
        "captured_stderr_tail": _tail(stderr),
    }
    row.update(fields)
    return row


def _read_worker_result(result_path: Path) -> dict[str, Any] | None:
    try:
        row = json.loads(result_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if isinstance(row, dict) and "dataset" in row and "status" in row:
        return row
    return None


def _run_subprocess_dataset_row(
    program_path: Path,
    dataset_name: str,
    data_root: Path | str | None,
    allow_missing_datasets: bool,
    python_executable: str | Path | None,
    subprocess_timeout_s: int,
) -> dict[str, Any]:
    resolved_python = str(python_executable or os.environ.get("DENOISING_PYTHON") or "")
    if not resolved_python:
        return _missing_denoising_python_row(dataset_name)

    env = _env_with_repo_pythonpath()
    with tempfile.TemporaryDirectory(prefix="denoising-benchmark-") as tmp_dir:
        result_path = Path(tmp_dir) / "result.json"
        command = [
            resolved_python,
            "-m",
            "openevolve_adapted.examples.denoising.benchmark_worker",
            "--program-path",
            str(program_path),
            "--dataset",
            dataset_name,
            "--result-path",
            str(result_path),
        ]
        if data_root is not None:
            command.extend(["--data-root", str(data_root)])
        if allow_missing_datasets:
            command.append("--allow-missing-datasets")

        popen_kwargs: dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "env": env,
        }
        if os.name == "posix":
            popen_kwargs["start_new_session"] = True
        elif os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

        process = subprocess.Popen(command, **popen_kwargs)
        try:
            stdout, stderr = process.communicate(timeout=subprocess_timeout_s)
        except subprocess.TimeoutExpired as exc:
            _kill_process_tree(process)
            stdout, stderr = process.communicate()
            stdout = stdout or exc.output
            stderr = stderr or exc.stderr
            return _subprocess_transport_row(
                dataset_name,
                "subprocess_timeout",
                f"Denoising benchmark worker timed out after {subprocess_timeout_s}s",
                stdout,
                stderr,
                timeout_s=subprocess_timeout_s,
            )

        row = _read_worker_result(result_path)
        if row is not None:
            if process.returncode:
                row["subprocess_returncode"] = process.returncode
            return row

        reason = "subprocess_protocol_error" if process.returncode == 0 else "subprocess_failed"
        return _subprocess_transport_row(
            dataset_name,
            reason,
            "Denoising benchmark worker did not produce a valid result JSON",
            stdout,
            stderr,
            returncode=process.returncode,
        )


def run_postrun_benchmarks(
    program_path: Path,
    datasets: Iterable[str],
    *,
    runner: DatasetRunner | None = None,
    data_root: Path | str | None = None,
    allow_missing_datasets: bool = True,
    use_subprocess: bool = False,
    python_executable: str | Path | None = None,
    subprocess_timeout_s: int = 700,
) -> dict[str, Any]:
    data_root_path = Path(data_root) if data_root is not None else None
    program_sha256 = "sha256:" + hashlib.sha256(program_path.read_bytes()).hexdigest()
    results: dict[str, Any] = {
        "program_path": str(program_path),
        "program_sha256": program_sha256,
        "datasets": {},
    }
    for dataset_name in datasets:
        if dataset_name not in BASELINES and dataset_name not in OPENPROBLEMS_BENCHMARK_MANIFESTS:
            results["datasets"][dataset_name] = {
                "dataset": dataset_name,
                "status": "skipped",
                "reason": "unknown dataset",
            }
            continue
        if runner is None and use_subprocess:
            results["datasets"][dataset_name] = _run_subprocess_dataset_row(
                program_path,
                dataset_name,
                data_root_path,
                allow_missing_datasets,
                python_executable,
                subprocess_timeout_s,
            )
            continue
        try:
            if runner is not None:
                if dataset_name in OPENPROBLEMS_BENCHMARK_MANIFESTS:
                    results["datasets"][dataset_name] = _custom_runner_not_supported_row(dataset_name)
                    continue
                mse, poisson = runner(program_path, dataset_name)
                results["datasets"][dataset_name] = _dataset_result(dataset_name, mse, poisson)
            else:
                results["datasets"][dataset_name] = _run_default_dataset_row(
                    program_path,
                    dataset_name,
                    data_root_path,
                    allow_missing_datasets,
                )
        except _FrozenResourceError as exc:
            results["datasets"][dataset_name] = exc.row
        except LookupError as exc:
            results["datasets"][dataset_name] = {
                "dataset": dataset_name,
                "status": "skipped",
                "reason": str(exc),
            }
        except Exception as exc:
            results["datasets"][dataset_name] = {
                "dataset": dataset_name,
                "status": "error",
                "reason": "exception",
                "error": str(exc),
            }
    if "sha256:" + hashlib.sha256(program_path.read_bytes()).hexdigest() != program_sha256:
        raise RuntimeError("best program changed while post-run benchmarks were running")
    return results


def select_best_program(best_root: Path, metric_name: str, mode: str) -> Path:
    """Select from training metrics only, after capturing publication ownership."""
    if mode not in {"minimize", "maximize"}:
        raise SystemExit(f"BEST_MODE must be minimize or maximize, got {mode!r}")
    if not best_root.is_dir():
        raise SystemExit(f"BEST_ROOT is not a directory: {best_root}")
    best = None
    for meta_path in best_root.glob("best_step_*/best_metadata_step_*.json"):
        try:
            meta = json.loads(meta_path.read_text())
            metrics = meta.get("metrics", {})
            value = float(metrics[metric_name])
        except Exception:
            continue
        step = int(meta.get("training_step", meta_path.parent.name.replace("best_step_", "")))
        extension = ".cpp" if meta.get("language") == "cpp" else ".py"
        code_path = meta_path.parent / f"best_program_step_{step}{extension}"
        if not code_path.exists():
            continue
        if best is None:
            best = (value, step, code_path)
        elif mode == "minimize" and value < best[0]:
            best = (value, step, code_path)
        elif mode == "maximize" and value > best[0]:
            best = (value, step, code_path)
    if best is None:
        raise SystemExit(f"No best program with metrics.{metric_name} found under {best_root}")
    print(f"[denoising-openproblems] selected step={best[1]} {metric_name}={best[0]} mode={mode}", file=sys.stderr)
    return best[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run post-run denoising benchmarks.")
    program = parser.add_mutually_exclusive_group(required=True)
    program.add_argument("--program-path")
    program.add_argument("--best-root")
    parser.add_argument("--best-metric", default="raw_score")
    parser.add_argument("--best-mode", choices=("minimize", "maximize"), default="minimize")
    parser.add_argument("--datasets", default="pancreas,pbmc,tabula")
    parser.add_argument("--output")
    parser.add_argument("--data-root")
    parser.add_argument("--strict-openproblems-resources", action="store_true")
    parser.add_argument("--use-subprocess", action="store_true")
    parser.add_argument("--python-executable")
    parser.add_argument("--subprocess-timeout-s", type=int, default=700)
    parser.add_argument("--require-openproblems-benchmark", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.output:
        from slime.utils.tt_checkpoint_outputs import capture_postrun_publication, write_postrun_result

        args.output = str(Path(args.output).resolve())
        publication = capture_postrun_publication(args.output, os.environ.get("TT_POSTRUN_PAYLOAD_PATH"))
    if args.best_root:
        args.program_path = str(select_best_program(Path(args.best_root), args.best_metric, args.best_mode))
    datasets = [item.strip() for item in args.datasets.split(",") if item.strip()]
    payload = run_postrun_benchmarks(
        Path(args.program_path),
        datasets,
        data_root=Path(args.data_root) if args.data_root else None,
        allow_missing_datasets=not args.strict_openproblems_resources,
        use_subprocess=args.use_subprocess,
        python_executable=args.python_executable,
        subprocess_timeout_s=args.subprocess_timeout_s,
    )
    rendered = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.output:
        write_postrun_result(args.output, rendered, publication)
    print(rendered)
    has_error = any(row.get("status") == "error" for row in payload["datasets"].values())
    if args.require_openproblems_benchmark:
        missing = [
            dataset
            for dataset in datasets
            if not (
                payload["datasets"].get(dataset, {}).get("status") == "ok"
                and payload["datasets"].get(dataset, {}).get("openproblems_benchmark_aligned") is True
            )
        ]
        if missing:
            return 2
    if has_error:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
