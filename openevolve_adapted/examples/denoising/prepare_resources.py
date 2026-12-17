from __future__ import annotations

import argparse
import copy
import importlib
import json
import math
import shutil
from pathlib import Path
from typing import Any

from openevolve_adapted.examples.denoising.postrun_benchmarks import (
    OPENPROBLEMS_BENCHMARK_MANIFESTS,
    SPLIT_PROTOCOL,
    SPLIT_SEED,
    _normalize_identity,
    _read_h5ad,
    _resource_error_row,
    _split_data,
)


OPENPROBLEMS_LOADERS = {
    "pbmc": {
        "module": "openproblems.tasks.denoising.datasets.pbmc",
        "callable": "pbmc",
        "canonical_name": "tenx_1k_pbmc",
    },
    "tabula": {
        "module": "openproblems.tasks.denoising.datasets.tabula_muris_senis",
        "callable": "tabula_muris_senis_lung_random",
        "canonical_name": "tabula_muris_senis_lung",
    },
}


def _json_default(value: Any):
    try:
        import numpy as np

        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
    except Exception:
        pass
    return str(value)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default) + "\n", encoding="utf-8")


def _parse_datasets(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _parse_input_h5ad(values: list[str] | None) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for item in values or []:
        if "=" not in item:
            raise ValueError(f"--input-h5ad must be DATASET=PATH, got {item!r}")
        dataset, path = item.split("=", 1)
        parsed[dataset.strip()] = Path(path.strip())
    return parsed


def _source_loader_id(dataset_name: str) -> str | None:
    spec = OPENPROBLEMS_LOADERS.get(dataset_name)
    if not spec:
        return None
    return f"{spec['module']}:{spec['callable']}"


def _load_openproblems_dataset(dataset_name: str):
    spec = OPENPROBLEMS_LOADERS.get(dataset_name)
    if not spec:
        raise LookupError(f"No OpenProblems loader configured for {dataset_name}")
    try:
        module = importlib.import_module(str(spec["module"]))
        loader = getattr(module, str(spec["callable"]))
    except Exception as exc:
        raise ImportError(f"Could not import OpenProblems loader for {dataset_name}: {exc}") from exc
    try:
        return loader(test=False)
    except Exception as exc:
        raise RuntimeError(f"OpenProblems loader failed for {dataset_name}: {exc}") from exc


def _validate_dataset_id_if_present(dataset_name: str, adata: Any, canonical_name: str) -> None:
    uns = getattr(adata, "uns", {}) or {}
    dataset_id = uns.get("dataset_id")
    if not dataset_id:
        return
    actual = str(dataset_id).split("/")[-1]
    if _normalize_identity(actual) != _normalize_identity(canonical_name):
        raise ValueError(
            f"adata.uns['dataset_id']={dataset_id!r} does not match canonical_name={canonical_name!r}"
        )


def _ensure_split(adata: Any) -> tuple[Any, str]:
    obsm = getattr(adata, "obsm", {}) or {}
    if "train" in obsm and "test" in obsm:
        return adata, "precomputed_obsm"

    if getattr(adata, "X", None) is not None:
        return _split_data(adata, seed=SPLIT_SEED), "X"

    layers = getattr(adata, "layers", {}) or {}
    if "counts" in layers:
        adata.X = layers["counts"].copy()
        return _split_data(adata, seed=SPLIT_SEED), "counts_to_X"

    raise ValueError("adata.X is None and layers['counts'] is missing")


def _copy_adata(adata: Any) -> Any:
    if hasattr(adata, "copy"):
        return adata.copy()
    return copy.deepcopy(adata)


def _compute_openproblems_reference_metrics(adata: Any) -> dict[str, Any]:
    try:
        from openproblems.tasks.denoising.methods.baseline import no_denoising, perfect_denoising
        from openproblems.tasks.denoising.metrics.mse import mse as mse_metric
        from openproblems.tasks.denoising.metrics.poisson import poisson as poisson_metric
    except Exception as exc:
        raise ImportError(f"Could not import OpenProblems denoising reference methods/metrics: {exc}") from exc

    try:
        no_denoise_adata = no_denoising(_copy_adata(adata))
        perfect_adata = perfect_denoising(_copy_adata(adata))
        references = {
            "no_denoise": {
                "mse": float(mse_metric(no_denoise_adata)),
                "poisson": float(poisson_metric(no_denoise_adata)),
            },
            "perfect": {
                "mse": float(mse_metric(perfect_adata)),
                "poisson": float(poisson_metric(perfect_adata)),
            },
        }
    except Exception as exc:
        raise RuntimeError(f"Could not compute OpenProblems reference metrics: {exc}") from exc

    values = [
        references["no_denoise"]["mse"],
        references["no_denoise"]["poisson"],
        references["perfect"]["mse"],
        references["perfect"]["poisson"],
    ]
    if not all(math.isfinite(value) for value in values):
        raise RuntimeError("OpenProblems reference metrics must be finite")
    if references["no_denoise"]["mse"] <= references["perfect"]["mse"] or (
        references["no_denoise"]["poisson"] <= references["perfect"]["poisson"]
    ):
        raise RuntimeError("OpenProblems reference metrics must define positive normalization ranges")
    return references


def _write_h5ad(adata: Any, path: Path) -> None:
    if hasattr(adata, "write_h5ad"):
        adata.write_h5ad(path)
        return
    if hasattr(adata, "write"):
        adata.write(path)
        return
    raise AttributeError("AnnData object does not provide write_h5ad() or write()")


def _prepare_dataset(
    dataset_name: str,
    *,
    source: str,
    data_root: Path,
    input_h5ads: dict[str, Path],
    force: bool,
) -> dict[str, Any]:
    dataset_dir = data_root / dataset_name
    resource_path = dataset_dir / "adata.h5ad"
    manifest_path = dataset_dir / "manifest.json"

    if dataset_name not in OPENPROBLEMS_BENCHMARK_MANIFESTS:
        return {
            "dataset": dataset_name,
            "status": "skipped",
            "reason": "unknown dataset",
        }
    if dataset_dir.exists() and any(dataset_dir.iterdir()) and not force:
        return _resource_error_row(
            dataset_name,
            "resource_exists",
            f"Prepared resource already exists for {dataset_name}; pass --force to overwrite",
            resource_path=str(resource_path),
            manifest_path=str(manifest_path),
        )

    canonical_name = OPENPROBLEMS_BENCHMARK_MANIFESTS[dataset_name]["canonical_name"]
    source_loader = _source_loader_id(dataset_name) if source == "openproblems" else None
    try:
        if source == "openproblems":
            try:
                adata = _load_openproblems_dataset(dataset_name)
            except ImportError as exc:
                return _resource_error_row(dataset_name, "openproblems_loader_unavailable", str(exc))
            except Exception as exc:
                return _resource_error_row(dataset_name, "openproblems_loader_failed", str(exc))
            _validate_dataset_id_if_present(dataset_name, adata, canonical_name)
        elif source == "input-h5ad":
            input_path = input_h5ads.get(dataset_name)
            if input_path is None:
                return _resource_error_row(
                    dataset_name,
                    "missing_input_h5ad",
                    f"No --input-h5ad was provided for {dataset_name}",
                )
            adata = _read_h5ad(input_path)
            _validate_dataset_id_if_present(dataset_name, adata, canonical_name)
        else:
            return _resource_error_row(dataset_name, "unknown_source", f"Unknown resource source: {source}")

        adata, split_input_layer = _ensure_split(adata)
        try:
            openproblems_reference_metrics = _compute_openproblems_reference_metrics(adata)
        except ImportError as exc:
            return _resource_error_row(dataset_name, "openproblems_reference_unavailable", str(exc))
        except Exception as exc:
            return _resource_error_row(dataset_name, "openproblems_reference_failed", str(exc))
        shape = list(getattr(adata, "shape", []))
    except ValueError as exc:
        if "layers['counts']" in str(exc):
            return _resource_error_row(dataset_name, "missing_data_layer", str(exc))
        return _resource_error_row(dataset_name, "canonical_name_mismatch", str(exc))
    except Exception as exc:
        return _resource_error_row(dataset_name, "exception", str(exc))

    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    try:
        _write_h5ad(adata, resource_path)
    except Exception as exc:
        return _resource_error_row(dataset_name, "write_failed", f"Could not write frozen AnnData: {exc}")

    preparation = {
        "source": source,
        "source_loader": source_loader,
        "source_shape": shape,
        "split_input_layer": split_input_layer,
    }
    manifest = {
        "dataset_key": dataset_name,
        "canonical_name": canonical_name,
        "split_seed": SPLIT_SEED,
        "split_protocol": SPLIT_PROTOCOL,
        "openproblems_reference_metrics": openproblems_reference_metrics,
        "preparation": preparation,
    }
    _write_json(manifest_path, manifest)
    return {
        "dataset": dataset_name,
        "status": "ok",
        "resource_path": str(resource_path),
        "manifest_path": str(manifest_path),
        "preparation": preparation,
    }


def prepare_resources(
    *,
    source: str,
    data_root: Path,
    datasets: list[str],
    input_h5ads: dict[str, Path] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    rows = {
        dataset: _prepare_dataset(
            dataset,
            source=source,
            data_root=data_root,
            input_h5ads=input_h5ads or {},
            force=force,
        )
        for dataset in datasets
    }
    return {
        "source": source,
        "data_root": str(data_root),
        "datasets": rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare frozen denoising benchmark resources.")
    parser.add_argument("--source", choices=["openproblems", "input-h5ad"])
    parser.add_argument("--data-root")
    parser.add_argument("--datasets", default="pbmc,tabula")
    parser.add_argument("--input-h5ad", action="append", default=[])
    parser.add_argument("--output")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    try:
        args = parse_args()
        if not args.source or not args.data_root:
            missing = [
                name
                for name, value in (("--source", args.source), ("--data-root", args.data_root))
                if not value
            ]
            payload = {
                "status": "error",
                "reason": "missing_required_argument",
                "error": f"Missing required argument(s): {', '.join(missing)}",
            }
        else:
            payload = prepare_resources(
                source=args.source,
                data_root=Path(args.data_root),
                datasets=_parse_datasets(args.datasets),
                input_h5ads=_parse_input_h5ad(args.input_h5ad),
                force=args.force,
            )
    except Exception as exc:
        payload = {
            "status": "error",
            "reason": "prepare_resources_exception",
            "error": str(exc),
        }
    rendered = json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default)
    if "args" in locals() and args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    rows = payload.get("datasets", {}) if isinstance(payload, dict) else {}
    if not rows:
        return 1
    return 0 if all(row.get("status") == "ok" for row in rows.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
