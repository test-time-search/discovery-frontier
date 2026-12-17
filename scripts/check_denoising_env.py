#!/usr/bin/env python3
"""Validate the Python environment used by the denoising evaluator.

Keep this import list synchronized with
openevolve_adapted/examples/denoising/upstream_source.py:DENOISING_IMPORTS.
The evaluator process needs the bio stack at execution time even though the
gym/sampler process extracts upstream source without importing those packages.
"""

from __future__ import annotations

import importlib
import sys
import traceback
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ImportCheck:
    label: str
    module: str
    attr: str | None = None


CHECKS: tuple[ImportCheck, ...] = (
    ImportCheck("numpy", "numpy"),
    ImportCheck("scipy", "scipy"),
    ImportCheck("scipy.linalg", "scipy.linalg"),
    ImportCheck("scipy.spatial.distance", "scipy.spatial.distance"),
    ImportCheck("scipy.sparse", "scipy.sparse"),
    ImportCheck("sklearn.neighbors.NearestNeighbors", "sklearn.neighbors", "NearestNeighbors"),
    ImportCheck("sklearn.decomposition.PCA", "sklearn.decomposition", "PCA"),
    ImportCheck("sklearn.decomposition.TruncatedSVD", "sklearn.decomposition", "TruncatedSVD"),
    ImportCheck("sklearn.cluster.KMeans", "sklearn.cluster", "KMeans"),
    ImportCheck("sklearn.metrics", "sklearn.metrics"),
    ImportCheck("graphtools", "graphtools"),
    ImportCheck("scprep", "scprep"),
    ImportCheck("anndata", "anndata"),
    ImportCheck("scanpy", "scanpy"),
    ImportCheck("openproblems", "openproblems"),
    ImportCheck("openproblems.data", "openproblems.data"),
    ImportCheck("openproblems.data.pancreas.load_pancreas", "openproblems.data.pancreas", "load_pancreas"),
    ImportCheck(
        "openproblems.tasks.denoising.datasets.utils.split_data",
        "openproblems.tasks.denoising.datasets.utils",
        "split_data",
    ),
    ImportCheck(
        "molecular_cross_validation.mcv_sweep.poisson_nll_loss",
        "molecular_cross_validation.mcv_sweep",
        "poisson_nll_loss",
    ),
)


def run_checks() -> list[tuple[ImportCheck, BaseException, str]]:
    failures: list[tuple[ImportCheck, BaseException, str]] = []
    for check in CHECKS:
        try:
            module: Any = importlib.import_module(check.module)
            if check.attr is not None:
                getattr(module, check.attr)
        except BaseException as exc:  # noqa: BLE001 - report all import-time failures.
            failures.append((check, exc, traceback.format_exc()))
    return failures


def main() -> int:
    print(f"[denoising-preflight] sys.executable={sys.executable}")
    failures = run_checks()
    if not failures:
        print("[denoising-preflight] ok")
        return 0

    missing = [check.label for check, _, _ in failures]
    print(f"[denoising-preflight] FAILED at sys.executable={sys.executable}", file=sys.stderr)
    print(f"[denoising-preflight] missing modules: {missing}", file=sys.stderr)
    print("[denoising-preflight] full tracebacks below:", file=sys.stderr)
    for check, exc, tb in failures:
        print(f"[denoising-preflight] {check.label}: {exc.__class__.__name__}: {exc}", file=sys.stderr)
        print(tb, file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
