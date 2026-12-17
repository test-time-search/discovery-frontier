#!/usr/bin/env python3
"""Check the pinned solver additions without changing the training environment."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata as metadata
import json
from pathlib import Path
import sys


def check(target: Path) -> dict:
    from packaging.requirements import Requirement

    target = target.resolve(strict=True)
    requirements = Path(__file__).with_name("requirements-cpu-scientific.txt")
    additions = {dist.metadata["Name"].lower(): dist for dist in metadata.distributions(path=[str(target)])}
    versions = {}
    for line in requirements.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        req = Requirement(line)
        dist = additions.get(req.name.lower())
        if dist is None or dist.version not in req.specifier:
            raise RuntimeError(f"{target}: missing or incompatible {line}")
        versions[req.name] = dist.version
        for entry in dist.requires or []:
            dep = Requirement(entry)
            if dep.marker and not dep.marker.evaluate({"extra": ""}):
                continue
            installed = additions.get(dep.name.lower())
            version = installed.version if installed else metadata.version(dep.name)
            if version not in dep.specifier:
                raise RuntimeError(f"{req.name} requires {dep}; selected runtime has {version}")

    sys.path.insert(0, str(target))
    for name in versions:
        module = importlib.import_module(name)
        if not Path(module.__file__).resolve().is_relative_to(target):
            raise RuntimeError(f"{name} was imported outside {target}")
    import cvxpy as cp
    import numpy as np
    import scipy
    from scipy.optimize import linprog

    lp = linprog([1.0], bounds=[(1.0, None)], method="highs", options={"threads": 1})
    if not lp.success or not np.isclose(lp.fun, 1.0):
        raise RuntimeError(f"SciPy HiGHS check failed: {lp.message}")
    objectives = {}
    for solver in ("OSQP", "CLARABEL", "SCS"):
        x = cp.Variable(2)
        problem = cp.Problem(cp.Minimize(cp.sum_squares(x)), [cp.sum(x) == 1, x >= 0])
        value = problem.solve(solver=solver)
        if problem.status != "optimal" or not np.isclose(value, 0.5, atol=1e-4):
            raise RuntimeError(f"{solver} check failed: {problem.status}, {value}")
        objectives[solver] = value
    return {"path": str(target), "packages": versions, "numpy": np.__version__,
            "scipy": scipy.__version__, "solver_objectives": objectives}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.target), sort_keys=True))
