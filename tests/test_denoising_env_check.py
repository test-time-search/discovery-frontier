from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
CHECK_SCRIPT = ROOT / "scripts" / "check_denoising_env.py"


def _load_check_module():
    spec = importlib.util.spec_from_file_location("_tt_check_denoising_env", CHECK_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _AnyAttr(SimpleNamespace):
    def __getattr__(self, name):
        value = object()
        setattr(self, name, value)
        return value


def test_denoising_env_check_collects_all_missing_imports(monkeypatch):
    module = _load_check_module()
    calls: list[str] = []
    missing = {"graphtools", "molecular_cross_validation.mcv_sweep"}

    def fake_import_module(name: str):
        calls.append(name)
        if name in missing:
            raise ModuleNotFoundError(f"No module named {name!r}")
        return _AnyAttr()

    monkeypatch.setattr(module.importlib, "import_module", fake_import_module)

    failures = module.run_checks()
    labels = [check.label for check, _, _ in failures]

    assert labels == [
        "graphtools",
        "molecular_cross_validation.mcv_sweep.poisson_nll_loss",
    ]
    assert "scanpy" in calls
    assert "molecular_cross_validation.mcv_sweep" in calls


def test_denoising_env_check_failure_summary_includes_python_and_missing_modules(monkeypatch, capsys):
    module = _load_check_module()
    check = module.ImportCheck("graphtools", "graphtools")
    exc = ModuleNotFoundError("No module named 'graphtools'")

    monkeypatch.setattr(module.sys, "executable", "/tmp/denoising/bin/python")
    monkeypatch.setattr(module, "run_checks", lambda: [(check, exc, "TRACEBACK")])

    assert module.main() == 1
    captured = capsys.readouterr()

    assert "[denoising-preflight] FAILED at sys.executable=/tmp/denoising/bin/python" in captured.err
    assert "[denoising-preflight] missing modules: ['graphtools']" in captured.err
    assert "TRACEBACK" in captured.err


def test_denoising_env_check_imports_cover_upstream_wrapper_dependencies():
    module = _load_check_module()
    check_modules = {check.module for check in module.CHECKS}

    upstream_source = ROOT / "openevolve_adapted" / "examples" / "denoising" / "upstream_source.py"
    tree = ast.parse(upstream_source.read_text(encoding="utf-8"))
    imports_text = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "DENOISING_IMPORTS":
                    imports_text = ast.literal_eval(node.value)
    assert imports_text is not None

    import_tree = ast.parse(imports_text)
    required = set()
    for node in import_tree.body:
        if isinstance(node, ast.Import):
            required.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            required.add(node.module)
    required.difference_update({"math", "random"})

    utils_path = ROOT / "openevolve_adapted" / "examples" / "denoising" / "reference" / "utils.py"
    utils_tree = ast.parse(utils_path.read_text(encoding="utf-8"))
    for node in utils_tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "run_denoising_eval":
            for inner in ast.walk(node):
                if isinstance(inner, ast.Import):
                    required.update(alias.name for alias in inner.names)
                elif isinstance(inner, ast.ImportFrom) and inner.module:
                    required.add(inner.module)
            break
    else:
        raise AssertionError("run_denoising_eval not found in upstream denoising utils.py")

    assert required <= check_modules
