"""Compile only the pure HTTP method: no CUDA, SGLang or Ray import needed."""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest


def snapshot_method(get):
    path = Path(__file__).resolve().parents[1] / "slime/backends/sglang_utils/sglang_engine.py"
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "SGLangEngine")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "get_diagnostic_server_info")
    namespace = {"requests": SimpleNamespace(get=get)}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[method.name]


def test_snapshot_is_bounded_get_only_and_drops_credentials():
    calls = []
    def get(url, **kwargs):
        calls.append((url, kwargs))
        return SimpleNamespace(raise_for_status=lambda: None,
            json=lambda: {"model_path": "/model", "tp_size": 2, "weight_version": "1",
                          "api_key": "secret", "oracle_password": "secret", "custom_data": "secret"})
    method = snapshot_method(get)
    engine = SimpleNamespace(node_rank=0, server_host="127.0.0.1", server_port=15000)
    result = method(engine, timeout_seconds=5)
    assert [url for url, _ in calls] == ["http://127.0.0.1:15000/server_info", "http://127.0.0.1:15000/model_info"]
    assert all(kwargs == {"timeout": 5} for _, kwargs in calls)
    assert "secret" not in str(result)
    assert result["server_info"]["tp_size"] == 2
    assert result["model_info"]["weight_version"] == "1"


def test_snapshot_does_not_accept_arbitrary_or_unbounded_request():
    method = snapshot_method(lambda *a, **k: pytest.fail("no HTTP call expected"))
    with pytest.raises(ValueError, match="timeout"):
        method(SimpleNamespace(node_rank=0), timeout_seconds=0)
    with pytest.raises(RuntimeError, match="leader"):
        method(SimpleNamespace(node_rank=1))
