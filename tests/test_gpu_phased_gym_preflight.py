from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from openevolve.evolving_gym import SingleTaskEvolvingGym
from openevolve_adapted.examples.gpu_mode import backend_config, local_backend


ROOT = Path(__file__).resolve().parents[1]


def _gpu_gym(*, phased: bool) -> SingleTaskEvolvingGym:
    gym = object.__new__(SingleTaskEvolvingGym)
    gym.evolving_gym_mode = "tt_discover"
    gym.tt_gpu_phased_verifier = phased
    gym.config = SimpleNamespace(
        template_variables={
            "PROBLEM_TYPE": "trimul",
            "GPU_VERIFIER_TARGET": "h200_local",
            "tt_discover_initial_state": "upstream_gpu",
        }
    )
    return gym


def _configure_local_target(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TT_GPU_VERIFIER_BACKEND", "local_hpc")
    monkeypatch.setenv("TT_GPU_VERIFIER_TARGET", "h200_local")
    monkeypatch.setenv("TT_GPU_LOCAL_WORKER_TIMEOUT_SECONDS", "540")
    monkeypatch.delenv("TT_GPU_MODAL_PREFLIGHT", raising=False)


def test_manager_passes_explicit_phased_flag_to_gym():
    tree = ast.parse(
        (ROOT / "slime/rollout/data_source.py").read_text(encoding="utf-8")
    )
    gym_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "SingleTaskEvolvingGym"
    ]

    assert len(gym_calls) == 1
    phased_keywords = [
        keyword
        for keyword in gym_calls[0].keywords
        if keyword.arg == "tt_gpu_phased_verifier"
    ]
    assert len(phased_keywords) == 1
    assert ast.unparse(phased_keywords[0].value) == (
        "bool(getattr(args, 'tt_gpu_phased_verifier', False))"
    )


def test_phased_local_gpu_initial_skips_legacy_device_preflight(monkeypatch):
    _configure_local_target(monkeypatch)
    monkeypatch.delenv("TT_GPU_VERIFIER_CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("TT_GPU_VERIFIER_ALLOW_SHARED_CUDA", raising=False)
    monkeypatch.setattr(
        backend_config,
        "resolve_training_cuda_visible_devices",
        lambda: (_ for _ in ()).throw(
            AssertionError("phased initialization must not resolve legacy CUDA devices")
        ),
    )
    monkeypatch.setattr(
        local_backend,
        "preflight_local_environment",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("phased initialization must not run legacy local preflight")
        ),
    )

    SingleTaskEvolvingGym._run_gpu_verifier_preflight_before_initial_insert(
        _gpu_gym(phased=True)
    )


def test_phased_local_gpu_initial_still_validates_worker_timeout(monkeypatch):
    _configure_local_target(monkeypatch)
    monkeypatch.setenv("TT_GPU_LOCAL_WORKER_TIMEOUT_SECONDS", "580")
    monkeypatch.delenv("TT_GPU_VERIFIER_CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("TT_GPU_VERIFIER_ALLOW_SHARED_CUDA", raising=False)
    monkeypatch.setattr(
        backend_config,
        "resolve_training_cuda_visible_devices",
        lambda: (_ for _ in ()).throw(
            AssertionError("timeout validation must precede legacy CUDA resolution")
        ),
    )

    with pytest.raises(ValueError, match="must be less than"):
        SingleTaskEvolvingGym._run_gpu_verifier_preflight_before_initial_insert(
            _gpu_gym(phased=True)
        )


@pytest.mark.parametrize(
    ("backend", "target", "message"),
    [
        ("unknown", "h200_local", "must be one of"),
        ("local_hpc", "h200_native", "does not match"),
    ],
)
def test_phased_local_gpu_initial_still_validates_backend_and_target(
    monkeypatch,
    backend,
    target,
    message,
):
    _configure_local_target(monkeypatch)
    monkeypatch.setenv("TT_GPU_VERIFIER_BACKEND", backend)
    monkeypatch.setenv("TT_GPU_VERIFIER_TARGET", target)
    monkeypatch.delenv("TT_GPU_VERIFIER_CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("TT_GPU_VERIFIER_ALLOW_SHARED_CUDA", raising=False)

    with pytest.raises(ValueError, match=message):
        SingleTaskEvolvingGym._run_gpu_verifier_preflight_before_initial_insert(
            _gpu_gym(phased=True)
        )


def test_flag_off_local_gpu_initial_requires_legacy_cuda_policy(monkeypatch):
    _configure_local_target(monkeypatch)
    monkeypatch.delenv("TT_GPU_VERIFIER_CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("TT_GPU_VERIFIER_ALLOW_SHARED_CUDA", raising=False)

    with pytest.raises(
        ValueError,
        match="requires TT_GPU_VERIFIER_CUDA_VISIBLE_DEVICES",
    ):
        SingleTaskEvolvingGym._run_gpu_verifier_preflight_before_initial_insert(
            _gpu_gym(phased=False)
        )


def test_flag_off_local_gpu_initial_runs_legacy_local_preflight(monkeypatch):
    _configure_local_target(monkeypatch)
    monkeypatch.setenv("TT_GPU_VERIFIER_CUDA_VISIBLE_DEVICES", "7")
    calls = []

    def _preflight(problem_type, **kwargs):
        calls.append((problem_type, kwargs))
        return {
            "status": "preflight_ok",
            "message": "ok",
            "environment": {"gpu_type_match": True},
        }

    monkeypatch.setattr(local_backend, "preflight_local_environment", _preflight)

    SingleTaskEvolvingGym._run_gpu_verifier_preflight_before_initial_insert(
        _gpu_gym(phased=False)
    )

    assert calls == [
        (
            "trimul",
            {
                "cuda_visible_devices": "7",
                "timeout_seconds": 540,
                "target_id": "h200_local",
                "gpu_target_source": "config",
            },
        )
    ]
