import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from types import ModuleType

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
OPENEVOLVE_ROOT = ROOT / "openevolve_adapted"
for path in (ROOT, OPENEVOLVE_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from openevolve_adapted.examples.ahc.run_real_verifier import (
    load_problem_id as load_ahc_problem_id,
    main as ahc_verifier_main,
    preflight_ahc_environment,
    run_ahc_verifier,
)
from openevolve_adapted.examples.denoising.evaluators.verify import BASELINES
from openevolve_adapted.examples.denoising import prepare_resources as denoising_prepare
from openevolve_adapted.examples.denoising import postrun_benchmarks as denoising_postrun
from openevolve_adapted.examples.denoising.postrun_benchmarks import (
    build_denoising_metric_result,
    run_postrun_benchmarks,
)
from openevolve_adapted.examples.gpu_mode.run_real_verifier import (
    load_problem_id as load_gpu_problem_id,
    main as gpu_verifier_main,
    preflight_gpu_environment,
    resolve_cli_gpu_target,
    resolve_task_config_path,
    run_gpu_verifier,
)
from openevolve_adapted.examples.gpu_mode.backend_config import (
    GPU_TARGET_SOURCE_CLI_OVERRIDE,
    GPU_TARGET_SOURCE_CONFIG,
    GPU_TARGET_SOURCE_DEFAULT,
    GPU_TARGET_SOURCE_MODAL_AUTO,
    GPU_VERIFIER_TARGET_ENV,
    GPU_VERIFIER_TARGET_VARIABLE,
    LOCAL_BACKEND,
    MODAL_BACKEND,
    reject_modal_preflight_for_local,
    resolve_gpu_verifier_backend,
    resolve_training_cuda_visible_devices,
    resolve_training_gpu_target_id,
    resolve_training_worker_timeout_seconds,
)
from openevolve_adapted.examples.gpu_mode.modal_preflight import (
    parse_gpu_modal_preflight_flag,
    preflight_gpu_environment as raw_gpu_preflight_environment,
)
from openevolve_adapted.examples.gpu_mode import modal_preflight as gpu_modal_preflight
from openevolve_adapted.examples.gpu_mode import local_backend as gpu_local_backend
from openevolve_adapted.examples.gpu_mode import local_worker as gpu_local_worker
from openevolve_adapted.examples.gpu_mode.evaluators import evaluator_modular as gpu_evaluator_modular
from openevolve_adapted.examples.gpu_mode.problem_metadata import (
    get_effective_gpu_problem_metadata,
    get_formal_gpu_target,
    get_gpu_problem_metadata,
    get_gpu_problem_target,
    gpu_modal_function_name,
)
from openevolve_adapted.examples.gpu_mode.evaluators.evaluator_modular import _SimpleReporter
from openevolve_adapted.examples.gpu_mode.local_backend import (
    compute_score_seconds_from_leaderboard,
    evaluate_full_result,
    preflight_local_environment,
    run_local_hpc_verifier,
)
from openevolve_adapted.examples.gpu_mode.local_worker import run_worker
from tools.tt_verifier_contract import validate_evidence_payload


@pytest.mark.parametrize(
    ("main", "config", "extra"),
    [
        (ahc_verifier_main, "configs/ahc/qwen3_8b/ahc039.yaml", []),
        (gpu_verifier_main, "configs/gpu_mode/qwen3_8b/trimul.yaml", ["--case-type", "success"]),
    ],
)
def test_real_verifier_requires_program_file(main, config, extra, tmp_path, monkeypatch, capsys):
    for program_args in ([], ["--program-path", str(tmp_path)]):
        monkeypatch.setattr(sys, "argv", ["verifier", "--config", config, *extra, *program_args])
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 2
        assert "--program-path" in capsys.readouterr().err.splitlines()[-1]


def test_real_verifier_problem_id_resolution_supports_canonical_and_task_configs():
    ahc_canonical = ROOT / "configs" / "ahc" / "qwen3_8b" / "ahc039.yaml"
    ahc_task = ROOT / "openevolve_adapted" / "examples" / "ahc" / "configs" / "ahc039.yaml"
    problem_id, resolved_task_config = load_ahc_problem_id(ahc_canonical)
    assert problem_id == "ahc039"
    assert resolved_task_config == ahc_task
    task_problem_id, task_resolved = load_ahc_problem_id(ahc_task)
    assert task_problem_id == "ahc039"
    assert task_resolved == ahc_task

    gpu_canonical = ROOT / "configs" / "gpu_mode" / "qwen3_8b" / "trimul.yaml"
    gpu_task = ROOT / "openevolve_adapted" / "examples" / "gpu_mode" / "configs" / "trimul.yaml"
    problem_id, resolved_task_config = load_gpu_problem_id(gpu_canonical)
    assert problem_id == "trimul"
    assert resolved_task_config == gpu_task
    task_problem_id, task_resolved = load_gpu_problem_id(gpu_task)
    assert task_problem_id == "trimul"
    assert task_resolved == gpu_task


def test_ahc_real_verifier_dry_run_accepts_canonical_config(tmp_path: Path, monkeypatch, capsys):
    program_path = tmp_path / "candidate.cpp"
    program_path.write_text("int main() { return 0; }\n", encoding="utf-8")
    config_path = ROOT / "configs" / "ahc" / "qwen3_8b" / "ahc039.yaml"
    monkeypatch.setattr(
        sys,
        "argv",
        ["verifier", "--config", str(config_path), "--program-path", str(program_path), "--dry-run"],
    )
    assert ahc_verifier_main() == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["problem_id"] == "ahc039"
    assert payload["resolved_task_config"].endswith("ahc039.yaml")
    assert payload["program_path"] == str(program_path)
    assert "preflight" in payload


def test_gpu_real_verifier_dry_run_returns_zero_when_preflight_ok(
    monkeypatch,
    tmp_path: Path,
    capsys,
):
    program_path = tmp_path / "candidate.py"
    program_path.write_text("@triton.jit\ndef kernel():\n    pass\n", encoding="utf-8")
    config_path = ROOT / "configs" / "gpu_mode" / "qwen3_8b" / "trimul.yaml"
    monkeypatch.setattr(
        "openevolve_adapted.examples.gpu_mode.run_real_verifier.preflight_gpu_environment",
        lambda problem_id: {
            "ok": True,
            "problem_id": problem_id,
            "error": None,
            "error_kind": None,
            "lookup_status": "verified",
        },
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "verifier",
            "--config",
            str(config_path),
            "--backend",
            "modal",
            "--gpu-target",
            "h100_compat",
            "--program-path",
            str(program_path),
            "--dry-run",
        ],
    )

    assert gpu_verifier_main() == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["problem_id"] == "trimul"
    assert payload["preflight"]["ok"] is True
    assert payload["environment"]["app_name"] == "discord-bot-runner"


def test_gpu_real_verifier_dry_run_returns_nonzero_when_preflight_fails(
    monkeypatch,
    tmp_path: Path,
    capsys,
):
    program_path = tmp_path / "candidate.py"
    program_path.write_text("@triton.jit\ndef kernel():\n    pass\n", encoding="utf-8")
    config_path = ROOT / "configs" / "gpu_mode" / "qwen3_8b" / "trimul.yaml"
    monkeypatch.setattr(
        "openevolve_adapted.examples.gpu_mode.run_real_verifier.preflight_gpu_environment",
        lambda problem_id: {
            "ok": False,
            "problem_id": problem_id,
            "error": "missing credentials",
            "error_kind": "credentials",
            "lookup_status": "not_attempted",
        },
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "verifier",
            "--config",
            str(config_path),
            "--backend",
            "modal",
            "--gpu-target",
            "h100_compat",
            "--program-path",
            str(program_path),
            "--dry-run",
        ],
    )

    assert gpu_verifier_main() == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["problem_id"] == "trimul"
    assert payload["preflight"]["ok"] is False
    assert payload["preflight"]["error_kind"] == "credentials"


def test_yaml_exporter_allows_gpu_modal_preflight_keys(tmp_path: Path):
    config = tmp_path / "gpu.yaml"
    config.write_text(
        "\n".join(
            [
                "TT_GPU_MODAL_PREFLIGHT: true",
                "TT_GPU_MODAL_APP_NAME: global-app",
                "TT_GPU_MODAL_APP_NAME_TRIMUL: trimul-app",
                "TT_GPU_MODAL_APP_NAME_MLA_DECODE_NVIDIA: mla-app",
                "TT_GPU_VERIFIER_BACKEND: local_hpc",
                "TT_GPU_VERIFIER_TARGET: h200_local",
                "TT_GPU_VERIFIER_CUDA_VISIBLE_DEVICES: '7'",
                "TT_GPU_VERIFIER_ALLOW_SHARED_CUDA: true",
                "TT_GPU_LOCAL_WORKER_TIMEOUT_SECONDS: 540",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        [sys.executable, "scripts/config/yaml_to_shell_exports.py", str(config)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "export TT_GPU_MODAL_PREFLIGHT=True" in result.stdout
    assert "export TT_GPU_MODAL_APP_NAME=global-app" in result.stdout
    assert "export TT_GPU_MODAL_APP_NAME_TRIMUL=trimul-app" in result.stdout
    assert "export TT_GPU_MODAL_APP_NAME_MLA_DECODE_NVIDIA=mla-app" in result.stdout
    assert "export TT_GPU_VERIFIER_BACKEND=local_hpc" in result.stdout
    assert "export TT_GPU_VERIFIER_TARGET=h200_local" in result.stdout
    assert "export TT_GPU_VERIFIER_CUDA_VISIBLE_DEVICES=7" in result.stdout
    assert "export TT_GPU_VERIFIER_ALLOW_SHARED_CUDA=True" in result.stdout
    assert "export TT_GPU_LOCAL_WORKER_TIMEOUT_SECONDS=540" in result.stdout


def test_gpu_active_configs_default_to_local_serial_verifier():
    paths = [
        ROOT / "configs" / "gpu_mode" / "qwen3_8b" / "trimul.yaml",
        ROOT / "configs" / "gpu_mode" / "qwen3_8b" / "mla_decode_nvidia.yaml",
        ROOT / "configs" / "gpu_mode" / "qwen3_8b" / "trimul.yaml",
        ROOT / "configs" / "gpu_mode" / "qwen3_8b" / "mla_decode_nvidia.yaml",
    ]
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert "TT_GPU_MODAL_PREFLIGHT" not in text, path
        assert "TT_GPU_VERIFIER_BACKEND: local_hpc" in text, path
        if "mla_decode_nvidia" in path.name:
            assert "TT_GPU_VERIFIER_TARGET: h200_native" in text, path
        else:
            assert "TT_GPU_VERIFIER_TARGET: h200_local" in text, path
        assert "TT_GPU_LOCAL_WORKER_TIMEOUT_SECONDS: 540" in text, path
        assert "TT_MAX_CONCURRENT_EVALS: 1" in text, path

    task_configs = [
        (
            ROOT
            / "openevolve_adapted"
            / "examples"
            / "gpu_mode"
            / "configs"
            / "trimul.yaml",
            "h200_local",
        ),
        (
            ROOT
            / "openevolve_adapted"
            / "examples"
            / "gpu_mode"
            / "configs"
            / "mla_decode_nvidia.yaml",
            "h200_native",
        ),
    ]
    for path, target in task_configs:
        text = path.read_text(encoding="utf-8")
        assert f"GPU_VERIFIER_TARGET: \"{target}\"" in text, path


def test_run_postrun_benchmarks_success_and_skips(tmp_path: Path):
    program_path = tmp_path / "candidate.py"
    program_path.write_text("def placeholder():\n    return None\n", encoding="utf-8")

    def fake_runner(_program_path: Path, dataset_name: str):
        if dataset_name == "pancreas":
            return 0.12, 0.24
        raise LookupError(f"Dataset loader for {dataset_name} is not frozen yet")

    payload = run_postrun_benchmarks(program_path, ["pancreas", "pbmc"], runner=fake_runner)
    pancreas = payload["datasets"]["pancreas"]
    assert pancreas["status"] == "ok"
    assert pancreas["raw_score"] == 0.12
    assert pancreas["mse_normalized"] == pancreas["mse_normalized_raw"]
    assert pancreas["poisson_normalized"] == pancreas["poisson_normalized_raw"]
    assert "mse_normalized_clamped" in pancreas
    assert "poisson_normalized_clamped" in pancreas
    assert "score" in pancreas
    assert "paper_eligible" in pancreas
    assert payload["datasets"]["pbmc"]["status"] == "error"
    assert payload["datasets"]["pbmc"]["reason"] == "custom_runner_not_supported_for_openproblems_benchmark"


def test_denoising_metric_result_preserves_raw_fields_and_scores_with_clamped_fields():
    baseline = BASELINES["pancreas"]
    mse = baseline["baseline_mse"] - 0.5 * (baseline["baseline_mse"] - baseline["perfect_mse"])
    poisson = baseline["baseline_poisson"] - 0.98 * (
        baseline["baseline_poisson"] - baseline["perfect_poisson"]
    )

    result = build_denoising_metric_result("pancreas", mse, poisson)

    assert result["status"] == "ok"
    assert result["raw_score"] == pytest.approx(mse)
    assert result["mse_normalized"] == pytest.approx(result["mse_normalized_raw"])
    assert result["poisson_normalized"] == pytest.approx(result["poisson_normalized_raw"])
    assert result["mse_normalized_raw"] == pytest.approx(0.5)
    assert result["poisson_normalized_raw"] == pytest.approx(0.98)
    assert result["score"] == pytest.approx(
        (result["mse_normalized_clamped"] + result["poisson_normalized_clamped"]) / 2.0
    )
    assert result["passes_poisson_constraint"] is True
    assert result["paper_eligible"] is True


def test_denoising_metric_result_clamps_worse_than_baseline_scores():
    baseline = BASELINES["pancreas"]
    result = build_denoising_metric_result(
        "pancreas",
        baseline["baseline_mse"] + 1.0,
        baseline["baseline_poisson"] + 1.0,
    )

    assert result["status"] == "ok"
    assert result["mse_normalized_raw"] < 0
    assert result["poisson_normalized_raw"] < 0
    assert result["mse_normalized_clamped"] == 0.0
    assert result["poisson_normalized_clamped"] == 0.0
    assert result["score"] == 0.0
    assert result["paper_eligible"] is False


def test_denoising_metric_result_marks_better_than_perfect_poisson_ineligible():
    baseline = BASELINES["pancreas"]
    result = build_denoising_metric_result(
        "pancreas",
        baseline["baseline_mse"],
        baseline["perfect_poisson"] - 0.01,
    )

    assert result["poisson_normalized_raw"] > 1.0
    assert result["poisson_normalized_clamped"] == 1.0
    assert result["passes_poisson_constraint"] is True
    assert result["paper_eligible"] is False


def test_denoising_metric_result_keeps_metrics_for_poisson_constraint_failure():
    baseline = BASELINES["pancreas"]
    result = build_denoising_metric_result(
        "pancreas",
        baseline["perfect_mse"],
        baseline["baseline_poisson"],
    )

    assert result["status"] == "ok"
    assert result["poisson_normalized_raw"] == pytest.approx(0.0)
    assert result["passes_poisson_constraint"] is False
    assert result["paper_eligible"] is False
    assert result["mse"] == pytest.approx(baseline["perfect_mse"])
    assert result["poisson"] == pytest.approx(baseline["baseline_poisson"])


def test_run_postrun_benchmarks_reports_nonfinite_metrics_with_error_schema(tmp_path: Path):
    program_path = tmp_path / "candidate.py"
    program_path.write_text("def placeholder():\n    return None\n", encoding="utf-8")

    payload = run_postrun_benchmarks(
        program_path,
        ["pancreas"],
        runner=lambda _program_path, _dataset_name: (float("inf"), float("nan")),
    )

    result = payload["datasets"]["pancreas"]
    assert result["dataset"] == "pancreas"
    assert result["status"] == "error"
    assert result["reason"] == "nonfinite_metrics"
    assert result["mse"] is None
    assert result["poisson"] is None
    assert result["mse_repr"] == "inf"
    assert result["poisson_repr"] == "nan"
    json.dumps(result, allow_nan=False)


def test_run_postrun_benchmarks_reports_runner_exception_with_reason(tmp_path: Path):
    program_path = tmp_path / "candidate.py"
    program_path.write_text("def placeholder():\n    return None\n", encoding="utf-8")

    def failing_runner(_program_path: Path, _dataset_name: str):
        raise RuntimeError("runner failed")

    payload = run_postrun_benchmarks(program_path, ["pancreas"], runner=failing_runner)

    result = payload["datasets"]["pancreas"]
    assert result["dataset"] == "pancreas"
    assert result["status"] == "error"
    assert result["reason"] == "exception"
    assert result["error"] == "runner failed"


class _FakeAdata:
    def __init__(self, *, x=None, layers=None, obsm=None, uns=None):
        self.X = x
        self.layers = layers or {}
        self.obsm = obsm or {}
        self.uns = uns or {}

    @property
    def shape(self):
        if self.X is not None:
            return tuple(np.asarray(self.X).shape)
        if "train" in self.obsm:
            return tuple(np.asarray(self.obsm["train"]).shape)
        return (0, 0)

    def write_h5ad(self, path):
        Path(path).write_text("fake h5ad", encoding="utf-8")

    def copy(self):
        copied = _FakeAdata(
            x=None if self.X is None else np.array(self.X, copy=True),
            layers={key: np.array(value, copy=True) for key, value in self.layers.items()},
            obsm={key: np.array(value, copy=True) for key, value in self.obsm.items()},
            uns=dict(self.uns),
        )
        return copied


def _write_denoising_candidate(path: Path, *, invalid: bool = False, omit_poisson: bool = False):
    poisson_fn = "" if omit_poisson else "def evaluate_poisson(train_data, test_data, denoised):\n    return 0.24\n"
    denoise_body = "return np.full_like(np.asarray(X, dtype=float), np.inf)" if invalid else "return np.asarray(X, dtype=float)"
    path.write_text(
        "\n".join(
            [
                "import numpy as np",
                "def magic_denoise(X, random_state=None):",
                f"    {denoise_body}",
                "def evaluate_mse(test_data, denoised):",
                "    return 0.12",
                poisson_fn,
            ]
        ),
        encoding="utf-8",
    )


def _write_resource_manifest(root: Path, dataset: str, **overrides):
    defaults = {
        "pbmc": {
            "dataset_key": "pbmc",
            "canonical_name": "tenx_1k_pbmc",
            "split_seed": 42,
            "split_protocol": "openproblems_denoising_split_data",
        },
        "tabula": {
            "dataset_key": "tabula",
            "canonical_name": "tabula_muris_senis_lung",
            "split_seed": 42,
            "split_protocol": "openproblems_denoising_split_data",
        },
    }[dataset]
    defaults["openproblems_reference_metrics"] = {
        "no_denoise": {"mse": 0.3, "poisson": 0.5},
        "perfect": {"mse": 0.0, "poisson": 0.0},
    }
    payload = {**defaults, **overrides}
    dataset_dir = root / dataset
    dataset_dir.mkdir(parents=True, exist_ok=True)
    (dataset_dir / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")
    (dataset_dir / "adata.h5ad").write_text("placeholder", encoding="utf-8")


def _install_fake_openproblems_loader(monkeypatch, dataset: str, adata: _FakeAdata):
    _install_fake_openproblems_reference_modules(monkeypatch)
    module_name = {
        "pbmc": "openproblems.tasks.denoising.datasets.pbmc",
        "tabula": "openproblems.tasks.denoising.datasets.tabula_muris_senis",
    }[dataset]
    function_name = {
        "pbmc": "pbmc",
        "tabula": "tabula_muris_senis_lung_random",
    }[dataset]
    module = ModuleType(module_name)
    calls = []

    def _loader(*, test=False):
        calls.append({"test": test})
        return adata

    setattr(module, function_name, _loader)
    monkeypatch.setitem(sys.modules, module_name, module)
    return calls


def _install_fake_openproblems_reference_modules(monkeypatch):
    baseline_module = ModuleType("openproblems.tasks.denoising.methods.baseline")
    mse_module = ModuleType("openproblems.tasks.denoising.metrics.mse")
    poisson_module = ModuleType("openproblems.tasks.denoising.metrics.poisson")

    def _with_denoised(adata, value):
        adata.obsm["denoised"] = np.asarray(value, dtype=float)
        return adata

    def no_denoising(adata):
        return _with_denoised(adata, np.asarray(adata.obsm["train"], dtype=float))

    def perfect_denoising(adata):
        return _with_denoised(adata, np.zeros_like(np.asarray(adata.obsm["train"], dtype=float)))

    def mse(adata):
        denoised = np.asarray(adata.obsm["denoised"], dtype=float)
        if np.allclose(denoised, 0.0):
            return 0.0
        if np.allclose(denoised, np.asarray(adata.obsm["train"], dtype=float)):
            return 0.3
        return 0.12

    def poisson(adata):
        denoised = np.asarray(adata.obsm["denoised"], dtype=float)
        if np.allclose(denoised, 0.0):
            return 0.0
        if np.allclose(denoised, np.asarray(adata.obsm["train"], dtype=float)):
            return 0.5
        return 0.24

    baseline_module.no_denoising = no_denoising
    baseline_module.perfect_denoising = perfect_denoising
    mse_module.mse = mse
    poisson_module.poisson = poisson
    monkeypatch.setitem(sys.modules, "openproblems.tasks.denoising.methods.baseline", baseline_module)
    monkeypatch.setitem(sys.modules, "openproblems.tasks.denoising.metrics.mse", mse_module)
    monkeypatch.setitem(sys.modules, "openproblems.tasks.denoising.metrics.poisson", poisson_module)


def _patch_postrun_openproblems_metrics(monkeypatch, *, mse: float = 0.12, poisson: float = 0.24):
    monkeypatch.setattr(denoising_postrun, "_compute_openproblems_metrics", lambda _dataset, _adata: (mse, poisson))


def _write_fake_denoising_bio_modules(root: Path):
    (root / "openproblems" / "tasks" / "denoising" / "datasets").mkdir(parents=True)
    (root / "openproblems" / "tasks" / "denoising" / "methods").mkdir(parents=True)
    (root / "openproblems" / "tasks" / "denoising" / "metrics").mkdir(parents=True)
    for init_path in [
        root / "openproblems" / "__init__.py",
        root / "openproblems" / "tasks" / "__init__.py",
        root / "openproblems" / "tasks" / "denoising" / "__init__.py",
        root / "openproblems" / "tasks" / "denoising" / "datasets" / "__init__.py",
        root / "openproblems" / "tasks" / "denoising" / "methods" / "__init__.py",
        root / "openproblems" / "tasks" / "denoising" / "metrics" / "__init__.py",
    ]:
        init_path.write_text("", encoding="utf-8")
    (root / "openproblems" / "tasks" / "denoising" / "datasets" / "utils.py").write_text(
        "def split_data(adata, seed=42):\n"
        "    adata.obsm['train'] = adata.X\n"
        "    adata.obsm['test'] = adata.X\n"
        "    return adata\n",
        encoding="utf-8",
    )
    (root / "anndata.py").write_text(
        "import numpy as np\n"
        "class Adata:\n"
        "    def __init__(self):\n"
        "        self.X = None\n"
        "        self.layers = {}\n"
        "        self.obsm = {'train': np.array([[10.0, 2.0]]), 'test': np.array([[1.0, 1.0]])}\n"
        "        self.uns = {'dataset_id': 'openproblems_v1/tenx_1k_pbmc'}\n"
        "def read_h5ad(path):\n"
        "    print('native-like stdout noise from fake anndata')\n"
        "    return Adata()\n",
        encoding="utf-8",
    )
    (root / "openproblems" / "tasks" / "denoising" / "methods" / "baseline.py").write_text(
        "import numpy as np\n"
        "def no_denoising(adata):\n"
        "    adata.obsm['denoised'] = np.asarray(adata.obsm['train'], dtype=float)\n"
        "    return adata\n"
        "def perfect_denoising(adata):\n"
        "    adata.obsm['denoised'] = np.zeros_like(np.asarray(adata.obsm['train'], dtype=float))\n"
        "    return adata\n",
        encoding="utf-8",
    )
    (root / "openproblems" / "tasks" / "denoising" / "metrics" / "mse.py").write_text(
        "import numpy as np\n"
        "def mse(adata):\n"
        "    denoised = np.asarray(adata.obsm['denoised'], dtype=float)\n"
        "    if np.allclose(denoised, 0.0):\n"
        "        return 0.0\n"
        "    if np.allclose(denoised, np.asarray(adata.obsm['train'], dtype=float)):\n"
        "        return 0.3\n"
        "    return 0.12\n",
        encoding="utf-8",
    )
    (root / "openproblems" / "tasks" / "denoising" / "metrics" / "poisson.py").write_text(
        "import numpy as np\n"
        "def poisson(adata):\n"
        "    denoised = np.asarray(adata.obsm['denoised'], dtype=float)\n"
        "    if np.allclose(denoised, 0.0):\n"
        "        return 0.0\n"
        "    if np.allclose(denoised, np.asarray(adata.obsm['train'], dtype=float)):\n"
        "        return 0.5\n"
        "    return 0.24\n",
        encoding="utf-8",
    )
    (root / "scprep.py").write_text(
        "import numpy as np\n"
        "class utils:\n"
        "    @staticmethod\n"
        "    def toarray(value):\n"
        "        return np.asarray(value)\n",
        encoding="utf-8",
    )


def test_denoising_prepare_openproblems_freezes_resources_and_manifest(monkeypatch, tmp_path: Path):
    fake = _FakeAdata(x=np.array([[10.0, 2.0]]), uns={})
    calls = _install_fake_openproblems_loader(monkeypatch, "pbmc", fake)

    def fake_split(adata, seed):
        assert seed == 42
        adata.obsm["train"] = np.array([[10.0, 2.0]])
        adata.obsm["test"] = np.array([[1.0, 1.0]])
        return adata

    monkeypatch.setattr(denoising_prepare, "_split_data", fake_split)

    payload = denoising_prepare.prepare_resources(
        source="openproblems",
        data_root=tmp_path / "frozen",
        datasets=["pbmc"],
    )

    row = payload["datasets"]["pbmc"]
    assert row["status"] == "ok", row
    assert calls == [{"test": False}]
    assert Path(row["resource_path"]).exists()
    manifest = json.loads(Path(row["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest["dataset_key"] == "pbmc"
    assert manifest["canonical_name"] == "tenx_1k_pbmc"
    assert manifest["split_seed"] == 42
    assert manifest["split_protocol"] == "openproblems_denoising_split_data"
    assert manifest["openproblems_reference_metrics"]["no_denoise"]["mse"] == pytest.approx(0.3)
    assert manifest["openproblems_reference_metrics"]["perfect"]["poisson"] == pytest.approx(0.0)
    assert manifest["preparation"]["source"] == "openproblems"
    assert manifest["preparation"]["source_loader"] == "openproblems.tasks.denoising.datasets.pbmc:pbmc"
    assert manifest["preparation"]["split_input_layer"] == "X"


def test_denoising_prepare_preserves_precomputed_obsm_and_rejects_dataset_id_mismatch(
    monkeypatch,
    tmp_path: Path,
):
    ok_adata = _FakeAdata(
        obsm={"train": np.array([[10.0]]), "test": np.array([[1.0]])},
        uns={},
    )
    _install_fake_openproblems_loader(monkeypatch, "tabula", ok_adata)
    split_called = False

    def fail_split(_adata, seed):
        nonlocal split_called
        split_called = True
        raise AssertionError("precomputed obsm should not be split")

    monkeypatch.setattr(denoising_prepare, "_split_data", fail_split)
    ok_payload = denoising_prepare.prepare_resources(
        source="openproblems",
        data_root=tmp_path / "ok",
        datasets=["tabula"],
    )
    assert ok_payload["datasets"]["tabula"]["status"] == "ok"
    manifest = json.loads(Path(ok_payload["datasets"]["tabula"]["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest["preparation"]["split_input_layer"] == "precomputed_obsm"
    assert split_called is False

    bad_adata = _FakeAdata(
        obsm={"train": np.array([[10.0]]), "test": np.array([[1.0]])},
        uns={"dataset_id": "openproblems_v1/wrong_tabula"},
    )
    _install_fake_openproblems_loader(monkeypatch, "tabula", bad_adata)
    bad_payload = denoising_prepare.prepare_resources(
        source="openproblems",
        data_root=tmp_path / "bad",
        datasets=["tabula"],
    )
    row = bad_payload["datasets"]["tabula"]
    assert row["status"] == "error"
    assert row["reason"] == "canonical_name_mismatch"


def test_denoising_prepare_input_h5ad_and_missing_layer(monkeypatch, tmp_path: Path):
    _install_fake_openproblems_reference_modules(monkeypatch)
    source_path = tmp_path / "input.h5ad"
    source_path.write_text("placeholder", encoding="utf-8")
    fake = _FakeAdata(x=None, layers={"counts": np.array([[10.0, 2.0]])}, uns={})

    def fake_split(adata, seed):
        assert seed == 42
        adata.obsm["train"] = np.array([[10.0, 2.0]])
        adata.obsm["test"] = np.array([[1.0, 1.0]])
        return adata

    monkeypatch.setattr(denoising_prepare, "_read_h5ad", lambda path: fake)
    monkeypatch.setattr(denoising_prepare, "_split_data", fake_split)
    payload = denoising_prepare.prepare_resources(
        source="input-h5ad",
        data_root=tmp_path / "frozen",
        datasets=["pbmc"],
        input_h5ads={"pbmc": source_path},
    )
    row = payload["datasets"]["pbmc"]
    assert row["status"] == "ok"
    manifest = json.loads(Path(row["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest["preparation"]["source"] == "input-h5ad"
    assert manifest["preparation"]["split_input_layer"] == "counts_to_X"

    monkeypatch.setattr(denoising_prepare, "_read_h5ad", lambda path: _FakeAdata(x=None, layers={}, uns={}))
    missing = denoising_prepare.prepare_resources(
        source="input-h5ad",
        data_root=tmp_path / "missing",
        datasets=["pbmc"],
        input_h5ads={"pbmc": source_path},
    )["datasets"]["pbmc"]
    assert missing["status"] == "error"
    assert missing["reason"] == "missing_data_layer"


def test_denoising_prepare_cli_writes_summary_before_nonzero(monkeypatch, tmp_path: Path, capsys):
    output_path = tmp_path / "missing_parent" / "summary.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_resources",
            "--source",
            "input-h5ad",
            "--data-root",
            str(tmp_path / "frozen"),
            "--datasets",
            "pbmc",
            "--output",
            str(output_path),
        ],
    )

    assert denoising_prepare.main() == 1
    stdout_payload = json.loads(capsys.readouterr().out)
    file_payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert stdout_payload == file_payload
    assert stdout_payload["datasets"]["pbmc"]["reason"] == "missing_input_h5ad"


def test_denoising_prepare_cli_missing_source_returns_json(monkeypatch, tmp_path: Path, capsys):
    output_path = tmp_path / "summary.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_resources",
            "--data-root",
            str(tmp_path / "frozen"),
            "--output",
            str(output_path),
        ],
    )

    assert denoising_prepare.main() == 1
    stdout_payload = json.loads(capsys.readouterr().out)
    file_payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert stdout_payload == file_payload
    assert stdout_payload["status"] == "error"
    assert stdout_payload["reason"] == "missing_required_argument"
    assert "--source" in stdout_payload["error"]


def test_denoising_prepare_refuses_overwrite_without_force(monkeypatch, tmp_path: Path):
    data_root = tmp_path / "frozen"
    _install_fake_openproblems_loader(monkeypatch, "pbmc", _FakeAdata(obsm={"train": np.array([[1.0]]), "test": np.array([[1.0]])}))
    first = denoising_prepare.prepare_resources(source="openproblems", data_root=data_root, datasets=["pbmc"])
    assert first["datasets"]["pbmc"]["status"] == "ok"

    second = denoising_prepare.prepare_resources(source="openproblems", data_root=data_root, datasets=["pbmc"])
    assert second["datasets"]["pbmc"]["status"] == "error"
    assert second["datasets"]["pbmc"]["reason"] == "resource_exists"

    forced = denoising_prepare.prepare_resources(source="openproblems", data_root=data_root, datasets=["pbmc"], force=True)
    assert forced["datasets"]["pbmc"]["status"] == "ok"


def test_denoising_frozen_pbmc_uses_precomputed_obsm_and_metadata(monkeypatch, tmp_path: Path):
    program_path = tmp_path / "candidate.py"
    _write_denoising_candidate(program_path)
    _patch_postrun_openproblems_metrics(monkeypatch, mse=0.12, poisson=0.24)
    monkeypatch.setitem(
        denoising_postrun.BASELINES,
        "pbmc",
        {
            "baseline_mse": 999.0,
            "baseline_poisson": 999.0,
            "perfect_mse": 998.0,
            "perfect_poisson": 998.0,
        },
    )
    data_root = tmp_path / "resources"
    _write_resource_manifest(data_root, "pbmc")
    fake = _FakeAdata(
        obsm={
            "train": np.array([[10.0, 2.0], [3.0, 1.0]]),
            "test": np.array([[1.0, 1.0], [2.0, 2.0]]),
        },
        uns={"dataset_id": "openproblems_v1/tenx_1k_pbmc", "dataset_name": "wrong name"},
    )
    split_called = False

    def fail_split(_adata, seed):
        nonlocal split_called
        split_called = True
        raise AssertionError("precomputed obsm path must not call split_data")

    monkeypatch.setattr(denoising_postrun, "_read_h5ad", lambda path: fake)
    monkeypatch.setattr(denoising_postrun, "_split_data", fail_split)
    monkeypatch.setattr(denoising_postrun, "_to_array", lambda value: np.asarray(value))

    payload = run_postrun_benchmarks(program_path, ["pbmc"], data_root=data_root)

    row = payload["datasets"]["pbmc"]
    assert row["status"] == "ok", row
    assert row["schema_version"] == "denoising_openproblems_benchmark_v1"
    assert row["score_source"] == "openproblems_reference_metrics"
    assert row["openproblems_benchmark_aligned"] is True
    assert row["mse_normalized"] == pytest.approx((0.3 - 0.12) / 0.3)
    assert row["poisson_normalized"] == pytest.approx((0.5 - 0.24) / 0.5)
    assert row["score"] == pytest.approx((row["mse_normalized"] + row["poisson_normalized"]) / 2.0)
    for absent in (
        "raw_score",
        "mse_normalized_raw",
        "poisson_normalized_raw",
        "mse_normalized_clamped",
        "poisson_normalized_clamped",
        "paper_eligible",
        "passes_poisson_constraint",
    ):
        assert absent not in row
    metadata = row["resource_metadata"]
    assert metadata["resource_kind"] == "frozen_h5ad"
    assert metadata["canonical_name"] == "tenx_1k_pbmc"
    assert metadata["split_seed"] == 42
    assert metadata["split_protocol"] == "openproblems_denoising_split_data"
    assert metadata["split_input_layer"] == "precomputed_obsm"
    assert metadata["ann_data_identity_status"] == "dataset_id_matched"
    assert split_called is False


def test_denoising_frozen_pbmc_invokes_magic_for_openproblems_benchmark_without_random_state(
    monkeypatch,
    tmp_path: Path,
):
    program_path = tmp_path / "candidate.py"
    program_path.write_text(
        "\n".join(
            [
                "import numpy as np",
                "def magic_denoise(X, verbose=False, random_state='unset'):",
                "    assert verbose is False",
                "    assert random_state == 'unset'",
                "    return np.asarray(X, dtype=float)",
            ]
        ),
        encoding="utf-8",
    )
    _patch_postrun_openproblems_metrics(monkeypatch)
    data_root = tmp_path / "resources"
    _write_resource_manifest(data_root, "pbmc")
    fake = _FakeAdata(
        obsm={
            "train": np.array([[10.0, 2.0]]),
            "test": np.array([[1.0, 1.0]]),
        },
        uns={"dataset_id": "openproblems_v1/tenx_1k_pbmc"},
    )
    monkeypatch.setattr(denoising_postrun, "_read_h5ad", lambda path: fake)
    monkeypatch.setattr(denoising_postrun, "_to_array", lambda value: np.asarray(value))

    row = run_postrun_benchmarks(program_path, ["pbmc"], data_root=data_root)["datasets"]["pbmc"]

    assert row["status"] == "ok", row


def test_denoising_frozen_loader_copies_manifest_preparation_metadata(monkeypatch, tmp_path: Path):
    program_path = tmp_path / "candidate.py"
    _write_denoising_candidate(program_path)
    _patch_postrun_openproblems_metrics(monkeypatch)
    data_root = tmp_path / "resources"
    _write_resource_manifest(
        data_root,
        "pbmc",
        preparation={
            "source": "openproblems",
            "source_loader": "openproblems.tasks.denoising.datasets.pbmc:pbmc",
            "source_shape": [1087, 15099],
            "split_input_layer": "X",
        },
    )
    fake = _FakeAdata(
        obsm={
            "train": np.array([[10.0, 2.0]]),
            "test": np.array([[1.0, 1.0]]),
        },
        uns={"dataset_id": "openproblems_v1/tenx_1k_pbmc"},
    )
    monkeypatch.setattr(denoising_postrun, "_read_h5ad", lambda path: fake)
    monkeypatch.setattr(denoising_postrun, "_to_array", lambda value: np.asarray(value))

    row = run_postrun_benchmarks(program_path, ["pbmc"], data_root=data_root)["datasets"]["pbmc"]

    assert row["status"] == "ok"
    metadata = row["resource_metadata"]
    assert metadata["split_input_layer"] == "precomputed_obsm"
    assert metadata["preparation"]["split_input_layer"] == "X"
    assert metadata["preparation"]["source_loader"] == "openproblems.tasks.denoising.datasets.pbmc:pbmc"


def test_denoising_frozen_openproblems_benchmark_requires_precomputed_obsm_instead_of_x_split(monkeypatch, tmp_path: Path):
    program_path = tmp_path / "candidate.py"
    _write_denoising_candidate(program_path)
    data_root = tmp_path / "resources"
    _write_resource_manifest(data_root, "pbmc")
    fake = _FakeAdata(
        x=np.array([[10.0, 2.0]]),
        uns={"dataset_name": "1k PBMCs"},
    )
    monkeypatch.setattr(denoising_postrun, "_read_h5ad", lambda path: fake)

    row = run_postrun_benchmarks(program_path, ["pbmc"], data_root=data_root)["datasets"]["pbmc"]

    assert row["status"] == "error"
    assert row["reason"] == "missing_precomputed_split"


def test_denoising_frozen_openproblems_benchmark_requires_precomputed_obsm_instead_of_counts_fallback(monkeypatch, tmp_path: Path):
    program_path = tmp_path / "candidate.py"
    _write_denoising_candidate(program_path)
    data_root = tmp_path / "resources"
    _write_resource_manifest(data_root, "tabula")
    counts = np.array([[10.0, 2.0]])
    fake = _FakeAdata(
        x=None,
        layers={"counts": counts},
        uns={"dataset_name": "unexpected tabula label"},
    )

    monkeypatch.setattr(denoising_postrun, "_read_h5ad", lambda path: fake)

    row = run_postrun_benchmarks(program_path, ["tabula"], data_root=data_root)["datasets"]["tabula"]

    assert row["status"] == "error"
    assert row["reason"] == "missing_precomputed_split"


@pytest.mark.parametrize(
    ("dataset", "manifest_overrides", "expected_reason", "expected_fields"),
    [
        (
            "pbmc",
            {"canonical_name": "wrong_pbmc"},
            "canonical_name_mismatch",
            {"manifest_path", "expected_canonical_name", "actual_value", "identity_source"},
        ),
        (
            "pbmc",
            {"split_seed": 99},
            "split_protocol_mismatch",
            {
                "manifest_path",
                "expected_split_seed",
                "actual_split_seed",
                "expected_split_protocol",
                "actual_split_protocol",
            },
        ),
    ],
)
def test_denoising_frozen_manifest_errors_include_locator_fields(
    monkeypatch,
    tmp_path: Path,
    dataset: str,
    manifest_overrides: dict,
    expected_reason: str,
    expected_fields: set[str],
):
    program_path = tmp_path / "candidate.py"
    _write_denoising_candidate(program_path)
    data_root = tmp_path / "resources"
    _write_resource_manifest(data_root, dataset, **manifest_overrides)
    monkeypatch.setattr(
        denoising_postrun,
        "_read_h5ad",
        lambda path: _FakeAdata(obsm={"train": np.array([[10.0]]), "test": np.array([[1.0]])}),
    )

    row = run_postrun_benchmarks(program_path, [dataset], data_root=data_root)["datasets"][dataset]

    assert row["status"] == "error"
    assert row["reason"] == expected_reason
    assert expected_fields.issubset(row)


@pytest.mark.parametrize(
    ("reference_override", "expected_reason"),
    [
        (None, "missing_openproblems_reference_metrics"),
        (
            {
                "no_denoise": {"mse": 0.0, "poisson": 0.5},
                "perfect": {"mse": 0.0, "poisson": 0.0},
            },
            "invalid_openproblems_reference_metrics",
        ),
    ],
)
def test_denoising_frozen_openproblems_benchmark_requires_valid_manifest_reference_metrics(
    monkeypatch,
    tmp_path: Path,
    reference_override,
    expected_reason: str,
):
    program_path = tmp_path / "candidate.py"
    _write_denoising_candidate(program_path)
    data_root = tmp_path / "resources"
    _write_resource_manifest(data_root, "pbmc", openproblems_reference_metrics=reference_override)
    fake = _FakeAdata(
        obsm={"train": np.array([[10.0]]), "test": np.array([[1.0]])},
        uns={"dataset_id": "openproblems_v1/tenx_1k_pbmc"},
    )
    monkeypatch.setattr(denoising_postrun, "_read_h5ad", lambda path: fake)

    row = run_postrun_benchmarks(program_path, ["pbmc"], data_root=data_root)["datasets"]["pbmc"]

    assert row["status"] == "error"
    assert row["reason"] == expected_reason
    assert "manifest_path" in row


def test_denoising_frozen_dataset_id_mismatch_is_canonical_error(monkeypatch, tmp_path: Path):
    program_path = tmp_path / "candidate.py"
    _write_denoising_candidate(program_path)
    data_root = tmp_path / "resources"
    _write_resource_manifest(data_root, "pbmc")
    fake = _FakeAdata(
        obsm={"train": np.array([[10.0]]), "test": np.array([[1.0]])},
        uns={"dataset_id": "openproblems_v1/tenx_5k_pbmc"},
    )
    monkeypatch.setattr(denoising_postrun, "_read_h5ad", lambda path: fake)

    row = run_postrun_benchmarks(program_path, ["pbmc"], data_root=data_root)["datasets"]["pbmc"]

    assert row["status"] == "error"
    assert row["reason"] == "canonical_name_mismatch"
    assert row["identity_source"] == "adata.uns.dataset_id"
    assert row["expected_canonical_name"] == "tenx_1k_pbmc"
    assert row["actual_value"] == "openproblems_v1/tenx_5k_pbmc"


def test_denoising_frozen_missing_manifest_and_missing_resource_errors(tmp_path: Path):
    program_path = tmp_path / "candidate.py"
    _write_denoising_candidate(program_path)
    data_root = tmp_path / "resources"
    (data_root / "pbmc").mkdir(parents=True)
    (data_root / "pbmc" / "adata.h5ad").write_text("placeholder", encoding="utf-8")

    missing_manifest = run_postrun_benchmarks(program_path, ["pbmc"], data_root=data_root)["datasets"]["pbmc"]
    assert missing_manifest["status"] == "error"
    assert missing_manifest["reason"] == "missing_resource_manifest"
    assert "expected_manifest_path" in missing_manifest

    missing_resource = run_postrun_benchmarks(
        program_path,
        ["tabula"],
        data_root=data_root,
        allow_missing_datasets=False,
    )["datasets"]["tabula"]
    assert missing_resource["status"] == "error"
    assert missing_resource["reason"] == "missing_frozen_resource"
    assert "expected_resource_path" in missing_resource

    skipped = run_postrun_benchmarks(program_path, ["tabula"], data_root=data_root)["datasets"]["tabula"]
    assert skipped["status"] == "skipped"


def test_denoising_missing_openproblems_data_root_can_be_strict_error(tmp_path: Path):
    program_path = tmp_path / "candidate.py"
    _write_denoising_candidate(program_path)

    row = run_postrun_benchmarks(
        program_path,
        ["pbmc"],
        allow_missing_datasets=False,
    )["datasets"]["pbmc"]

    assert row["status"] == "error"
    assert row["reason"] == "missing_frozen_resource"
    assert row["expected_resource_path"] == "<data_root>/pbmc/adata.h5ad"


def test_denoising_frozen_missing_data_layer_error_has_resource_path(monkeypatch, tmp_path: Path):
    program_path = tmp_path / "candidate.py"
    _write_denoising_candidate(program_path)
    data_root = tmp_path / "resources"
    _write_resource_manifest(data_root, "pbmc")
    fake = _FakeAdata(x=None, layers={}, uns={"dataset_id": "openproblems_v1/tenx_1k_pbmc"})
    monkeypatch.setattr(denoising_postrun, "_read_h5ad", lambda path: fake)

    row = run_postrun_benchmarks(program_path, ["pbmc"], data_root=data_root)["datasets"]["pbmc"]

    assert row["status"] == "error"
    assert row["reason"] == "missing_precomputed_split"
    assert "resource_path" in row


def test_denoising_custom_runner_bypasses_resource_discovery(tmp_path: Path):
    program_path = tmp_path / "candidate.py"
    _write_denoising_candidate(program_path)

    row = run_postrun_benchmarks(
        program_path,
        ["pbmc"],
        runner=lambda _program_path, _dataset_name: (0.12, 0.24),
        data_root=tmp_path / "missing",
        allow_missing_datasets=False,
    )["datasets"]["pbmc"]

    assert row["status"] == "error"
    assert row["reason"] == "custom_runner_not_supported_for_openproblems_benchmark"
    assert row["openproblems_benchmark_aligned"] is False
    assert "resource_metadata" not in row


def test_denoising_default_runner_still_returns_tuple(tmp_path: Path, monkeypatch):
    program_path = tmp_path / "candidate.py"
    program_path.write_text(
        "\n".join(
            [
                "def magic_denoise(X, random_state=None):",
                "    return X",
                "def run_denoising_eval(fn, dataset_name='pancreas', seed=42):",
                "    return (0.12, 0.24)",
            ]
        ),
        encoding="utf-8",
    )

    result = denoising_postrun._default_runner(program_path, "pancreas")

    assert result == (0.12, 0.24)


def test_denoising_frozen_pancreas_does_not_require_manifest(monkeypatch, tmp_path: Path):
    program_path = tmp_path / "candidate.py"
    _write_denoising_candidate(program_path)
    data_root = tmp_path / "resources"
    (data_root / "pancreas").mkdir(parents=True)
    (data_root / "pancreas" / "adata.h5ad").write_text("placeholder", encoding="utf-8")
    fake = _FakeAdata(obsm={"train": np.array([[10.0]]), "test": np.array([[1.0]])})
    monkeypatch.setattr(denoising_postrun, "_read_h5ad", lambda path: fake)
    monkeypatch.setattr(denoising_postrun, "_to_array", lambda value: np.asarray(value))

    row = run_postrun_benchmarks(program_path, ["pancreas"], data_root=data_root)["datasets"]["pancreas"]

    assert row["status"] == "ok"
    assert row["resource_metadata"]["resource_kind"] == "frozen_h5ad"
    assert row["resource_metadata"]["ann_data_identity_status"] == "not_applicable"


def test_denoising_frozen_invalid_output_and_missing_callable_errors(monkeypatch, tmp_path: Path):
    data_root = tmp_path / "resources"
    _write_resource_manifest(data_root, "pbmc")
    fake = _FakeAdata(
        obsm={"train": np.array([[10.0]]), "test": np.array([[1.0]])},
        uns={"dataset_id": "openproblems_v1/tenx_1k_pbmc"},
    )
    monkeypatch.setattr(denoising_postrun, "_read_h5ad", lambda path: fake)
    monkeypatch.setattr(denoising_postrun, "_to_array", lambda value: np.asarray(value))
    _patch_postrun_openproblems_metrics(monkeypatch, mse=float("inf"), poisson=float("nan"))

    invalid_program = tmp_path / "invalid.py"
    _write_denoising_candidate(invalid_program, invalid=True)
    invalid_row = run_postrun_benchmarks(invalid_program, ["pbmc"], data_root=data_root)["datasets"]["pbmc"]
    assert invalid_row["status"] == "error"
    assert invalid_row["reason"] == "nonfinite_metrics"

    _patch_postrun_openproblems_metrics(monkeypatch)
    only_magic_program = tmp_path / "only_magic.py"
    only_magic_program.write_text(
        "import numpy as np\n"
        "def magic_denoise(X):\n"
        "    return np.asarray(X, dtype=float)\n",
        encoding="utf-8",
    )
    only_magic_row = run_postrun_benchmarks(
        only_magic_program,
        ["pbmc"],
        data_root=data_root,
    )["datasets"]["pbmc"]
    assert only_magic_row["status"] == "ok"


def test_denoising_subprocess_frozen_pbmc_uses_result_file_and_tolerates_stdout_noise(
    monkeypatch,
    tmp_path: Path,
):
    fake_modules = tmp_path / "fake_modules"
    fake_modules.mkdir()
    _write_fake_denoising_bio_modules(fake_modules)
    monkeypatch.setenv(
        "PYTHONPATH",
        str(fake_modules) + os.pathsep + os.environ.get("PYTHONPATH", ""),
    )
    program_path = tmp_path / "candidate.py"
    program_path.write_text(
        "\n".join(
            [
                "import numpy as np",
                "print('candidate import stdout noise')",
                "def magic_denoise(X, random_state=None):",
                "    print('magic stdout noise')",
                "    return np.asarray(X, dtype=float)",
                "def evaluate_mse(test_data, denoised):",
                "    print('mse stdout noise')",
                "    return 0.12",
                "def evaluate_poisson(train_data, test_data, denoised):",
                "    print('poisson stdout noise')",
                "    return 0.24",
            ]
        ),
        encoding="utf-8",
    )
    data_root = tmp_path / "resources"
    _write_resource_manifest(data_root, "pbmc")

    row = run_postrun_benchmarks(
        program_path,
        ["pbmc"],
        data_root=data_root,
        use_subprocess=True,
        python_executable=sys.executable,
    )["datasets"]["pbmc"]

    assert row["status"] == "ok"
    assert row["resource_metadata"]["resource_kind"] == "frozen_h5ad"
    assert row["resource_metadata"]["split_input_layer"] == "precomputed_obsm"
    assert "captured_stdout_tail" not in row


def test_denoising_subprocess_matches_in_process_pancreas_shape(tmp_path: Path):
    program_path = tmp_path / "candidate.py"
    program_path.write_text(
        "\n".join(
            [
                "def magic_denoise(X, random_state=None):",
                "    return X",
                "def run_denoising_eval(fn, dataset_name='pancreas', seed=42):",
                "    return (0.12, 0.24)",
            ]
        ),
        encoding="utf-8",
    )

    in_process = run_postrun_benchmarks(program_path, ["pancreas"])["datasets"]["pancreas"]
    subprocess_row = run_postrun_benchmarks(
        program_path,
        ["pancreas"],
        use_subprocess=True,
        python_executable=sys.executable,
    )["datasets"]["pancreas"]

    assert subprocess_row["status"] == in_process["status"] == "ok", subprocess_row
    assert subprocess_row["raw_score"] == in_process["raw_score"]
    assert subprocess_row["resource_metadata"] == in_process["resource_metadata"]


def test_denoising_subprocess_resource_error_is_worker_result(tmp_path: Path):
    program_path = tmp_path / "candidate.py"
    _write_denoising_candidate(program_path)
    data_root = tmp_path / "resources"
    (data_root / "pbmc").mkdir(parents=True)
    (data_root / "pbmc" / "adata.h5ad").write_text("placeholder", encoding="utf-8")

    row = run_postrun_benchmarks(
        program_path,
        ["pbmc"],
        data_root=data_root,
        use_subprocess=True,
        python_executable=sys.executable,
    )["datasets"]["pbmc"]

    assert row["status"] == "error"
    assert row["reason"] == "missing_resource_manifest"
    assert "subprocess_returncode" not in row


def test_denoising_subprocess_custom_runner_bypasses_subprocess(tmp_path: Path):
    program_path = tmp_path / "candidate.py"
    _write_denoising_candidate(program_path)

    row = run_postrun_benchmarks(
        program_path,
        ["pbmc"],
        runner=lambda _program_path, _dataset_name: (0.12, 0.24),
        use_subprocess=True,
    )["datasets"]["pbmc"]

    assert row["status"] == "error"
    assert row["reason"] == "custom_runner_not_supported_for_openproblems_benchmark"
    assert "resource_metadata" not in row


def test_denoising_subprocess_missing_python(monkeypatch, tmp_path: Path):
    program_path = tmp_path / "candidate.py"
    _write_denoising_candidate(program_path)
    monkeypatch.delenv("DENOISING_PYTHON", raising=False)

    row = run_postrun_benchmarks(
        program_path,
        ["pancreas"],
        use_subprocess=True,
    )["datasets"]["pancreas"]

    assert row["status"] == "error"
    assert row["reason"] == "missing_denoising_python"


def test_denoising_postrun_cli_strict_missing_openproblems_resources_writes_output_before_nonzero(
    monkeypatch,
    tmp_path: Path,
    capsys,
):
    program_path = tmp_path / "candidate.py"
    _write_denoising_candidate(program_path)
    output_path = tmp_path / "missing_parent" / "postrun.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "postrun_benchmarks",
            "--program-path",
            str(program_path),
            "--datasets",
            "pbmc",
            "--data-root",
            str(tmp_path / "missing_resources"),
            "--strict-openproblems-resources",
            "--output",
            str(output_path),
        ],
    )

    assert denoising_postrun.main() == 1
    stdout_payload = json.loads(capsys.readouterr().out)
    file_payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert stdout_payload == file_payload
    assert file_payload["datasets"]["pbmc"]["status"] == "error"
    assert file_payload["datasets"]["pbmc"]["reason"] == "missing_frozen_resource"


def test_denoising_postrun_cli_require_openproblems_benchmark_fails_skipped_rows(
    monkeypatch,
    tmp_path: Path,
    capsys,
):
    program_path = tmp_path / "candidate.py"
    _write_denoising_candidate(program_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "postrun_benchmarks",
            "--program-path",
            str(program_path),
            "--datasets",
            "pbmc",
            "--require-openproblems-benchmark",
        ],
    )

    assert denoising_postrun.main() == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["datasets"]["pbmc"]["status"] == "skipped"


def test_denoising_postrun_cli_passes_subprocess_and_resource_flags(monkeypatch, tmp_path: Path, capsys):
    program_path = tmp_path / "candidate.py"
    _write_denoising_candidate(program_path)
    observed = {}

    def fake_run(program_path_arg, datasets, **kwargs):
        observed["program_path"] = program_path_arg
        observed["datasets"] = list(datasets)
        observed.update(kwargs)
        return {
            "program_path": str(program_path_arg),
            "datasets": {
                "pbmc": {
                    "dataset": "pbmc",
                    "status": "ok",
                    "openproblems_benchmark_aligned": True,
                }
            },
        }

    monkeypatch.setattr(denoising_postrun, "run_postrun_benchmarks", fake_run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "postrun_benchmarks",
            "--program-path",
            str(program_path),
            "--datasets",
            "pbmc",
            "--data-root",
            str(tmp_path / "resources"),
            "--strict-openproblems-resources",
            "--use-subprocess",
            "--python-executable",
            sys.executable,
            "--subprocess-timeout-s",
            "123",
            "--require-openproblems-benchmark",
        ],
    )

    assert denoising_postrun.main() == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["datasets"]["pbmc"]["openproblems_benchmark_aligned"] is True
    assert observed["datasets"] == ["pbmc"]
    assert observed["data_root"] == tmp_path / "resources"
    assert observed["allow_missing_datasets"] is False
    assert observed["use_subprocess"] is True
    assert observed["python_executable"] == sys.executable
    assert observed["subprocess_timeout_s"] == 123


def test_denoising_subprocess_preserves_valid_result_with_nonzero_returncode(monkeypatch, tmp_path: Path):
    program_path = tmp_path / "candidate.py"
    _write_denoising_candidate(program_path)
    observed_env = {}

    class FakeProcess:
        returncode = 7

        def __init__(self, command, **kwargs):
            observed_env.update(kwargs["env"])
            result_path = Path(command[command.index("--result-path") + 1])
            result_path.write_text(
                json.dumps({"dataset": "pancreas", "status": "error", "reason": "exception", "error": "worker row"}),
                encoding="utf-8",
            )

        def communicate(self, timeout=None):
            return "stdout noise", "stderr noise"

        def poll(self):
            return self.returncode

    monkeypatch.setattr(denoising_postrun.subprocess, "Popen", FakeProcess)

    row = run_postrun_benchmarks(
        program_path,
        ["pancreas"],
        use_subprocess=True,
        python_executable=sys.executable,
    )["datasets"]["pancreas"]

    assert row["reason"] == "exception"
    assert row["subprocess_returncode"] == 7
    assert str(ROOT) in observed_env["PYTHONPATH"]


def test_denoising_subprocess_protocol_error_and_failed(monkeypatch, tmp_path: Path):
    program_path = tmp_path / "candidate.py"
    _write_denoising_candidate(program_path)

    class FakeProcess:
        def __init__(self, command, **kwargs):
            self.returncode = int(os.environ["FAKE_RETURN_CODE"])

        def communicate(self, timeout=None):
            return "not json", "stderr tail"

        def poll(self):
            return self.returncode

    monkeypatch.setattr(denoising_postrun.subprocess, "Popen", FakeProcess)
    monkeypatch.setenv("FAKE_RETURN_CODE", "0")
    protocol_row = run_postrun_benchmarks(
        program_path,
        ["pancreas"],
        use_subprocess=True,
        python_executable=sys.executable,
    )["datasets"]["pancreas"]
    assert protocol_row["reason"] == "subprocess_protocol_error"
    assert "captured_stdout_tail" in protocol_row

    monkeypatch.setenv("FAKE_RETURN_CODE", "5")
    failed_row = run_postrun_benchmarks(
        program_path,
        ["pancreas"],
        use_subprocess=True,
        python_executable=sys.executable,
    )["datasets"]["pancreas"]
    assert failed_row["reason"] == "subprocess_failed"
    assert failed_row["returncode"] == 5


def _pid_is_running(pid: int) -> bool:
    proc_stat = Path(f"/proc/{pid}/stat")
    if not proc_stat.exists():
        return False
    try:
        state = proc_stat.read_text(encoding="utf-8").split()[2]
    except Exception:
        return False
    return state != "Z"


@pytest.mark.skipif(os.name != "posix", reason="process-group timeout test is POSIX-specific")
def test_denoising_subprocess_timeout_kills_spawned_child(monkeypatch, tmp_path: Path):
    program_path = tmp_path / "candidate.py"
    child_pid_path = tmp_path / "child.pid"
    program_path.write_text(
        "\n".join(
            [
                "import os, subprocess, sys, time",
                "def magic_denoise(X, random_state=None):",
                "    return X",
                "def run_denoising_eval(fn, dataset_name='pancreas', seed=42):",
                "    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])",
                "    open(os.environ['DENOISING_CHILD_PID_PATH'], 'w').write(str(child.pid))",
                "    time.sleep(120)",
                "    return (0.12, 0.24)",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("DENOISING_CHILD_PID_PATH", str(child_pid_path))

    row = run_postrun_benchmarks(
        program_path,
        ["pancreas"],
        use_subprocess=True,
        python_executable=sys.executable,
        subprocess_timeout_s=5,
    )["datasets"]["pancreas"]

    assert row["reason"] == "subprocess_timeout", row
    assert row["timeout_s"] == 5
    child_pid = int(child_pid_path.read_text(encoding="utf-8"))
    for _ in range(20):
        if not _pid_is_running(child_pid):
            break
        time.sleep(0.1)
    assert not _pid_is_running(child_pid)


def test_ahc_preflight_failure_reports_missing_cache(tmp_path: Path):
    payload = preflight_ahc_environment("ahc039", cache_dir=tmp_path / "missing-cache")
    assert payload["ok"] is False
    assert "cache directory not found" in payload["error"].lower()


def test_ahc_run_verifier_mocked_success(monkeypatch, tmp_path: Path):
    program_path = tmp_path / "candidate.cpp"
    program_path.write_text("int main() { return 0; }\n", encoding="utf-8")

    monkeypatch.setattr(
        "openevolve_adapted.examples.ahc.run_real_verifier.preflight_ahc_environment",
        lambda problem_id, cache_dir=None: {"ok": True, "problem_id": problem_id, "cache_path": str(tmp_path / "cache"), "error": None},
    )

    class Judge:
        def __init__(self, value: str):
            self.value = value

    case_results = [
        SimpleNamespace(judge_result=Judge("ACCEPTED"), absolute_score=4200.0),
        SimpleNamespace(judge_result=Judge("ACCEPTED"), absolute_score=3600.0),
    ]
    monkeypatch.setattr(
        "openevolve_adapted.examples.ahc.run_real_verifier.evaluator_modular._run_ale_bench_task",
        lambda *args, **kwargs: {"case_results": case_results},
    )

    payload = run_ahc_verifier(program_path, "ahc039")
    assert payload["validity"] == 1.0
    assert payload["accepted_fraction"] == 1.0
    assert payload["raw_score"] == 3900.0
    assert payload["error"] is None


def test_gpu_preflight_failure_reports_missing_modal_credentials(monkeypatch):
    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
    monkeypatch.delenv("MODAL_TOKEN_SECRET", raising=False)
    payload = preflight_gpu_environment("trimul")
    assert payload["ok"] is False
    assert "modal credentials" in payload["error"].lower() or "python 3.13.11 required" in payload["error"].lower()


def test_gpu_modal_preflight_requires_credentials_before_lookup():
    class ModalShouldNotBeUsed:
        class Function:
            @staticmethod
            def from_name(*args, **kwargs):
                raise AssertionError("Modal lookup should not run without credentials")

    payload = raw_gpu_preflight_environment(
        "trimul",
        strict_python=False,
        environ={},
        modal_module=ModalShouldNotBeUsed,
    )
    assert payload["ok"] is False
    assert payload["error_kind"] == "credentials"
    assert payload["lookup_status"] == "not_attempted"


def test_gpu_modal_preflight_reports_missing_sdk(monkeypatch):
    monkeypatch.setattr(
        gpu_modal_preflight,
        "_import_modal_module",
        lambda: (_ for _ in ()).throw(ImportError("modal not installed")),
    )
    payload = raw_gpu_preflight_environment(
        "trimul",
        strict_python=False,
        environ={"MODAL_TOKEN_ID": "id", "MODAL_TOKEN_SECRET": "secret"},
    )
    assert payload["ok"] is False
    assert payload["error_kind"] == "sdk_missing"


def test_gpu_modal_preflight_reports_lookup_missing_and_not_verified():
    class MissingModal:
        class Function:
            @staticmethod
            def from_name(app_name, function_name):
                raise RuntimeError(f"missing {app_name}/{function_name}")

    missing = raw_gpu_preflight_environment(
        "trimul",
        strict_python=False,
        environ={"MODAL_TOKEN_ID": "id", "MODAL_TOKEN_SECRET": "secret"},
        modal_module=MissingModal,
    )
    assert missing["ok"] is False
    assert missing["error_kind"] == "lookup_missing"
    assert missing["lookup_status"] == "missing"

    class UnverifiedModal:
        class Function:
            @staticmethod
            def from_name(app_name, function_name):
                return object()

    unverified = raw_gpu_preflight_environment(
        "trimul",
        strict_python=False,
        environ={"MODAL_TOKEN_ID": "id", "MODAL_TOKEN_SECRET": "secret"},
        modal_module=UnverifiedModal,
    )
    assert unverified["ok"] is False
    assert unverified["error_kind"] == "lookup_not_verified"
    assert unverified["lookup_status"] == "not_verified"


def test_gpu_modal_preflight_success_uses_effective_app_and_function_name():
    calls = []

    class FunctionRef:
        def hydrate(self):
            return None

    class FakeModal:
        class Function:
            @staticmethod
            def from_name(app_name, function_name):
                calls.append((app_name, function_name))
                return FunctionRef()

    payload = raw_gpu_preflight_environment(
        "trimul",
        strict_python=False,
        environ={
            "MODAL_TOKEN_ID": "id",
            "MODAL_TOKEN_SECRET": "secret",
            "TT_GPU_MODAL_APP_NAME_TRIMUL": "override-trimul-app",
        },
        modal_module=FakeModal,
    )
    assert payload["ok"] is True
    assert payload["error_kind"] is None
    assert payload["lookup_status"] == "verified"
    assert payload["app_name"] == "override-trimul-app"
    assert payload["function_name"] == "run_pytorch_script_h100"
    assert calls == [("override-trimul-app", "run_pytorch_script_h100")]


def test_gpu_modal_preflight_can_skip_lookup_without_claiming_verified():
    class ModalShouldNotBeUsed:
        class Function:
            @staticmethod
            def from_name(*args, **kwargs):
                raise AssertionError("Modal lookup should be skipped")

    payload = raw_gpu_preflight_environment(
        "trimul",
        strict_python=False,
        require_lookup=False,
        environ={"MODAL_TOKEN_ID": "id", "MODAL_TOKEN_SECRET": "secret"},
        modal_module=ModalShouldNotBeUsed,
    )
    assert payload["ok"] is True
    assert payload["lookup_status"] == "skipped"
    assert payload["error_kind"] is None


def _assert_gpu_v2_payload(payload: dict, *, case_type: str, status: str, correctness: float, raw_score):
    assert payload["schema_version"] == "gpu_mode_real_verifier_v2"
    assert payload["profile"] == "gpu_mode/trimul"
    assert payload["case_type"] == case_type
    assert payload["raw_verifier_output"]["status"] == status
    assert payload["normalized_metrics"]["correctness"] == pytest.approx(correctness)
    assert payload["normalized_metrics"]["raw_score"] == raw_score
    assert isinstance(payload["command"], list)
    assert set(
        [
            "python_version",
            "problem_id",
            "app_name",
            "function_name",
            "gpu_type",
            "score_scale",
            "task_yaml",
            "verifier_backend",
            "gpu_target_id",
            "formal_closure_target",
            "gpu_target_source",
        ]
    ).issubset(payload["environment"])
    assert set(
        [
            "repo_git_hash",
            "runner_path",
            "program_sha256",
            "task_yaml_sha256",
            "config_path",
            "generated_at",
            "warnings",
        ]
    ).issubset(payload["provenance"])
    json.dumps(payload)


def _gpu_contract_payload(*, backend: str = "local_hpc", case_type: str = "success") -> dict:
    correctness = 1.0 if case_type == "success" else 0.0
    raw_score = 100.0 if case_type == "success" else None
    reward = 1.0 if case_type == "success" else 0.0
    environment = {
        "python_version": "3.13.11",
        "problem_id": "trimul",
        "app_name": None,
        "function_name": None,
        "gpu_type": "H200",
        "expected_gpu_type": "H200",
        "score_scale": 1500.0,
        "task_yaml": "openevolve_adapted/examples/gpu_mode/lib/bioml/trimul/task.yml",
        "verifier_backend": backend,
        "gpu_target_id": "h200_local",
        "formal_closure_target": True,
        "gpu_target_source": "config",
    }
    if backend == "local_hpc":
        environment.update(
            {
                "actual_gpu_type": "NVIDIA H200",
                "gpu_type_match": True,
                "cuda_available": True,
            }
        )
    else:
        environment.update(
            {
                "app_name": "discord-bot-runner",
                "function_name": "run_pytorch_script_h100",
                "gpu_type": "H100",
                "expected_gpu_type": "H100",
                "gpu_target_id": "h100_compat",
                "formal_closure_target": False,
                "gpu_target_source": "modal_auto",
            }
        )

    return {
        "schema_version": "gpu_mode_real_verifier_v2",
        "profile": "gpu_mode/trimul",
        "case_type": case_type,
        "fixture_key": None if case_type == "success" else "gpu_trimul",
        "command": ["python", "-m", "openevolve_adapted.examples.gpu_mode.run_real_verifier"],
        "environment": environment,
        "raw_verifier_output": {"status": "success" if case_type == "success" else "static_gate_failed", "message": "ok", "details": {}},
        "normalized_metrics": {
            "validity": correctness,
            "correctness": correctness,
            "reward": reward,
            "raw_score": raw_score,
            "combined_score": -float(raw_score or 1e15),
        },
        "provenance": {
            "repo_git_hash": "abc",
            "runner_path": "openevolve_adapted/examples/gpu_mode/run_real_verifier.py",
            "program_sha256": "program-sha",
            "task_yaml_sha256": "task-sha",
            "config_path": "openevolve_adapted/examples/gpu_mode/configs/trimul.yaml",
            "generated_at": "2026-07-07T00:00:00Z",
            "warnings": [],
        },
    }


def test_gpu_contract_requires_backend_and_local_success_runtime_fields():
    missing_backend = _gpu_contract_payload()
    del missing_backend["environment"]["verifier_backend"]
    with pytest.raises(ValueError, match="verifier environment missing fields"):
        validate_evidence_payload(missing_backend)

    missing_local_runtime = _gpu_contract_payload()
    del missing_local_runtime["environment"]["actual_gpu_type"]
    with pytest.raises(ValueError, match="local_hpc success environment missing fields"):
        validate_evidence_payload(missing_local_runtime)

    bad_gpu_type_match = _gpu_contract_payload()
    bad_gpu_type_match["environment"]["gpu_type_match"] = "false"
    with pytest.raises(ValueError, match="environment.gpu_type_match"):
        validate_evidence_payload(bad_gpu_type_match)

    bad_cuda_available = _gpu_contract_payload()
    bad_cuda_available["environment"]["cuda_available"] = "true"
    with pytest.raises(ValueError, match="environment.cuda_available"):
        validate_evidence_payload(bad_cuda_available)

    empty_actual_gpu_type = _gpu_contract_payload()
    empty_actual_gpu_type["environment"]["actual_gpu_type"] = ""
    with pytest.raises(ValueError, match="environment.actual_gpu_type"):
        validate_evidence_payload(empty_actual_gpu_type)

    invalid_static_gate = _gpu_contract_payload(case_type="invalid")
    for key in ("actual_gpu_type", "expected_gpu_type", "gpu_type_match", "cuda_available"):
        invalid_static_gate["environment"].pop(key)
    validate_evidence_payload(invalid_static_gate)


def test_gpu_contract_modal_environment_requires_app_and_function():
    modal_payload = _gpu_contract_payload(backend="modal")
    validate_evidence_payload(modal_payload)

    modal_missing_function = _gpu_contract_payload(backend="modal")
    modal_missing_function["environment"]["function_name"] = None
    with pytest.raises(ValueError, match="environment.function_name"):
        validate_evidence_payload(modal_missing_function)


def test_gpu_problem_metadata_values_are_pinned():
    trimul_formal = get_formal_gpu_target("trimul")
    assert trimul_formal.profile == "gpu_mode/trimul"
    assert trimul_formal.target_id == "h200_local"
    assert trimul_formal.gpu_type == "H200"
    assert trimul_formal.formal_closure is True
    assert trimul_formal.score_scale == 1500.0
    assert trimul_formal.task_yaml.exists()

    trimul = get_gpu_problem_metadata("trimul")
    assert trimul.profile == "gpu_mode/trimul"
    assert trimul.target_id == "h100_compat"
    assert trimul.app_name == "discord-bot-runner"
    assert trimul.gpu_type == "H100"
    assert trimul.formal_closure is False
    assert trimul.score_scale == 1500.0
    assert trimul.task_yaml.exists()
    assert gpu_modal_function_name(trimul) == "run_pytorch_script_h100"

    mla = get_gpu_problem_target("mla_decode_nvidia", "h200_native")
    assert mla.profile == "gpu_mode/mla_decode_nvidia"
    assert mla.target_id == "h200_native"
    assert mla.app_name == "discord-bot-runner-mla-decode-nvidia"
    assert mla.gpu_type == "H200"
    assert mla.formal_closure is True
    assert mla.score_scale == 5000.0
    assert mla.task_yaml.exists()
    assert gpu_modal_function_name(mla) == "run_pytorch_script_h200"

    with pytest.raises(ValueError, match="Unknown GPU target id"):
        get_gpu_problem_target("trimul", "h200_native")


def test_gpu_problem_metadata_app_name_overrides_are_effective():
    global_override = get_effective_gpu_problem_metadata(
        "trimul",
        environ={"TT_GPU_MODAL_APP_NAME": "global-gpu-app"},
    )
    assert global_override.app_name == "global-gpu-app"

    per_problem_override = get_effective_gpu_problem_metadata(
        "trimul",
        environ={
            "TT_GPU_MODAL_APP_NAME": "global-gpu-app",
            "TT_GPU_MODAL_APP_NAME_TRIMUL": "trimul-special-app",
        },
    )
    assert per_problem_override.app_name == "trimul-special-app"

    mla_override = get_effective_gpu_problem_metadata(
        "mla_decode_nvidia",
        environ={"TT_GPU_MODAL_APP_NAME_MLA_DECODE_NVIDIA": "mla-special-app"},
    )
    assert mla_override.app_name == "mla-special-app"


def _gpu_leaderboard_result(*means_ns: float):
    return SimpleNamespace(
        runs={
            "leaderboard": SimpleNamespace(
                run=SimpleNamespace(
                    result={
                        "benchmark-count": str(len(means_ns)),
                        **{f"benchmark.{index}.mean": str(value) for index, value in enumerate(means_ns)},
                    }
                )
            )
        }
    )


def test_gpu_local_score_helper_matches_vendored_compute_score(monkeypatch):
    monkeypatch.syspath_prepend(str(OPENEVOLVE_ROOT / "examples" / "gpu_mode" / "lib"))
    profanity_stub = ModuleType("better_profanity")
    profanity_stub.profanity = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "better_profanity", profanity_stub)
    leaderboard_stub = ModuleType("libkernelbot.leaderboard_db")
    leaderboard_stub.LeaderboardDB = object
    leaderboard_stub.LeaderboardItem = dict
    monkeypatch.setitem(sys.modules, "libkernelbot.leaderboard_db", leaderboard_stub)
    monkeypatch.delitem(sys.modules, "libkernelbot.submission", raising=False)

    from libkernelbot.consts import RankCriterion
    from libkernelbot.submission import compute_score as vendored_compute_score

    for criterion, means_ns in (
        (RankCriterion.LAST, (1234.0,)),
        (RankCriterion.MEAN, (1000.0, 4000.0)),
        (RankCriterion.GEOM, (1000.0, 4000.0)),
    ):
        task = SimpleNamespace(ranking_by=criterion)
        result = _gpu_leaderboard_result(*means_ns)
        assert compute_score_seconds_from_leaderboard(result, task) == pytest.approx(
            vendored_compute_score(result, task, submission_id=-1)
        )

    bad_last_task = SimpleNamespace(ranking_by=RankCriterion.LAST)
    bad_last_result = _gpu_leaderboard_result(1000.0, 4000.0)
    with pytest.raises(Exception):
        vendored_compute_score(bad_last_result, bad_last_task, submission_id=-1)
    with pytest.raises(ValueError, match="exactly one benchmark"):
        compute_score_seconds_from_leaderboard(bad_last_result, bad_last_task)


def test_gpu_local_static_gate_short_circuits_worker(monkeypatch):
    def _unexpected_worker(**_kwargs):
        raise AssertionError("static gate should not invoke local worker")

    monkeypatch.setattr(gpu_local_backend, "_invoke_worker", _unexpected_worker)

    missing_jit = run_local_hpc_verifier("def kernel():\n    pass\n", "trimul")
    assert missing_jit["status"] == "static_gate_failed"
    assert missing_jit["normalized_metrics"]["raw_score"] is None
    assert missing_jit["details"]["preflight_skipped_reason"] == "static_gate_failed"

    identity = run_local_hpc_verifier("@triton.jit\ndef identity_kernel():\n    pass\n", "trimul")
    assert identity["status"] == "static_gate_failed"
    assert "Identity kernel" in identity["message"]


def test_gpu_local_parent_timeout_returns_worker_timeout(monkeypatch):
    class TimeoutProcess:
        pid = 12345
        returncode = None
        killed = False

        def communicate(self, timeout=None):
            if not self.killed:
                raise subprocess.TimeoutExpired(cmd=["worker"], timeout=timeout)
            self.returncode = -9
            return "stdout", "stderr"

        def kill(self):
            self.killed = True

    process = TimeoutProcess()
    terminate_calls = []

    def _fake_terminate(worker_process, sig):
        terminate_calls.append((worker_process.pid, sig))
        worker_process.killed = True

    monkeypatch.setattr(gpu_local_backend, "_terminate_worker_process", _fake_terminate)
    monkeypatch.setattr(gpu_local_backend.subprocess, "Popen", lambda *args, **kwargs: process)

    payload = preflight_local_environment("trimul", timeout_seconds=1)
    assert payload["status"] == "worker_timeout"
    assert payload["normalized_metrics"]["raw_score"] is None
    assert payload["normalized_metrics"]["correctness"] == pytest.approx(0.0)
    assert terminate_calls == [(12345, gpu_local_backend.signal.SIGTERM)]


def test_gpu_local_terminate_worker_process_uses_posix_process_group(monkeypatch):
    process = SimpleNamespace(pid=24680)
    killpg_calls = []

    def _fake_killpg(pid, sig):
        killpg_calls.append((pid, sig))

    monkeypatch.setattr(gpu_local_backend.os, "name", "posix")
    monkeypatch.setattr(gpu_local_backend.os, "killpg", _fake_killpg, raising=False)

    gpu_local_backend._terminate_worker_process(process, gpu_local_backend.signal.SIGTERM)

    assert killpg_calls == [(24680, gpu_local_backend.signal.SIGTERM)]


def test_gpu_local_preflight_reports_task_and_environment_failures(monkeypatch, tmp_path: Path):
    existing_task = tmp_path / "task.yml"
    existing_task.write_text("lang: py\n", encoding="utf-8")

    monkeypatch.setattr(
        gpu_local_worker,
        "_collect_environment",
        lambda _payload: {
            "verifier_backend": "local_hpc",
            "torch_error": "torch missing",
            "triton_error": "triton missing",
            "cuda_available": False,
            "gpu_type_match": False,
        },
    )

    payload = gpu_local_worker.run_preflight(
        {
            "task_yaml": str(existing_task),
            "expected_gpu_type": "H100",
        }
    )

    assert payload["status"] == "preflight_failed"
    errors = "\n".join(payload["details"]["errors"])
    assert "torch import/check failed" in errors
    assert "triton import failed" in errors
    assert "CUDA is not available" in errors

    missing_task = gpu_local_worker.run_preflight(
        {
            "task_yaml": str(tmp_path / "missing.yml"),
            "expected_gpu_type": "H100",
        }
    )
    assert missing_task["status"] == "preflight_failed"
    assert "task yaml missing" in "\n".join(missing_task["details"]["errors"])


@pytest.mark.parametrize("gpu_type_match", [True, False])
def test_gpu_local_preflight_success_records_gpu_match(monkeypatch, tmp_path: Path, gpu_type_match: bool):
    task_yaml = tmp_path / "task.yml"
    task_yaml.write_text("lang: py\n", encoding="utf-8")
    monkeypatch.setattr(
        gpu_local_worker,
        "_collect_environment",
        lambda _payload: {
            "verifier_backend": "local_hpc",
            "cuda_available": True,
            "actual_gpu_type": "NVIDIA H100 80GB HBM3" if gpu_type_match else "NVIDIA A100-SXM4-80GB",
            "expected_gpu_type": "H100",
            "gpu_type_match": gpu_type_match,
        },
    )

    payload = gpu_local_worker.run_preflight(
        {
            "task_yaml": str(task_yaml),
            "expected_gpu_type": "H100",
        }
    )

    assert payload["status"] == "preflight_ok"
    assert payload["environment"]["gpu_type_match"] is gpu_type_match


def test_gpu_local_evaluate_full_result_statuses():
    env = {"verifier_backend": "local_hpc"}
    task = SimpleNamespace(ranking_by="last")

    execution_failed = evaluate_full_result(
        result=SimpleNamespace(success=False, error="runner failed", runs={}),
        task=task,
        score_scale=1500.0,
        environment=env,
    )
    assert execution_failed["status"] == "execution_failed"

    missing_test = evaluate_full_result(
        result=SimpleNamespace(success=True, error="", runs={}),
        task=task,
        score_scale=1500.0,
        environment=env,
    )
    assert missing_test["status"] == "missing_test_results"

    test_execution_failed = evaluate_full_result(
        result=SimpleNamespace(
            success=True,
            error="",
            runs={"test": SimpleNamespace(run=SimpleNamespace(success=False, passed=False, stderr="boom"))},
        ),
        task=task,
        score_scale=1500.0,
        environment=env,
    )
    assert test_execution_failed["status"] == "test_execution_failed"

    correctness_failed = evaluate_full_result(
        result=SimpleNamespace(
            success=True,
            error="",
            runs={
                "test": SimpleNamespace(run=SimpleNamespace(success=True, passed=False, stderr="bad")),
                "leaderboard": SimpleNamespace(run=SimpleNamespace(result={})),
            },
        ),
        task=task,
        score_scale=1500.0,
        environment=env,
    )
    assert correctness_failed["status"] == "correctness_failed"

    missing_leaderboard = evaluate_full_result(
        result=SimpleNamespace(
            success=True,
            error="",
            runs={"test": SimpleNamespace(run=SimpleNamespace(success=True, passed=True, stderr=""))},
        ),
        task=task,
        score_scale=1500.0,
        environment=env,
    )
    assert missing_leaderboard["status"] == "missing_leaderboard"

    score_compute_failed = evaluate_full_result(
        result=SimpleNamespace(
            success=True,
            error="",
            runs={
                "test": SimpleNamespace(run=SimpleNamespace(success=True, passed=True, stderr="")),
                "leaderboard": SimpleNamespace(run=SimpleNamespace(result={"benchmark-count": "2"})),
            },
        ),
        task=task,
        score_scale=1500.0,
        environment=env,
    )
    assert score_compute_failed["status"] == "score_compute_failed"

    last_multi_benchmark = evaluate_full_result(
        result=SimpleNamespace(
            success=True,
            error="",
            runs={
                "test": SimpleNamespace(run=SimpleNamespace(success=True, passed=True, stderr="")),
                "leaderboard": SimpleNamespace(
                    run=SimpleNamespace(
                        result={
                            "benchmark-count": "2",
                            "benchmark.0.mean": "1000",
                            "benchmark.1.mean": "4000",
                        }
                    )
                ),
            },
        ),
        task=task,
        score_scale=1500.0,
        environment=env,
    )
    assert last_multi_benchmark["status"] == "score_compute_failed"
    assert last_multi_benchmark["details"]["exception_type"] == "ValueError"

    success = evaluate_full_result(
        result=SimpleNamespace(
            success=True,
            error="",
            runs={
                "test": SimpleNamespace(run=SimpleNamespace(success=True, passed=True, stderr="")),
                "leaderboard": SimpleNamespace(
                    run=SimpleNamespace(result={"benchmark-count": "1", "benchmark.0.mean": "1250"})
                ),
            },
        ),
        task=task,
        score_scale=1500.0,
        environment=env,
    )
    assert success["status"] == "success"
    assert success["normalized_metrics"]["correctness"] == pytest.approx(1.0)
    assert success["normalized_metrics"]["validity"] == pytest.approx(1.0)
    assert success["normalized_metrics"]["raw_score"] == pytest.approx(1.25)


def test_gpu_local_worker_python3_shim_points_to_current_interpreter(tmp_path: Path):
    shim_dir = tmp_path / "bin"
    shim_path = gpu_local_worker._create_python3_shim(shim_dir)
    if os.name == "nt":
        assert shim_path == shim_dir / "python3.bat"
        assert shim_path.exists()
        assert str(Path(sys.executable)) in shim_path.read_text(encoding="utf-8")
        return

    env = os.environ.copy()
    env["PATH"] = str(shim_dir) + os.pathsep + env.get("PATH", "")

    result = subprocess.run(
        ["python3", "-c", "import sys; print(sys.executable)"],
        text=True,
        capture_output=True,
        check=False,
        env=env,
    )

    assert result.returncode == 0, result.stderr
    assert Path(result.stdout.strip()).resolve() == Path(sys.executable).resolve()


def test_gpu_local_modules_import_without_modal_or_db_stack():
    script = f"""
import builtins
import sys
sys.path.insert(0, {str(ROOT)!r})
sys.path.insert(0, {str(OPENEVOLVE_ROOT)!r})
real_import = builtins.__import__
blocked = (
    "modal",
    "psycopg2",
    "discord",
    "github",
    "libkernelbot.launchers",
    "libkernelbot.leaderboard_db",
    "libkernelbot.submission",
    "openevolve.evaluation_result",
    "openevolve.evaluator",
    "openevolve_adapted.examples.gpu_mode.evaluators.evaluator_modular",
)
def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if any(name == item or name.startswith(item + ".") for item in blocked):
        raise RuntimeError(f"blocked eager import: {{name}}")
    return real_import(name, globals, locals, fromlist, level)
builtins.__import__ = guarded_import
import openevolve_adapted.examples.gpu_mode.local_backend
import openevolve_adapted.examples.gpu_mode.local_worker
print("GPU_LOCAL_IMPORT_OK")
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(OPENEVOLVE_ROOT), env.get("PYTHONPATH", "")])
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "GPU_LOCAL_IMPORT_OK" in result.stdout


def test_gpu_local_worker_setup_exception_returns_failure_payload(monkeypatch):
    original_cwd = Path.cwd()

    def _raise_setup(*_args, **_kwargs):
        raise RuntimeError("cache setup denied")

    monkeypatch.setattr(gpu_local_worker, "_set_worker_environment", _raise_setup)
    payload = run_worker(
        {
            "problem_id": "trimul",
            "task_yaml": "missing-task.yml",
            "expected_gpu_type": "H100",
            "score_scale": 1500.0,
            "code": "@triton.jit\ndef kernel():\n    pass\n",
            "cache_root": None,
        }
    )

    assert Path.cwd() == original_cwd
    assert payload["status"] == "worker_exception"
    assert payload["normalized_metrics"]["raw_score"] is None
    assert payload["details"]["exception_type"] == "RuntimeError"


def test_gpu_local_worker_run_uses_cache_root_and_score_formula(tmp_path: Path):
    task_yaml = ROOT / "openevolve_adapted" / "examples" / "gpu_mode" / "lib" / "bioml" / "trimul" / "task.yml"
    cache_root = tmp_path / "cache"
    original_cwd = Path.cwd()
    original_env = {
        key: os.environ.get(key)
        for key in ("TRITON_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "CUDA_CACHE_PATH")
    }
    worker_cwds = []

    def _fake_run_config(_config):
        worker_cwds.append(Path.cwd())
        return SimpleNamespace(
            success=True,
            error="",
            runs={
                "test": SimpleNamespace(run=SimpleNamespace(success=True, passed=True, stderr="")),
                "leaderboard": SimpleNamespace(
                    run=SimpleNamespace(
                        result={
                            "benchmark-count": "2",
                            "benchmark.0.mean": "1000",
                            "benchmark.1.mean": "4000",
                        }
                    )
                ),
            },
        )

    payload = run_worker(
        {
            "problem_id": "trimul",
            "task_yaml": str(task_yaml),
            "expected_gpu_type": "H100",
            "score_scale": 1500.0,
            "code": "@triton.jit\ndef kernel():\n    pass\n",
            "cache_root": str(cache_root),
        },
        run_config_fn=_fake_run_config,
    )

    assert payload["status"] == "success"
    assert Path.cwd() == original_cwd
    assert {
        key: os.environ.get(key)
        for key in ("TRITON_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "CUDA_CACHE_PATH")
    } == original_env
    assert worker_cwds
    assert worker_cwds[0] != original_cwd
    assert not worker_cwds[0].exists()
    json.dumps(payload)
    assert payload["normalized_metrics"]["raw_score"] == pytest.approx(2.0)
    assert payload["normalized_metrics"]["reward"] == pytest.approx(750.0)
    assert payload["environment"]["triton_cache_dir"] == str(cache_root / "triton")
    assert payload["environment"]["torch_extensions_dir"] == str(cache_root / "torch_extensions")
    assert payload["environment"]["cuda_cache_path"] == str(cache_root / "cuda")
    assert "actual_gpu_type" in payload["environment"]
    assert "expected_gpu_type" in payload["environment"]
    assert "gpu_type_match" in payload["environment"]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, False),
        ("", False),
        ("0", False),
        ("false", False),
        ("off", False),
        ("1", True),
        ("TRUE", True),
        ("yes", True),
        (True, True),
        (False, False),
    ],
)
def test_gpu_modal_preflight_flag_parser(value, expected):
    assert parse_gpu_modal_preflight_flag(value) is expected


def test_gpu_modal_preflight_flag_parser_rejects_unknown_values():
    with pytest.raises(ValueError, match="TT_GPU_MODAL_PREFLIGHT"):
        parse_gpu_modal_preflight_flag("sometimes")


def test_gpu_backend_resolution_defaults_and_validates():
    assert resolve_gpu_verifier_backend(environ={}) == LOCAL_BACKEND
    assert resolve_gpu_verifier_backend(environ={"TT_GPU_VERIFIER_BACKEND": "modal"}) == MODAL_BACKEND
    assert resolve_gpu_verifier_backend("local_hpc", environ={"TT_GPU_VERIFIER_BACKEND": "modal"}) == LOCAL_BACKEND
    with pytest.raises(ValueError, match="GPU verifier backend"):
        resolve_gpu_verifier_backend(environ={"TT_GPU_VERIFIER_BACKEND": "cloud"})


@pytest.mark.parametrize("value", ["true", "false"])
def test_gpu_local_backend_rejects_modal_preflight_presence(value):
    with pytest.raises(ValueError, match="TT_GPU_MODAL_PREFLIGHT"):
        reject_modal_preflight_for_local(LOCAL_BACKEND, environ={"TT_GPU_MODAL_PREFLIGHT": value})
    reject_modal_preflight_for_local(MODAL_BACKEND, environ={"TT_GPU_MODAL_PREFLIGHT": value})


def test_gpu_training_cuda_policy_requires_declared_device_or_shared_opt_in():
    with pytest.raises(ValueError, match="TT_GPU_VERIFIER_CUDA_VISIBLE_DEVICES"):
        resolve_training_cuda_visible_devices(environ={})
    assert resolve_training_cuda_visible_devices(
        environ={"TT_GPU_VERIFIER_CUDA_VISIBLE_DEVICES": "7"}
    ) == "7"
    assert resolve_training_cuda_visible_devices(
        environ={"TT_GPU_VERIFIER_ALLOW_SHARED_CUDA": "1"}
    ) is None


def test_gpu_training_worker_timeout_must_stay_below_evaluator_timeout():
    assert resolve_training_worker_timeout_seconds(environ={}) == 540
    assert resolve_training_worker_timeout_seconds(
        environ={"TT_GPU_LOCAL_WORKER_TIMEOUT_SECONDS": "539"}
    ) == 539
    with pytest.raises(ValueError, match="less than"):
        resolve_training_worker_timeout_seconds(environ={"TT_GPU_LOCAL_WORKER_TIMEOUT_SECONDS": "580"})


def test_gpu_training_target_resolution_rules_are_explicit():
    assert resolve_training_gpu_target_id("trimul", {}, backend=LOCAL_BACKEND, environ={}) == (
        "h200_local",
        GPU_TARGET_SOURCE_DEFAULT,
    )
    assert resolve_training_gpu_target_id("mla_decode_nvidia", {}, backend=LOCAL_BACKEND, environ={}) == (
        "h200_native",
        GPU_TARGET_SOURCE_DEFAULT,
    )
    assert resolve_training_gpu_target_id(
        "trimul",
        {GPU_VERIFIER_TARGET_VARIABLE: "h200_local"},
        backend=LOCAL_BACKEND,
        environ={GPU_VERIFIER_TARGET_ENV: "h200_local"},
    ) == ("h200_local", GPU_TARGET_SOURCE_CONFIG)

    with pytest.raises(ValueError, match="must both be set"):
        resolve_training_gpu_target_id(
            "trimul",
            {GPU_VERIFIER_TARGET_VARIABLE: "h200_local"},
            backend=LOCAL_BACKEND,
            environ={},
        )
    with pytest.raises(ValueError, match="must both be set"):
        resolve_training_gpu_target_id(
            "trimul",
            {},
            backend=LOCAL_BACKEND,
            environ={GPU_VERIFIER_TARGET_ENV: "h200_local"},
        )
    with pytest.raises(ValueError, match="does not match"):
        resolve_training_gpu_target_id(
            "trimul",
            {GPU_VERIFIER_TARGET_VARIABLE: "h200_local"},
            backend=LOCAL_BACKEND,
            environ={GPU_VERIFIER_TARGET_ENV: "h100_compat"},
        )

    assert resolve_training_gpu_target_id("trimul", {}, backend=MODAL_BACKEND, environ={}) == (
        "h100_compat",
        GPU_TARGET_SOURCE_MODAL_AUTO,
    )
    with pytest.raises(ValueError, match="requires"):
        resolve_training_gpu_target_id(
            "trimul",
            {GPU_VERIFIER_TARGET_VARIABLE: "h200_local"},
            backend=MODAL_BACKEND,
            environ={GPU_VERIFIER_TARGET_ENV: "h200_local"},
        )


def test_gpu_cli_target_resolution_covers_task_config_override_and_modal_rules():
    canonical_config = ROOT / "configs" / "gpu_mode" / "qwen3_8b" / "trimul.yaml"
    task_config, task_payload = resolve_task_config_path(canonical_config)

    local_metadata, source = resolve_cli_gpu_target(
        problem_id="trimul",
        backend=LOCAL_BACKEND,
        explicit_target_id="h100_compat",
        input_config=canonical_config,
        resolved_task_payload=task_payload,
    )
    assert local_metadata.target_id == "h100_compat"
    assert source == GPU_TARGET_SOURCE_CLI_OVERRIDE

    with pytest.raises(ValueError, match="requires --gpu-target h100_compat"):
        resolve_cli_gpu_target(
            problem_id="trimul",
            backend=MODAL_BACKEND,
            explicit_target_id="h200_local",
            input_config=canonical_config,
            resolved_task_payload=task_payload,
        )

    modal_metadata, source = resolve_cli_gpu_target(
        problem_id="trimul",
        backend=MODAL_BACKEND,
        explicit_target_id="h100_compat",
        input_config=canonical_config,
        resolved_task_payload=task_payload,
    )
    assert modal_metadata.target_id == "h100_compat"
    assert source == GPU_TARGET_SOURCE_MODAL_AUTO

    direct_task_config = task_config
    direct_config, direct_payload = resolve_task_config_path(direct_task_config)
    assert direct_config == direct_task_config
    direct_metadata, source = resolve_cli_gpu_target(
        problem_id="trimul",
        backend=LOCAL_BACKEND,
        explicit_target_id=None,
        input_config=direct_task_config,
        resolved_task_payload=direct_payload,
    )
    assert direct_metadata.target_id == "h200_local"
    assert source == GPU_TARGET_SOURCE_CONFIG


def test_gpu_run_verifier_static_gate_uses_v2_failure_envelope_before_preflight(monkeypatch, tmp_path: Path):
    program_path = tmp_path / "candidate.py"
    program_path.write_text("def kernel():\n    pass\n", encoding="utf-8")

    def _unexpected_preflight(problem_id):
        raise AssertionError("static code gate should run before gpu preflight")

    monkeypatch.setattr(
        "openevolve_adapted.examples.gpu_mode.run_real_verifier.preflight_gpu_environment",
        _unexpected_preflight,
    )

    payload = run_gpu_verifier(program_path, "trimul", case_type="invalid", backend="modal")
    _assert_gpu_v2_payload(
        payload,
        case_type="invalid",
        status="static_gate_failed",
        correctness=0.0,
        raw_score=None,
    )
    assert payload["normalized_metrics"]["reward"] == 0.0
    assert payload["normalized_metrics"]["combined_score"] == pytest.approx(-1e15)
    assert "@triton.jit" in payload["raw_verifier_output"]["message"]
    validate_evidence_payload(payload)


def test_gpu_run_verifier_environment_uses_effective_app_override(monkeypatch, tmp_path: Path):
    program_path = tmp_path / "candidate.py"
    program_path.write_text("def kernel():\n    pass\n", encoding="utf-8")
    monkeypatch.setenv("TT_GPU_MODAL_APP_NAME_TRIMUL", "evidence-visible-app")

    payload = run_gpu_verifier(program_path, "trimul", case_type="invalid", backend="modal")

    assert payload["environment"]["app_name"] == "evidence-visible-app"
    assert payload["environment"]["function_name"] == "run_pytorch_script_h100"
    assert payload["environment"]["gpu_target_id"] == "h100_compat"
    assert payload["environment"]["formal_closure_target"] is False
    assert payload["environment"]["gpu_target_source"] == GPU_TARGET_SOURCE_MODAL_AUTO
    validate_evidence_payload(payload)


def test_gpu_run_verifier_local_success_records_backend_and_null_modal_identity(
    monkeypatch,
    tmp_path: Path,
):
    program_path = tmp_path / "candidate.py"
    program_path.write_text("@triton.jit\ndef kernel():\n    pass\n", encoding="utf-8")
    calls = []

    def _fake_local(
        code,
        problem_id,
        *,
        cuda_visible_devices=None,
        timeout_seconds=1200,
        target_id=None,
        gpu_target_source=None,
        **kwargs,
    ):
        calls.append((problem_id, cuda_visible_devices, timeout_seconds, target_id, gpu_target_source, code))
        return {
            "status": "success",
            "message": "ok",
            "details": {"test_passed": True},
            "environment": {
                "verifier_backend": "local_hpc",
                "python_version": "3.13.11",
                "actual_gpu_type": "NVIDIA H200",
                "expected_gpu_type": "H200",
                "gpu_type_match": True,
                "cuda_available": True,
                "cuda_visible_devices": cuda_visible_devices,
                "gpu_target_id": target_id,
                "formal_closure_target": True,
                "gpu_target_source": gpu_target_source,
            },
            "normalized_metrics": {
                "correctness": 1.0,
                "validity": 1.0,
                "raw_score": 1250.0,
                "reward": 1.2,
                "combined_score": -1250.0,
            },
        }

    monkeypatch.setenv("TT_GPU_VERIFIER_CUDA_VISIBLE_DEVICES", "3")
    monkeypatch.setattr(
        "openevolve_adapted.examples.gpu_mode.run_real_verifier.run_local_hpc_verifier",
        _fake_local,
    )

    payload = run_gpu_verifier(
        program_path,
        "trimul",
        case_type="success",
        worker_timeout_seconds=37,
    )

    assert calls == [("trimul", "3", 37, "h200_local", "default", program_path.read_text(encoding="utf-8"))]
    _assert_gpu_v2_payload(
        payload,
        case_type="success",
        status="success",
        correctness=1.0,
        raw_score=1250.0,
    )
    assert payload["environment"]["verifier_backend"] == "local_hpc"
    assert payload["environment"]["app_name"] is None
    assert payload["environment"]["function_name"] is None
    assert payload["environment"]["gpu_type_match"] is True
    validate_evidence_payload(payload)


def test_gpu_verifier_cli_local_explicit_target_records_cli_override(monkeypatch, tmp_path: Path):
    program_path = tmp_path / "candidate.py"
    output_path = tmp_path / "evidence.json"
    program_path.write_text("@triton.jit\ndef kernel():\n    pass\n", encoding="utf-8")
    calls = []

    def _fake_local(
        code,
        problem_id,
        *,
        cuda_visible_devices=None,
        timeout_seconds=1200,
        target_id=None,
        gpu_target_source=None,
        **kwargs,
    ):
        calls.append((problem_id, target_id, gpu_target_source))
        return {
            "status": "success",
            "message": "ok",
            "details": {},
            "environment": {
                "verifier_backend": "local_hpc",
                "python_version": "3.13.11",
                "actual_gpu_type": "NVIDIA H100",
                "expected_gpu_type": "H100",
                "gpu_type_match": True,
                "cuda_available": True,
                "gpu_target_id": target_id,
                "formal_closure_target": False,
                "gpu_target_source": gpu_target_source,
            },
            "normalized_metrics": {
                "correctness": 1.0,
                "validity": 1.0,
                "raw_score": 1250.0,
                "reward": 1.2,
                "combined_score": -1250.0,
            },
        }

    monkeypatch.setattr(
        "openevolve_adapted.examples.gpu_mode.run_real_verifier.run_local_hpc_verifier",
        _fake_local,
    )

    exit_code = gpu_verifier_main(
        [
            "--config",
            "configs/gpu_mode/qwen3_8b/trimul.yaml",
            "--backend",
            "local_hpc",
            "--gpu-target",
            "h100_compat",
            "--program-path",
            str(program_path),
            "--case-type",
            "success",
            "--output",
            str(output_path),
        ]
    )

    assert exit_code == 0
    assert calls == [("trimul", "h100_compat", GPU_TARGET_SOURCE_CLI_OVERRIDE)]
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["environment"]["gpu_target_id"] == "h100_compat"
    assert payload["environment"]["gpu_target_source"] == GPU_TARGET_SOURCE_CLI_OVERRIDE
    validate_evidence_payload(payload)


def test_gpu_run_verifier_local_success_with_gpu_mismatch_is_failure_envelope(
    monkeypatch,
    tmp_path: Path,
):
    program_path = tmp_path / "candidate.py"
    program_path.write_text("@triton.jit\ndef kernel():\n    pass\n", encoding="utf-8")

    def _fake_local(
        code,
        problem_id,
        *,
        cuda_visible_devices=None,
        timeout_seconds=1200,
        target_id=None,
        gpu_target_source=None,
        **kwargs,
    ):
        return {
            "status": "success",
            "message": "ok",
            "details": {},
            "environment": {
                "verifier_backend": "local_hpc",
                "actual_gpu_type": "NVIDIA A100",
                "expected_gpu_type": "H200",
                "gpu_type_match": False,
                "cuda_available": True,
                "gpu_target_id": target_id,
                "formal_closure_target": True,
                "gpu_target_source": gpu_target_source,
            },
            "normalized_metrics": {
                "correctness": 1.0,
                "validity": 1.0,
                "raw_score": 1250.0,
                "reward": 1.2,
                "combined_score": -1250.0,
            },
        }

    monkeypatch.setattr(
        "openevolve_adapted.examples.gpu_mode.run_real_verifier.run_local_hpc_verifier",
        _fake_local,
    )

    payload = run_gpu_verifier(program_path, "trimul", case_type="success")

    _assert_gpu_v2_payload(
        payload,
        case_type="success",
        status="gpu_type_mismatch",
        correctness=0.0,
        raw_score=None,
    )
    with pytest.raises(ValueError, match="correctness > 0"):
        validate_evidence_payload(payload)


def test_gpu_run_verifier_local_worker_timeout_empty_environment_still_wraps_contract_payload(
    monkeypatch,
    tmp_path: Path,
):
    program_path = tmp_path / "candidate.py"
    program_path.write_text("@triton.jit\ndef kernel():\n    pass\n", encoding="utf-8")

    def _fake_local(
        code,
        problem_id,
        *,
        cuda_visible_devices=None,
        timeout_seconds=1200,
        target_id=None,
        gpu_target_source=None,
        **kwargs,
    ):
        return {
            "status": "worker_timeout",
            "message": "timed out",
            "details": {"stderr": "late"},
            "environment": {},
            "normalized_metrics": {
                "correctness": 0.0,
                "validity": 0.0,
                "raw_score": None,
                "reward": 0.0,
                "combined_score": -1e15,
            },
        }

    monkeypatch.setattr(
        "openevolve_adapted.examples.gpu_mode.run_real_verifier.run_local_hpc_verifier",
        _fake_local,
    )

    payload = run_gpu_verifier(program_path, "trimul", case_type="invalid")

    _assert_gpu_v2_payload(
        payload,
        case_type="invalid",
        status="worker_timeout",
        correctness=0.0,
        raw_score=None,
    )
    assert payload["environment"]["verifier_backend"] == "local_hpc"
    assert payload["environment"]["app_name"] is None
    assert payload["environment"]["function_name"] is None
    assert payload["raw_verifier_output"]["details"]["stderr"] == "late"
    validate_evidence_payload(payload)


def test_gpu_simple_reporter_supports_modal_launcher_progress_protocol():
    reporter = _SimpleReporter("gpu eval")

    async def _exercise_reporter():
        await reporter.push("Waiting for Modal run to finish...")
        await reporter.update("Waiting for Modal run to finish... Done")
        await reporter.update_title("gpu eval success")
        await reporter.push(["short report line 1", "short report line 2"])
        await reporter.display_report("full report", object())

    asyncio.run(_exercise_reporter())

    assert reporter.title == "gpu eval success"
    assert reporter.lines == [
        "> Waiting for Modal run to finish... Done",
        "> short report line 1",
        "> short report line 2",
    ]
    assert "gpu eval success" in reporter.get_message()


def test_gpu_launchers_package_import_does_not_require_github_or_modal():
    script = f"""
import builtins
import sys
sys.path.insert(0, {str(OPENEVOLVE_ROOT / "examples" / "gpu_mode" / "lib")!r})
real_import = builtins.__import__
def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "github" or name.startswith("github.") or name == "modal" or name.startswith("modal."):
        raise RuntimeError(f"blocked eager import: {{name}}")
    return real_import(name, globals, locals, fromlist, level)
builtins.__import__ = guarded_import
import libkernelbot.launchers as launchers
assert "ModalLauncher" in launchers.__all__
assert "GitHubLauncher" in launchers.__all__
print("LAZY_LAUNCHERS_OK")
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "LAZY_LAUNCHERS_OK" in result.stdout


def test_gpu_verifier_modules_import_without_modal_sdk():
    script = """
import builtins
real_import = builtins.__import__
def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "modal" or name.startswith("modal."):
        raise RuntimeError(f"blocked eager import: {name}")
    return real_import(name, globals, locals, fromlist, level)
builtins.__import__ = guarded_import
import openevolve_adapted.examples.gpu_mode.modal_preflight
import openevolve_adapted.examples.gpu_mode.run_real_verifier
print("GPU_VERIFIER_IMPORT_OK")
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(OPENEVOLVE_ROOT), env.get("PYTHONPATH", "")])
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "GPU_VERIFIER_IMPORT_OK" in result.stdout


def test_gpu_run_verifier_preflight_failure_uses_v2_failure_envelope(monkeypatch, tmp_path: Path):
    program_path = tmp_path / "candidate.py"
    program_path.write_text("@triton.jit\ndef kernel():\n    pass\n", encoding="utf-8")
    monkeypatch.setattr(
        "openevolve_adapted.examples.gpu_mode.run_real_verifier.preflight_gpu_environment",
        lambda problem_id: {"ok": False, "problem_id": problem_id, "python_version": "3.13.11", "app_name": "app", "error": "boom"},
    )

    payload = run_gpu_verifier(program_path, "trimul", case_type="invalid", backend="modal")
    _assert_gpu_v2_payload(
        payload,
        case_type="invalid",
        status="preflight_failed",
        correctness=0.0,
        raw_score=None,
    )
    assert payload["raw_verifier_output"]["message"] == "boom"
    validate_evidence_payload(payload)


def test_gpu_run_verifier_modal_exception_uses_v2_failure_envelope(monkeypatch, tmp_path: Path):
    program_path = tmp_path / "candidate.py"
    program_path.write_text("@triton.jit\ndef kernel():\n    pass\n", encoding="utf-8")
    monkeypatch.setattr(
        "openevolve_adapted.examples.gpu_mode.run_real_verifier.preflight_gpu_environment",
        lambda problem_id: {"ok": True, "problem_id": problem_id, "python_version": "3.13.11", "app_name": "app", "error": None},
    )

    async def _fake_modal(_code, _problem_id):
        return None

    monkeypatch.setattr(
        "openevolve_adapted.examples.gpu_mode.run_real_verifier.evaluator_modular._run_on_modal",
        _fake_modal,
    )
    monkeypatch.setattr(
        "openevolve_adapted.examples.gpu_mode.run_real_verifier.evaluator_modular._run_in_private_loop",
        lambda coro: (_ for _ in ()).throw(RuntimeError("modal down")),
    )

    payload = run_gpu_verifier(program_path, "trimul", case_type="invalid", backend="modal")
    _assert_gpu_v2_payload(
        payload,
        case_type="invalid",
        status="modal_exception",
        correctness=0.0,
        raw_score=None,
    )
    assert "modal down" in payload["raw_verifier_output"]["message"]
    validate_evidence_payload(payload)


def test_gpu_run_verifier_test_failure_uses_v2_failure_envelope(monkeypatch, tmp_path: Path):
    program_path = tmp_path / "candidate.py"
    program_path.write_text("@triton.jit\ndef kernel():\n    pass\n", encoding="utf-8")
    monkeypatch.setattr(
        "openevolve_adapted.examples.gpu_mode.run_real_verifier.preflight_gpu_environment",
        lambda problem_id: {"ok": True, "problem_id": problem_id, "python_version": "3.13.11", "app_name": "app", "error": None},
    )
    fake_result = SimpleNamespace(
        success=True,
        error=None,
        runs={
            "test": SimpleNamespace(run=SimpleNamespace(success=True, passed=False, stderr="bad")),
            "leaderboard": SimpleNamespace(run=SimpleNamespace(passed=True)),
        },
    )
    monkeypatch.setattr(
        "openevolve_adapted.examples.gpu_mode.run_real_verifier.evaluator_modular._run_in_private_loop",
        lambda coro: (fake_result, object(), 1500.0),
    )
    monkeypatch.setattr(
        "openevolve_adapted.examples.gpu_mode.run_real_verifier.evaluator_modular._compute_score",
        lambda result, task: (_ for _ in ()).throw(AssertionError("score should not run")),
    )

    payload = run_gpu_verifier(program_path, "trimul", case_type="invalid", backend="modal")
    _assert_gpu_v2_payload(
        payload,
        case_type="invalid",
        status="correctness_failed",
        correctness=0.0,
        raw_score=None,
    )
    assert "correctness" in payload["raw_verifier_output"]["message"].lower()
    validate_evidence_payload(payload)


def test_gpu_run_verifier_mocked_success(monkeypatch, tmp_path: Path):
    import builtins

    program_path = tmp_path / "candidate.py"
    program_path.write_text("@triton.jit\ndef kernel():\n    pass\n", encoding="utf-8")
    real_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "libkernelbot.submission" or name.startswith("libkernelbot.submission."):
            raise AssertionError("Modal scoring path must not import libkernelbot.submission")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded_import)

    monkeypatch.setattr(
        "openevolve_adapted.examples.gpu_mode.run_real_verifier.preflight_gpu_environment",
        lambda problem_id: {"ok": True, "problem_id": problem_id, "python_version": "3.13.11", "app_name": "app", "error": None},
    )
    fake_result = SimpleNamespace(
        success=True,
        error=None,
        runs={
            "test": SimpleNamespace(run=SimpleNamespace(passed=True)),
            "leaderboard": SimpleNamespace(run=SimpleNamespace(passed=True, result={"benchmark-count": 1, "benchmark.0.mean": 1_250_000.0})),
        },
    )
    monkeypatch.setattr(
        "openevolve_adapted.examples.gpu_mode.run_real_verifier.evaluator_modular._run_in_private_loop",
        lambda coro: (fake_result, object(), 1500.0),
    )

    payload = run_gpu_verifier(
        program_path,
        "trimul",
        case_type="success",
        backend="modal",
        fixture_key="gpu_trimul",
        command_argv=["run_real_verifier.py", "--case-type", "success"],
    )
    _assert_gpu_v2_payload(
        payload,
        case_type="success",
        status="success",
        correctness=1.0,
        raw_score=1250.0,
    )
    assert payload["fixture_key"] == "gpu_trimul"
    assert payload["normalized_metrics"]["reward"] == pytest.approx(1500.0 / 1250.0)
    assert payload["raw_verifier_output"]["details"]["test_passed"] is True
    assert payload["raw_verifier_output"]["details"]["leaderboard_count"] == 1
    validate_evidence_payload(payload)


def test_gpu_run_verifier_provenance_fallback_keeps_payload(monkeypatch, tmp_path: Path):
    program_path = tmp_path / "candidate.py"
    program_path.write_text("def kernel():\n    pass\n", encoding="utf-8")

    def _raise_git(*args, **kwargs):
        raise RuntimeError("git unavailable")

    monkeypatch.setattr(
        "openevolve_adapted.examples.gpu_mode.run_real_verifier.subprocess.run",
        _raise_git,
    )

    payload = run_gpu_verifier(program_path, "trimul", case_type="invalid")
    _assert_gpu_v2_payload(
        payload,
        case_type="invalid",
        status="static_gate_failed",
        correctness=0.0,
        raw_score=None,
    )
    assert payload["provenance"]["repo_git_hash"] == "unknown"
    assert payload["provenance"]["warnings"]
    validate_evidence_payload(payload)


def test_gpu_verifier_cli_requires_case_type_for_evidence(tmp_path: Path):
    program_path = tmp_path / "candidate.py"
    program_path.write_text("@triton.jit\ndef kernel():\n    pass\n", encoding="utf-8")

    with pytest.raises(SystemExit) as exc_info:
        gpu_verifier_main(
            [
                "--config",
                "configs/gpu_mode/qwen3_8b/trimul.yaml",
                "--program-path",
                str(program_path),
            ]
        )
    assert exc_info.value.code == 2


def test_gpu_verifier_cli_rejects_modal_backend_with_local_h200_target(tmp_path: Path):
    program_path = tmp_path / "candidate.py"
    program_path.write_text("@triton.jit\ndef kernel():\n    pass\n", encoding="utf-8")

    with pytest.raises(ValueError, match="requires --gpu-target h100_compat"):
        gpu_verifier_main(
            [
                "--config",
                "configs/gpu_mode/qwen3_8b/trimul.yaml",
                "--backend",
                "modal",
                "--gpu-target",
                "h200_local",
                "--program-path",
                str(program_path),
                "--dry-run",
            ]
        )


def test_gpu_verifier_cli_writes_mismatched_success_case_and_returns_nonzero(tmp_path: Path):
    program_path = tmp_path / "candidate.py"
    output_path = tmp_path / "evidence.json"
    program_path.write_text("def kernel():\n    pass\n", encoding="utf-8")

    exit_code = gpu_verifier_main(
        [
            "--config",
            "configs/gpu_mode/qwen3_8b/trimul.yaml",
            "--backend",
            "modal",
            "--gpu-target",
            "h100_compat",
            "--program-path",
            str(program_path),
            "--case-type",
            "success",
            "--output",
            str(output_path),
        ]
    )

    assert exit_code == 1
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["case_type"] == "success"
    assert payload["normalized_metrics"]["correctness"] == 0.0
    with pytest.raises(ValueError, match="correctness > 0"):
        validate_evidence_payload(payload)


def test_gpu_verifier_cli_writes_mismatched_invalid_case_for_success_and_returns_nonzero(
    monkeypatch,
    tmp_path: Path,
):
    program_path = tmp_path / "candidate.py"
    output_path = tmp_path / "evidence.json"
    program_path.write_text("@triton.jit\ndef kernel():\n    pass\n", encoding="utf-8")
    monkeypatch.setattr(
        "openevolve_adapted.examples.gpu_mode.run_real_verifier.preflight_gpu_environment",
        lambda problem_id: {"ok": True, "problem_id": problem_id, "python_version": "3.13.11", "app_name": "app", "error": None},
    )
    fake_result = SimpleNamespace(
        success=True,
        error=None,
        runs={
            "test": SimpleNamespace(run=SimpleNamespace(passed=True)),
            "leaderboard": SimpleNamespace(run=SimpleNamespace(passed=True, result={"benchmark-count": 1, "benchmark.0.mean": 1_250_000.0})),
        },
    )
    monkeypatch.setattr(
        "openevolve_adapted.examples.gpu_mode.run_real_verifier.evaluator_modular._run_in_private_loop",
        lambda coro: (fake_result, object(), 1500.0),
    )

    exit_code = gpu_verifier_main(
        [
            "--config",
            "configs/gpu_mode/qwen3_8b/trimul.yaml",
            "--backend",
            "modal",
            "--gpu-target",
            "h100_compat",
            "--program-path",
            str(program_path),
            "--case-type",
            "invalid",
            "--fixture-key",
            "gpu_trimul",
            "--output",
            str(output_path),
        ]
    )

    assert exit_code == 1
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["case_type"] == "invalid"
    assert payload["fixture_key"] == "gpu_trimul"
    assert payload["normalized_metrics"]["correctness"] == 1.0
    with pytest.raises(ValueError, match="correctness <= 0"):
        validate_evidence_payload(payload)


def test_gpu_verifier_cli_dry_run_does_not_require_case_type(monkeypatch, tmp_path: Path):
    program_path = tmp_path / "candidate.py"
    output_path = tmp_path / "dry_run.json"
    program_path.write_text("@triton.jit\ndef kernel():\n    pass\n", encoding="utf-8")
    monkeypatch.setattr(
        "openevolve_adapted.examples.gpu_mode.run_real_verifier.preflight_gpu_environment",
        lambda problem_id: {
            "ok": True,
            "problem_id": problem_id,
            "error": None,
            "error_kind": None,
            "lookup_status": "verified",
        },
    )

    exit_code = gpu_verifier_main(
        [
            "--config",
            "configs/gpu_mode/qwen3_8b/trimul.yaml",
            "--backend",
            "modal",
            "--gpu-target",
            "h100_compat",
            "--program-path",
            str(program_path),
            "--dry-run",
            "--output",
            str(output_path),
        ]
    )

    assert exit_code == 0
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "gpu_mode_real_verifier_dry_run_v2"
    assert payload["profile"] == "gpu_mode/trimul"
    with pytest.raises(ValueError, match="dry-run"):
        validate_evidence_payload(
            {
                "schema_version": payload["schema_version"],
                "profile": payload["profile"],
                "case_type": "invalid",
                "fixture_key": None,
                "command": [],
                "environment": payload["environment"],
                "raw_verifier_output": {"status": "dry_run", "message": "dry", "details": {}},
                "normalized_metrics": {"correctness": 0.0, "raw_score": None, "reward": 0.0, "combined_score": -1e15},
                "provenance": payload["provenance"],
            }
        )


def test_gpu_verifier_cli_local_dry_run_does_not_require_program_path(monkeypatch, tmp_path: Path):
    output_path = tmp_path / "dry_run_local.json"
    calls = []

    class _BlockedEvaluator:
        def __getattr__(self, name):
            raise AssertionError(f"local dry-run must not access evaluator_modular.{name}")

    def _fake_local_preflight(
        problem_id,
        *,
        cuda_visible_devices=None,
        timeout_seconds=1200,
        target_id=None,
        gpu_target_source=None,
    ):
        calls.append((problem_id, cuda_visible_devices, timeout_seconds, target_id, gpu_target_source))
        return {
            "status": "preflight_ok",
            "message": "ok",
            "environment": {
                "verifier_backend": "local_hpc",
                "python_version": "3.13.11",
                "actual_gpu_type": "NVIDIA H200",
                "expected_gpu_type": "H200",
                "gpu_type_match": True,
                "cuda_visible_devices": cuda_visible_devices,
                "gpu_target_id": target_id,
                "formal_closure_target": True,
                "gpu_target_source": gpu_target_source,
            },
            "normalized_metrics": {},
        }

    monkeypatch.delenv("TT_GPU_MODAL_PREFLIGHT", raising=False)
    monkeypatch.setenv("TT_GPU_VERIFIER_CUDA_VISIBLE_DEVICES", "4")
    monkeypatch.setattr(
        "openevolve_adapted.examples.gpu_mode.run_real_verifier.preflight_local_environment",
        _fake_local_preflight,
    )
    monkeypatch.setattr(
        "openevolve_adapted.examples.gpu_mode.run_real_verifier.evaluator_modular",
        _BlockedEvaluator(),
    )

    exit_code = gpu_verifier_main(
        [
            "--config",
            "configs/gpu_mode/qwen3_8b/trimul.yaml",
            "--dry-run",
            "--worker-timeout-seconds",
            "41",
            "--output",
            str(output_path),
        ]
    )

    assert exit_code == 0
    assert calls == [("trimul", "4", 41, "h200_local", "config")]
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert set(payload) == {
        "schema_version",
        "verifier_backend",
        "resolved_task_config",
        "problem_id",
        "profile",
        "program_path",
        "environment",
        "preflight",
        "provenance",
    }
    assert payload["schema_version"] == "gpu_mode_real_verifier_dry_run_v2"
    assert payload["verifier_backend"] == "local_hpc"
    assert payload["program_path"] is None
    assert {"verifier_backend", "app_name", "function_name", "gpu_type", "score_scale", "task_yaml"}.issubset(
        payload["environment"]
    )
    assert {"status", "message", "environment", "normalized_metrics"}.issubset(payload["preflight"])
    assert payload["environment"]["app_name"] is None
    assert payload["environment"]["function_name"] is None
    assert payload["environment"]["gpu_type_match"] is True


def test_gpu_verifier_cli_direct_task_config_uses_task_target(monkeypatch, tmp_path: Path):
    output_path = tmp_path / "dry_run_local.json"
    calls = []

    def _fake_local_preflight(
        problem_id,
        *,
        cuda_visible_devices=None,
        timeout_seconds=1200,
        target_id=None,
        gpu_target_source=None,
    ):
        calls.append((problem_id, target_id, gpu_target_source))
        return {
            "status": "preflight_ok",
            "message": "ok",
            "environment": {
                "verifier_backend": "local_hpc",
                "python_version": "3.13.11",
                "actual_gpu_type": "NVIDIA H200",
                "expected_gpu_type": "H200",
                "gpu_type_match": True,
                "cuda_available": True,
                "gpu_target_id": target_id,
                "formal_closure_target": True,
                "gpu_target_source": gpu_target_source,
            },
            "normalized_metrics": {},
        }

    monkeypatch.delenv("TT_GPU_MODAL_PREFLIGHT", raising=False)
    monkeypatch.setattr(
        "openevolve_adapted.examples.gpu_mode.run_real_verifier.preflight_local_environment",
        _fake_local_preflight,
    )

    exit_code = gpu_verifier_main(
        [
            "--config",
            "openevolve_adapted/examples/gpu_mode/configs/trimul.yaml",
            "--dry-run",
            "--output",
            str(output_path),
        ]
    )

    assert exit_code == 0
    assert calls == [("trimul", "h200_local", GPU_TARGET_SOURCE_CONFIG)]
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["resolved_task_config"].endswith("trimul.yaml")
    assert payload["environment"]["gpu_target_id"] == "h200_local"
    assert payload["environment"]["gpu_target_source"] == GPU_TARGET_SOURCE_CONFIG


def test_gpu_verifier_cli_rejects_local_backend_with_modal_preflight_env(monkeypatch, tmp_path: Path):
    output_path = tmp_path / "dry_run_local.json"
    monkeypatch.setenv("TT_GPU_MODAL_PREFLIGHT", "false")

    with pytest.raises(ValueError, match="TT_GPU_MODAL_PREFLIGHT"):
        gpu_verifier_main(
            [
                "--config",
                "configs/gpu_mode/qwen3_8b/trimul.yaml",
                "--dry-run",
                "--output",
                str(output_path),
            ]
        )
