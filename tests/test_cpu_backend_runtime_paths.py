"""Exercise the launch's real shell export and interpreter path discovery."""

from __future__ import annotations

import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import venv

import pytest
import yaml

from scripts.config import cpu_backend_runtime
from scripts.config.cpu_backend_runtime import interpreter_paths, scientific_dependency_root
from tools.tt_launch.registry import inherited_environment


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def scientific_deps(tmp_path):
    root = tmp_path / "scientific-deps"
    root.mkdir()
    for name in ("cvxpy", "osqp", "clarabel", "scs"):
        package = root / name
        package.mkdir()
        (package / "__init__.py").write_text("raise RuntimeError('path discovery must not import this package')\n")
    return root


def launch_path_exports(*, task="ac_inequalities", extra_env=None, selected=True):
    source = (ROOT / "run.sh").read_text()
    function = "configure_cpu_backend_runtime() {" + source.split(
        "configure_cpu_backend_runtime() {", 1
    )[1].split("\n}\n", 1)[0] + "\n}\n"
    command = function + '''
set -euo pipefail
configure_cpu_backend_runtime
"$PYTHON_BIN" - <<'PY'
import json
import os
print(json.dumps({k: v for k, v in os.environ.items() if k.startswith("TT_CPU_BACKEND_")}))
PY
'''
    env = {**os.environ, "SCRIPT_DIR": str(ROOT), "PYTHON_BIN": sys.executable,
           "TASK": task, "CONFIG_YAML": str(ROOT / (
               "openevolve_adapted/examples/ahc/configs/ahc039.yaml" if not selected else
               "openevolve_adapted/examples/denoising/configs/pancreas.yaml" if task == "denoising" else
               "openevolve_adapted/examples/ac_inequalities/configs/ac1.yaml"))}
    env = {key: value for key, value in env.items() if not key.startswith("TT_CPU_BACKEND_")}
    env.update(extra_env or {})
    return subprocess.run(["bash", "-c", command], env=env, check=True,
                          capture_output=True, text=True, timeout=30)


def test_runtime_export_is_inert_without_explicit_backend():
    result = launch_path_exports(selected=False)
    assert json.loads(result.stdout) == {}
    assert "cpu-backend-runtime" not in result.stderr


def test_math_launch_exports_exact_runtime_and_package_paths(monkeypatch, scientific_deps):
    result = launch_path_exports(extra_env={"TT_CPU_SCIENTIFIC_DEPS": str(scientific_deps)})
    paths = json.loads(result.stdout)
    assert paths["TT_CPU_BACKEND_SCIENTIFIC_DEPS"] == str(scientific_deps)
    assert paths["TT_CPU_BACKEND_PYTHON"] == sys.executable
    assert paths["TT_CPU_BACKEND_PYTHON_PREFIX"] == sys.prefix
    assert paths["TT_CPU_BACKEND_OPENEVOLVE_ROOT"] == str(ROOT / "openevolve_adapted/openevolve")
    assert "cpu-backend-runtime" in result.stderr
    for key, value in paths.items():
        monkeypatch.setenv(key, value)
    # Resolve the actual six-task backend templates through the production
    # parser, including the selected shared-memory mode and task RSS guards.
    monkeypatch.syspath_prepend(str(ROOT / "openevolve_adapted"))
    from openevolve.modular_utils.slurm_bwrap_backend import SlurmBwrapExecutionBackendConfig
    for family, task in [("ac_inequalities", "ac1"), ("ac_inequalities", "ac2"),
                         ("erdos_min_overlap", "erdos"), ("circle_packing", "n26"), ("circle_packing", "n32")]:
        data = yaml.safe_load((ROOT / f"openevolve_adapted/examples/{family}/configs/{task}.yaml").read_text())
        data = data["execution_backend"]["slurm_bwrap"]
        assert data["step_cpus"] == 1 and data["logical_cpus"] == 2
        assert data["memory_mb"] == 0
        config = SlurmBwrapExecutionBackendConfig.from_dict(data)
        assert str(ROOT) not in config.runtime_roots
        assert str(ROOT / "openevolve_adapted") not in config.runtime_roots
        assert config.env_vars["PYTHONPATH"] == f"{ROOT / 'openevolve_adapted'}:{scientific_deps}"
        assert str(scientific_deps) in config.runtime_roots
        assert all(Path(path).exists() for path in config.runtime_roots)


@pytest.mark.parametrize("editable_mode", ["pth", "finder_with_namespace_shadow"])
def test_pancreas_discovers_editable_package_without_import_and_quotes_shell(tmp_path, monkeypatch, editable_mode):
    # Shell metacharacters remain path data, including in the real run.sh eval.
    environment = tmp_path / "venv ' $(touch UNEXPECTED)"
    venv.EnvBuilder(with_pip=False, symlinks=True).create(environment)
    editable = tmp_path / "editable"
    package = editable / "openproblems"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("raise RuntimeError('must not import scientific package')\n")
    site = next(environment.glob("lib/python*/site-packages"))
    extra_env = {"DENOISING_PYTHON": str(environment / "bin/python")}
    if editable_mode == "pth":
        (site / "openproblems.pth").write_text(str(editable) + "\n")
    else:
        # PEP 660's editable finder follows PathFinder. A checkout's outer
        # openproblems directory can therefore win as a namespace package.
        shadow = tmp_path / "checkout"
        (shadow / "openproblems").mkdir(parents=True)
        (site / "editable_probe_finder.py").write_text(
            "import importlib.util, sys\n"
            "class Finder:\n"
            "    @classmethod\n"
            "    def find_spec(cls, fullname, path=None, target=None):\n"
            "        if fullname == 'openproblems':\n"
            f"            return importlib.util.spec_from_file_location(fullname, {str(package / '__init__.py')!r})\n"
            "sys.meta_path.append(Finder)\n"
        )
        (site / "openproblems.pth").write_text("import editable_probe_finder\n")
        extra_env["PYTHONPATH"] = str(shadow)
    result = launch_path_exports(task="denoising", extra_env=extra_env)
    paths = json.loads(result.stdout)
    assert paths["TT_CPU_BACKEND_PYTHON_PREFIX"] == str(environment)
    assert paths["TT_CPU_BACKEND_OPENPROBLEMS_ROOT"] == str(package)
    assert not (ROOT / "UNEXPECTED").exists()
    for key, value in paths.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("DENOISING_ENV_DIR", str(environment))
    monkeypatch.setenv("DENOISING_PYTHON", str(environment / "bin/python"))
    monkeypatch.setenv("OPENPROBLEMS_CACHE_DIR", str(tmp_path))
    monkeypatch.syspath_prepend(str(ROOT / "openevolve_adapted"))
    from openevolve.modular_utils.slurm_bwrap_backend import SlurmBwrapExecutionBackendConfig
    data = yaml.safe_load((ROOT / "openevolve_adapted/examples/denoising/configs/pancreas.yaml").read_text())
    data = data["execution_backend"]["slurm_bwrap"]
    assert data["step_cpus"] == 1 and data["logical_cpus"] == 2
    assert data["memory_mb"] == 0
    config = SlurmBwrapExecutionBackendConfig.from_dict(data)
    assert str(package) in config.runtime_roots
    assert str(editable) not in config.runtime_roots
    assert config.python_executable == str(environment / "bin/python")
    assert config.env_vars["OMP_NUM_THREADS"] == "1"


def test_base_interpreter_alias_preserves_both_mount_destinations(tmp_path, monkeypatch):
    real = tmp_path / "cpython-versioned"
    real.mkdir()
    alias = tmp_path / "cpython-alias"
    alias.symlink_to(real, target_is_directory=True)
    monkeypatch.setattr(sys, "base_prefix", str(alias))
    monkeypatch.setattr(sys, "_base_executable", str(alias / "bin/python3.11"))
    paths = interpreter_paths()
    assert paths["TT_CPU_BACKEND_PYTHON_BASE_PREFIX"] == str(real)
    assert paths["TT_CPU_BACKEND_PYTHON_BASE_ALIAS"] == str(alias)


def test_pancreas_namespace_without_installed_package_is_rejected(monkeypatch):
    from importlib.machinery import ModuleSpec

    monkeypatch.setattr(cpu_backend_runtime.importlib.util, "find_spec",
                        lambda name: ModuleSpec(name, loader=None, is_package=True))
    monkeypatch.setattr(sys, "meta_path", [])
    with pytest.raises(RuntimeError, match="no file-backed openproblems package"):
        interpreter_paths(with_openproblems=True)


def test_scientific_dependencies_fallback_and_missing_path_fail_closed(monkeypatch, scientific_deps):
    monkeypatch.delenv("TT_CPU_SCIENTIFIC_DEPS", raising=False)
    monkeypatch.setattr(sys, "prefix", str(scientific_deps))
    monkeypatch.setattr(cpu_backend_runtime.importlib.util, "find_spec",
                        lambda name: cpu_backend_runtime.PathFinder.find_spec(name, [str(scientific_deps)]))
    assert scientific_dependency_root() == str(scientific_deps)
    (scientific_deps / "scs/__init__.py").unlink()
    with pytest.raises(RuntimeError, match="dependency scs.*missing"):
        scientific_dependency_root()


def test_dependency_path_survives_resolved_launch_without_backend_selector():
    env = inherited_environment({
        "TT_CPU_SCIENTIFIC_DEPS": "/exact/solver-directory",
        "TT_EXECUTION_BACKEND_CONFIG_PATH": "ambient-selection.yaml",
    })
    assert env == {"TT_CPU_SCIENTIFIC_DEPS": "/exact/solver-directory"}


def test_run_exports_before_the_ray_launcher():
    source = (ROOT / "run.sh").read_text()
    assert source.index("\nconfigure_cpu_backend_runtime\n") < source.index('bash "$TRAIN_LAUNCHER"')
    launcher = (ROOT / "scripts/tt_train.sh").read_text()
    assert 'ray start --head' in launcher
    assert 'python3 "${RESOLVED_TRAIN_ARGV[@]}"' in launcher


def _nproc_function():
    source = (ROOT / "scripts/tt_train.sh").read_text()
    marker = "configure_cpu_backend_nproc() {"
    return marker + source.split(marker, 1)[1].split("\n}\n", 1)[0] + "\n}\n"


def _nproc_shell(body, *, selected=True, compile_only=False):
    env = {**os.environ,
           "REPO_ROOT": str(ROOT),
           "CONFIG_YAML": str(ROOT / ("openevolve_adapted/examples/ac_inequalities/configs/ac1.yaml" if selected else
                                      "openevolve_adapted/examples/ahc/configs/ahc039.yaml")),
           "TT_LAUNCH_COMPILE_ONLY": "1" if compile_only else "0"}
    return subprocess.run(["bash", "-c", _nproc_function() + body], env=env,
                          capture_output=True, text=True, timeout=15)


@pytest.mark.parametrize("soft,hard,expected,sets", [
    (4096, 8255348, 65536, 1), (65536, 8255348, 65536, 0),
    (131072, 8255348, 131072, 0), (4096, "unlimited", 65536, 1),
    ("unlimited", "unlimited", "unlimited", 0),
])
def test_nproc_raises_only_soft_limit_and_preserves_higher_values(soft, hard, expected, sets):
    # The WSL test runner's hard limit can itself be below 65536. Model the
    # builtin for these boundary cases; real child-process checks follow.
    body = f'''\nsoft={soft}; hard={hard}; writes=0
ulimit() {{
  case "$*" in
    -Su) echo "$soft" ;;
    -Hu) echo "$hard" ;;
    "-S -u 65536") soft=65536; writes=$((writes + 1)) ;;
    *) echo "unexpected limit operation: $*" >&2; return 1 ;;
  esac
}}
configure_cpu_backend_nproc || exit 1
printf 'RESULT=%s,%s,%s\\n' "$soft" "$hard" "$writes"
'''
    result = _nproc_shell(body)
    assert result.returncode == 0, result.stderr
    assert f"RESULT={expected},{hard},{sets}" in result.stdout


def test_nproc_insufficient_hard_limit_stops_before_child_launch():
    result = _nproc_shell('''
ulimit -Su 4096
ulimit -Hu 4096
configure_cpu_backend_nproc || exit 1
echo CHILD_WOULD_START
''')
    assert result.returncode == 1
    assert "hard=4096" in result.stderr and "65536" in result.stderr
    assert "CHILD_WOULD_START" not in result.stdout


@pytest.mark.parametrize("selected,compile_only", [(False, False), (True, True)])
def test_nproc_is_inert_for_other_backends_and_compilation(selected, compile_only):
    result = _nproc_shell('''
ulimit -Su 4096
ulimit -Hu 4096
configure_cpu_backend_nproc || exit 1
printf 'RESULT=%s,%s\\n' "$(ulimit -Su)" "$(ulimit -Hu)"
''', selected=selected, compile_only=compile_only)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "RESULT=4096,4096"


def test_nproc_real_child_inherits_raised_soft_and_unchanged_hard():
    _, hard = resource.getrlimit(resource.RLIMIT_NPROC)
    if hard != resource.RLIM_INFINITY and hard < 65536:
        pytest.skip(f"host NPROC hard={hard} cannot be raised without privilege")
    result = _nproc_shell('''
ulimit -Su 4096
configure_cpu_backend_nproc || exit 1
bash -c 'printf "CHILD=%s,%s\\n" "$(ulimit -Su)" "$(ulimit -Hu)"'
''')
    assert result.returncode == 0, result.stderr
    assert f"CHILD=65536,{hard if hard != resource.RLIM_INFINITY else 'unlimited'}" in result.stdout


def test_real_argv_compilation_ignores_nproc_runtime_minimum(monkeypatch):
    from tools.tt_launch import core
    monkeypatch.setattr(core, "repository_revision", lambda _: "a" * 40)
    original_run = subprocess.run
    observed = []
    def compile_with_low_hard_limit(*args, **kwargs):
        kwargs["preexec_fn"] = lambda: resource.setrlimit(resource.RLIMIT_NPROC, (4096, 4096))
        result = original_run(*args, **kwargs)
        observed.append(result)
        return result
    monkeypatch.setattr(core.subprocess, "run", compile_with_low_hard_limit)
    _, payload = core.build_launch_artifacts(
        config=ROOT / "configs/ac_inequalities/qwen3_8b/ac1.yaml",
        method=ROOT / "configs/methods/dft.yaml", purpose="full", run_label="repNPROC",
        source_env={"USER": "tester", "PATH": os.environ["PATH"]},
    )
    assert core._arg_values(payload["train_argv"], "--evolving-gym-max-concurrent-evals") == ["480"]
    assert len(observed) == 1 and observed[0].returncode == 0
    assert b"TT_LAUNCH_ARGV_V1" in observed[0].stdout
    assert b"[limits] nproc" not in observed[0].stdout
    source = (ROOT / "scripts/tt_train.sh").read_text()
    assert source.index("\nconfigure_cpu_backend_nproc || exit 1\n") < source.index("ray start --head")
