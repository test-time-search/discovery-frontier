from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
OPENEVOLVE_ROOT = ROOT / "openevolve_adapted"
for path in (ROOT, OPENEVOLVE_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from openevolve.database import Program
from openevolve_adapted.examples.ahc import compiler_shim
from openevolve.utils.code_utils import calculate_normalized_hash, remove_comments_and_normalize
from openevolve.utils.strip import strip_text


@pytest.fixture(autouse=True)
def _reset_ahc_compiler_selector_state(monkeypatch):
    monkeypatch.setattr(compiler_shim, "_PROBED", None)
    monkeypatch.setattr(compiler_shim, "_WARNED_EXPLICIT_CONDA", set())


def test_cpp_program_hash_supports_ahc_language_aliases() -> None:
    code = "int main() { return 0; }\n"

    hashes = {
        calculate_normalized_hash(code, language)
        for language in ("cpp", "CPP", "c++", "cpp17", "CPP20", "cpp23")
    }

    assert len(hashes) == 1
    program = Program(id="cpp-smoke", code=code, language="cpp")
    assert program.code_hash in hashes


def test_cpp_normalization_removes_comments_without_stripping_literals() -> None:
    with_comments = r'''
        #include <bits/stdc++.h> // include everything
        int main() {
          std::string url = "http://example.com/a/*not-comment*/";
          char quote = '"';
          int answer = 1; /* block
          comment */
          return answer; // trailing
        }
    '''
    without_comments = r'''
        #include <bits/stdc++.h>
        int main() {
          std::string url = "http://example.com/a/*not-comment*/";
          char quote = '"';
          int answer = 1;
          return answer;
        }
    '''

    normalized = remove_comments_and_normalize(with_comments, "cpp")

    assert "include everything" not in normalized
    assert "block" not in normalized
    assert "trailing" not in normalized
    assert "http://example.com/a/*not-comment*/" in normalized
    assert "char quote = '\"';" in normalized
    assert calculate_normalized_hash(with_comments, "cpp") == calculate_normalized_hash(
        without_comments, "cpp"
    )


def test_cpp_raw_string_normalization_is_stable_but_not_semantic() -> None:
    code = r'''
        int main() {
          auto raw = R"(// treated conservatively for hash normalization)";
          return 0;
        }
    '''

    first = remove_comments_and_normalize(code, "cpp")
    second = remove_comments_and_normalize(code, "cpp")

    assert first == second
    assert calculate_normalized_hash(code, "cpp") == hashlib.sha256(first.encode("utf-8")).hexdigest()


def test_python_normalization_still_uses_strip_text() -> None:
    code = "def f():\n    # removed by strip_text\n    return 1\n"

    assert remove_comments_and_normalize(code, "python") == strip_text(code)
    assert calculate_normalized_hash(code, "python") == hashlib.sha256(
        strip_text(code).encode("utf-8")
    ).hexdigest()


def test_ahc_imports_do_not_use_shadowed_examples_package() -> None:
    ahc_dir = ROOT / "openevolve_adapted" / "examples" / "ahc"
    offenders = []
    for path in ahc_dir.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "from examples.ahc" in text or "import examples.ahc" in text:
            offenders.append(path.relative_to(ROOT).as_posix())

    assert offenders == []


def test_ahc_eval_task_imports_via_openevolve_adapted_namespace() -> None:
    pytest.importorskip("ray")
    pytest.importorskip("modal")
    pytest.importorskip("polars")

    from openevolve_adapted.examples.ahc.evaluators import evaluator_modular
    from openevolve_adapted.examples.ahc.lib.eval_task import run_ale_bench_task

    assert evaluator_modular._run_ale_bench_task.__module__.endswith("evaluator_modular")
    assert callable(run_ale_bench_task)


def test_ahc_worker_payloads_are_json_safe() -> None:
    from openevolve_adapted.examples.ahc.evaluators import _evaluator_worker

    payload = _evaluator_worker._success_payload(
        "ahc039",
        {
            "case_results": [
                SimpleNamespace(judge_result=SimpleNamespace(value="ACCEPTED"), absolute_score=3000.0),
                SimpleNamespace(judge_result=SimpleNamespace(value="WRONG_ANSWER"), absolute_score=5000.0),
            ]
        },
    )

    assert payload["ok"] is True
    assert payload["metrics"]["raw_score"] == pytest.approx(4000.0)
    assert payload["metrics"]["reward"] == pytest.approx(4000.0 / 1500.0)
    assert payload["artifacts"]["accepted"] == "1"


def test_ahc_worker_error_payload_includes_program_diagnostics(tmp_path: Path) -> None:
    from openevolve_adapted.examples.ahc.evaluators import _evaluator_worker

    program_path = tmp_path / "program.cpp"
    program_path.write_text("int main() { return 0; }\n", encoding="utf-8")

    payload = _evaluator_worker._error_payload(
        "compile failed",
        artifacts=_evaluator_worker._program_diagnostics(str(program_path)),
    )

    assert payload["ok"] is False
    assert payload["artifacts"]["program_length"] == str(len("int main() { return 0; }\n"))
    assert payload["artifacts"]["contains_main"] == "True"
    assert payload["artifacts"]["first_line"] == "int main() { return 0; }"
    assert payload["artifacts"]["last_line"] == "int main() { return 0; }"
    assert "program_sha256" in payload["artifacts"]


def test_ahc_compiler_candidates_prefer_site_path_and_honor_override(tmp_path: Path) -> None:
    for filename in ("g++-12", "g++"):
        compiler = tmp_path / filename
        compiler.touch(mode=0o755)
    env = {"PATH": str(tmp_path)}
    assert compiler_shim.compiler_candidates(env) == [
        ("PATH:g++-12", str(tmp_path / "g++-12"), False),
        ("PATH:g++", str(tmp_path / "g++"), False),
        ("/usr/bin/g++", "/usr/bin/g++", False),
    ]
    explicit = str(tmp_path / "custom-g++")
    env["AHC_GXX12_COMPILER"] = explicit
    assert compiler_shim.compiler_candidates(env) == [("AHC_GXX12_COMPILER", explicit, True)]


def test_ahc_compiler_selector_skips_conda_compilers(monkeypatch, tmp_path: Path) -> None:
    conda_root = tmp_path / "micromamba"
    conda_gpp = conda_root / "envs" / "discovery-frontier" / "bin" / "g++"
    system_gpp = tmp_path / "system" / "bin" / "g++"
    conda_gpp.parent.mkdir(parents=True)
    system_gpp.parent.mkdir(parents=True)
    conda_gpp.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    system_gpp.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    conda_gpp.chmod(0o755)
    system_gpp.chmod(0o755)

    monkeypatch.setenv("MAMBA_ROOT_PREFIX", str(conda_root))
    monkeypatch.setattr(
        compiler_shim,
        "compiler_candidates",
        lambda env=None: [
            ("conda", str(conda_gpp), False),
            ("system", str(system_gpp), False),
        ],
    )

    def fake_probe(compiler: str, source: str, timeout_s: int = 20):
        return compiler_shim.ProbeResult(compiler, source, compiler == str(system_gpp), "ok")

    monkeypatch.setattr(compiler_shim, "probe_compiler", fake_probe)

    selected = compiler_shim.select_compiler()

    assert selected.compiler == str(system_gpp)
    assert compiler_shim.is_conda_compiler(str(conda_gpp))
    assert not compiler_shim.is_conda_compiler(str(system_gpp))


def test_ahc_compiler_selector_allows_explicit_compiler(monkeypatch, tmp_path: Path) -> None:
    conda_root = tmp_path / "micromamba"
    explicit_gpp = conda_root / "envs" / "discovery-frontier" / "bin" / "g++"
    explicit_gpp.parent.mkdir(parents=True)
    explicit_gpp.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    explicit_gpp.chmod(0o755)

    env = {
        "MAMBA_ROOT_PREFIX": str(conda_root),
        "AHC_GXX12_COMPILER": str(explicit_gpp),
    }
    monkeypatch.setattr(
        compiler_shim,
        "probe_compiler",
        lambda compiler, source, timeout_s=20: compiler_shim.ProbeResult(
            compiler, source, True, "ok"
        ),
    )

    selected = compiler_shim.select_compiler(env)

    assert selected.compiler == str(explicit_gpp)


def test_ahc_compiler_selector_warns_once_for_explicit_conda_compiler(
    capsys, monkeypatch, tmp_path: Path
) -> None:
    conda_root = tmp_path / "micromamba"
    explicit_gpp = conda_root / "envs" / "discovery-frontier" / "bin" / "g++"
    explicit_gpp.parent.mkdir(parents=True)
    explicit_gpp.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    explicit_gpp.chmod(0o755)
    env = {
        "MAMBA_ROOT_PREFIX": str(conda_root),
        "AHC_GXX12_COMPILER": str(explicit_gpp),
    }
    probe_calls = 0

    def fake_probe(compiler: str, source: str, timeout_s: int = 20):
        nonlocal probe_calls
        probe_calls += 1
        return compiler_shim.ProbeResult(compiler, source, True, "ok")

    monkeypatch.setattr(compiler_shim, "probe_compiler", fake_probe)

    assert compiler_shim.select_compiler(env).compiler == str(explicit_gpp)
    assert compiler_shim.select_compiler(env).compiler == str(explicit_gpp)

    stderr = capsys.readouterr().err
    assert stderr.count("AHC_GXX12_COMPILER appears to be inside") == 1
    assert probe_calls == 1


def test_ahc_compiler_selector_falls_through_on_probe_failure(
    monkeypatch, tmp_path: Path
) -> None:
    bad = tmp_path / "bad" / "g++"
    good = tmp_path / "good" / "g++"
    bad.parent.mkdir(parents=True)
    good.parent.mkdir(parents=True)
    bad.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    good.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    bad.chmod(0o755)
    good.chmod(0o755)
    monkeypatch.setattr(
        compiler_shim,
        "compiler_candidates",
        lambda env=None: [("bad", str(bad), False), ("good", str(good), False)],
    )
    monkeypatch.setattr(
        compiler_shim,
        "probe_compiler",
        lambda compiler, source, timeout_s=20: compiler_shim.ProbeResult(
            compiler,
            source,
            compiler == str(good),
            "ok" if compiler == str(good) else "cannot find -lgmpxx",
        ),
    )

    selected = compiler_shim.select_compiler({})

    assert selected.compiler == str(good)


def test_ahc_compiler_selector_reuses_cached_probe(monkeypatch, tmp_path: Path) -> None:
    good = tmp_path / "good" / "g++"
    good.parent.mkdir(parents=True)
    good.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    good.chmod(0o755)
    probe_calls = 0
    monkeypatch.setattr(
        compiler_shim,
        "compiler_candidates",
        lambda env=None: [("good", str(good), False)],
    )

    def fake_probe(compiler: str, source: str, timeout_s: int = 20):
        nonlocal probe_calls
        probe_calls += 1
        return compiler_shim.ProbeResult(compiler, source, True, "ok")

    monkeypatch.setattr(compiler_shim, "probe_compiler", fake_probe)

    assert compiler_shim.select_compiler({}).compiler == str(good)
    assert compiler_shim.select_compiler({}).compiler == str(good)
    assert probe_calls == 1


def test_ahc_compiler_selector_fails_with_all_candidates_listed(monkeypatch) -> None:
    monkeypatch.setattr(
        compiler_shim,
        "compiler_candidates",
        lambda env=None: [("a", "/no/a", False), ("b", "/no/b", False)],
    )
    monkeypatch.setattr(
        compiler_shim,
        "probe_compiler",
        lambda compiler, source, timeout_s=20: compiler_shim.ProbeResult(
            compiler, source, False, f"link fail: {source}"
        ),
    )

    with pytest.raises(compiler_shim.CompilerSelectionError) as exc:
        compiler_shim.select_compiler({})

    message = str(exc.value)
    assert "/no/a" in message and "link fail: a" in message
    assert "/no/b" in message and "link fail: b" in message
    assert "AHC_GXX12_COMPILER" in message


def test_ahc_compiler_shim_rewrites_stale_file(tmp_path: Path) -> None:
    shim_dir = tmp_path / "shim"
    shim_dir.mkdir()
    shim = shim_dir / "g++-12"
    shim.write_text("#!/bin/sh\nexec /old/g++ \"$@\"\n", encoding="utf-8")

    compiler_shim.write_gpp12_shim("/new/g++", shim_dir)

    assert shim.read_text(encoding="utf-8") == "#!/bin/sh\nexec /new/g++ \"$@\"\n"
    assert os.access(shim, os.X_OK)


def test_ahc_compiler_shim_quotes_compiler_path_and_repairs_permissions(tmp_path: Path) -> None:
    shim_dir = tmp_path / "shim"
    compiler = str(tmp_path / "path with spaces" / "g++")

    shim = compiler_shim.write_gpp12_shim(compiler, shim_dir)
    assert shim.read_text(encoding="utf-8") == f"#!/bin/sh\nexec '{compiler}' \"$@\"\n"

    shim.chmod(0o644)
    compiler_shim.write_gpp12_shim(compiler, shim_dir)
    assert os.access(shim, os.X_OK)


def test_ahc_compiler_shim_cleans_temp_file_on_atomic_replace_failure(
    monkeypatch, tmp_path: Path
) -> None:
    shim_dir = tmp_path / "shim"

    def fail_replace(src, dst):
        raise OSError("replace failed")

    monkeypatch.setattr(compiler_shim.os, "replace", fail_replace)

    with pytest.raises(OSError, match="replace failed"):
        compiler_shim.write_gpp12_shim("/new/g++", shim_dir)

    assert list(shim_dir.iterdir()) == []


def test_ahc_configs_do_not_copy_dead_lib_folder() -> None:
    config_dir = ROOT / "openevolve_adapted" / "examples" / "ahc" / "configs"
    config_paths = sorted(config_dir.glob("*.yaml"))
    assert [path.name for path in config_paths] == ["ahc039.yaml", "ahc058.yaml"]
    offenders = []
    for path in config_paths:
        text = path.read_text(encoding="utf-8")
        if "../lib" in text or "copy_folders" in text:
            offenders.append(path.name)

    assert offenders == []
