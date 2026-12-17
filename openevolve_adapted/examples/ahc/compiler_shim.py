from __future__ import annotations

import argparse
import contextlib
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


TASK_DIR = Path(__file__).resolve().parent
DEFAULT_SHIM_DIR = TASK_DIR / ".ahc_bin"
_PROBED: ProbeResult | None = None
_WARNED_EXPLICIT_CONDA: set[str] = set()


@dataclass(frozen=True)
class ProbeResult:
    compiler: str
    source: str
    success: bool
    reason: str


class CompilerSelectionError(RuntimeError):
    pass


def _norm_path(path: str) -> str:
    return path.replace("\\", "/")


def _within_prefix(path: str, prefix: str | None) -> bool:
    if not prefix:
        return False
    norm_path = _norm_path(os.path.abspath(path))
    norm_prefix = _norm_path(os.path.abspath(prefix)).rstrip("/") + "/"
    return norm_path.startswith(norm_prefix)


def is_conda_compiler(path: str, env: dict[str, str] | None = None) -> bool:
    """Return True for compilers that appear to come from conda/micromamba.

    Prefix checks cover normal conda setups. The path substring fallback is
    intentionally conservative and may false-positive on unusual system paths;
    use AHC_GXX12_COMPILER to override explicitly in those environments.
    """
    env = os.environ if env is None else env
    if not path:
        return False
    if _within_prefix(path, env.get("CONDA_PREFIX")):
        return True
    if _within_prefix(path, env.get("MAMBA_ROOT_PREFIX")):
        return True
    norm = _norm_path(path)
    return "/envs/" in norm or "/micromamba/" in norm or "/conda/" in norm


def _dedupe_candidates(candidates: Iterable[tuple[str, str, bool]]) -> list[tuple[str, str, bool]]:
    seen: set[str] = set()
    unique: list[tuple[str, str, bool]] = []
    for source, compiler, allow_conda in candidates:
        if not compiler:
            continue
        key = _norm_path(os.path.abspath(compiler))
        if key in seen:
            continue
        seen.add(key)
        unique.append((source, compiler, allow_conda))
    return unique


def compiler_candidates(env: dict[str, str] | None = None) -> list[tuple[str, str, bool]]:
    env = os.environ if env is None else env
    explicit = env.get("AHC_GXX12_COMPILER")
    if explicit:
        return [("AHC_GXX12_COMPILER", explicit, True)]

    candidates: list[tuple[str, str, bool]] = []
    search_path = env.get("PATH")
    gpp12 = shutil.which("g++-12", path=search_path)
    if gpp12:
        candidates.append(("PATH:g++-12", gpp12, False))
    gpp = shutil.which("g++", path=search_path)
    if gpp:
        candidates.append(("PATH:g++", gpp, False))
    candidates.append(("/usr/bin/g++", "/usr/bin/g++", False))
    return _dedupe_candidates(candidates)


def probe_compiler(compiler: str, source: str, timeout_s: int = 20) -> ProbeResult:
    compiler_path = Path(compiler)
    if not compiler_path.exists():
        return ProbeResult(compiler, source, False, "compiler path does not exist")
    if not os.access(compiler, os.X_OK):
        return ProbeResult(compiler, source, False, "compiler path is not executable")

    with tempfile.TemporaryDirectory(prefix="ahc_gxx_probe_") as tmp:
        tmp_dir = Path(tmp)
        src = tmp_dir / "probe.cpp"
        exe = tmp_dir / "probe"
        src.write_text("int main() { return 0; }\n", encoding="utf-8")
        cmd = [compiler, "-std=c++20", str(src), "-lgmpxx", "-lgmp", "-o", str(exe)]
        try:
            completed = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except Exception as exc:
            return ProbeResult(compiler, source, False, f"probe launch failed: {exc}")
    if completed.returncode != 0:
        stderr = (completed.stderr or "").strip()
        stdout = (completed.stdout or "").strip()
        detail = stderr or stdout or f"exit code {completed.returncode}"
        return ProbeResult(compiler, source, False, detail[:1200])
    return ProbeResult(compiler, source, True, "ok")


def select_compiler(env: dict[str, str] | None = None) -> ProbeResult:
    global _PROBED

    env = os.environ if env is None else env
    explicit = env.get("AHC_GXX12_COMPILER")
    if _PROBED is not None:
        if not explicit or os.path.abspath(explicit) == os.path.abspath(_PROBED.compiler):
            return _PROBED

    failures: list[ProbeResult] = []
    for source, compiler, allow_conda in compiler_candidates(env):
        is_conda = is_conda_compiler(compiler, env)
        if allow_conda and is_conda and compiler not in _WARNED_EXPLICIT_CONDA:
            print(
                "[compiler_shim] WARN: AHC_GXX12_COMPILER appears to be inside "
                f"conda/micromamba: {compiler}",
                file=sys.stderr,
            )
            _WARNED_EXPLICIT_CONDA.add(compiler)
        if not allow_conda and is_conda:
            failures.append(ProbeResult(compiler, source, False, "skipped conda/micromamba compiler"))
            continue
        result = probe_compiler(compiler, source)
        if result.success:
            _PROBED = result
            return result
        failures.append(result)

    lines = ["Unable to find an AHC C++ compiler that passes the gmp link probe."]
    for result in failures:
        lines.append(f"- {result.source}: {result.compiler}: {result.reason}")
    lines.append("Set AHC_GXX12_COMPILER to the absolute path of a C++20 compiler with GMP support.")
    raise CompilerSelectionError("\n".join(lines))


def write_gpp12_shim(compiler: str, shim_dir: str | Path) -> Path:
    shim_dir = Path(shim_dir)
    shim_dir.mkdir(parents=True, exist_ok=True)
    shim_path = shim_dir / "g++-12"
    if os.path.abspath(str(shim_path)) == os.path.abspath(compiler):
        raise CompilerSelectionError(f"Refusing to create recursive g++-12 shim: {shim_path}")
    script = f"#!/bin/sh\nexec {shlex.quote(compiler)} \"$@\"\n"
    needs_write = not shim_path.exists() or shim_path.read_text(encoding="utf-8", errors="ignore") != script
    if needs_write:
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile("w", dir=str(shim_dir), delete=False, encoding="utf-8") as tmp:
                tmp.write(script)
                tmp_path = Path(tmp.name)
            tmp_path.chmod(0o755)
            os.replace(tmp_path, shim_path)
            tmp_path = None
        finally:
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    tmp_path.unlink()
    if not os.access(shim_path, os.X_OK):
        shim_path.chmod(0o755)
    return shim_path


def ensure_gpp12_shim(shim_dir: str | Path | None = None) -> Path:
    """Select a compiler and write/refresh the g++-12 compatibility shim.

    Side effect: exports AHC_GXX12_COMPILER and AHC_GXX12_SHIM_DIR into
    os.environ so later calls and child-process environments use the resolved
    compiler consistently.
    """
    selected = select_compiler()
    shim_dir = Path(shim_dir or os.environ.get("AHC_GXX12_SHIM_DIR") or DEFAULT_SHIM_DIR)
    write_gpp12_shim(selected.compiler, shim_dir)
    os.environ["AHC_GXX12_COMPILER"] = selected.compiler
    os.environ["AHC_GXX12_SHIM_DIR"] = str(shim_dir)
    return shim_dir


def _shell_exports(shim_dir: Path, compiler: str) -> str:
    return "\n".join(
        [
            f"export AHC_GXX12_COMPILER={shlex.quote(compiler)}",
            f"export AHC_GXX12_SHIM_DIR={shlex.quote(str(shim_dir))}",
            f"export PATH={shlex.quote(str(shim_dir))}:\"${{PATH}}\"",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Select and install the AHC g++-12 compatibility shim.")
    parser.add_argument("--shim-dir", default=os.environ.get("AHC_GXX12_SHIM_DIR") or str(DEFAULT_SHIM_DIR))
    parser.add_argument("--print-shell", action="store_true", help="Print shell exports for eval.")
    args = parser.parse_args(argv)

    try:
        shim_dir = ensure_gpp12_shim(args.shim_dir)
    except CompilerSelectionError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    compiler = os.environ["AHC_GXX12_COMPILER"]
    if args.print_shell:
        print(_shell_exports(shim_dir, compiler))
    else:
        print(f"g++-12 shim: {shim_dir / 'g++-12'} -> {compiler}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
