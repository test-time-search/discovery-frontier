from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_checker():
    module_path = Path(__file__).resolve().parents[1] / "tools" / "check_no_secrets.py"
    spec = importlib.util.spec_from_file_location("check_no_secrets", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_detects_wandb_token(tmp_path: Path):
    checker = _load_checker()
    path = tmp_path / "leak.out"
    path.write_text("WANDB_API_KEY=wandb_v1_" + "a" * 40, encoding="utf-8")

    findings = checker._scan_file(path)

    assert findings


def test_detects_active_wandb_key_cli_in_shell(tmp_path: Path):
    checker = _load_checker()
    path = tmp_path / "run.sh"
    path.write_text("python train.py --wandb-key ${WANDB_API_KEY}\n", encoding="utf-8")

    findings = checker._scan_file(path)

    assert findings


def test_ignores_commented_wandb_key_cli(tmp_path: Path):
    checker = _load_checker()
    path = tmp_path / "run.sh"
    path.write_text("# python train.py --wandb-key ${WANDB_API_KEY}\n", encoding="utf-8")

    findings = checker._scan_file(path)

    assert not findings
