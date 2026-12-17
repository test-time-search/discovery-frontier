import hashlib
import json
from pathlib import Path
import runpy

import pytest

from openevolve_adapted.examples.ahc import problem_assets as assets
from upstream_reference_support import reference_root


def test_checkout_contains_pinned_ahc058_resources(tmp_path, monkeypatch):
    monkeypatch.setenv("SAVE_PATH", str(tmp_path / "run-data"))
    monkeypatch.setenv("DISCOVERY_DATA_ROOT", str(tmp_path / "site-data"))
    monkeypatch.delenv("TT_DISCOVER_REFERENCE", raising=False)

    root = Path(assets.__file__).parent
    problem = assets.problem_directory()
    assert problem == root / "lib/problems/ahc058"
    assert sum(path.is_file() for path in problem.rglob("*")) == 120
    assert json.loads((problem / "data.json").read_text())["metadata"]["problem_id"] == "ahc058"
    assert assets.PROMPT_FILE == root / "ahc058_prompt.txt"
    assert hashlib.sha256(assets.read_prompt().encode()).hexdigest() == assets.PROMPT_SHA256
    assert not list(tmp_path.iterdir())


def test_missing_and_modified_resources_fail_validation(tmp_path, monkeypatch):
    prompt = tmp_path / "prompt.txt"
    problem = tmp_path / "problem"
    monkeypatch.setattr(assets, "PROMPT_FILE", prompt)
    monkeypatch.setattr(assets, "PROBLEM_DIR", problem)
    with pytest.raises(FileNotFoundError):
        assets.read_prompt()
    with pytest.raises(FileNotFoundError):
        assets.problem_directory()
    prompt.write_text("a different prompt")
    problem.mkdir()
    with pytest.raises(ValueError, match="prompt differs"):
        assets.read_prompt()
    with pytest.raises(ValueError, match="problem tree differs"):
        assets.problem_directory()


def test_shipped_ahc058_inputs_match_independent_upstream():
    source = reference_root() / "examples/ahc"
    assert assets.read_prompt() == runpy.run_path(str(source / "prompt.py"))["AHC058_PROMPT"]

    problem = assets.problem_directory()
    upstream = source / "lib/problems/ahc058"
    files = {path.relative_to(problem) for path in problem.rglob("*") if path.is_file()}
    assert files == {
        path.relative_to(upstream)
        for path in upstream.rglob("*") if path.is_file() and path.name != ".DS_Store"
    }
    for path in sorted(files):
        assert (problem / path).read_bytes() == (upstream / path).read_bytes(), path
