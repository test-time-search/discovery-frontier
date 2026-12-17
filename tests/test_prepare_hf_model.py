import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/config/prepare_hf_model.sh"
LOCK = SCRIPT.with_name("qwen3_8b.lock.json")
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
SHARD = "model-00001-of-00002.safetensors"


def write_model(root):
    root.mkdir()
    (root / "config.json").write_text('{"model_type": "qwen3"}')
    (root / "generation_config.json").write_text('{"top_k": 10}')
    (root / "vocab.json").write_text('{"x": 0}')
    (root / "merges.txt").write_text("a b\n")
    (root / "tokenizer.json").write_text('{"model": {"vocab": {"x": 0}}}')
    (root / "tokenizer_config.json").write_text('{"chat_template": "{{ messages }}"}')
    mapping = {}
    for num, key in enumerate(["layer.a", "layer.b"], 1):
        shard = f"model-{num:05}-of-00002.safetensors"
        mapping[key] = shard
        header = json.dumps({key: {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}}).encode()
        header += b" " * (-len(header) % 8)
        (root / shard).write_bytes(len(header).to_bytes(8, "little") + header + b"x")
    (root / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 2}, "weight_map": mapping}))


def test_published_lock_matches_experiment():
    lock = json.loads(LOCK.read_text())
    assert lock["revision"] == REVISION
    assert lock["repo_id"] == "Qwen/Qwen3-8B"
    assert set(lock["files"]) == {
        "config.json", "generation_config.json", "merges.txt", "model.safetensors.index.json",
        "tokenizer.json", "tokenizer_config.json", "vocab.json",
        *(f"model-{i:05}-of-00005.safetensors" for i in range(1, 6)),
    }
    assert sum(f["bytes"] for f in lock["files"].values()) == 16_397_431_693
    for entry in lock["files"].values():
        assert len(bytes.fromhex(entry["sha256"])) == 32


@pytest.fixture
def cache(tmp_path):
    source = tmp_path / "source"
    write_model(source)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # Exercise the real scripts with a tiny local lock, without a runtime pin override.
    shutil.copy(SCRIPT, bin_dir)
    shutil.copy(SCRIPT.with_name("validate_hf_model.py"), bin_dir)
    lock = json.loads(LOCK.read_text())
    lock["files"] = {
        p.name: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        for p in source.iterdir()
    }
    (bin_dir / LOCK.name).write_text(json.dumps(lock))
    hf = bin_dir / "hf"
    hf.write_text(
        '#!/bin/bash\nset -eu\n'
        '[[ "$1" == download && "$2" == Qwen/Qwen3-8B && "$3" == --revision ]]\n'
        f'[[ "$4" == "{REVISION}" && "$5" == --local-dir && "$#" == 6 ]]\n'
        'echo download >> "$FAKE_LOG"\n'
        'sleep 0.05\n'
        'cp -R "$FAKE_SOURCE" "$6"\n'
        'exit "${FAKE_EXIT:-0}"\n'
    )
    hf.chmod(0o755)
    parent = tmp_path / "shared"
    parent.mkdir()
    target = parent / "Qwen3-8B"
    log = tmp_path / "downloads"
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}",
           "FAKE_SOURCE": str(source), "FAKE_LOG": str(log)}
    return target, source, log, env


def prepare_command(target, force=0):
    script = target.parent.parent / "bin" / SCRIPT.name
    return ["bash", str(script), "Qwen/Qwen3-8B", str(target), str(force)]


def prepare(target, env, force=0):
    return subprocess.run(prepare_command(target, force),
                          env=env, capture_output=True, text=True, timeout=15)


@pytest.mark.parametrize("has_lock", [False, True])
def test_complete_read_only_cache_is_reused(cache, has_lock):
    target, source, log, env = cache
    shutil.copytree(source, target)
    lock = target.with_suffix(".download.lock")
    if has_lock:
        lock.write_text("shared lock")
        lock.chmod(0o444)
    target.parent.chmod(0o555)
    try:
        result = prepare(target, env)
        assert result.returncode == 0, result.stderr
        assert "Using model" in result.stdout
        assert not log.exists()
        if has_lock:
            assert lock.read_text() == "shared lock"
        else:
            assert not lock.exists()
    finally:
        target.parent.chmod(0o755)


@pytest.mark.parametrize("missing", ["config-only", "model.safetensors.index.json",
                                      "tokenizer.json", "tokenizer_config.json", SHARD, "truncated-shard",
                                      "wrong-weight-map", "missing-index-entries"])
def test_incomplete_cache_is_replaced(cache, missing):
    target, source, log, env = cache
    shutil.copytree(source, target)
    if missing == "config-only":
        for path in target.iterdir():
            if path.name != "config.json":
                path.unlink()
    elif missing == "truncated-shard":
        shard = target / SHARD
        shard.write_bytes(shard.read_bytes()[:-1])
    elif missing == "missing-index-entries":
        (target / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"layer.a": SHARD}}))
    elif missing == "wrong-weight-map":
        (target / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"unknown": SHARD}}))
    else:
        (target / missing).unlink()
    result = prepare(target, env)
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("Prepared model")
    assert log.read_text().splitlines() == ["download"]
    assert prepare(target, env).returncode == 0
    assert log.read_text().splitlines() == ["download"]


@pytest.mark.parametrize("revision", ["main", REVISION[:8]])
def test_invalid_pin_stops_before_download(cache, revision):
    target, _, log, env = cache
    lock = target.parent.parent / "bin" / LOCK.name
    lock.write_text(lock.read_text().replace(REVISION, revision))
    result = prepare(target, env)
    assert result.returncode != 0
    assert "pinned Qwen/Qwen3-8B commit" in result.stderr
    assert not log.exists() and not target.exists()


@pytest.mark.parametrize(("name", "old", "new"), [
    (SHARD, b"x", b"y"),
    ("tokenizer.json", b'"x"', b'"y"'),
    ("tokenizer_config.json", b"messages", b"MESSAGES"),
    ("generation_config.json", b"10", b"11"),
    ("vocab.json", b'"x"', b'"y"'),
    ("merges.txt", b"a b", b"b a"),
])
def test_same_size_substitution_is_replaced(cache, name, old, new):
    target, source, log, env = cache
    shutil.copytree(source, target)
    file = target / name
    original = file.read_bytes()
    changed = original.replace(old, new)
    assert changed != original and len(changed) == len(original)
    file.write_bytes(changed)
    result = prepare(target, env)
    assert result.returncode == 0, result.stderr
    assert "SHA-256" in result.stderr
    assert file.read_bytes() == original
    assert log.read_text().splitlines() == ["download"]


@pytest.mark.parametrize("failure", ["download", "validation", "digest", "override"])
def test_failed_refresh_keeps_existing_cache(cache, failure):
    target, source, log, env = cache
    shutil.copytree(source, target)
    if failure == "download":
        env["FAKE_EXIT"] = "1"
    elif failure == "digest":
        shard = source / SHARD
        shard.write_bytes(shard.read_bytes()[:-1] + b"y")
    elif failure == "override":
        (source / "chat_template.jinja").write_text("override")
    else:
        (source / SHARD).unlink()
    result = prepare(target, env, force=1)
    assert result.returncode != 0
    assert (target / SHARD).is_file()
    assert prepare(target, env).returncode == 0
    assert log.read_text().splitlines() == ["download"]
    assert not list(target.parent.glob(".model-download.*"))


def test_concurrent_downloads_publish_once(cache):
    target, _, log, env = cache
    command = prepare_command(target)
    children = [subprocess.Popen(command, env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, text=True) for _ in range(2)]
    for child in children:
        _, stderr = child.communicate(timeout=15)
        assert child.returncode == 0, stderr
    assert log.read_text().splitlines() == ["download"]
