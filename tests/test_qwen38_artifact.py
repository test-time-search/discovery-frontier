from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import pytest

from slime.utils import qwen38_artifact as artifact
from tools import bridge060_qwen38_27b_capacity as capacity


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def safetensors_header_reader(monkeypatch):
    # The local CPU test environment need not install the HPC safetensors package.
    # Exercise the same safe_open context/key API using real miniature shard files.
    module = ModuleType("safetensors")

    class HeaderReader:
        def __init__(self, path, *, framework, device):
            assert (framework, device) == ("pt", "cpu")
            data = Path(path).read_bytes()
            length = int.from_bytes(data[:8], "little")
            self.header = json.loads(data[8 : 8 + length])

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def keys(self):
            return [key for key in self.header if key != "__metadata__"]

    module.safe_open = HeaderReader
    monkeypatch.setitem(sys.modules, "safetensors", module)


def _write_shard(path, key, shape):
    size = math.prod(shape) * 4
    header = json.dumps(
        {key: {"dtype": "F32", "shape": shape, "data_offsets": [0, size]}}
    ).encode()
    header += b" " * (-len(header) % 8)
    path.write_bytes(len(header).to_bytes(8, "little") + header + bytes(size))


@pytest.fixture
def text_artifact(tmp_path, monkeypatch, safetensors_header_reader):
    monkeypatch.setattr(artifact, "EXPECTED_TEXT_TENSOR_COUNT", 2)
    monkeypatch.setattr(artifact, "EXPECTED_TEXT_PARAMETER_COUNT", 4)
    (tmp_path / "config.json").write_text('{"model_type":"qwen3_5_text"}')
    _write_shard(tmp_path / "a.safetensors", "model.embed_tokens.weight", [1, 2])
    _write_shard(tmp_path / "b.safetensors", "model.norm.weight", [2])
    weight_map = {
        "model.norm.weight": "b.safetensors",
        "model.embed_tokens.weight": "a.safetensors",
    }
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        (tmp_path / name).write_text(name)
    marker = {
        "schema": artifact.ARTIFACT_MARKER_SCHEMA,
        "source_model": artifact.SOURCE_MODEL,
        "source_revision": artifact.SOURCE_REVISION,
        "source_contract": {
            "config_sha256": artifact.SOURCE_CONFIG_SHA256,
            "weight_index_sha256": artifact.SOURCE_INDEX_SHA256,
            "tensor_count": artifact.SOURCE_TENSOR_COUNT,
            "tensor_categories": {
                "text": artifact.SOURCE_TEXT_TENSOR_COUNT,
                "vision": artifact.SOURCE_VISION_TENSOR_COUNT,
                "mtp": artifact.SOURCE_MTP_TENSOR_COUNT,
            },
        },
        "artifact_identity": artifact._text_artifact_identity(tmp_path),
    }
    (tmp_path / artifact.ARTIFACT_MARKER_NAME).write_text(json.dumps(marker))
    return tmp_path


def test_artifact_import_does_not_import_test_tools_or_gpu_dependencies():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import slime.utils.qwen38_artifact; "
            "assert not any(k == 'tools' or k.startswith('tools.') "
            "or k.split('.')[0] in ('torch', 'safetensors', 'ray', 'sglang', 'megatron') "
            "for k in sys.modules)",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_capacity_direct_script_import_works_with_empty_pythonpath(tmp_path):
    env = {**os.environ, "PYTHONPATH": ""}
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools/bridge060_qwen38_27b_capacity.py"), "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "--shared-artifact" in result.stdout


@pytest.mark.parametrize(
    "name",
    [
        "SOURCE_MODEL",
        "SOURCE_REVISION",
        "SOURCE_CONFIG_SHA256",
        "SOURCE_INDEX_SHA256",
        "SOURCE_TENSOR_COUNT",
        "SOURCE_TEXT_TENSOR_COUNT",
        "SOURCE_VISION_TENSOR_COUNT",
        "SOURCE_MTP_TENSOR_COUNT",
        "ARTIFACT_MARKER_SCHEMA",
        "ARTIFACT_MARKER_NAME",
        "EXPECTED_TEXT_TENSOR_COUNT",
        "EXPECTED_TEXT_PARAMETER_COUNT",
        "_sha256_file",
        "_string_set_sha256",
        "_json_sha256",
        "_safetensors_header",
        "_text_artifact_identity",
        "validate_shared_artifact",
    ],
)
def test_capacity_keeps_existing_import_surface_as_aliases(name):
    assert getattr(capacity, name) is getattr(artifact, name)


def test_artifact_identity_preserves_serialization_and_existing_marker(text_artifact):
    def digest_file(name):
        return hashlib.sha256((text_artifact / name).read_bytes()).hexdigest()

    metadata = [
        {
            "key": "model.embed_tokens.weight",
            "shard": "a.safetensors",
            "dtype": "F32",
            "shape": [1, 2],
        },
        {
            "key": "model.norm.weight",
            "shard": "b.safetensors",
            "dtype": "F32",
            "shape": [2],
        },
    ]
    shards = [
        {"name": name, "size_bytes": (text_artifact / name).stat().st_size}
        for name in ("a.safetensors", "b.safetensors")
    ]
    expected = {
        "config_json_sha256": digest_file("config.json"),
        "weight_index_sha256": digest_file("model.safetensors.index.json"),
        "tensor_key_set_sha256": hashlib.sha256(
            b"model.embed_tokens.weight\nmodel.norm.weight\n"
        ).hexdigest(),
        "tensor_metadata_sha256": hashlib.sha256(
            json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "tensor_count": 2,
        "shard_count": 2,
        "total_shard_bytes": sum(row["size_bytes"] for row in shards),
        "shards": shards,
        "tokenizer_files_sha256": {
            name: digest_file(name)
            for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
        },
        "parameter_count": 4,
    }
    marker_path = text_artifact / artifact.ARTIFACT_MARKER_NAME
    marker_before = marker_path.read_bytes()
    assert artifact._text_artifact_identity(text_artifact) == expected
    assert capacity._text_artifact_identity(text_artifact) == expected
    validated = artifact.validate_shared_artifact(text_artifact)
    assert validated == {
        "marker": json.loads(marker_before),
        "artifact_identity": expected,
    }
    assert capacity.validate_shared_artifact(text_artifact) == validated
    assert marker_path.read_bytes() == marker_before


@pytest.mark.parametrize("field", ["schema", "source_model", "source_revision"])
def test_shared_artifact_rejects_marker_identity_mismatch(text_artifact, field):
    marker_path = text_artifact / artifact.ARTIFACT_MARKER_NAME
    marker = json.loads(marker_path.read_text())
    marker[field] = "unexpected"
    marker_path.write_text(json.dumps(marker))
    with pytest.raises(ValueError, match="artifact marker identity mismatch"):
        artifact.validate_shared_artifact(text_artifact)


def test_shared_artifact_rejects_source_contract_mismatch(text_artifact):
    marker_path = text_artifact / artifact.ARTIFACT_MARKER_NAME
    marker = json.loads(marker_path.read_text())
    marker["source_contract"]["tensor_categories"]["text"] += 1
    marker_path.write_text(json.dumps(marker))
    with pytest.raises(ValueError, match="source contract does not match"):
        artifact.validate_shared_artifact(text_artifact)


@pytest.mark.parametrize(
    "filename", ["config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]
)
def test_shared_artifact_rejects_changed_config_or_tokenizer(text_artifact, filename):
    path = text_artifact / filename
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="contents differ from its ready marker"):
        artifact.validate_shared_artifact(text_artifact)


@pytest.mark.parametrize(
    "filename, message",
    [
        (artifact.ARTIFACT_MARKER_NAME, "artifact is unavailable"),
        ("config.json", "missing config.json or its weight index"),
        ("model.safetensors.index.json", "missing config.json or its weight index"),
        ("a.safetensors", "missing shards"),
        ("tokenizer.json", "missing tokenizer file"),
    ],
)
def test_shared_artifact_rejects_missing_files(text_artifact, filename, message):
    (text_artifact / filename).unlink()
    with pytest.raises(FileNotFoundError, match=message):
        artifact.validate_shared_artifact(text_artifact)


def test_artifact_rejects_index_header_key_mismatch(text_artifact):
    path = text_artifact / "model.safetensors.index.json"
    index = json.loads(path.read_text())
    index["weight_map"]["incorrect.weight"] = index["weight_map"].pop("model.norm.weight")
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="index does not match its shard headers"):
        artifact.validate_shared_artifact(text_artifact)


def test_artifact_rejects_incorrect_shard_assignment(text_artifact):
    path = text_artifact / "model.safetensors.index.json"
    index = json.loads(path.read_text())
    index["weight_map"]["model.norm.weight"] = "a.safetensors"
    index["weight_map"]["model.embed_tokens.weight"] = "b.safetensors"
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="shard header/index mismatch"):
        artifact.validate_shared_artifact(text_artifact)


def test_artifact_rejects_changed_parameter_count(text_artifact):
    _write_shard(text_artifact / "b.safetensors", "model.norm.weight", [3])
    with pytest.raises(ValueError, match="invalid parameter count: expected=4 observed=5"):
        artifact.validate_shared_artifact(text_artifact)


@pytest.mark.parametrize(
    "data, message",
    [
        (b"short", "header length prefix"),
        ((0).to_bytes(8, "little"), "header length:"),
        ((100).to_bytes(8, "little") + b"{}", "header length:"),
        ((2).to_bytes(8, "little") + b"[]", "header object"),
    ],
)
def test_safetensors_header_rejects_invalid_input(tmp_path, data, message):
    path = tmp_path / "broken.safetensors"
    path.write_bytes(data)
    with pytest.raises(ValueError, match=message):
        artifact._safetensors_header(path)


def test_saved_tensor_keys_rejects_empty_directory(tmp_path, safetensors_header_reader):
    with pytest.raises(ValueError, match="no safetensors weights found"):
        artifact._saved_tensor_keys(tmp_path)
