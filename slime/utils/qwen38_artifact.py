"""Pinned Qwen3.8-27B text artifact validation shared by runtime and tools.

This module deliberately has no dependency on preparation or smoke entrypoints.
Reading tensor keys imports safetensors lazily; importing the checks is CPU-only.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any


SOURCE_MODEL = "Qwen/Qwen3.8-27B"
SOURCE_REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
ARTIFACT_MARKER_SCHEMA = "qwen38_27b_text_artifact_v1"
ARTIFACT_MARKER_NAME = ".tt_qwen38_artifact_ready.json"
SOURCE_CONFIG_SHA256 = "191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab"
SOURCE_INDEX_SHA256 = "77042094076611b69791a610065f28b7013b8c621795fa86ddccc8bac7d1b9df"
SOURCE_TENSOR_COUNT = 1199
SOURCE_TEXT_TENSOR_COUNT = 851
SOURCE_VISION_TENSOR_COUNT = 333
SOURCE_MTP_TENSOR_COUNT = 15
EXPECTED_TEXT_TENSOR_COUNT = 851
EXPECTED_TEXT_PARAMETER_COUNT = 26_895_998_464


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _string_set_sha256(values: set[str] | list[str]) -> str:
    return hashlib.sha256(("\n".join(sorted(values)) + "\n").encode()).hexdigest()


def _json_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _safetensors_header(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        raw_length = handle.read(8)
        if len(raw_length) != 8:
            raise ValueError(f"invalid safetensors header length prefix: {path}")
        header_length = int.from_bytes(raw_length, byteorder="little", signed=False)
        if header_length <= 0 or header_length > path.stat().st_size - 8:
            raise ValueError(f"invalid safetensors header length: {path}")
        header = json.loads(handle.read(header_length))
    if not isinstance(header, dict):
        raise ValueError(f"invalid safetensors header object: {path}")
    return header


def _saved_tensor_keys(path: Path) -> list[str]:
    from safetensors import safe_open

    keys: list[str] = []
    for shard in sorted(path.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as handle:
            keys.extend(handle.keys())
    if not keys:
        raise ValueError(f"no safetensors weights found under {path}")
    return sorted(keys)


def _text_artifact_identity(text_dir: Path) -> dict[str, Any]:
    config_path = text_dir / "config.json"
    index_path = text_dir / "model.safetensors.index.json"
    if not config_path.is_file() or not index_path.is_file():
        raise FileNotFoundError("27B text artifact is missing config.json or its weight index")
    index = json.loads(index_path.read_text())
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or len(weight_map) != EXPECTED_TEXT_TENSOR_COUNT:
        raise ValueError("27B text artifact weight index has an invalid tensor map")
    if any(not isinstance(key, str) for key in weight_map) or any(
        not isinstance(name, str) for name in weight_map.values()
    ):
        raise ValueError("27B text artifact weight index has invalid shard names")
    shard_names = sorted(set(weight_map.values()))
    if not shard_names:
        raise ValueError("27B text artifact weight index has no shards")
    shard_paths = [text_dir / name for name in shard_names]
    missing_shards = [str(path) for path in shard_paths if not path.is_file()]
    if missing_shards:
        raise FileNotFoundError(f"27B text artifact is missing shards: {missing_shards[:5]}")
    observed_keys = set(_saved_tensor_keys(text_dir))
    indexed_keys = set(weight_map)
    if observed_keys != indexed_keys:
        raise ValueError(
            "27B text artifact index does not match its shard headers: "
            f"missing={sorted(indexed_keys - observed_keys)[:5]} "
            f"extra={sorted(observed_keys - indexed_keys)[:5]}"
        )
    tensor_metadata = []
    parameter_count = 0
    for shard_path in shard_paths:
        header = _safetensors_header(shard_path)
        for key, metadata in header.items():
            if key == "__metadata__":
                continue
            if not isinstance(metadata, dict) or weight_map.get(key) != shard_path.name:
                raise ValueError(
                    f"27B text artifact shard header/index mismatch: {shard_path.name}:{key}"
                )
            shape = metadata.get("shape")
            dtype = metadata.get("dtype")
            if (
                not isinstance(shape, list)
                or any(not isinstance(value, int) or value < 0 for value in shape)
                or not isinstance(dtype, str)
                or not dtype
            ):
                raise ValueError(
                    f"27B text artifact has invalid tensor metadata: {shard_path.name}:{key}"
                )
            parameter_count += math.prod(shape)
            tensor_metadata.append(
                {
                    "key": key,
                    "shard": shard_path.name,
                    "dtype": dtype,
                    "shape": shape,
                }
            )
    if len(tensor_metadata) != EXPECTED_TEXT_TENSOR_COUNT:
        raise ValueError("27B text artifact shard headers have an invalid tensor count")
    if parameter_count != EXPECTED_TEXT_PARAMETER_COUNT:
        raise ValueError(
            "27B text artifact has an invalid parameter count: "
            f"expected={EXPECTED_TEXT_PARAMETER_COUNT} observed={parameter_count}"
        )

    tokenizer_files = {}
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        path = text_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"27B text artifact is missing tokenizer file: {name}")
        tokenizer_files[name] = _sha256_file(path)
    return {
        "config_json_sha256": _sha256_file(config_path),
        "weight_index_sha256": _sha256_file(index_path),
        "tensor_key_set_sha256": _string_set_sha256(indexed_keys),
        "tensor_metadata_sha256": _json_sha256(
            sorted(tensor_metadata, key=lambda row: row["key"])
        ),
        "tensor_count": len(weight_map),
        "shard_count": len(shard_paths),
        "total_shard_bytes": sum(path.stat().st_size for path in shard_paths),
        "shards": [
            {"name": path.name, "size_bytes": path.stat().st_size}
            for path in shard_paths
        ],
        "tokenizer_files_sha256": tokenizer_files,
        "parameter_count": parameter_count,
    }


def validate_shared_artifact(shared_artifact: Path) -> dict[str, Any]:
    shared_artifact = shared_artifact.resolve()
    marker_path = shared_artifact / ARTIFACT_MARKER_NAME
    if not shared_artifact.is_dir() or not marker_path.is_file():
        raise FileNotFoundError(
            f"validated Qwen3.8 text artifact is unavailable: {shared_artifact}"
        )
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    expected_header = {
        "schema": ARTIFACT_MARKER_SCHEMA,
        "source_model": SOURCE_MODEL,
        "source_revision": SOURCE_REVISION,
    }
    mismatches = {
        key: {"expected": value, "observed": marker.get(key)}
        for key, value in expected_header.items()
        if marker.get(key) != value
    }
    if mismatches:
        raise ValueError(f"Qwen3.8 artifact marker identity mismatch: {mismatches}")
    expected_source_contract = {
        "config_sha256": SOURCE_CONFIG_SHA256,
        "weight_index_sha256": SOURCE_INDEX_SHA256,
        "tensor_count": SOURCE_TENSOR_COUNT,
        "tensor_categories": {
            "text": SOURCE_TEXT_TENSOR_COUNT,
            "vision": SOURCE_VISION_TENSOR_COUNT,
            "mtp": SOURCE_MTP_TENSOR_COUNT,
        },
    }
    if marker.get("source_contract") != expected_source_contract:
        raise ValueError("Qwen3.8 artifact source contract does not match the pinned checkpoint")
    identity = _text_artifact_identity(shared_artifact)
    if marker.get("artifact_identity") != identity:
        raise ValueError("Qwen3.8 shared artifact contents differ from its ready marker")
    return {"marker": marker, "artifact_identity": identity}
