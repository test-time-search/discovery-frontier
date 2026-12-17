"""Check the configuration, tokenizer and SafeTensors files of the Qwen3-8B cache."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys


LOCK = Path(__file__).with_name("qwen3_8b.lock.json")


def read_object(path: Path) -> dict:
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict) or not data:
        raise ValueError(f"expected a JSON object in {path}")
    return data


def load_lock() -> dict:
    lock = read_object(LOCK)
    if lock.get("repo_id") != "Qwen/Qwen3-8B" or not re.fullmatch(
        r"[0-9a-f]{40}", str(lock.get("revision", ""))
    ):
        raise ValueError(f"expected a pinned Qwen/Qwen3-8B commit in {LOCK}")
    files = lock.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError(f"missing model file hashes in {LOCK}")
    return lock


def verify_pinned_files(root: Path, shards: set[str]) -> None:
    files = load_lock()["files"]
    expected = shards | {
        "config.json", "generation_config.json", "merges.txt", "model.safetensors.index.json",
        "tokenizer.json", "tokenizer_config.json", "vocab.json",
    }
    if files.keys() != expected:
        raise ValueError(f"model file list differs from {LOCK} in {root}")
    # These can take precedence over the pinned index or tokenizer settings.
    for path in root.iterdir():
        if path.name not in files and (
            path.suffix in {".safetensors", ".jinja"}
            or path.name in {"adapter_config.json", "added_tokens.json", "special_tokens_map.json",
                             "additional_chat_templates"}
        ):
            raise ValueError(f"unexpected model or tokenizer override: {path}")
    for name, info in files.items():
        path = root / name
        if path.stat().st_size != info["bytes"]:
            raise ValueError(f"size differs from the pinned Qwen3-8B model: {path}")
    for name, info in files.items():
        path = root / name
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != info["sha256"]:
            raise ValueError(f"SHA-256 differs from the pinned Qwen3-8B model: {path}")


def check_shard(path: Path, expected_keys: set[str]) -> int:
    # Read only the small header. The last tensor must end at the real EOF.
    with path.open("rb") as stream:
        prefix = stream.read(8)
        size = int.from_bytes(prefix, "little")
        payload_size = path.stat().st_size - 8 - size
        if len(prefix) != 8 or not 0 < size <= 100_000_000 or payload_size <= 0:
            raise ValueError(f"invalid or truncated SafeTensors shard: {path}")
        tensors = json.loads(stream.read(size))
    if not isinstance(tensors, dict):
        raise ValueError(f"invalid SafeTensors header in {path}")
    tensors.pop("__metadata__", None)
    if not tensors or tensors.keys() != expected_keys:
        raise ValueError(f"tensor names differ from the index in {path}")
    ranges = []
    for name, tensor in tensors.items():
        offsets = tensor.get("data_offsets") if isinstance(tensor, dict) else None
        if not (isinstance(offsets, list) and len(offsets) == 2
                and all(type(value) is int for value in offsets) and 0 <= offsets[0] <= offsets[1]):
            raise ValueError(f"invalid data offsets for {name} in {path}")
        ranges.append(offsets)
    end = 0
    for start, stop in sorted(ranges):
        if start != end:
            raise ValueError(f"noncontiguous tensor data in {path}")
        end = stop
    if end != payload_size:
        raise ValueError(f"tensor data length differs from the header in {path}")
    return payload_size


def validate_model(root: Path) -> None:
    if read_object(root / "config.json").get("model_type") != "qwen3":
        raise ValueError(f"expected a Qwen3 model in {root}")
    tokenizer = read_object(root / "tokenizer.json").get("model")
    if not isinstance(tokenizer, dict) or not tokenizer.get("vocab"):
        raise ValueError(f"tokenizer.json has no vocabulary in {root}")
    config = read_object(root / "tokenizer_config.json")
    if not config.get("chat_template"):
        raise ValueError(f"missing tokenizer chat template in {root}")

    index = root / "model.safetensors.index.json"
    document = read_object(index)
    weights = document.get("weight_map")
    if not isinstance(weights, dict) or not weights:
        raise ValueError(f"missing weight map in {index}")
    by_shard: dict[str, set[str]] = defaultdict(set)
    for key, filename in weights.items():
        if (not key or not isinstance(filename, str) or Path(filename).name != filename
                or not filename.endswith(".safetensors")):
            raise ValueError(f"invalid shard entry in {index}")
        by_shard[filename].add(key)
    for filename in by_shard:
        number = re.fullmatch(r"model-(\d{5})-of-(\d{5})\.safetensors", filename)
        if number and (not 1 <= int(number[1]) <= len(by_shard) or int(number[2]) != len(by_shard)):
            raise ValueError(f"incomplete shard list in {index}")
    total_size = sum(check_shard(root / filename, keys) for filename, keys in by_shard.items())
    metadata = document.get("metadata", {})
    if not isinstance(metadata, dict) or metadata.get("total_size", total_size) != total_size:
        raise ValueError(f"tensor data size differs from {index}")
    verify_pinned_files(root, set(by_shard))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--revision", action="store_true", help="print the pinned Hub commit")
    action.add_argument("root", nargs="?", type=Path, help="model directory to validate")
    args = parser.parse_args()
    try:
        if args.revision:
            print(load_lock()["revision"])
        else:
            validate_model(args.root)
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
