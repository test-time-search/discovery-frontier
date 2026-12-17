"""Source-character limits survive task loading and worker serialization."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "openevolve_adapted"))

from openevolve.config import Config
from openevolve.process_parallel import ProcessParallelController


@pytest.mark.parametrize("limit", [None, 0, 50_000])
def test_code_length_limit_survives_yaml_and_worker_config_roundtrip(tmp_path, limit):
    path = tmp_path / "config.yaml"
    path.write_text(f"max_code_length: {json.dumps(limit)}\n", encoding="utf-8")
    config = Config.from_yaml(path)
    assert config.max_code_length == limit
    assert config.to_dict()["max_code_length"] == limit

    controller = object.__new__(ProcessParallelController)
    serialized = json.loads(json.dumps(controller._serialize_config(config)))
    assert serialized["max_code_length"] == limit
    assert Config.from_dict(serialized).max_code_length == limit
    assert Config().max_code_length == 10_000


@pytest.mark.parametrize(
    ("family", "task"),
    [
        ("ac_inequalities", "ac1"),
        ("ac_inequalities", "ac2"),
        ("circle_packing", "n26"),
        ("circle_packing", "n32"),
        ("erdos_min_overlap", "erdos"),
        ("denoising", "pancreas"),
        ("ahc", "ahc039"),
        ("ahc", "ahc058"),
        ("gpu_mode", "trimul"),
        ("gpu_mode", "mla_decode_nvidia"),
    ],
)
def test_canonical_task_disables_source_character_limit(family, task):
    path = ROOT / "openevolve_adapted/examples" / family / "configs" / f"{task}.yaml"
    assert Config.from_yaml(path).max_code_length is None
