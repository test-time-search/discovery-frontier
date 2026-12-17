"""Frozen comparison data remains usable without the upstream checkout."""

from __future__ import annotations

import builtins
import hashlib
import io
import json
import os
from pathlib import Path

import pytest

from tools.visualization.common import VisualizationError
from tools.visualization.math_baselines import BASELINE_NAMES, load_baseline_series


EXPECTED = {
    ("erdos", "human"): (51, 0.38092685343308713, "8273e33f7babc0748556c007ea54eff5654b96a9fff8d64638b6c04833d9df13"),
    ("erdos", "alphaevolve"): (95, 0.38092303510845016, "44664fa6d7d112c87f71b24bd4a3a79e73a9963c6bbc2c479852cdf6004fa179"),
    ("erdos", "ttt-discover"): (600, 0.3808753232177187, "31d88b3aaa8e8e31f747a0e9523bb8e8fd7d5d70f8f33104af72caa0ac019910"),
    ("ac1", "human"): (208, 1.5097201507458793, "84c3731a86287600f9216ae1da231642599704e518703f47f4309a2d0bf32e19"),
    ("ac1", "alphaevolve"): (1319, 1.503163554681561, "634b059aa2a6ce267f90a82d68fef1f2c0998aee4eb3e4d50d466500dd521220"),
    ("ac1", "thetaevolve"): (1319, 1.5031324359797773, "07f64a8163d9f55143e0ca2ffb672079be2877f438f1c8511cec4847711b7b84"),
    ("ac1", "ttt-discover"): (30000, 1.5028628982558263, "6fb4f3b440d31af3463c2b86da671a6aab75290bb9be217173c3ab8a2c4a754a"),
}
SOURCE_HASHES = {
    "results/mathematics/Results.ipynb": "d6e1021609352f476491a1b314066a8ef1007b45a371a8477c2f803274dd81b4",
    "results/mathematics/ac1_data.py": "9000520eb9a87cf490e024cd842536d21572a9cf0c127058a73d28b8550580a1",
    "results/mathematics/erdos_data.py": "a9392650c2976437fc193699910d87f1e291e8bef3b6e40c85ae93dc75892475",
    "results/mathematics/human_best_erdos.py": "9baaefbd18bce1bb51af90660f1425133b24e138a2f84f0e7e993c1190a4f20f",
    "results/mathematics/ttt_ac1_sequence.json": "ccb00dad316aef984812f538b8ce0a5eac3ccbf379d9265788d6d3c8626715e6",
    "results/mathematics/ttt_erdos_sequence.json": "c8f4808539edae06208c137ffb459f29625a36b712134ec8782b94c84b4935b4",
}


def test_baseline_choices_match_available_tasks():
    assert BASELINE_NAMES == {
        "erdos": ("human", "alphaevolve", "ttt-discover"),
        "ac1": ("human", "alphaevolve", "thetaevolve", "ttt-discover"),
    }


@pytest.mark.parametrize("task,name", EXPECTED)
def test_frozen_construction_score_and_provenance(task, name):
    series = load_baseline_series(task, name)
    count, score, sequence_hash = EXPECTED[(task, name)]
    assert series.task == task
    assert series.label and "state-of-the-art" not in series.label.lower()
    assert series.sequence.shape == (count,)
    assert series.raw_score == pytest.approx(score, rel=0, abs=1e-14)

    source = Path(series.source)
    assert source.is_absolute()
    assert source.parent.name == "math_baselines"
    payload = json.loads(source.read_text())
    encoded = json.dumps(payload["sequence"], separators=(",", ":"), allow_nan=False).encode()
    assert hashlib.sha256(encoded).hexdigest() == payload["sequence_sha256"] == sequence_hash
    assert series.sequence.tolist() == payload["sequence"]
    upstream = payload["upstream"]
    assert upstream["commit"] == "6c40e82dab9d5de7416ac873ad5cd3106084aaed"
    assert upstream["repository"] == "https://github.com/test-time-training/discover"
    for provenance in [upstream["notebook"], *upstream["sources"]]:
        assert provenance["sha256"] == SOURCE_HASHES[provenance["path"]]
        assert provenance["variable"]
    assert hashlib.sha256((source.parent / "LICENSE").read_bytes()).hexdigest() == (
        "f8d61ac2fa70fea291f2242b16d70df89f259b29e86df8a1dbe0a41fe23df82f"
    )


@pytest.mark.parametrize("task,name", [("erdos", "thetaevolve"), ("ac2", "human"), ("ac1", "../ac1_human")])
def test_unknown_baselines_are_rejected(task, name):
    with pytest.raises(VisualizationError):
        load_baseline_series(task, name)


def test_loading_works_from_another_directory_with_upstream_reads_blocked(tmp_path, monkeypatch):
    def forbid_upstream(original_open):
        def checked_open(path, *args, **kwargs):
            if isinstance(path, (str, bytes, os.PathLike)):
                assert "TTT-discover" not in Path(os.fsdecode(path)).parts, path
            return original_open(path, *args, **kwargs)
        return checked_open

    monkeypatch.setattr(builtins, "open", forbid_upstream(builtins.open))
    monkeypatch.setattr(io, "open", forbid_upstream(io.open))
    monkeypatch.chdir(tmp_path)
    for (task, name), (count, _, _) in EXPECTED.items():
        assert len(load_baseline_series(task, name).sequence) == count
