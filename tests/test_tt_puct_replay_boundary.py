from __future__ import annotations

import pytest

import test_tt_canonical_puct_v4 as puct_v4_fixture
from tools.tt_canonical_selector import replay


def test_replay_pack_public_entry_rejects_puct_v4_manifest(tmp_path) -> None:
    raw_root = puct_v4_fixture._build_raw_puct(
        tmp_path,
        hard_lineage=False,
    )
    artifact_dir = tmp_path / "puct-v4"
    puct_v4_fixture._derive_v4(raw_root, artifact_dir)
    out_dir = tmp_path / "replay-source"

    with pytest.raises(replay.ReplaySourceError, match="PUCT replay unsupported"):
        replay.main(
            [
                "pack",
                "--run",
                f"puct={artifact_dir}",
                "--total-rollouts",
                "1",
                "--out-dir",
                str(out_dir),
            ]
        )

    assert not out_dir.exists()
