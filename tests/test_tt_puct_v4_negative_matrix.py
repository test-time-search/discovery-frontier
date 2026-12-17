from __future__ import annotations

import pytest

import test_tt_canonical_puct_v4 as puct_v4_fixture
from tools.tt_canonical_selector.common import (
    ALLOCATION_TRACE_FILE,
    SOURCE_CANDIDATE_SNAPSHOTS_FILE,
    SOURCE_CHILD_ATTEMPTS_FILE,
    SOURCE_PARENT_SELECTIONS_FILE,
    SOURCE_SELECTION_BATCHES_FILE,
    SOURCE_STATE_FACTS_FILE,
    CanonicalSelectorError,
)
from tools.tt_canonical_selector.verify import verify_artifact


def _tamper_rows(rows: list[dict], tamper: str) -> None:
    if tamper == "component_id":
        rows[0]["quality_component_id"] = "tampered.quality@v1"
    elif tamper == "formula_id":
        rows[0]["score_formula_id"] = "tampered.score_formula_v1"
        rows[0]["typed_extensions"][0]["payload"]["score_formula_id"] = (
            "tampered.score_formula_v1"
        )
    elif tamper == "rank_prior":
        rows[0]["rank_prior"] += 0.125
    elif tamper == "selection_score":
        rows[0]["selection_score"] += 1.0
    elif tamper == "selection_rank":
        rows[0]["selection_rank"] = 99
    elif tamper == "missing_parent":
        row = next(item for item in rows if item["state_id"] == "lineage_root")
        row["historical_parent_state_id"] = "missing-parent"
    elif tamper == "parent_cycle":
        row = next(item for item in rows if item["state_id"] == "lineage_root")
        row["historical_parent_state_id"] = "lineage_grandchild"
    elif tamper == "depth_drift":
        row = next(item for item in rows if item["state_id"] == "lineage_root")
        row["historical_depth"] += 1
    elif tamper in {
        "selection_cardinality",
        "allocation_cardinality",
        "child_cardinality",
    }:
        rows.clear()
    else:  # pragma: no cover - the parameter table is closed below.
        raise AssertionError(f"unknown PUCT V4 tamper: {tamper}")


@pytest.mark.parametrize(
    ("tamper", "basename", "rebind_fingerprint", "match"),
    (
        (
            "component_id",
            SOURCE_SELECTION_BATCHES_FILE,
            True,
            "quality_component_id mismatch",
        ),
        (
            "formula_id",
            SOURCE_SELECTION_BATCHES_FILE,
            True,
            "score_formula_id parity mismatch",
        ),
        (
            "rank_prior",
            SOURCE_CANDIDATE_SNAPSHOTS_FILE,
            True,
            "ordinal prior multiset mismatch",
        ),
        (
            "selection_score",
            SOURCE_CANDIDATE_SNAPSHOTS_FILE,
            True,
            "score recomputation mismatch",
        ),
        (
            "selection_rank",
            SOURCE_CANDIDATE_SNAPSHOTS_FILE,
            True,
            "rank recomputation mismatch",
        ),
        (
            "missing_parent",
            SOURCE_STATE_FACTS_FILE,
            False,
            "missing state",
        ),
        (
            "parent_cycle",
            SOURCE_STATE_FACTS_FILE,
            False,
            "cycle",
        ),
        (
            "depth_drift",
            SOURCE_STATE_FACTS_FILE,
            False,
            "historical depth disagrees",
        ),
        (
            "selection_cardinality",
            SOURCE_PARENT_SELECTIONS_FILE,
            False,
            "parent-selection source mismatch",
        ),
        (
            "allocation_cardinality",
            ALLOCATION_TRACE_FILE,
            False,
            "allocation verification failed",
        ),
        (
            "child_cardinality",
            SOURCE_CHILD_ATTEMPTS_FILE,
            False,
            "child shortfall cardinality mismatch",
        ),
    ),
)
def test_puct_v4_public_verify_rejects_required_negative_matrix(
    tmp_path,
    tamper: str,
    basename: str,
    rebind_fingerprint: bool,
    match: str,
) -> None:
    raw_root = puct_v4_fixture._build_raw_puct(tmp_path, hard_lineage=True)
    artifact_dir = tmp_path / f"puct-v4-{tamper}"
    puct_v4_fixture._derive_v4(raw_root, artifact_dir)
    puct_v4_fixture._rewrite_jsonl(
        artifact_dir,
        basename,
        lambda rows: _tamper_rows(rows, tamper),
    )
    if rebind_fingerprint:
        puct_v4_fixture._rebind_source_fingerprints(artifact_dir)

    with pytest.raises(CanonicalSelectorError, match=match):
        verify_artifact(artifact_dir)
