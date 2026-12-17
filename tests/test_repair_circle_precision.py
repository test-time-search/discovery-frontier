"""Exact geometry and CLI contracts using only synthetic saved constructions."""

import copy
import hashlib
import json
import sys
from decimal import localcontext
from fractions import Fraction as F
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import repair_circle_precision as tool


TINY_PAIR = (
    '[[[0.4,0.5],[0.6,0.5]],'
    '[0.1000000000000000000000000000005,'
    '0.1000000000000000000000000000005]]'
)
TOLERANCE_PAIR = b'[[[0.4,0.5],[0.6,0.5]],[0.1000000000005,0.1000000000005]]\n'


def geometry(raw):
    return tool.parse_geometry(tool.load_json(raw))


def assert_feasible(centers, radii):
    """Independent exact check, including the unsquared nonnegative precondition."""
    assert len(centers) == len(radii)
    for (x, y), radius in zip(centers, radii, strict=True):
        assert 0 <= radius <= x <= 1 - radius
        assert radius <= y <= 1 - radius
    for i, ((x, y), radius) in enumerate(zip(centers, radii, strict=True)):
        for j in range(i):
            u, v = centers[j]
            assert (x - u) ** 2 + (y - v) ** 2 >= (radius + radii[j]) ** 2


@pytest.mark.parametrize("wrapper", ["pair", "current_solution", "construction", "coordinates"])
def test_supported_saved_formats_preserve_numeric_tokens(wrapper):
    if wrapper == "current_solution":
        raw = '{"current_solution":{"data":' + TINY_PAIR + '}}'
    elif wrapper == "construction":
        raw = '{"construction":' + TINY_PAIR + '}'
    elif wrapper == "coordinates":
        raw = (
            '{"centers":[["0.4","0.5"],["0.6","0.5"]],'
            '"radii":["0.1000000000000000000000000000005",'
            '"0.1000000000000000000000000000005"]}'
        )
    else:
        raw = TINY_PAIR
    centers, radii = geometry(raw)
    assert centers == [[F(2, 5), F(1, 2)], [F(3, 5), F(1, 2)]]
    assert radii == [F(1, 10) + F(1, 2 * 10**30)] * 2


def test_sub_28_digit_repair_and_score_remain_exact():
    centers, radii = geometry(TINY_PAIR)
    with localcontext() as context:
        context.prec = 28
        repaired = tool.repair_geometry(centers, radii)
        fields = tool.score_fields(sum(repaired), 30)
        assert context.prec == 28
    assert repaired == [F(1, 10) - F(1, 2 * 10**30)] * 2
    assert sum(repaired) == F(1, 5) - F(1, 10**30)
    assert fields == dict.fromkeys(
        ("exact_sum", "rounded_score", "floor_score_bound"), "0.1" + "9" * 29
    )
    assert_feasible(centers, repaired)
    assert tool.repair_geometry(centers, repaired) == repaired


def test_exact_export_preserves_more_than_120_decimal_digits(tmp_path):
    radius = "0." + "1" * 140
    source = tmp_path / "long-decimal.json"
    source.write_text('[[[0.5,0.5]],[' + radius + ']]', encoding="utf-8")
    with localcontext() as context:
        context.prec = 7
        record = tool.build_record(source)
    assert record["original"]["radii"] == [radius]
    assert record["repaired"]["radii"] == [radius]
    assert record["repaired"]["exact_sum"] == radius
    assert record["repair_loss"] == "0"


@pytest.mark.parametrize("raw", [
    '[[[0,0]],[0]]',
    '[[[0.5,0.5]],[0.5]]',
    '[[[0.4,0.5],[0.6,0.5]],[0.1,0.1]]',
])
def test_feasible_zero_singleton_and_tangent_inputs_are_unchanged(raw):
    centers, radii = geometry(raw)
    before = copy.deepcopy((centers, radii))
    repaired = tool.repair_geometry(centers, radii)
    assert repaired == radii
    assert tool.repair_geometry(centers, repaired) == radii
    assert (centers, radii) == before
    assert_feasible(centers, repaired)


def test_subtolerance_pair_does_not_square_a_negative_distance_threshold():
    centers, radii = geometry('[[[0.5,0.5],[0.5,0.5]],[1e-13,1e-13]]')
    repaired = tool.repair_geometry(centers, radii)
    assert repaired == [0, 0]
    assert_feasible(centers, repaired)


def test_boundary_and_overlap_cuts_take_the_maximum_not_the_sum():
    centers, radii = geometry(
        '[[[0.1,0.5],[0.3,0.5]],[0.1000000000002,0.1000000000006]]'
    )
    repaired = tool.repair_geometry(centers, radii)
    assert [a - b for a, b in zip(radii, repaired, strict=True)] == [F("4e-13")] * 2
    assert sum(repaired) == F(1, 5)
    assert_feasible(centers, repaired)


def test_round_half_up_display_is_distinct_from_a_floor_bound():
    total = F("0.1000000000005")
    with localcontext() as context:
        context.prec = 3
        fields = tool.score_fields(total, 12)
    assert fields == {
        "exact_sum": "0.1000000000005",
        "rounded_score": "0.100000000001",
        "floor_score_bound": "0.100000000000",
    }
    assert F(fields["floor_score_bound"]) < total < F(fields["rounded_score"])


@pytest.mark.parametrize("raw", [
    '[[[0.1,0.5]],[0.100000000001]]',
    TOLERANCE_PAIR,
])
def test_exact_tolerance_boundary_passes_but_one_quantum_more_fails(raw):
    centers, radii = geometry(raw)
    repaired = tool.repair_geometry(centers, radii, tolerance=F("1e-12"))
    assert_feasible(centers, repaired)
    radii[0] += F("1e-30")
    with pytest.raises(ValueError, match="exceeds the allowed tolerance"):
        tool.repair_geometry(centers, radii, tolerance=F("1e-12"))


def test_larger_violation_and_negative_tolerance_are_rejected():
    centers, radii = geometry('[[[0.5,0.5]],[0.6]]')
    with pytest.raises(ValueError, match="exceeds the allowed tolerance"):
        tool.repair_geometry(centers, radii)
    with pytest.raises(ValueError, match="nonnegative"):
        tool.repair_geometry(centers, [F(1, 10)], tolerance=F(-1, 10**12))


def test_repair_rejects_negative_output_without_changing_its_rule():
    centers, radii = geometry('[[[0.5,0.5],[0.5,0.5]],[0,1e-13]]')
    original = radii.copy()
    with pytest.raises(ValueError, match="negative radius"):
        tool.repair_geometry(centers, radii)
    assert radii == original


@pytest.mark.parametrize("raw", [
    '[[[0.5,0.5]],[NaN]]',
    '[[[0.5,0.5]],[Infinity]]',
    '[[[0.5,0.5]],["NaN"]]',
    '[[[0.5,0.5]],[true]]',
    '[[[0.5,0.5]],[-0.1]]',
    '[[[-1e-30,0.5]],[0]]',
    '[[[1.000000000000000000000000000001,0.5]],[0]]',
    '[[],[]]',
    '[[[0.5]],[0.1]]',
    '[[[0.5,0.5]],[0.1,0.2]]',
    '{"current_solution":null}',
])
def test_invalid_saved_geometry_is_rejected(raw):
    with pytest.raises(ValueError):
        geometry(raw)


def test_build_record_preserves_original_bytes_and_exports_exact_geometry(tmp_path):
    source = tmp_path / "saved.json"
    source.write_bytes(TOLERANCE_PAIR)
    record = tool.build_record(source)
    assert source.read_bytes() == TOLERANCE_PAIR
    assert record["source"] == str(source.resolve())
    assert record["source_sha256"] == hashlib.sha256(TOLERANCE_PAIR).hexdigest()
    assert record["original"]["exact_sum"] == "0.200000000001"
    assert record["repaired"]["exact_sum"] == "0.2"
    assert record["radius_reductions"] == ["0.0000000000005"] * 2
    assert record["repair_loss"] == "0.000000000001"
    centers, repaired = tool.parse_geometry(record["repaired"])
    assert centers == geometry(TOLERANCE_PAIR)[0]
    assert_feasible(centers, repaired)


@pytest.fixture
def exported_report(tmp_path):
    source = tmp_path / "source.json"
    source.write_bytes(TOLERANCE_PAIR)
    destination = tmp_path / "report.json"
    assert tool.main(["repair", str(source), "--output", str(destination)]) == 0
    return source, destination, json.loads(destination.read_text(encoding="utf-8"))


@pytest.mark.parametrize("path,value", [
    (("repaired", "radii", 0), "0.1000000000001"),
    (("repaired", "exact_sum"), "0.3"),
    (("repaired", "rounded_score"), "0.200000000001"),
    (("repaired", "floor_score_bound"), "0.199999999999"),
    (("original", "exact_sum"), "0.2"),
    (("radius_reductions", 0), "0"),
    (("repair_loss",), "0"),
    (("zero_tolerance_exact_constraints_pass",), False),
])
def test_reloaded_report_rejects_tampered_geometry_and_scores(exported_report, path, value):
    _, _, report = exported_report
    tool.verify_report(tool.load_json(json.dumps(report)))
    target = report["records"][0]
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError):
        tool.verify_report(tool.load_json(json.dumps(report)))


def test_cli_multiple_inputs_roundtrip_and_never_overwrites_files(tmp_path, capsys):
    sources = [tmp_path / "pair.json", tmp_path / "single.json"]
    originals = [TOLERANCE_PAIR, b'[[[0.5,0.5]],[0.1000000000005]]']
    for source, raw in zip(sources, originals, strict=True):
        source.write_bytes(raw)
    destination = tmp_path / "report.json"
    argv = ["repair", *map(str, sources), "--output", str(destination)]
    assert tool.main(argv) == 0
    report_bytes = destination.read_bytes()
    report = tool.load_json(report_bytes)
    assert len(report["records"]) == 2
    for record in report["records"]:
        assert_feasible(*tool.parse_geometry(record["repaired"]))
    single = report["records"][1]["repaired"]
    assert single["radii"] == ["0.1000000000005"]
    assert single["rounded_score"] == "0.100000000001"
    assert single["floor_score_bound"] == "0.100000000000"
    assert tool.main(["verify", str(destination)]) == 0
    assert "PASS: 2 exact circle certificates" in capsys.readouterr().out

    assert tool.main(argv) == 1
    assert "already exists" in capsys.readouterr().err
    assert destination.read_bytes() == report_bytes
    assert tool.main(["repair", str(sources[0]), "--output", str(sources[0])]) == 1
    assert [source.read_bytes() for source in sources] == originals


def test_cli_failed_input_creates_no_partial_report(tmp_path, capsys):
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    good.write_bytes(TOLERANCE_PAIR)
    bad.write_text('[[[0.5,0.5]],[0.6]]', encoding="utf-8")
    destination = tmp_path / "report.json"
    assert tool.main(["repair", str(good), str(bad), "--output", str(destination)]) == 1
    assert "exceeds the allowed tolerance" in capsys.readouterr().err
    assert not destination.exists()
    assert good.read_bytes() == TOLERANCE_PAIR


def test_cli_verify_rejects_a_tampered_saved_report(exported_report, capsys):
    _, destination, report = exported_report
    report["records"][0]["repaired"]["exact_sum"] = "0.200000000001"
    destination.write_text(json.dumps(report), encoding="utf-8")
    assert tool.main(["verify", str(destination)]) == 1
    assert "exact_sum mismatch" in capsys.readouterr().err
