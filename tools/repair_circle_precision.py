"""Repair saved unit-square circle packings without running candidate programs.

See docs/circle_precision_repair.md. Uses only the Python standard library.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from decimal import Context, Decimal, InvalidOperation, ROUND_CEILING, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Any


SCHEMA = "circle_precision_repair_v1"
QUANTUM = Fraction(1, 10**30)
DEFAULT_TOLERANCE = Fraction(1, 10**12)
PRECISIONS = (80, 120)


def number(value: Any) -> Fraction:
    """Read exact decimal values; never silently import a binary float."""
    if isinstance(value, bool) or not isinstance(value, (int, str, Decimal)):
        raise ValueError("Geometry values must be finite decimal numbers or decimal strings")
    try:
        decimal = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid decimal value: {value!r}") from exc
    if not decimal.is_finite():
        raise ValueError("Non-finite decimal value")
    return Fraction(decimal)


def _reject_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON number: {value}")


def load_json(raw: bytes | str) -> Any:
    return json.loads(raw, parse_float=Decimal, parse_constant=_reject_constant)


def exact_decimal(value: Fraction) -> str:
    """Serialize a terminating rational without Decimal context rounding."""
    denominator = value.denominator
    powers = []
    for factor in (2, 5):
        count = 0
        while denominator % factor == 0:
            denominator //= factor
            count += 1
        powers.append(count)
    if denominator != 1:
        raise ValueError("Expected a terminating decimal")
    places = max(powers)
    units = abs(value.numerator) * (10**places // value.denominator)
    text = _fixed(units, places)
    if places:
        text = text.rstrip("0").rstrip(".")
    return ("-" if value < 0 else "") + text


def _fixed(units: int, places: int) -> str:
    scale = 10**places
    return str(units) if places == 0 else f"{units // scale}.{units % scale:0{places}d}"


def score_fields(total: Fraction, places: int) -> dict[str, str]:
    if type(places) is not int or not 0 <= places <= 30:
        raise ValueError("Display places must be an integer from 0 to 30")
    scaled = total * 10**places
    return {
        "exact_sum": exact_decimal(total),
        "rounded_score": _fixed((scaled + Fraction(1, 2)).__floor__(), places),
        "floor_score_bound": _fixed(scaled.__floor__(), places),
    }


def parse_geometry(payload: Any) -> tuple[list[list[Fraction]], list[Fraction]]:
    """Accept runtime pairs, best_solution, best_state, or centers/radii objects."""
    if isinstance(payload, dict):
        if "current_solution" in payload:
            current = payload["current_solution"]
            if not isinstance(current, dict) or "data" not in current:
                raise ValueError("Expected current_solution.data")
            payload = current["data"]
        elif "construction" in payload:
            payload = payload["construction"]
        elif "centers" in payload and "radii" in payload:
            payload = [payload["centers"], payload["radii"]]
    if not isinstance(payload, list) or len(payload) != 2:
        raise ValueError("Expected [centers, radii] geometry")
    centers, radii = payload
    if not isinstance(centers, list) or not isinstance(radii, list) or not radii or len(centers) != len(radii):
        raise ValueError("Expected non-empty centers and radii with matching lengths")
    if any(not isinstance(xy, list) or len(xy) != 2 for xy in centers):
        raise ValueError("Each center must contain exactly two coordinates")
    c = [[number(x), number(y)] for x, y in centers]
    r = [number(radius) for radius in radii]
    if any(radius < 0 for radius in r):
        raise ValueError("Negative radius")
    if any(not 0 <= value <= 1 for xy in c for value in xy):
        raise ValueError("Centers must lie in the unit square; radius repair cannot move centers")
    return c, r


def constraint_counts(
    centers: list[list[Fraction]], radii: list[Fraction], tolerance: Fraction = Fraction(0),
) -> dict[str, int]:
    walls = sum(
        margin < -tolerance
        for (x, y), radius in zip(centers, radii, strict=True)
        for margin in (x - radius, y - radius, 1 - x - radius, 1 - y - radius)
    )
    pairs = 0
    for i in range(len(radii)):
        for j in range(i + 1, len(radii)):
            threshold = radii[i] + radii[j] - tolerance
            distance_squared = sum((centers[i][k] - centers[j][k]) ** 2 for k in (0, 1))
            pairs += threshold > 0 and distance_squared < threshold**2
    return {"violated_walls": walls, "violated_pairs": pairs}


def _cuts(centers: list[list[Fraction]], radii: list[Fraction], precision: int) -> list[Fraction]:
    with localcontext(Context(prec=precision)):

        def decimal(value: Fraction) -> Decimal:
            return Decimal(value.numerator) / Decimal(value.denominator)

        cuts = [max(Decimal(0), decimal(radius - min(x, y, 1 - x, 1 - y)))
                for (x, y), radius in zip(centers, radii, strict=True)]
        for i in range(len(radii)):
            for j in range(i + 1, len(radii)):
                squared = sum((centers[i][k] - centers[j][k]) ** 2 for k in (0, 1))
                total = radii[i] + radii[j]
                # Exact tangency/feasibility must never turn into a rounded overlap.
                if squared >= total**2:
                    continue
                overlap = (decimal(total) - decimal(squared).sqrt()) / 2
                cuts[i] = max(cuts[i], overlap)
                cuts[j] = max(cuts[j], overlap)
        return [Fraction(cut.quantize(Decimal("1e-30"), rounding=ROUND_CEILING)) for cut in cuts]


def repair_geometry(
    centers: list[list[Fraction]], radii: list[Fraction], *, tolerance: Fraction = DEFAULT_TOLERANCE,
) -> list[Fraction]:
    """Apply the audited per-circle rule; fail instead of changing the rule."""
    if tolerance < 0:
        raise ValueError("Tolerance must be nonnegative")
    if any(constraint_counts(centers, radii, tolerance).values()):
        raise ValueError("Original geometry exceeds the allowed tolerance; refusing a larger repair")
    a, b = (_cuts(centers, radii, precision) for precision in PRECISIONS)
    if a != b:
        raise ValueError("80- and 120-digit cuts disagree; repair is not certified")
    repaired = [radius - cut for radius, cut in zip(radii, b, strict=True)]
    if any(radius < 0 for radius in repaired):
        raise ValueError("The per-circle repair would produce a negative radius")
    if any(constraint_counts(centers, repaired).values()):
        raise ValueError("Repaired geometry failed exact zero-tolerance verification")
    return repaired


def build_record(source: Path, *, places: int = 12, tolerance: Fraction = DEFAULT_TOLERANCE) -> dict[str, Any]:
    raw = source.read_bytes()
    centers, radii = parse_geometry(load_json(raw))
    repaired = repair_geometry(centers, radii, tolerance=tolerance)
    original_sum, repaired_sum = sum(radii, Fraction()), sum(repaired, Fraction())
    return {
        "source": str(source.resolve()),
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "n_circles": len(radii),
        "original": {
            "radii": [exact_decimal(radius) for radius in radii],
            "exact_sum": exact_decimal(original_sum),
            **constraint_counts(centers, radii),
        },
        "repaired": {
            "centers": [[exact_decimal(x), exact_decimal(y)] for x, y in centers],
            "radii": [exact_decimal(radius) for radius in repaired],
            **score_fields(repaired_sum, places),
        },
        "radius_reductions": [exact_decimal(a - b) for a, b in zip(radii, repaired, strict=True)],
        "repair_loss": exact_decimal(original_sum - repaired_sum),
        "cuts_agree_at_80_and_120_digits": True,
        "zero_tolerance_exact_constraints_pass": True,
    }


def verify_report(report: Any) -> None:
    """Recompute the repair and verify exported geometry/scores from exact text."""
    if not isinstance(report, dict) or report.get("schema_version") != SCHEMA:
        raise ValueError(f"Expected {SCHEMA} report")
    if report.get("cut_quantum") != exact_decimal(QUANTUM) or report.get("decimal_precisions") != list(PRECISIONS):
        raise ValueError("Unsupported repair settings")
    tolerance = number(report["allowed_input_tolerance"])
    places = report["display_places"]
    records = report["records"]
    if not isinstance(records, list) or not records:
        raise ValueError("Report has no records")
    for record in records:
        centers, repaired = parse_geometry(record["repaired"])
        _, original = parse_geometry({"centers": record["repaired"]["centers"], "radii": record["original"]["radii"]})
        expected = repair_geometry(centers, original, tolerance=tolerance)
        if repaired != expected or record["n_circles"] != len(repaired):
            raise ValueError("Exported geometry does not match the per-circle repair")
        original_sum, repaired_sum = sum(original, Fraction()), sum(repaired, Fraction())
        if record["original"] != {
            "radii": [exact_decimal(radius) for radius in original],
            "exact_sum": exact_decimal(original_sum),
            **constraint_counts(centers, original),
        }:
            raise ValueError("Original geometry summary mismatch")
        for field, value in score_fields(repaired_sum, places).items():
            if record["repaired"][field] != value:
                raise ValueError(f"Repaired {field} mismatch")
        if record["radius_reductions"] != [exact_decimal(a - b) for a, b in zip(original, repaired, strict=True)]:
            raise ValueError("Radius reductions mismatch")
        if record["repair_loss"] != exact_decimal(original_sum - repaired_sum):
            raise ValueError("Repair loss mismatch")
        if record["cuts_agree_at_80_and_120_digits"] is not True or record["zero_tolerance_exact_constraints_pass"] is not True:
            raise ValueError("Invalid verification flags")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    repair = subparsers.add_parser("repair", help="Repair saved JSON geometry and export an exact certificate report")
    repair.add_argument("inputs", nargs="+", type=Path)
    repair.add_argument("--output", required=True, type=Path, help="New report file; existing files are never overwritten")
    repair.add_argument("--places", type=int, default=12, help="Decimal places in displayed scores (default: 12)")
    repair.add_argument("--tolerance", default="1e-12", help="Maximum accepted input violation (default: 1e-12)")
    verify = subparsers.add_parser("verify", help="Independently re-read and verify a saved report")
    verify.add_argument("report", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "verify":
            report = load_json(args.report.read_bytes())
            verify_report(report)
            print(f"PASS: {len(report['records'])} exact circle certificates")
            return 0
        if args.output.exists():
            raise ValueError(f"Output already exists: {args.output}")
        score_fields(Fraction(), args.places)
        tolerance = number(args.tolerance)
        report = {
            "schema_version": SCHEMA,
            "allowed_input_tolerance": exact_decimal(tolerance),
            "cut_quantum": exact_decimal(QUANTUM),
            "decimal_precisions": list(PRECISIONS),
            "display_places": args.places,
            "records": [build_record(source, places=args.places, tolerance=tolerance) for source in args.inputs],
        }
        serialized = json.dumps(report, indent=2) + "\n"
        verify_report(load_json(serialized))
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(serialized)
        for record in report["records"]:
            print(f"n={record['n_circles']}  rounded={record['repaired']['rounded_score']}  "
                  f"floor_bound={record['repaired']['floor_score_bound']}  {record['source']}")
        print(f"Saved verified report: {args.output}")
    except (OSError, ValueError, TypeError, KeyError, InvalidOperation) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
