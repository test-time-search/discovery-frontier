# Verify circle-packing bounds

From the repository root, use Python's standard library to verify the [published 27B certificates](../results/best_programs/qwen38_27b/README.md#verify-the-results). For Circle-32, run

```bash
python tools/repair_circle_precision.py verify results/best_programs/qwen38_27b/circle_packing_n32/circle_certificate.json
```

The verifier uses the certificate alone to recompute radius reductions, check boundaries and pairwise distances with exact rational arithmetic, and confirm the reported sums and bounds.

## Repair a saved construction

The example below uses the input tolerance applied to the published 27B constructions. The tool writes a new file and leaves the input unchanged.

```bash
REPORT=$(mktemp -d)/circle.json
python tools/repair_circle_precision.py repair \
  results/best_programs/qwen38_27b/circle_packing_n32/best_solution.json \
  --tolerance 1.01e-14 --output "$REPORT"
python tools/repair_circle_precision.py verify "$REPORT"
```

The tool accepts `[centers, radii]` directly, under `current_solution.data` or `construction`, or as separate `centers` and `radii` fields. Each center is an `[x, y]` pair. Numbers and decimal strings preserve their saved decimal values.

The online evaluator uses a geometric tolerance of `1e-14`. The repair tool's `--tolerance` (default `1e-12`) limits the input violation it accepts. **The repaired geometry must pass every check with zero tolerance.**

Centers stay fixed. Each radius shrinks by the largest of zero, its maximum boundary violation and half its maximum pairwise overlap. The reduction rounds up to a multiple of `1e-30`. Calculations at 80 and 120 decimal digits must agree. Negative radii or remaining violations fail verification.

## Read the certificate

| Field in each record | Meaning |
| --- | --- |
| `original.exact_sum` | Sum of the saved input radii |
| `repaired.exact_sum` | Exact sum after repair |
| `repaired.floor_score_bound` | Certified lower bound rounded down to the requested decimal places |
| `repaired.rounded_score` | Nearest displayed value, with ties rounded up |
| `repair_loss` | Original sum minus repaired sum |

`--places` controls score display (default 12, range 0–30). For individual runs use the lower bound. For the 8B DFT and LC-DFT means, average the three exact repaired sums before rounding. See [paper scoring rules](reproduction.md#comparing-scores).
