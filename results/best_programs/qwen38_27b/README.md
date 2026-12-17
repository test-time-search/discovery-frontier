# Qwen3.8-27B best programs

Each program comes from one 50-step LC-DFT search with eight parents and 64 attempts per parent at each step. The table gives the score reported in [Table 1 of the paper](https://arxiv.org/pdf/2612.21499#page=3) and the zero-based step at which the search found the program. PBMC and Tabula were evaluated on the same program selected on Pancreas.

| Problem | Reported result | Metric | Step | Program | Verification |
| --- | ---: | --- | ---: | --- | --- |
| Erdős | 0.38086449 | C5 upper bound | 49 | [Python](erdos_min_overlap/best_program.py) | [Construction](erdos_min_overlap/best_solution.json) |
| AC1 | 1.50291954 | Upper bound | 49 | [Python](first_autocorrelation_inequality/best_program.py) | [Construction](first_autocorrelation_inequality/best_solution.json) |
| AC2 | 0.95854 | Lower bound | 49 | [Python](second_autocorrelation_inequality/best_program.py) | [Construction](second_autocorrelation_inequality/best_solution.json) |
| Circle 26 | 2.635983084917 | Certified sum of radii | 33 | [Python](circle_packing_n26/best_program.py) | [Construction](circle_packing_n26/best_solution.json) · [Exact certificate](circle_packing_n26/circle_certificate.json) |
| Circle 32 | 2.939572771206 | Certified sum of radii | 48 | [Python](circle_packing_n32/best_program.py) | [Construction](circle_packing_n32/best_solution.json) · [Exact certificate](circle_packing_n32/circle_certificate.json) |
| TriMul | 881.7 µs | H200 latency | 48 | [Python](trimul/best_program.py) | [Evaluation record](trimul/verification.json) |
| MLA | 1,188.8 µs | H200 latency | 49 | [Python](mla_decode/best_program.py) | [Evaluation record](mla_decode/verification.json) |
| AHC039 | 575,374 | Official AtCoder total | 44 | [C++](ahc039_geometry/best_program.cpp) | [Submission record](ahc039_geometry/atcoder_submission.json) |
| AHC058 | 848,449,469 | Official AtCoder total | 48 | [C++](ahc058_scheduling/best_program.cpp) | [Submission record](ahc058_scheduling/atcoder_submission.json) |
| Single-cell denoising | 0.71 PBMC · 0.74 Tabula | Held-out scores | 49 | [Python](denoising_pancreas/best_program.py) | [Evaluation record](denoising_pancreas/verification.json) |

## Verify the results

From the repository root, check file integrity against the shipped SHA-256 digests. The commands below then recompute the mathematical scores from saved constructions.

```sh
(cd results/best_programs/qwen38_27b && sha256sum -c SHA256SUMS)
```

To evaluate the saved Erdős and autocorrelation constructions on CPU, run the following from the same root with Python and NumPy.

```sh
python - <<'PYTHON'
import json
from pathlib import Path

from openevolve_adapted.examples.ac_inequalities.reference import evaluate_sequence_for_mode
from openevolve_adapted.examples.erdos_min_overlap.evaluators.verify import compute_objective_value

root = Path("results/best_programs/qwen38_27b")

def construction(task):
    return json.loads((root / task / "best_solution.json").read_text())

print(f"Erdős {compute_objective_value(construction('erdos_min_overlap')):.8f}")
for mode, task, places in [("ac1", "first_autocorrelation_inequality", 8),
                           ("ac2", "second_autocorrelation_inequality", 5)]:
    sequence = construction(task)["current_solution"]["data"]
    print(f"{mode.upper()} {evaluate_sequence_for_mode(mode, sequence):.{places}f}")
PYTHON
```

To check the two Circle certificates using exact rational arithmetic, run the following from the repository root. The reported lower bound is the repaired sum rounded down to twelve decimal places.

```sh
for n in 26 32; do
  python tools/repair_circle_precision.py verify "results/best_programs/qwen38_27b/circle_packing_n${n}/circle_certificate.json"
done
```

The GPU records give the measured H200 latency and benchmark configuration. The AtCoder records link to the official scored submissions. The denoising record provides the two normalized metrics whose mean gives each held-out score. [GPU benchmark](../../../openevolve_adapted/examples/gpu_mode/README.md#re-evaluate-a-program) · [AHC public cases](../../../openevolve_adapted/examples/ahc/README.md#re-evaluate-a-program) · [Denoising evaluation](../../../openevolve_adapted/examples/denoising/README.md) · [Reproduction guide](../../../docs/reproduction.md)
