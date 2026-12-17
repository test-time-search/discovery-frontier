# Plot mathematical constructions

Use `tools.visualization.plot_math_results` for Erdős, AC1 or circle packing. For a tree of parent selections, use the [search-tree browser](../tt_canonical_selector/README.md#v2-search-tree-browser-and-static-figures).

## Plot the published Erdős solution

From the repository root with NumPy and Matplotlib installed, recompute the bound and put it beside a temporary copy of the solution. The [27B results](../../results/best_programs/qwen38_27b/README.md) include the construction. The plotter also needs a numeric `raw_score`.

```bash
WORK=$(mktemp -d)
python - "$WORK" <<'PY'
import json, shutil, sys
from pathlib import Path
from openevolve_adapted.examples.erdos_min_overlap.evaluators.verify import compute_objective_value

work = Path(sys.argv[1])
source = Path("results/best_programs/qwen38_27b/erdos_min_overlap/best_solution.json")
score = compute_objective_value(json.loads(source.read_text()))
shutil.copyfile(source, work / source.name)
(work / "archive_metadata.json").write_text(json.dumps({"raw_score": score}))
PY

python -m tools.visualization.plot_math_results --task erdos \
  --series LC-DFT "$WORK" --baseline human --layout overlay --out-dir "$WORK/figures"
ls "$WORK/figures"
```

The command produces PDF and PNG files. Repeat `--series LABEL DIRECTORY` to compare solutions. Use `--layout panels` for separate plots.

## Plot your own solutions

Each series directory needs a saved construction and a score. The plotter reads `best_state.json` when present and `best_solution.json` otherwise.

| `--task` | `best_state.json` → `construction` | `best_solution.json` → `current_solution.data` |
| --- | --- | --- |
| `erdos` | Height array | `[h_values, c5_bound, n_points]` |
| `ac1` | Height array | Height array |
| `circle` | `[centers, radii]` | `[centers, radii]` |

Supply `raw_score` in the selected solution, `metrics.raw_score` in `best_metadata.json`, or `raw_score` in `archive_metadata.json`. Circle also accepts `best_summary.json` with `raw_score`. All available scores must be finite and agree. Task, program and circle-count metadata must be consistent.

## Read the figures

- **Erdős.** Heights must lie in `[0, 1]` and sum to half the sequence length within NumPy's `isclose` tolerance (`rtol=atol=1e-8`). The legend rounds the upper bound up to six decimals.
- **AC1.** The second row shows the self-convolution of the original heights. Each row is independently scaled to `[0, 1]` for display. The legend rounds the upper bound up to five decimals.
- **Circle.** Use the same circle count to compare scores. The plotter checks the saved geometry with tolerance `1e-12` and displays the raw score to 12 significant digits. Use the [certificate tool](../../docs/circle_precision_repair.md) for exact feasibility and the reported lower bound.

## Optional frozen baselines

| Task | Accepted baseline IDs |
| --- | --- |
| Erdős | `human`, `alphaevolve`, `ttt-discover` |
| AC1 | `human`, `alphaevolve`, `thetaevolve`, `ttt-discover` |
| Circle | Supply comparison packings with `--series`. |

[Baseline sources and scores](math_baselines/README.md) · [MIT license](math_baselines/LICENSE)
