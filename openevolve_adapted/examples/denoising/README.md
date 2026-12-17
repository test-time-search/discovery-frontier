# Single-cell denoising

Search minimizes Pancreas MSE. Evaluate the selected program on the held-out
PBMC and Tabula datasets after the search.
[Task sources and provenance](reference/README.md)

The [cluster setup](../../../hpc_bash/README.md#environment-setup) installs a
Python 3.11 evaluator at `$DISCOVERY_DATA_ROOT/denoising_py311` and a pinned,
patched OpenProblems checkout at `$DEPS_ROOT/openproblems`. To install or
check just the evaluator, run `bash scripts/setup_denoising_env.sh` from the
repository root.

## PBMC / Tabula OpenProblems Benchmark

Run both datasets in one CPU job from the repository root. This example allows
time to prepare the data on the first run.

```bash
mkdir -p logs
PROGRAM_PATH="$PWD/results/best_programs/qwen38_27b/denoising_pancreas/best_program.py" \
DATASETS=pbmc,tabula SUBPROCESS_TIMEOUT_S=1200 \
sbatch -t 08:00:00 --cpus-per-task=32 --mem=256G \
  hpc_bash/submit_denoising_openproblems_benchmark.slurm
```

For your own completed run, replace the `PROGRAM_PATH` assignment with
`BEST_ROOT="$RUN_DIR/records/best_program"`. The wrapper selects the program
with the lowest `metrics.raw_score` across the saved steps.

The wrapper reuses prepared datasets in `$DISCOVERY_DATA_ROOT/denoising_frozen_resources`.
Use `FORCE_PREPARE=1` only to replace them. In
`evidence/denoising_openproblems_benchmark_<job_id>.json`, check that each
dataset has `status: ok` and `openproblems_benchmark_aligned: true`. Each score
averages the normalized MSE and Poisson metrics. Higher is better.
[27B evaluation record](../../../results/best_programs/qwen38_27b/denoising_pancreas/verification.json)

## Optional manual evaluation

On an allocated CPU node, prepare missing datasets once. Skip the preparation
command if both datasets are already present.

```bash
source scripts/config/site_env.sh
PY="$DISCOVERY_DATA_ROOT/denoising_py311/bin/python"
DATA="$DISCOVERY_DATA_ROOT/denoising_frozen_resources"
export OPENPROBLEMS_CACHE_DIR="$DISCOVERY_DATA_ROOT/openproblems_cache"
export PYTHONPATH="$PWD:$PWD/openevolve_adapted:$DEPS_ROOT/openproblems"
"$PY" -m openevolve_adapted.examples.denoising.prepare_resources \
  --source openproblems --data-root "$DATA" --datasets pbmc,tabula \
  --output "$DATA/prepare_summary.json"
```

Run the benchmark in the same shell and read the JSON result on stdout.

```bash
"$PY" -m openevolve_adapted.examples.denoising.postrun_benchmarks \
  --program-path results/best_programs/qwen38_27b/denoising_pancreas/best_program.py \
  --datasets pbmc,tabula --data-root "$DATA" --strict-openproblems-resources \
  --use-subprocess --python-executable "$PY" --subprocess-timeout-s 1200 \
  --require-openproblems-benchmark
```
