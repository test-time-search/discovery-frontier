# AHC039 and AHC058

Both tasks use the ALE-Bench evaluator adapted by TTT-Discover. The
[cluster setup](../../../hpc_bash/README.md#environment-setup) installs its Python
3.11 environment. From the repository root, download the shared public inputs and
native testers once before evaluation.

```bash
bash openevolve_adapted/examples/ahc/get_cache.sh
```

The [installer](get_cache.sh) checks the [upstream archive](https://github.com/test-time-training/discover/blob/6c40e82dab9d5de7416ac873ad5cd3106084aaed/examples/ahc/get_cache.sh)
against a pinned SHA-256 digest. To install or check just the evaluator, run
`bash scripts/setup_ahc_env.sh`. If you launch with `--set SAVE_PATH=/absolute/path`,
export the same `SAVE_PATH` before setup. For custom paths, set `AHC_ENV_DIR`
or `AHC_PYTHON` and `AHC_CACHE_DIR` to absolute paths visible to every worker.

## Re-evaluate a program

On a CPU worker with a C++20 compiler, GMP and GMPXX, run the bundled 27B
AHC039 solution on the public cases. Set `AHC_GXX12_COMPILER` to an absolute
compiler path if automatic discovery fails.

```bash
source scripts/config/site_env.sh
ROOT="${SAVE_PATH:-$DISCOVERY_DATA_ROOT}"
PY="${AHC_PYTHON:-${AHC_ENV_DIR:-$ROOT/ahc_py311}/bin/python}"
"$PY" -m openevolve_adapted.examples.ahc.compiler_shim --shim-dir "$ROOT/ahc_bin" &&
PATH="$ROOT/ahc_bin:$PATH" PYTHONPATH="$PWD:$PWD/openevolve_adapted" \
AHC_CACHE_DIR="${AHC_CACHE_DIR:-$ROOT/ahc_cache}" AHC_EXECUTION_MODE=local \
"$PY" -m openevolve_adapted.examples.ahc.run_real_verifier \
  --config configs/ahc/qwen38_27b/ahc039.yaml \
  --program-path results/best_programs/qwen38_27b/ahc039_geometry/best_program.cpp
```

Check `error` and `accepted_fraction` before interpreting `raw_score`, the mean
over public cases. The paper reports [official AtCoder submission totals](../../../results/best_programs/qwen38_27b/README.md).
To check AHC058, use `ahc058.yaml` and `ahc058_scheduling/best_program.cpp`.

## Bundled problem resources

AHC039 builds its prompt from the bundled ALE-Bench problem files. AHC058
includes the [original prompt](https://github.com/test-time-training/discover/blob/6c40e82dab9d5de7416ac873ad5cd3106084aaed/examples/ahc/prompt.py)
and [contest files](https://github.com/test-time-training/discover/tree/6c40e82dab9d5de7416ac873ad5cd3106084aaed/examples/ahc/lib/problems/ahc058).
The launcher checks their hashes before execution.
[Prompt comparisons](../../../docs/upstream-comparison.md) · [Attribution](../../../licenses/README.md)
