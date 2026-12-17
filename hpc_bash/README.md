# Run experiments on Slurm

Run commands from the repository root. Both Qwen3-8B and Qwen3.8-27B use
`discovery-frontier`. Keep the checkout and environment unchanged while jobs run.

| Task | Guide or entrypoint |
| --- | --- |
| Prepare the shared environment | [Environment setup](#environment-setup) |
| Run smoke or full experiments | [Submit jobs](#submit-jobs) |
| Continue a saved run | [Checkpoint resume](#checkpoint-resume) |
| Verify a training step | [Training checks](#training-checks) |
| Run GPU kernel tasks | [Submit GPU jobs](../openevolve_adapted/examples/gpu_mode/README.md#submit-gpu-jobs) |
| Denoising training plus final benchmark | [Prepare data and submit](#denoising-training-and-final-benchmark) |

## Environment setup

From a shared checkout, choose a filesystem visible to the login node and all
Slurm workers. Set these variables in the shell that prepares the environment,
resolves experiments and submits jobs. Both models use the same runtime.

| Variable | Default | Purpose |
| --- | --- | --- |
| `SCRATCH_BASE` | `$HOME/.local/share/discovery-frontier` | Caches and working storage |
| `SLIME_ENV_NAME` | `discovery-frontier` | Micromamba environment name |
| `MAMBA_ROOT_PREFIX` | `$SCRATCH_BASE/micromamba` | Micromamba root |
| `DEPS_ROOT` | `$SCRATCH_BASE/deps/$SLIME_ENV_NAME` | Native dependencies and runtime readiness marker |
| `DISCOVERY_DATA_ROOT` | `$SCRATCH_BASE/data` | Run directories, model artifacts and evaluator data |

Use a clean shell and unused storage for a new build. Setup requires Linux
x86-64, Bash, Git, Python 3.10+, micromamba, `flock`, a C++ compiler, GMP,
the CUDA 12.9 toolkit with development headers, and access to the package
registries and upstream Git repositories. The CPU evaluation backend needs
Slurm job steps and Bubblewrap on workers. For `slurm_bwrap`, check that the
hard process limit (`ulimit -Hu`) inside the Slurm job is at least `65536` or
`unlimited`. Use a Git checkout with a commit for resolved launches. See the
[environment lock](../environments/README.md) for versions and repair commands.

Set absolute paths and your scheduler settings. The module names below are
examples. Omit `DISCOVERY_MODULE_INIT` when modules are already initialized
and `DISCOVERY_MODULES` when the toolchain is already loaded. Set `MAMBA_EXE`
to your executable if micromamba is outside the search path. The build job
inherits exported site and proxy settings. Add `--account` to `sbatch` and
`tools.tt_launch submit` if your scheduler requires a billing account.

```bash
export SCRATCH_BASE="/shared/scratch/$USER/discovery-frontier"
export MAMBA_EXE="$(command -v micromamba)"
export DISCOVERY_MODULE_INIT=/etc/profile
export DISCOVERY_MODULES="CUDA/12.9.1 GCCcore/13.3.0 GMP/6.3.0"
BUILD_PARTITION=build
GPU_PARTITION=gpu
CPU_PARTITION=cpu
source scripts/config/site_env.sh
mkdir -p logs
python3 -I tools/verify_environment.py --snapshot environments --check-lock
BUILD_JOB=$(sbatch --parsable --partition="$BUILD_PARTITION" --time=02:00:00 hpc_bash/setup_slime_bridge_060.slurm)
echo "$BUILD_JOB"
sacct -X -j "$BUILD_JOB" -o JobID,State,ExitCode,Elapsed
```

Wait for `COMPLETED` with exit code `0:0`. On failure, check
`logs/bridge060_build_<job>.{out,err}`. For an existing installation, follow
the [reuse and rebuild instructions](../environments/README.md#install-verify-repair-or-rebuild).

Activate the same environment in your submission shell. Repeat the site
settings first when opening a new shell. The cache helper isolates package
downloads, Python builds and extension caches under the selected scratch root.

```bash
source scripts/setup_cache_paths.sh
source scripts/config/site_modules.sh
MAMBA_EXE="$(discovery_find_micromamba)"
eval "$("$MAMBA_EXE" shell hook --shell bash --root-prefix "$MAMBA_ROOT_PREFIX")"
micromamba activate "$SLIME_ENV_NAME"
export CUDA_HOME="$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python tools/verify_environment.py --snapshot environments --scratch "$SCRATCH_BASE"
CUDA_VISIBLE_DEVICES='' python tools/check_environment_imports.py
```

Qwen3-8B uses `$DISCOVERY_DATA_ROOT/shm/Qwen3-8B`. Each launch verifies the
12 runtime files against the [model lock](../scripts/config/qwen3_8b.lock.json).
A matching copy can be read-only. To download or replace a copy, the launcher
needs a writable parent directory and access to the [pinned Hub revision](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218).
Check a local copy offline with
`python3 scripts/config/validate_hf_model.py "$DISCOVERY_DATA_ROOT/shm/Qwen3-8B"`.

For Qwen3.8-27B, run the
[four-H200 preparation job](preflight_bridge060_qwen38_27b_capacity.slurm).
The job checks that its source matches the Git commit, extracts and validates
the pinned text model, then publishes it in shared storage. Set `SAVE_PATH` if
the experiment overrides the data root. Wait for `gate_passed` in the log and
Slurm `COMPLETED` before submitting a 27B run.

```bash
sbatch --partition="$GPU_PARTITION" hpc_bash/preflight_bridge060_qwen38_27b_capacity.slurm
```

Online W&B logging uses `WANDB_API_KEY` from the shell or a private `.env`.
Without a key, the default is offline logging. Use
`--set WANDB_ENTITY=my-team --set WANDB_PROJECT=my-project` when resolving an
experiment to override the default account or project. Hugging Face accepts
`HUGGINGFACE_HUB_TOKEN` for authenticated downloads.

- **AHC.** [Prepare the shared cache](../openevolve_adapted/examples/ahc/README.md)
  with `bash openevolve_adapted/examples/ahc/get_cache.sh`. Set `AHC_PYTHON` and
  `AHC_CACHE_DIR` before resolving a job if you override their defaults.
- **Denoising.** [Set up the evaluator and run the benchmark](../openevolve_adapted/examples/denoising/README.md).
- **Data root.** Override the default per experiment with `--set SAVE_PATH=/absolute/path`.
  Prepare the evaluator caches under that same path. The Denoising Python remains at
  `$DISCOVERY_DATA_ROOT/denoising_py311/bin/python` when run outputs move.

## Configuration

Choose a task/model YAML and a method from the [configuration catalog](../configs/README.md). Check the plan with `dry-run` before creating a payload with `resolve`.

| Goal | Arguments for `dry-run` or `resolve` |
| --- | --- |
| Check DFT or PUCT with or without hard lineage exclusion, or fixed-weight LC-DFT | `--purpose smoke` |
| Check the first step of a linear or sigmoid schedule, including the paper's LC-DFT | `--purpose full --save-interval 1 --checkpoint-stop-after 1` |
| Run the full experiment | `--purpose full` |

Linear and sigmoid schedules need at least two steps. The checkpoint option keeps the full schedule and pauses after step one. The [smoke preset](../configs/purposes/smoke.yaml) sets a one-step horizon and uses a smaller batch for GPU kernel tasks.

Each `resolve` creates a new launch payload. Keep the returned payload path and submit it once. Use [resume](#checkpoint-resume) to continue an existing run. If configured, `git config --local --get tt.runtimeCheckout` shows the source checkout for fresh launches.

## Submit jobs

### Profiles with a CPU evaluation pool

For profiles with `TT_CPU_POOL_CONFIG_PATH`, use `tools.tt_launch submit` to
request the GPU and CPU nodes in one Slurm job. Preview both models before
allocating GPUs or preparing the 27B artifact.

```bash
for model in qwen3_8b qwen38_27b; do
  python -m tools.tt_launch dry-run \
    --config "configs/erdos_min_overlap/$model/erdos.yaml" \
    --method configs/methods/dft.yaml --purpose full --replicate repA
done
```

After [setup](#environment-setup), resolve one Qwen3-8B Erdős DFT step
(8 parents × 64 attempts). Check both partitions and time limits in the
submission preview.

```bash
export WANDB_MODE=offline
mkdir -p logs
PAYLOAD=$(python -m tools.tt_launch resolve \
  --config configs/erdos_min_overlap/qwen3_8b/erdos.yaml \
  --method configs/methods/dft.yaml --purpose smoke --replicate repA \
  --set TT_GENERATION_DIAGNOSTICS=1)
python -m tools.tt_launch submit --payload "$PAYLOAD" \
  --partition "$GPU_PARTITION" --cpu-partition "$CPU_PARTITION" --dry-run
```

Submit the same payload once. Follow both components with `sacct -X -j JOB_ID`.

```bash
python -m tools.tt_launch submit --payload "$PAYLOAD" \
  --partition "$GPU_PARTITION" --cpu-partition "$CPU_PARTITION"
```

The GPU and CPU components share the job's 48-hour limit and are released together. [Check typical runtimes](../docs/reproduction.md#runtime-and-hardware) when planning a full run.

After the smoke run finishes, [check the training log, checkpoint and search records](#training-checks).

For a full run, resolve a fresh payload with `--purpose full` and the desired
profile and replicate. Use `qwen38_27b` for 27B. Add `--account` and `--qos` to
the preview and submission commands if your site requires them.
See [CPU pool sizes](../docs/cpu_evaluation_pool.md).

### Profiles without a CPU pool

Submit through the model wrapper with resources matching the payload. This example
runs Qwen3-8B on Circle-26.

```bash
PURPOSE=smoke
REPLICATE=repA
mkdir -p logs
if PAYLOAD=$(python3 -m tools.tt_launch resolve \
  --config configs/circle_packing/qwen3_8b/n26.yaml \
  --method configs/methods/dft.yaml \
  --purpose "$PURPOSE" --replicate "$REPLICATE"); then
  sbatch --exclusive --no-requeue \
    -J "TT-n26-dft-${PURPOSE}-${REPLICATE}" -N 1 \
    --gpus-per-node=8 --cpus-per-task=224 -t 04:00:00 \
    -o 'logs/n26-dft_%j.out' -e 'logs/n26-dft_%j.err' \
    hpc_bash/submit_tt_qwen3.slurm --payload "$PAYLOAD"
fi
```

After the smoke test, [check the run](#training-checks) or [open your Circle-26 search tree](../tools/tt_canonical_selector/README.md#build-a-tree-from-your-smoke-test).

For a full run, set `PURPOSE=full` and adjust the time limit. Use
[submit_tt_qwen38.slurm](submit_tt_qwen38.slurm) for 27B profiles without a CPU pool.

For [GPU kernel tasks](../openevolve_adapted/examples/gpu_mode/README.md#submit-gpu-jobs),
Qwen3-8B smoke tests use four H200s and 104 logical CPUs without `--exclusive`.
Full runs use eight H200s and 224 logical CPUs.

### Denoising training and final benchmark

[Prepare PBMC and Tabula](../openevolve_adapted/examples/denoising/README.md#optional-manual-evaluation)
once before submitting both jobs. If you override `SAVE_PATH`, set `DATA` in
the preparation command to `denoising_frozen_resources` under that path.

Resolve a full Pancreas run, then use [the submission script](submit_denoising_tt_with_postrun.sh)
to run the benchmark after training succeeds.

```bash
bash hpc_bash/submit_denoising_tt_with_postrun.sh --payload "$PAYLOAD"
```

## Checkpoint resume

Resume after the previous writer has terminated and a committed checkpoint
manifest exists under `RUN_DIR/resume/checkpoints/`. Complete recovery requires
`TT_EVIDENCE_ENABLED: true`; `SAVE_INTERVAL` sets the checkpoint cadence.

With `IS_TRAINING: false`, checkpoints save the program database, sampler
history, data source counters and evidence. Resume restores this search state
and reloads the base model. `SAVE_INTERVAL: none` disables checkpoints.

```bash
RUN_DIR="$DISCOVERY_DATA_ROOT/REPLACE_WITH_EXACT_RUN_NAME"
RESUME_PAYLOAD=$(python3 -m tools.tt_launch resume --run-dir "$RUN_DIR")
```

This selects the latest committed checkpoint. Add `--checkpoint N` to select a
zero-based rollout ID. Resume keeps the run directory, model and search state,
and the original rollout count by default. To extend a completed run, add
`--num-rollout N` with the new total, including completed rounds. The original
λ schedule repeats. Submit the payload through the [same launch path](#submit-jobs).

For a deliberate checkpoint pause, resolve a full run with `--save-interval N`
and `--checkpoint-stop-after K`, where K is a save boundary below the full horizon.
The stop count is cumulative completed rounds. Omit it on the final continuation.

After the resumed job finishes, check the restored state.

```bash
python3 -m tools.tt_resume_check --payload "$RESUME_PAYLOAD"
```

Look for `CHECKPOINT_RESUME_SEGMENT_PASS`. When restoring an earlier checkpoint
with completed rounds after it, add `--require-rollback` to the check. Superseded
files move to `RUN_DIR/resume/abandoned/`. Rebuild analyses from the accepted
evidence. See [resuming with a different CPU pool](../docs/cpu_evaluation_pool.md#resume-with-a-different-pool).

## Training checks

For either [first-step check](#configuration), confirm that Slurm reports
`COMPLETED` with exit code `0:0`.

**Smoke test (`--purpose smoke`).** Use the original `PAYLOAD` to verify the
complete run. Look for `"rollout_count":1` and `"status":"verified"`.

```bash
RUN_DIR=$(python -c '
import json, sys
print(json.load(sys.stdin)["paths"]["run_dir"])
' < "$PAYLOAD") &&
python -m tools.tt_canonical_selector.verify \
  --input-dir "$RUN_DIR/records/execution_evidence_v2"
```

**Pause after step one (`--checkpoint-stop-after 1`).** Look for
`[tt-checkpoint] committed rollout_id=0` followed by
`TT_CHECKPOINT_STOP status=paused completed_rollouts=1` in the log. The run
remains `in_progress`. [Verify rollout 0](../tools/tt_canonical_selector/README.md#verify-evidence)
by passing the chosen attempt's `leaf_path` under `execution_evidence_v2/` to
`--input-dir`.

**Training.** Check `actor_train` for finite gradients. Qwen3-8B writes
diagnostics to `RUN_DIR/diagnostics/training_acceptance/`. For Qwen3.8-27B,
enable them with `--set TT_TRAINING_ACCEPTANCE=1`.

- Check `optimizer.rank*.jsonl` for `"status": "pass"` on each rank.
- Phased TriMul and MLA Decode smoke tests skip the final weight transfer.
  For other first-step checks, confirm `after_rollout_0` in `receivers.jsonl`.

With `--set TT_GENERATION_DIAGNOSTICS=1`, inspect finish reasons and token counts
in `RUN_DIR/diagnostics/generation/phase*.json.gz`.

## Results

The search saves the best program for each recorded step with a valid result in
`RUN_DIR/records/best_program/best_step_<N>/`. Compare `metrics.raw_score` in
`best_metadata_step_<N>.json` using the [task-specific scoring rules](../docs/reproduction.md#comparing-scores).

For an independent check, follow the instructions for your task.

- [AHC public cases](../openevolve_adapted/examples/ahc/README.md#re-evaluate-a-program) use `best_program_step_<N>.cpp`.
- [GPU kernels](../openevolve_adapted/examples/gpu_mode/README.md#re-evaluate-a-program) and [held-out denoising](../openevolve_adapted/examples/denoising/README.md) use `best_program_step_<N>.py`.
- [Mathematical results](../results/best_programs/qwen38_27b/README.md#verify-the-results) can be checked from saved constructions.
