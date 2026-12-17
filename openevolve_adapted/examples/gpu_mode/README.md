# GPU Mode

The [cluster setup](../../../hpc_bash/README.md#environment-setup) installs Torch,
Triton and the bundled KernelBot verifier dependencies. The 8B and 27B profiles
use `local_hpc` with phased verification. After generation, the verifier uses the
same GPUs for TriMul (`h200_local`) or MLA Decode (`h200_native`).

Leave the [CUDA overrides](../../../configs/README.md#gpu-kernels) unset for phased verification.

## Submit GPU jobs

Run these examples from the repository root after [preparing the model](../../../hpc_bash/README.md#environment-setup).
Use `mla_decode_nvidia.yaml` in place of `trimul.yaml` for MLA Decode.

### Qwen3-8B smoke test

Use four H200s and 104 logical CPUs. The `--wrap` command bypasses the full-node
resource directives in the Slurm script. DFT generates 64 attempts from one parent.

```bash
mkdir -p logs
if PAYLOAD=$(python3 -m tools.tt_launch resolve \
  --config configs/gpu_mode/qwen3_8b/trimul.yaml \
  --method configs/methods/dft.yaml --purpose smoke --replicate repA); then
  export PAYLOAD
  SUBMISSION=$(sbatch --parsable --no-requeue --export=ALL --chdir="$PWD" \
    -N 1 --ntasks=1 --gpus-per-node=H200:4 --cpus-per-task=104 -t 08:00:00 \
    -o 'logs/gpu-trimul-phased-smoke-repA_%j.out' \
    -e 'logs/gpu-trimul-phased-smoke-repA_%j.err' \
    --wrap='exec bash hpc_bash/submit_tt_qwen3.slurm --payload "$PAYLOAD"') &&
  JOB_ID=${SUBMISSION%%;*} && echo "$JOB_ID"
fi
```

Follow the single complete rollout with `tail -F "logs/gpu-trimul-phased-smoke-repA_${JOB_ID}.out"`.
Check for `stage=guardian_armed` on both `engine_rank=0` and `engine_rank=1`,
each with `guardian_phase=armed` and `sentinel_phase=armed`. Look for these events in order.

```text
GPU_PHASED rollout_id=0 stage=generation_complete children=64
GPU_PHASED rollout_id=0 stage=rollout_engines_unloaded engines=2
GPU_PHASED rollout_id=0 stage=canary_complete slots=4
GPU_PHASED rollout_id=0 stage=quiescence_complete verified=<real-request-count>
GPU_PHASED rollout_id=0 stage=commit_complete children=64
```

- Candidates passing static checks enter one work-conserving queue. The log contains
  zero or more `stage=verifier_progress` markers. For more than four GPU requests,
  check for a refill with `unique_started>4` while
  `completed<4`.
- Confirm `COMPLETED` with exit code `0:0` using
  `sacct -j "$JOB_ID" -o JobID,State,ExitCode,Elapsed`.

### Full runs and Qwen3.8-27B smoke tests

Both full profiles use eight H200s and 224 logical CPUs. For Qwen3.8-27B TriMul
with LC-DFT, submit the following job.

```bash
mkdir -p logs
if PAYLOAD=$(python3 -m tools.tt_launch resolve \
  --config configs/gpu_mode/qwen38_27b/trimul.yaml \
  --method configs/methods/lc_dft.yaml --purpose full --replicate repA); then
  sbatch --exclusive --no-requeue -N 1 --gpus-per-node=H200:8 \
    --cpus-per-task=224 -t 48:00:00 \
    hpc_bash/submit_tt_qwen38.slurm --payload "$PAYLOAD"
fi
```

For a full 8B run, switch to `qwen3_8b` and `submit_tt_qwen3.slurm`.
For a 27B smoke test, keep the full node and use `dft.yaml` with `--purpose smoke`.
See [first-step checks](../../../hpc_bash/README.md#configuration) for scheduled
methods and [checkpoint resume](../../../hpc_bash/README.md#checkpoint-resume) for longer runs.

## Re-evaluate a program

In the activated [training environment](../../../environments/README.md), run
this command from the repository root on a worker with one allocated NVIDIA H200
visible to CUDA. It checks the bundled 27B TriMul kernel and measures latency.

```bash
python -m openevolve_adapted.examples.gpu_mode.run_real_verifier \
  --config configs/gpu_mode/qwen38_27b/trimul.yaml \
  --program-path results/best_programs/qwen38_27b/trimul/best_program.py \
  --backend local_hpc --case-type success
```

Add `--dry-run` to check the environment before running the kernel. On success,
compare `normalized_metrics.raw_score` in microseconds with the
[original H200 measurement](../../../results/best_programs/qwen38_27b/trimul/verification.json).
Lower is faster. For MLA Decode, use `mla_decode_nvidia.yaml` and
`mla_decode/best_program.py` in the same base directories.

## Optional standalone Modal verifier

Use a separate Python 3.13.11 environment for [Modal dependencies](requirements.txt).
Their NumPy requirement conflicts with the training lock. Install them with
`python -m pip install -r openevolve_adapted/examples/gpu_mode/requirements.txt`
and configure `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` and access to the deployed app.

In the command above, replace `--backend local_hpc` with
`--backend modal --gpu-target h100_compat` for TriMul (H100 compatibility only)
or `--backend modal --gpu-target h200_native` for MLA Decode.
