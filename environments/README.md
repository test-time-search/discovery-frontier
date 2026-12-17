# Discovery Frontier environment lock

Qwen3-8B and Qwen3.8-27B share one Linux x86-64 training environment.
The default micromamba name is `discovery-frontier`. Start with the
[Slurm setup and smoke test](../hpc_bash/README.md#environment-setup).
The installation always reads this directory from the submitted checkout.

| Component | Locked runtime |
| --- | --- |
| Python | 3.12.14 |
| PyTorch / CUDA toolkit | 2.13.0+cu129 / 12.9 |
| Transformers | 5.12.1 |
| Megatron Bridge | 0.6.0, with the text runtime overlay |
| Ray / SGLang Router | 2.55.1 / 0.3.2 |

## What the lock covers

- [snapshot.json](snapshot.json) records Conda builds, Python packages, Git revisions
  and editable checkouts.
- [conda-linux-64.lock](conda-linux-64.lock) lists artifact URLs and MD5 hashes.
  [resolved-environment.txt](resolved-environment.txt) pins the Python packages and build policy.
  The installer places `Megatron-Bridge`, `Megatron-Bridge/3rdparty/Megatron-LM`
  and `sglang/python` under `DEPS_ROOT`. The verifier checks their paths, tracked files
  and overlay hashes.
- [sglang-build-constraints.txt](sglang-build-constraints.txt) pins the SGLang build tools.
  The default build targets CUDA 12.9 and compute capability 9.0.

Verify the six inputs in [SHA256SUMS](SHA256SUMS), including the
[runtime checksum](resolved-environment.txt.sha256) and expected [pip check output](pip-check.txt),
from the repository root.

```bash
python3 -I tools/verify_environment.py --snapshot environments --check-lock
```

## Install, verify, repair or rebuild

1. **Install** in unused shared storage. The [setup job](../hpc_bash/setup_slime_bridge_060.slurm)
   runs [setup_environment.sh](../scripts/setup_environment.sh) to verify the lock, install the
   training packages and [CPU solvers](../scripts/requirements-cpu-scientific.txt), and check
   native imports and model startup requirements. It writes `preflight-environment-ready.json`
   under `DEPS_ROOT`, then sets up the separate Python 3.11 evaluators for AHC and Denoising.
   Wait for both evaluator checks to finish.
2. **Reuse** an installation by resubmitting the setup job. It checks ownership, paths,
   versions and the readiness marker before revalidating the packages.
3. **Repair** an isolated SGLang version mismatch with `bash scripts/repair_sglang_locked.sh`.
   Use the same toolchain, source revision and editable path. For native libraries,
   see [TMS and Apex repairs](#native-extension-repair).
4. **Rebuild** in a fresh shell with an unused `SCRATCH_BASE`. Clear path overrides
   or point them to new storage.

After [activation](../hpc_bash/README.md#environment-setup), these commands
repeat the training checks without installing packages.

```bash
python tools/verify_environment.py --snapshot environments --scratch "$SCRATCH_BASE"
CUDA_VISIBLE_DEVICES='' python tools/check_environment_imports.py
```

Successful setup writes `snapshot-verification.json` and
`cpu-imports-verification.json` under `DEPS_ROOT`.

## Native extension repair

If the package version matches the lock but its native library fails inspection,
wait for jobs using the environment to finish. Run the relevant command from the
repository root with the same [site settings](../hpc_bash/README.md#environment-setup).

### torch-memory-saver (TMS)

```bash
mkdir -p logs &&
TMS_JOB=$(sbatch --parsable --partition="$BUILD_PARTITION" \
  --time=00:15:00 --cpus-per-task=8 --mem=16G \
  --export=ALL,BRIDGE060_TMS_ONLY=1,BRIDGE060_APEX_ONLY=0 \
  hpc_bash/setup_slime_bridge_060.slurm) &&
echo "TMS_JOB=$TMS_JOB"
```

### Apex

For Apex alone, omit the `--dependency` line. Otherwise wait for TMS to succeed
using its job ID.

```bash
mkdir -p logs &&
APEX_JOB=$(sbatch --parsable --partition="$BUILD_PARTITION" \
  --time=00:45:00 --cpus-per-task=16 --mem=64G \
  --dependency="afterok:${TMS_JOB}" \
  --export=ALL,BRIDGE060_TMS_ONLY=0,BRIDGE060_APEX_ONLY=1 \
  hpc_bash/setup_slime_bridge_060.slurm) &&
echo "APEX_JOB=$APEX_JOB"
```

Check for `TMS_READY` or `APEX_READY` in `logs/bridge060_build_<job>.out`
and a Slurm exit code of `0:0`. Then run a [training check](../hpc_bash/README.md#training-checks).
