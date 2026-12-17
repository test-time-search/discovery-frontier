# CPU candidate execution

AC1, AC2, Erdős, Circle packing and Pancreas run each candidate in a CPU-only Slurm step inside the current allocation. The `slurm_bwrap` backend separates candidate execution from trusted preparation and scoring using Bubblewrap. AHC and GPU tasks use their own evaluators.

## Configuration

Both models read `execution_backend` from the shared task file under `openevolve_adapted/examples/<family>/configs/`. Set `python_executable`, `runtime_roots`, `step_cpus`, `logical_cpus` and `memory_mb` there. See [CPU evaluation pools](cpu_evaluation_pool.md) for node and slot counts.

- **CPU.** The reference profiles request one Slurm core (`step_cpus: 1`) with two hardware threads (`logical_cpus: 2`). A mismatch between the actual CPU set and the declared logical count stops evaluation.
- **Memory.** With `memory_mb: 0`, steps share the allocation's memory. Aggregate use can exhaust the node and affect training. A positive value reserves memory for each step. The process-tree RSS checks below are sampled, so a brief peak may exceed the threshold.
- **Files.** Mount only the required read-only runtime and package directories. Keep credentials, the source checkout, results and checkpoints outside the candidate namespace.

| Tasks | Execution deadline | Process-tree RSS threshold |
| --- | ---: | ---: |
| AC1, AC2, Erdős | 1,105 s including a 1,000 s search budget | 8,192 MiB |
| Circle-26, Circle-32 | 530 s | 8,192 MiB |
| Pancreas | 530 s shared across three phases | 16,384 MiB |

The math tasks allow a further 100 seconds for scoring AC and Erdős, or 50 seconds for Circle. Scheduling, namespace startup and cleanup are timed separately.

The default limits are 64 KiB per output stream, 16 MiB for result JSON, 1 GiB per file and 4 GiB or 10,000 entries per workspace. Workspace limits and optional `max_tasks` checks use polling.

## Math dependencies

[Cluster setup](../hpc_bash/README.md#environment-setup) installs CVXPY and the pinned solvers in `$DEPS_ROOT/cpu-scientific`. To add them to an existing environment, run `bash scripts/setup_cpu_scientific.sh`. Setup checks dependencies and runs small solver tests. A matching directory is reused. An incompatible installation stops setup.

Set `TT_CPU_SCIENTIFIC_DEPS` to use a different shared solver directory. Otherwise the launcher checks the managed directory and then the selected interpreter. The selected packages must be readable on every worker.

[Pancreas](../openevolve_adapted/examples/denoising/README.md) uses its own `DENOISING_PYTHON`. Candidates see only training counts. A trusted process evaluates the returned reconstruction. PBMC and Tabula are evaluated separately after the search.

## CPU pool cancellation and failure records

The trusted scorer assigns rewards. Candidate failures, timeouts and limit violations discard partial output. Preparation errors, scoring exceptions, missing trusted results and unconfirmed cleanup count as infrastructure failures.

If a pool stops, inspect these records under `cpu_pool/<session>/control/` before interpreting later cancellations.

- `first_failure.json` identifies the first failure, request and worker.
- `node-<rank>/stop_reason.json` records the worker's initial reason for stopping, including the observed heartbeat when applicable.
- `stop.json` records the manager's shutdown reason.

Cleanup targets the step's user processes. Failed isolation or unconfirmed process cleanup raises `ResourceContainmentFatal`.

## Validation and replay

Within an allocated CPU test job, use [cpu_backend_validation.py](../tools/cpu_backend_validation.py)
to run `probe`, `lifecycle`, `replay` or `compare`. Pass a task YAML or saved
backend mapping with `type: slurm_bwrap` to `--backend-config`.

Run the local interface and failure-handling tests from the repository root.

```bash
python -m pytest -q \
  tests/test_slurm_bwrap_config.py \
  tests/test_candidate_result_boundary.py \
  tests/test_cpu_backend_supervision_boundaries.py \
  tests/test_cpu_execution_backend_launch.py
```
