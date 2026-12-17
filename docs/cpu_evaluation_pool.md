# CPU evaluation pools

Profiles with `TT_CPU_POOL_CONFIG_PATH` run training and Ray on one node with
8 GPUs, 224 logical CPUs and 100 evaluation slots. Each additional CPU node
has 256 GiB of memory and reserves one core for its controller.

| Model | Task | [Pool profile](../configs/execution_backends/cpu_pools/) | Extra nodes × logical CPUs | Slots per extra node | Total slots |
| --- | --- | --- | ---: | ---: | ---: |
| 8B | Erdős | [erdos_352.yaml](../configs/execution_backends/cpu_pools/erdos_352.yaml) | 3 × 170 | 84 | 352 |
| 8B | AC1 | [ac1_480.yaml](../configs/execution_backends/cpu_pools/ac1_480.yaml) | 4 × 192 | 95 | 480 |
| 8B | AC2 | [ac2_480.yaml](../configs/execution_backends/cpu_pools/ac2_480.yaml) | 4 × 192 | 95 | 480 |
| 27B | Erdős | [qwen38_erdos.yaml](../configs/execution_backends/cpu_pools/qwen38_erdos.yaml) | 1 × 122 | 60 | 160 |
| 27B | AC1 | [qwen38_ac1.yaml](../configs/execution_backends/cpu_pools/qwen38_ac1.yaml) | 2 × 126 | 62 | 224 |
| 27B | AC2 | [qwen38_ac2.yaml](../configs/execution_backends/cpu_pools/qwen38_ac2.yaml) | 2 × 126 | 62 | 224 |
| 27B | Circle-26, Circle-32 | [qwen38_circle.yaml](../configs/execution_backends/cpu_pools/qwen38_circle.yaml) | 1 × 122 | 60 | 160 |

## Resolve and submit

[Submit both components together](../hpc_bash/README.md#profiles-with-a-cpu-evaluation-pool).
All nodes need access to the same checkout, [solver packages](cpu_execution_backend.md#math-dependencies)
and scratch storage. The launcher checks both allocations against the profile.

Workers reuse each slot once the candidate and scorer exit and Slurm confirms
cleanup. If the pool stops, check the [failure records](cpu_execution_backend.md#cpu-pool-cancellation-and-failure-records).

## Resume with a different pool

[Resume](../hpc_bash/README.md#checkpoint-resume) reuses the recorded pool.
To switch to another supported profile for the same task and model, append
`--cpu-pool-config` and its repository-relative path to `resume`. For example,
use `--cpu-pool-config configs/execution_backends/cpu_pools/erdos_352.yaml`
for the 352-slot 8B Erdős pool.
