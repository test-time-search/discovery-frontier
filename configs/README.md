# Test-time search configuration catalog

Choose an [experiment profile](../docs/reproduction.md#task-and-model-selection) with
`--config` and a [method profile](#method-profiles) with `--method`. The catalog covers
ten tasks on [Qwen3-8B](models/qwen3_8b.yaml) and [Qwen3.8-27B](models/qwen38_27b.yaml).
The prefixes `tt` and `TT` stand for *test time*. Add `--set IS_TRAINING=False`
to freeze the model during search.

[Run a smoke test](../README.md#run-a-smoke-test) · [Submit a job](../hpc_bash/README.md#submit-jobs)

## Preview a configuration

From the root of a Git clone, preview the single-node Qwen3-8B Circle-26 smoke test with DFT.
This requires Python and PyYAML and works without GPUs or Slurm.

```bash
python -m pip install PyYAML
python -m tools.tt_launch dry-run \
  --config configs/circle_packing/qwen3_8b/n26.yaml \
  --method configs/methods/dft.yaml --purpose smoke --replicate repA
```

`dry-run` prints the resolved settings (`spec`) and launch arguments (`payload`)
as JSON. It reads the current Git commit and does not submit a job.

## Where to change a setting

Use the files below for Discovery Frontier runs. The [standalone OpenEvolve templates](../openevolve_adapted/configs/README.md) use a separate configuration format.

| File | Settings |
| --- | --- |
| `configs/<family>/<model_id>/<profile>.yaml` | Seed, training, optimizer, generation, checkpoint interval and evaluation concurrency |
| [Method YAML](methods/) | Parent quality, allocation, lineage weighting and coverage schedule |
| [Model YAML](models/) | Model identity and prompt renderer |
| `openevolve_adapted/examples/<TASK>/configs/*.yaml` | Prompt builder, verifier, scoring, time limits and candidate execution |
| [CPU pool YAML](execution_backends/cpu_pools/) | Nodes and slots for profiles with `TT_CPU_POOL_CONFIG_PATH` |
| [Smoke overrides](purposes/smoke.yaml) | Changes applied by `--purpose smoke` |

The experiment's `MODEL_ID` must match its directory. Its `TASK_CONFIG_PATH`
selects the shared task YAML for both models. For example, AC1 on
[8B](ac_inequalities/qwen3_8b/ac1.yaml) and [27B](ac_inequalities/qwen38_27b/ac1.yaml)
uses the same [task settings](../openevolve_adapted/examples/ac_inequalities/configs/ac1.yaml).

Set `SEED` and `TT_MAX_CONCURRENT_EVALS` in the experiment profile. Omit
`random_seed`, `database.random_seed` and `evaluator.parallel_evaluations`
from the shared task YAML. Repeating structured settings as raw Slime
arguments in `EXTRA_SLIME_ARGS` causes a launch error.

## Search budget

Full profiles use 50 search steps (`NUM_ROLLOUT`) with eight parents
(`TT_GROUPS_PER_BATCH`) and 64 attempts per parent (`TT_GROUP_SIZE`) at
each step. This gives 25,600 planned attempts.

Linear and sigmoid schedules require at least two steps. To check the first step,
[keep the full schedule and pause at the first checkpoint](../hpc_bash/README.md#configuration).

## Method profiles

All supplied methods consider the full retained pool. DFT uses
`r_target: 64` and `frontier_prior_c: 0.5`. PUCT uses `puct_c: 1.0`.

| Profile under [methods/](methods/) | How it chooses parents |
| --- | --- |
| [dft.yaml](methods/dft.yaml) | Take the highest DFT scores |
| [dft_hard_lineage.yaml](methods/dft_hard_lineage.yaml) | Rank by DFT and skip ancestors and descendants of selected parents |
| [puct_no_lineage.yaml](methods/puct_no_lineage.yaml) | Take the highest PUCT scores |
| [puct_hard_lineage.yaml](methods/puct_hard_lineage.yaml) | Apply the same lineage exclusion to PUCT ranking |
| [lc_dft.yaml](methods/lc_dft.yaml) | LC-DFT with decreasing sigmoid coverage weight, 1 to 0 (paper setting) |
| [lc_dft_fixed.yaml](methods/lc_dft_fixed.yaml) | Fix the coverage weight at 0.5 |
| [lc_dft_uniform_lineage.yaml](methods/lc_dft_uniform_lineage.yaml) | Give lineage features equal weights with the paper schedule |
| [lc_dft_sigmoid_increasing.yaml](methods/lc_dft_sigmoid_increasing.yaml) | Increase coverage weight from 0 to 1 along a sigmoid |
| [lc_dft_linear_increasing.yaml](methods/lc_dft_linear_increasing.yaml) | Increase linearly from 0 to 1 |
| [lc_dft_linear_decreasing.yaml](methods/lc_dft_linear_decreasing.yaml) | Decrease linearly from 1 to 0 |
| [lc_puct_rank.yaml](methods/lc_puct_rank.yaml) | Use PUCT quality normalized by rank with the paper schedule |
| [lc_puct_minmax.yaml](methods/lc_puct_minmax.yaml) | Use min–max normalized PUCT quality with the paper schedule |

LC-DFT and LC-PUCT select the highest-quality parent first. Each later slot
balances quality against the additional lineage coverage within the batch.
The coverage weight controls this tradeoff and the covered set resets each step.

- **Lineage features.** The shared problem root and generated ancestors
  contribute to coverage. The initial state and candidate itself are excluded.
  `allocation.lineage_weighting` defaults to `inverse_depth`, which normalizes
  `1 / (1 + candidate_depth - ancestor_depth)` across features.
  `uniform` assigns equal weight to every feature.
- **Sigmoid schedules.** For progress `p` from 0 to 1, the increasing schedule
  rescales `sigmoid(12p - 6)` to reach both endpoints. The decreasing schedule
  uses one minus that value.
- **LC-PUCT quality.** For a pool of size N, `quality.normalization: rank`
  maps one-based PUCT rank r to `(N - r + 1) / N`, preserving tie order.
  `minmax` maps the lowest and highest scores to 0 and 1. If all scores
  coincide, every candidate receives 1.

See the [strategy guide](../docs/custom-strategy.md) to add a method.

## Generation budgets

Full and smoke runs use the same token limits. The 8B defaults follow
[TTT-Discover](../docs/upstream-comparison.md).

| Model | Tasks | Phase 1 including prompt | Context window | Response limit |
| --- | --- | ---: | ---: | ---: |
| Qwen3-8B | AHC039 | 22,000 | 32,768 | 32,768 |
| Qwen3-8B | AHC058 | 25,000 | 32,768 | 32,768 |
| Qwen3-8B | All others | 26,000 | 32,768 | 32,768 |
| Qwen3.8-27B | All | 40,000 | 65,536 | 65,536 |

`TT_PHASE1_MAX_TOKENS` includes the rendered prompt. Phase 2 uses the
remaining `TT_CONTEXT_WINDOW` after the prompt, phase-1 output, inserted
prefix and `TT_CONTEXT_BUFFER` (50 tokens). The remaining response allowance
can further limit generation. When overriding these values with `--set`,
keep the phase-1 budget below the window minus the buffer and set
`ROLLOUT_MAX_RESPONSE_LEN` at least as high as the phase-1 budget.

The 27B `qwen38_thinking` sampling profile uses temperature 1.0, top-p 0.95
and top-k 20 in both generation phases.

## GPU kernels

TriMul and MLA Decode use phased verification by default
(`--gpu-phased-verifier auto`). SGLang releases the GPUs after generation
so the verifier can reuse them. **Leave both CUDA overrides unset.**
For local verification with `--gpu-phased-verifier off`, choose one of
`--set TT_GPU_VERIFIER_CUDA_VISIBLE_DEVICES=<device>` or
`--set TT_GPU_VERIFIER_ALLOW_SHARED_CUDA=1`.

| Workload | H200 GPUs | Logical CPUs | Parents × attempts per parent |
| --- | ---: | ---: | --- |
| 8B smoke | 4 | 104 | 1 × 64 for DFT methods or 1 × 8 for baseline PUCT |
| 27B smoke | 8 | 224 | 1 × 64 for DFT methods or 1 × 8 for baseline PUCT |
| Full, either model | 8 | 224 | 8 × 64 |

See [GPU launch and validation](../openevolve_adapted/examples/gpu_mode/README.md#submit-gpu-jobs)
for Slurm requests and completion checks.

## Memory and parallelism

- **Topology.** Full 8B runs use four generation engines with two GPUs each
  and training tensor parallelism (TP) of 1 with sequence parallelism disabled.
  Full 27B runs use two four-GPU engines and training TP of 2 with sequence
  parallelism enabled.
- **Requests.** Global concurrency equals `TT_SGLANG_SERVER_CONCURRENCY`
  (128) times the engine count. `TT_SGLANG_ROUTER_POLICY` can be
  `round_robin` (default), `power_of_two` or `cache_aware`.
- **Cache.** Both models set `TT_SGLANG_MEM_FRACTION_STATIC` to 0.85.
  The 27B `TT_SGLANG_MAMBA_FULL_MEMORY_RATIO` of 0.3 gives the ratio
  of GDN state cache to full-attention KV cache.
- **Packing.** `TT_TRAIN_MAX_TOKENS_PER_GPU` and
  `TT_LOG_PROBS_MAX_TOKENS_PER_GPU` target prompt plus response tokens
  per microbatch. Longer samples stay intact. A null log-probability
  budget inherits the training budget.
- **Postprocessing.** `TT_LOG_PROBS_CHUNK_SIZE` defaults to 2,048 tokens
  for log-probability and entropy calculations. Nonpositive values disable
  chunking and can increase peak memory.
- **Activation recomputation.** With `TT_RECOMPUTE_GRANULARITY: full`,
  select `uniform` or `block` and a layer count. For `selective` or `none`,
  set `TT_RECOMPUTE_METHOD` and `TT_RECOMPUTE_NUM_LAYERS` to `null`.

## Evidence and checkpoints

All profiles enable Execution Evidence V2 with `TT_EVIDENCE_ENABLED: true`
and save checkpoints every five completed steps and at the end.
`--save-interval N` changes the cadence while preserving the method schedule.
A complete search checkpoint requires evidence and a positive save interval.

Training checkpoints include the model and optimizer. Frozen-model runs
save search state and evidence and reload the base model on resume.
Follow the [resume guide](../hpc_bash/README.md#checkpoint-resume) to continue
an existing run. For the scores reported in the paper, follow the
[task-specific scoring rules](../docs/reproduction.md#comparing-scores).
