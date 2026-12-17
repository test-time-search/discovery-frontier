# Reproducing the experiments

Choose a task/model YAML and a method YAML. To compare strategies, change only the method and keep the model updates, verifier and budget fixed. A full run uses 50 search steps (`NUM_ROLLOUT`) with eight parents and 64 generation attempts per parent at each step.

[Configuration catalog](../configs/README.md) · [Quick checks and submission](../hpc_bash/README.md#configuration)

## Task and model selection

In the paths below, replace `MODEL` with `qwen3_8b` or `qwen38_27b`.

| Task | File under `configs/` | Score for comparison |
| --- | --- | --- |
| [Erdős minimum overlap](../openevolve_adapted/examples/erdos_min_overlap/README.md) | `erdos_min_overlap/MODEL/erdos.yaml` | Minimize the recomputed C5 upper bound |
| Autocorrelation | `ac_inequalities/MODEL/ac1.yaml`, `ac2.yaml` | Minimize the AC1 upper bound, maximize the AC2 lower bound |
| Circle packing | `circle_packing/MODEL/n26.yaml`, `n32.yaml` | Maximize sum of radii separately for each circle count |
| AHC | `ahc/MODEL/ahc039.yaml`, `ahc058.yaml` | Maximize public-case score during search. The 27B table reports official AtCoder submission totals |
| Denoising | `denoising/MODEL/pancreas.yaml` | Minimize online Pancreas MSE. Evaluate selected programs separately on held-out datasets |
| GPU kernels | `gpu_mode/MODEL/trimul.yaml`, `mla_decode_nvidia.yaml` | Minimize measured kernel latency. Match the evaluation hardware |

Before running either AHC task, [prepare the shared evaluator cache](../openevolve_adapted/examples/ahc/README.md).

- **Qwen3-8B.** The main comparison covers nine tasks, excluding AHC039. Average three runs per setting. Use distinct labels such as `repA`, `repB` and `repC` to identify runs. Labels leave the seed unchanged.
- **Qwen3.8-27B.** Select the best verified solution from one full LC-DFT run for each of the ten tasks. [Best programs and verification materials](../results/best_programs/qwen38_27b/README.md)

## Runtime and hardware

**LC-DFT with model updates.** Times cover 50 steps (25,600 attempts), excluding queue time. The table shows the mean of three runs for 8B and one run for 27B. For runs longer than your job limit, [resume from a checkpoint](../hpc_bash/README.md#checkpoint-resume).

| Task | Qwen3-8B (hours) | Qwen3.8-27B (hours) |
| --- | ---: | ---: |
| Erdős | 21.85 | 104.43 |
| AC1 | 22.24 | 101.37 |
| AC2 | 21.97 | 89.76 |
| Circle-26 | 12.11 | 95.83 |
| Circle-32 | 12.87 | 100.29 |
| AHC039 | — | 89.75 |
| AHC058 | 10.81 | 74.33 |
| Pancreas | 17.32 | 82.42 |
| TriMul | 27.94 | 103.23 |
| MLA Decode | 43.93 | 153.10 |

**Hardware.** Both models used one node with 8 NVIDIA H200 GPUs, 224 logical CPUs and about 1.77 TiB of RAM. Additional CPU evaluation nodes had 256 GiB of RAM each. The table lists **nodes × logical CPUs per node**. See [CPU pools](cpu_evaluation_pool.md) for the default profiles.

| Task | 8B additional CPUs | 27B additional CPUs |
| --- | ---: | ---: |
| Erdős | 3 × 106 or 3 × 170 (default) | 1 × 122 |
| AC1, AC2 | 4 × 192 | 2 × 126 |
| Circle-26, Circle-32 | None | 1 × 122 |
| AHC039 | — | None |
| AHC058, Pancreas, TriMul, MLA Decode | None | None |

## Method selection

Pass the files below to `--method` using paths under [configs/methods/](../configs/methods/).
See the [method profiles](../configs/README.md#method-profiles) for scoring and allocation rules.

| Experiment | Method files or overrides |
| --- | --- |
| 27B search | `lc_dft.yaml` |
| 8B comparison | `puct_hard_lineage.yaml`, `dft.yaml`, `lc_dft.yaml` |
| 8B allocation | `dft.yaml`, `dft_hard_lineage.yaml`, `lc_dft_fixed.yaml`, `lc_dft.yaml` |
| 8B lineage weights | `lc_dft.yaml`, `lc_dft_uniform_lineage.yaml` |
| 8B parent scoring | Compare `lc_puct_rank.yaml` and `lc_puct_minmax.yaml` with the three 8B comparison methods |
| 8B frozen model | `lc_dft.yaml` with `--set IS_TRAINING=False` |

## Comparing scores

Use the task verifier's raw objective and the score direction listed above to select the best candidate from each run. [Evidence and scoring contracts](tt_integration.md)

- **Circle packing.** Repair each selected construction and verify exact feasibility. For individual 8B runs and for 27B results, round the repaired sum of radii down to twelve decimal places. For the 8B DFT and LC-DFT means, average the three full-precision repaired sums first, then round the mean to the nearest value at twelve decimal places. [Circle precision repair](circle_precision_repair.md)
- **AtCoder.** For 8B AHC058, multiply the mean public-case score by 150. For 27B AHC039 and AHC058, use the official AtCoder submission totals for the selected programs. [27B best programs and submission records](../results/best_programs/qwen38_27b/README.md)
- **Denoising.** Pancreas MSE is the online objective. PBMC and Tabula evaluate the selected program on held-out data. For conditional means, report the number of completed evaluations alongside the mean.
