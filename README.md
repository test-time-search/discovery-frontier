# ![Discovery Frontier](assets/frontier-wordmark.svg)

**English** · [简体中文](README.zh-CN.md)

**Discovery Frontier** is a framework for test-time search on scientific discovery problems, from finding tighter mathematical bounds to designing faster GPU kernels.

Run searches with or without model updates, compare search strategies, and trace how discoveries emerge.

**[Get&nbsp;started](#run-a-smoke-test)** · [Watch&nbsp;the&nbsp;film&nbsp;·&nbsp;1:54](https://test-time-search.github.io/discovery-frontier/#film) · [Search&nbsp;tree][erdos-tree] · [Paper](https://arxiv.org/abs/2612.21499) · [Project&nbsp;page](https://test-time-search.github.io/discovery-frontier/) · [27B&nbsp;results](results/best_programs/qwen38_27b/README.md)

[![Play Discovery Frontier with English narration and captions. The first two slots stay fixed while the third switches from s₃ to s₄.](assets/discovery-frontier-poster.jpg)](https://test-time-search.github.io/discovery-frontier/#film)

Which solutions should we explore in the same batch? **DFT** uses past results to rank candidates by their potential for improvement. **LC-DFT** also considers shared ancestry. Here, s₃ scores higher than s₄ but shares a recent ancestor with s₁, so LC-DFT gives the third slot to s₄. [See the choice in motion](https://test-time-search.github.io/discovery-frontier/#batch-selection)

## Framework overview

[![Erdős step 34. LC-DFT selects 8 parents from 392 solutions. Each row shows 64 attempts from one parent. The next buffer contains 390 previous solutions and 12 new ones, 402 in total.](assets/framework-overview.svg)](assets/framework-overview.svg)

[DFT, LC-DFT and PUCT](configs/README.md#method-profiles) share the same generation and evaluation code. At [step&nbsp;34][erdos-tree] of the Erdős minimum overlap search, LC-DFT selected the parent ranked 18th by DFT. All three offspring that beat the previous upper bound came from that parent. [Explore&nbsp;the&nbsp;code](docs/tt_integration.md#responsibilities)

## Run a smoke test

[Installation](hpc_bash/README.md#environment-setup) · [Task configurations](configs/README.md) · [Hardware](docs/reproduction.md#runtime-and-hardware)

Run **Qwen3-8B** for one step on **Circle-26**. The goal is to fit 26 non-overlapping circles in a unit square and maximize the sum of their radii. DFT selects 8 parents. The model makes 64 attempts per parent (512 in total), then updates its weights.

This [Slurm job](hpc_bash/README.md#profiles-without-a-cpu-pool) runs training and evaluation on **one node with 8 GPUs and 224 logical CPUs**. After setup, activate the environment and run these commands from the repository root.

```bash
mkdir -p logs &&
PAYLOAD=$(python -m tools.tt_launch resolve \
  --config configs/circle_packing/qwen3_8b/n26.yaml \
  --method configs/methods/dft.yaml \
  --purpose smoke --replicate repA) &&
sbatch --no-requeue --time=04:00:00 \
  hpc_bash/submit_tt_qwen3.slurm \
  --payload "$PAYLOAD"
```

Track the job with the ID from `sbatch`. Once it finishes, the search records show which parents DFT selected and how each attempt performed.

**[Build your search tree](tools/tt_canonical_selector/README.md#build-a-tree-from-your-smoke-test)** · [Verify records](hpc_bash/README.md#training-checks)

## Compare search strategies

The paper’s LC-DFT schedule requires at least two steps. Replace `--purpose smoke` with `--purpose full` for both methods in a [50-step comparison](docs/reproduction.md#method-selection). Increase the four-hour Slurm time limit (`--time`) to cover the [expected runtime](docs/reproduction.md#runtime-and-hardware).

| Method | File for `--method` |
| --- | --- |
| DFT | [`configs/methods/dft.yaml`](configs/methods/dft.yaml) |
| LC-DFT | [`configs/methods/lc_dft.yaml`](configs/methods/lc_dft.yaml) |

Run `resolve` twice, changing only `--method` to keep the model, verifier and search budget fixed. To freeze model weights, add `--set IS_TRAINING=False` to both commands.

[Choose a task and model](docs/reproduction.md) · [Compare method profiles](configs/README.md#method-profiles) · [Implement your own strategy](docs/custom-strategy.md)

## Explore the search tree

The tree shows all 50 steps of the Erdős search from the framework overview. It opens at **step&nbsp;34**. Select a step to see the chosen parents, or click a node to trace its ancestors and offspring. **[Open the interactive search tree][erdos-tree]**

[![The Erdős search tree grows over 50 steps. Rings mark selected parents and stars mark the best solutions so far.](assets/erdos-search.gif)][erdos-tree]

[erdos-tree]: https://test-time-search.github.io/discovery-frontier/results/current_dashboard/search_tree/runs/qwen3_8b_trTrue_erdos_seed42_full_max_reverse_centered_sigmoid_v1_full_source_repB_20260915T1105Z_4f4b2a79/index.html#rollout=34&phase=attempt_final

## What you get from a search

For each step with a valid result, Discovery Frontier saves the best program and its score in [that step’s output directory](hpc_bash/README.md#results).

Our **Qwen3.8-27B** search found its [fastest TriMul kernel](results/best_programs/qwen38_27b/trimul/best_program.py) at **step&nbsp;48**. Its [measured latency](results/best_programs/qwen38_27b/trimul/verification.json) on an NVIDIA H200 was **881.66&nbsp;µs**.

[![TriMul latency distributions on NVIDIA H200 at search steps 9, 24 and 49. Faster programs are farther to the right.](assets/trimul-search.png)](assets/trimul-search.png)

The main peak of the latency distribution shifted from **1,149 µs** at step 9 to **926 µs** at step 49. The fastest individual kernel, marked with a star, had 13.6% lower latency than the [best published result](https://arxiv.org/html/2604.19341v2) of 1,020.0 µs. We used 25,600 attempts, half the reference method’s default budget.

[Best programs for all 10 tasks](results/best_programs/qwen38_27b/README.md) · [Full&nbsp;comparison](https://test-time-search.github.io/discovery-frontier/#results-27b)

## Citation

[arXiv:2612.21499](https://arxiv.org/abs/2612.21499) · [BibTeX file](assets/discovery-frontier.bib)

```bibtex
@misc{peng2026allocate,
  title = {Allocate, Don't Just Rank: Reducing Redundancy in
           Test-Time Search for Scientific Discovery},
  author = {Chunli Peng and Chenghao Qiu and Yufeng Yang and
            Yining Yang and Yi Zhou and Xiaoning Qian},
  year = {2026},
  eprint = {2612.21499},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url = {https://arxiv.org/abs/2612.21499}
}
```

## Source and attribution

The framework builds on ThetaEvolve, Slime, OpenEvolve and TTT-Discover. The project uses Apache License 2.0, with component-specific terms for bundled third-party materials. [License](LICENSE) · [Third-party notices](licenses/README.md) · [Documentation](docs/README.md)
