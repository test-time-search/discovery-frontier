# ![Discovery Frontier](assets/frontier-wordmark.svg)

[English](README.md) · **简体中文**

**Discovery Frontier** 是面向科学发现的测试时搜索（test-time search）框架。你可以用它改进数学问题的上下界，也可以搜索延迟更低的 GPU 内核。

搜索时可以更新模型权重，也可以冻结权重。你还可以在相同预算下比较不同的搜索策略，沿着搜索轨迹回看关键突破是如何发生的。

**[快速上手](#运行单步测试)** · [观看影片&nbsp;·&nbsp;1:54](https://test-time-search.github.io/discovery-frontier/zh/#film) · [交互式搜索树][erdos-tree] · [论文](https://arxiv.org/abs/2612.21499) · [项目主页](https://test-time-search.github.io/discovery-frontier/zh/) · [27B&nbsp;结果](results/best_programs/qwen38_27b/README.md)

[![观看 Discovery Frontier 影片，英文配音，中文字幕。前两个名额不变，第三个名额从 s₃ 换成 s₄。](assets/discovery-frontier-poster.jpg)](https://test-time-search.github.io/discovery-frontier/zh/#film)

哪些解值得放在同一批里探索？**DFT** 根据以往的探索结果估计候选解的潜力，并据此排序。**LC-DFT** 还会考虑候选解与已选解的亲缘关系。图中，s₃ 的分数高于 s₄，但它和已选的 s₁ 有较近的共同祖先，因此 LC-DFT 把第三个名额给了 s₄。[查看选择过程](https://test-time-search.github.io/discovery-frontier/zh/#batch-selection)

## 框架概览

[![Erdős 搜索第 34 步。LC-DFT 从 392 个候选解中选出 8 个父节点，每行展示一个父节点的 64 次尝试。下一轮的缓冲区保留了 390 个旧解和 12 个新解，共 402 个解。](assets/framework-overview.zh-CN.svg)](assets/framework-overview.zh-CN.svg)

[DFT、LC-DFT 和 PUCT](configs/README.md#method-profiles) 共用同一套生成和评测代码。以 Erdős 最小重叠问题为例，搜索到[第 34 步][erdos-tree]时，LC-DFT 选中了 DFT 排名第 18 的父节点。本轮改进上界的 3 个子代都来自这个父节点。[查看模块分工](docs/tt_integration.md#responsibilities)

## 运行单步测试

[安装指南](hpc_bash/README.md#environment-setup) · [任务配置](configs/README.md) · [硬件需求](docs/reproduction.md#runtime-and-hardware)

用 **Qwen3-8B** 在 **Circle-26** 上运行一步搜索。目标是在单位正方形内放入 26 个互不重叠的圆，让半径之和尽可能大。DFT 选出 8 个父节点，模型从每个父节点出发尝试 64 次，共 512 次，随后更新权重。

这个 [Slurm 作业](hpc_bash/README.md#profiles-without-a-cpu-pool)在**同一个节点**上完成训练和评测，使用 **8 张 GPU 和 224 个逻辑 CPU**。完成安装后，激活运行环境，在仓库根目录运行以下命令。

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

用 `sbatch` 返回的作业编号跟踪进度。作业完成后，可以从搜索记录中查看 DFT 选中的父节点和每次尝试的评测结果。

**[生成交互式搜索树](tools/tt_canonical_selector/README.md#build-a-tree-from-your-smoke-test)** · [校验搜索记录](hpc_bash/README.md#training-checks)

## 比较搜索策略

论文中的 LC-DFT 调度至少需要两步。进行 [50 步对比实验](docs/reproduction.md#method-selection)时，两种方法都要把 `--purpose smoke` 改为 `--purpose full`，并按[预计运行时间](docs/reproduction.md#runtime-and-hardware)延长上例中 Slurm 的 4 小时时限（`--time`）。

| 方法 | `--method` 对应的配置文件 |
| --- | --- |
| DFT | [`configs/methods/dft.yaml`](configs/methods/dft.yaml) |
| LC-DFT | [`configs/methods/lc_dft.yaml`](configs/methods/lc_dft.yaml) |

两次运行 `resolve` 时只替换 `--method`，保持模型、验证器和搜索预算一致。若要冻结模型权重，两条命令都加上 `--set IS_TRAINING=False`。

[选择任务和模型](docs/reproduction.md) · [查看各策略的配置](configs/README.md#method-profiles) · [实现自己的策略](docs/custom-strategy.md)

## 浏览搜索树

这棵树记录了「框架概览」中那次 Erdős 搜索的全部 50 步，打开时定位到**第 34 步**。切换步数可查看每轮选中的父节点，点击任一节点可查看它的祖先和子代。**[打开交互式搜索树][erdos-tree]**

[![Erdős 搜索树随 50 步搜索逐渐展开。圆环标出选中的父节点，星号标出当前最优解。](assets/erdos-search.gif)][erdos-tree]

[erdos-tree]: https://test-time-search.github.io/discovery-frontier/results/current_dashboard/search_tree/runs/qwen3_8b_trTrue_erdos_seed42_full_max_reverse_centered_sigmoid_v1_full_source_repB_20260915T1105Z_4f4b2a79/index.html#rollout=34&phase=attempt_final

## 一次搜索能得到什么？

框架会将每一步通过验证的最佳程序及其得分保存到[对应的结果目录](hpc_bash/README.md#results)。

以 TriMul 为例，**Qwen3.8-27B** 在**第 48 步**找到了[本次搜索中最快的内核](results/best_programs/qwen38_27b/trimul/best_program.py)。它在 NVIDIA H200 上的[实测延迟](results/best_programs/qwen38_27b/trimul/verification.json)为 **881.66&nbsp;µs**。

[![NVIDIA H200 上 TriMul 内核在第 9、24 和 49 步的延迟分布。越靠右，延迟越低。](assets/trimul-search.png)](assets/trimul-search.png)

延迟分布的主峰从第 9 步的 **1,149 µs** 移至第 49 步的 **926 µs**。星号标出的是最快的单个内核，其延迟比[文献最佳值](https://arxiv.org/html/2604.19341v2)（1,020.0 µs）低 13.6%。本次搜索共尝试 25,600 次，仅为文献对照方法默认采样预算的一半。

[全部 10 份最佳程序及验证材料](results/best_programs/qwen38_27b/README.md) · [完整结果对比](https://test-time-search.github.io/discovery-frontier/zh/#results-27b)

## 引用

[arXiv:2612.21499](https://arxiv.org/abs/2612.21499) · [下载 BibTeX](assets/discovery-frontier.bib)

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

## 项目来源与许可

本框架基于 ThetaEvolve、Slime、OpenEvolve 和 TTT-Discover 开发，采用 Apache License 2.0。随仓库提供的第三方组件适用各自的许可条款。[许可证](LICENSE) · [第三方声明](licenses/README.md) · [技术文档](docs/README.md)
