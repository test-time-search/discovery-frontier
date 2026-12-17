# Third-party notices

## Training and evolution frameworks

Discovery Frontier derives its training and evolution framework from ThetaEvolve. The source distribution preserves the upstream Apache License 2.0 and its original `Copyright 2025 Zhipu AI` notice. Discovery Frontier adds and modifies search strategies, experiment launching, task integration and evaluation. [License](../LICENSE) · [ThetaEvolve](https://github.com/ypwang61/ThetaEvolve)

- The `slime/` training and rollout code came through ThetaEvolve from the slime project. Individual source files also retain the notices of their original authors. [slime](https://github.com/THUDM/slime)
- The `openevolve_adapted/openevolve/` framework descends from OpenEvolve via ThetaEvolve. The distribution includes its Apache License 2.0. [Component license](../openevolve_adapted/LICENSE) · [OpenEvolve](https://github.com/codelion/openevolve)

## TTT-Discover benchmark resources

The benchmark integrations in `openevolve_adapted/examples/` include prompts, initial programs, scoring and evaluation helpers originating in TTT-Discover. The corresponding reference tools, test fixtures and frozen mathematical baseline constructions also reproduce material from that project. TTT-Discover's own material carries the MIT license, copyright (c) 2025 Mert Yuksekgonul. Its embedded third-party components retain their own terms as described below. [MIT license](TTT-Discover-MIT.txt) · [Reference source](https://github.com/test-time-training/discover/tree/6c40e82dab9d5de7416ac873ad5cd3106084aaed) · [Denoising source manifest](../openevolve_adapted/examples/denoising/reference/README.md)

### AtCoder and ALE-Bench

- The AHC evaluation library in `openevolve_adapted/examples/ahc/lib/` is adapted from ALE-Bench through TTT-Discover, including changes for local execution. ALE-Bench distributes its code under Apache License 2.0. [Component license](ALE-Bench-Apache-2.0.txt) · [ALE-Bench](https://github.com/SakanaAI/ALE-Bench)
- The AHC039 problem package includes AtCoder problem statements, tools and supporting data distributed via ALE-Bench. AtCoder Inc. provided the ALE-Bench dataset under CC BY-ND 4.0. The 25 bundled AHC039 files match the official dataset archive byte for byte. Its browser visualizer includes JSZip, pako and gif.js. [Dataset and attribution](https://huggingface.co/datasets/SakanaAI/ALE-Bench) · [License](CC-BY-ND-4.0.txt) · [AHC039](https://atcoder.jp/contests/ahc039/tasks/ahc039_a?lang=en) · [Visualizer notices](AHC039-visualizer.txt)
- The bundled AHC058 problem files and original prompt come from the pinned TTT-Discover revision. The problem files include AtCoder's *Apple Incremental Game* statements and tools. The prompt preserves the text of TTT-Discover's `AHC058_PROMPT`. [Upstream problem files](https://github.com/test-time-training/discover/tree/6c40e82dab9d5de7416ac873ad5cd3106084aaed/examples/ahc/lib/problems/ahc058) · [Upstream prompt](https://github.com/test-time-training/discover/blob/6c40e82dab9d5de7416ac873ad5cd3106084aaed/examples/ahc/prompt.py) · [AHC058](https://atcoder.jp/contests/ahc058/tasks/ahc058_a?lang=en) · [AtCoder terms](https://atcoder.jp/tos?lang=en)

### GPU MODE

The GPU tasks include GPU MODE's KernelBot evaluation library and reference-kernel resources, distributed through TTT-Discover. The versions in use at the reference revision carried the MIT license, copyright (c) 2025 GPU MODE. [Component license](GPU-MODE-MIT.txt) · [Historical KernelBot license](https://github.com/gpu-mode/kernelbot/blob/d2dc5ca62b4eeb19524f9d5fd6b310bcf8499b08/LICENSE) · [Historical reference-kernels license](https://github.com/gpu-mode/reference-kernels/blob/f36f558a69bb42bb14e87d39596c65d1d2b11036/LICENSE)
