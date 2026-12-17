# Adapted OpenEvolve runtime

Discovery Frontier uses this adaptation of OpenEvolve from ThetaEvolve for its problem environments, program database and parent selection. The public experiment launcher and Slime training integration live one directory above this package. [Project guide](../README.md) · [Runtime interfaces](../docs/tt_integration.md)

The task builders, initial programs and verifiers live in `examples/`. The shared DFT, LC-DFT and PUCT selection logic is under `openevolve/evolving_gym/parent_selection/`. [Extending a strategy](../docs/custom-strategy.md) · [Method profiles](../configs/methods)

This package includes its upstream Apache License 2.0. Additional task resources carry their own notices. [Component license](LICENSE) · [Source credits and task licenses](../licenses/README.md) · [Upstream OpenEvolve](https://github.com/codelion/openevolve)
