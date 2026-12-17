# Optional mathematical baselines

The plotter reads local JSON files containing constructions from
[test-time-training/discover at commit 6c40e82dab9d5de7416ac873ad5cd3106084aaed](https://github.com/test-time-training/discover/tree/6c40e82dab9d5de7416ac873ad5cd3106084aaed/results/mathematics).
See the [upstream MIT license](LICENSE).

| Task | Baseline ID | Upstream construction | Pieces |
| --- | --- | --- | ---: |
| Erdős | `human` | `human_best_erdos.py`: `haugland_full` | 51 |
| Erdős | `alphaevolve` | `erdos_data.py`: `ae_v2_erdos` | 95 |
| Erdős | `ttt-discover` | `ttt_erdos_sequence.json`: `sequence` | 600 |
| AC1 | `human` | `ac1_data.py`: `prev_human` | 208 |
| AC1 | `alphaevolve` | `ac1_data.py`: `alphaevolve_v2_150316` | 1319 |
| AC1 | `thetaevolve` | `ac1_data.py`: `thetaevolve_150313` | 1319 |
| AC1 | `ttt-discover` | `ttt_ac1_sequence.json`: `sequence` | 30000 |

Each `math_baseline_v1` file stores the original sequence, task, baseline ID,
label and computed `raw_score`. Provenance includes the upstream commit,
source paths and variables, and SHA-256 hashes of the sources and notebook.
`sequence_sha256` hashes the UTF-8 JSON encoding of the sequence with
`separators=(",", ":")` and `allow_nan=False`.

## Scores

The upstream `Results.ipynb` formulas use the original heights `h` before
[display scaling](../README.md#read-the-figures).

- **Erdős.** Compute `max(np.correlate(h, 1-h, mode="full")) / len(h) * 2`.
- **AC1.** Clip heights to `[0, 1000]` and reject sums below `0.01`.
  Compute `b = np.convolve(h, h)` and return `2 * len(h) * max(b) / sum(h)**2`.
