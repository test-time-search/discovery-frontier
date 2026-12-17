# Analyze parent selection and search outcomes

Run these tools from the repository root in the [project environment](../../hpc_bash/README.md#environment-setup).
They read saved Execution Evidence V2 locally. No training job is required.

| Question | Tool | Supported methods |
| --- | --- | --- |
| Which parents were selected and which children improved the score? | [Search tree](#v2-search-tree-browser-and-static-figures) | All, including both LC-PUCT variants |
| Are the recorded files complete and consistent? | [Verify](#verify-evidence) | All |
| Can the recorded decisions be reconstructed? | [Online audit](#online-audit) | DFT with or without hard lineage exclusion, LC-DFT, and baseline PUCT |
| Which parents would another policy select from the same archive? | [Replay](#replay-allocation-policies) | DFT family, including LC-DFT |
| How do scores or selection patterns compare across runs? | [Plots](#compare-runs) | Observed scores from recorded runs, mechanism plots from DFT-family audits |

## Build a tree from your smoke test

When the [Circle-26 job](../../README.md#run-a-smoke-test) finishes, run this
from the repository root in the same shell. If you opened a new shell, set
`PAYLOAD` to the path of the `execution_payload.json` file you submitted.

```bash
RUN_DIR=$(python -c '
import json, sys
print(json.load(sys.stdin)["paths"]["run_dir"])
' < "$PAYLOAD") &&
python -m tools.tt_canonical_selector.search_tree build \
  --run "Circle-26=$RUN_DIR" --out-dir "$RUN_DIR/search-tree" \
  --require-complete-run --no-plots
```

Open `$RUN_DIR/search-tree/index.html` in a browser. If you ran the job on
a cluster, copy just this HTML file to your computer. The page embeds the data.
At rollout 0, switch between **Selection input** and **Final rollout archive**
to see the parents and their offspring. Click a node to inspect its lineage.

## Verify evidence

For a smoke test, follow the [training checks](../../hpc_bash/README.md#training-checks).

For a full run, enable `TT_EVIDENCE_ENABLED: true` before launch. Set `RUN` to
the run directory and `OUT` to a separate output location. The examples use
a 50-step Erdős search. `rollout_id` is the zero-based step index and
`--total-rollouts` counts steps.

```bash
RUN=data/local-run-a
OUT=data/analysis/erdos
python -m tools.tt_canonical_selector.verify --input-dir "$RUN/records/execution_evidence_v2"
```

- **Whole run.** Copy the entire `records/execution_evidence_v2/` directory, including
  `run_registry.json`. The verifier checks the registry, completed attempts, table
  schemas, identities, counts and hashes. Re-evaluating a program is a [separate check](../../results/best_programs/qwen38_27b/README.md#verify-the-results).
- **One step.** In the registry, match the step's `rollouts[].chosen_attempt_id`
  to `attempts[].attempt_id`. Pass the directory named by that attempt's
  `leaf_path` under `execution_evidence_v2/` to the same command. This checks
  just that attempt, even if the run was later resumed.

## V2 search-tree browser and static figures

```bash
python -m tools.tt_canonical_selector.search_tree build \
  --run "A=$RUN" --out-dir "$OUT/tree"

python -m tools.tt_canonical_selector.search_tree plot \
  --input-dir "$OUT/tree" --out-dir "$OUT/snapshots" \
  --rollout 3 --rollout 12 --format svg --format pdf
```

Open `$OUT/tree/index.html` locally. The default build embeds the data, exports
JSONL tables and `rollout_summary.csv`, and renders SVG and PDF figures. The
`plot` command verifies the bundle and redraws selected steps without the original
evidence. Use new output directories for both commands.

| Build option | Effect |
| --- | --- |
| `--through-rollout N` | End the view at step N. By default, the browser follows the registry from step zero until the first gap. |
| `--require-complete-run` | Require a complete run for the view. |
| `--direction minimize` or `--direction maximize` | Specify the task objective when needed. |
| `--no-plots` | Skip static figures during the build. |
| `--split-data` | Load details on demand. Keep `index.html` and `tree-data/` together when hosting the page. |

**Reading the tree.** In the selection view, the incumbent comes from before
evaluation. Switch to the final archive to see that step's children. Dark rings
mark selected parents and purple stars mark the best admitted states, including
ties. Solid highlighted paths follow parent edges. Dashed arrows show when a
new best came from a different branch. Folding branches changes only the display.

**Reading scores.** Score curves use all correct children with finite raw scores,
including rejected proposals. The highlighted trajectory tracks admitted states
and keeps one representative on ties. Initial improvements require a known
pre-selection baseline. Missing observations remain distinct from valid zeros.
AHC headlines display the public-case mean multiplied by 150. Circle scores
precede feasibility repair. See [paper scoring conventions](../../docs/reproduction.md#comparing-scores)
and [structural metrics](search_tree_analysis.py).

## Online audit

Reconstruct observed decisions from complete runs. Match the direction and
thresholds to your task. To check the inputs without writing an audit, replace
`--out-dir "$OUT/online"` with `--validate-only`.

```bash
python -m tools.tt_canonical_selector.derive online \
  --run "A=$RUN" --total-rollouts 50 \
  --raw-score-direction minimize --raw-score-thresholds 0.38092,0.38091,0.38090 \
  --out-dir "$OUT/online"
```

Repeat `--run LABEL=PATH` to include more runs. Audit DFT-family runs and baseline
PUCT runs separately.

- **DFT family.** Inspect `online_rollout_summary.jsonl` and `online_run_summary.jsonl`
  for candidate and parent counts, selection agreement, ancestry and outcomes.
  Check eligibility separately for selection, observed outcomes, runtime events
  and the state ledger. Missing optional records can limit individual analyses.
- **Baseline PUCT.** The audit reconstructs prior, Q, visit count, bonus, rank
  and selected parents, including any ancestry exclusions. Both baseline
  variants can share an audit. Use the [inspector](#inspect-a-decision) for these
  audits. Use the tree for LC-PUCT.

### Interpret lineage coverage

LC-DFT uses DFT quality `q(s)`. LC-PUCT normalizes PUCT scores by
[rank](../../configs/methods/lc_puct_rank.yaml) or [min–max](../../configs/methods/lc_puct_minmax.yaml).
For a set of selected parents S, the coverage term is
`C(S) = Σᵥ max_{s∈S} q(s) φₛ(v)`, with `C(∅) = 0`. The lineage weights φ
cover the shared problem root and intermediate ancestors. The tree also displays
the initial state and candidate itself, which contribute no separate features.

The [allocator](../../openevolve_adapted/openevolve/evolving_gym/parent_selection/allocation.py)
starts each batch with the highest-quality parent. For every remaining slot,
it maximizes the gain

```text
(1 − λ) q(s) + λ [C(S ∪ {s}) − C(S)]
```

The schedule sets λ for the step. Trace fields `covered_best_before` and
`covered_best_after` track the maximum contribution per feature. For ranked
DFT, coverage projections are diagnostic only.

## Replay allocation policies

Replay holds each step's candidates, qualities and genealogy fixed. It can
measure changes in parent selection. Estimating how those choices affect
future children or final scores requires new searches.

Pack the original DFT-family evidence once. Runs packed together must share
a compatible selection contract. Supply both score options shown here to
include outcomes, or omit both for allocation alone.

```bash
python -m tools.tt_canonical_selector.replay pack \
  --run "A=$RUN" --total-rollouts 50 \
  --raw-score-direction minimize --raw-score-thresholds 0.38092,0.38091,0.38090 \
  --out-dir "$OUT/source"

python -m tools.tt_canonical_selector.derive replay \
  --source-dir "$OUT/source" \
  --max-lambda-policy 'linear={"type":"linear_progress","start":0.0,"end":1.0}' \
  --max-lambda-policy 'decreasing={"type":"reverse_centered_sigmoid_v1"}' \
  --out-dir "$OUT/replay"
```

Reuse the packed source with different policies and a fresh output directory.
Every replay includes the ranked `quality_only` baseline.

## Inspect a decision

Read the audit's `run_registry.json` for `run_id` and, for replay, the
`profile_id` of the evaluated policy. Use those IDs in place of `RUN_ID` and
`PROFILE_ID` below. Labels such as `A` are for display.

```bash
python -m tools.tt_canonical_selector.inspect \
  --input-dir "$OUT/online" --run-id RUN_ID --mode rollout --rollout-id 24
```

Use `--mode run` without a rollout ID for a summary. For a specific selection,
use `--mode exact` with `--rollout-id`, `--attempt-uuid`, `--selection-batch-id`
and `--evaluated-profile-id`. Add `--selector-slot` to narrow the result.
For replay, use `--input-dir "$OUT/replay"` and add `--source-dir "$OUT/source"`
to include the original candidates, events and parent outcomes.

## Compare runs

Plot measured scores for two compatible runs. Replace the second path with
another run on the same task. The chart shows each step's best score and the
best so far. Only observed searches supply outcomes.

```bash
python -m tools.tt_canonical_selector.plot outcomes \
  --run "A=$RUN" --run B=data/local-run-b \
  --raw-score-direction minimize --total-rollouts 50 \
  --reference-line 'reference=0.38090' --tail-inset-start 35 \
  --out-dir "$OUT/outcomes"
```

Use `--artifact-run "A=$OUT/source::RUN_ID"` in place of a raw run to read
observations from a packed source. For DFT-family selection and lineage plots,
use the corresponding audit.

```bash
python -m tools.tt_canonical_selector.plot online-run \
  --audit-dir "$OUT/online" --run-id RUN_ID --out-dir "$OUT/online-figures"

python -m tools.tt_canonical_selector.plot replay-run \
  --source-dir "$OUT/source" --audit-dir "$OUT/replay" \
  --run-id RUN_ID --profile-id PROFILE_ID --out-dir "$OUT/replay-figures"
```

For comparisons, supply `--out-dir` and repeat the relevant series option for
at least two distinct runs. Each run receives equal weight within a compatible group.

| Plot subcommand | Series syntax |
| --- | --- |
| `online-compare` | `--series LABEL=ONLINE_AUDIT_DIR::RUN_ID` |
| `replay-compare` | `--series LABEL=SOURCE_DIR::REPLAY_AUDIT_DIR::RUN_ID::PROFILE_ID` |

Repeat `--figure FIGURE_ID` to select plots. Use `--config` with inline JSON or
a JSON file for formats, palette, smoothing and layout. `plot_manifest.json`
lists rendered files and explains any unavailable figures.

## Storage and verification

- Packing and audit commands use temporary SQLite storage near the output.
  If space is limited, pass `--scratch-dir` on persistent storage outside all
  input and output directories. Omit it for `--validate-only`.
- Move complete directories with their manifests. Keep the exact source used by
  a replay audit so inspection and plotting can verify their association.
- Run `python -m tools.tt_canonical_selector.verify --input-dir "$OUT/replay"`
  after transfer. Replace the path with a source, online audit or plot directory
  to check that artifact. Only completed outputs pass verification.
