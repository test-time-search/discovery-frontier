# Test-time search integration

Discovery Frontier adapts TTT-Discover’s search workflow to Slime/Megatron.
See the [configuration catalog](../configs/README.md) for settings and the
[HPC guide](../hpc_bash/README.md) for setup and launch commands.

## Responsibilities

| Component | Responsibility |
| --- | --- |
| [Resolved launcher](../tools/tt_launch/core.py) | Bind experiment, model, method, and task configuration into a payload with recorded arguments and hashes. |
| [Rollout data source](../slime/rollout/data_source.py) | Request prompts from the evolving gym, carry parent context through samples, and save associated search state. |
| [Task gym](../openevolve_adapted/openevolve/evolving_gym/single_task_gym.py) | Render prompts, adapt generated actions to task entrypoints, normalize evaluator results, and update search state. |
| [State sampler](../openevolve_adapted/openevolve/evolving_gym/tt_sampler.py) | Select parents, retain states and save selection history. |
| [Program database](../openevolve_adapted/openevolve/database.py) | Store programs, artifacts and evaluations by state and retrieve the selected parent's program. |
| Slime/Megatron | Handle generation requests, model updates and model checkpoints. |

## Prompt and parent contracts

The task YAML selects a prompt builder through `prompt.builder_ref`. The builder
receives the sampled [TTState](../openevolve_adapted/openevolve/evolving_gym/tt_state.py)
as `ctx.tt_state`, with code, construction, value and raw score when available.
Prompts follow the task's optimization direction. Each child and its evaluation
must retain the corresponding parent context.

Task wrappers adapt generated programs to task entry points and collect verifier
artifacts. AC uses [reference functions](../openevolve_adapted/examples/ac_inequalities/reference.py).
Circle and Erdős record the returned constructions. The
[denoising builder](../openevolve_adapted/examples/denoising/prompt_builder.py)
includes evaluation helpers from a [local snapshot](../openevolve_adapted/examples/denoising/reference/README.md).

Some tasks keep fenced code in the prompt and the executable body in the ledger.
Initial states can be unevaluated synthetic roots.

## Scores and retention

`raw_score` is the task objective, `reward` drives training and the sampler uses
`value` for search. Preserve missing rewards and raw scores. Store `combined_score`,
post-run scores and repaired constructions separately.

- Successful children require explicit `correctness` and finite reward and raw score.
- Hard failures set `correctness=0.0`, `reward=0.0` and `raw_score=None`.
- An AHC program that runs but fails correctness checks can retain a finite reward
  and `ahc_executed_raw_score`. Its `raw_score` stays null and it cannot become a parent.

The ledger can include failed and filtered children. Only retained states enter
the parent buffer, each linked to its program.

## Candidate execution

AC, Circle, Erdős and denoising require the [`slurm_bwrap` CPU backend](cpu_execution_backend.md).
The task YAML sets the execution policy and candidate limits. The
[backend factory](../openevolve_adapted/openevolve/modular_utils/execution_backend.py)
rejects missing or unsupported backends. AHC and GPU tasks use dedicated evaluators.

## Evidence and recovery

Set `TT_EVIDENCE_ENABLED: true` to record selections, outcomes, state relationships and completion metadata in [Execution Evidence V2](../openevolve_adapted/openevolve/evolving_gym/tt_execution_evidence.py). Offline analyses use these records. Replay can also read a verified portable source.

To [resume a run](../hpc_bash/README.md#checkpoint-resume), enable evidence and set a positive `SAVE_INTERVAL` before launch. Checkpoints include the program database, sampler history, sample counters and evidence prefix. Training runs also save model and optimizer state. Frozen runs reload the base model and restore search state.

## Validation

Use the [Evidence V2 verifier](../tools/tt_canonical_selector/README.md#verify-evidence) to check a completed run or a single attempt.
The [alignment tests](../tests/test_tt_discover_alignment.py) and
[prompt and wrapper tests](../tests/test_tt_discover_prompt_assets.py) check repository contracts.
