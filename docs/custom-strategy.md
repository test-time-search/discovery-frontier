# Implement a batch allocation strategy

Start with [LC-DFT](../configs/methods/lc_dft.yaml). It scores parents with DFT and uses a decreasing weight for lineage coverage when filling the batch.

| Goal | What to change |
| --- | --- |
| Tune a parameter | Copy a profile inside the repository and keep its registered `method_id`. For example, change `allocation.lambda_policy.value` from 0.5 to 0.3 in a copy of [fixed-weight LC-DFT](../configs/methods/lc_dft_fixed.yaml). |
| Add a schedule | Define a new policy type in [lambda_policy.py](../openevolve_adapted/openevolve/evolving_gym/parent_selection/lambda_policy.py). Implement parsing, serialization and the per-step weight in `parse_lambda_policy`, `LambdaPolicySpec` and `resolve_lambda`. |
| Implement a new scoring or allocation rule | Start at [ranking.py](../openevolve_adapted/openevolve/evolving_gym/parent_selection/ranking.py). Implement the [quality estimator](../openevolve_adapted/openevolve/evolving_gym/parent_selection/quality/) or [allocator](../openevolve_adapted/openevolve/evolving_gym/parent_selection/allocation.py) and update the [evidence writer](../openevolve_adapted/openevolve/evolving_gym/tt_execution_evidence.py) and [reader](../tools/tt_canonical_selector/evidence.py) to record and reconstruct the decision. |

For a new method, assign a distinct `method_id`. Register the quality, allocation, schedule and candidate pool in [`_METHOD_REGISTRY`](../tools/tt_launch/method_profiles.py). Validate new schedule parameters in `_lambda_policy` and the [training argument parser](../slime/utils/arguments.py).

## Check the selection

1. Test ties and the first and last steps. Check the selected parents and their order.
2. Pass your YAML to `--method` in the [launch workflow](../hpc_bash/README.md#configuration). Keep the task, model and budget fixed for [comparisons](reproduction.md).
3. [Verify the evidence](../tools/tt_canonical_selector/README.md#verify-evidence). Check the policy and effective weight in `selection_batches.jsonl.gz` and the chosen parents in `parent_selections.jsonl.gz`. See the [runtime tests](../tests/test_tt_execution_evidence_v2_runtime.py) for writer and verifier examples.
