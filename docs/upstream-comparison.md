# Comparing against TTT-Discover

To compare prompts, task assets and search behavior with the [upstream revision](https://github.com/test-time-training/discover/tree/6c40e82dab9d5de7416ac873ad5cd3106084aaed),
run these commands from the Discovery Frontier root. Tests that read the upstream
checkout skip when `TT_DISCOVER_REFERENCE` is unset.

```bash
git clone https://github.com/test-time-training/discover.git ../ttt-discover-reference
git -C ../ttt-discover-reference checkout --detach 6c40e82dab9d5de7416ac873ad5cd3106084aaed
export TT_DISCOVER_REFERENCE="$(cd ../ttt-discover-reference && pwd)"
python -m pytest -q tests/test_tt_discover_alignment.py tests/test_tt_discover_prompt_assets.py \
  tests/test_tt_reproduction_tools.py tests/test_tt_prompting.py tests/test_ahc058_assets.py \
  tests/test_tt_sampler_dedup_alignment.py tests/test_qwen3_upstream_rollout_budgets.py \
  tests/test_tt_training_boundary.py tests/test_tt_two_phase_rollout.py
```

To refresh the saved prompts, keep `TT_DISCOVER_REFERENCE` set and run
`python -m tools.export_upstream_prompt_goldens`. Review the changes in
[tests/fixtures/prompt_golden/](../tests/fixtures/prompt_golden/).
