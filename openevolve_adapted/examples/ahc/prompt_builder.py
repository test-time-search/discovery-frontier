from __future__ import annotations

from openevolve.prompt.builder_context import PromptBuilderContext

from .problem_assets import read_prompt
from .prompt import AHC039_PROMPT


def _build_ahc_prompt(ctx: PromptBuilderContext, problem_id: str) -> str:
    state = ctx.tt_state
    if state is None:
        raise ValueError(f"build_{problem_id}_prompt requires ctx.tt_state")

    if problem_id == "ahc039":
        target = 5000
        prompt = AHC039_PROMPT
    elif problem_id == "ahc058":
        target = 6_500_000
        prompt = read_prompt()
    else:
        raise ValueError(f"Unsupported AHC problem_id: {problem_id}")

    state_ctx = state.to_prompt(target, metric_name="performance", maximize=True)
    return f"""{prompt}

{state_ctx}

Rules:
- You must use cpp20 to solve the problem.
- Define all of your code in one final ```cpp ``` block.
- In your final response, you should only output the code of your program. Do not include any other text.

Try diverse approaches to solve the problem. The best solution will make efficient use of the entire 2 second time limit without exceeding it. Think outside the box.
"""


def build_ahc039_prompt(ctx: PromptBuilderContext) -> str:
    return _build_ahc_prompt(ctx, "ahc039")


def build_ahc058_prompt(ctx: PromptBuilderContext) -> str:
    return _build_ahc_prompt(ctx, "ahc058")
