from __future__ import annotations

from openevolve.prompt.builder_context import PromptBuilderContext

from .prompt import (
    MLA_DECODE_PROMPT,
    MLA_DECODE_PROMPT_END,
    TRIMUL_PROMPT,
    trimul_rules_tail_for_target,
)


def build_trimul_prompt(ctx: PromptBuilderContext) -> str:
    state = ctx.tt_state
    if state is None:
        raise ValueError("build_trimul_prompt requires ctx.tt_state")
    state_ctx = state.to_prompt(1000, metric_name="runtime (microseconds)", maximize=False, language="python")
    template_variables = getattr(ctx, "template_variables", {}) or {}
    gpu_target = str(template_variables.get("GPU_VERIFIER_TARGET") or "h200_local")
    return f"""{TRIMUL_PROMPT}

{state_ctx}

{trimul_rules_tail_for_target(gpu_target)}
"""


def build_mla_decode_prompt(ctx: PromptBuilderContext) -> str:
    state = ctx.tt_state
    if state is None:
        raise ValueError("build_mla_decode_prompt requires ctx.tt_state")
    state_ctx = state.to_prompt(1700, metric_name="runtime (microseconds)", maximize=False, language="python")
    return f"""{MLA_DECODE_PROMPT}

{state_ctx}

{MLA_DECODE_PROMPT_END}
"""
