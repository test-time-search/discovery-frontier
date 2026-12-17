from __future__ import annotations

from openevolve.prompt.builder_context import PromptBuilderContext

from openevolve_adapted.examples.denoising.prompt import SYSTEM_PROMPT
from openevolve_adapted.examples.denoising.upstream_source import (
    EVALUATE_MSE_FUNC,
    EVALUATE_POISSON_FUNC,
)


def _strip_python_fences(code: str) -> str:
    clean_code = code.strip()
    if clean_code.startswith("```python"):
        clean_code = clean_code[len("```python"):].strip()
    if clean_code.startswith("```"):
        clean_code = clean_code[3:].strip()
    if clean_code.endswith("```"):
        clean_code = clean_code[:-3].strip()
    return clean_code


def build_denoising_prompt(ctx: PromptBuilderContext) -> str:
    """TTT-discover-compatible denoising prompt builder."""
    state = ctx.tt_state
    if state is None:
        raise ValueError("build_denoising_prompt requires ctx.tt_state")

    prompt = SYSTEM_PROMPT
    prompt = prompt.replace("<<<EVALUATE_MSE_FUNC>>>", EVALUATE_MSE_FUNC)
    prompt = prompt.replace("<<<EVALUATE_POISSON_FUNC>>>", EVALUATE_POISSON_FUNC)

    metadata = state.metadata or {}
    mse = metadata.get("mse", ctx.core_parameters.get("mse"))
    poisson = metadata.get("poisson", ctx.core_parameters.get("poisson"))
    value_ctx = ""
    if mse is not None or poisson is not None:
        metrics = []
        if mse is not None:
            metrics.append(f"MSE: {float(mse):.6f}")
        if poisson is not None:
            metrics.append(f"Poisson: {float(poisson):.6f}")
        value_ctx = f"\nCurrent metrics (lower is better): {', '.join(metrics)}"

    if state.code and state.code.strip():
        clean_code = _strip_python_fences(state.code)
        code_section = f"""
Here is the current implementation:
```python
{clean_code}
```

You are iteratively improving the denoising algorithm.{value_ctx}

Reason about how you could improve this approach.
"""
    else:
        code_section = f"""
{value_ctx}

Write code to implement a denoising algorithm.
"""

    return f"""{prompt}
{code_section}
Write your improved `magic_denoise` function."""
