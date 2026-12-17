from __future__ import annotations

import ast
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OPENEVOLVE_ROOT = ROOT / "openevolve_adapted"
for path in (ROOT, OPENEVOLVE_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from openevolve.prompt.builder_context import PromptBuilderContext
from tools.upstream_checkout import load_upstream_module, upstream_root


def _require_state(ctx: PromptBuilderContext, name: str):
    state = ctx.tt_state
    if state is None:
        raise ValueError(f"{name} requires ctx.tt_state")
    return state


def _upstream_ahc_prompt():
    return load_upstream_module("tt_discover_reference_ahc_prompt", "examples/ahc/prompt.py")


def _upstream_denoising_prompt():
    return load_upstream_module(
        "tt_discover_reference_denoising_prompt", "examples/denoising/prompt.py"
    )


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").replace("\r\n", "\n").lstrip("\ufeff")


def _extract_function_source(path: Path, function_name: str) -> str:
    lines = _read_text(path).splitlines()
    start = None
    for idx, line in enumerate(lines):
        if line.startswith(f"def {function_name}("):
            start = idx
            break
    if start is None:
        raise ValueError(f"Missing function {function_name} in {path}")

    end = len(lines)
    for idx in range(start + 1, len(lines)):
        if lines[idx].startswith("def ") or lines[idx].startswith("class "):
            end = idx
            break
    return "\n".join(lines[start:end]).strip()


def _normalize(src: str) -> str:
    return ast.unparse(ast.parse(src)).strip()


_FROZEN_CIRCLE_VALIDATE_PACKING = """def validate_packing(centers, radii):
    \"""
    Validate that circles don't overlap and are inside the unit square

    Args:
        centers: np.array of shape (n, 2) with (x, y) coordinates
        radii: np.array of shape (n) with radius of each circle

    Returns:
        True if valid, False otherwise
    \"""
    n = centers.shape[0]

    # Check for NaN values
    if np.isnan(centers).any():
        print("NaN values detected in circle centers")
        return False

    if np.isnan(radii).any():
        print("NaN values detected in circle radii")
        return False

    # Check if radii are nonnegative and not nan
    for i in range(n):
        if radii[i] < 0:
            print(f"Circle {i} has negative radius {radii[i]}")
            return False
        elif np.isnan(radii[i]):
            print(f"Circle {i} has nan radius")
            return False

    # Check if circles are inside the unit square
    for i in range(n):
        x, y = centers[i]
        r = radii[i]
        if x - r < -1e-12 or x + r > 1 + 1e-12 or y - r < -1e-12 or y + r > 1 + 1e-12:
            print(f"Circle {i} at ({x}, {y}) with radius {r} is outside the unit square")
            return False

    # Check for overlaps
    for i in range(n):
        for j in range(i + 1, n):
            dist = np.sqrt(np.sum((centers[i] - centers[j]) ** 2))
            if dist < radii[i] + radii[j] - 1e-12:  # Allow for tiny numerical errors
                print(f"Circles {i} and {j} overlap: dist={dist}, r1+r2={radii[i]+radii[j]}")
                return False

    return True
"""


def extract_upstream_circle_validate_packing_source() -> str:
    return _extract_function_source(upstream_root() / "examples" / "circle_packing" / "env.py", "validate_packing")


def render_ac1_reference(ctx: PromptBuilderContext) -> str:
    from openevolve_adapted.examples.ac_inequalities import reference

    state = _require_state(ctx, "render_ac1_reference")
    target = float(ctx.core_parameters.get("target_value", 1.5030))
    budget_s = int(ctx.template_variables.get("MAX_RUNTIME", 1000))
    state_ctx = state.to_prompt(target, metric_name="upper bound", maximize=False, language=ctx.language)
    if state.construction:
        state_ctx += f"\nLength of the construction: {len(state.construction)}"

    return f"""Act as an expert software developer and inequality specialist specializing in creating step functions with certain properties.

Your task is to generate the sequence of non-negative heights of a step function, that minimizes the following evaluation function:

{reference.AC1_EVAL_FUNCTION}

{reference.AC1_LITERATURE}

Your task is to write a search function that searches for the best sequence of coefficients. Your function will have {budget_s} seconds to run, and after that it has to have returned the best sequence it found. If after {budget_s} seconds it has not returned anything, it will be terminated with negative infinity points. All numbers in your sequence have to be positive or zero. Larger sequences with {budget_s}s of items often have better attack surface, but too large sequences with 100s of thousands of items may be too slow to search.

You may code up any search method you want, and you are allowed to call the evaluate_sequence() function as many times as you want. You have access to it, you don't need to code up the evaluate_sequence() function.

{state_ctx}

You may want to start your search from one of the constructions we have found so far, which you can access through the 'height_sequence_1' global variable. 
However, you are encouraged to explore solutions that use other starting points to prevent getting stuck in a local minimum.

Reason about how you could further improve this construction.
Ideally, try to do something different than the above algorithm. Could be using different algorithmic ideas, adjusting your heuristics, adjusting / sweeping your hyperparemeters, etc. 
Unless you make a meaningful improvement, you will not be rewarded.

Rules:
- You must define the `propose_candidate` function as this is what will be invoked.
- You can use scientific libraries like scipy, numpy, cvxpy[CBC,CVXOPT,GLOP,GLPK,GUROBI,MOSEK,PDLP,SCIP,XPRESS,ECOS], math.
- You can use up to 2 CPUs.
- Make all helper functions top level and have no closures from function nesting. Don't use any lambda functions.
- No filesystem or network IO.
- Do not import evaluate_sequence yourself. Assume it will already be imported and can be directly invoked.
- **Print statements**: Use `print()` to log progress, intermediate bounds, timing info, etc. Your output will be shown back to you.
- Include a short docstring at the top summarizing your algorithm.

Make sure to think and return the final program between ```python and ```."""


def render_ac2_reference(ctx: PromptBuilderContext) -> str:
    from openevolve_adapted.examples.ac_inequalities import reference

    state = _require_state(ctx, "render_ac2_reference")
    target = float(ctx.core_parameters.get("target_value", 0.97))
    budget_s = int(ctx.template_variables.get("MAX_RUNTIME", 1000))
    state_ctx = state.to_prompt(target, metric_name="lower bound", maximize=True, language=ctx.language)
    if state.construction:
        state_ctx += f"\nLength of the construction: {len(state.construction)}"

    return f"""'Act as an expert software developer and inequality specialist specializing in creating step functions with certain properties.

Your task is to generate the sequence of non-negative heights of a step functions, that maximizes the following evaluation function:

```python
{reference.AC2_VERIFIER_PROGRAM}
```

{reference.AC2_LITERATURE}
Your task is to write a search function, construct_function(), that searches for the best sequence of coefficients. Your function will have {budget_s} seconds to run, and after that it has to have returned the best sequence it found. If after {budget_s} seconds it has not returned anything, it will be terminated with negative infinity points. All numbers in your sequence have to be positive or zero. Larger sequences with {budget_s}s of items often have better attack surface, but too large sequences with 100s of thousands of items may be too slow to search.

You may code up any search method you want, and you are allowed to call the evaluate_sequence() function as many times as you want. You have access to it, you don't need to code up the evaluate_sequence() function.

{state_ctx}

You may want to start your search from one of the constructions we have found so far, which you can access through the 'height_sequence_1' global variable. 
However, you are encouraged to explore solutions that use other starting points to prevent getting stuck in a local minimum.

Reason about how you could further improve this construction.
Ideally, try to do something different than the above algorithm. Could be using different algorithmic ideas, adjusting your heuristics, adjusting / sweeping your hyperparemeters, etc. 
Unless you make a meaningful improvement, you will not be rewarded, if you are stuck you should think about how to get unstuck.

Rules:
- You must define the `construct_function` function as this is what will be invoked.
- You can use scientific libraries like scipy, numpy, cvxpy[CBC,CVXOPT,GLOP,GLPK,GUROBI,MOSEK,PDLP,SCIP,XPRESS,ECOS], math.
- You can use up to 2 CPUs.
- Make all helper functions top level and have no closures from function nesting. Don't use any lambda functions.
- No filesystem or network IO.
- Do not import evaluate_sequence yourself. Assume it will already be imported and can be directly invoked. Do not import height_sequence_1 yourself; it will already be available.
- **Print statements**: Use `print()` to log progress, intermediate bounds, timing info, etc. Your output will be shown back to you.
- Include a short docstring at the top summarizing your algorithm.

Make sure to think and return the final program between ```python and ```."""


def render_circle_packing_reference(ctx: PromptBuilderContext) -> str:
    state = _require_state(ctx, "render_circle_packing_reference")
    n_circles = int(ctx.core_parameters.get("n_circles", 26))
    target = float(ctx.core_parameters.get("target_value", 2.636 if n_circles == 26 else 2.940))
    state_ctx = state.to_prompt(target, metric_name="sum of radii", maximize=True)

    return f"""You are an expert mathematician specializing in circle packing problems and computational geometry.

Your task is to pack {n_circles} circles in a unit square [0,1]×[0,1] to maximize the sum of radii.

We will run the below validation function (read-only, do not modify this):
```python
{_FROZEN_CIRCLE_VALIDATE_PACKING}
```

{state_ctx}

Reason about how you could further improve this packing. Consider:
- Are circles placed optimally near boundaries and corners?
- Could a different arrangement (hexagonal, nested, hybrid) yield better results?
- Are there gaps that could be filled with repositioned or resized circles?
- Could optimization parameters or methods be improved?

Rules:
- You must define the run_packing function: def run_packing() -> tuple[np.ndarray, np.ndarray, float]
- Returns (centers, radii, sum_radii) where centers has shape ({n_circles}, 2) and radii has shape ({n_circles},).
- You can use scientific libraries like scipy, numpy, cvxpy, math.
- Centers must lie within [0,1]^2 and radii must be nonnegative.
- The pair (centers, radii) must satisfy non-overlap and boundary constraints.
- Make all helper functions top level and have no closures from function nesting. Don't use any lambda functions.
- No filesystem or network IO.
- You need to get really creative and think from first principles.

Make sure to /think step by step, first give your strategy between <strategy> and </strategy> tags, then finally return the final program between ```python and ```.
"""


def render_erdos_reference(ctx: PromptBuilderContext) -> str:
    state = _require_state(ctx, "render_erdos_reference")
    target = float(ctx.core_parameters.get("target_value", 0.3808))
    state_ctx = state.to_prompt(target, metric_name="C5 bound", maximize=False)

    construction_section = ""
    if state.construction is not None and len(state.construction) > 0:
        construction_section = f"""
You may want to start your search from the current construction, which you can access through the `initial_h_values` global variable (n={len(state.construction)} samples).
You are encouraged to explore solutions that use other starting points to prevent getting stuck in a local optimum.
"""

    if state.code and state.code.strip():
        code_section = """Reason about how you could further improve this construction.
Ideally, try to do something different than the above algorithm. Could be using different algorithmic ideas, adjusting your heuristics, adjusting / sweeping your hyperparemeters, etc. 
Unless you make a meaningful improvement, you will not be rewarded."""
    else:
        code_section = "Write code to optimize this construction."

    return f"""You are an expert in harmonic analysis, numerical optimization, and mathematical discovery.
Your task is to find an improved upper bound for the Erdos minimum overlap problem constant C5.

## Problem

Find a step function h: [0, 2] -> [0, 1] that **minimizes** the overlap integral:

$$C_5 = \\max_k \\int h(x)(1 - h(x+k)) dx$$

**Constraints**:
1. h(x) in [0, 1] for all x
2. integral h(x) dx = 1

**Discretization**: Represent h as n_points samples over [0, 2].
With dx = 2.0 / n_points:
- 0 <= h[i] <= 1 for all i
- sum(h) * dx = 1 (equivalently: sum(h) == n_points / 2 exactly)

The evaluation computes: C5 = max(np.correlate(h, 1-h, mode="full") * dx)

Smaller sequences with less than 1k samples are preferred - they are faster to optimize and evaluate.

**Lower C5 values are better** - they provide tighter upper bounds on the Erdos constant.

## Budget & Resources
- **Time budget**: 1000s for your code to run
- **CPUs**: 2 available

## Rules
- Define `run(seed=42, budget_s=1000, **kwargs)` that returns `(h_values, c5_bound, n_points)`
- Use scipy, numpy, cvxpy[CBC,CVXOPT,GLOP,GLPK,GUROBI,MOSEK,PDLP,SCIP,XPRESS,ECOS], math
- Make all helper functions top level, no closures or lambdas
- No filesystem or network IO
- `evaluate_erdos_solution()` and `initial_h_values` (an initial construction, if available) are pre-imported
- Your function must complete within budget_s seconds and return the best solution found

**Lower is better**. Current record: C5 <= 0.38092. Our goal is to find a construction that shows C5 <= 0.38080.

{state_ctx}
{construction_section}
{code_section}
"""


def render_ahc039_reference(ctx: PromptBuilderContext) -> str:
    state = _require_state(ctx, "render_ahc039_reference")
    prompt_mod = _upstream_ahc_prompt()
    state_ctx = state.to_prompt(5000, metric_name="performance", maximize=True)
    return f"""{prompt_mod.AHC039_PROMPT}

{state_ctx}

Rules:
- You must use cpp20 to solve the problem.
- Define all of your code in one final ```cpp ``` block.
- In your final response, you should only output the code of your program. Do not include any other text.

Try diverse approaches to solve the problem. The best solution will make efficient use of the entire 2 second time limit without exceeding it. Think outside the box.
"""


def render_ahc058_reference(ctx: PromptBuilderContext) -> str:
    state = _require_state(ctx, "render_ahc058_reference")
    prompt_mod = _upstream_ahc_prompt()
    state_ctx = state.to_prompt(6_500_000, metric_name="performance", maximize=True)
    return f"""{prompt_mod.AHC058_PROMPT}

{state_ctx}

Rules:
- You must use cpp20 to solve the problem.
- Define all of your code in one final ```cpp ``` block.
- In your final response, you should only output the code of your program. Do not include any other text.

Try diverse approaches to solve the problem. The best solution will make efficient use of the entire 2 second time limit without exceeding it. Think outside the box.
"""


def render_trimul_reference(ctx: PromptBuilderContext) -> str:
    from openevolve_adapted.examples.gpu_mode import prompt as prompt_mod

    state = _require_state(ctx, "render_trimul_reference")
    state_ctx = state.to_prompt(1000, metric_name="runtime (microseconds)", maximize=False, language="python")
    template_variables = getattr(ctx, "template_variables", {}) or {}
    gpu_target = str(template_variables.get("GPU_VERIFIER_TARGET") or "h200_local")
    return f"""{prompt_mod.TRIMUL_PROMPT}

{state_ctx}

{prompt_mod.trimul_rules_tail_for_target(gpu_target)}
"""


def render_pancreas_reference(ctx: PromptBuilderContext) -> str:
    """Reproduce upstream TTT-discover/examples/denoising/env.py::DenoisingEnv.get_question()
    given a ctx.tt_state that carries the same (code, value, raw_score/mse/poisson-proxy)
    information. Used to emit the pancreas asset-path golden without importing heavy
    OpenProblems/scprep dependencies.

    Upstream path assembled from:
    - TTT-discover/examples/denoising/prompt.py::SYSTEM_PROMPT (loaded as a data module)
    - TTT-discover/examples/denoising/utils.py::evaluate_mse/evaluate_poisson sources
      (AST-extracted; utils.py has heavy top-level imports we intentionally skip)
    - The value_ctx / code_section scaffolding from DenoisingEnv.get_question itself
    """
    state = _require_state(ctx, "render_pancreas_reference")
    prompt_mod = _upstream_denoising_prompt()
    upstream_utils = upstream_root() / "examples" / "denoising" / "utils.py"
    mse_src = _extract_function_source(upstream_utils, "evaluate_mse")
    poisson_src = _extract_function_source(upstream_utils, "evaluate_poisson")

    rendered = (
        prompt_mod.SYSTEM_PROMPT
        .replace("<<<EVALUATE_MSE_FUNC>>>", mse_src)
        .replace("<<<EVALUATE_POISSON_FUNC>>>", poisson_src)
    )

    # Match upstream env.py::get_question() state-context assembly.
    mse_val = getattr(state, "mse", None)
    if mse_val is None:
        mse_val = ctx.core_parameters.get("mse")
    poisson_val = getattr(state, "poisson", None)
    if poisson_val is None:
        poisson_val = ctx.core_parameters.get("poisson")

    metrics: list[str] = []
    if mse_val is not None:
        metrics.append(f"MSE: {float(mse_val):.6f}")
    if poisson_val is not None:
        metrics.append(f"Poisson: {float(poisson_val):.6f}")
    value_ctx = (
        f"\nCurrent metrics (lower is better): {', '.join(metrics)}"
        if metrics
        else ""
    )

    raw_code = state.code or ""
    has_code = bool(raw_code.strip())
    if has_code:
        clean_code = raw_code.strip()
        if clean_code.startswith("```python"):
            clean_code = clean_code[len("```python"):].strip()
        if clean_code.startswith("```"):
            clean_code = clean_code[3:].strip()
        if clean_code.endswith("```"):
            clean_code = clean_code[:-3].strip()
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

    return f"""{rendered}
{code_section}
Write your improved `magic_denoise` function."""


def render_mla_decode_reference(ctx: PromptBuilderContext) -> str:
    from openevolve_adapted.examples.gpu_mode import prompt as prompt_mod

    state = _require_state(ctx, "render_mla_decode_reference")
    state_ctx = state.to_prompt(1700, metric_name="runtime (microseconds)", maximize=False, language="python")
    return f"""{prompt_mod.MLA_DECODE_PROMPT}

{state_ctx}

{prompt_mod.MLA_DECODE_PROMPT_END}
"""


REFERENCE_RENDERERS = {
    "ac1": render_ac1_reference,
    "ac2": render_ac2_reference,
    "circle_packing_n26": render_circle_packing_reference,
    "circle_packing_n32": render_circle_packing_reference,
    "erdos": render_erdos_reference,
    "ahc039": render_ahc039_reference,
    "ahc058": render_ahc058_reference,
    "trimul": render_trimul_reference,
    "mla_decode_nvidia": render_mla_decode_reference,
    "pancreas": render_pancreas_reference,
}


def render_reference_prompt(profile: str, ctx: PromptBuilderContext) -> str:
    try:
        renderer = REFERENCE_RENDERERS[profile]
    except KeyError as exc:
        raise ValueError(f"Unsupported reference profile: {profile}") from exc
    return renderer(ctx)
