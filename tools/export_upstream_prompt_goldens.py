from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPENEVOLVE_ROOT = ROOT / "openevolve_adapted"
for path in (ROOT, OPENEVOLVE_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from openevolve.evolving_gym.tt_state import TTState
from openevolve.prompt.builder_context import PromptBuilderContext

from tools.upstream_checkout import upstream_root
from tools.upstream_prompt_reference import render_reference_prompt

FIXTURE_DIR = ROOT / "tests" / "fixtures" / "prompt_golden"


def _ctx(
    profile: str,
    state: TTState,
    *,
    core_parameters: dict,
    template_variables: dict,
    language: str = "python",
) -> PromptBuilderContext:
    return PromptBuilderContext(
        task=profile,
        problem_type=profile,
        core_parameters=core_parameters,
        language=language,
        tt_state=state,
        tt_target_metric=core_parameters.get("target_value"),
        tt_optimize_mode=template_variables.get("OPTIMIZE_MODE", "maximize"),
        current_program=state.code,
        program_metrics={"combined_score": state.value},
        template_variables=template_variables,
    )


def _state_ac1() -> TTState:
    return TTState(
        program_id="program-ac1",
        timestep=7,
        value=-1.507321,
        raw_score=1.507321,
        code=(
            "```python\n"
            "def propose_candidate(seed=42, budget_s=1000, **kwargs):\n"
            "    return list(height_sequence_1)\n"
            "```"
        ),
        construction=[0.5, 0.7, 0.2, 0.1],
        parent_values=[-1.512844, -1.515992],
        observation="iter=34 improved incumbent to 1.507321",
    )


def _state_ac2() -> TTState:
    return TTState(
        program_id="program-ac2",
        timestep=9,
        value=0.948221,
        raw_score=0.948221,
        code=(
            "```python\n"
            "def construct_function():\n"
            "    return height_sequence_1, 0.948221\n"
            "```"
        ),
        construction=[0.4, 0.6, 0.8, 0.2],
        parent_values=[0.944100, 0.938850],
        observation="accepted improved R(f) candidate",
    )


def _state_circle() -> TTState:
    return TTState(
        program_id="program-circle",
        timestep=12,
        value=2.611,
        raw_score=2.611,
        code="```python\ndef run_packing():\n    return None\n```",
        construction={"centers": [[0.1, 0.1]], "radii": [0.2]},
        parent_values=[2.604, 2.598],
        observation="best local arrangement used corner-tight circles",
    )


def _state_erdos() -> TTState:
    return TTState(
        program_id="program-erdos",
        timestep=11,
        value=-0.381120,
        raw_score=0.381120,
        code="def run(seed=42, budget_s=1000, **kwargs):\n    return initial_h_values, 0.38112, len(initial_h_values)\n",
        construction=[0.5, 0.4, 0.7, 0.3],
        parent_values=[-0.382050, -0.383100],
        observation="candidate satisfied integral constraint exactly",
    )


def _state_pancreas() -> TTState:
    # Mirror the upstream DenoisingEnv.create_initial_state baseline: MAGIC_FUNC-style
    # code, raw_score=MSE on pancreas benchmark. value=-raw_score (env is minimize).
    return TTState(
        program_id="program-pancreas",
        timestep=4,
        value=-0.231600,
        raw_score=0.231600,
        code=(
            "```python\n"
            "def magic_denoise(X, **kwargs):\n"
            "    import numpy as np\n"
            "    return np.sqrt(X)\n"
            "```"
        ),
        construction=None,
        parent_values=[-0.234100, -0.238000],
        observation="current pancreas baseline: MSE=0.231600, Poisson=0.037000",
    )


def _state_code_only(profile: str, *, value: float, observation: str) -> TTState:
    return TTState(
        program_id=f"program-{profile}",
        timestep=5,
        value=value,
        raw_score=value,
        code="def custom_kernel(data):\n    return data\n" if "trimul" in profile or "mla" in profile else "int main() { return 0; }\n",
        construction=None,
        parent_values=[value * 0.98, value * 0.96],
        observation=observation,
    )


def _emit(name: str, prompt: str, state: TTState, source_lines: list[str], selected: set[str]) -> None:
    if selected and name not in selected:
        return
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    state_case = state.to_dict()
    state_case.update(id=f"fixture-{name}", created_at=0.0)
    payload = {
        "profile": name,
        "state_case": state_case,
        "reference_prompt": prompt,
        "source_lines": source_lines,
    }
    if name in {"ahc039", "ahc058"}:
        payload["reference_prompt_sha256"] = hashlib.sha256(payload.pop("reference_prompt").encode()).hexdigest()
    (FIXTURE_DIR / f"{name}.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate prompt fixtures using TT_DISCOVER_REFERENCE.")
    parser.add_argument("profiles", nargs="*", help="Profile names to export (default: all).")
    selected = set(parser.parse_args().profiles)
    profiles = {"ac1", "ac2", "circle_packing_n26", "circle_packing_n32", "erdos", "pancreas",
                "ahc039", "ahc058", "trimul", "mla_decode_nvidia"}
    if unknown := selected - profiles:
        parser.error(f"Unknown profiles: {', '.join(sorted(unknown))}")
    try:
        upstream_root()
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    ac1 = _state_ac1()
    ac2 = _state_ac2()
    circle = _state_circle()
    erdos = _state_erdos()
    pancreas = _state_pancreas()
    ahc039 = _state_code_only("ahc039", value=3755.4, observation="last polygon score=3755.4")
    ahc058 = _state_code_only("ahc058", value=5_900_000.0, observation="best apple score=5900000")
    trimul = _state_code_only("trimul", value=-1240.0, observation="median runtime=1240us")
    mla = _state_code_only("mla_decode_nvidia", value=-1820.0, observation="median runtime=1820us")

    _emit(
        "ac1",
        render_reference_prompt(
            "ac1",
            _ctx(
                "ac1",
                ac1,
                core_parameters={"target_value": 1.5030},
                template_variables={"MAX_RUNTIME": 1000, "OPTIMIZE_MODE": "minimize"},
            ),
        ),
        ac1,
        [
            "openevolve_adapted/examples/ac_inequalities/prompt_builder.py:build_ac1_prompt",
            "openevolve_adapted/examples/ac_inequalities/reference.py:AC1_*",
        ],
        selected,
    )
    _emit(
        "ac2",
        render_reference_prompt(
            "ac2",
            _ctx(
                "ac2",
                ac2,
                core_parameters={"target_value": 0.97},
                template_variables={"MAX_RUNTIME": 1000, "OPTIMIZE_MODE": "maximize"},
            ),
        ),
        ac2,
        [
            "openevolve_adapted/examples/ac_inequalities/prompt_builder.py:build_ac2_prompt",
            "openevolve_adapted/examples/ac_inequalities/reference.py:AC2_*",
        ],
        selected,
    )
    _emit(
        "circle_packing_n26",
        render_reference_prompt(
            "circle_packing_n26",
            _ctx(
                "circle_packing_n26",
                circle,
                core_parameters={"n_circles": 26, "target_value": 2.636},
                template_variables={"OPTIMIZE_MODE": "maximize"},
            ),
        ),
        circle,
        ["TTT-discover/examples/circle_packing/env.py:105-141"],
        selected,
    )
    _emit(
        "circle_packing_n32",
        render_reference_prompt(
            "circle_packing_n32",
            _ctx(
                "circle_packing_n32",
                circle,
                core_parameters={"n_circles": 32, "target_value": 2.940},
                template_variables={"OPTIMIZE_MODE": "maximize"},
            ),
        ),
        circle,
        ["TTT-discover/examples/circle_packing/env.py:105-141"],
        selected,
    )
    _emit(
        "erdos",
        render_reference_prompt(
            "erdos",
            _ctx(
                "erdos",
                erdos,
                core_parameters={"target_value": 0.3808},
                template_variables={"OPTIMIZE_MODE": "minimize"},
            ),
        ),
        erdos,
        ["TTT-discover/examples/erdos_min_overlap/env.py:144-205"],
        selected,
    )
    _emit(
        "ahc039",
        render_reference_prompt(
            "ahc039",
            _ctx(
                "ahc039",
                ahc039,
                core_parameters={"problem_id": "ahc039", "target_value": 5000},
                template_variables={"OPTIMIZE_MODE": "maximize"},
                language="cpp",
            ),
        ),
        ahc039,
        ["TTT-discover/examples/ahc/env.py:74-93"],
        selected,
    )
    _emit(
        "ahc058",
        render_reference_prompt(
            "ahc058",
            _ctx(
                "ahc058",
                ahc058,
                core_parameters={"problem_id": "ahc058", "target_value": 6500000},
                template_variables={"OPTIMIZE_MODE": "maximize"},
                language="cpp",
            ),
        ),
        ahc058,
        ["TTT-discover/examples/ahc/env.py:74-93"],
        selected,
    )
    _emit(
        "trimul",
        render_reference_prompt(
            "trimul",
            _ctx(
                "trimul",
                trimul,
                core_parameters={"problem_id": "trimul", "target_value": 1000},
                template_variables={"OPTIMIZE_MODE": "minimize", "GPU_VERIFIER_TARGET": "h200_local"},
            ),
        ),
        trimul,
        ["TTT-discover/examples/gpu_mode/env.py:195-206", "TTT-discover/examples/gpu_mode/prompt.py:1-170"],
        selected,
    )
    _emit(
        "mla_decode_nvidia",
        render_reference_prompt(
            "mla_decode_nvidia",
            _ctx(
                "mla_decode_nvidia",
                mla,
                core_parameters={"problem_id": "mla_decode_nvidia", "target_value": 1700},
                template_variables={"OPTIMIZE_MODE": "minimize"},
            ),
        ),
        mla,
        ["TTT-discover/examples/gpu_mode/env.py:208-216", "TTT-discover/examples/gpu_mode/prompt.py:171-508"],
        selected,
    )
    _emit(
        "pancreas",
        render_reference_prompt(
            "pancreas",
            _ctx(
                "pancreas",
                pancreas,
                core_parameters={
                    "dataset": "pancreas",
                    "target_value": 0.2316,
                    "mse": 0.2316,
                    "poisson": 0.0370,
                },
                template_variables={"OPTIMIZE_MODE": "minimize", "MAX_RUNTIME": 530},
            ),
        ),
        pancreas,
        ["TTT-discover/examples/denoising/env.py:189-234", "TTT-discover/examples/denoising/prompt.py:1-69"],
        selected,
    )


if __name__ == "__main__":
    main()
