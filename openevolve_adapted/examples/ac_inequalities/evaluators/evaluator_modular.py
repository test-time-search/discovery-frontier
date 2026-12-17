from __future__ import annotations

import sys

from openevolve.modular_utils.evaluation_controller import (  # noqa: E402
    ObjectiveBasedProblemEvaluator,
    create_evaluation_controller,
    get_current_problem_config,
)
from openevolve_adapted.examples.ac_inequalities import reference  # noqa: E402
from openevolve_adapted.examples.ac_inequalities.evaluators.verify import (  # noqa: E402
    compute_objective_value,
    upstream_reward,
    validate_solution,
)


PROBLEM_CONFIG = get_current_problem_config()


def _maximize() -> bool:
    problem_type = str(
        getattr(PROBLEM_CONFIG, "problem_type", None)
        or PROBLEM_CONFIG.get("problem_type")
        or PROBLEM_CONFIG.get("PROBLEM_TYPE")
        or ""
    )
    mode = reference.mode_from_problem_type(problem_type)
    if mode == "ac1":
        return False
    if mode == "ac2":
        return True
    raise ValueError(f"Unsupported AC PROBLEM_TYPE: {problem_type}")


def evaluate(program_path, temp_dir=None):
    problem_evaluator = ObjectiveBasedProblemEvaluator(
        validate_func=validate_solution,
        compute_objective_func=compute_objective_value,
        maximize=_maximize(),
        reward_func=upstream_reward,
        error_metric_kwargs={"correctness": 0.0, "reward": 0.0, "raw_score": None},
    )
    evaluation_controller = create_evaluation_controller(problem_evaluator, PROBLEM_CONFIG)
    return evaluation_controller.evaluate(program_path, temp_dir)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        result = evaluate(sys.argv[1])
        print(f"Score: {result.metrics.get('combined_score')}")
        print(f"Achievement: {result.artifacts.get('achievement')}")
    else:
        print("Usage: python evaluator_modular.py <program_path>")
