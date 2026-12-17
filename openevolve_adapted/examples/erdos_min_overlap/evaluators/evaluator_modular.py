import os
import sys

sys.path.append(os.path.dirname(__file__))

from openevolve.modular_utils.evaluation_controller import (
    ObjectiveBasedProblemEvaluator,
    create_evaluation_controller,
    get_current_problem_config,
)
from verify import compute_objective_value, upstream_reward, validate_solution


PROBLEM_CONFIG = get_current_problem_config()


def evaluate(program_path, temp_dir=None):
    problem_evaluator = ObjectiveBasedProblemEvaluator(
        validate_func=validate_solution,
        compute_objective_func=compute_objective_value,
        maximize=False,
        reward_func=upstream_reward,
        error_metric_kwargs={"correctness": 0.0, "reward": 0.0, "raw_score": None},
    )
    evaluation_controller = create_evaluation_controller(problem_evaluator, PROBLEM_CONFIG)
    return evaluation_controller.evaluate(program_path, temp_dir)
