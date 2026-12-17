import os
import sys

sys.path.append(os.path.dirname(__file__))

from openevolve.modular_utils.evaluation_controller import (
    ObjectiveBasedProblemEvaluator,
    get_current_problem_config,
)
from verify import (
    UPSTREAM_ERROR_METRIC_KWARGS,
    compute_objective_value,
    denoising_success_metrics,
    upstream_reward,
    validate_solution,
)


PROBLEM_CONFIG = get_current_problem_config()
# A cold request prepares fixed inputs once, then uses the normal three phases.
# The outer watchdog includes both steps' scheduling/cleanup overhead; their
# combined execution budget remains the task's original MAX_RUNTIME.
ISOLATED_EVALUATION_PIPELINE_PHASES = (1, 3)


def evaluate(program_path, temp_dir=None):
    problem_evaluator = ObjectiveBasedProblemEvaluator(
        validate_func=validate_solution,
        compute_objective_func=compute_objective_value,
        maximize=False,
        reward_func=upstream_reward,
        success_metric_func=denoising_success_metrics,
        error_metric_kwargs=UPSTREAM_ERROR_METRIC_KWARGS,
    )
    from openevolve_adapted.examples.denoising.isolated_evaluation import IsolatedDenoisingEvaluationController

    evaluation_controller = IsolatedDenoisingEvaluationController(problem_evaluator, PROBLEM_CONFIG)
    return evaluation_controller.evaluate(program_path, temp_dir)
