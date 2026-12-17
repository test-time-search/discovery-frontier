# Modified from the version distributed with ThetaEvolve for Discovery Frontier.
"""
Universal Evaluation Controller

Provides standardized evaluation workflow with abstract interfaces for:
- Data extraction 
- Validation
- Scoring
- Error handling

Problem-specific implementations override abstract methods.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple, Union, Callable
import os
import shutil
import time
import tempfile
# Import standardized error constants
from openevolve.evaluation_result import EvaluationResult
from openevolve.modular_utils.config_controller import BaseConfig
from openevolve.modular_utils.error_constants import ErrorCodes, ErrorMessages, DefaultValues
from openevolve.modular_utils.file_io_controller import (
    DEFAULT_MAX_RESULT_BYTES,
    extract_solution_data_universal,
)
from openevolve.modular_utils.scoring_controller import DirectPerfectNScoring, VanillaObjectiveScoring
from openevolve.modular_utils.yaml_config_service import create_problem_config_from_yaml
from openevolve.modular_utils.score_transform import ScoreTransformConfig, transform_score_for_rl, create_score_transform_config_from_dict
from openevolve.utils.metrics_utils import create_evaluation_metrics
from openevolve.modular_utils.execution_backend import create_execution_backend
from openevolve.modular_utils.resource_containment import ResourceContainmentFatal

class BaseProblemEvaluator(ABC):
    """Simplified abstract interface for problem evaluation"""
    
    @abstractmethod
    def validate_solution(self, solution_data: Any) -> Tuple[bool, str]:
        """Validate solution format and constraints
        Returns: (is_valid, error_message)
        """
        pass
    
    @abstractmethod
    def compute_objective_score(self, full_data: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
        """Compute final score from full_data (includes solution, metadata, search_info)
        Handles all validation and scoring logic internally
        Returns: (combined_score, kwargs_dict)
        """
        pass


class BoundBasedProblemEvaluator(BaseProblemEvaluator):
    """Standard evaluator for bound-based optimization problems
    Handles perfect_n from best_perfect + violation penalties from current
    """

    def __init__(self, validate_func: Callable, count_violations_func: Callable,
                 cal_bound_func: Callable, violation_penalty_factor: float = 100.0,
                 score_offset: float = 2.0):
        assert False, "[TODO]: Implement BoundBasedProblemEvaluator"
        self.validate_solution_func = validate_func
        self.count_violations_func = count_violations_func
        self.cal_bound_func = cal_bound_func
        self.violation_penalty_factor = violation_penalty_factor
        self.score_offset = score_offset

    def validate_solution(self, solution_data: Any) -> Tuple[bool, str]:
        return self.validate_solution_func(solution_data)
    
    def compute_objective_score(self, full_data: Dict[str, Any]) -> float:
        """BoundBased scoring: perfect_n - violation_penalty using DirectPerfectNScoring"""
        
        # Extract solution data from search_info structure
        current_solution = full_data.get('current_solution', {})
        solution_data = current_solution.get('data')

        if not solution_data:
            raise ValueError("No current solution data found")

        # Step 1: Validate current solution
        is_valid, error_msg = self.validate_solution_func(solution_data)
        if not is_valid:
            raise ValueError(f"Validation failed: {error_msg}")

        # Step 2: Compute verified perfect_n from best_perfect
        verified_perfect_n = 0
        best_perfect_solution = full_data.get('best_perfect_solution')
        if best_perfect_solution and best_perfect_solution.get('data'):
            best_perfect_data = best_perfect_solution['data']
            is_valid, _ = self.validate_solution_func(best_perfect_data)
            if is_valid:
                violations = self.count_violations_func(best_perfect_data)
                if violations == 0:
                    verified_perfect_n = self.cal_bound_func(best_perfect_data)

        # Step 3: Compute current violations
        current_violations = self.count_violations_func(solution_data)
        
        # Step 4: Use DirectPerfectNScoring
        scorer = DirectPerfectNScoring(violation_penalty_factor=self.violation_penalty_factor, score_offset=self.score_offset)
        metadata = {'perfect_n': verified_perfect_n}
        score_components = scorer.compute_score(solution_data, current_violations, metadata)
        
        return score_components.combined_score, {'violations': current_violations, 'perfect_n': verified_perfect_n}


class ObjectiveBasedProblemEvaluator(BaseProblemEvaluator):
    """Standard evaluator for objective-based optimization problems
    Pure objective optimization without penalties
    """

    def __init__(self, validate_func: Callable, compute_objective_func: Callable,
                 score_transform_config: ScoreTransformConfig = None,
                 maximize: bool = True,
                 reward_func: Optional[Callable[[float], float]] = None,
                 success_metric_func: Optional[Callable[[Any, float], Dict[str, Any]]] = None,
                 error_metric_kwargs: Optional[Dict[str, Any]] = None):
        """
        Args:
            validate_func: Function to validate solution format
            compute_objective_func: Function to compute objective value
            score_transform_config: Optional score transformation for RL training
            maximize: True to maximize objective (higher is better), False to minimize (lower is better)
            reward_func: Optional callable mapping objective_value -> TTT-discover
                upstream-semantic reward. Populated into metrics["reward"] only on
                the success path unless a task supplies matching error defaults
                through error_metric_kwargs.
            success_metric_func: Optional callable mapping (solution_data,
                objective_value) -> extra metrics for task-specific upstream
                fields.
            error_metric_kwargs: Optional task-specific metric defaults for error
                paths. Explicit kwargs passed to create_error_result override these.
        """
        self.validate_solution_func = validate_func
        self.compute_objective_func = compute_objective_func
        self.score_transform_config = score_transform_config
        self.maximize = maximize
        self.reward_func = reward_func
        self.success_metric_func = success_metric_func
        self.error_metric_kwargs = dict(error_metric_kwargs or {})

    def validate_solution(self, solution_data: Any) -> Tuple[bool, str]:
        return self.validate_solution_func(solution_data)
    
    def compute_objective_score(self, full_data: Dict[str, Any]) -> float:
        """ObjectiveBased scoring: pure objective value using VanillaObjectiveScoring

        For minimization problems (maximize=False):
        - compute_objective_func returns the raw objective (e.g., 1.4581)
        - VanillaObjectiveScoring negates it to combined_score (e.g., -1.4581)
        - Database stores -1.4581 (higher/less negative is better)
        - objective_value remains 1.4581 (the actual value to minimize)
        """

        # Extract solution data from search_info structure
        current_solution = full_data.get('current_solution', {})
        solution_data = current_solution.get('data')

        if not solution_data:
            raise ValueError("No current solution data found")

        # Step 1: Validate solution
        is_valid, error_msg = self.validate_solution_func(solution_data)
        if not is_valid:
            raise ValueError(f"Validation failed: {error_msg}")

        # Step 2: Compute objective (with anti-cheat)
        objective_value = self.compute_objective_func(solution_data)

        return self.score_validated_objective(solution_data, objective_value)

    def score_validated_objective(self, solution_data: Any, objective_value: float):
        """Map an objective computed by a trusted verifier to existing metrics."""

        # Step 3: Use VanillaObjectiveScoring with configured maximize/minimize mode
        scorer = VanillaObjectiveScoring(maximize=self.maximize)
        metadata = {'objective_value': objective_value}
        score_components = scorer.compute_score(solution_data, 0, metadata)  # 0 violations for valid solutions

        # combined_score is used by database (may be negated for minimize mode)
        combined_score = score_components.combined_score
        # objective_value/raw_score are the raw value (always in original direction).
        # raw_score matches TTT-discover VerifyResult naming; objective_value keeps
        # the local ObjectiveBasedProblemEvaluator contract stable.
        kwargs = {'objective_value': objective_value, 'raw_score': objective_value}

        # Add RL-specific normalized reward if score transformation is configured
        if self.score_transform_config is not None:
            # IMPORTANT: transform expects RAW objective_value, not negated combined_score
            rl_normalized_reward = transform_score_for_rl(objective_value, self.score_transform_config)
            kwargs['rl_normalized_reward'] = rl_normalized_reward

        # TTT-discover alignment: populate upstream-semantic reward only on
        # success. Error paths (create_error_result) intentionally skip this so
        # task_reward falls back to combined_score error codes.
        kwargs['correctness'] = 1.0
        if self.reward_func is not None:
            kwargs['reward'] = float(self.reward_func(objective_value))
        if self.success_metric_func is not None:
            kwargs.update(self.success_metric_func(solution_data, objective_value))

        return combined_score, kwargs
    


class UniversalEvaluationController:
    """Universal evaluation controller with standardized error handling"""
    
    def __init__(self, base_problem_evaluator: BaseProblemEvaluator, config: Union[Dict[str, Any], BaseConfig]):
        self.base_problem_evaluator = base_problem_evaluator

        # Convert BaseConfig to dict if needed
        if isinstance(config, BaseConfig):
            self.config = {
                'time_limit': config['time_limit'],
                'known_bound': config.get('known_bound', 0),
                **config.to_dict()
            }
        else:
            self.config = config

        # Configure score transformation if it's an ObjectiveBasedProblemEvaluator
        if isinstance(base_problem_evaluator, ObjectiveBasedProblemEvaluator):
            base_problem_evaluator.score_transform_config = create_score_transform_config_from_dict(self.config)

        self.execution_backend = create_execution_backend(self.config.get("execution_backend"))

    @staticmethod
    def _is_closed_scoring_resource_failure(execution_result: Any) -> bool:
        """A bounded score over candidate data may exhaust its own resources.

        Only explicit resource termination with verified step closure is an
        ordinary candidate failure. Unknown trusted errors remain infrastructure
        failures, as do watchdog/containment failures raised by the backend.
        """
        telemetry = getattr(execution_result, "resource_telemetry", None)
        if not isinstance(telemetry, dict):
            return False
        status = telemetry.get("terminal_status", telemetry.get("resource_status"))
        return (
            telemetry.get("failed_phase") == "score"
            and telemetry.get("closure_verified") == 1
            and status in {"timeout", "memory_limit_exceeded", "task_limit_exceeded", "workdir_limit_exceeded"}
        )

    @staticmethod
    def _execution_telemetry_metrics(execution_result: Any) -> Dict[str, Any]:
        telemetry = getattr(execution_result, "resource_telemetry", None)
        if not isinstance(telemetry, dict) or not telemetry:
            return {}
        numeric_fields = {
            "peak_tree_rss_mb": float,
            "max_tree_rss_mb": float,
            "peak_live_processes": int,
            "monitor_samples": int,
            "survivor_count": int,
            "stdout_total_bytes": int,
            "stderr_total_bytes": int,
            "scheduling_seconds": float,
            "total_wall_seconds": float,
            "step_cleanup_seconds": float,
            "memory_peak_bytes": int,
        }
        metrics: Dict[str, Any] = {}
        for name, cast in numeric_fields.items():
            value = telemetry.get(name)
            if value is None:
                continue
            try:
                metrics[f"execution_telemetry_v1_{name}"] = cast(value)
            except (TypeError, ValueError, OverflowError):
                continue
        for name in ("observed_descendant", "closure_verified"):
            if name in telemetry:
                metrics[f"execution_telemetry_v1_{name}"] = float(
                    bool(telemetry[name])
                )
        for phase in telemetry.get("phases", []):
            if not isinstance(phase, dict) or phase.get("name") not in {"prepare", "candidate", "score"}:
                continue
            for field in ("startup_seconds", "execution_seconds", "cleanup_seconds", "peak_tree_rss_bytes", "peak_tasks", "peak_processes", "stdout_bytes", "stderr_bytes"):
                try:
                    metrics[f"execution_telemetry_v1_{phase['name']}_{field}"] = float(phase[field])
                except (KeyError, TypeError, ValueError, OverflowError):
                    continue
        terminal_status = telemetry.get("terminal_status", telemetry.get("resource_status"))
        if terminal_status in {
            "completed",
            "candidate_failed",
            "timeout",
            "process_limit_exceeded",
            "memory_limit_exceeded",
            "descendants_outlived_root",
            "task_limit_exceeded",
            "workdir_limit_exceeded",
            "workdir_inspection_failed",
            "step_failed",
        }:
            metrics[
                f"execution_telemetry_v1_terminal_status_{terminal_status}"
            ] = 1.0
        return metrics
    
    def create_error_result(self, error_type: str, error_message: str,
                          runtime_seconds: float = 0.0, timeout_occurred: bool = False,
                          program_output: str = "", program_stderr: str = "",
                          program_exit_code: Optional[int] = None,
                          execution_telemetry: Optional[Dict[str, Any]] = None,
                          **kwargs) -> EvaluationResult:
        """Create standardized error result"""
        # Map error types to standardized error codes
        error_code_mapping = {
            "execution_failed": ErrorCodes.EXECUTION_ERROR,
            "no_solution": ErrorCodes.EXECUTION_ERROR,
            "validation_failed": ErrorCodes.VALIDATION_FAILED,
            "timeout": ErrorCodes.EXECUTION_ERROR,
        }

        # Get appropriate error code or use generic execution failure
        error_code = error_code_mapping.get(error_type, ErrorCodes.EXECUTION_ERROR)
        error_score = float(error_code)  # Use error code directly as score

        # Get score_transform_config to ensure rl_normalized_reward is generated even for errors
        score_transform_config = None
        if isinstance(self.base_problem_evaluator, ObjectiveBasedProblemEvaluator):
            score_transform_config = self.base_problem_evaluator.score_transform_config
            objective_error_kwargs = dict(self.base_problem_evaluator.error_metric_kwargs)
            objective_error_kwargs.setdefault("correctness", 0.0)
            objective_error_kwargs.update(kwargs)
            kwargs = objective_error_kwargs

        # Use unified metrics creation function
        metrics = create_evaluation_metrics(
            combined_score=error_score,
            validity=0.0,  # Error case
            runtime_seconds=runtime_seconds,
            eval_time=runtime_seconds,
            exit_code=(
                int(program_exit_code)
                if program_exit_code is not None
                else (-1 if timeout_occurred else 1)
            ),
            timeout_occurred=timeout_occurred,
            score_transform_config=score_transform_config,
            **kwargs
        )

        return EvaluationResult(
            metrics=metrics,
            artifacts={
                "error": error_message,
                "error_type": error_type,
                **({"execution_telemetry_v1": execution_telemetry} if execution_telemetry else {}),
                # "program_output": program_output,
                # "program_stderr": program_stderr,
            }
        )
    
    def create_success_result(self, combined_score: float,
                            execution_result, eval_time: float,
                            artifacts: Optional[Dict[str, Any]] = None,
                            **kwargs) -> EvaluationResult:
        """Create standardized success result using full_data and kwargs"""

        # No need for score_transform_config as kwargs already contains rl_normalized_reward
        telemetry_metrics = self._execution_telemetry_metrics(execution_result)
        metrics = create_evaluation_metrics(
            combined_score=combined_score,
            validity=1.0,  # Success case
            runtime_seconds=execution_result.runtime_seconds,
            eval_time=eval_time,
            exit_code=execution_result.exit_code,
            timeout_occurred=execution_result.timeout_occurred,
            score_transform_config=None,  # kwargs already has rl_normalized_reward
            **telemetry_metrics,
            **kwargs
        )

        return EvaluationResult(
            metrics=metrics,
            artifacts={
                "program_output": execution_result.stdout,
                **({"execution_telemetry_v1": execution_result.resource_telemetry}
                   if getattr(execution_result, "resource_telemetry", None) else {}),
                **(artifacts or {}),
            }
        )

    def _run_program(self, program_path: str, temp_dir: str):
        return self.execution_backend.run_program(
            program_path=program_path,
            working_directory=temp_dir,
            timeout_seconds=self.config['time_limit'],
        )

    def _extract_solution_data(self, temp_dir: str) -> Dict[str, Any]:
        backend_config = self.config.get("execution_backend") or {}
        result_limit = (backend_config.get("slurm_bwrap") or {}).get(
            "max_result_bytes", DEFAULT_MAX_RESULT_BYTES
        )
        return extract_solution_data_universal(
            temp_dir,
            problem_type=self.config.get("problem_type"),
            max_bytes=result_limit,
        )

    def _compute_objective_score(self, full_data: Dict[str, Any]):
        return self.base_problem_evaluator.compute_objective_score(full_data)
    
    def evaluate(self, program_path: str, temp_dir: Optional[str] = None) -> EvaluationResult:
        """Universal evaluation workflow"""
        start_time = time.time()
        created_temp_dir = False
        preserve_temp_dir = False
        
        try:
            # Run program with timeout
            if temp_dir:
                execution_result = self._run_program(program_path, temp_dir)
            else:
                temp_dir = tempfile.mkdtemp(prefix="openevolve_exec_")
                created_temp_dir = True
                execution_result = self._run_program(program_path, temp_dir)
            
            # Check execution success
            if (
                not execution_result.success
                or execution_result.timeout_occurred
                or execution_result.exit_code != 0
            ):
                resource_telemetry = getattr(
                    execution_result,
                    "resource_telemetry",
                    {},
                )
                terminal_status = (
                    resource_telemetry.get("terminal_status", resource_telemetry.get("resource_status"))
                    if isinstance(resource_telemetry, dict)
                    else None
                )
                error_type = (
                    "memory_limit_exceeded"
                    if terminal_status == "memory_limit_exceeded"
                    else "execution_failed"
                )
                if execution_result.timeout_occurred:
                    error_msg = f"Program timed out after {self.config['time_limit']}s"
                else:
                    error_parts = [f"Program execution failed (exit code: {execution_result.exit_code})"]
                    if execution_result.stderr.strip():
                        error_parts.append(f"Error: {execution_result.stderr.strip()}")
                    if execution_result.stdout.strip():
                        error_parts.append(f"Output: {execution_result.stdout.strip()}")
                    error_msg = " | ".join(error_parts)
                
                return self.create_error_result(
                    error_type, error_msg,
                    execution_result.runtime_seconds, 
                    execution_result.timeout_occurred,
                    execution_result.stdout,
                    execution_result.stderr,
                    program_exit_code=execution_result.exit_code,
                    execution_telemetry=resource_telemetry,
                    **self._execution_telemetry_metrics(execution_result),
                )
            
            # Extract full data using universal extractor  
            full_data = self._extract_solution_data(temp_dir)
            
            if not full_data or not (full_data.get('current_solution') and full_data['current_solution'].get('data')):
                return self.create_error_result(
                    "no_solution", "No solution found in program output",
                    execution_result.runtime_seconds, False, execution_result.stdout,
                    execution_telemetry=getattr(execution_result, "resource_telemetry", None),
                    **self._execution_telemetry_metrics(execution_result),
                )
            
            # Compute objective score (handles all validation and scoring internally)
            try:
                combined_score, score_kwargs = self._compute_objective_score(full_data)
            except ValueError as e:
                return self.create_error_result(
                    "validation_failed", str(e),
                    execution_result.runtime_seconds, False, execution_result.stdout,
                    execution_telemetry=getattr(execution_result, "resource_telemetry", None),
                    **self._execution_telemetry_metrics(execution_result),
                )
            except ResourceContainmentFatal:
                raise
            except Exception as e:
                return self.create_error_result(
                    "execution_failed", f"Scoring failed: {str(e)}",
                    execution_result.runtime_seconds, False, execution_result.stdout,
                    execution_telemetry=getattr(execution_result, "resource_telemetry", None),
                    **self._execution_telemetry_metrics(execution_result),
                )
            
            # Extract basic info for reporting
            eval_time = time.time() - start_time
            success_artifacts = {
                "search_info": full_data,
                "current_solution": full_data.get("current_solution"),
                "best_perfect_solution": full_data.get("best_perfect_solution"),
                "search_problem_type": full_data.get("problem_type"),
            }
            return self.create_success_result(
                combined_score, 
                execution_result,
                eval_time,
                artifacts=success_artifacts,
                **score_kwargs
            )
            
        except ResourceContainmentFatal as exc:
            preserve_temp_dir = True
            if created_temp_dir:
                exc.diagnostics["retained_candidate_directory"] = temp_dir
            raise
        except Exception as e:
            import traceback
            error_msg = f"Universal evaluation failed: {str(e)}"
            tb = traceback.format_exc()
            print(f"ERROR: {error_msg}")
            print(f"Traceback: {tb}")

            result = self.create_error_result(
                "execution_failed",
                error_msg,
                runtime_seconds=time.time() - start_time,
                timeout_occurred=False,
            )
            result.artifacts["traceback"] = tb
            return result
        except BaseException:
            # Cancellation and process termination must also bypass filesystem
            # cleanup before the caller can stop the remaining executions.
            preserve_temp_dir = True
            raise
        finally:
            if not preserve_temp_dir and created_temp_dir and temp_dir and os.path.isdir(temp_dir):
                shutil.rmtree(temp_dir, ignore_errors=True)


def create_evaluation_controller(base_problem_evaluator: BaseProblemEvaluator, 
                               config: Union[Dict[str, Any], BaseConfig]) -> UniversalEvaluationController:
    """Factory function to create evaluation controller"""
    backend = config.get("execution_backend") or {}
    if (
        str(backend.get("type", "")).lower() == "slurm_bwrap"
        and isinstance(base_problem_evaluator, ObjectiveBasedProblemEvaluator)
    ):
        from openevolve.modular_utils.isolated_objective_evaluation import IsolatedObjectiveEvaluationController
        return IsolatedObjectiveEvaluationController(base_problem_evaluator, config)
    return UniversalEvaluationController(base_problem_evaluator, config)


def get_current_problem_config() -> BaseConfig:
    """Get current problem configuration from YAML
    
    This is the main entry point for all problems to get their configuration.
    Replaces the need for individual config.py files in each problem directory.
    
    Returns:
        BaseConfig instance with configuration from current YAML file
    """
    return create_problem_config_from_yaml()
