# Modified from the version distributed with ThetaEvolve for Discovery Frontier.
"""
Evaluation system for OpenEvolve
"""

import asyncio
import copy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import importlib.util
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import traceback

from openevolve.config import EvaluatorConfig
from openevolve.database import ProgramDatabase
from openevolve.evaluation_result import EvaluationResult
from openevolve.database import ProgramDatabase
from openevolve.llm.ensemble import LLMEnsemble
from openevolve.utils.async_utils import TaskPool
from openevolve.prompt.sampler import PromptSampler
from openevolve.phased_verifier import (
    AdoptedExternalEvaluation,
    ConsumedExternalEvaluation,
    ExternalEvaluationPayload,
)
from openevolve.utils.format_utils import format_metrics_safe
from openevolve.utils.runtime_files import copy_runtime_files
from openevolve.modular_utils.resource_containment import (
    ResourceContainmentFatal,
)

logger = logging.getLogger(__name__)


@dataclass
class _ExternalEvaluationRecord:
    handle: AdoptedExternalEvaluation
    metrics: Dict[str, Any]
    artifacts_registered: bool
    runtime_environment_path: Optional[str]
    source_runtime_environment_path: Optional[str]
    source_runtime_root: Optional[str]
    ownership_token: Optional[str]


class Evaluator:
    """
    Evaluates programs and assigns scores

    The evaluator is responsible for executing programs, measuring their performance,
    and assigning scores based on the evaluation criteria.
    """

    def __init__(
        self,
        config: EvaluatorConfig,
        evaluation_file: str,
        llm_ensemble: Optional[LLMEnsemble] = None,
        prompt_sampler: Optional[PromptSampler] = None,
        database: Optional[ProgramDatabase] = None,
        executor_workers: Optional[int] = None,
        execution_backend_config: Optional[Dict[str, Any]] = None,
        diagnostics_dir: Optional[str] = None,
    ):
        self.config = config
        self.evaluation_file = evaluation_file
        self.llm_ensemble = llm_ensemble
        self.prompt_sampler = prompt_sampler
        self.database = database
        self.isolated_cpu_execution = bool(
            execution_backend_config and execution_backend_config.get("type") == "slurm_bwrap"
        )
        self.execution_watchdog_seconds = float(config.timeout)
        self.execution_drain_timeout_seconds = 10.0
        self._execution_scope = None
        self._execution_failure_writer: Optional[threading.Thread] = None
        self._diagnostic_attempt_uuid = uuid.uuid4().hex
        self.diagnostics_dir = None
        if diagnostics_dir is not None:
            self.set_diagnostics_directory(diagnostics_dir)
        if self.isolated_cpu_execution:
            from openevolve.modular_utils.slurm_bwrap_backend import (
                ExecutionCancellationScope, SlurmBwrapExecutionBackendConfig,
            )
            backend = SlurmBwrapExecutionBackendConfig.from_dict(
                execution_backend_config["slurm_bwrap"], resolve_paths=False
            )
            self._isolated_backend_config = backend
            self._execution_scope = ExecutionCancellationScope()
            # Backend cleanup has one absolute deadline. Allow its final poll,
            # exception propagation and executor completion callbacks to finish.
            self.execution_drain_timeout_seconds = backend.cleanup_timeout_seconds + 2.0
        self.executor_workers = max(
            1, int(executor_workers if executor_workers is not None else config.parallel_evaluations)
        )

        # Keep task-pool and executor concurrency aligned for callers that use either path.
        self.task_pool = TaskPool(max_concurrency=self.executor_workers)
        self._executor: Optional[ThreadPoolExecutor] = ThreadPoolExecutor(
            max_workers=self.executor_workers,
            thread_name_prefix="openevolve-eval",
        )
        self._executor_condition = threading.Condition(threading.RLock())
        self._executor_futures = set()
        self._accepting_evaluations = True
        self._shutdown_requested = False
        self._shutdown_completed_cleanly = False
        self._preserve_runtime_evidence = False
        self._runtime_preservation_cause = None

        # Set up evaluation function if file exists
        self._load_evaluation_function()

        # Pending artifacts storage for programs
        self._pending_artifacts: Dict[str, Dict[str, Any]] = {}
        
        # Pending runtime environments storage for programs
        self._pending_runtime_environments: Dict[str, str] = {}

        # Manager-side adoption state for results produced by an external verifier.
        # The result and child indexes make both identities exactly-once.
        self._external_evaluation_lock = threading.RLock()
        self._external_evaluations: Dict[str, _ExternalEvaluationRecord] = {}
        self._external_child_results: Dict[str, str] = {}
        self._used_external_child_program_ids = set()
        self._used_external_preparation_ids = set()
        self._consumed_external_result_ids = set()
        self._released_external_result_ids = set()
        self._external_runtime_root: Optional[str] = None
        self._external_runtime_adoption_journal: Dict[str, Dict[str, Any]] = {}

        # A CPU pool changes only where the complete trusted evaluator runs.
        # Wrapping, metrics, artifacts and search-state adoption stay here.
        self._cpu_pool = None
        if os.environ.get("TT_CPU_POOL_CONFIG_JSON"):
            if not self.isolated_cpu_execution or config.cascade_evaluation:
                raise ResourceContainmentFatal(
                    "cpu_pool_configuration_invalid",
                    "The CPU pool requires direct evaluation with slurm_bwrap",
                )
            from openevolve.modular_utils.cpu_pool import get_cpu_pool

            self._cpu_pool = get_cpu_pool(evaluation_file, execution_backend_config)

        logger.info(
            "Initialized evaluator with %s (executor_workers=%s, parallel_evaluations=%s)",
            evaluation_file,
            self.executor_workers,
            self.config.parallel_evaluations,
        )

    async def _run_on_executor(self, func, *args):
        with self._executor_condition:
            if not self._accepting_evaluations or self._executor is None:
                scope = getattr(self, "_execution_scope", None)
                if self._executor is not None and scope is not None and scope.first_failure is not None:
                    raise scope.first_failure
                raise RuntimeError("Evaluator executor has been shut down.")
            future = self._executor.submit(self._run_with_execution_scope, func, *args)
            self._executor_futures.add(future)

        def _finished(completed) -> None:
            with self._executor_condition:
                self._executor_futures.discard(completed)
                self._executor_condition.notify_all()

        future.add_done_callback(_finished)
        try:
            return await asyncio.wrap_future(future)
        except (asyncio.CancelledError, ResourceContainmentFatal):
            scope = getattr(self, "_execution_scope", None)
            if scope is not None and scope.first_failure is not None:
                raise scope.first_failure
            raise

    def set_diagnostics_directory(self, directory) -> None:
        # A resumed run or another evaluator must not reuse a prior first fatal.
        self.diagnostics_dir = str(Path(directory) / ("evaluation-" + self._diagnostic_attempt_uuid))

    def _run_with_execution_scope(self, func, *args):
        from openevolve.modular_utils.slurm_bwrap_backend import execution_cancellation_scope

        scope = getattr(self, "_execution_scope", None)
        with execution_cancellation_scope(scope):
            try:
                if scope is not None:
                    scope.raise_if_cancelled()
                return func(*args)
            except ResourceContainmentFatal as exc:
                # This also runs when the asyncio wrapper was already cancelled;
                # retain late containment failures before its future disappears.
                self._abort_cpu_pool("evaluation_containment_failed", failure=exc)
                raise

    def ensure_execution_closed(self) -> None:
        scope = getattr(self, "_execution_scope", None)
        if scope is not None and scope.cleanup_failure is not None:
            raise scope.cleanup_failure from scope.first_failure

    def wait_for_executor_idle(self, timeout_seconds: float) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout_seconds))
        with self._executor_condition:
            while self._executor_futures:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._executor_condition.wait(timeout=min(0.25, remaining))
            return True

    def begin_shutdown(self) -> int:
        """Reject new evaluations and cancel work that has not started yet."""

        with self._executor_condition:
            scope = getattr(self, "_execution_scope", None)
            if (any(not future.done() for future in self._executor_futures)
                    or (scope is not None and scope.cancelled.is_set() and not self._shutdown_requested)):
                self._preserve_runtime_evidence = True
            self._shutdown_requested = True
            self._accepting_evaluations = False
            futures = tuple(self._executor_futures)
        for future in futures:
            future.cancel()
        self._abort_cpu_pool("evaluator_shutdown")
        return sum(1 for future in futures if not future.done())

    def _copy_evaluation_files(self, temp_dir: str) -> None:
        """
        Copy specified folders and files to the temporary directory for evaluation

        Args:
            temp_dir: Path to the temporary directory
        """

        if not self.config.copy_folders and not self.config.copy_files:
            # print(f"[VERBOSE-COPY] No copy_folders or copy_files configured, skipping file copying")
            logger.debug("No copy_folders or copy_files configured, skipping file copying")
            return
            
        # Get the evaluation file directory as the base directory
        eval_dir = os.path.dirname(os.path.abspath(self.evaluation_file))
        logger.info(f"Debug: Copying folders and files for evaluation")
        logger.info(f"Debug: Evaluation directory: {eval_dir}")
        logger.info(f"Debug: Target temp directory: {temp_dir}")
        
        # List what's in the evaluation directory
        logger.info(f"Debug: Contents of evaluation directory:")
        try:
            for item in os.listdir(eval_dir):
                item_path = os.path.join(eval_dir, item)
                if os.path.isdir(item_path):
                    logger.info(f"Debug:   [DIR]  {item}/")
                else:
                    logger.info(f"Debug:   [FILE] {item}")
        except Exception as e:
            logger.warning(f"Debug: Failed to list evaluation directory: {e}")
        
        # Copy folders
        for folder in self.config.copy_folders:
            # Resolve source path: support both relative (../initial_programs) and sibling (initial_programs) paths
            if folder.startswith("../"):
                # For paths like "../initial_programs", resolve relative to evaluators/ parent
                source_path = os.path.normpath(os.path.join(eval_dir, folder))
            else:
                # For simple names like "initial_programs", check if sibling to evaluators/
                candidate_path = os.path.join(eval_dir, folder)
                sibling_path = os.path.normpath(os.path.join(eval_dir, "..", folder))
                source_path = candidate_path if os.path.exists(candidate_path) else sibling_path

            # Always use just the folder basename for target (avoids ../.. in temp_dir path)
            folder_basename = os.path.basename(folder)
            target_path = os.path.join(temp_dir, folder_basename)

            logger.info(f"Debug: Attempting to copy folder '{folder}'")
            logger.info(f"Debug:   Source: {source_path}")
            logger.info(f"Debug:   Target: {target_path}")
            
            if os.path.exists(source_path) and os.path.isdir(source_path):
                try:
                    shutil.copytree(source_path, target_path, dirs_exist_ok=True)
                    logger.info(f"Debug: ✅ Successfully copied folder {folder}")
                    
                    # List contents of copied folder
                    try:
                        contents = os.listdir(target_path)
                        logger.info(f"Debug: Contents of copied {folder}: {contents}")
                        
                        # For files folder, look deeper
                        if folder == "files":
                            for item in contents:
                                item_path = os.path.join(target_path, item)
                                if os.path.isdir(item_path):
                                    sub_contents = os.listdir(item_path)
                                    logger.info(f"Debug:   {item}/: {sub_contents}")
                    except Exception as e:
                        logger.warning(f"Debug: Failed to list copied folder contents: {e}")
                        
                except Exception as e:
                    logger.warning(f"Debug: ❌ Failed to copy folder {folder}: {e}")
            else:
                logger.warning(f"Debug: ❌ Folder {folder} not found at {source_path}")
        
        # Copy individual files
        for file in self.config.copy_files:
            source_path = os.path.join(eval_dir, file)
            target_path = os.path.join(temp_dir, file)
            
            logger.info(f"Debug: Attempting to copy file '{file}'")
            logger.info(f"Debug:   Source: {source_path}")
            logger.info(f"Debug:   Target: {target_path}")
            
            if os.path.exists(source_path) and os.path.isfile(source_path):
                try:
                    # Create target directory if it doesn't exist
                    target_dir = os.path.dirname(target_path)
                    if target_dir:
                        os.makedirs(target_dir, exist_ok=True)
                    
                    shutil.copy2(source_path, target_path)
                    logger.info(f"Debug: ✅ Successfully copied file {file}")
                except Exception as e:
                    logger.warning(f"Debug: ❌ Failed to copy file {file}: {e}")
            else:
                logger.warning(f"Debug: ❌ File {file} not found at {source_path}")
        
        # # Final verification - list everything in temp_dir
        # logger.info(f"Debug: Final verification - contents of temp directory {temp_dir}:")
        # try:
        #     for root, dirs, files in os.walk(temp_dir):
        #         level = root.replace(temp_dir, '').count(os.sep)
        #         indent = '  ' * level
        #         logger.info(f"Debug: {indent}{os.path.basename(root)}/")
        #         subindent = '  ' * (level + 1)
        #         for file in files:
        #             logger.info(f"Debug: {subindent}{file}")
        # except Exception as e:
        #     logger.warning(f"Debug: Failed to walk temp directory: {e}")

    def _load_evaluation_function(self) -> None:
        """Load the evaluation function from the evaluation file"""
        if not os.path.exists(self.evaluation_file):
            raise ValueError(f"Evaluation file {self.evaluation_file} not found")

        try:
            # Add the evaluation file's directory to Python path so it can import local modules
            eval_dir = os.path.dirname(os.path.abspath(self.evaluation_file))
            if eval_dir not in sys.path:
                sys.path.insert(0, eval_dir)
                logger.debug(f"Added {eval_dir} to Python path for local imports")

            spec = importlib.util.spec_from_file_location("evaluation_module", self.evaluation_file)
            if spec is None or spec.loader is None:
                raise ImportError(f"Failed to load spec from {self.evaluation_file}")

            module = importlib.util.module_from_spec(spec)
            sys.modules["evaluation_module"] = module
            spec.loader.exec_module(module)

            if not hasattr(module, "evaluate"):
                raise AttributeError(
                    f"Evaluation file {self.evaluation_file} does not contain an 'evaluate' function"
                )

            self.evaluate_function = module.evaluate
            if self.isolated_cpu_execution:
                # A shared preparation producer may consume one full execution
                # window while this request waits, before its own window starts.
                # This outer watchdog does not change any pipeline time limit.
                phases = getattr(module, "ISOLATED_EVALUATION_PIPELINE_PHASES", (3,))
                if (
                    not isinstance(phases, tuple) or not 1 <= len(phases) <= 2
                    or any(type(count) is not int or not 1 <= count <= 3 for count in phases)
                ):
                    raise ValueError("Invalid isolated evaluator pipeline phase declaration")
                backend = self._isolated_backend_config
                self.execution_watchdog_seconds = len(phases) * float(self.config.timeout) + (
                    len(phases) * (backend.scheduling_timeout_seconds + backend.cleanup_timeout_seconds)
                    + sum(phases) * (backend.startup_timeout_seconds + backend.cleanup_timeout_seconds)
                )
            logger.info(f"Successfully loaded evaluation function from {self.evaluation_file}")

            # Validate cascade configuration
            self._validate_cascade_configuration(module)
        except Exception as e:
            logger.error(f"Error loading evaluation function: {str(e)}")
            raise

    def _validate_cascade_configuration(self, module) -> None:
        """
        Validate cascade evaluation configuration and warn about potential issues

        Args:
            module: The loaded evaluation module
        """
        if self.config.cascade_evaluation:
            # Check if cascade functions exist
            has_stage1 = hasattr(module, "evaluate_stage1")
            has_stage2 = hasattr(module, "evaluate_stage2")
            has_stage3 = hasattr(module, "evaluate_stage3")

            if not has_stage1:
                logger.warning(
                    f"Configuration has 'cascade_evaluation: true' but evaluator "
                    f"'{self.evaluation_file}' does not define 'evaluate_stage1' function. "
                    f"This will fall back to direct evaluation, making the cascade setting useless. "
                    f"Consider setting 'cascade_evaluation: false' or implementing cascade functions."
                )
            elif not (has_stage2 or has_stage3):
                logger.warning(
                    f"Evaluator '{self.evaluation_file}' defines 'evaluate_stage1' but no additional "
                    f"cascade stages (evaluate_stage2, evaluate_stage3). Consider implementing "
                    f"multi-stage evaluation for better cascade benefits."
                )
            else:
                logger.debug(
                    f"Cascade evaluation properly configured with available stage functions"
                )

    async def evaluate_program(
        self,
        program_code: str,
        program_id: str = "",
    ) -> Dict[str, float]:
        """
        Evaluate a program and return scores

        Args:
            program_code: Code to evaluate
            program_id: Optional ID for logging

        Returns:
            Dictionary of metric name to score
        """
        start_time = time.time()
        program_id_str = f" {program_id}" if program_id else ""
        with self._executor_condition:
            if not self._accepting_evaluations:
                scope = getattr(self, "_execution_scope", None)
                if self._executor is not None and scope is not None and scope.first_failure is not None:
                    raise scope.first_failure
                raise RuntimeError("Evaluator is shutting down and rejects new evaluations.")

        # Check if artifacts are enabled
        artifacts_enabled = os.environ.get("ENABLE_ARTIFACTS", "true").lower() == "true"

        # Retry logic for evaluation
        last_exception = None
        for attempt in range(self.config.max_retries + 1):
            # Resolve the trusted TMPDIR alias before the candidate can populate
            # this directory; artifact traversal still refuses internal links.
            cpu_pool = getattr(self, "_cpu_pool", None)
            temp_dir = os.path.realpath(tempfile.mkdtemp(
                dir=cpu_pool.work_root if cpu_pool is not None else None,
            ))
            temp_file_path = os.path.join(temp_dir, "program.py")
            preserve_primary_exception = False
            
            try:
                # Write the program code to the temporary file
                with open(temp_file_path, 'w') as temp_file:
                    temp_file.write(program_code)
                
                # Copy evaluation files if configured
                self._copy_evaluation_files(temp_dir)

                # Run evaluation
                if self.config.cascade_evaluation:
                    # Run cascade evaluation
                    result = await self._cascade_evaluate(temp_file_path)
                else:
                    # Run direct evaluation
                    result = await self._direct_evaluate(temp_file_path)

                # Process the result based on type
                eval_result = self._process_evaluation_result(result)

                # Check if this was a timeout and capture artifacts if enabled
                if artifacts_enabled and program_id and eval_result.metrics.get("timeout") is True:
                    if program_id not in self._pending_artifacts:
                        self._pending_artifacts[program_id] = {}

                    self._pending_artifacts[program_id].update(
                        {
                            "timeout": True,
                            "timeout_duration": self.config.timeout,
                            "failure_stage": "evaluation",
                            "error_type": "timeout",
                        }
                    )

                # Add LLM feedback if configured
                llm_eval_result = None
                if self.config.use_llm_feedback and self.llm_ensemble:
                    llm_result = await self._llm_evaluate(program_code, program_id=program_id)
                    llm_eval_result = self._process_evaluation_result(llm_result)

                    # Combine metrics
                    for name, value in llm_result.metrics.items():
                        eval_result.metrics[f"llm_{name}"] = value * self.config.llm_feedback_weight

                # Store artifacts if enabled and present
                if (
                    artifacts_enabled
                    and (
                        eval_result.has_artifacts()
                        or (llm_eval_result and llm_eval_result.has_artifacts())
                    )
                    and program_id
                ):
                    if program_id not in self._pending_artifacts:
                        self._pending_artifacts[program_id] = {}

                    # Merge eval_result artifacts with llm artifacts if they exist
                    if eval_result.has_artifacts():
                        self._pending_artifacts[program_id].update(eval_result.artifacts)
                        logger.debug(
                            f"Program{program_id_str} returned artifacts: "
                            f"{eval_result.artifacts}"
                        )

                    if llm_eval_result and llm_eval_result.has_artifacts():
                        self._pending_artifacts[program_id].update(llm_eval_result.artifacts)
                        logger.debug(
                            f"Program{program_id_str} returned LLM artifacts: "
                            f"{llm_eval_result.artifacts}"
                        )

                elapsed = time.time() - start_time
                logger.info(
                    f"Evaluated program{program_id_str} in {elapsed:.2f}s: "
                    f"{format_metrics_safe(eval_result.metrics)}"
                )

                # Log final state of pending runtime environments after evaluation
                if program_id and logger.isEnabledFor(logging.DEBUG):
                    current_pending = list(self._pending_runtime_environments.keys())
                    logger.debug(
                        "Final pending runtime environments after evaluating %s: %s",
                        program_id, current_pending,
                    )

                # Return just metrics for backward compatibility
                return eval_result.metrics

            except asyncio.TimeoutError:
                if getattr(self, "isolated_cpu_execution", False):
                    preserve_primary_exception = True
                    failure = ResourceContainmentFatal(
                        "evaluator_watchdog_timeout",
                        "Isolated CPU evaluation exceeded its execution and infrastructure watchdog",
                        diagnostics={"program_id": program_id,
                                     "evaluator_timeout_seconds": self.config.timeout,
                                     "infrastructure_watchdog_seconds": self.execution_watchdog_seconds},
                    )
                    self._abort_cpu_pool("evaluator_watchdog_timeout", failure=failure)
                    raise failure
                self._abort_cpu_pool("evaluator_watchdog_timeout")
                # Handle timeout specially - don't retry, just return timeout result
                logger.warning(f"Evaluation timed out after {self.config.timeout}s")

                # Capture timeout artifacts if enabled
                if artifacts_enabled and program_id:
                    self._pending_artifacts[program_id] = {
                        "timeout": True,
                        "timeout_duration": self.config.timeout,
                        "failure_stage": "evaluation",
                        "error_type": "timeout",
                    }

                return {"error": 0.0, "timeout": True}

            except asyncio.CancelledError:
                preserve_primary_exception = True
                self._abort_cpu_pool("evaluation_cancelled")
                raise
            except ResourceContainmentFatal as exc:
                preserve_primary_exception = True
                self._abort_cpu_pool("evaluation_containment_failed", failure=exc)
                raise
            except Exception as e:
                last_exception = e
                logger.warning(
                    f"Evaluation attempt {attempt + 1}/{self.config.max_retries + 1} failed for program{program_id_str}: {str(e)}"
                )
                traceback.print_exc()

                # Capture failure artifacts if enabled
                if artifacts_enabled and program_id:
                    self._pending_artifacts[program_id] = {
                        "stderr": str(e),
                        "traceback": traceback.format_exc(),
                        "failure_stage": "evaluation",
                        "attempt": attempt + 1,
                    }

                # If this is not the last attempt, wait a bit before retrying
                if attempt < self.config.max_retries:
                    await asyncio.sleep(1.0)  # Wait 1 second before retry

            finally:
                if preserve_primary_exception:
                    # Fatal containment and cancellation must cross this layer
                    # immediately.  Runtime collection can recursively copy a
                    # large candidate tree, and cleanup failure must never
                    # replace the typed exception that triggers job fail-stop.
                    # A logging handler can block on the same unavailable
                    # filesystem. The first fatal is saved by its diagnostic
                    # daemon; this control path must remain free of log I/O.
                    pass
                else:
                    # Collect runtime environment for ordinary successes and
                    # scored failures only.
                    if program_id:
                        self._collect_runtime_environment(temp_dir, program_id)

                    if os.path.exists(temp_dir):
                        if self.config.preserve_temp_directories:
                            logger.info(f"Preserving temporary directory for debugging: {temp_dir}")
                        else:
                            shutil.rmtree(temp_dir)

        # All retries failed
        logger.error(
            f"All evaluation attempts failed for program{program_id_str}. Last error: {str(last_exception)}"
        )
        return {"error": 0.0}

    def _process_evaluation_result(self, result: Any) -> EvaluationResult:
        """
        Process evaluation result to handle both dict and EvaluationResult returns

        Args:
            result: Raw result from evaluation function

        Returns:
            EvaluationResult instance
        """
        if isinstance(result, dict):
            # Backward compatibility - wrap dict in EvaluationResult
            return EvaluationResult.from_dict(result)
        elif isinstance(result, EvaluationResult):
            # New format - use directly
            return result
        else:
            # Error case - return error metrics
            logger.warning(f"Unexpected evaluation result type: {type(result)}")
            return EvaluationResult(metrics={"error": 0.0})

    def _ensure_external_evaluation_state(self) -> None:
        """Initialize adoption registries for old/deserialized Evaluator instances."""
        if not hasattr(self, "_external_evaluation_lock"):
            self._external_evaluation_lock = threading.RLock()
        if not hasattr(self, "_external_evaluations"):
            self._external_evaluations = {}
        if not hasattr(self, "_external_child_results"):
            self._external_child_results = {}
        if not hasattr(self, "_used_external_child_program_ids"):
            self._used_external_child_program_ids = set()
        if not hasattr(self, "_used_external_preparation_ids"):
            self._used_external_preparation_ids = set()
        if not hasattr(self, "_consumed_external_result_ids"):
            self._consumed_external_result_ids = set()
        if not hasattr(self, "_released_external_result_ids"):
            self._released_external_result_ids = set()
        if not hasattr(self, "_external_runtime_root"):
            self._external_runtime_root = None
        if not hasattr(self, "_external_runtime_adoption_journal"):
            self._external_runtime_adoption_journal = {}
        if not hasattr(self, "_pending_artifacts"):
            self._pending_artifacts = {}
        if not hasattr(self, "_pending_runtime_environments"):
            self._pending_runtime_environments = {}

    @staticmethod
    def _validate_external_handle(
        handle: AdoptedExternalEvaluation,
        record: _ExternalEvaluationRecord,
    ) -> None:
        if not isinstance(handle, AdoptedExternalEvaluation):
            raise TypeError("handle must be an AdoptedExternalEvaluation")
        if handle != record.handle:
            raise ValueError(
                "external evaluation handle identity does not match the adopted result"
            )

    def _validate_external_runtime_journal(
        self,
        record: _ExternalEvaluationRecord,
    ) -> None:
        if record.ownership_token is None:
            return
        journal = self._external_runtime_adoption_journal.get(record.ownership_token)
        if not isinstance(journal, dict) or journal.get("state") != "registered":
            raise RuntimeError("external runtime adoption journal is inconsistent")
        if (
            journal.get("result_id") != record.handle.result_id
            or journal.get("child_program_id") != record.handle.child_program_id
            or journal.get("source_path") != record.source_runtime_environment_path
            or journal.get("manager_path") != record.runtime_environment_path
        ):
            raise RuntimeError("external runtime adoption journal identity is inconsistent")

    @staticmethod
    def _validate_external_runtime_offer(
        payload: ExternalEvaluationPayload,
    ) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        if payload.runtime_environment_path is None:
            return None, None, None

        source_path = os.path.abspath(payload.runtime_environment_path)
        source_root = os.path.abspath(payload.source_runtime_root or "")
        ownership_token = payload.ownership_token
        if not os.path.isdir(source_root):
            raise NotADirectoryError(
                f"external source runtime root is not a directory: {source_root}"
            )
        if not os.path.isdir(source_path):
            raise NotADirectoryError(
                f"external runtime environment is not a directory: {source_path}"
            )
        try:
            common_root = os.path.commonpath((source_root, source_path))
        except ValueError as exc:
            raise ValueError(
                "external runtime path and source root are on different drives"
            ) from exc
        if common_root != source_root or source_path == source_root:
            raise ValueError("external runtime environment must be below source_runtime_root")

        # Reject a symlink at the ownership root or in every relative path
        # component.  Atomic rename must transfer the offered directory itself,
        # never an indirectly resolved target.
        if os.path.islink(source_root):
            raise ValueError("source_runtime_root must not be a symlink")
        cursor = source_root
        for component in Path(os.path.relpath(source_path, source_root)).parts:
            if component in {"", ".", ".."}:
                raise ValueError("external runtime path contains an invalid component")
            cursor = os.path.join(cursor, component)
            if os.path.islink(cursor):
                raise ValueError("external runtime environment path must not contain symlinks")

        if ownership_token != os.path.basename(source_path):
            raise ValueError(
                "ownership_token must equal the offered runtime directory basename"
            )
        if os.stat(source_root).st_dev != os.stat(source_path).st_dev:
            raise ValueError("external runtime environment crosses a filesystem boundary")
        return source_path, source_root, ownership_token

    def adopt_external_evaluation(
        self,
        payload: ExternalEvaluationPayload,
    ) -> AdoptedExternalEvaluation:
        """Atomically rename and register one source-owned verifier result.

        Runtime ownership is transferred only on the same filesystem.  Registration
        is the commit point: a failure before it renames the directory back to the
        source actor (or removes the manager destination if rollback itself fails).
        """
        if not isinstance(payload, ExternalEvaluationPayload):
            raise TypeError("payload must be an ExternalEvaluationPayload")
        self._ensure_external_evaluation_state()

        try:
            metrics = copy.deepcopy(dict(payload.metrics))
            artifacts = copy.deepcopy(dict(payload.artifacts))
        except Exception as exc:
            raise TypeError("external metrics and artifacts must be copyable mappings") from exc

        source_runtime_path, source_runtime_root, ownership_token = (
            self._validate_external_runtime_offer(payload)
        )

        with self._external_evaluation_lock:
            if (
                payload.result_id in self._external_evaluations
                or payload.result_id in self._consumed_external_result_ids
                or payload.result_id in self._released_external_result_ids
            ):
                raise ValueError(f"external result_id already used: {payload.result_id}")
            if payload.child_program_id in self._used_external_child_program_ids:
                raise ValueError(
                    "external child_program_id was already adopted: "
                    f"{payload.child_program_id}"
                )
            if payload.preparation_id in self._used_external_preparation_ids:
                raise ValueError(
                    f"external preparation_id was already adopted: {payload.preparation_id}"
                )
            if payload.child_program_id in self._pending_artifacts:
                raise ValueError(
                    "child_program_id already has pending artifacts: "
                    f"{payload.child_program_id}"
                )
            if payload.child_program_id in self._pending_runtime_environments:
                raise ValueError(
                    "child_program_id already has a pending runtime environment: "
                    f"{payload.child_program_id}"
                )
            if (
                ownership_token is not None
                and ownership_token in self._external_runtime_adoption_journal
            ):
                raise ValueError(f"runtime ownership_token already used: {ownership_token}")

            manager_runtime_path: Optional[str] = None
            renamed = False
            created_manager_root = False
            if source_runtime_path is not None:
                if self._external_runtime_root is None:
                    self._external_runtime_root = tempfile.mkdtemp(
                        prefix="openevolve_external_manager_",
                        dir="/tmp",
                    )
                    created_manager_root = True
                manager_root = self._external_runtime_root
                if not os.path.isdir(manager_root) or os.path.islink(manager_root):
                    raise RuntimeError("manager external runtime root is missing or unsafe")
                if os.path.commonpath((source_runtime_root, manager_root)) == source_runtime_root:
                    if created_manager_root:
                        os.rmdir(manager_root)
                        self._external_runtime_root = None
                    raise ValueError(
                        "manager runtime root must be outside the actor-owned source root"
                    )
                if os.stat(manager_root).st_dev != os.stat(source_runtime_path).st_dev:
                    if created_manager_root:
                        os.rmdir(manager_root)
                        self._external_runtime_root = None
                    raise ValueError(
                        "source and manager runtime roots must be on the same filesystem"
                    )
                manager_runtime_path = os.path.join(
                    manager_root,
                    f"{ownership_token}.{uuid.uuid4().hex}",
                )
                self._external_runtime_adoption_journal[ownership_token] = {
                    "state": "prepared",
                    "result_id": payload.result_id,
                    "child_program_id": payload.child_program_id,
                    "source_path": source_runtime_path,
                    "manager_path": manager_runtime_path,
                }
                try:
                    os.replace(source_runtime_path, manager_runtime_path)
                    renamed = True
                    self._external_runtime_adoption_journal[ownership_token][
                        "state"
                    ] = "renamed"
                except Exception:
                    self._external_runtime_adoption_journal.pop(ownership_token, None)
                    if created_manager_root:
                        try:
                            os.rmdir(manager_root)
                            self._external_runtime_root = None
                        except OSError:
                            pass
                    raise

            handle = AdoptedExternalEvaluation(
                result_id=payload.result_id,
                preparation_id=payload.preparation_id,
                child_program_id=payload.child_program_id,
                runtime_environment_path=manager_runtime_path,
                ownership_token=ownership_token,
            )
            try:
                # An explicit (possibly empty) artifacts entry is the ownership
                # marker used by consume/release to detect registry corruption.
                self._pending_artifacts[payload.child_program_id] = artifacts
                if manager_runtime_path is not None:
                    self._pending_runtime_environments[
                        payload.child_program_id
                    ] = manager_runtime_path
                self._external_evaluations[payload.result_id] = _ExternalEvaluationRecord(
                    handle=handle,
                    metrics=metrics,
                    artifacts_registered=True,
                    runtime_environment_path=manager_runtime_path,
                    source_runtime_environment_path=source_runtime_path,
                    source_runtime_root=source_runtime_root,
                    ownership_token=ownership_token,
                )
                self._external_child_results[payload.child_program_id] = payload.result_id
                self._used_external_child_program_ids.add(payload.child_program_id)
                self._used_external_preparation_ids.add(payload.preparation_id)
                if ownership_token is not None:
                    self._external_runtime_adoption_journal[ownership_token][
                        "state"
                    ] = "registered"
            except Exception as registration_error:
                self._pending_artifacts.pop(payload.child_program_id, None)
                if manager_runtime_path is not None:
                    self._pending_runtime_environments.pop(payload.child_program_id, None)
                self._external_evaluations.pop(payload.result_id, None)
                self._external_child_results.pop(payload.child_program_id, None)
                self._used_external_child_program_ids.discard(payload.child_program_id)
                self._used_external_preparation_ids.discard(payload.preparation_id)
                if renamed and manager_runtime_path is not None:
                    try:
                        os.replace(manager_runtime_path, source_runtime_path)
                    except Exception:
                        logger.exception(
                            "Failed to return uncommitted runtime ownership to source; "
                            "removing manager destination %s",
                            manager_runtime_path,
                        )
                        shutil.rmtree(manager_runtime_path, ignore_errors=True)
                if ownership_token is not None:
                    self._external_runtime_adoption_journal.pop(ownership_token, None)
                if created_manager_root and self._external_runtime_root is not None:
                    try:
                        os.rmdir(self._external_runtime_root)
                        self._external_runtime_root = None
                    except OSError:
                        pass
                raise registration_error
            return handle

    def consume_external_evaluation(
        self,
        handle: AdoptedExternalEvaluation,
    ) -> ConsumedExternalEvaluation:
        """Consume an adopted result and its artifacts exactly once."""
        if not isinstance(handle, AdoptedExternalEvaluation):
            raise TypeError("handle must be an AdoptedExternalEvaluation")
        self._ensure_external_evaluation_state()
        with self._external_evaluation_lock:
            if handle.result_id in self._consumed_external_result_ids:
                raise RuntimeError(
                    f"external result already consumed: {handle.result_id}"
                )
            if handle.result_id in self._released_external_result_ids:
                raise RuntimeError(
                    f"external result was released before consume: {handle.result_id}"
                )
            record = self._external_evaluations.get(handle.result_id)
            if record is None:
                raise KeyError(f"external result is not adopted: {handle.result_id}")
            self._validate_external_handle(handle, record)
            self._validate_external_runtime_journal(record)
            if self._external_child_results.get(handle.child_program_id) != handle.result_id:
                raise RuntimeError("external child/result index is inconsistent")
            if handle.child_program_id not in self._pending_artifacts:
                raise RuntimeError("external artifacts ownership entry is missing")
            if record.runtime_environment_path is not None and (
                self._pending_runtime_environments.get(handle.child_program_id)
                != record.runtime_environment_path
            ):
                raise RuntimeError("external runtime environment registry is inconsistent")

            artifacts = self._pending_artifacts.pop(handle.child_program_id)
            metrics = copy.deepcopy(record.metrics)
            artifacts = copy.deepcopy(artifacts)
            self._external_evaluations.pop(handle.result_id)
            self._external_child_results.pop(handle.child_program_id)
            self._consumed_external_result_ids.add(handle.result_id)
            if record.ownership_token is not None:
                self._external_runtime_adoption_journal[record.ownership_token][
                    "state"
                ] = "consumed"
            return ConsumedExternalEvaluation(
                result_id=handle.result_id,
                preparation_id=handle.preparation_id,
                child_program_id=handle.child_program_id,
                metrics=metrics,
                artifacts=artifacts,
                runtime_environment_path=record.runtime_environment_path,
                ownership_token=record.ownership_token,
            )

    def release_external_evaluation(
        self,
        handle: AdoptedExternalEvaluation,
    ) -> bool:
        """Release an unconsumed adoption; repeated release is a no-op."""
        if not isinstance(handle, AdoptedExternalEvaluation):
            raise TypeError("handle must be an AdoptedExternalEvaluation")
        self._ensure_external_evaluation_state()
        with self._external_evaluation_lock:
            if (
                handle.result_id in self._released_external_result_ids
                or handle.result_id in self._consumed_external_result_ids
            ):
                return False
            record = self._external_evaluations.get(handle.result_id)
            if record is None:
                raise KeyError(f"external result is not adopted: {handle.result_id}")
            self._validate_external_handle(handle, record)
            self._validate_external_runtime_journal(record)
            if self._external_child_results.get(handle.child_program_id) != handle.result_id:
                raise RuntimeError("external child/result index is inconsistent")
            if handle.child_program_id not in self._pending_artifacts:
                raise RuntimeError("external artifacts ownership entry is missing")
            if record.runtime_environment_path is not None and (
                self._pending_runtime_environments.get(handle.child_program_id)
                != record.runtime_environment_path
            ):
                raise RuntimeError("external runtime environment registry is inconsistent")

            if record.runtime_environment_path is not None and os.path.exists(
                record.runtime_environment_path
            ):
                shutil.rmtree(record.runtime_environment_path)
            self._pending_artifacts.pop(handle.child_program_id)
            if record.runtime_environment_path is not None:
                self._pending_runtime_environments.pop(handle.child_program_id)
            self._external_evaluations.pop(handle.result_id)
            self._external_child_results.pop(handle.child_program_id)
            self._released_external_result_ids.add(handle.result_id)
            if record.ownership_token is not None:
                self._external_runtime_adoption_journal[record.ownership_token][
                    "state"
                ] = "released"
            return True

    def _release_unconsumed_external_evaluations(self) -> None:
        self._ensure_external_evaluation_state()
        with self._external_evaluation_lock:
            handles = [record.handle for record in self._external_evaluations.values()]
        for handle in handles:
            try:
                self.release_external_evaluation(handle)
            except Exception:
                logger.exception(
                    "Failed to release external evaluation %s during cleanup",
                    handle.result_id,
                )

    def get_pending_artifacts(self, program_id: str) -> Optional[Dict[str, Any]]:
        """
        Get and clear pending artifacts for a program

        Args:
            program_id: Program ID

        Returns:
            Artifacts dictionary or None if not found
        """
        lock = getattr(self, "_external_evaluation_lock", None)
        if lock is None:
            return self._pending_artifacts.pop(program_id, None)
        with lock:
            return self._pending_artifacts.pop(program_id, None)

    async def _direct_evaluate(
        self, program_path: str
    ) -> Union[Dict[str, float], EvaluationResult]:
        """
        Directly evaluate a program using the evaluation function with timeout

        Args:
            program_path: Path to the program file

        Returns:
            Dictionary of metrics or EvaluationResult with metrics and artifacts

        Raises:
            asyncio.TimeoutError: If evaluation exceeds timeout
            Exception: If evaluation function raises an exception
        """

        # Get the temporary directory from the program path
        temp_dir = os.path.dirname(program_path)

        # Create a coroutine that runs the evaluation function in an executor
        async def run_evaluation():
            cpu_pool = getattr(self, "_cpu_pool", None)
            if cpu_pool is not None:
                return await self._run_on_executor(
                    cpu_pool.evaluate, self.evaluate_function, program_path, temp_dir,
                )
            # Check if the evaluation function accepts temp_dir parameter
            import inspect
            sig = inspect.signature(self.evaluate_function)
            if "temp_dir" in sig.parameters:
                return await self._run_on_executor(self.evaluate_function, program_path, temp_dir)
            else:
                return await self._run_on_executor(self.evaluate_function, program_path)

        # Run the evaluation with timeout - let exceptions bubble up for retry handling
        result = await asyncio.wait_for(
            run_evaluation(), timeout=getattr(self, "execution_watchdog_seconds", self.config.timeout)
        )

        # Return result as-is to be processed by _process_evaluation_result
        # This supports both dict and EvaluationResult returns, just like _cascade_evaluate
        return result

    async def _cascade_evaluate(
        self, program_path: str
    ) -> Union[Dict[str, float], EvaluationResult]:
        """
        Run cascade evaluation with increasingly challenging test cases

        Args:
            program_path: Path to the program file

        Returns:
            Dictionary of metrics or EvaluationResult with metrics and artifacts
        """
        # Import the evaluation module to get cascade functions if they exist
        try:
            # Add the evaluation file's directory to Python path so it can import local modules
            eval_dir = os.path.dirname(os.path.abspath(self.evaluation_file))
            if eval_dir not in sys.path:
                sys.path.insert(0, eval_dir)
                logger.debug(f"Added {eval_dir} to Python path for cascade evaluation")

            spec = importlib.util.spec_from_file_location("evaluation_module", self.evaluation_file)
            if spec is None or spec.loader is None:
                return await self._direct_evaluate(program_path)

            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            # Check if cascade functions exist
            if not hasattr(module, "evaluate_stage1"):
                return await self._direct_evaluate(program_path)

            # Get the temporary directory from the program path
            temp_dir = os.path.dirname(program_path)

            # Run first stage with timeout
            try:

                async def run_stage1():
                    # Check if the evaluation function accepts temp_dir parameter
                    import inspect
                    sig = inspect.signature(module.evaluate_stage1)
                    if "temp_dir" in sig.parameters:
                        return await self._run_on_executor(module.evaluate_stage1, program_path, temp_dir)
                    else:
                        return await self._run_on_executor(module.evaluate_stage1, program_path)

                stage1_result = await asyncio.wait_for(run_stage1(), timeout=self.config.timeout)
                stage1_eval_result = self._process_evaluation_result(stage1_result)
            except asyncio.TimeoutError:
                logger.warning(f"Stage 1 evaluation timed out after {self.config.timeout}s")
                return EvaluationResult(
                    metrics={"stage1_passed": 0.0, "error": 0.0, "timeout": True},
                    artifacts={
                        "failure_stage": "stage1",
                        "timeout": True,
                    },
                )
            except ResourceContainmentFatal:
                raise
            except Exception as e:
                logger.error(f"Error in stage 1 evaluation: {str(e)}")
                # Capture stage 1 failure with enhanced context
                error_context = self._create_cascade_error_context("stage1", e)
                return EvaluationResult(
                    metrics={"stage1_passed": 0.0, "error": 0.0},
                    artifacts={
                        "stderr": str(e),
                        "traceback": traceback.format_exc(),
                        **error_context,
                    },
                )

            # Check threshold
            if not self._passes_threshold(
                stage1_eval_result.metrics, self.config.cascade_thresholds[0]
            ):
                return stage1_eval_result

            # Check if second stage exists
            if not hasattr(module, "evaluate_stage2"):
                return stage1_eval_result

            # Run second stage with timeout
            try:

                async def run_stage2():
                    return await self._run_on_executor(module.evaluate_stage2, program_path)

                stage2_result = await asyncio.wait_for(run_stage2(), timeout=self.config.timeout)
                stage2_eval_result = self._process_evaluation_result(stage2_result)
            except asyncio.TimeoutError:
                logger.warning(f"Stage 2 evaluation timed out after {self.config.timeout}s")
                # Capture stage 2 failure, but keep stage 1 results
                stage1_eval_result.artifacts.update(
                    {
                        "stage2_timeout": True,
                        "failure_stage": "stage2",
                    }
                )
                stage1_eval_result.metrics["stage2_passed"] = 0.0
                stage1_eval_result.metrics["timeout"] = True
                return stage1_eval_result
            except ResourceContainmentFatal:
                raise
            except Exception as e:
                logger.error(f"Error in stage 2 evaluation: {str(e)}")
                # Capture stage 2 failure, but keep stage 1 results
                stage1_eval_result.artifacts.update(
                    {
                        "stage2_stderr": str(e),
                        "stage2_traceback": traceback.format_exc(),
                        "failure_stage": "stage2",
                    }
                )
                stage1_eval_result.metrics["stage2_passed"] = 0.0
                return stage1_eval_result

            # Merge results from stage 1 and 2
            merged_metrics = {}
            # Convert all values to float to avoid type errors
            for name, value in stage1_eval_result.metrics.items():
                if isinstance(value, (int, float)) and name != "error":
                    merged_metrics[name] = float(value)

            for name, value in stage2_eval_result.metrics.items():
                if isinstance(value, (int, float)) and name != "error":
                    merged_metrics[name] = float(value)

            # Merge artifacts
            merged_artifacts = {}
            merged_artifacts.update(stage1_eval_result.artifacts)
            merged_artifacts.update(stage2_eval_result.artifacts)

            merged_result = EvaluationResult(metrics=merged_metrics, artifacts=merged_artifacts)

            # Check threshold for stage 3
            if len(self.config.cascade_thresholds) < 2 or not self._passes_threshold(
                merged_result.metrics, self.config.cascade_thresholds[1]
            ):
                return merged_result

            # Check if third stage exists
            if not hasattr(module, "evaluate_stage3"):
                return merged_result

            # Run third stage with timeout
            try:

                async def run_stage3():
                    return await self._run_on_executor(module.evaluate_stage3, program_path)

                stage3_result = await asyncio.wait_for(run_stage3(), timeout=self.config.timeout)
                stage3_eval_result = self._process_evaluation_result(stage3_result)
            except asyncio.TimeoutError:
                logger.warning(f"Stage 3 evaluation timed out after {self.config.timeout}s")
                # Capture stage 3 failure, but keep previous results
                merged_result.artifacts.update(
                    {
                        "stage3_timeout": True,
                        "failure_stage": "stage3",
                    }
                )
                merged_result.metrics["stage3_passed"] = 0.0
                merged_result.metrics["timeout"] = True
                return merged_result
            except ResourceContainmentFatal:
                raise
            except Exception as e:
                logger.error(f"Error in stage 3 evaluation: {str(e)}")
                # Capture stage 3 failure, but keep previous results
                merged_result.artifacts.update(
                    {
                        "stage3_stderr": str(e),
                        "stage3_traceback": traceback.format_exc(),
                        "failure_stage": "stage3",
                    }
                )
                merged_result.metrics["stage3_passed"] = 0.0
                return merged_result

            # Merge stage 3 results
            for name, value in stage3_eval_result.metrics.items():
                if isinstance(value, (int, float)) and name != "error":
                    merged_result.metrics[name] = float(value)

            merged_result.artifacts.update(stage3_eval_result.artifacts)

            return merged_result

        except ResourceContainmentFatal:
            raise
        except Exception as e:
            logger.error(f"Error in cascade evaluation: {str(e)}")
            # Return proper cascade failure result with enhanced context
            error_context = self._create_cascade_error_context("cascade_setup", e)
            return EvaluationResult(
                metrics={"stage1_passed": 0.0, "error": 0.0},
                artifacts={
                    "stderr": str(e),
                    "traceback": traceback.format_exc(),
                    **error_context,
                },
            )

    async def _llm_evaluate(self, program_code: str, program_id: str = "") -> Dict[str, float]:
        """
        Use LLM to evaluate code quality

        Args:
            program_code: Code to evaluate
            program_id: Optional ID for logging

        Returns:
            Dictionary of metric name to score
        """
        if not self.llm_ensemble:
            return {}

        try:
            # Create prompt for LLM
            prompt = self.prompt_sampler.build_prompt(
                current_program=program_code, template_key="evaluation"
            )

            # Get LLM response
            responses = await self.llm_ensemble.generate_all_with_context(
                prompt["system"], [{"role": "user", "content": prompt["user"]}]
            )

            # Log prompt and response to database
            if self.database and program_id:
                self.database.log_prompt(
                    program_id=program_id,
                    template_key="evaluation",
                    prompt=prompt,
                    responses=responses,
                )

            # Extract JSON from response
            try:
                # Try to find JSON block
                json_pattern = r"```json\n(.*?)\n```"
                import re

                artifacts = {}
                avg_metrics = {}
                for i, response in enumerate(responses):
                    json_match = re.search(json_pattern, response, re.DOTALL)

                    if json_match:
                        json_str = json_match.group(1)
                    else:
                        # Try to extract JSON directly
                        json_str = response
                        # Remove non-JSON parts
                        start_idx = json_str.find("{")
                        end_idx = json_str.rfind("}") + 1
                        if start_idx >= 0 and end_idx > start_idx:
                            json_str = json_str[start_idx:end_idx]

                    # Parse JSON
                    result = json.loads(json_str)

                    # All non-numeric values are artifacts, all numeric values are metrics
                    metrics = {}
                    for key, value in result.items():
                        if not isinstance(value, (int, float)):
                            artifacts[key] = value
                        else:
                            metrics[key] = float(value)

                    # Weight of the model in the ensemble
                    weight = self.llm_ensemble.weights[i] if self.llm_ensemble.weights else 1.0

                    # Average the metrics
                    for name, value in metrics.items():
                        if name in avg_metrics:
                            avg_metrics[name] += value * weight
                        else:
                            avg_metrics[name] = value * weight

                return EvaluationResult(
                    metrics=avg_metrics,
                    artifacts=artifacts,
                )

            except Exception as e:
                logger.warning(f"Error parsing LLM response: {str(e)}")
                return {}

        except Exception as e:
            logger.error(f"Error in LLM evaluation: {str(e)}")
            traceback.print_exc()
            return {}

    def _create_cascade_error_context(self, stage: str, error: Exception) -> dict:
        """
        Create rich error context for cascade failures

        Args:
            stage: The stage where the error occurred
            error: The exception that was raised

        Returns:
            Dictionary with enhanced error context
        """
        import time

        return {
            "failure_stage": stage,
            "error_type": type(error).__name__,
            "error_message": str(error),
            "timestamp": time.time(),
            "cascade_config": self.config.cascade_evaluation,
            "cascade_thresholds": getattr(self.config, "cascade_thresholds", []),
            "timeout_config": self.config.timeout,
            "evaluation_file": self.evaluation_file,
        }

    def _passes_threshold(self, metrics: Dict[str, float], threshold: float) -> bool:
        """
        Check if metrics pass a threshold

        Args:
            metrics: Dictionary of metric name to score
            threshold: Threshold to pass

        Returns:
            True if metrics pass threshold
        """
        if not metrics:
            return False

        # Calculate average score, skipping non-numeric values and 'error' key
        valid_metrics = []
        for name, value in metrics.items():
            # Skip 'error' keys and ensure values are numeric
            if name != "error" and isinstance(value, (int, float)):
                try:
                    valid_metrics.append(float(value))
                except (TypeError, ValueError):
                    logger.warning(f"Skipping non-numeric metric: {name}={value}")
                    continue

        if not valid_metrics:
            return False

        avg_score = sum(valid_metrics) / len(valid_metrics)
        return avg_score >= threshold

    async def evaluate_multiple(
        self,
        programs: List[Tuple[str, str]],
    ) -> List[Dict[str, float]]:
        """
        Evaluate multiple programs in parallel

        Args:
            programs: List of (program_code, program_id) tuples

        Returns:
            List of metric dictionaries
        """
        tasks = [
            self.task_pool.create_task(self.evaluate_program, program_code, program_id)
            for program_code, program_id in programs
        ]

        return await asyncio.gather(*tasks)

    def _collect_runtime_environment(self, temp_dir: str, program_id: str) -> None:
        """Collect regular candidate files without following filesystem links."""
        if not self.config.collect_runtime_environments or not program_id:
            return

        runtime_env_dir = os.path.realpath(tempfile.mkdtemp(prefix=f"runtime_env_{program_id}_"))
        try:
            collected_files = copy_runtime_files(
                temp_dir, runtime_env_dir, self.config.runtime_environment_patterns,
            )
            if collected_files:
                self._pending_runtime_environments[program_id] = runtime_env_dir
                logger.debug("Collected %s runtime files for program %s", collected_files, program_id)
            else:
                shutil.rmtree(runtime_env_dir)
        except Exception as exc:
            logger.warning("Failed to collect runtime environment for program %s: %s", program_id, exc)
            shutil.rmtree(runtime_env_dir, ignore_errors=True)

    def get_pending_runtime_environment(self, program_id: str, clear: bool = False) -> Optional[str]:
        """
        Get pending runtime environment for a program
        
        Args:
            program_id: Program ID
            clear: Whether to clear the entry (default False - changed to preserve environments)
            
        Returns:
            Runtime environment directory path or None if not found
        """
        if clear:
            return self._pending_runtime_environments.pop(program_id, None)
        else:
            return self._pending_runtime_environments.get(program_id, None)

    def prune_runtime_environments(self, keep_program_ids) -> None:
        """Release consumed rollout files while retaining requested programs.

        Call only after result consumers have finished. External verifier
        archives keep their existing ownership lifecycle.
        """
        scope = getattr(self, "_execution_scope", None)
        if (self.config.preserve_temp_directories or self._preserve_runtime_evidence
                or (scope is not None and (scope.cancelled.is_set() or scope.first_failure is not None))
                or not self.wait_for_executor_idle(0)):
            return
        keep = set(keep_program_ids)
        with self._external_evaluation_lock:
            keep.update(self._used_external_child_program_ids)
        removed = 0
        for program_id, directory in list(self._pending_runtime_environments.items()):
            # A concurrent worker failure must still retain the remaining evidence.
            if self._preserve_runtime_evidence or (scope is not None and scope.cancelled.is_set()):
                break
            if program_id in keep:
                continue
            try:
                if os.path.exists(directory):
                    shutil.rmtree(directory)
            except OSError:
                logger.warning("Failed to release runtime environment for %s", program_id, exc_info=True)
                continue
            self._pending_runtime_environments.pop(program_id, None)
            removed += 1
        if removed:
            logger.info("Released %s completed runtime environments; retained %s",
                        removed, len(self._pending_runtime_environments))

    def cleanup_runtime_environments(self) -> None:
        """
        Clean up all pending runtime environment directories
        """
        self._release_unconsumed_external_evaluations()
        logger.info(f"Cleaning up {len(self._pending_runtime_environments)} pending runtime environments")
        
        for program_id, runtime_env_dir in self._pending_runtime_environments.items():
            if os.path.exists(runtime_env_dir):
                try:
                    if not self.config.preserve_temp_directories:
                        shutil.rmtree(runtime_env_dir)
                        logger.debug(f"Cleaned up runtime environment for program {program_id}")
                    else:
                        logger.info(f"Preserving runtime environment for program {program_id}: {runtime_env_dir}")
                except Exception as e:
                    logger.warning(f"Failed to clean up runtime environment for program {program_id}: {e}")
        
        if not self.config.preserve_temp_directories:
            self._pending_runtime_environments.clear()
            manager_root = getattr(self, "_external_runtime_root", None)
            if manager_root and os.path.isdir(manager_root):
                try:
                    os.rmdir(manager_root)
                    self._external_runtime_root = None
                except OSError:
                    logger.warning(
                        "External runtime manager root is not empty after cleanup: %s",
                        manager_root,
                    )
        else:
            logger.info("Preserving all runtime environment references for debugging")

    def list_pending_runtime_environments(self) -> Dict[str, str]:
        """
        List all pending runtime environments for debugging
        
        Returns:
            Dictionary mapping program IDs to runtime environment paths
        """
        return dict(self._pending_runtime_environments)

    def shutdown(self, wait: bool = True) -> None:
        """Release runtime environment state and evaluator executor threads."""
        if self._shutdown_completed_cleanly:
            return
        if not wait:
            # Nonblocking disposal must not enter runtime stat/delete/log I/O,
            # including cache-owner finalizers run later by GC or atexit.
            self._preserve_runtime_evidence = True
        self.begin_shutdown()
        cpu_pool = getattr(self, "_cpu_pool", None)
        if cpu_pool is not None:
            # Stop remote dispatch and prove cleanup before releasing local
            # futures or their shared candidate work directories.
            cpu_pool.close()
        with self._executor_condition:
            executor = self._executor
            self._executor = None
        if executor is not None:
            executor.shutdown(wait=wait, cancel_futures=True)
            with self._executor_condition:
                self._executor_condition.notify_all()
        scope = getattr(self, "_execution_scope", None)
        if (wait and not self._preserve_runtime_evidence
                and (scope is None or scope.first_failure is None)):
            self.cleanup_runtime_environments()
            self._shutdown_completed_cleanly = True
        # After interruption, retain runtime evidence. Deleting shared directories
        # or logging cleanup progress could block on failed storage after
        # execution already stopped.
        writer = getattr(self, "_execution_failure_writer", None)
        if (wait and writer is not None and writer.ident is not None
                and writer is not threading.current_thread()):
            # Give healthy storage a chance to finish before a standalone
            # worker exits, without making diagnostics part of containment.
            writer.join(timeout=2.0)

    def _retain_runtime_evidence(self, failure=None) -> None:
        """Detach trusted cache finalizers without touching their filesystem."""
        self._preserve_runtime_evidence = True
        scope = getattr(self, "_execution_scope", None)
        cache = getattr(scope, "_pancreas_preparation_cache", None)
        if cache is not None:
            if failure is None:
                if self._runtime_preservation_cause is None:
                    self._runtime_preservation_cause = RuntimeError("Evaluation interrupted; retaining runtime evidence")
                failure = self._runtime_preservation_cause
            cache.preserve_for_failure(failure)

    def _abort_cpu_pool(self, reason: str, *, failure=None) -> None:
        # The same owner must stop local isolated work even without an auxiliary
        # CPU pool. Do not use the pool's process-global cancellation flag here.
        scope = getattr(self, "_execution_scope", None)
        first_failure = None
        futures = ()
        if failure is not None or reason != "evaluator_shutdown":
            self._preserve_runtime_evidence = True
        if scope is not None:
            with self._executor_condition:
                self._accepting_evaluations = False
                if failure is not None and scope.first_failure is None:
                    scope.first_failure = failure
                    first_failure = failure
                scope.cancel()
                futures = tuple(self._executor_futures)
                self._executor_condition.notify_all()
        cpu_pool = getattr(self, "_cpu_pool", None)
        if cpu_pool is not None:
            try:
                cpu_pool.abort(reason, failure=scope.first_failure if scope is not None else failure)
            except Exception as exc:
                # Preserve the original typed fatal/cancellation. The normal
                # shutdown path still checks remote process closure. Logging
                # here would put shared filesystem I/O back on the stop path.
                self._cpu_pool_abort_error = exc
                original = scope.first_failure if scope is not None else failure
                if original is not None:
                    original.diagnostics["cpu_pool_abort_error"] = str(exc)[:2000]
        for future in futures:
            future.cancel()
        if self._preserve_runtime_evidence:
            self._retain_runtime_evidence(scope.first_failure if scope is not None else failure)
        if first_failure is not None:
            # One evaluator owns exactly one first-failure writer. It is not an
            # executor future. Drain never waits for it; shutdown only gives it
            # a bounded grace period, since storage can remain blocked.
            directory = self.diagnostics_dir or first_failure.diagnostics.get("control_dir")
            if directory is not None:
                first_failure.diagnostics["failure_record_path"] = str(Path(directory) / "first_failure.json")
            first_failure.diagnostics["failure_record_status"] = "pending"

            def persist():
                try:
                    from openevolve.modular_utils.execution_diagnostics import persist_first_failure

                    path = persist_first_failure(
                        first_failure, directory, context={"evaluation_file": self.evaluation_file},
                    )
                    first_failure.diagnostics["failure_record_status"] = "written" if path else "failed"
                    # Do not use logging here: a blocked Handler.emit holds a
                    # lock that logging.shutdown acquires at interpreter exit,
                    # so even a daemon could prevent the process from exiting.
                except Exception as exc:
                    first_failure.diagnostics["failure_record_error"] = str(exc)[:2000]

            self._execution_failure_writer = threading.Thread(
                target=persist, name="openevolve-evaluation-diagnostics", daemon=True,
            )
            try:
                self._execution_failure_writer.start()
            except Exception as exc:
                first_failure.diagnostics["failure_record_status"] = "failed"
                first_failure.diagnostics["failure_record_error"] = str(exc)[:2000]

    def __del__(self):
        try:
            self.shutdown(wait=False)
        except Exception:
            pass
