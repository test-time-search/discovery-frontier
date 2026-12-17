# Modified from the version distributed with ThetaEvolve for Discovery Frontier.
import asyncio
import ast
import copy
import math
import uuid
import time
import logging
import os
import re
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Tuple, Optional, Union

import numpy as np

from openevolve.config import Config, load_config
from openevolve.database import Program, ProgramDatabase
from openevolve.prompt.sampler import PromptSampler
from openevolve.evaluator import Evaluator
from openevolve.iteration import Result
from openevolve.phased_verifier import (
    AdoptedExternalEvaluation,
    PhasedEvaluationBatch,
    PreparedExternalEvaluation,
    PreparedResponse,
    PreparedTerminalFailure,
)
from openevolve.utils.code_utils import (
    apply_diff,
    extract_diffs,
    format_diff_summary,
    extract_code_language,
    check_code_identical
)
from openevolve.modular_utils.error_constants import ErrorCodes, ErrorMessages
from openevolve.modular_utils.execution_backend import create_execution_backend
from openevolve.modular_utils.resource_containment import (
    ResourceContainmentFatal,
)
from openevolve.modular_utils.score_transform import create_score_transform_config_from_dict
from openevolve.utils.metrics_utils import create_evaluation_metrics
from openevolve.utils.performance_utils import timed_async_operation, timed_operation
from openevolve.evolving_gym.tt_execution_evidence import (
    TTExecutionEvidenceV2Attempt,
    build_canonical_dft_run_evidence,
    build_canonical_puct_run_evidence,
)
from openevolve.evolving_gym.tt_sampler import (
    TTExecutionContext,
    TTStateSampler,
    TTSamplerConfig,
)
from openevolve.evolving_gym.tt_state import TTState
from openevolve.prompt.builder_context import PromptBuilderContext
from openevolve_adapted.examples.ac_inequalities import reference as AC_REFERENCE
from openevolve_adapted.examples.denoising.upstream_source import (
    MAGIC_FUNC as DENOISING_MAGIC_FUNC,
)

# These transport keys are part of the current execution-evidence V2 contract.
_TT_SAMPLER_RESULT_ARTIFACT_KEY = "tt_batch_audit"
_TT_RESULT_METADATA_KEY = "tt_batch_audit_result"
_EXECUTION_TELEMETRY_METRIC_PREFIX = "execution_telemetry_v1_"

logger = logging.getLogger(__name__)

_DENOISING_BUILDER_REF = (
    "openevolve_adapted.examples.denoising.prompt_builder:build_denoising_prompt"
)
_DENOISING_UPSTREAM_INITIAL_SOURCE = "tt_discover_denoising_magic_v2"
_DENOISING_UPSTREAM_INITIAL_MSE = 0.2316
_DENOISING_UPSTREAM_INITIAL_POISSON = 0.0370
_DENOISING_UPSTREAM_INITIAL_VALUE = 0.24
_CIRCLE_BUILDER_REF = (
    "openevolve_adapted.examples.circle_packing.prompt_builder:build_circle_packing_prompt"
)
_ERDOS_BUILDER_REF = (
    "openevolve_adapted.examples.erdos_min_overlap.prompt_builder:build_erdos_prompt"
)
_ERDOS_UPSTREAM_INITIAL_SOURCE = "tt_discover_erdos_initial"
_CIRCLE_TT_PROBLEM_TYPES = {"circle_packing_n26", "circle_packing_n32"}
_CIRCLE_EMPTY_INITIAL_SOURCE = "tt_discover_empty_initial"
_GPU_TT_PROBLEM_TYPES = {"trimul", "mla_decode_nvidia"}
_GPU_UPSTREAM_INITIAL_SOURCE = "tt_discover_gpu_initial"
# GPU task failures use raw_score=None. This sentinel remains only for the
# trimul initial state and invalid local ordering.
_GPU_UPSTREAM_ERROR_RAW_SCORE = -1_000_000.0
_GPU_SCORE_SCALES = {
    "trimul": 1500.0,
    "mla_decode_nvidia": 5000.0,
}
_AHC_TT_PROBLEM_TYPES = {"ahc039", "ahc058"}
_AHC_UPSTREAM_INITIAL_SOURCE = "tt_discover_ahc_initial"
_AHC_REWARD_DIVISORS = {
    "ahc039": 1500.0,
    "ahc058": 1500.0 * 2000.0,
}

_AC1_BUILDER_REF = "openevolve_adapted.examples.ac_inequalities.prompt_builder:build_ac1_prompt"
_AC2_BUILDER_REF = "openevolve_adapted.examples.ac_inequalities.prompt_builder:build_ac2_prompt"

_BUILDER_REF_TO_LANGUAGE = {
    _AC1_BUILDER_REF: "python",
    _AC2_BUILDER_REF: "python",
    _CIRCLE_BUILDER_REF: "python",
    _ERDOS_BUILDER_REF: "python",
    "openevolve_adapted.examples.gpu_mode.prompt_builder:build_trimul_prompt": "python",
    "openevolve_adapted.examples.gpu_mode.prompt_builder:build_mla_decode_prompt": "python",
    _DENOISING_BUILDER_REF: "python",
    "openevolve_adapted.examples.ahc.prompt_builder:build_ahc039_prompt": "cpp",
    "openevolve_adapted.examples.ahc.prompt_builder:build_ahc058_prompt": "cpp",
}

_AC_EVALUATION_WRAPPER = {
    "ac1": {
        "entrypoint": "propose_candidate",
        "renamed_name": "_tt_vendored_evaluate_sequence_ac1",
    },
    "ac2": {
        "entrypoint": "construct_function",
        "renamed_name": "_tt_vendored_evaluate_sequence_ac2",
    },
}


def _last_codeblock_postprocess(
    input_text: str,
    codeblock_seps: List[str],
    *,
    keep_separators: bool = False,
    last_response_strict: bool = True,
) -> str:
    """TTT-discover-compatible extraction of the last fenced code block."""
    languages_pattern = "|".join(map(re.escape, codeblock_seps))
    codeblock_start = f"```({languages_pattern})"
    pattern = re.compile(codeblock_start + r"\n(?!```)(.*?)(?:\n```)?(?=\n```|$)", re.DOTALL)
    matches = list(pattern.finditer(input_text or ""))

    if matches:
        last_match = matches[-1]
        language = last_match.group(1)
        code_content = last_match.group(2).rstrip()
        if not code_content or code_content.strip() == "":
            return "" if last_response_strict else (input_text or "")
        if keep_separators:
            return f"```{language}\n{code_content}\n```"
        return code_content

    return "" if last_response_strict else (input_text or "")


def _is_fenced_code_block(code: str) -> bool:
    stripped = (code or "").strip()
    return stripped.startswith("```") and stripped.endswith("```")


def _response_boundary_lines(response: str) -> Dict[str, Any]:
    lines = (response or "").splitlines()
    return {
        "response_length": len(response or ""),
        "first_line": lines[0][:300] if lines else "",
        "last_line": lines[-1][:300] if lines else "",
    }


def _prompt_safe_metrics(metrics: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    return {
        str(key): value
        for key, value in dict(metrics or {}).items()
        if not str(key).startswith(_EXECUTION_TELEMETRY_METRIC_PREFIX)
    }


class SingleTaskEvolvingGym:
    """
    Evolving gym for single-task RL-style batching.

    Key features
    - Uses asyncio.Semaphore to limit concurrent evaluations;
    - Added concurrent lock and TTL/capacity limits for prompt debug cache to avoid race conditions and memory growth.
    - Evaluation supports timeout (read from config, default 300s).
    - Result return type changed to Optional[Result]
    """

    # Prompt debug cache strategy
    _TEMP_PROMPT_TTL_SEC = 300          # Temporary keys live for 5 minutes
    _PROMPT_CACHE_MAX = 5000            # Max 5000 entries (including temporary + permanent items)

    def __init__(self,
                 initial_program_path: str,
                 evaluation_file: str,
                 config_path: Optional[str] = None,
                 config: Optional[Config] = None,
                 max_concurrent_evaluations: int = 4,
                 log_prompts: bool = True,
                 database_reinit_ratio: float = 0.0,
                 smallest_restart_step: int = 0,
                 largest_restart_step: int = None,
                 add_historical_programs: int = 0,
                 reward_process_type: str = "original_reward",
                 seed: Optional[int] = None,
                 evolving_gym_mode: str = "classic",
                 tt_state_sampler_path: Optional[str] = None,
                 tt_target_metric: Optional[float] = None,
                 tt_optimize_mode: str = "maximize",
                 tt_topk_children: int = 2,
                 tt_max_buffer_size: int = 1000,
                 tt_lineage_blocking: bool = True,
                 tt_batch_size: int = 1,
                 tt_execution_evidence_v2_enabled: bool = False,
                 tt_execution_evidence_model: Optional[str] = None,
                 tt_parent_selector: Optional[str] = None,
                 tt_puct_c: Optional[float] = 1.0,
                 tt_puct_normalization: Optional[str] = None,
                 tt_allocation_type: Optional[str] = None,
                 tt_lineage_weighting: str = "inverse_depth",
                 tt_lc_lambda: Optional[float] = None,
                 tt_allocation_lambda_policy_json: Optional[str] = None,
                 tt_total_rollouts: Optional[int] = None,
                 tt_dft_r_target: Optional[int] = None,
                 tt_dft_frontier_prior_c: float = 0.5,
                 tt_gpu_phased_verifier: bool = False,
                 tt_resume_checkpoint: Optional[str] = None):
        """
        Initialize gym (no I/O or async evaluation; trigger initial evaluation via initialize/create)

        Args:
            initial_program_path: Path to initial program file
            evaluation_file: Path to evaluator file
            config_path: Optional config file path
            config: Optional config object
            max_concurrent_evaluations: Maximum concurrent evaluations allowed
            log_prompts: Whether to log prompt/debug info
            database_reinit_ratio: Database reinit ratio (0.0 disables reinit)
            smallest_restart_step: Minimum steps between reinitializations
            largest_restart_step: Maximum steps between reinitializations (None for infinity)
            add_historical_programs: Number of historical programs to add after reinit
            reward_process_type: Reward processing type (original_reward, rl_normalized_reward, format_reward, validation_reward, improve_reward)
            seed: Random seed for reproducibility (overrides config.random_seed if provided)
            evolving_gym_mode: classic or tt_discover
            tt_state_sampler_path: state sampler file path for tt_discover mode
            tt_target_metric: optional target metric to show in prompt
            tt_optimize_mode: maximize or minimize
            tt_topk_children: max kept children per parent in sampler (0 disables cap)
            tt_max_buffer_size: maximum number of states retained in the TT sampler archive
            tt_lineage_blocking: whether to avoid picking same lineage in batch sampling
        """
        if evolving_gym_mode == "tt_discover" and reward_process_type != "task_reward":
            raise ValueError("TTT-discover requires reward_process_type='task_reward'")

        self._tt_resume_manifest = None
        schedule_period = None
        if tt_resume_checkpoint:
            if evolving_gym_mode != "tt_discover":
                raise ValueError("TT checkpoint resume requires tt_discover mode")
            from slime.utils.tt_checkpoint import file_digest, load_checkpoint_manifest, member_path

            # The launcher verifies the full bundle once before constructing workers.
            self._tt_resume_manifest = load_checkpoint_manifest(
                tt_resume_checkpoint, verify_files=False,
            )
            manifest = self._tt_resume_manifest
            from slime.utils.tt_checkpoint import resume_lambda_period
            schedule_period = resume_lambda_period(manifest, tt_total_rollouts)
            run_root = Path(manifest["run_dir"])
            # Workers verify the small search snapshots, not the model shards again.
            for relative in manifest["search_paths"].values():
                target = member_path(run_root, relative)
                records = {
                    item["path"]: item for item in manifest["files"]
                    if item["path"] == relative or item["path"].startswith(relative + "/")
                }
                present = (
                    {item.relative_to(run_root).as_posix() for item in target.rglob("*") if item.is_file()}
                    if target.is_dir() else {relative}
                )
                if present != set(records):
                    raise ValueError(f"TT checkpoint search file inventory changed: {relative}")
                for name, record in records.items():
                    item = member_path(run_root, name)
                    if (
                        item.is_symlink() or not item.is_file()
                        or item.stat().st_size != record["size_bytes"]
                        or file_digest(item) != record["sha256"]
                    ):
                        raise ValueError(f"TT checkpoint search artifact changed: {name}")

        # Load configuration
        if config is not None:
            self.config = config
        else:
            self.config = load_config(config_path)

        execution_backend = getattr(self.config, "execution_backend", None)
        if execution_backend is not None and not isinstance(execution_backend, Mapping):
            raise TypeError("execution_backend must be a mapping")
        if execution_backend is not None:
            # Validate the complete backend contract once at Gym construction,
            # rather than turning a malformed launch into one low score per child.
            create_execution_backend(dict(execution_backend))
        # The resolved experiment profile supplies the runtime seed. Canonical
        # task YAMLs do not define seed or evaluator concurrency separately.
        if seed is not None:
            self.config.random_seed = seed

        # Load initial program
        self.initial_program_path = initial_program_path
        with open(initial_program_path, 'r', encoding="utf-8") as f:
            self.initial_program_code = f.read()
        if not self.config.language:
            self.config.language = extract_code_language(self.initial_program_code) or "python"

        # Initialize components
        self.prompt_sampler = PromptSampler(self.config.prompt)

        if self.config.random_seed is not None:
            self.config.database.random_seed = self.config.random_seed
        database_config = self.config.database
        if self._tt_resume_manifest is not None:
            # ProgramDatabase.load merges into its container. Start empty and never
            # auto-load an unrelated config.db_path before restoring this checkpoint.
            database_config = copy.deepcopy(database_config)
            database_config.db_path = None
        self.database = ProgramDatabase(database_config)
        if self._tt_resume_manifest is not None:
            database_config.db_path = self.config.database.db_path
        if evolving_gym_mode == "tt_discover":
            self.database.configure_tt_objective(tt_optimize_mode)
        if self._tt_resume_manifest is not None:
            database_snapshot = Path(
                self._tt_resume_manifest["run_dir"],
                self._tt_resume_manifest["search_paths"]["database"],
            )
            self.database.load(str(database_snapshot), trusted_resume=True)
            for program in self.database.programs.values():
                if program.artifact_dir:
                    expected = database_snapshot / "artifacts" / program.id
                    if (
                        Path(program.artifact_dir).resolve() != expected.resolve()
                        or not expected.is_dir()
                        or not any(item.is_file() for item in expected.rglob("*"))
                    ):
                        raise ValueError("TT checkpoint contains an incomplete program artifact reference")

        # Pass reinit_ratio to database
        self.database.reinit_ratio = database_reinit_ratio

        # Set reinitialization step control
        self.database.smallest_restart_step = smallest_restart_step
        self.database.largest_restart_step = largest_restart_step if largest_restart_step is not None else float('inf')
        self.add_historical_programs = add_historical_programs
        self.config.evaluator.parallel_evaluations = max_concurrent_evaluations

        self.evaluator = Evaluator(
            self.config.evaluator,
            evaluation_file,
            database=self.database,
            executor_workers=max_concurrent_evaluations,
            execution_backend_config=execution_backend,
        )

        # Concurrency control
        self.max_concurrent_evaluations = max_concurrent_evaluations
        self._evaluation_semaphore = asyncio.Semaphore(max_concurrent_evaluations)

        # Reward processing configuration
        self.reward_process_type = reward_process_type
        self.evolving_gym_mode = evolving_gym_mode
        self.tt_target_metric = tt_target_metric
        self.tt_optimize_mode = tt_optimize_mode
        self.tt_lineage_blocking = tt_lineage_blocking
        self.tt_batch_size = max(1, int(tt_batch_size))
        self.tt_topk_children = int(tt_topk_children)
        self.tt_max_buffer_size = int(tt_max_buffer_size)
        self.tt_execution_evidence_v2_enabled = bool(
            tt_execution_evidence_v2_enabled
        )
        self.tt_gpu_phased_verifier = bool(tt_gpu_phased_verifier)
        self.tt_execution_evidence_model = tt_execution_evidence_model
        self.tt_parent_selector = tt_parent_selector
        if self.tt_parent_selector == "lc_puct":
            from .parent_selection.quality.puct import PUCT_QUALITY_TRANSFORMS, puct_normalization_from_transform

            if self._tt_resume_manifest is not None:
                manifest = self._tt_resume_manifest
                evidence_path = Path(manifest["run_dir"]) / manifest["search_paths"]["evidence"]
                evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
                quality = next(c for c in evidence["run_evidence"]["components"] if c["kind"] == "quality_model")
                restored_normalization = puct_normalization_from_transform(quality["configuration"]["quality_transform"])
                if tt_puct_normalization is not None and tt_puct_normalization != restored_normalization:
                    raise ValueError("LC-PUCT normalization differs from checkpoint evidence")
                tt_puct_normalization = restored_normalization
            elif tt_puct_normalization is None:
                tt_puct_normalization = "minmax"
            if tt_puct_normalization not in PUCT_QUALITY_TRANSFORMS:
                raise ValueError("LC-PUCT normalization must be rank or minmax")
        elif tt_puct_normalization is not None:
            raise ValueError("PUCT normalization requires LC-PUCT")
        self.tt_puct_normalization = tt_puct_normalization
        self.tt_puct_c = 1.0 if tt_puct_c is None else float(tt_puct_c)
        if not math.isfinite(self.tt_puct_c) or self.tt_puct_c < 0.0:
            raise ValueError("tt_puct_c must be finite and non-negative")
        self.tt_allocation_type = tt_allocation_type
        self.tt_lineage_weighting = tt_lineage_weighting
        self.tt_lc_lambda = None if tt_lc_lambda is None else float(tt_lc_lambda)
        self.tt_allocation_lambda_policy_json = tt_allocation_lambda_policy_json
        self.tt_total_rollouts = (
            None if tt_total_rollouts is None else int(tt_total_rollouts)
        )
        self.tt_dft_r_target = tt_dft_r_target
        self.tt_dft_frontier_prior_c = float(tt_dft_frontier_prior_c)
        self._tt_execution = TTExecutionContext()
        self._tt_execution_evidence_v2: Optional[TTExecutionEvidenceV2Attempt] = None
        self._tt_execution_evidence_v2_state_ledger: Dict[str, Dict[str, Any]] = {}
        self._tt_execution_evidence_v2_insertion_indices: Dict[str, int] = {}
        self._tt_phased_execution_staged = False
        self._tt_phased_commit_activated = False
        self._tt_phased_sampler_selection = None
        self._tt_phased_selection_records: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
        self._tt_phased_evidence_begin: Optional[Dict[str, Any]] = None
        self._tt_evidence_status: Dict[str, Any] = {
            "state": (
                "idle"
                if self.tt_execution_evidence_v2_enabled
                else "disabled"
            ),
            "attempt_uuid": None,
            "reasons": [],
        }

        # Prompt debug data
        self.log_prompts = log_prompts
        self._program_prompts: Optional[Dict[str, dict]] = {} if log_prompts else None
        self._prompts_lock = asyncio.Lock()  # Protect concurrent writes to _program_prompts

        ac_mode = self._ac_builder_mode()
        if self.evolving_gym_mode == "tt_discover" and ac_mode == "ac1" and self.tt_optimize_mode != "minimize":
            raise ValueError("AC1 TTT-discover runs must use --tt-optimize-mode minimize")
        if self.evolving_gym_mode == "tt_discover" and ac_mode == "ac2" and self.tt_optimize_mode != "maximize":
            raise ValueError("AC2 TTT-discover runs must use --tt-optimize-mode maximize")

        # TT sampler (only active in tt_discover mode)
        self._tt_sampler: Optional[TTStateSampler] = None
        if self.evolving_gym_mode == "tt_discover":
            sampler_path = tt_state_sampler_path
            if not sampler_path:
                # Keep sampler next to rollout outputs by default.
                sampler_path = os.path.join(".", "tt_state_sampler.json")
            self._tt_sampler = TTStateSampler(
                TTSamplerConfig(
                    file_path=sampler_path,
                    max_buffer_size=tt_max_buffer_size,
                    puct_c=self.tt_puct_c,
                    puct_normalization=self.tt_puct_normalization,
                    topk_children=tt_topk_children,
                    batch_size=self.tt_batch_size,
                    initial_state_code_source=self._tt_initial_state_code_source(),
                    refresh_initial_hook=self._build_refresh_initial_hook(),
                    parent_selector=self.tt_parent_selector,
                    allocation_type=self.tt_allocation_type,
                    lineage_weighting=self.tt_lineage_weighting,
                    lc_lambda=self.tt_lc_lambda,
                    allocation_lambda_policy=self.tt_allocation_lambda_policy_json,
                    total_rollouts=schedule_period or self.tt_total_rollouts,
                    dft_r_target=self.tt_dft_r_target,
                    dft_frontier_prior_c=self.tt_dft_frontier_prior_c,
                ),
                resume_snapshot_path=(
                    os.path.join(
                        self._tt_resume_manifest["run_dir"],
                        self._tt_resume_manifest["search_paths"]["sampler"],
                    ) if self._tt_resume_manifest is not None else None
                ),
            )
            if schedule_period is not None and self._tt_sampler.selection_policy is not None:
                self._tt_sampler.continuation_horizon = self.tt_total_rollouts
                policy = self._tt_sampler.selection_policy
                self.tt_allocation_lambda_policy_json = json.dumps(
                    policy.semantic_object(), sort_keys=True, separators=(",", ":"))
            if self._tt_resume_manifest is None:
                self._validate_tt_sampler_ledger_linkage()
            elif any(
                not state.program_id or state.program_id not in self.database.programs
                for state in self._tt_sampler.iter_states()
            ):
                # Trusted resume is validation-only: legacy linkage validation also
                # rewrites bootstrap metadata and metrics, which is not a restore.
                raise ValueError("TT checkpoint sampler/archive program linkage is inconsistent")

        output_str = (
            f"Initial program loaded from {initial_program_path}, "
            f"language={self.config.language}, "
            f"max_concurrent_evaluations={max_concurrent_evaluations}, "
            f"evaluator_parallel_evaluations={self.config.evaluator.parallel_evaluations}, "
            f"eval_cpus_per_task={os.environ.get('EVAL_CPUS_PER_TASK', '2')}, "
            f"log_prompts={log_prompts}, "
            f"random_seed={self.config.random_seed}, "
            f"evolving_gym_mode={self.evolving_gym_mode}, "
            f"tt_parent_selector={self.tt_parent_selector}, "
            f"tt_lineage_blocking={self.tt_lineage_blocking}, "
            f"tt_batch_size={self.tt_batch_size}, "
            f"tt_topk_children={tt_topk_children}, "
            f"tt_max_buffer_size={tt_max_buffer_size}, "
            f"tt_execution_evidence_v2_enabled={self.tt_execution_evidence_v2_enabled}"
        )
        # logger.info(output_str)
        print(output_str)

        # Initial evaluation state
        self._initial_program_id = (
            self._tt_sampler._initial_states[0].program_id
            if self._tt_resume_manifest is not None else str(uuid.uuid4())
        )
        self._initialized = self._tt_resume_manifest is not None

        # Optional recorder
        self._recorder = None

        # Initialize score_transform_config for consistent metrics creation
        self.score_transform_config = create_score_transform_config_from_dict(self.config.to_dict())
        print(f"Initialized score_transform_config: {self.score_transform_config.__dict__ if self.score_transform_config else None}")

    # ---------------------------
    # Initialization paths (initial evaluation runs only once)
    # ---------------------------

    @timed_async_operation("Gym Initialize")
    async def initialize(self) -> None:
        """
        Async initialization: perform one-time evaluation of initial program and add to database.
        """
        if self._initialized:
            return

        if self._circle_empty_initial_mode():
            self._initialize_circle_empty_initial()
            self._initialized = True
            return
        if self._gpu_upstream_initial_mode():
            self._initialize_gpu_upstream_initial()
            self._initialized = True
            return
        if self._ahc_upstream_initial_mode():
            self._initialize_ahc_upstream_initial()
            self._initialized = True
            return
        if self._erdos_upstream_initial_mode():
            self._initialize_erdos_upstream_initial()
            self._initialized = True
            return
        if self._denoising_upstream_initial_mode():
            self._initialize_denoising_upstream_initial()
            self._initialized = True
            return

        logger.info("Evaluating initial program during initialization (async)")
        initial_metrics = await self._evaluate_initial_program_async()
        if self.evolving_gym_mode == "tt_discover":
            if self._active_tt_discover_family() is not None and self._ac_builder_mode() is None:
                raise RuntimeError(
                    f"Active TTT-discover family {self._active_tt_discover_family()} "
                    "must use its upstream initial-state path."
                )
            initial_metrics = self._finalize_tt_child_metrics(initial_metrics)
            try:
                initial_correctness = float(initial_metrics.get("correctness", 0.0))
            except (TypeError, ValueError):
                initial_correctness = 0.0
            if initial_correctness <= 0.0 or self._finite_float(initial_metrics.get("raw_score")) is None:
                raise RuntimeError(
                    "Active TTT-discover initial program evaluation failed before sampler initialization"
                )
        initial_artifacts = self.evaluator.get_pending_artifacts(self._initial_program_id) or {}

        initial_program = Program(
            id=self._initial_program_id,
            code=self.initial_program_code,
            language=self.config.language,
            metrics=initial_metrics,
            parent_id=None,
            generation=0,
            iteration_found=0
        )
        self.database.add(initial_program, iteration=0)
        if initial_artifacts:
            self.database.store_artifacts(self._initial_program_id, initial_artifacts)
        self._initialize_tt_sampler_if_needed(initial_program, initial_metrics, initial_artifacts)
        print(
            f"[InitialProgram] Added to database with ID: {self._initial_program_id}, metrics: {initial_metrics}"
        )
        # assert False, "debug stop here"
        self._initialized = True

    def initialize_sync(self) -> None:
        """
        Synchronous initialization: one-time initial evaluation entry point for non-async environments.
        - If current thread already has a running loop, raises RuntimeError to avoid nested event loops.
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            # No running event loop, safe to use asyncio.run
            asyncio.run(self.initialize())
        else:
            # When event loop already exists, synchronous wait causes nesting/deadlock, explicitly error
            raise RuntimeError(
                "initialize_sync() cannot be called when an event loop is running. "
                "Use `await gym.initialize()` instead."
            )

    async def _evaluate_initial_program_async(self) -> Dict:
        """Async helper for initial program evaluation"""
        try:
            # Evaluation timeout (seconds), default 1000
            timeout_s = self._outer_evaluation_timeout_seconds()
            return await asyncio.wait_for(
                self.evaluator.evaluate_program(self.initial_program_code, self._initial_program_id),
                timeout=timeout_s
            )
        except asyncio.TimeoutError:
            if getattr(self.evaluator, "isolated_cpu_execution", False):
                raise ResourceContainmentFatal(
                    "initial_evaluator_outer_timeout",
                    "Initial isolated CPU evaluation exceeded its infrastructure watchdog",
                    diagnostics={"outer_timeout_seconds": timeout_s},
                )
            logger.warning("Initial program evaluation timed out")
            return {}
        except ResourceContainmentFatal:
            raise
        except Exception as e:
            logger.warning(f"Initial program evaluation failed: {e}")
            return {}

    def _outer_evaluation_timeout_seconds(self) -> float:
        if getattr(getattr(self, "evaluator", None), "isolated_cpu_execution", False):
            return self.evaluator.execution_watchdog_seconds + 30.0
        timeout_s = (
            getattr(self.config.evaluator, "timeout_s", None)
            or getattr(self.config.evaluator, "timeout", None)
            or 1000
        )
        return float(timeout_s)

    def _extract_raw_score(self, metrics: Dict[str, Any]) -> float:
        if getattr(self, "evolving_gym_mode", None) == "tt_discover":
            raw_score = self._finite_float((metrics or {}).get("raw_score"))
            if raw_score is None:
                raise ValueError("TT requires a finite explicit raw_score")
            return raw_score
        if not metrics:
            return 0.0
        for key in ("raw_score", "objective_value", "combined_score"):
            value = metrics.get(key)
            if isinstance(value, (int, float)):
                return float(value)
        return 0.0

    def _tt_value(self, raw_score: float) -> float:
        return raw_score if self.tt_optimize_mode == "maximize" else -raw_score

    @staticmethod
    def _finite_float(value: Any) -> Optional[float]:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
            return None
        try:
            out = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return out if math.isfinite(out) else None

    def _ac_builder_mode(self) -> Optional[str]:
        builder_ref = getattr(getattr(self.config, "prompt", None), "builder_ref", None)
        if builder_ref not in {_AC1_BUILDER_REF, _AC2_BUILDER_REF}:
            return None
        mode = AC_REFERENCE.mode_from_problem_type(self._current_problem_type())
        if builder_ref == _AC1_BUILDER_REF and mode == "ac1":
            return mode
        if builder_ref == _AC2_BUILDER_REF and mode == "ac2":
            return mode
        return None

    def _ahc_builder_mode(self) -> Optional[str]:
        config = getattr(self, "config", None)
        prompt = getattr(config, "prompt", None)
        builder_ref = getattr(prompt, "builder_ref", None)
        if builder_ref == "openevolve_adapted.examples.ahc.prompt_builder:build_ahc039_prompt":
            return "ahc039"
        if builder_ref == "openevolve_adapted.examples.ahc.prompt_builder:build_ahc058_prompt":
            return "ahc058"
        return None

    def _denoising_builder_mode(self) -> bool:
        config = getattr(self, "config", None)
        prompt = getattr(config, "prompt", None)
        builder_ref = getattr(prompt, "builder_ref", None)
        return builder_ref == _DENOISING_BUILDER_REF

    def _denoising_upstream_initial_mode(self) -> bool:
        return (
            getattr(self, "evolving_gym_mode", None) == "tt_discover"
            and self._denoising_builder_mode()
            and self._current_problem_type() == "denoising_pancreas"
        )

    def _erdos_builder_mode(self) -> bool:
        config = getattr(self, "config", None)
        prompt = getattr(config, "prompt", None)
        builder_ref = getattr(prompt, "builder_ref", None)
        return builder_ref == _ERDOS_BUILDER_REF and self._current_problem_type() == "erdos_min_overlap"

    def _erdos_upstream_initial_mode(self) -> bool:
        if getattr(self, "evolving_gym_mode", None) != "tt_discover":
            return False
        template_variables = getattr(self.config, "template_variables", {}) or {}
        requested = str(template_variables.get("tt_discover_initial_state", "") or "").lower()
        return requested == "upstream_erdos" and self._erdos_builder_mode()

    def _circle_builder_mode(self) -> bool:
        if getattr(self, "evolving_gym_mode", None) != "tt_discover":
            return False
        config = getattr(self, "config", None)
        prompt = getattr(config, "prompt", None)
        builder_ref = getattr(prompt, "builder_ref", None)
        return (
            builder_ref == _CIRCLE_BUILDER_REF
            and self._current_problem_type() in _CIRCLE_TT_PROBLEM_TYPES
        )

    def _full_codeblock_task(self) -> Optional[str]:
        builder_ref = getattr(self.config.prompt, "builder_ref", None)
        return _BUILDER_REF_TO_LANGUAGE.get(builder_ref)

    def _active_tt_discover_family(self) -> Optional[str]:
        if getattr(self, "evolving_gym_mode", None) != "tt_discover":
            return None
        problem_type = self._current_problem_type()
        try:
            if self._ac_builder_mode() is not None:
                return "ac"
        except AttributeError:
            pass
        if problem_type in {"first_autocorrelation_inequality", "second_autocorrelation_inequality"}:
            return "ac"
        if self._circle_builder_mode() or problem_type in _CIRCLE_TT_PROBLEM_TYPES:
            return "circle"
        if self._denoising_builder_mode() or problem_type == "denoising_pancreas":
            return "denoising"
        if self._erdos_builder_mode() or problem_type == "erdos_min_overlap":
            return "erdos"
        if problem_type in _GPU_TT_PROBLEM_TYPES:
            return "gpu"
        if problem_type in _AHC_TT_PROBLEM_TYPES or self._ahc_builder_mode() is not None:
            return "ahc"
        return None

    def _tt_initial_state_code_source(self) -> str:
        if self._ac_builder_mode():
            return "frozen_ac_reference_template"
        if self._denoising_builder_mode():
            return _DENOISING_UPSTREAM_INITIAL_SOURCE
        if self._circle_empty_initial_mode():
            return _CIRCLE_EMPTY_INITIAL_SOURCE
        if self._gpu_upstream_initial_mode():
            return _GPU_UPSTREAM_INITIAL_SOURCE
        if self._ahc_upstream_initial_mode():
            return _AHC_UPSTREAM_INITIAL_SOURCE
        if self._erdos_upstream_initial_mode():
            return _ERDOS_UPSTREAM_INITIAL_SOURCE
        return "local_program"

    def _build_ac_initial_code(self, ac_mode: str) -> str:
        return AC_REFERENCE.initial_code_for_mode(ac_mode)

    def _build_denoising_evaluation_code(self, child_code: str) -> str:
        """Export predictions and post-run input state for trusted scoring."""
        from openevolve_adapted.examples.denoising.isolated_evaluation import build_candidate_wrapper

        return build_candidate_wrapper(child_code)

    def _build_circle_packing_evaluation_code(self, child_code: str) -> str:
        """Wrap circle builder code so local evaluation matches TTT-discover's entrypoint contract."""
        problem_type = self._current_problem_type() or "Unknown"
        return f'''# Circle-packing TTT-discover evaluation wrapper generated by SingleTaskEvolvingGym.
# The raw model program below is still stored unchanged in Program.code/TTState.
import json as _tt_json
import os as _tt_os
import sys as _tt_sys
import time as _tt_time
import types as _tt_types
import numbers as _tt_numbers

_tt_child_code = {child_code!r}
_tt_problem_type = {problem_type!r}
_tt_program_had_old = "program" in _tt_sys.modules
_tt_program_old = _tt_sys.modules.get("program")
_tt_program = _tt_types.ModuleType("program")
_tt_program.__file__ = _tt_os.path.abspath("program.py")
_tt_program.__package__ = ""

def _tt_to_jsonable_numeric(_tt_value):
    if isinstance(_tt_value, (str, bytes)):
        raise TypeError("string values are not numeric arrays")
    if isinstance(_tt_value, _tt_numbers.Real):
        return float(_tt_value)
    if hasattr(_tt_value, "tolist"):
        return _tt_to_jsonable_numeric(_tt_value.tolist())
    if hasattr(_tt_value, "item"):
        return _tt_to_jsonable_numeric(_tt_value.item())
    if isinstance(_tt_value, (list, tuple)):
        return [_tt_to_jsonable_numeric(_tt_item) for _tt_item in _tt_value]
    raise TypeError(f"unsupported numeric array value: {{type(_tt_value).__name__}}")

def _tt_fail(_tt_kind, _tt_message, _tt_exc=None):
    _tt_marker = f"[CIRCLE_WRAPPER_ERROR] kind={{_tt_kind}} message={{_tt_message}}"
    print(_tt_marker, file=_tt_sys.stderr)
    if _tt_exc is None:
        raise RuntimeError(_tt_marker)
    raise RuntimeError(_tt_marker) from _tt_exc

def _tt_save_circle_current_solution(_tt_data):
    _tt_sanitized = (
        _tt_problem_type.lower()
        .replace("(", "")
        .replace(")", "")
        .replace(",", "_")
        .replace(" ", "_")
    )
    _tt_solutions_dir = _tt_os.path.join(".", f"{{_tt_sanitized}}_search_data")
    _tt_os.makedirs(_tt_solutions_dir, exist_ok=True)
    _tt_timestamp = int(_tt_time.time() * 1000)
    _tt_current_file = _tt_os.path.join(
        _tt_solutions_dir,
        f"solution_current_{{_tt_timestamp}}.json",
    )
    with open(_tt_current_file, "w") as _tt_f:
        _tt_json.dump(_tt_data, _tt_f)
    _tt_search_info = {{
        "timestamp": _tt_timestamp,
        "date": _tt_time.strftime("%Y-%m-%d %H:%M:%S"),
        "problem_type": _tt_problem_type,
        "best_perfect_solution": None,
        "current_solution": {{
            "data": _tt_data,
            "data_file": _tt_current_file,
            "solution_id": f"current_{{_tt_timestamp}}",
        }},
    }}
    _tt_info_file = _tt_os.path.join(_tt_solutions_dir, "search_info.json")
    with open(_tt_info_file, "w") as _tt_f:
        _tt_json.dump(_tt_search_info, _tt_f, indent=2)

try:
    _tt_sys.modules["program"] = _tt_program
    try:
        exec(compile(_tt_child_code, _tt_program.__file__, "exec"), _tt_program.__dict__)
    except Exception as _tt_exc:
        _tt_fail("model_exec_exception", str(_tt_exc), _tt_exc)

    _tt_entrypoint = getattr(_tt_program, "run_packing", None)
    if not callable(_tt_entrypoint):
        _tt_fail("missing_run_packing", "missing required entrypoint: run_packing")

    try:
        _tt_result = _tt_entrypoint()
    except Exception as _tt_exc:
        _tt_fail("entrypoint_exception", str(_tt_exc), _tt_exc)
    if _tt_result is None:
        _tt_fail("none_return", "entrypoint returned None")
    if isinstance(_tt_result, (str, bytes)):
        _tt_fail("string_return", "entrypoint returned a string, expected (centers, radii, sum_radii)")
    if not isinstance(_tt_result, (tuple, list)):
        _tt_fail("wrong_return_arity", "entrypoint returned a non-tuple/list value")
    if len(_tt_result) != 3:
        _tt_fail("wrong_return_arity", "entrypoint must return exactly (centers, radii, sum_radii)")

    _tt_centers, _tt_radii, _tt_sum_radii = _tt_result
    try:
        _tt_centers_list = _tt_to_jsonable_numeric(_tt_centers)
        _tt_radii_list = _tt_to_jsonable_numeric(_tt_radii)
    except Exception as _tt_exc:
        _tt_fail("nonnumeric_solution", "could not serialize centers/radii as numeric arrays", _tt_exc)

    _tt_save_circle_current_solution([_tt_centers_list, _tt_radii_list])
finally:
    if _tt_program_had_old:
        _tt_sys.modules["program"] = _tt_program_old
    else:
        _tt_sys.modules.pop("program", None)
'''

    def _build_ac_initial_construction(self) -> list[float]:
        rng = np.random.default_rng(12345)
        return [rng.random()] * rng.integers(1000, 8000)

    def _refresh_ac_construction(self) -> list[float]:
        rng = np.random.default_rng()
        return [rng.random()] * rng.integers(1000, 8000)

    def _evaluate_ac_construction(self, ac_mode: str, construction: list[float]) -> float:
        return float(AC_REFERENCE.evaluate_sequence_for_mode(ac_mode, construction))

    def _coerce_ac_construction_for_wrapper(self, construction: Any) -> list[float]:
        if construction is None:
            raise ValueError("AC evaluation wrapper requires tt_state.construction")
        if hasattr(construction, "tolist"):
            construction = construction.tolist()
        if isinstance(construction, (str, bytes)):
            raise ValueError("AC construction must be a numeric sequence, not a string")
        try:
            values = list(construction)
        except TypeError as exc:
            raise ValueError("AC construction must be iterable") from exc
        if not values:
            raise ValueError("AC construction must be non-empty")
        try:
            return [float(x) for x in values]
        except Exception as exc:
            raise ValueError("AC construction contains non-numeric values") from exc

    def _lookup_tt_construction(self, tt_context: Optional[Dict[str, Any]]) -> Any:
        if not tt_context:
            return None
        if "construction" in tt_context:
            return tt_context.get("construction")
        state_id = tt_context.get("state_id")
        if state_id and self._tt_sampler is not None:
            state = self._tt_sampler.get_state(str(state_id))
            if state is not None:
                return state.construction
        return None

    def _has_nonempty_construction(self, construction: Any) -> bool:
        if construction is None:
            return False
        if isinstance(construction, (str, bytes)):
            return False
        if hasattr(construction, "__len__"):
            try:
                return len(construction) > 0
            except TypeError:
                return False
        return False

    def _coerce_erdos_construction_for_wrapper(self, construction: Any) -> list[float]:
        if construction is None:
            raise ValueError("Erdos evaluation wrapper requires tt_state.construction")
        if isinstance(construction, (str, bytes)):
            raise ValueError("Erdos construction must be a numeric 1D sequence, not a string")
        try:
            values = np.asarray(construction, dtype=float)
        except Exception as exc:
            raise ValueError("Erdos construction must be numeric") from exc
        if values.ndim != 1:
            raise ValueError(f"Erdos construction must be 1D, got shape {values.shape}")
        if values.size == 0:
            raise ValueError("Erdos construction must be non-empty")
        if not np.all(np.isfinite(values)):
            raise ValueError("Erdos construction contains NaN or inf")
        return [float(x) for x in values.tolist()]

    def _build_erdos_evaluation_code(
        self,
        child_code: str,
        tt_context: Optional[Dict[str, Any]],
    ) -> str:
        """Wrap Erdos builder code so local evaluation calls TTT-discover's run() entrypoint."""
        construction = self._coerce_erdos_construction_for_wrapper(
            self._lookup_tt_construction(tt_context)
        )
        construction_json = json.dumps(construction, allow_nan=False)
        problem_type = self._current_problem_type() or "erdos_min_overlap"

        return f'''# Erdos TTT-discover evaluation wrapper generated by SingleTaskEvolvingGym.
# The raw model program below is still stored unchanged in Program.code/TTState.
import json as _tt_json
import os as _tt_os
import sys as _tt_sys
import time as _tt_time
import types as _tt_types

import numpy as np

_tt_child_code = {child_code!r}
_tt_initial_h_values_json = {construction_json!r}
_tt_problem_type = {problem_type!r}
_tt_program_had_old = "program" in _tt_sys.modules
_tt_program_old = _tt_sys.modules.get("program")
_tt_program = _tt_types.ModuleType("program")
_tt_program.__file__ = _tt_os.path.abspath("program.py")
_tt_program.__package__ = ""

initial_h_values = np.array(_tt_json.loads(_tt_initial_h_values_json), dtype=float)

def _tt_compute_c5(_tt_h_values, _tt_n_points):
    _tt_h_values = np.asarray(_tt_h_values, dtype=float)
    if _tt_h_values.ndim != 1:
        raise ValueError(f"h_values must be 1D array, got shape {{_tt_h_values.shape}}")
    if _tt_h_values.shape[0] != _tt_n_points:
        raise ValueError(f"Expected h shape ({{_tt_n_points}},), got {{_tt_h_values.shape}}")
    _tt_n_points = int(_tt_n_points)
    if not np.all(np.isfinite(_tt_h_values)):
        raise ValueError("h_values contain NaN or inf values")
    if np.any(_tt_h_values < 0) or np.any(_tt_h_values > 1):
        raise ValueError(f"h(x) is not in [0, 1]. Range: [{{_tt_h_values.min()}}, {{_tt_h_values.max()}}]")

    _tt_target_sum = _tt_n_points / 2.0
    _tt_current_sum = np.sum(_tt_h_values)
    if _tt_current_sum == 0:
        raise ValueError("sum(h_values) must be positive")
    if _tt_current_sum != _tt_target_sum:
        _tt_h_values = _tt_h_values * (_tt_target_sum / _tt_current_sum)
        if np.any(_tt_h_values < 0) or np.any(_tt_h_values > 1):
            raise ValueError(f"After normalization, h(x) is not in [0, 1]. Range: [{{_tt_h_values.min()}}, {{_tt_h_values.max()}}]")

    _tt_dx = 2.0 / _tt_n_points
    _tt_correlation = np.correlate(_tt_h_values, 1.0 - _tt_h_values, mode="full") * _tt_dx
    _tt_computed_c5 = float(np.max(_tt_correlation))
    if not np.isfinite(_tt_computed_c5):
        raise ValueError(f"Computed C5 is not finite: {{_tt_computed_c5}}")
    return _tt_computed_c5

def evaluate_erdos_solution(_tt_h_values, _tt_c5_bound, _tt_n_points):
    _tt_c5_bound = float(_tt_c5_bound)
    _tt_computed_c5 = _tt_compute_c5(_tt_h_values, _tt_n_points)
    if not np.isclose(_tt_computed_c5, _tt_c5_bound, atol=1e-4):
        raise ValueError(f"C5 mismatch: reported {{_tt_c5_bound:.6f}}, computed {{_tt_computed_c5:.6f}}")
    return _tt_computed_c5

def _tt_to_1d_float_list(_tt_value, _tt_name):
    if isinstance(_tt_value, (str, bytes)):
        raise TypeError(f"{{_tt_name}} must be numeric, not a string")
    _tt_array = np.asarray(_tt_value, dtype=float)
    if _tt_array.ndim != 1:
        raise TypeError(f"{{_tt_name}} must be a 1D numeric sequence, got shape {{_tt_array.shape}}")
    if _tt_array.size == 0:
        raise TypeError(f"{{_tt_name}} must be non-empty")
    if not np.all(np.isfinite(_tt_array)):
        raise TypeError(f"{{_tt_name}} contains NaN or inf")
    return [float(_tt_item) for _tt_item in _tt_array.tolist()]

def _tt_save_erdos_current_solution(_tt_data):
    _tt_sanitized = (
        _tt_problem_type.lower()
        .replace("(", "")
        .replace(")", "")
        .replace(",", "_")
        .replace(" ", "_")
    )
    _tt_solutions_dir = _tt_os.path.join(".", f"{{_tt_sanitized}}_search_data")
    _tt_os.makedirs(_tt_solutions_dir, exist_ok=True)
    _tt_timestamp = int(_tt_time.time() * 1000)
    _tt_current_file = _tt_os.path.join(
        _tt_solutions_dir,
        f"solution_current_{{_tt_timestamp}}.json",
    )
    with open(_tt_current_file, "w") as _tt_f:
        _tt_json.dump(_tt_data, _tt_f, allow_nan=False)
    _tt_search_info = {{
        "timestamp": _tt_timestamp,
        "date": _tt_time.strftime("%Y-%m-%d %H:%M:%S"),
        "problem_type": _tt_problem_type,
        "best_perfect_solution": None,
        "current_solution": {{
            "data": _tt_data,
            "data_file": _tt_current_file,
            "solution_id": f"current_{{_tt_timestamp}}",
        }},
    }}
    _tt_info_file = _tt_os.path.join(_tt_solutions_dir, "search_info.json")
    with open(_tt_info_file, "w") as _tt_f:
        _tt_json.dump(_tt_search_info, _tt_f, indent=2, allow_nan=False)

try:
    _tt_sys.modules["program"] = _tt_program
    _tt_program.__dict__.update({{
        "np": np,
        "initial_h_values": initial_h_values,
        "evaluate_erdos_solution": evaluate_erdos_solution,
    }})
    exec(compile(_tt_child_code, _tt_program.__file__, "exec"), _tt_program.__dict__)

    _tt_entrypoint = getattr(_tt_program, "run", None)
    if not callable(_tt_entrypoint):
        raise RuntimeError("Erdos evaluation wrapper missing required entrypoint: run")

    _tt_result = _tt_entrypoint()
    if _tt_result is None:
        raise RuntimeError("Erdos evaluation wrapper entrypoint returned None")
    if isinstance(_tt_result, (str, bytes)):
        raise RuntimeError("Erdos evaluation wrapper entrypoint returned a string, expected (h_values, c5_bound, n_points)")
    if not isinstance(_tt_result, (tuple, list)):
        raise RuntimeError("Erdos evaluation wrapper entrypoint returned a non-tuple/list value")
    if len(_tt_result) != 3:
        raise RuntimeError("Erdos evaluation wrapper entrypoint must return exactly (h_values, c5_bound, n_points)")

    _tt_h_values, _tt_c5_bound, _tt_n_points = _tt_result
    try:
        _tt_h_values_list = _tt_to_1d_float_list(_tt_h_values, "h_values")
        _tt_c5_bound_float = float(_tt_c5_bound)
        if len(_tt_h_values_list) != _tt_n_points:
            raise ValueError("n_points must equal the actual h_values length before integer conversion")
        _tt_n_points_int = int(_tt_n_points)
        if not np.isfinite(_tt_c5_bound_float):
            raise TypeError("c5_bound must be finite")
    except Exception as _tt_exc:
        raise RuntimeError("Erdos evaluation wrapper could not serialize returned solution as numeric JSON") from _tt_exc

    _tt_save_erdos_current_solution([
        _tt_h_values_list,
        _tt_c5_bound_float,
        _tt_n_points_int,
    ])
finally:
    if _tt_program_had_old:
        _tt_sys.modules["program"] = _tt_program_old
    else:
        _tt_sys.modules.pop("program", None)
'''

    def _build_ac_evaluation_code(
        self,
        child_code: str,
        tt_context: Optional[Dict[str, Any]],
    ) -> str:
        """Wrap AC builder code so local evaluation matches TTT-discover's entrypoint contract."""
        ac_mode = self._ac_builder_mode()
        if ac_mode is None:
            return child_code

        spec = _AC_EVALUATION_WRAPPER[ac_mode]
        construction = self._coerce_ac_construction_for_wrapper(
            self._lookup_tt_construction(tt_context)
        )
        construction_json = json.dumps(construction, allow_nan=True)
        entrypoint = spec["entrypoint"]
        renamed_name = spec["renamed_name"]
        verifier_source = AC_REFERENCE.verifier_source_for_mode(ac_mode, renamed_name)

        from openevolve.modular_utils.candidate_module import wrap_candidate_module

        module_source = f'''
import json as _tt_json
import numpy as np

_tt_construction_json = {construction_json!r}

{verifier_source}

# Match upstream pre-injection: candidates may replace search helpers or the
# starting construction. The external verifier independently scores the output.
evaluate_sequence = {renamed_name}
evaluate_sequence_1 = evaluate_sequence
height_sequence_1 = np.array(_tt_json.loads(_tt_construction_json), dtype=float)

{child_code}
'''
        invocation = f'''
import json as _tt_json
import numpy as _tt_numpy
from openevolve.modular_utils.file_io_controller import save_search_results as _tt_save_search_results

_tt_entrypoint = getattr(_tt_program, {entrypoint!r}, None)
if not callable(_tt_entrypoint):
    raise RuntimeError("AC evaluation wrapper missing required entrypoint: {entrypoint}")

_tt_sequence = _tt_entrypoint()
if _tt_sequence is None:
    raise RuntimeError("AC evaluation wrapper entrypoint returned None")

if not isinstance(_tt_sequence, list):
    raise RuntimeError("AC evaluation wrapper entrypoint must return a list")
if not _tt_sequence:
    raise RuntimeError("AC evaluation wrapper entrypoint returned an empty list")

for _tt_item in _tt_sequence:
    if isinstance(_tt_item, bool) or not isinstance(_tt_item, (int, float)):
        raise RuntimeError("AC evaluation wrapper entrypoint returned an invalid element type")
    if _tt_numpy.isnan(_tt_item) or _tt_numpy.isinf(_tt_item):
        raise RuntimeError("AC evaluation wrapper entrypoint returned a NaN/Inf element")

_tt_json.dumps(_tt_sequence, allow_nan=True)
_tt_save_search_results(
    best_perfect_solution=None,
    current_solution={{"data": _tt_sequence}},
)
'''
        return (
            "# AC TTT-discover evaluation wrapper generated by SingleTaskEvolvingGym.\n"
            "# Program.code retains the unmodified model source.\n"
            + wrap_candidate_module(module_source, invocation)
        )

    def _build_refresh_initial_hook(self) -> Optional[Callable[[TTState], None]]:
        ac_mode = self._ac_builder_mode()
        if ac_mode is None:
            return None

        def _refresh(state: TTState) -> None:
            construction = self._refresh_ac_construction()
            raw_score = self._evaluate_ac_construction(ac_mode, construction)
            state.construction = construction
            state.raw_score = raw_score
            state.value = -raw_score if ac_mode == "ac1" else raw_score

        return _refresh

    def _current_problem_type(self) -> str:
        config = getattr(self, "config", None)
        template_variables = getattr(config, "template_variables", {}) or {}
        return str(template_variables.get("PROBLEM_TYPE", "") or "")

    def _circle_empty_initial_mode(self) -> bool:
        if getattr(self, "evolving_gym_mode", None) != "tt_discover":
            return False
        template_variables = getattr(self.config, "template_variables", {}) or {}
        requested = str(template_variables.get("tt_discover_initial_state", "") or "").lower()
        return requested == "empty" and self._current_problem_type().startswith("circle_packing")

    def _gpu_upstream_initial_mode(self) -> bool:
        if getattr(self, "evolving_gym_mode", None) != "tt_discover":
            return False
        template_variables = getattr(self.config, "template_variables", {}) or {}
        requested = str(template_variables.get("tt_discover_initial_state", "") or "").lower()
        return requested == "upstream_gpu" and self._current_problem_type() in _GPU_TT_PROBLEM_TYPES

    def _ahc_upstream_initial_mode(self) -> bool:
        if getattr(self, "evolving_gym_mode", None) != "tt_discover":
            return False
        template_variables = getattr(self.config, "template_variables", {}) or {}
        requested = str(template_variables.get("tt_discover_initial_state", "") or "").lower()
        return requested == "upstream_ahc" and self._current_problem_type() in _AHC_TT_PROBLEM_TYPES

    def _current_core_parameters(self) -> Dict[str, Any]:
        core_parameters = self.config.template_variables.get("core_parameters", {}) or {}
        if isinstance(core_parameters, dict):
            return dict(core_parameters)
        return {}

    def _render_tt_prompt_context(self, state: TTState) -> str:
        """Legacy TT context renderer for non-official builder-free tasks."""
        raw = state.raw_score
        direction = "higher" if self.tt_optimize_mode == "maximize" else "lower"
        lines = [
            "",
            "### TT State Context",
            f"- Current best raw score: {raw:.8f}",
            f"- Optimization direction: {direction} is better",
        ]
        if self.tt_target_metric is not None:
            gap = (self.tt_target_metric - raw) if self.tt_optimize_mode == "maximize" else (raw - self.tt_target_metric)
            lines.append(f"- Target: {self.tt_target_metric:.8f} (gap: {gap:.8f})")
        if state.observation:
            obs = state.observation.strip()
            if len(obs) > 800:
                obs = obs[-800:]
            lines.append("- Previous program output:")
            lines.append(obs)
        if state.code:
            lines.append("- Previous accepted program:")
            # Full-codeblock TTT-discover tasks can store upstream-style fenced
            # State.code. Do not nest fences in the legacy context renderer.
            if _is_fenced_code_block(state.code):
                lines.append(state.code)
            else:
                lines.append("```python")
                lines.append(state.code)
                lines.append("```")
        lines.append("### End TT State Context")
        return "\n".join(lines)

    def _extract_tt_construction(self, artifacts: Optional[Dict[str, Any]]) -> Any:
        problem_type = self._current_problem_type()
        if problem_type in _GPU_TT_PROBLEM_TYPES:
            return []
        if problem_type in _AHC_TT_PROBLEM_TYPES:
            return []

        if not isinstance(artifacts, dict):
            return None

        current_solution = artifacts.get("current_solution")
        if not isinstance(current_solution, dict):
            search_info = artifacts.get("search_info")
            if isinstance(search_info, dict):
                current_solution = search_info.get("current_solution")
        if not isinstance(current_solution, dict):
            return None

        solution_data = current_solution.get("data")
        if problem_type == "denoising_pancreas":
            if isinstance(solution_data, (list, tuple)) and len(solution_data) >= 2:
                return []
            return None

        if problem_type in {"first_autocorrelation_inequality", "second_autocorrelation_inequality"}:
            return list(solution_data) if isinstance(solution_data, list) else None

        if problem_type.startswith("circle_packing"):
            if isinstance(solution_data, (list, tuple)) and len(solution_data) == 2:
                return []
            return None

        if problem_type == "erdos_min_overlap":
            if isinstance(solution_data, (list, tuple)) and len(solution_data) >= 1:
                h_values = solution_data[0]
                return list(h_values) if isinstance(h_values, list) else h_values
            return None

        return None

    def _tt_error_metric_kwargs(self) -> Dict[str, Any]:
        # Classic visualizers consume the legacy validity-only error schema.
        # Only TTT-discover mode needs canonical correctness for sampler gating.
        if getattr(self, "evolving_gym_mode", None) == "tt_discover":
            return {"correctness": 0.0, "reward": 0.0, "raw_score": None}
        return {}

    def _tt_parent_initial_raw_score(
        self,
        tt_context: Optional[Dict[str, Any]],
        parent_state: Optional[TTState] = None,
    ) -> Optional[float]:
        if self._active_tt_discover_family() is None:
            return None
        if isinstance(tt_context, dict):
            for key in ("parent_value", "value"):
                if tt_context.get(key) is None:
                    continue
                try:
                    return float(tt_context[key])
                except (TypeError, ValueError):
                    continue
        if parent_state is not None:
            try:
                return float(parent_state.value)
            except (TypeError, ValueError):
                return None
        return None

    def _finalize_tt_child_metrics(self, metrics: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        normalized = dict(metrics or {})
        family = self._active_tt_discover_family()
        if getattr(self, "evolving_gym_mode", None) != "tt_discover":
            return normalized
        # Generic OpenEvolve fitness is neither a TT objective nor its reward.
        normalized.pop("combined_score", None)

        def hard_failure() -> Dict[str, Any]:
            normalized["correctness"] = 0.0
            normalized["reward"] = 0.0
            normalized["raw_score"] = None
            normalized["validity"] = 0.0
            return normalized

        correctness_value = normalized.get("correctness")
        correctness = (
            float(correctness_value)
            if isinstance(correctness_value, (bool, np.bool_))
            else self._finite_float(correctness_value)
        )
        if correctness is None:
            return hard_failure()

        reward = self._finite_float(normalized.get("reward"))
        raw_score = self._finite_float(normalized.get("raw_score"))

        if correctness > 0.0:
            if reward is None or raw_score is None:
                return hard_failure()
            normalized["correctness"] = correctness
            normalized["reward"] = reward
            normalized["raw_score"] = raw_score
            return normalized

        if (
            family == "ahc"
            and bool(normalized.get("ahc_ale_bench_executed"))
            and reward is not None
            and raw_score is not None
        ):
            normalized["correctness"] = 0.0
            normalized["reward"] = reward
            normalized["ahc_executed_raw_score"] = raw_score
            normalized["raw_score"] = None
            return normalized

        return hard_failure()

    def _extract_tt_child_raw_score(self, metrics: Dict[str, Any]) -> Optional[float]:
        if getattr(self, "evolving_gym_mode", None) == "tt_discover":
            return self._finite_float(metrics.get("raw_score"))
        return self._extract_raw_score(metrics)

    def _extract_denoising_metrics(self, artifacts: Optional[Dict[str, Any]]) -> Dict[str, float]:
        if not isinstance(artifacts, dict):
            return {}

        current_solution = artifacts.get("current_solution")
        if not isinstance(current_solution, dict):
            search_info = artifacts.get("search_info")
            if isinstance(search_info, dict):
                current_solution = search_info.get("current_solution")
        if not isinstance(current_solution, dict):
            return {}

        data = current_solution.get("data")
        if not isinstance(data, (list, tuple)) or len(data) < 2:
            return {}
        try:
            return {
                "mse": float(data[0]),
                "poisson": float(data[1]),
            }
        except (TypeError, ValueError):
            return {}

    def _build_prompt_builder_context(
        self,
        parent: Program,
        tt_state: Optional[TTState],
    ) -> PromptBuilderContext:
        current_program = tt_state.code if tt_state is not None and tt_state.code else parent.code
        program_metrics = _prompt_safe_metrics(parent.metrics)
        if tt_state is not None:
            program_metrics.update(
                {
                    "raw_score": tt_state.raw_score,
                    "value": tt_state.value,
                }
            )
        return PromptBuilderContext(
            task=self._current_problem_type(),
            problem_type=self._current_problem_type(),
            core_parameters=self._current_core_parameters(),
            language=self.config.language,
            tt_state=tt_state,
            tt_target_metric=self.tt_target_metric,
            tt_optimize_mode=self.tt_optimize_mode,
            current_program=current_program,
            program_metrics=program_metrics,
            template_variables=dict(self.config.template_variables or {}),
        )

    def _initialize_tt_sampler_if_needed(
        self,
        initial_program: Program,
        initial_metrics: Dict[str, Any],
        initial_artifacts: Optional[Dict[str, Any]] = None,
    ) -> None:
        if self._tt_sampler is None or not self._tt_sampler.is_empty():
            return
        ac_mode = self._ac_builder_mode()
        denoising_mode = self._denoising_builder_mode()
        circle_empty_mode = self._circle_empty_initial_mode()
        initial_states: List[TTState] = []
        for _ in range(self.tt_batch_size):
            timestep = 0
            if ac_mode is not None:
                timestep = -1
                construction = self._build_ac_initial_construction()
                raw_score = self._evaluate_ac_construction(ac_mode, construction)
                code = self._build_ac_initial_code(ac_mode)
                value = -raw_score if ac_mode == "ac1" else raw_score
                observation = ""
                metadata = {
                    "source": "initial_program",
                    "problem_type": self._current_problem_type(),
                }
            elif denoising_mode:
                # TTT-discover hardcodes these independently:
                # DenoisingState(value=0.24, mse=0.2316, poisson=0.0370).
                # Do not derive value from raw_score for the initial denoising state.
                timestep = -1
                raw_score = _DENOISING_UPSTREAM_INITIAL_MSE
                construction = []
                code = DENOISING_MAGIC_FUNC
                value = _DENOISING_UPSTREAM_INITIAL_VALUE
                observation = ""
                metadata = {
                    "source": _DENOISING_UPSTREAM_INITIAL_SOURCE,
                    "problem_type": "denoising_pancreas",
                    "mse": _DENOISING_UPSTREAM_INITIAL_MSE,
                    "poisson": _DENOISING_UPSTREAM_INITIAL_POISSON,
                }
            elif circle_empty_mode:
                raw_score = 0.0
                construction = None
                code = ""
                value = 0.0
                observation = ""
                timestep = -1
                metadata = {
                    "source": "tt_discover_empty_initial",
                    "tt_discover_empty_initial": True,
                    "problem_type": self._current_problem_type(),
                }
            else:
                active_family = self._active_tt_discover_family()
                if active_family is not None:
                    raise RuntimeError(
                        f"Active TTT-discover family {active_family} reached the generic "
                        "initial-state path; configure the upstream initial-state branch."
                    )
                raw_score = self._extract_raw_score(initial_metrics)
                construction = self._extract_tt_construction(initial_artifacts)
                code = initial_program.code
                value = self._tt_value(raw_score)
                observation = (
                    (initial_artifacts or {}).get("program_output", "")
                    if isinstance(initial_artifacts, dict)
                    else ""
                )
                metadata = {
                    "source": "initial_program",
                    "problem_type": self._current_problem_type(),
                }
            initial_states.append(
                TTState(
                    program_id=initial_program.id,
                    parent_state_id=None,
                    timestep=timestep,
                    value=value,
                    raw_score=raw_score,
                    code=code,
                    construction=construction,
                    parent_values=[],
                    observation=observation,
                    metadata=metadata,
                )
            )
        self._tt_sampler.add_initial_states(initial_states, save=True)
        self._validate_tt_sampler_ledger_linkage()

    def _initialize_denoising_upstream_initial(self) -> None:
        if self._tt_sampler is None:
            raise RuntimeError("Denoising TTT-discover upstream initial state requires a TTStateSampler")
        if not self._tt_sampler.is_empty():
            self._validate_tt_sampler_ledger_linkage()
            print("[InitialProgram] Denoising TTT-discover upstream initial state restored from sampler")
            return
        if self.database.programs:
            raise ValueError(
                "Denoising TTT-discover upstream initial state cannot start from a non-empty ProgramDatabase "
                "when sampler JSON is missing or empty. Restore the matching sampler JSON or start from "
                "an empty ledger."
            )

        metrics = {
            "validity": 1.0,
            "correctness": 1.0,
            "raw_score": _DENOISING_UPSTREAM_INITIAL_MSE,
            "reward": 1.0 / _DENOISING_UPSTREAM_INITIAL_MSE,
        }
        synthetic_program = Program(
            id=self._initial_program_id,
            code=DENOISING_MAGIC_FUNC,
            language=self.config.language,
            metrics=metrics,
            parent_id=None,
            generation=0,
            iteration_found=0,
            metadata={
                "source": _DENOISING_UPSTREAM_INITIAL_SOURCE,
                "tt_bootstrap": True,
                "tt_discover_denoising_initial": True,
                "problem_type": "denoising_pancreas",
                "mse": _DENOISING_UPSTREAM_INITIAL_MSE,
                "poisson": _DENOISING_UPSTREAM_INITIAL_POISSON,
            },
        )
        self.database.add(synthetic_program, iteration=0)
        self._initialize_tt_sampler_if_needed(synthetic_program, metrics, {})
        print(
            f"[InitialProgram] Added denoising TTT-discover upstream initial program "
            f"with ID: {self._initial_program_id}, metrics: {metrics}"
        )

    def _build_erdos_upstream_initial_root(self, initial_index: int) -> Tuple[Program, TTState]:
        rng = np.random.default_rng()
        n_points = int(rng.integers(40, 100))
        construction_array = np.ones(n_points, dtype=float) * 0.5
        perturbation = rng.uniform(-0.4, 0.4, n_points)
        perturbation = perturbation - np.mean(perturbation)
        construction_array = construction_array + perturbation
        construction = [float(x) for x in construction_array.tolist()]

        dx = 2.0 / n_points
        correlation = np.correlate(construction_array, 1.0 - construction_array, mode="full") * dx
        c5_bound = float(np.max(correlation))
        program_id = str(uuid.uuid4())
        metadata = {
            "source": _ERDOS_UPSTREAM_INITIAL_SOURCE,
            "tt_discover_erdos_initial": True,
            "tt_discover_initial_unverified": True,
            "problem_type": "erdos_min_overlap",
            "n_points": int(n_points),
            "initial_index": int(initial_index),
        }
        metrics = {
            "validity": 0.0,
            "correctness": 0.0,
            "raw_score": c5_bound,
            "reward": 1.0 / (1e-8 + c5_bound),
        }
        program = Program(
            id=program_id,
            code="",
            language=self.config.language,
            metrics=metrics,
            parent_id=None,
            generation=0,
            iteration_found=0,
            metadata={**metadata, "tt_bootstrap": True},
        )
        state = TTState(
            program_id=program_id,
            parent_state_id=None,
            timestep=-1,
            value=-c5_bound,
            raw_score=c5_bound,
            code="",
            construction=construction,
            parent_values=[],
            observation="",
            metadata=dict(metadata),
        )
        return program, state

    def _initialize_erdos_upstream_initial(self) -> None:
        if self._tt_sampler is None:
            raise RuntimeError("Erdos TTT-discover upstream initial state requires a TTStateSampler")
        if not self._tt_sampler.is_empty():
            self._validate_tt_sampler_ledger_linkage()
            print("[InitialProgram] Erdos TTT-discover upstream initial state restored from sampler")
            return
        if self.database.programs:
            raise ValueError(
                "Erdos TTT-discover upstream initial state cannot start from a non-empty ProgramDatabase "
                "when sampler JSON is missing or empty. Restore the matching sampler JSON or start from "
                "an empty ledger."
            )

        initial_states: List[TTState] = []
        program_ids: List[str] = []
        for initial_index in range(self.tt_batch_size):
            synthetic_program, initial_state = self._build_erdos_upstream_initial_root(initial_index)
            if initial_index == 0:
                self._initial_program_id = synthetic_program.id
            self.database.add(synthetic_program, iteration=0)
            program_ids.append(synthetic_program.id)
            initial_states.append(initial_state)

        self._tt_sampler.add_initial_states(initial_states, save=True)
        self._validate_tt_sampler_ledger_linkage()
        print(
            f"[InitialProgram] Added {len(initial_states)} Erdos TTT-discover upstream initial programs "
            f"with first ID: {self._initial_program_id}, program_ids: {program_ids[:5]}"
        )

    def _initialize_circle_empty_initial(self) -> None:
        if self._tt_sampler is None:
            raise RuntimeError("Circle TTT-discover empty initial state requires a TTStateSampler")
        if not self._tt_sampler.is_empty():
            self._validate_tt_sampler_ledger_linkage()
            print("[InitialProgram] Circle TTT-discover empty initial state restored from sampler")
            return
        if self.database.programs:
            raise ValueError(
                "Circle TTT-discover empty initial state cannot start from a non-empty ProgramDatabase "
                "when sampler JSON is missing or empty. Restore the matching sampler JSON or start from "
                "an empty ledger."
            )

        metrics = {"validity": 0.0, "correctness": 0.0, "raw_score": 0.0, "reward": 0.0}
        synthetic_program = Program(
            id=self._initial_program_id,
            code="",
            language=self.config.language,
            metrics=metrics,
            parent_id=None,
            generation=0,
            iteration_found=0,
            metadata={
                "source": "tt_discover_empty_initial",
                "tt_bootstrap": True,
                "tt_discover_empty_initial": True,
                "problem_type": self._current_problem_type(),
            },
        )
        self.database.add(synthetic_program, iteration=0)
        self._initialize_tt_sampler_if_needed(synthetic_program, metrics, {})
        print(
            f"[InitialProgram] Added circle TTT-discover empty initial program "
            f"with ID: {self._initial_program_id}, metrics: {metrics}"
        )

    def _gpu_upstream_initial_spec(self) -> Dict[str, Any]:
        problem_type = self._current_problem_type()
        if problem_type == "trimul":
            return {
                "code": "",
                "value": _GPU_UPSTREAM_ERROR_RAW_SCORE,
                "raw_score": -_GPU_UPSTREAM_ERROR_RAW_SCORE,
                "validity": 0.0,
                "correctness": 0.0,
                "reward": 0.0,
            }
        if problem_type == "mla_decode_nvidia":
            from openevolve_adapted.examples.gpu_mode.prompt import (
                MLA_DECODE_INITIAL_STATE,
                MLA_DECODE_INITIAL_VALUE,
            )

            value = float(MLA_DECODE_INITIAL_VALUE)
            raw_score = -value
            score_scale = _GPU_SCORE_SCALES[problem_type]
            return {
                "code": MLA_DECODE_INITIAL_STATE,
                "value": value,
                "raw_score": raw_score,
                "validity": 1.0,
                "correctness": 1.0,
                "reward": score_scale / raw_score if raw_score > 0 else 0.0,
            }
        raise ValueError(f"Unsupported gpu_mode initial state problem_type: {problem_type}")

    def _gpu_modal_preflight_enabled(self) -> bool:
        from openevolve_adapted.examples.gpu_mode.modal_preflight import (
            parse_gpu_modal_preflight_flag,
        )

        return parse_gpu_modal_preflight_flag(os.environ.get("TT_GPU_MODAL_PREFLIGHT"))

    def _run_gpu_modal_preflight_if_enabled(self) -> None:
        if not self._gpu_modal_preflight_enabled():
            return
        from openevolve_adapted.examples.gpu_mode.modal_preflight import (
            preflight_gpu_environment,
        )

        problem_type = self._current_problem_type()
        payload = preflight_gpu_environment(problem_type, strict_python=False)
        if payload.get("ok"):
            return
        error_kind = payload.get("error_kind") or "unknown"
        error = payload.get("error") or "GPU Modal preflight failed"
        lookup_status = payload.get("lookup_status") or "unknown"
        app_name = payload.get("app_name") or ""
        function_name = payload.get("function_name") or ""
        raise RuntimeError(
            "GPU Modal preflight failed before synthetic initial-state insertion "
            f"for {problem_type}: error_kind={error_kind}, lookup_status={lookup_status}, "
            f"app_name={app_name}, function_name={function_name}, error={error}"
        )

    def _run_gpu_verifier_preflight_before_initial_insert(self) -> None:
        from openevolve_adapted.examples.gpu_mode.backend_config import (
            LOCAL_BACKEND,
            reject_modal_preflight_for_local,
            resolve_gpu_verifier_backend,
            resolve_training_gpu_target_id,
            resolve_training_worker_timeout_seconds,
        )

        backend = resolve_gpu_verifier_backend()
        reject_modal_preflight_for_local(backend)
        problem_type = self._current_problem_type()
        template_variables = getattr(self.config, "template_variables", {}) or {}
        target_id, gpu_target_source = resolve_training_gpu_target_id(
            problem_type,
            template_variables,
            backend=backend,
        )
        if backend == LOCAL_BACKEND:
            timeout_seconds = resolve_training_worker_timeout_seconds()
            if getattr(self, "tt_gpu_phased_verifier", False):
                # The phased verifier pool owns the local verifier devices and
                # runs its own worker preflight after rollout-model teardown.
                # Initialization must still validate every non-device setting
                # above, but the legacy per-evaluation CUDA policy is inapplicable.
                return

            from openevolve_adapted.examples.gpu_mode.backend_config import (
                resolve_training_cuda_visible_devices,
            )
            from openevolve_adapted.examples.gpu_mode.local_backend import preflight_local_environment

            cuda_visible_devices = resolve_training_cuda_visible_devices()
            payload = preflight_local_environment(
                problem_type,
                cuda_visible_devices=cuda_visible_devices,
                timeout_seconds=timeout_seconds,
                target_id=target_id,
                gpu_target_source=gpu_target_source,
            )
            environment = payload.get("environment") or {}
            if payload.get("status") == "preflight_ok" and environment.get("gpu_type_match"):
                return
            raise RuntimeError(
                "GPU local verifier preflight failed before synthetic initial-state insertion "
                f"for {problem_type}: status={payload.get('status')}, "
                f"gpu_type_match={environment.get('gpu_type_match')}, "
                f"message={payload.get('message')}"
            )

        from openevolve_adapted.examples.gpu_mode.modal_preflight import preflight_gpu_environment

        payload = preflight_gpu_environment(problem_type, strict_python=False)
        if payload.get("ok"):
            return
        error_kind = payload.get("error_kind") or "unknown"
        error = payload.get("error") or "GPU Modal preflight failed"
        lookup_status = payload.get("lookup_status") or "unknown"
        app_name = payload.get("app_name") or ""
        function_name = payload.get("function_name") or ""
        raise RuntimeError(
            "GPU Modal preflight failed before synthetic initial-state insertion "
            f"for {problem_type}: error_kind={error_kind}, lookup_status={lookup_status}, "
            f"app_name={app_name}, function_name={function_name}, error={error}"
        )

    def _initialize_gpu_upstream_initial(self) -> None:
        if self._tt_sampler is None:
            raise RuntimeError("gpu_mode TTT-discover upstream initial state requires a TTStateSampler")
        if not self._tt_sampler.is_empty():
            self._validate_tt_sampler_ledger_linkage()
            self._run_gpu_verifier_preflight_before_initial_insert()
            print("[InitialProgram] gpu_mode TTT-discover upstream initial state restored from sampler")
            return
        if self.database.programs:
            raise ValueError(
                "gpu_mode TTT-discover upstream initial state cannot start from a non-empty ProgramDatabase "
                "when sampler JSON is missing or empty. Restore the matching sampler JSON or start from "
                "an empty ledger."
            )
        self._run_gpu_verifier_preflight_before_initial_insert()

        spec = self._gpu_upstream_initial_spec()
        metrics = {key: spec[key] for key in ("validity", "correctness", "raw_score", "reward")}
        synthetic_program = Program(
            id=self._initial_program_id,
            code=spec["code"],
            language=self.config.language,
            metrics=metrics,
            parent_id=None,
            generation=0,
            iteration_found=0,
            metadata={
                "source": _GPU_UPSTREAM_INITIAL_SOURCE,
                "tt_bootstrap": True,
                "tt_discover_gpu_initial": True,
                "problem_type": self._current_problem_type(),
            },
        )
        self.database.add(synthetic_program, iteration=0)

        initial_states: List[TTState] = []
        for _ in range(self.tt_batch_size):
            initial_states.append(
                TTState(
                    program_id=synthetic_program.id,
                    parent_state_id=None,
                    timestep=-1,
                    value=spec["value"],
                    raw_score=spec["raw_score"],
                    code=spec["code"],
                    construction=None,
                    parent_values=[],
                    observation="",
                    metadata={
                        "source": _GPU_UPSTREAM_INITIAL_SOURCE,
                        "tt_discover_gpu_initial": True,
                        "problem_type": self._current_problem_type(),
                    },
                )
            )
        self._tt_sampler.add_initial_states(initial_states, save=True)
        self._validate_tt_sampler_ledger_linkage()
        print(
            f"[InitialProgram] Added gpu_mode TTT-discover upstream initial program "
            f"with ID: {self._initial_program_id}, metrics: {metrics}"
        )

    def _ahc_upstream_initial_spec(self) -> Dict[str, Any]:
        problem_type = self._current_problem_type()
        if problem_type == "ahc039":
            from openevolve_adapted.examples.ahc.prompt import AHC039_BEST_CODE, AHC039_BEST_CODE_VALUE

            value = float(AHC039_BEST_CODE_VALUE)
            return {
                "code": AHC039_BEST_CODE,
                "value": value,
                "raw_score": value,
                "reward": value / _AHC_REWARD_DIVISORS[problem_type],
            }
        if problem_type == "ahc058":
            return {
                "code": "",
                "value": 0.0,
                "raw_score": 0.0,
                "reward": 0.0,
            }
        raise ValueError(f"Unsupported AHC initial state problem_type: {problem_type}")

    def _initialize_ahc_upstream_initial(self) -> None:
        if self._tt_sampler is None:
            raise RuntimeError("AHC TTT-discover upstream initial state requires a TTStateSampler")
        if not self._tt_sampler.is_empty():
            self._validate_tt_sampler_ledger_linkage()
            print("[InitialProgram] AHC TTT-discover upstream initial state restored from sampler")
            return
        if self.database.programs:
            raise ValueError(
                "AHC TTT-discover upstream initial state cannot start from a non-empty ProgramDatabase "
                "when sampler JSON is missing or empty. Restore the matching sampler JSON or start from "
                "an empty ledger."
            )

        spec = self._ahc_upstream_initial_spec()
        metrics = {
            "validity": 0.0,
            "correctness": 0.0,
            "raw_score": spec["raw_score"],
            "reward": spec["reward"],
        }
        synthetic_program = Program(
            id=self._initial_program_id,
            code=spec["code"],
            language=self.config.language,
            metrics=metrics,
            parent_id=None,
            generation=0,
            iteration_found=0,
            metadata={
                "source": _AHC_UPSTREAM_INITIAL_SOURCE,
                "tt_bootstrap": True,
                "tt_discover_ahc_initial": True,
                "problem_type": self._current_problem_type(),
            },
        )
        self.database.add(synthetic_program, iteration=0)

        initial_states: List[TTState] = []
        for _ in range(self.tt_batch_size):
            initial_states.append(
                TTState(
                    program_id=synthetic_program.id,
                    parent_state_id=None,
                    timestep=-1,
                    value=spec["value"],
                    raw_score=spec["raw_score"],
                    code=spec["code"],
                    construction=None,
                    parent_values=[],
                    observation="",
                    metadata={
                        "source": _AHC_UPSTREAM_INITIAL_SOURCE,
                        "tt_discover_ahc_initial": True,
                        "problem_type": self._current_problem_type(),
                    },
                )
            )
        self._tt_sampler.add_initial_states(initial_states, save=True)
        self._validate_tt_sampler_ledger_linkage()
        print(
            f"[InitialProgram] Added AHC TTT-discover upstream initial program "
            f"with ID: {self._initial_program_id}, metrics: {metrics}"
        )

    def _validate_tt_sampler_ledger_linkage(self) -> None:
        if self._tt_sampler is None:
            return
        states = self._tt_sampler.iter_states()
        if not states:
            return
        state_ids = {state.id for state in states}
        if not hasattr(self, "database") or self.database is None or not hasattr(self.database, "programs"):
            raise RuntimeError("database must be loaded before validating TT sampler linkage")
        programs = self.database.programs or {}
        # Old saved ledgers identify reference seeds with these existing flags.
        # Mark them in memory; their reference scores must not become measured best.
        reference_flags = (
            "tt_discover_denoising_initial", "tt_discover_erdos_initial",
            "tt_discover_empty_initial", "tt_discover_gpu_initial",
            "tt_discover_ahc_initial",
        )
        for program in programs.values():
            if any(program.metadata.get(key) is True for key in reference_flags):
                program.metadata["tt_bootstrap"] = True
            program.metrics.pop("combined_score", None)
        missing = sorted(
            {
                state.program_id
                for state in states
                if state.program_id and state.program_id not in programs
            }
        )
        empty_ids = [state.id for state in states if not state.program_id]
        missing_parents = sorted(
            {
                str(state.parent_state_id)
                for state in states
                if state.parent_state_id and state.parent_state_id not in state_ids
            }
        )
        if missing_parents:
            logger.info(
                "TT sampler contains retained states whose parent_state_id was pruned; "
                "historical lineage snapshots will be used. missing_parent_states=%s sampler_path=%s",
                missing_parents[:5],
                getattr(getattr(self._tt_sampler, "cfg", None), "file_path", None),
            )
        if missing or empty_ids:
            logger.debug(
                "Full TT sampler/ledger mismatch: missing_programs=%s empty_program_states=%s sampler_path=%s",
                missing,
                empty_ids,
                getattr(getattr(self._tt_sampler, "cfg", None), "file_path", None),
            )
            details = []
            if missing:
                details.append(f"missing ledger programs={missing[:5]}")
            if empty_ids:
                details.append(f"states without program_id={empty_ids[:5]}")
            raise ValueError(
                "Incompatible TT sampler/ProgramDatabase checkpoint: "
                + "; ".join(details)
                + ". TT buffer is the parent-selection source of truth; "
                "rerun from a fresh sampler JSON or perform an explicit migration."
            )

    def _tt_execution_manager(self) -> TTExecutionContext:
        manager = getattr(self, "_tt_execution", None)
        if manager is None:
            manager = TTExecutionContext()
            self._tt_execution = manager
        return manager

    def _set_tt_evidence_status(
        self,
        state: str,
        *,
        attempt_uuid: Optional[str] = None,
        reason: Optional[str] = None,
    ) -> None:
        status = getattr(self, "_tt_evidence_status", None)
        if not isinstance(status, dict) or state in {"recording", "disabled"}:
            status = {"state": state, "attempt_uuid": attempt_uuid, "reasons": []}
            self._tt_evidence_status = status
        else:
            status["state"] = state
            if attempt_uuid is not None:
                status["attempt_uuid"] = attempt_uuid
        if reason and reason not in status["reasons"]:
            status["reasons"].append(reason)

    def tt_evidence_status(self) -> Dict[str, Any]:
        status = getattr(self, "_tt_evidence_status", None)
        if not isinstance(status, dict):
            return {"state": "unknown", "attempt_uuid": None, "reasons": []}
        return {
            "state": status.get("state"),
            "attempt_uuid": status.get("attempt_uuid"),
            "reasons": list(status.get("reasons") or []),
        }

    def _mark_tt_execution_evidence_v2_incomplete(
        self,
        reason: str,
        *,
        error: Optional[BaseException] = None,
    ) -> None:
        if not getattr(self, "tt_execution_evidence_v2_enabled", False):
            return
        session = getattr(self, "_tt_execution_evidence_v2", None)
        attempt_uuid = (
            getattr(session, "attempt_id", None)
            or SingleTaskEvolvingGym._tt_execution_manager(self).execution_attempt_uuid
        )
        if session is not None and not session.finalized:
            try:
                session.mark_incomplete(reason)
            except Exception:
                logger.exception(
                    "TT execution-evidence v2 failed while finalizing incomplete artifact"
                )
        self._tt_execution_evidence_v2 = None
        SingleTaskEvolvingGym._set_tt_evidence_status(
            self,
            "incomplete",
            attempt_uuid=attempt_uuid,
            reason=reason,
        )
        if error is not None:
            logger.error(
                "TT execution-evidence v2 became incomplete; execution continues: %s: %s",
                type(error).__name__,
                error,
            )

    def _begin_tt_execution_evidence_v2(
        self,
        *,
        output_root: Optional[str],
        run_id: Optional[str],
    ) -> None:
        if not getattr(self, "tt_execution_evidence_v2_enabled", False):
            return
        execution = SingleTaskEvolvingGym._tt_execution_manager(self)
        if not output_root:
            raise ValueError("execution-evidence v2 requires an output root")
        if self._tt_sampler is None:
            raise ValueError("execution-evidence v2 requires an active TT sampler")
        parent_selector = getattr(self, "tt_parent_selector", None)
        if parent_selector not in {
            "dft",
            "puct_no_lineage",
            "puct_hard_lineage",
            "lc_puct",
        }:
            raise ValueError(
                "execution-evidence v2 requires a supported canonical selector"
            )
        total_rollouts = getattr(self, "tt_total_rollouts", None)
        if type(total_rollouts) is not int or total_rollouts <= 0:
            raise ValueError("execution-evidence v2 requires a positive rollout horizon")
        attempt_id = execution.execution_attempt_uuid
        rollout_id = execution.rollout_id
        if not isinstance(attempt_id, str) or not isinstance(rollout_id, int):
            raise RuntimeError("execution context is incomplete before v2 sink begin")
        sampler_cfg = self._tt_sampler.cfg
        sampler_manifest = self._tt_sampler.execution_evidence_fresh_only_manifest_fields()
        database_manifest = self._tt_database_manifest_fields()
        common_run_arguments = dict(
            run_id=run_id or "unknown_run",
            task_id=self._current_problem_type() or "unknown_task",
            total_rollouts=total_rollouts,
            parent_batch_size=int(execution.requested_parent_batch_size or self.tt_batch_size),
            family=self._active_tt_discover_family(),
            profile=self._current_problem_type() or None,
            target_metric=getattr(self, "tt_target_metric", None),
            raw_score_source=(
                "evaluator_metrics.raw_score"
                if self._active_tt_discover_family() is not None
                else "configured_target_metric_or_objective"
            ),
            optimize_direction=str(getattr(self, "tt_optimize_mode", "maximize")),
            baseline_semantics="tt_discover_sampler_equivalent",
            model=getattr(self, "tt_execution_evidence_model", None),
            provenance={
                "repo_git_hash": os.environ.get("TT_RUN_GIT_HASH") or "unknown",
                "launch_run_id": os.environ.get("TT_LAUNCH_RUN_ID"),
                "launch_family": os.environ.get("TT_LAUNCH_FAMILY"),
                "launch_repo_revision": os.environ.get("TT_LAUNCH_REPO_REVISION"),
                "launch_spec_hash": os.environ.get("TT_LAUNCH_SPEC_HASH"),
                "launch_payload_hash": os.environ.get("TT_LAUNCH_PAYLOAD_HASH"),
                "launch_train_argv_hash": os.environ.get(
                    "TT_LAUNCH_TRAIN_ARGV_HASH"
                ),
                "evaluation_execution_backend": copy.deepcopy(
                    getattr(self.config, "execution_backend", None)
                ),
                "schema_source": "neutral_runtime_context",
            },
            topk_children=int(sampler_cfg.topk_children),
            max_buffer_size=int(sampler_cfg.max_buffer_size),
            resume_sampler_state_loaded=bool(
                sampler_manifest["resume_sampler_state_loaded"]
            ),
            load_time_topk_drop_count=int(
                sampler_manifest["load_time_topk_drop_count"]
            ),
            load_time_global_trim_drop_count=int(
                sampler_manifest["load_time_global_trim_drop_count"]
            ),
            database_migration_enabled=bool(
                database_manifest["database_migration_enabled"]
            ),
            database_migration_rate=float(
                database_manifest["database_migration_rate"]
            ),
            database_migration_interval=int(
                database_manifest["database_migration_interval"]
            ),
            database_num_islands=int(database_manifest["database_num_islands"]),
        )
        if parent_selector == "dft":
            run = build_canonical_dft_run_evidence(
                **common_run_arguments,
                allocation_type=str(
                    getattr(self, "tt_allocation_type", None) or "ranked_topk"
                ),
                dft_r_target=int(getattr(self, "tt_dft_r_target", 0) or 0),
                frontier_prior_c=float(sampler_cfg.dft_frontier_prior_c),
                lc_lambda=getattr(self, "tt_lc_lambda", None),
                lineage_weighting=sampler_cfg.lineage_weighting,
                lambda_policy_json=getattr(
                    self,
                    "tt_allocation_lambda_policy_json",
                    None,
                ),
                lineage_blocking=bool(self._effective_tt_lineage_blocking()),
            )
        else:
            run = build_canonical_puct_run_evidence(
                **common_run_arguments,
                parent_selector=str(parent_selector),
                puct_c=float(sampler_cfg.puct_c),
                **({
                    "lambda_policy_json": self.tt_allocation_lambda_policy_json,
                    "lineage_weighting": sampler_cfg.lineage_weighting,
                    "puct_normalization": sampler_cfg.puct_normalization,
                } if parent_selector == "lc_puct" else {}),
            )
        restored_run = getattr(self, "_tt_resume_run_evidence", None)
        if restored_run is not None:
            from .execution_evidence import _encode_json_value

            extending = run.total_rollouts > restored_run.total_rollouts

            def stable_run_identity(value):
                identity = _encode_json_value(value)
                identity.pop("provenance", None)
                identity.pop("started_at_unix_s", None)
                identity["configuration"].pop("resume_sampler_state_loaded", None)
                for component in identity["components"]:
                    cfg = component["configuration"]
                    cfg.pop("resume_sampler_state_loaded", None)
                    if extending and cfg.get("lambda_policy_json"):
                        policy = json.loads(cfg["lambda_policy_json"])
                        period = policy.pop("period", restored_run.total_rollouts)
                        expected = (self._tt_resume_manifest["origin_payload"].get("resume") or {}).get(
                            "lambda_period", restored_run.total_rollouts)
                        if period != expected:
                            raise ValueError("continuation changed the original lambda period")
                        cfg["lambda_policy_json"] = json.dumps(policy, sort_keys=True, separators=(",", ":"))
                if extending:
                    identity["total_rollouts"] = restored_run.total_rollouts
                return identity

            if stable_run_identity(run) != stable_run_identity(restored_run):
                raise ValueError("resumed evidence changes logical run identity or selector semantics")
            # The committed launch describes the logical run; this invocation's
            # recovery details are emitted on each attempt below.
            if extending:
                from dataclasses import replace
                from .execution_evidence_registry import run_identity_sha256
                prefixes = list(restored_run.provenance.get("checkpoint_prefixes", []))
                prefixes.append([restored_run.total_rollouts, run_identity_sha256(restored_run)])
                run = replace(run, provenance={**run.provenance, "checkpoint_prefixes": prefixes})
                self._tt_resume_run_evidence = run
            else:
                run = restored_run
        artifact_root = TTExecutionEvidenceV2Attempt.artifact_path(
            output_root,
            rollout_id,
            attempt_id,
        )
        self._tt_execution_evidence_v2 = TTExecutionEvidenceV2Attempt(
            artifact_root=artifact_root,
            run=run,
            attempt_id=attempt_id,
            rollout_id=rollout_id,
            invocation_id=os.environ.get("TT_LAUNCH_RUN_ID") or f"{run_id or 'unknown_run'}:{rollout_id}:{attempt_id}",
            expected_rollouts_per_parent=int(execution.expected_rollouts_per_parent or 0),
            requested_parent_batch_size=int(execution.requested_parent_batch_size or 0),
            state_ledger=self._tt_execution_evidence_v2_state_ledger,
            insertion_indices=self._tt_execution_evidence_v2_insertion_indices,
            resume_provenance=getattr(self, "_tt_resume_evidence_provenance", None),
        )
        SingleTaskEvolvingGym._set_tt_evidence_status(
            self,
            "recording",
            attempt_uuid=attempt_id,
        )

    def _record_tt_execution_evidence_v2_selection(
        self,
        execution_context: Mapping[str, Any],
        snapshot: Mapping[str, Any],
    ) -> None:
        session = getattr(self, "_tt_execution_evidence_v2", None)
        if session is None or self._tt_sampler is None:
            return
        try:
            session.record_selection(
                execution_context=execution_context,
                snapshot=snapshot,
                state_rows=self._tt_sampler.execution_state_snapshot(),
            )
        except Exception as exc:
            SingleTaskEvolvingGym._mark_tt_execution_evidence_v2_incomplete(
                self,
                "selection_recording_failed",
                error=exc,
            )

    def _record_tt_execution_evidence_v2_selection_status(
        self,
        parent_selection_id: Optional[str],
        status: str,
        reason: Optional[str] = None,
    ) -> None:
        session = getattr(self, "_tt_execution_evidence_v2", None)
        if session is None:
            return
        try:
            session.record_parent_selection_status(parent_selection_id, status, reason)
        except Exception as exc:
            SingleTaskEvolvingGym._mark_tt_execution_evidence_v2_incomplete(
                self,
                "selection_status_recording_failed",
                error=exc,
            )

    def _record_tt_execution_evidence_v2_child(
        self,
        *,
        tt_context: Optional[Mapping[str, Any]],
        child_program_id: Optional[str],
        child_metrics: Mapping[str, Any],
        outcome: Optional[str],
        generated_state_id: Optional[str],
        evaluation_status: str,
        infrastructure_status: str,
        error_type: Optional[str],
        generated_state: Optional[TTState] = None,
        proposed_state: Optional[TTState] = None,
        infra_error_phase: Optional[str] = None,
        timeout: Optional[bool] = None,
        update_status: Optional[str] = None,
        rejection_reason: Optional[str] = None,
        entered_parent_buffer: Optional[bool] = None,
    ) -> None:
        if not isinstance(tt_context, Mapping):
            return
        execution = SingleTaskEvolvingGym._tt_execution_manager(self)
        if not execution.claim_child_outcome(tt_context.get("child_attempt_id")):
            return
        session = getattr(self, "_tt_execution_evidence_v2", None)
        if session is None or self._tt_sampler is None:
            return
        try:
            session.record_child(
                tt_context=tt_context,
                child_program_id=child_program_id,
                child_metrics=child_metrics,
                outcome=outcome,
                generated_state_id=generated_state_id,
                evaluation_status=evaluation_status,
                infrastructure_status=infrastructure_status,
                error_type=error_type,
                # Ordinary outcomes only introduce this child's facts. A failed
                # sampler mutation may have inserted a state before recording
                # its provenance, so retain the full check for that failure.
                state_rows=(
                    self._tt_sampler.execution_state_snapshot()
                    if error_type == "sampler_update_exception"
                    else ()
                ),
                generated_state_row=(
                    self._tt_sampler.execution_state_fact(generated_state)
                    if generated_state is not None
                    else None
                ),
                proposed_state_row=(
                    self._tt_sampler.execution_state_fact(proposed_state)
                    if proposed_state is not None
                    else None
                ),
                infra_error_phase=infra_error_phase,
                timeout=timeout,
                update_status=update_status,
                rejection_reason=rejection_reason,
                entered_parent_buffer=entered_parent_buffer,
            )
        except Exception as exc:
            SingleTaskEvolvingGym._mark_tt_execution_evidence_v2_incomplete(
                self,
                "child_recording_failed",
                error=exc,
            )

    def _complete_tt_execution_evidence_v2(self) -> Optional[str]:
        session = getattr(self, "_tt_execution_evidence_v2", None)
        if session is None or self._tt_sampler is None:
            return None
        attempt_id = session.attempt_id
        try:
            manifest = session.complete(self._tt_sampler.execution_state_snapshot())
            self._tt_execution_evidence_v2 = None
            SingleTaskEvolvingGym._set_tt_evidence_status(
                self,
                manifest.status.value,
                attempt_uuid=attempt_id,
            )
            return str(session.artifact_root)
        except Exception as exc:
            SingleTaskEvolvingGym._mark_tt_execution_evidence_v2_incomplete(
                self,
                "evidence_sink_write_failed",
                error=exc,
            )
            return None

    @staticmethod
    def _iter_tt_rollout_samples(groups: Any):
        if isinstance(groups, (list, tuple)):
            for item in groups:
                yield from SingleTaskEvolvingGym._iter_tt_rollout_samples(item)
            return
        if hasattr(groups, "metadata") and hasattr(groups, "response"):
            yield groups

    @staticmethod
    def _tt_sample_child_attempt_id(sample: Any) -> Optional[str]:
        metadata = getattr(sample, "metadata", None)
        if not isinstance(metadata, Mapping):
            return None
        context = metadata.get("tt_context")
        if isinstance(context, Mapping):
            child_attempt_id = context.get("child_attempt_id")
            if isinstance(child_attempt_id, str) and child_attempt_id:
                return child_attempt_id
        return None

    def _record_tt_execution_evidence_v2_dispositions(
        self,
        *,
        all_data: list,
        train_data: list,
        train_reward_key: str = "reward",
    ) -> None:
        session = getattr(self, "_tt_execution_evidence_v2", None)
        if session is None:
            return
        train_ids = {
            child_attempt_id
            for sample in SingleTaskEvolvingGym._iter_tt_rollout_samples(train_data)
            for child_attempt_id in [
                SingleTaskEvolvingGym._tt_sample_child_attempt_id(sample)
            ]
            if child_attempt_id is not None
        }
        for sample in SingleTaskEvolvingGym._iter_tt_rollout_samples(all_data):
            child_attempt_id = SingleTaskEvolvingGym._tt_sample_child_attempt_id(sample)
            if child_attempt_id is None:
                raise ValueError("V2 rollout sample is missing child_attempt_id")
            metadata = getattr(sample, "metadata", None) or {}
            reward_payload = getattr(sample, "reward", None)
            metrics: Mapping[str, Any] = {}
            artifacts: Mapping[str, Any] = {}
            train_reward_values: Dict[str, Any] = {}
            if isinstance(reward_payload, Mapping):
                if train_reward_key in reward_payload:
                    train_reward_values["train_reward"] = reward_payload.get(
                        train_reward_key
                    )
                metrics_value = reward_payload.get("metrics")
                artifacts_value = reward_payload.get("artifacts")
                if isinstance(metrics_value, Mapping):
                    metrics = metrics_value
                if isinstance(artifacts_value, Mapping):
                    artifacts = artifacts_value
            else:
                train_reward_values["train_reward"] = reward_payload
            audit_result: Dict[str, Any] = {}
            metadata_result = metadata.get(_TT_RESULT_METADATA_KEY)
            if isinstance(metadata_result, Mapping):
                audit_result.update(metadata_result)
            artifact_result = artifacts.get(_TT_SAMPLER_RESULT_ARTIFACT_KEY)
            if isinstance(artifact_result, Mapping):
                audit_result.update(artifact_result)
            response = getattr(sample, "response", "") or ""
            response_length = getattr(sample, "response_length", None)
            if not isinstance(response_length, int) or response_length < 0:
                response_length = None
            operational = {
                "infra_error_phase": audit_result.get("infra_error_phase"),
                "error_type": (
                    audit_result.get("error_type") or artifacts.get("error_type")
                ),
                "timeout": artifacts.get("timeout") if "timeout" in artifacts else None,
                "exit_code": metrics.get("program_exit_code"),
            }
            sampler_update = {
                "update_status": audit_result.get("tt_update_status"),
                "outcome": audit_result.get("sampler_outcome_immediate"),
                "rejection_reason": audit_result.get("rejection_reason"),
                "entered_parent_buffer": audit_result.get(
                    "entered_parent_buffer_immediate"
                ),
                "child_state_id": audit_result.get("child_state_id"),
                "construction_hash": audit_result.get("construction_hash"),
                "construction_length": audit_result.get("construction_length"),
                "dedup_key_type": audit_result.get("sampler_dedup_key_type"),
                "dedup_key_hash": audit_result.get("sampler_dedup_key_hash"),
            }
            session.record_child_disposition(
                child_attempt_id=child_attempt_id,
                entered_train_batch=child_attempt_id in train_ids,
                train_reward_values=train_reward_values,
                train_reward_source_key=train_reward_key,
                response=response,
                response_length=response_length,
                response_cap_truncated=bool(
                    metadata.get("tt_response_cap_truncated")
                ),
                operational=operational,
                sampler_update=sampler_update,
            )

    def begin_tt_execution_rollout(
        self,
        *,
        rollout_id: int,
        run_id: Optional[str] = None,
        expected_rollouts_per_parent: int = 1,
        requested_parent_batch_size: Optional[int] = None,
        evidence_output_root: Optional[str] = None,
        execution_attempt_uuid: Optional[str] = None,
        staged: bool = False,
    ) -> None:
        resolved_batch_size = requested_parent_batch_size or self.tt_batch_size
        execution = SingleTaskEvolvingGym._tt_execution_manager(self)
        execution.begin(
            rollout_id=rollout_id,
            run_id=run_id,
            expected_rollouts_per_parent=expected_rollouts_per_parent,
            requested_parent_batch_size=resolved_batch_size,
            execution_attempt_uuid=execution_attempt_uuid,
        )
        self._tt_phased_execution_staged = bool(staged)
        self._tt_phased_commit_activated = False
        self._tt_phased_sampler_selection = None
        self._tt_phased_selection_records = []
        self._tt_phased_evidence_begin = (
            {"output_root": evidence_output_root, "run_id": run_id}
            if staged
            else None
        )
        if staged:
            if not getattr(self, "tt_execution_evidence_v2_enabled", False):
                SingleTaskEvolvingGym._set_tt_evidence_status(self, "disabled")
            return
        if not getattr(self, "tt_execution_evidence_v2_enabled", False):
            SingleTaskEvolvingGym._set_tt_evidence_status(self, "disabled")
        if getattr(self, "tt_execution_evidence_v2_enabled", False):
            try:
                SingleTaskEvolvingGym._begin_tt_execution_evidence_v2(
                    self,
                    output_root=evidence_output_root,
                    run_id=run_id,
                )
            except Exception as exc:
                SingleTaskEvolvingGym._mark_tt_execution_evidence_v2_incomplete(
                    self,
                    "evidence_sink_begin_failed",
                    error=exc,
                )

    def activate_phased_tt_execution_commit(self, rollout_id: int) -> None:
        """Publish staged selection state and start evidence at the final barrier."""

        if not getattr(self, "_tt_phased_execution_staged", False):
            raise RuntimeError("phased TT execution was not staged")
        if getattr(self, "_tt_phased_commit_activated", False):
            raise RuntimeError("phased TT execution commit was already activated")
        execution = SingleTaskEvolvingGym._tt_execution_manager(self)
        if not execution.active or execution.rollout_id != rollout_id:
            raise RuntimeError("phased TT execution commit identity mismatch")
        transaction = getattr(self, "_tt_phased_sampler_selection", None)
        if self._tt_sampler is None or transaction is None:
            raise RuntimeError("phased TT execution has no staged sampler selection")

        self._tt_sampler.commit_staged_selection(transaction)
        self._tt_phased_sampler_selection = None
        self._tt_phased_commit_activated = True
        begin = getattr(self, "_tt_phased_evidence_begin", None) or {}
        if getattr(self, "tt_execution_evidence_v2_enabled", False):
            try:
                SingleTaskEvolvingGym._begin_tt_execution_evidence_v2(
                    self,
                    output_root=begin.get("output_root"),
                    run_id=begin.get("run_id"),
                )
                for execution_context, snapshot in self._tt_phased_selection_records:
                    SingleTaskEvolvingGym._record_tt_execution_evidence_v2_selection(
                        self,
                        execution_context,
                        snapshot,
                    )
                for row in execution.selection_rows():
                    status = row.get("selection_status")
                    if status and status != "unresolved_selection":
                        SingleTaskEvolvingGym._record_tt_execution_evidence_v2_selection_status(
                            self,
                            row.get("parent_selection_id"),
                            status,
                            row.get("selection_status_reason"),
                        )
            except Exception as exc:
                SingleTaskEvolvingGym._mark_tt_execution_evidence_v2_incomplete(
                    self,
                    "evidence_sink_begin_failed",
                    error=exc,
                )

    def _clear_phased_tt_staging(self) -> None:
        self._tt_phased_execution_staged = False
        self._tt_phased_commit_activated = False
        self._tt_phased_sampler_selection = None
        self._tt_phased_selection_records = []
        self._tt_phased_evidence_begin = None

    def build_tt_execution_sample_metadata(
        self,
        tt_context: Optional[Dict[str, Any]],
        rollout_idx_within_parent: int,
    ) -> Optional[Dict[str, Any]]:
        return SingleTaskEvolvingGym._tt_execution_manager(self).build_sample_metadata(
            tt_context,
            rollout_idx_within_parent,
        )

    def flush_tt_sampler_execution(
        self,
        rollout_id: int,
        *,
        defer_evidence_completion: bool = False,
    ) -> None:
        if self._tt_sampler is None:
            SingleTaskEvolvingGym._tt_execution_manager(self).complete()
            return
        execution = SingleTaskEvolvingGym._tt_execution_manager(self)
        execution_context = {
            "run_id": execution.run_id,
            "rollout_id": rollout_id,
            "audit_attempt_uuid": execution.execution_attempt_uuid,
        }
        try:
            events = self._tt_sampler.flush_with_context(
                execution_context=execution_context
            )
            session = getattr(self, "_tt_execution_evidence_v2", None)
            if session is not None:
                try:
                    session.record_events(events)
                except Exception as exc:
                    SingleTaskEvolvingGym._mark_tt_execution_evidence_v2_incomplete(
                        self,
                        "flush_event_sink_failed",
                        error=exc,
                    )
            if not defer_evidence_completion:
                SingleTaskEvolvingGym._complete_tt_execution_evidence_v2(self)
        finally:
            execution.complete()
            SingleTaskEvolvingGym._clear_phased_tt_staging(self)

    def _tt_database_manifest_fields(self) -> Dict[str, Any]:
        database_config = getattr(getattr(self, "config", None), "database", None)
        return {
            "database_migration_enabled": bool(getattr(database_config, "migration_enabled", True)),
            "database_migration_rate": float(getattr(database_config, "migration_rate", 0.1)),
            "database_migration_interval": int(getattr(database_config, "migration_interval", 50)),
            "database_num_islands": int(getattr(database_config, "num_islands", 0)),
        }

    def write_tt_execution_evidence_v2_rollout(
        self,
        *,
        all_data: list,
        train_data: list,
        train_reward_key: str = "reward",
    ) -> Optional[str]:
        execution = SingleTaskEvolvingGym._tt_execution_manager(self)
        if not getattr(self, "tt_execution_evidence_v2_enabled", False):
            execution.complete()
            return None
        session = getattr(self, "_tt_execution_evidence_v2", None)
        if session is None:
            execution.complete()
            return None
        try:
            SingleTaskEvolvingGym._record_tt_execution_evidence_v2_dispositions(
                self,
                all_data=all_data,
                train_data=train_data,
                train_reward_key=train_reward_key,
            )
            return SingleTaskEvolvingGym._complete_tt_execution_evidence_v2(self)
        except Exception as exc:
            SingleTaskEvolvingGym._mark_tt_execution_evidence_v2_incomplete(
                self,
                "child_disposition_recording_failed",
                error=exc,
            )
            return None
        finally:
            execution.complete()

    @staticmethod
    def _phased_adoptions_for_abort(
        batch: Optional[
            Union[
                AdoptedExternalEvaluation,
                PhasedEvaluationBatch,
                Iterable[AdoptedExternalEvaluation],
            ]
        ],
        *,
        rollout_id: int,
    ) -> Tuple[AdoptedExternalEvaluation, ...]:
        if batch is None:
            return ()
        if isinstance(batch, AdoptedExternalEvaluation):
            return (batch,)
        if isinstance(batch, PhasedEvaluationBatch):
            if batch.rollout_id != rollout_id:
                raise ValueError(
                    "phased abort batch rollout_id does not match the active abort boundary"
                )
            return batch.adoptions
        if isinstance(batch, (str, bytes, Mapping)):
            raise TypeError("phased abort batch must contain adoption handles")
        adoptions = tuple(batch)
        if not all(isinstance(item, AdoptedExternalEvaluation) for item in adoptions):
            raise TypeError("phased abort batch must contain adoption handles")
        return adoptions

    def abort_tt_execution_rollout(
        self,
        *,
        rollout_id: int,
        reason: str,
        terminal_event: Optional[Mapping[str, Any]] = None,
        batch: Optional[
            Union[
                AdoptedExternalEvaluation,
                PhasedEvaluationBatch,
                Iterable[AdoptedExternalEvaluation],
            ]
        ] = None,
    ) -> Optional[str]:
        release_errors: List[Exception] = []
        try:
            adoptions = SingleTaskEvolvingGym._phased_adoptions_for_abort(
                batch,
                rollout_id=rollout_id,
            )
        except Exception as exc:
            release_errors.append(exc)
            adoptions = ()
        for adoption in adoptions:
            try:
                self.evaluator.release_external_evaluation(adoption)
            except Exception as exc:
                # Abort remains a total boundary: evidence/session closure must
                # still run before the core cleanup error is propagated.
                release_errors.append(exc)
                logger.exception(
                    "Failed to release phased verifier result %s during abort",
                    adoption.result_id,
                )

        def _finish_abort(value: Optional[str]) -> Optional[str]:
            if release_errors:
                raise RuntimeError(
                    "one or more phased verifier results failed to release during abort"
                ) from release_errors[0]
            return value

        if (
            getattr(self, "_tt_phased_execution_staged", False)
            and not getattr(self, "_tt_phased_commit_activated", False)
        ):
            transaction = getattr(self, "_tt_phased_sampler_selection", None)
            if transaction is not None and self._tt_sampler is not None:
                self._tt_sampler.discard_staged_selection(transaction)
            SingleTaskEvolvingGym._tt_execution_manager(self).complete()
            SingleTaskEvolvingGym._clear_phased_tt_staging(self)
            return _finish_abort(None)

        if getattr(self, "tt_execution_evidence_v2_enabled", False):
            execution = SingleTaskEvolvingGym._tt_execution_manager(self)
            terminal_event_error: Optional[Exception] = None
            if (
                getattr(self, "_tt_execution_evidence_v2", None) is not None
                or execution.active
            ):
                session = getattr(self, "_tt_execution_evidence_v2", None)
                if terminal_event is not None and session is not None:
                    event = {
                        **dict(terminal_event),
                        "event_category": "resource_containment_terminal",
                        "event_reason": str(
                            terminal_event.get("reason_code") or reason
                        ),
                        "event_stage": "rollout_abort_after_structured_drain",
                    }
                    try:
                        session.record_events([event])
                    except Exception as exc:
                        terminal_event_error = exc
                        logger.exception(
                            "Failed to record terminal resource-containment event"
                        )
                SingleTaskEvolvingGym._mark_tt_execution_evidence_v2_incomplete(
                    self,
                    (
                        reason
                        if terminal_event_error is None
                        else f"{reason}:terminal_event_record_failed"
                    ),
                )
            execution.complete()
            SingleTaskEvolvingGym._clear_phased_tt_staging(self)
            if terminal_event_error is not None:
                release_errors.append(terminal_event_error)
            return _finish_abort(None)
        SingleTaskEvolvingGym._tt_execution_manager(self).complete()
        SingleTaskEvolvingGym._clear_phased_tt_staging(self)
        return _finish_abort(None)

    def abort_phased_tt_execution(
        self,
        *,
        rollout_id: int,
        reason: str,
        batch: Optional[
            Union[
                AdoptedExternalEvaluation,
                PhasedEvaluationBatch,
                Iterable[AdoptedExternalEvaluation],
            ]
        ] = None,
    ) -> Optional[str]:
        """Explicit phased-verifier alias for the existing abort lifecycle."""
        return SingleTaskEvolvingGym.abort_tt_execution_rollout(
            self,
            rollout_id=rollout_id,
            reason=reason,
            batch=batch,
        )

    def _effective_tt_lineage_blocking(self) -> bool:
        selector = getattr(self, "tt_parent_selector", None)
        if selector == "dft":
            return getattr(self, "tt_allocation_type", None) == "ranked_greedy_hard_lineage"
        selector_override = SingleTaskEvolvingGym._lineage_blocking_for_parent_selector(selector)
        if selector_override is not None:
            return selector_override
        return bool(getattr(self, "tt_lineage_blocking", False))

    @staticmethod
    def _lineage_blocking_for_parent_selector(selector: Optional[str]) -> Optional[bool]:
        if selector in {"dft", "lc_puct", "puct_no_lineage"}:
            return False
        if selector in {"puct_hard_lineage"}:
            return True
        return None

    def _tt_execution_context(
        self,
        tt_context: Optional[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        if not isinstance(tt_context, dict):
            return None
        execution = SingleTaskEvolvingGym._tt_execution_manager(self)
        if not execution.active:
            return None
        return {
            "run_id": execution.run_id,
            "rollout_id": execution.rollout_id,
            "audit_attempt_uuid": execution.execution_attempt_uuid,
            "selection_batch_id": tt_context.get("selection_batch_id"),
            "parent_selection_id": tt_context.get("parent_selection_id"),
            "child_attempt_id": tt_context.get("child_attempt_id"),
            "rollout_idx_within_parent": tt_context.get("rollout_idx_within_parent"),
            "expected_rollouts_per_parent": execution.expected_rollouts_per_parent,
            "parent_state_id": tt_context.get("state_id"),
            "parent_program_id": tt_context.get("program_id"),
            "ftba_threshold_policy": tt_context.get("ftba_threshold_policy"),
            "ftba_quality_semantics": tt_context.get("ftba_quality_semantics"),
            "ftba_threshold_value_current": tt_context.get("ftba_threshold_value_current"),
            "current_frontier_value": tt_context.get("current_frontier_value"),
            "history_cutoff_rollout_id": tt_context.get("history_cutoff_rollout_id"),
            "parent_historical_lineage_path_ids_root_to_self": tt_context.get(
                "parent_historical_lineage_path_ids_root_to_self"
            ),
            "parent_lineage_path_source": tt_context.get("parent_lineage_path_source"),
            "parent_value": tt_context.get("parent_value", tt_context.get("value")),
            "parent_raw_score": tt_context.get("parent_raw_score", tt_context.get("raw_score")),
            "parent_timestep": tt_context.get("parent_timestep", tt_context.get("timestep")),
            "parent_values": list(tt_context.get("parent_values") or []),
        }

    def _record_tt_sampler_events(self, events: Optional[List[Dict[str, Any]]]) -> None:
        session = getattr(self, "_tt_execution_evidence_v2", None)
        if session is not None and events:
            try:
                session.record_events(events)
            except Exception as exc:
                SingleTaskEvolvingGym._mark_tt_execution_evidence_v2_incomplete(
                    self,
                    "sampler_event_sink_failed",
                    error=exc,
                )

    def _tt_record_failure(
        self,
        tt_context: Optional[Dict[str, Any]],
        *,
        error_type: Optional[str] = None,
        infra_error_phase: Optional[str] = None,
        evaluation_completed: bool = False,
        sampler_reward: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        if self._tt_sampler is None or tt_context is None:
            return []
        parent_state_id = tt_context.get("state_id")
        if isinstance(parent_state_id, str) and parent_state_id:
            execution_context = self._tt_execution_context(tt_context) or {}
            execution_context.update(
                {
                    "ftba_error_type": error_type,
                    "ftba_infra_error_phase": infra_error_phase,
                    "ftba_evaluation_completed": bool(evaluation_completed),
                    "ftba_child_sampler_reward": sampler_reward,
                }
            )
            events = self._tt_sampler.record_failed_rollout_with_context(
                parent_state_id,
                execution_context=execution_context,
                parent_snapshot=tt_context,
            )
            self._record_tt_sampler_events(events)
            return events
        return []

    def _make_tt_failure_result(
        self,
        parent_program: Program,
        tt_context: Optional[Dict[str, Any]],
        *,
        combined_score: float,
        error_message: str,
        error_type: str,
        child_code: str = "",
        changes_summary: Optional[str] = None,
        artifacts: Optional[Dict[str, Any]] = None,
        iteration_start: Optional[float] = None,
        child_program_id: Optional[str] = None,
    ) -> Result:
        result = Result()
        result.parent = parent_program
        if getattr(self, "evolving_gym_mode", None) == "tt_discover":
            metrics = {"validity": 0.0, **self._tt_error_metric_kwargs()}
        else:
            metrics = create_evaluation_metrics(
                combined_score=combined_score,
                validity=0.0,
                score_transform_config=self.score_transform_config,
            )
        if self._active_tt_discover_family() is not None:
            metrics["initial_raw_score"] = self._tt_parent_initial_raw_score(tt_context)
        result.child_metrics = self._finalize_tt_child_metrics(metrics)

        result_artifacts = {
            "error": error_message,
            "error_type": error_type,
        }
        if artifacts:
            result_artifacts.update(artifacts)
        result.artifacts = result_artifacts

        child_program = Program(
            id=child_program_id if child_program_id is not None else str(uuid.uuid4()),
            code=child_code,
            language=self.config.language,
            parent_id=parent_program.id,
            generation=parent_program.generation + 1,
            metrics=result.child_metrics,
            iteration_found=len(self.database.programs),
            metadata={
                "changes": changes_summary or error_message,
                "parent_metrics": parent_program.metrics,
            },
        )
        result.child_program = child_program
        if iteration_start is not None:
            result.iteration_time = time.time() - iteration_start
        events = self._tt_record_failure(
            tt_context,
            error_type=error_type,
            infra_error_phase="post_selection_pre_score" if tt_context else "pre_selection",
            evaluation_completed=False,
        )
        SingleTaskEvolvingGym._record_tt_execution_evidence_v2_child(
            self,
            tt_context=tt_context,
            child_program_id=child_program.id,
            child_metrics=result.child_metrics,
            outcome="rejected_recorded" if tt_context else None,
            generated_state_id=None,
            evaluation_status="not_completed",
            infrastructure_status="failed",
            error_type=error_type,
            generated_state=None,
            infra_error_phase=(
                "post_selection_pre_score" if tt_context else "pre_selection"
            ),
            timeout=bool((artifacts or {}).get("timeout")),
            update_status="rejected_recorded" if tt_context else "skipped_no_context",
            rejection_reason=error_type,
            entered_parent_buffer=False,
        )
        if getattr(self, "tt_execution_evidence_v2_enabled", False):
            result.artifacts.setdefault(
                _TT_SAMPLER_RESULT_ARTIFACT_KEY,
                {
                    "tt_update_status": "rejected_recorded" if tt_context else "skipped_no_context",
                    "sampler_outcome_immediate": "rejected_recorded" if tt_context else None,
                    "rejection_reason": error_type,
                    "entered_parent_buffer_immediate": False,
                    "child_state_id": None,
                    "infra_error_phase": "post_selection_pre_score" if tt_context else "pre_selection",
                    "error_type": error_type,
                    "sampler_event_count": len(events),
                },
            )
        return result

    def _tt_update_from_result(
        self,
        tt_context: Optional[Dict[str, Any]],
        child_program: Program,
        child_metrics: Dict[str, Any],
        artifacts: Optional[Dict[str, Any]],
        *,
        sampler_save: bool = True,
        strict_core_mutations: bool = False,
    ) -> str:
        def _set_audit_payload(
            *,
            status: str,
            outcome: Optional[str] = None,
            rejection_reason: Optional[str] = None,
            entered: Optional[bool] = None,
            child_state_id: Optional[str] = None,
            events: Optional[List[Dict[str, Any]]] = None,
            infra_error_phase: Optional[str] = None,
            error_type: Optional[str] = None,
        ) -> None:
            if not (
                getattr(self, "tt_execution_evidence_v2_enabled", False)
                and isinstance(artifacts, dict)
            ):
                return
            dedup_type = None
            dedup_hash = None
            construction_hash = None
            construction_length = None
            for event in events or []:
                if event.get("subject_state_id") == child_state_id:
                    dedup_type = event.get("subject_dedup_key_type")
                    dedup_hash = event.get("subject_dedup_key_hash")
                    construction_hash = event.get("subject_construction_hash")
                    construction_length = event.get("subject_construction_length")
                    break
            artifacts[_TT_SAMPLER_RESULT_ARTIFACT_KEY] = {
                "tt_update_status": status,
                "sampler_outcome_immediate": outcome,
                "rejection_reason": rejection_reason,
                "entered_parent_buffer_immediate": entered,
                "child_state_id": child_state_id,
                "sampler_dedup_key_type": dedup_type,
                "sampler_dedup_key_hash": dedup_hash,
                "construction_hash": construction_hash,
                "construction_length": construction_length,
                "infra_error_phase": infra_error_phase,
                "error_type": error_type,
                "sampler_event_count": len(events or []),
            }

        def _reject(reason: str, *, infrastructure_failed: bool = False) -> str:
            operational_error_type = reason
            if (
                child_metrics.get(
                    "execution_telemetry_v1_terminal_status_memory_limit_exceeded"
                )
                == 1.0
            ):
                operational_error_type = "memory_limit_exceeded"
            events = self._tt_record_failure(
                tt_context,
                error_type=operational_error_type,
                infra_error_phase="post_selection_pre_score" if infrastructure_failed else None,
                evaluation_completed=not infrastructure_failed,
            )
            _set_audit_payload(
                status="rejected_recorded",
                outcome="rejected_recorded",
                rejection_reason=reason,
                entered=False,
                events=events,
                error_type=operational_error_type,
                infra_error_phase="post_selection_pre_score" if infrastructure_failed else None,
            )
            SingleTaskEvolvingGym._record_tt_execution_evidence_v2_child(
                self,
                tt_context=tt_context,
                child_program_id=child_program.id,
                child_metrics=child_metrics,
                outcome="rejected_recorded",
                generated_state_id=None,
                evaluation_status="not_completed" if infrastructure_failed else "completed",
                infrastructure_status="failed" if infrastructure_failed else "ok",
                error_type=operational_error_type,
                infra_error_phase="post_selection_pre_score" if infrastructure_failed else None,
                generated_state=None,
                update_status="rejected_recorded",
                rejection_reason=reason,
                entered_parent_buffer=False,
            )
            return "rejected_recorded"

        if self._tt_sampler is None or tt_context is None:
            _set_audit_payload(
                status="skipped_no_context",
                outcome=None,
                rejection_reason="missing_tt_context",
                entered=False,
                infra_error_phase="pre_selection",
            )
            return "skipped_no_context"
        parent_state_id = tt_context.get("state_id")
        if not isinstance(parent_state_id, str) or not parent_state_id:
            _set_audit_payload(
                status="skipped_no_context",
                outcome=None,
                rejection_reason="missing_parent_state_id",
                entered=False,
                infra_error_phase="post_selection_pre_resolve",
            )
            return "skipped_no_context"

        active_family = self._active_tt_discover_family()
        parent_state = self._tt_sampler.get_state(parent_state_id)
        if active_family is not None and "initial_raw_score" not in child_metrics:
            child_metrics["initial_raw_score"] = self._tt_parent_initial_raw_score(tt_context, parent_state)
        if isinstance(artifacts, dict) and artifacts.get("infrastructure_status") == "failed":
            if getattr(self, "evolving_gym_mode", None) == "tt_discover":
                # A caught evaluator failure is a zero-reward rollout upstream.
                # Keep its diagnostic category, but do not retain a partial score
                # or bypass the normal failed-rollout parent/ancestor visits.
                child_metrics.update({"validity": 0.0, **self._tt_error_metric_kwargs()})
                child_metrics.pop("combined_score", None)
                child_metrics.pop("rl_normalized_reward", None)
                child_program.metrics = child_metrics
            return _reject(
                str(artifacts.get("error_type") or "evaluator_infrastructure_error"),
                infrastructure_failed=True,
            )
        if active_family is not None:
            try:
                if float(child_metrics.get("correctness", 0.0)) <= 0.0:
                    return _reject("correctness_nonpositive")
            except (TypeError, ValueError):
                return _reject("invalid_correctness")
        elif "correctness" in child_metrics:
            try:
                if float(child_metrics.get("correctness", 0.0)) <= 0.0:
                    return _reject("correctness_nonpositive")
            except (TypeError, ValueError):
                return _reject("invalid_correctness")
        elif "validity" in child_metrics:
            try:
                if float(child_metrics.get("validity", 0.0)) <= 0.0:
                    return _reject("validity_nonpositive")
            except (TypeError, ValueError):
                return _reject("invalid_validity")

        raw_score = self._extract_tt_child_raw_score(child_metrics)
        if raw_score is None:
            return _reject("missing_or_invalid_raw_score")
        parent_snapshot = tt_context if isinstance(tt_context, dict) else {}
        parent_values = []
        parent_value_for_child = None
        if isinstance(parent_snapshot, dict) and parent_snapshot.get("parent_value") is not None:
            try:
                parent_value_for_child = float(parent_snapshot["parent_value"])
            except (TypeError, ValueError):
                parent_value_for_child = None
        if parent_value_for_child is None and parent_state is not None:
            parent_value_for_child = float(parent_state.value)
        if parent_value_for_child is not None:
            if isinstance(parent_snapshot, dict) and parent_snapshot.get("parent_values") is not None:
                parent_values = [parent_value_for_child] + list(parent_snapshot.get("parent_values") or [])
            elif parent_state is not None:
                parent_values = [parent_value_for_child] + list(parent_state.parent_values)
            else:
                parent_values = [parent_value_for_child]
        elif parent_state is not None:
            parent_values = [float(parent_state.value)] + list(parent_state.parent_values)
        parent_timestep_for_child = None
        if isinstance(parent_snapshot, dict) and parent_snapshot.get("parent_timestep") is not None:
            try:
                parent_timestep_for_child = int(parent_snapshot["parent_timestep"])
            except (TypeError, ValueError):
                parent_timestep_for_child = None
        if parent_timestep_for_child is None and parent_state is not None:
            parent_timestep_for_child = int(parent_state.timestep)

        metadata = {
            "objective_value": child_metrics.get("objective_value"),
            "problem_type": self._current_problem_type(),
            "sampler_reward": child_metrics.get("reward"),
        }
        if isinstance(tt_context, dict):
            metadata.update(
                {
                    "selection_batch_id": tt_context.get("selection_batch_id"),
                    "parent_selection_id": tt_context.get("parent_selection_id"),
                    "child_attempt_id": tt_context.get("child_attempt_id"),
                    "audit_selection_batch_id": tt_context.get("selection_batch_id"),
                    "audit_parent_selection_id": tt_context.get("parent_selection_id"),
                    "audit_child_attempt_id": tt_context.get("child_attempt_id"),
                    "audit_rollout_idx_within_parent": tt_context.get("rollout_idx_within_parent"),
                }
            )
        if self._denoising_builder_mode():
            metadata.update(self._extract_denoising_metrics(artifacts))

        construction = self._extract_tt_construction(artifacts)
        try:
            ac_mode = self._ac_builder_mode()
        except AttributeError:
            ac_mode = None
        if self._denoising_builder_mode() and construction is None:
            return _reject("missing_denoising_construction")
        if ac_mode and not self._has_nonempty_construction(construction):
            return _reject("missing_ac_construction")
        if ac_mode and hasattr(construction, "tolist"):
            construction = construction.tolist()

        child_state = TTState(
            program_id=child_program.id,
            parent_state_id=parent_state_id,
            timestep=(parent_timestep_for_child + 1) if parent_timestep_for_child is not None else len(self.database.programs),
            value=self._tt_value(raw_score),
            raw_score=raw_score,
            code=(getattr(child_program, "metadata", {}) or {}).get("tt_state_code") or child_program.code,
            construction=construction,
            parent_values=parent_values,
            observation=(artifacts or {}).get("program_output", "") if isinstance(artifacts, dict) else "",
            metadata=metadata,
        )
        try:
            update_result = self._tt_sampler.update_with_context(
                child_state,
                parent_state_id,
                save=sampler_save,
                execution_context={
                    **(self._tt_execution_context(tt_context) or {}),
                    "child_state_id": child_state.id,
                    "child_program_id": child_program.id,
                },
                parent_snapshot=parent_snapshot,
            )
            outcome = update_result.get("outcome")
            events = list(update_result.get("events") or [])
            self._record_tt_sampler_events(events)
        except Exception:
            if strict_core_mutations:
                raise
            logger.exception("TT sampler update failed after evaluator success for child %s", child_program.id)
            _set_audit_payload(
                status="update_failed_after_attempt",
                outcome=None,
                rejection_reason="sampler_update_exception",
                entered=False,
                child_state_id=child_state.id,
                infra_error_phase="post_score",
            )
            SingleTaskEvolvingGym._record_tt_execution_evidence_v2_child(
                self,
                tt_context=tt_context,
                child_program_id=child_program.id,
                child_metrics=child_metrics,
                outcome=None,
                generated_state_id=None,
                evaluation_status="completed",
                infrastructure_status="failed",
                error_type="sampler_update_exception",
                generated_state=None,
                proposed_state=child_state,
                infra_error_phase="post_score",
                update_status="update_failed_after_attempt",
                rejection_reason="sampler_update_exception",
                entered_parent_buffer=False,
            )
            return "update_failed_after_attempt"
        status = f"update_attempted:{outcome or 'unknown'}"
        _set_audit_payload(
            status=status,
            outcome=outcome,
            rejection_reason=None if outcome == "added" else outcome,
            entered=(outcome == "added"),
            child_state_id=child_state.id,
            events=events,
        )
        SingleTaskEvolvingGym._record_tt_execution_evidence_v2_child(
            self,
            tt_context=tt_context,
            child_program_id=child_program.id,
            child_metrics=child_metrics,
            outcome=outcome,
            generated_state_id=child_state.id if outcome == "added" else None,
            evaluation_status="completed",
            infrastructure_status="ok",
            error_type=None,
            generated_state=child_state if outcome == "added" else None,
            proposed_state=child_state,
            update_status=status,
            rejection_reason=None if outcome == "added" else outcome,
            entered_parent_buffer=(outcome == "added"),
        )
        return status

    # ---------------------------
    # Prompt recording/association (concurrency-safe)
    # ---------------------------

    async def _associate_prompt_with_program(self, program_id: str, parent_id: str, response: str):
        """Associate temporary prompt data with real program_id (concurrency-safe)"""
        if not self.log_prompts or self._program_prompts is None:
            return

        try:
            async with self._prompts_lock:
                matching_temp_keys = [
                    k for k in self._program_prompts.keys()
                    if k.startswith(f"temp_{parent_id}_")
                ]

                if matching_temp_keys:
                    temp_key = max(
                        matching_temp_keys,
                        key=lambda k: self._program_prompts[k]["timestamp"]
                    )
                    prompt_data = self._program_prompts[temp_key].copy()
                    prompt_data["llm_response"] = response
                    prompt_data["program_id"] = program_id
                    # Real program_id also records timestamp for easy cleanup
                    prompt_data.setdefault("timestamp", time.time())

                    self._program_prompts[program_id] = prompt_data
                    logger.debug(
                        f"Associated prompt data with program {program_id[:8]} from parent {parent_id[:8]}"
                    )
                else:
                    logger.debug(f"No prompt data found for parent {parent_id[:8]}")

                self._cleanup_prompt_cache_locked()

        except Exception as e:
            logger.warning(f"Failed to associate prompt with program {program_id[:8]}: {e}")

    async def _log_prompt_to_database(self, program_id: str, parent_id: str):
        """Persist prompt data to database checkpoint (concurrency-safe)"""
        if not self.log_prompts or self._program_prompts is None:
            return

        try:
            async with self._prompts_lock:
                prompt_data = self._program_prompts.get(program_id, {})
                if prompt_data and 'prompt' in prompt_data:
                    prompt = prompt_data['prompt']
                    response = prompt_data.get('llm_response', '')

                    database_prompt = {
                        'system': prompt.get('system', ''),
                        'user': prompt.get('user', ''),
                        'parent_id': parent_id,
                        'evolution_round': prompt_data.get('evolution_round', 0),
                        'island': prompt_data.get('island', 0),
                        'timestamp': prompt_data.get('timestamp', 0)
                    }

                    self.database.log_prompt(
                        program_id=program_id,
                        template_key='evolution_prompt',
                        prompt=database_prompt,
                        responses=[response] if response else []
                    )

                    logger.debug(f"Logged prompt to database for program {program_id[:8]}")
                else:
                    logger.debug(f"No prompt data to log for program {program_id[:8]}")

        except Exception as e:
            logger.warning(f"Failed to log prompt to database for {program_id[:8]}: {e}")

    def _cleanup_prompt_cache_locked(self):
        """
        Only call when self._prompts_lock is already held.
        - Clean up expired temporary keys
        - Trim by timestamp when total exceeds limit
        """
        if not self.log_prompts or self._program_prompts is None:
            return

        now = time.time()
        # 1) Clean up expired temporary keys
        old_temp_keys = [
            k for k, v in self._program_prompts.items()
            if k.startswith("temp_") and (now - v.get("timestamp", now)) > self._TEMP_PROMPT_TTL_SEC
        ]
        for k in old_temp_keys:
            self._program_prompts.pop(k, None)

        # 2) Total capacity trimming
        if len(self._program_prompts) > self._PROMPT_CACHE_MAX:
            # Sort by timestamp from old to new, delete first N items
            items = [
                (k, v.get("timestamp", 0.0)) for k, v in self._program_prompts.items()
            ]
            items.sort(key=lambda x: x[1])  # Oldest first
            to_delete = len(self._program_prompts) - self._PROMPT_CACHE_MAX
            for i in range(to_delete):
                self._program_prompts.pop(items[i][0], None)

            logger.debug(f"Trimmed prompt cache by {to_delete} items")

    def get_program_prompts(self, program_id: str) -> dict:
        """Get prompt debug data for a program (snapshot)"""
        if not self.log_prompts or self._program_prompts is None:
            return {}
        # No forced locking here, just read snapshot
        return self._program_prompts.get(program_id, {}).copy()

    # ---------------------------
    # Sampling/scoring (logic consistent with iteration.py)
    # ---------------------------

    def _build_problem_from_parent(
        self,
        parent: Program,
        inspirations,
        tt_state: Optional[TTState],
    ) -> Tuple[Dict[str, str], Program, Optional[Dict[str, Any]]]:
        tt_context: Optional[Dict[str, Any]] = None
        is_tt_builder_prompt = (
            getattr(self, "evolving_gym_mode", None) == "tt_discover"
            and bool(self.config.prompt.builder_ref)
            and tt_state is not None
        )
        semantic_parent_code = (
            tt_state.code
            if is_tt_builder_prompt and tt_state is not None and tt_state.code
            else parent.code
        )
        semantic_parent_metrics = _prompt_safe_metrics(parent.metrics)
        if is_tt_builder_prompt and tt_state is not None:
            semantic_parent_metrics.update(
                {
                    "raw_score": tt_state.raw_score,
                    "value": tt_state.value,
                }
            )
        parent_artifacts = self.database.get_artifacts(parent.id)
        parent_island = parent.metadata.get("island", self.database.current_island)
        if is_tt_builder_prompt:
            island_top_programs = []
            island_previous_programs = []
            inspirations = []
            evolution_round = max(0, int(tt_state.timestep)) if tt_state is not None else 0
        else:
            island_top_programs = self.database.get_top_programs(5, island_idx=parent_island)
            island_previous_programs = self.database.get_top_programs(3, island_idx=parent_island)
            evolution_round = len(self.database.programs)

        def enhance_programs_with_artifacts(programs, include_artifacts):
            if not include_artifacts:
                rendered = [p.to_dict() for p in programs]
                for item in rendered:
                    item["metrics"] = _prompt_safe_metrics(item.get("metrics"))
                return rendered
            enhanced = []
            for program in programs:
                program_dict = program.to_dict()
                program_dict["metrics"] = _prompt_safe_metrics(
                    program_dict.get("metrics")
                )
                artifacts = self.database.get_artifacts(program.id)
                if artifacts:
                    program_dict["artifacts"] = artifacts
                enhanced.append(program_dict)
            return enhanced

        include_top_artifacts = (
            self.config.prompt.include_artifacts_for_all_programs
            or self.config.prompt.include_top_program_artifacts
        )
        include_inspiration_artifacts = (
            self.config.prompt.include_artifacts_for_all_programs
            or self.config.prompt.include_inspiration_artifacts
        )

        builder_context = None
        if self.config.prompt.builder_ref:
            builder_context = self._build_prompt_builder_context(parent, tt_state)

        prompt = self.prompt_sampler.build_prompt(
            current_program=semantic_parent_code,
            parent_program=semantic_parent_code,
            program_metrics=semantic_parent_metrics,
            previous_programs=enhance_programs_with_artifacts(island_previous_programs, include_top_artifacts),
            top_programs=enhance_programs_with_artifacts(island_top_programs, include_top_artifacts),
            inspirations=enhance_programs_with_artifacts(inspirations, include_inspiration_artifacts),
            language=self.config.language,
            evolution_round=evolution_round,
            diff_based_evolution=self.config.diff_based_evolution,
            program_artifacts=parent_artifacts if parent_artifacts else None,
            builder_context=builder_context,
        )

        if tt_state is not None:
            sampler = getattr(self, "_tt_sampler", None)
            parent_snapshot = (
                sampler.parent_snapshot_for_state_instance(tt_state)
                if sampler is not None
                else None
            ) or {}
            tt_context = {
                "state_id": tt_state.id,
                "raw_score": tt_state.raw_score,
                "value": tt_state.value,
                "timestep": tt_state.timestep,
                "program_id": tt_state.program_id,
                "construction": tt_state.construction,
                **parent_snapshot,
            }
            execution = SingleTaskEvolvingGym._tt_execution_manager(self)
            selection_context = execution.selected_context_for_state(tt_state.id)
            if selection_context:
                parent_selection_id = selection_context.get("parent_selection_id")
                tt_context.update(
                    {
                        "selection_batch_id": selection_context.get("selection_batch_id"),
                        "parent_selection_id": parent_selection_id,
                        "selector_slot": selection_context.get("selector_slot"),
                        "rank_parent_value": selection_context.get("rank_state_value"),
                        "rank_parent_raw_score": selection_context.get("rank_raw_score"),
                        "rank_parent_construction_hash": selection_context.get("rank_construction_hash"),
                        "rank_parent_code_hash": selection_context.get("rank_code_hash"),
                        "prompt_parent_construction_hash": selection_context.get("prompt_parent_construction_hash"),
                        "prompt_parent_code_hash": selection_context.get("prompt_parent_code_hash"),
                        "ftba_threshold_policy": selection_context.get("ftba_threshold_policy"),
                        "ftba_quality_semantics": selection_context.get("ftba_quality_semantics"),
                        "ftba_threshold_value_current": selection_context.get("ftba_threshold_value_current"),
                        "current_frontier_value": selection_context.get("current_frontier_value"),
                        "history_cutoff_rollout_id": selection_context.get("history_cutoff_rollout_id"),
                    }
                )
                execution.mark_selection(parent_selection_id, "realized")
                SingleTaskEvolvingGym._record_tt_execution_evidence_v2_selection_status(
                    self,
                    parent_selection_id,
                    "realized",
                )
            if not self.config.prompt.builder_ref:
                prompt["user"] = f"{prompt['user']}\n{self._render_tt_prompt_context(tt_state)}"

        if self.log_prompts and self._program_prompts is not None:
            prompt_data = {
                "parent_id": parent.id,
                "timestamp": time.time(),
                "prompt": prompt,
                "parent_program": semantic_parent_code,
                "parent_metrics": semantic_parent_metrics,
                "evolution_round": evolution_round,
                "island": parent_island,
                "tt_state_id": tt_state.id if tt_state is not None else None,
            }
            temp_key = f"temp_{parent.id}_{int(time.time() * 1000000)}"
            self._program_prompts[temp_key] = prompt_data
            self._cleanup_prompt_cache_locked()

        return prompt, parent, tt_context

    def _resolve_parent_from_tt_state(
        self,
        tt_state: TTState,
    ) -> Tuple[Program, list[Program]]:
        if tt_state.program_id not in self.database.programs:
            raise ValueError(
                f"TT state {tt_state.id} references missing parent program {tt_state.program_id!r}."
            )
        parent = self.database.programs[tt_state.program_id]
        if getattr(self.config.prompt, "builder_ref", None):
            return parent, []
        if hasattr(self.database, "_sample_inspirations"):
            inspirations = self.database._sample_inspirations(
                parent, self.config.prompt.num_inspiration_programs
            )
        else:
            inspirations = []
        return parent, inspirations

    def _sample_tt_states(
        self,
        num_parents: int,
        lineage_blocking: bool,
    ) -> list[TTState]:
        if self._tt_sampler is None:
            return []
        parent_selector = getattr(self, "tt_parent_selector", None)
        resolved_selector = parent_selector or ("puct_hard_lineage" if lineage_blocking else "puct_no_lineage")
        execution = SingleTaskEvolvingGym._tt_execution_manager(self)
        execution_context = execution.selection_context(num_parents)
        if getattr(self, "_tt_phased_execution_staged", False):
            if getattr(self, "_tt_phased_sampler_selection", None) is not None:
                raise RuntimeError("phased TT execution selected parents more than once")
            picked, selection_snapshot, transaction = (
                self._tt_sampler.sample_batch_with_context_staged(
                    num_parents,
                    lineage_blocking=lineage_blocking,
                    execution_context=execution_context,
                    parent_selector=(
                        resolved_selector if parent_selector is not None else None
                    ),
                )
            )
            self._tt_phased_sampler_selection = transaction
            self._tt_phased_selection_records.append(
                (copy.deepcopy(execution_context), copy.deepcopy(selection_snapshot))
            )
        else:
            picked, selection_snapshot = self._tt_sampler.sample_batch_with_context(
                num_parents,
                lineage_blocking=lineage_blocking,
                execution_context=execution_context,
                parent_selector=resolved_selector if parent_selector is not None else None,
            )
        execution.record_selection_snapshot(selection_snapshot)
        if not getattr(self, "_tt_phased_execution_staged", False):
            SingleTaskEvolvingGym._record_tt_execution_evidence_v2_selection(
                self,
                execution_context,
                selection_snapshot,
            )
        return picked

    # @timed_operation("Problem Generation")
    def problem_generator(self) -> Tuple[Dict[str, str], Program, Optional[Dict[str, Any]]]:
        """
        Generate problem - reference iteration.py:52-92

        Returns:
            (prompt_dict, parent_program, optional_tt_context)
        """
        return self.problem_generator_batch(1)[0]

    def problem_generator_batch(
        self,
        num_parents: int,
        lineage_blocking: Optional[bool] = None,
    ) -> list[Tuple[Dict[str, str], Program, Optional[Dict[str, Any]]]]:
        """
        Generate multiple parent prompts with optional lineage blocking.

        In TT mode this avoids sampling multiple parents from the same lineage
        in one batch when possible.
        """
        if num_parents <= 0:
            return []
        if lineage_blocking is None:
            parent_selector = getattr(self, "tt_parent_selector", None)
            selector_override = self._lineage_blocking_for_parent_selector(parent_selector)
            if selector_override is None:
                lineage_blocking = getattr(self, "tt_lineage_blocking", True)
            else:
                lineage_blocking = selector_override

        if self.evolving_gym_mode != "tt_discover" or self._tt_sampler is None:
            outputs = []
            for _ in range(num_parents):
                parent, inspirations = self.database.sample(self.config.prompt.num_inspiration_programs)
                outputs.append(self._build_problem_from_parent(parent, inspirations, None))
            return outputs

        picked_states = self._sample_tt_states(num_parents, lineage_blocking=lineage_blocking)
        outputs: list[Tuple[Dict[str, str], Program, Optional[Dict[str, Any]]]] = []
        for picked in picked_states:
            try:
                parent, inspirations = self._resolve_parent_from_tt_state(picked)
                outputs.append(self._build_problem_from_parent(parent, inspirations, picked))
            except ValueError:
                execution = SingleTaskEvolvingGym._tt_execution_manager(self)
                selection_context = execution.selected_context_for_state(picked.id)
                if selection_context:
                    parent_selection_id = selection_context.get("parent_selection_id")
                    execution.mark_selection(
                        parent_selection_id,
                        "aborted_before_rollout",
                        "missing_parent_program",
                    )
                    SingleTaskEvolvingGym._record_tt_execution_evidence_v2_selection_status(
                        self,
                        parent_selection_id,
                        "aborted_before_rollout",
                        "missing_parent_program",
                    )
                if self.config.prompt.builder_ref:
                    raise

        if self.config.prompt.builder_ref:
            if (
                len(outputs) != num_parents
                and getattr(self, "tt_parent_selector", None)
                not in {"puct_no_lineage", "puct_hard_lineage"}
            ):
                raise ValueError(
                    f"TT sampler returned {len(outputs)} states for builder-based prompt generation, "
                    f"expected {num_parents}. No database fallback is allowed for builder_ref tasks."
                )
            return outputs

        if getattr(self, "tt_parent_selector", None) in {
            "puct_no_lineage",
            "puct_hard_lineage",
        }:
            # A baseline PUCT shortfall is part of the selector decision.  A
            # database fallback would create rollout children without a
            # CandidateSnapshot/AllocationStep/ParentSelection identity and
            # would silently restore the old fixed K*R cardinality.
            return outputs

        missing = num_parents - len(outputs)
        for _ in range(max(0, missing)):
            parent, inspirations = self.database.sample(self.config.prompt.num_inspiration_programs)
            outputs.append(self._build_problem_from_parent(parent, inspirations, None))
        return outputs

    def prepare_response_for_external_verifier(
        self,
        response: str,
        parent_program: Program,
        tt_context: Optional[Dict[str, Any]] = None,
        *,
        child_program_id: Optional[str] = None,
    ) -> PreparedResponse:
        """Parse one response without mutating sampler, DB, or evidence state.

        A syntactically immediate failure is returned as a terminal preparation so
        the rollout manager can commit it after resource cleanup, preserving its
        completion order relative to externally verified children.
        """
        if not isinstance(response, str):
            raise TypeError("response must be a string")
        if not isinstance(parent_program, Program):
            raise TypeError("parent_program must be a Program")
        if child_program_id is None:
            child_program_id = str(uuid.uuid4())
        if not isinstance(child_program_id, str) or not child_program_id.strip():
            raise ValueError("child_program_id must be a non-empty string")

        preparation_id = str(uuid.uuid4())
        iteration_started_at = time.time()
        context_snapshot = copy.deepcopy(tt_context) if tt_context is not None else None

        def terminal(
            *,
            combined_score: float,
            error_message: str,
            error_type: str,
            child_code: str = "",
            changes_summary: Optional[str] = None,
            artifacts: Optional[Mapping[str, Any]] = None,
        ) -> PreparedTerminalFailure:
            return PreparedTerminalFailure(
                preparation_id=preparation_id,
                child_program_id=child_program_id,
                response=response,
                parent_program=parent_program,
                tt_context=context_snapshot,
                combined_score=combined_score,
                error_message=error_message,
                error_type=error_type,
                child_code=child_code,
                changes_summary=changes_summary,
                artifacts=dict(artifacts or {}),
                iteration_started_at=iteration_started_at,
            )

        logger.debug("Preparing response of length %d for external verifier", len(response))
        full_codeblock_language = self._full_codeblock_task()
        child_state_code: Optional[str] = None
        preserve_state_code_fences = False
        if full_codeblock_language:
            child_code = _last_codeblock_postprocess(
                response,
                [full_codeblock_language],
                keep_separators=False,
            )
            preserve_state_code_fences = bool(
                self._ac_builder_mode()
                or self._erdos_builder_mode()
                or self._circle_builder_mode()
                or self._denoising_builder_mode()
            )
            if preserve_state_code_fences:
                child_state_code = _last_codeblock_postprocess(
                    response,
                    [full_codeblock_language],
                    keep_separators=True,
                )
            if not child_code:
                error_message = (
                    f"No final {full_codeblock_language} code block found in LLM response"
                )
                return terminal(
                    combined_score=ErrorCodes.NO_DIFF_BLOCKS_ERROR,
                    error_message=error_message,
                    error_type="no_code_block",
                    artifacts={
                        "expected_language": full_codeblock_language,
                        **_response_boundary_lines(response),
                    },
                )
            changes_summary = f"Full {full_codeblock_language} code block"
        elif self.config.diff_based_evolution:
            diff_blocks = extract_diffs(response)
            if not diff_blocks:
                error_message = ErrorMessages.get_message(ErrorCodes.NO_DIFF_BLOCKS_ERROR)
                return terminal(
                    combined_score=ErrorCodes.NO_DIFF_BLOCKS_ERROR,
                    error_message=error_message,
                    error_type="no_diff_blocks",
                )
            child_code = apply_diff(parent_program.code, response)
            changes_summary = format_diff_summary(diff_blocks)
            if check_code_identical(child_code, parent_program.code, self.config.language):
                error_message = ErrorMessages.get_message(ErrorCodes.NO_VALID_CHANGE)
                return terminal(
                    combined_score=ErrorCodes.NO_VALID_CHANGE,
                    error_message=error_message,
                    error_type="no_valid_change",
                    child_code=child_code,
                )
        else:
            raise AssertionError("Full rewrite mode is not supported now!")

        if child_state_code is None:
            child_state_code = child_code
        if self.config.max_code_length is not None and len(child_code) > self.config.max_code_length:
            error_message = (
                "Generated code exceeds maximum length "
                f"({len(child_code)} > {self.config.max_code_length})"
            )
            return terminal(
                combined_score=ErrorCodes.EXECUTION_ERROR,
                error_message=error_message,
                error_type="max_code_length",
                child_code=child_code,
                changes_summary=changes_summary,
            )

        evaluation_code = child_code
        if self._ac_builder_mode():
            try:
                evaluation_code = self._build_ac_evaluation_code(child_code, context_snapshot)
            except ValueError as exc:
                error_message = f"AC evaluation wrapper setup failed: {exc}"
                return terminal(
                    combined_score=ErrorCodes.EXECUTION_ERROR,
                    error_message=error_message,
                    error_type="ac_evaluation_wrapper_setup_failed",
                    child_code=child_code,
                    changes_summary=changes_summary,
                )
        elif self._circle_builder_mode():
            evaluation_code = self._build_circle_packing_evaluation_code(child_code)
        elif self._erdos_builder_mode():
            try:
                evaluation_code = self._build_erdos_evaluation_code(
                    child_code,
                    context_snapshot,
                )
            except ValueError as exc:
                error_message = f"Erdos evaluation wrapper setup failed: {exc}"
                return terminal(
                    combined_score=ErrorCodes.EXECUTION_ERROR,
                    error_message=error_message,
                    error_type="erdos_evaluation_wrapper_setup_failed",
                    child_code=child_code,
                    changes_summary=changes_summary,
                )
        elif self._denoising_builder_mode():
            evaluation_code = self._build_denoising_evaluation_code(child_code)

        return PreparedExternalEvaluation(
            preparation_id=preparation_id,
            child_program_id=child_program_id,
            response=response,
            parent_program=parent_program,
            tt_context=context_snapshot,
            child_code=child_code,
            child_state_code=child_state_code,
            changes_summary=changes_summary,
            evaluation_code=evaluation_code,
            iteration_started_at=iteration_started_at,
            iteration_found=len(self.database.programs),
        )

    async def finalize_prepared_response(
        self,
        prepared: PreparedResponse,
        adopted: Optional[AdoptedExternalEvaluation] = None,
        *,
        sampler_save: bool = False,
        strict_core_mutations: bool = True,
    ) -> Result:
        """Commit one prepared child after the manager has closed all outcomes."""
        if sampler_save is not False:
            raise ValueError("phased finalization requires sampler_save=False")
        if strict_core_mutations is not True:
            raise ValueError("phased finalization requires strict_core_mutations=True")
        if isinstance(prepared, PreparedTerminalFailure):
            if adopted is not None:
                raise ValueError("terminal preparation must not have an external result")
            return self._make_tt_failure_result(
                prepared.parent_program,
                dict(prepared.tt_context) if prepared.tt_context is not None else None,
                combined_score=prepared.combined_score,
                error_message=prepared.error_message,
                error_type=prepared.error_type,
                child_code=prepared.child_code,
                changes_summary=prepared.changes_summary,
                artifacts=dict(prepared.artifacts),
                iteration_start=prepared.iteration_started_at,
                child_program_id=prepared.child_program_id,
            )
        if not isinstance(prepared, PreparedExternalEvaluation):
            raise TypeError("prepared must be a phased response preparation")
        if not isinstance(adopted, AdoptedExternalEvaluation):
            raise TypeError("external preparation requires an adopted verifier result")
        if (
            adopted.preparation_id != prepared.preparation_id
            or adopted.child_program_id != prepared.child_program_id
        ):
            raise ValueError("adopted verifier result does not match the preparation identity")

        consumed = self.evaluator.consume_external_evaluation(adopted)
        if (
            consumed.result_id != adopted.result_id
            or consumed.preparation_id != prepared.preparation_id
            or consumed.child_program_id != prepared.child_program_id
        ):
            raise RuntimeError("consumed verifier result identity drifted after adoption")

        child_metrics = dict(consumed.metrics)
        if self.evolving_gym_mode != "tt_discover" and "combined_score" not in child_metrics:
            logger.warning(
                "Missing combined_score in external metrics for child %s, using EXECUTION_ERROR",
                prepared.child_program_id[:8],
            )
            child_metrics["combined_score"] = ErrorCodes.EXECUTION_ERROR
        child_metrics = self._finalize_tt_child_metrics(child_metrics)
        artifacts = dict(consumed.artifacts)
        child_program = Program(
            id=prepared.child_program_id,
            code=prepared.child_code,
            language=self.config.language,
            parent_id=prepared.parent_program.id,
            generation=prepared.parent_program.generation + 1,
            metrics=child_metrics,
            iteration_found=prepared.iteration_found,
            metadata={
                "changes": prepared.changes_summary,
                "parent_metrics": prepared.parent_program.metrics,
            },
        )
        if prepared.child_state_code != prepared.child_code:
            child_program.metadata["tt_state_code"] = prepared.child_state_code

        tt_context = (
            dict(prepared.tt_context) if prepared.tt_context is not None else None
        )
        update_status = self._tt_update_from_result(
            tt_context,
            child_program,
            child_metrics,
            artifacts,
            sampler_save=sampler_save,
            strict_core_mutations=strict_core_mutations,
        )

        if self.log_prompts:
            try:
                await self._associate_prompt_with_program(
                    prepared.child_program_id,
                    prepared.parent_program.id,
                    prepared.response,
                )
                await self._log_prompt_to_database(
                    prepared.child_program_id,
                    prepared.parent_program.id,
                )
            except Exception:
                logger.exception(
                    "Failed to persist prompt for externally verified child %s",
                    prepared.child_program_id,
                )

        result = Result()
        result.parent = prepared.parent_program
        result.child_program = child_program
        result.child_metrics = child_metrics
        result.llm_response = prepared.response
        result.artifacts = artifacts
        result.artifacts["tt_update_status"] = update_status
        result.iteration_time = time.time() - prepared.iteration_started_at
        result.runtime_environment_path = consumed.runtime_environment_path
        logger.info(
            "Finalized externally verified child %s, metrics: %s",
            prepared.child_program_id,
            child_metrics,
        )
        return result

    # @timed_async_operation("Response Scoring")
    async def response_scorer(
        self,
        response: str,
        parent_program: Program,
        tt_context: Optional[Dict[str, Any]] = None,
        *,
        sampler_save: bool = True,
    ) -> Optional[Result]:
        """
        Score response with concurrency control - reference iteration.py:94-165

        Args:
            response: LLM response containing code modifications
            parent_program: Parent program object
            sampler_save: Persist live sampler state after this result. Batched
                training disables this and uses the existing rollout flush.

        Returns:
            Optional[Result] with evaluation results
        """
        async with self._evaluation_semaphore:
            result = Result()
            iteration_start = time.time()

            try:
                result.parent = parent_program

                # Parse response (diff / full-rewrite)
                logger.debug(f"Response length: {len(response)}")
                logger.debug(f"First 500 chars of response: {response[:500]}")

                full_codeblock_language = self._full_codeblock_task()
                child_state_code: Optional[str] = None
                preserve_state_code_fences = False
                if full_codeblock_language:
                    logger.debug(
                        "Using final code-block parsing for builder task language=%s",
                        full_codeblock_language,
                    )
                    child_code = _last_codeblock_postprocess(
                        response,
                        [full_codeblock_language],
                        keep_separators=False,
                    )
                    preserve_state_code_fences = bool(
                        self._ac_builder_mode()
                        or self._erdos_builder_mode()
                        or self._circle_builder_mode()
                        or self._denoising_builder_mode()
                    )
                    if preserve_state_code_fences:
                        child_state_code = _last_codeblock_postprocess(
                            response,
                            [full_codeblock_language],
                            keep_separators=True,
                        )

                    if not child_code:
                        error_message = (
                            f"No final {full_codeblock_language} code block found in LLM response"
                        )
                        logger.warning(error_message)
                        return self._make_tt_failure_result(
                            parent_program,
                            tt_context,
                            combined_score=ErrorCodes.NO_DIFF_BLOCKS_ERROR,
                            error_message=error_message,
                            error_type="no_code_block",
                            artifacts={
                                "expected_language": full_codeblock_language,
                                **_response_boundary_lines(response),
                            },
                            iteration_start=iteration_start,
                        )

                    changes_summary = f"Full {full_codeblock_language} code block"
                    logger.info(
                        "Parsed final %s code block, resulting in %d chars",
                        full_codeblock_language,
                        len(child_code),
                    )

                elif self.config.diff_based_evolution:
                    logger.debug("Using diff-based evolution")
                    diff_blocks = extract_diffs(response)
                    logger.debug(f"Extracted {len(diff_blocks) if diff_blocks else 0} diff blocks")

                    # Check for NO_DIFF_BLOCKS_ERROR (most severe)
                    if not diff_blocks:
                        logger.warning(ErrorMessages.get_message(ErrorCodes.NO_DIFF_BLOCKS_ERROR))
                        error_message = ErrorMessages.get_message(ErrorCodes.NO_DIFF_BLOCKS_ERROR)
                        return self._make_tt_failure_result(
                            parent_program,
                            tt_context,
                            combined_score=ErrorCodes.NO_DIFF_BLOCKS_ERROR,
                            error_message=error_message,
                            error_type="no_diff_blocks",
                            iteration_start=iteration_start,
                        )

                    # Apply diffs
                    child_code = apply_diff(parent_program.code, response)
                    changes_summary = format_diff_summary(diff_blocks)
                    logger.info(f"Applied {len(diff_blocks)} diffs, resulting in {len(child_code)} chars")

                    # Check for NO_VALID_CHANGE (second most severe)
                    if check_code_identical(child_code, parent_program.code, self.config.language):
                        logger.warning(ErrorMessages.get_message(ErrorCodes.NO_VALID_CHANGE))
                        error_message = ErrorMessages.get_message(ErrorCodes.NO_VALID_CHANGE)
                        return self._make_tt_failure_result(
                            parent_program,
                            tt_context,
                            combined_score=ErrorCodes.NO_VALID_CHANGE,
                            error_message=error_message,
                            error_type="no_valid_change",
                            child_code=child_code,
                            iteration_start=iteration_start,
                        )
                else:
                    assert False, "Full rewrite mode is not supported now!"
                if child_state_code is None:
                    child_state_code = child_code

                # Length limit
                if self.config.max_code_length is not None and len(child_code) > self.config.max_code_length:
                    error_message = (
                        f"Generated code exceeds maximum length "
                        f"({len(child_code)} > {self.config.max_code_length})"
                    )
                    logger.warning(
                        error_message
                    )
                    print(f"[SingleTaskGym] {error_message}")
                    return self._make_tt_failure_result(
                        parent_program,
                        tt_context,
                        combined_score=ErrorCodes.EXECUTION_ERROR,
                        error_message=error_message,
                        error_type="max_code_length",
                        child_code=child_code,
                        changes_summary=changes_summary,
                        iteration_start=iteration_start,
                    )

                # Build the child program before evaluation so result metadata has a stable id.
                child_id = str(uuid.uuid4())
                child_program = Program(
                    id=child_id,
                    code=child_code,
                    language=self.config.language,
                    parent_id=parent_program.id,
                    generation=parent_program.generation + 1,
                    metrics={},
                    iteration_found=len(self.database.programs),
                    metadata={
                        "changes": changes_summary,
                        "parent_metrics": parent_program.metrics,
                    },
                )
                if preserve_state_code_fences:
                    # Upstream-style full-codeblock State.code keeps the final
                    # code fence for the next prompt, while Program.code remains
                    # executable.
                    child_program.metadata["tt_state_code"] = child_state_code

                evaluation_code = child_code
                if self._ac_builder_mode():
                    try:
                        evaluation_code = self._build_ac_evaluation_code(child_code, tt_context)
                    except ValueError as e:
                        error_message = f"AC evaluation wrapper setup failed: {e}"
                        logger.warning(error_message)
                        return self._make_tt_failure_result(
                            parent_program,
                            tt_context,
                            combined_score=ErrorCodes.EXECUTION_ERROR,
                            error_message=error_message,
                            error_type="ac_evaluation_wrapper_setup_failed",
                            child_code=child_code,
                            changes_summary=changes_summary,
                            iteration_start=iteration_start,
                        )
                elif self._circle_builder_mode():
                    evaluation_code = self._build_circle_packing_evaluation_code(child_code)
                elif self._erdos_builder_mode():
                    try:
                        evaluation_code = self._build_erdos_evaluation_code(child_code, tt_context)
                    except ValueError as e:
                        error_message = f"Erdos evaluation wrapper setup failed: {e}"
                        logger.warning(error_message)
                        return self._make_tt_failure_result(
                            parent_program,
                            tt_context,
                            combined_score=ErrorCodes.EXECUTION_ERROR,
                            error_message=error_message,
                            error_type="erdos_evaluation_wrapper_setup_failed",
                            child_code=child_code,
                            changes_summary=changes_summary,
                            iteration_start=iteration_start,
                        )
                elif self._denoising_builder_mode():
                    evaluation_code = self._build_denoising_evaluation_code(child_code)

                timeout_s = self._outer_evaluation_timeout_seconds()
                try:
                    result.child_metrics = await asyncio.wait_for(
                        self.evaluator.evaluate_program(evaluation_code, child_id),
                        timeout=timeout_s
                    )
                except asyncio.TimeoutError:
                    if getattr(self.evaluator, "isolated_cpu_execution", False):
                        raise ResourceContainmentFatal(
                            "evaluator_outer_timeout",
                            "Isolated CPU evaluation exceeded its infrastructure watchdog",
                            diagnostics={"child_id": child_id, "outer_timeout_seconds": timeout_s},
                        )
                    logger.warning(f"Evaluation timed out for child {child_id[:8]}")
                    return self._make_tt_failure_result(
                        parent_program,
                        tt_context,
                        combined_score=ErrorCodes.EXECUTION_ERROR,
                        error_message=f"Evaluation timed out for child {child_id[:8]}",
                        error_type="evaluator_timeout",
                        child_code=child_code,
                        changes_summary=changes_summary,
                        artifacts={"timeout": True, "error": 0.0},
                        iteration_start=iteration_start,
                    )

                # Only classic OpenEvolve consumes generic fitness/error codes.
                if self.evolving_gym_mode != "tt_discover" and "combined_score" not in result.child_metrics:
                    logger.warning(f"Missing combined_score in metrics for child {child_id[:8]}, using EXECUTION_ERROR")
                    result.child_metrics["combined_score"] = ErrorCodes.EXECUTION_ERROR
                result.child_metrics = self._finalize_tt_child_metrics(result.child_metrics)

                # Artifacts
                try:
                    artifacts = self.evaluator.get_pending_artifacts(child_id)
                except Exception:
                    logger.exception("Failed to collect artifacts for child %s", child_id)
                    artifacts = {}

                # Update child program object with evaluation results
                child_program.metrics = result.child_metrics
                result.child_program = child_program
                try:
                    update_status = self._tt_update_from_result(
                        tt_context,
                        child_program,
                        result.child_metrics,
                        artifacts,
                        sampler_save=sampler_save,
                    )
                except Exception:
                    logger.exception("Unexpected TT state update failure for child %s", child_id)
                    update_status = "update_failed_after_attempt"

                # Associate/persist prompt (concurrency-safe)
                if self.log_prompts:
                    try:
                        await self._associate_prompt_with_program(child_id, parent_program.id, response)
                        await self._log_prompt_to_database(child_id, parent_program.id)
                    except Exception:
                        logger.exception("Failed to persist prompt for child %s", child_id)

                # Result fields
                result.llm_response = response
                result.artifacts = artifacts
                if isinstance(result.artifacts, dict):
                    result.artifacts["tt_update_status"] = update_status
                result.iteration_time = time.time() - iteration_start

                pending_envs = getattr(self.evaluator, "_pending_runtime_environments", None)
                if isinstance(pending_envs, dict) and child_id in pending_envs:
                    result.runtime_environment_path = pending_envs[child_id]

                logger.info(f"Successfully evaluated child program {child_id}, metrics: {result.child_metrics}")
                return result

            except asyncio.CancelledError:
                logger.info("response_scorer cancelled")
                raise
            except ResourceContainmentFatal:
                raise
            except Exception as e:
                logger.exception(f"Error in gym iteration: {e}")
                print(f"[SingleTaskGym] Error in gym iteration: {e}")
                execution = SingleTaskEvolvingGym._tt_execution_manager(self)
                child_attempt_id = (
                    tt_context.get("child_attempt_id")
                    if isinstance(tt_context, Mapping)
                    else None
                )
                if not execution.has_child_outcome(child_attempt_id):
                    child_metrics = (
                        dict(result.child_metrics)
                        if isinstance(getattr(result, "child_metrics", None), Mapping)
                        else {}
                    )
                    try:
                        self._tt_record_failure(
                            tt_context,
                            error_type="response_scorer_exception",
                            infra_error_phase="response_scorer_fallback",
                            evaluation_completed=bool(child_metrics),
                        )
                    except Exception:
                        logger.exception(
                            "Failed to record TT runtime failure in response_scorer fallback"
                        )
                    child_program = getattr(result, "child_program", None)
                    SingleTaskEvolvingGym._record_tt_execution_evidence_v2_child(
                        self,
                        tt_context=tt_context,
                        child_program_id=(
                            getattr(child_program, "id", None)
                            or locals().get("child_id")
                        ),
                        child_metrics=child_metrics,
                        outcome="rejected_recorded",
                        generated_state_id=None,
                        evaluation_status=(
                            "completed" if child_metrics else "not_completed"
                        ),
                        infrastructure_status="failed",
                        error_type="response_scorer_exception",
                        generated_state=None,
                        infra_error_phase="response_scorer_fallback",
                        update_status="rejected_recorded",
                        rejection_reason="response_scorer_exception",
                        entered_parent_buffer=False,
                    )
                return None

    async def check_and_reinit_database(self, current_step: int = None, verbose: bool = True,
                                       add_historical_good_programs: int = 0) -> bool:
        """Check and execute database reinitialization"""

        async def reinit_func():
            # Reset initialization flag to allow reinitialization
            self._initialized = False
            await self.initialize()  # Load initial program

            # Load historical best programs
            print(f"add_historical_good_programs={add_historical_good_programs}")
            if add_historical_good_programs > 0:
                await self._reload_historical_programs(add_historical_good_programs, verbose)

        result = await self.database.database_reinit_async(
            initialize_func=reinit_func,
            initial_program_path=self.initial_program_path,
            current_step=current_step,
            verbose=verbose
        )

        # Only update step record after successful reinitialization
        if result and current_step is not None:
            self.database.last_reinit_step = current_step

        return result

    async def _reload_historical_programs(self, count: int, verbose: bool = True):
        """
        Reload historical best programs

        Args:
            count: Number of historical programs to load
            verbose: Whether to output detailed information
        """
        if getattr(self, "evolving_gym_mode", None) == "tt_discover":
            raise RuntimeError("TT uses the sampler ledger; legacy database reinitialization is disabled")
        if not self.database.historical_best_programs:
            if verbose:
                print("[REINIT] No historical programs to reload")
            return

        # Sort by score and take top count
        sorted_historical = sorted(
            self.database.historical_best_programs,
            key=lambda x: x["score"],
            reverse=True
        )[:count]

        successful_reloads = 0

        for i, record in enumerate(sorted_historical):
            try:
                # Use saved metrics directly without re-evaluation
                metrics = dict(record["metrics"])
                if self._active_tt_discover_family() is not None:
                    metrics = self._finalize_tt_child_metrics(metrics)
                historical_program = Program(
                    id=f"historical_{record['program_id'][:8]}_{i}",
                    code=record["code"],
                    language=record["language"],
                    metrics=metrics,
                    parent_id=None,
                    generation=0,
                    iteration_found=0
                )

                self.database.add(historical_program, iteration=0)
                successful_reloads += 1

                if verbose:
                    current_score = record["metrics"].get('combined_score', record["score"])
                    print(f"[REINIT] Reloaded historical program {i+1}/{count}: "
                          f"score={current_score:.6f}, ID={record['program_id'][:8]}")

            except Exception as e:
                if verbose:
                    print(f"[REINIT] Failed to reload historical program {i}: {e}")

        if verbose:
            print(f"[REINIT] Successfully reloaded {successful_reloads}/{len(sorted_historical)} historical programs")

    # === Recording and Visualization (Optional) ===

    def enable_recording(self, output_dir: Optional[str] = "./gym_output") -> None:
        """
        Enable recording and visualization functionality

        Args:
            output_dir: Output directory for recordings (defaults to gym_output)
        """
        from openevolve.evolving_gym.gym_recorder import GymRecorder
        self._recorder = GymRecorder(self, output_dir)
        self.evaluator.set_diagnostics_directory(Path(output_dir or "./gym_output") / "diagnostics")
        logger.info("Recording enabled")

    def record_progress(self, training_step: int, **kwargs) -> None:
        """
        Record current gym state (requires initialize() + enable_recording() first)

        Args:
            training_step: Real training step number (required)
            **kwargs: Additional options passed to recorder (save_checkpoint, save_historical_records)
        """
        if self._recorder is None:
            logger.warning("Recording not enabled. Call enable_recording() first.")
            return

        self._recorder.record_step(training_step, **kwargs)

    @property
    def recording_enabled(self) -> bool:
        """Check if recording is enabled"""
        return self._recorder is not None

    def prune_tt_runtime_environments(self) -> None:
        """Bound ordinary TT temporary archives at a completed rollout boundary."""
        execution = getattr(self, "_tt_execution", None)
        if (getattr(self, "evolving_gym_mode", None) != "tt_discover"
                or getattr(self, "tt_gpu_phased_verifier", False)
                or execution is None or execution.active
                or self.database.temp_programs):
            return
        # Only the merged ledger knows this rollout's best. Keep its files for
        # future best snapshots even when the next rollout produces no improvement.
        # Program.artifact_dir and checkpoint artifacts have independent ownership.
        best = self.database.get_best_program()
        self.evaluator.prune_runtime_environments({best.id} if best is not None else set())

    def shutdown(self) -> None:
        evaluator = getattr(self, "evaluator", None)
        if evaluator is not None:
            evaluator.begin_shutdown()

        executor_drained = True
        if evaluator is not None:
            executor_drained = evaluator.wait_for_executor_idle(
                getattr(evaluator, "execution_drain_timeout_seconds", 10.0)
            )
            # Never make disposal unbounded after a containment failure.
            evaluator.shutdown(wait=executor_drained)
            if executor_drained:
                evaluator.ensure_execution_closed()

        if not executor_drained:
            diagnostics = {
                "evaluation_executor_drained": executor_drained,
            }
            raise ResourceContainmentFatal(
                "resource_containment_shutdown_timeout",
                "Gym shutdown could not prove evaluation executor closure",
                diagnostics=diagnostics,
            )

    def __del__(self):
        try:
            self.shutdown()
        except Exception:
            pass
