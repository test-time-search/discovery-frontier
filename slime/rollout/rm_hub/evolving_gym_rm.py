# Modified from the version distributed with ThetaEvolve for Discovery Frontier.
import math
from collections.abc import Mapping
from numbers import Real
from typing import Dict, Any, Optional

from openevolve.modular_utils.error_constants import FORMAT_ERRORS, EXECUTION_ERRORS, ALL_ERROR_CODES
from openevolve.modular_utils.resource_containment import ResourceContainmentFatal

# Globally registered gym (same process as rollout manager)
_GYM = None
AUDIT_METADATA_KEY = "tt_batch_audit"
AUDIT_RESULT_METADATA_KEY = "tt_batch_audit_result"


class TaskRewardContractError(ValueError):
    """A task evaluator did not provide its explicit, finite RL reward."""


def _finite_task_reward(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise TaskRewardContractError("task_reward requires an explicit finite numeric metrics.reward")
    return float(value)


def _failure_reward(args) -> float:
    """Use upstream's zero-reward fallback for recoverable TT evaluation failures."""
    mode = getattr(_GYM, "reward_process_type", getattr(args, "reward_process_type", None))
    tt_mode = getattr(_GYM, "evolving_gym_mode", getattr(args, "evolving_gym_mode", None))
    return 0.0 if mode == "task_reward" or tt_mode == "tt_discover" else -1.0


def _get_combined_score(metrics: Dict[str, Any], default_low_score: float) -> float:
    """Get combined_score from metrics with fallback."""
    return metrics.get("combined_score", default_low_score)


def _get_rl_normalized_reward(metrics: Dict[str, Any], default_low_score: float) -> float:
    """Get rl_normalized_reward from metrics, fallback to combined_score/default_low_score for error/timeout cases."""
    reward_val = metrics.get("rl_normalized_reward")
    if reward_val is None:
        # combined = _get_combined_score(metrics, default_low_score)
        # assert isinstance(combined, (int, float)) and combined <= 0, \
        #     f"rl_normalized_reward missing and combined_score invalid: {metrics}"
        # reward_val = combined
        reward_val = default_low_score
        
    return reward_val


def _get_parent_combined_score(parent_program, default_low_score: float) -> float:
    """Safely get parent program's combined_score."""
    if parent_program is None:
        return default_low_score

    if hasattr(parent_program, 'metrics') and parent_program.metrics:
        return parent_program.metrics.get("combined_score", default_low_score)
    else:
        assert False, f"parent_program.metrics is None or empty, id={getattr(parent_program, 'id', None)}"



def _process_reward(metrics: Dict[str, Any], parent_program, reward_process_type: str, default_low_score: float) -> float:
    """Process reward value based on reward processing type.

    Args:
        metrics: Child program evaluation metrics
        parent_program: Parent program object
        reward_process_type: Processing mode string
        default_low_score: Default fallback score

    Returns:
        Processed reward value
    """

    if reward_process_type == "original_reward":
        # Return raw combined_score without any transformation
        return _get_combined_score(metrics, default_low_score)

    elif reward_process_type == "task_reward":
        # The task owns this contract, including failures (reward=0) and AHC
        # partial outcomes (correctness=0 can still have a nonzero reward).
        # Ranking scores and legacy normalized rewards are never substitutes.
        if not isinstance(metrics, Mapping) or "reward" not in metrics:
            raise TaskRewardContractError("task_reward requires an explicit finite numeric metrics.reward")
        return _finite_task_reward(metrics["reward"])

    elif reward_process_type == "improve_reward":
        # Binary reward: 1.0 if child > parent, else 0.0
        child_combined_score = _get_combined_score(metrics, default_low_score)

        if child_combined_score in ALL_ERROR_CODES:
            return child_combined_score

        parent_combined_score = _get_parent_combined_score(parent_program, default_low_score)

        eps = 1e-6
        if child_combined_score > parent_combined_score + eps:
            return 1.0
        else:
            return 0.0

    else:
        # All other types use rl_normalized_reward as base
        reward_val = _get_rl_normalized_reward(metrics, default_low_score)

        if reward_process_type == "rl_normalized_reward":
            return reward_val
        elif reward_process_type == "format_reward":
            return reward_val if reward_val in FORMAT_ERRORS else 1.0
        elif reward_process_type == "validation_reward":
            return reward_val if reward_val in ALL_ERROR_CODES else 1.0
        else:
            # Fallback for unknown types
            return reward_val


def _sanitize_reward(reward_val: float, default_low_score: float, clip_min: float = -10.0, clip_max: float = 10.0, clip_finite: bool = True) -> float:
    """Sanitize reward value: handle NaN/Inf and optionally clip to safe range.

    clip_finite=False preserves the raw upstream reward magnitude; used by
    task_reward where upstream TTT-discover semantics (reciprocal rewards, raw
    objective values) may legitimately exceed the legacy [-10, 10] window.
    """
    if not clip_finite:
        return _finite_task_reward(reward_val)

    if math.isnan(reward_val) or math.isinf(reward_val):
        print(f"[WARNING] Invalid reward {reward_val}, using {default_low_score}")
        return default_low_score

    clipped = max(clip_min, min(clip_max, reward_val))
    if abs(reward_val - clipped) > 1e-6:
        print(f"[WARNING] Reward clipped: {reward_val:.2e} -> {clipped:.2f}")
    return clipped


def set_gym(gym):
    global _GYM
    _GYM = gym


def apply_evolving_gym_result(
    args,
    sample,
    result,
    *,
    tt_context=None,
    strict_core_mutations: bool = True,
) -> Dict[str, Any]:
    """Attach a completed gym result to ``sample`` without running evaluation.

    The phased GPU verifier evaluates outside the rollout manager's Gym, then
    adopts/finalizes the result back in that owner process.  Keeping the legacy
    reward, temp-database, artifact, and runtime handling in one helper prevents
    the two execution paths from drifting.
    """
    default_low_score = _failure_reward(args)
    metadata = sample.metadata
    if not isinstance(metadata, dict):
        raise TypeError("sample.metadata must be a dict")
    if tt_context is None:
        tt_context = metadata.get("tt_context")
        audit_meta = metadata.get(AUDIT_METADATA_KEY)
        if isinstance(tt_context, dict) and isinstance(audit_meta, dict):
            tt_context = {**tt_context, **audit_meta}

    metrics = getattr(result, "child_metrics", None) if result is not None else None
    reward_process_type = getattr(_GYM, "reward_process_type", getattr(args, "reward_process_type", None))
    artifacts = getattr(result, "artifacts", None)
    tt_mode = getattr(_GYM, "evolving_gym_mode", getattr(args, "evolving_gym_mode", None))
    if (
        tt_mode == "tt_discover"
        and isinstance(artifacts, Mapping)
        and artifacts.get("infrastructure_status") == "failed"
    ):
        # Match upstream _safe_grade: a recoverable evaluation failure is a
        # zero-reward training sample. Keep diagnostics and an unavailable raw
        # score so this fallback cannot masquerade as a measured task result.
        metrics = dict(metrics) if isinstance(metrics, Mapping) else {}
        metrics.update(reward=0.0, correctness=0.0, validity=0.0, raw_score=None)
        metrics.pop("combined_score", None)
        metrics.pop("rl_normalized_reward", None)
        result.child_metrics = metrics
        if getattr(result, "child_program", None) is not None:
            result.child_program.metrics = metrics
        audit_result = artifacts.get(AUDIT_METADATA_KEY)
        metadata[AUDIT_RESULT_METADATA_KEY] = (
            dict(audit_result) if isinstance(audit_result, Mapping) else {
                "tt_update_status": "infra_error",
                "infra_error_phase": "post_score",
                "error_type": str(artifacts.get("error_type") or "evaluator_infrastructure_error"),
                "entered_parent_buffer_immediate": False,
            }
        )
    missing_metrics = metrics is None or (isinstance(metrics, Mapping) and not metrics)
    if result is None or missing_metrics or (reward_process_type != "task_reward" and not metrics):
        metadata[AUDIT_RESULT_METADATA_KEY] = {
            "tt_update_status": "infra_error",
            "infra_error_phase": "post_score",
            "error_type": "missing_child_metrics",
            "entered_parent_buffer_immediate": False,
        }
        return {getattr(args, "reward_key", "reward"): default_low_score}

    reward_val = _process_reward(metrics, result.parent, reward_process_type, default_low_score)
    reward_val = _sanitize_reward(
        reward_val,
        default_low_score,
        clip_finite=(reward_process_type != "task_reward"),
    )

    # Preserve the legacy rollout contract: every completed child (including a
    # normal evaluator rejection) enters the temporary database.  The main
    # database is still merged only once after the whole rollout closes.
    if getattr(result, "child_program", None) is not None:
        try:
            _GYM.database.add_temp(result.child_program, iteration=len(_GYM.database.programs))
        except ResourceContainmentFatal:
            raise
        except Exception:
            if strict_core_mutations:
                raise
            print("Failed to add completed child to evolving-gym temp database")

    out = {
        getattr(args, "reward_key", "reward"): reward_val,
        "metrics": metrics,
        "child_id": getattr(getattr(result, "child_program", None), "id", None),
        "tt_state_id": tt_context.get("state_id") if isinstance(tt_context, dict) else None,
    }
    if getattr(result, "iteration_time", None) is not None:
        out["iteration_time"] = result.iteration_time
    if getattr(result, "artifacts", None):
        out["artifacts"] = result.artifacts
        if isinstance(result.artifacts, dict) and result.artifacts.get(AUDIT_METADATA_KEY):
            metadata[AUDIT_RESULT_METADATA_KEY] = result.artifacts.get(AUDIT_METADATA_KEY)
    if getattr(result, "runtime_environment_path", None):
        out["runtime_environment_path"] = result.runtime_environment_path
    return out


async def evolving_gym_rm(args, sample) -> Dict[str, Any]:
    """
    Score LLM output using gym and return reward dictionary.
    Convention:
      - Return dict contains at least args.reward_key with scalar reward (e.g., combined_score)
      - Include metrics (complete evaluator stats) and child_id as auxiliary fields
      - Cache child_program for visualization/analysis
    """
    default_low_score = _failure_reward(args)
    if getattr(sample, "metadata", None) is None:
        sample.metadata = {}
    metadata = sample.metadata
    if isinstance(metadata, str):
        # Safety check: some upstream code may serialize to JSON string, don't handle here, use dict default
        assert False, "metadata should not be str"
        metadata = {}
        sample.metadata = metadata

    if _GYM is None:
        if isinstance(metadata, dict):
            metadata[AUDIT_RESULT_METADATA_KEY] = {
                "tt_update_status": "infra_error",
                "infra_error_phase": "pre_selection",
                "error_type": "gym_not_initialized",
                "entered_parent_buffer_immediate": False,
            }
        return {getattr(args, "reward_key", "reward"): default_low_score, "error": "gym_not_initialized"}

    parent_program = metadata.get("parent_program", None)
    if not parent_program:
        metadata[AUDIT_RESULT_METADATA_KEY] = {
            "tt_update_status": "infra_error",
            "infra_error_phase": "post_selection_pre_resolve",
            "error_type": "missing_parent_program",
            "entered_parent_buffer_immediate": False,
        }
        return {getattr(args, "reward_key", "reward"): default_low_score, "error": "missing_parent_program"}

    tt_context = metadata.get("tt_context")
    audit_meta = metadata.get(AUDIT_METADATA_KEY)
    if isinstance(tt_context, dict) and isinstance(audit_meta, dict):
        tt_context = {**tt_context, **audit_meta}

    try:
        # Async evaluation (with semaphore + timeout internally)
        result = await _GYM.response_scorer(
            sample.response or "", parent_program,
            tt_context=tt_context, sampler_save=False,
        )

    except (ResourceContainmentFatal, TaskRewardContractError):
        raise
    except Exception as e:
        print(f"exception in evolving_gym_rm: {e}")
        metadata[AUDIT_RESULT_METADATA_KEY] = {
            "tt_update_status": "infra_error",
            "infra_error_phase": "post_resolve",
            "error_type": f"exception:{str(e)[:200]}",
            "entered_parent_buffer_immediate": False,
        }
        return {getattr(args, "reward_key", "reward"): default_low_score, "error": f"exception:{str(e)[:200]}"}

    return apply_evolving_gym_result(
        args,
        sample,
        result,
        tt_context=tt_context,
        strict_core_mutations=False,
    )
