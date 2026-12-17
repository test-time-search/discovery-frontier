# Modified from the version distributed with ThetaEvolve for Discovery Frontier.
import asyncio
import copy
import inspect
import logging
import time
import uuid
from argparse import Namespace
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import pybase64
import sglang_router
from packaging.version import parse
from tqdm import tqdm

from slime.rollout.base_types import RolloutFnEvalOutput, RolloutFnTrainOutput
from slime.rollout.filter_hub.base_types import MetricGatherer, call_dynamic_filter
from slime.utils.async_utils import run
from slime.utils.data import Dataset
from slime.utils.eval_config import EvalDatasetConfig
from slime.utils.http_utils import get, post
from slime.utils.misc import SingletonMeta, load_function
from slime.utils.processing_utils import (
    build_processor_kwargs,
    encode_image_for_rollout_engine,
    load_processor,
    load_tokenizer,
)
from slime.utils.tt_prompting import build_tt_phase2_prefill, extract_tt_response_text, resolve_tt_stop_token_ids
from slime.utils.types import Sample
from slime.utils.gpu_phased_contract import (
    GPU_PHASED_CANCELLATION_POLL_SECONDS,
    GPU_PHASED_GENERATION_ABORT_TIMEOUT_SECONDS,
    GPU_PHASED_GENERATION_REQUEST_TIMEOUT_SECONDS,
    GPU_PHASED_GENERATION_SAMPLE_TIMEOUT_SECONDS,
)
from slime.rollout.tt_filter_utils import (
    filter_tt_constant_reward_groups,
    is_constant_reward_group,
    log_evolving_gym_rollout_diag,
)
from openevolve.modular_utils.resource_containment import (
    ResourceContainmentFatal,
)

from .rm_hub import async_rm, batched_async_rm

__all__ = [
    "GeneratedRolloutBatch",
    "finalize_phased_rollout",
    "generate_phased_rollout",
    "generate_rollout",
]

logger = logging.getLogger(__name__)

TT_FATAL_DRAIN_TIMEOUT_SECONDS = 10.0


async def _cancel_and_wait_tasks(
    tasks: Any,
    *,
    timeout_seconds: float,
) -> tuple[asyncio.Task, ...]:
    """Cancel tasks and return any that remain live after a hard deadline.

    ``asyncio.wait_for(gather(...))`` is intentionally not used here: when a
    child suppresses cancellation, wait_for waits for that cancellation and
    its apparent timeout becomes unbounded.
    """

    owned = tuple(task for task in tasks if isinstance(task, asyncio.Task))
    for task in owned:
        if not task.done():
            task.cancel()
    if not owned:
        return ()
    done, pending = await asyncio.wait(
        owned,
        timeout=max(0.0, float(timeout_seconds)),
    )
    for task in done:
        if task.cancelled():
            continue
        try:
            task.exception()
        except BaseException:
            pass
    return tuple(task for task in pending if not task.done())


class GenerateState(metaclass=SingletonMeta):
    """
    The global state for the generation process.
    """

    def __init__(self, args: Namespace) -> None:
        # persistent state for the generation process
        self.args = args
        self.tokenizer = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
        self.processor = load_processor(args.hf_checkpoint, trust_remote_code=True)

        tt_stop_token_ids = getattr(args, "rollout_stop_token_ids", None)
        if not tt_stop_token_ids and getattr(args, "tt_renderer_style", None):
            tt_stop_token_ids = resolve_tt_stop_token_ids(self.tokenizer, args.tt_renderer_style)

        self.semaphore = asyncio.Semaphore(
            args.sglang_server_concurrency * args.rollout_num_gpus // args.rollout_num_gpus_per_engine
        )
        self.sampling_params: dict[str, Any] = dict(
            temperature=args.rollout_temperature,
            top_p=args.rollout_top_p,
            top_k=args.rollout_top_k,
            max_new_tokens=args.rollout_max_response_len,
            stop=args.rollout_stop,
            stop_token_ids=tt_stop_token_ids,
            skip_special_tokens=args.rollout_skip_special_tokens,
            no_stop_trim=True,
            spaces_between_special_tokens=False,
        )

        if getattr(args, "sglang_enable_deterministic_inference", False):
            sampling_seed_base = args.rollout_seed
            self.group_sampling_seeds = [sampling_seed_base + i for i in range(args.n_samples_per_prompt)]

        # dp rank balancing
        self.dp_counts = [0] * (args.sglang_dp_size or 1)
        self.dp_rank = 0

        self.reset()

    @contextmanager
    def dp_rank_context(self):
        candidates = [i for i, count in enumerate(self.dp_counts) if count == min(self.dp_counts)]
        dp_rank = int(np.random.choice(candidates))
        self.dp_counts[dp_rank] += 1
        self.dp_rank = dp_rank
        try:
            yield dp_rank
        finally:
            self.dp_counts[dp_rank] -= 1
            assert self.dp_counts[dp_rank] >= 0

    def reset(self) -> None:
        self.remaining_batch_size = 0
        self.pendings = set()
        self.aborted = False

    def submit_generate_tasks(self, samples: list[list[Sample]]) -> None:
        for group in samples:
            self.pendings.add(
                asyncio.create_task(
                    # submit a group of samples as a single task.
                    generate_and_rm_group(
                        self.args,
                        group,
                        sampling_params=self.sampling_params.copy(),
                        evaluation=False,
                    )
                )
            )
        self.remaining_batch_size += len(samples)


@dataclass(slots=True)
class GeneratedRolloutBatch:
    """Generation-only output retained by the rollout-manager owner process."""

    rollout_id: int
    groups: list[list[Sample]]
    metrics: MetricGatherer


class _PhasedCompletionSequence:
    """Allocate a deterministic owner-local sequence at generation completion."""

    def __init__(self) -> None:
        self._next = 0

    def attach(self, sample: Sample) -> None:
        # This method contains no await and is called before leaving both the DP
        # rank context and generation semaphore.  Async completions therefore
        # cannot interleave between response completion and sequence ownership.
        metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
        metadata["tt_gpu_phased_enqueue_sequence"] = self._next
        sample.metadata = metadata
        self._next += 1


def _parse_output_tokens_and_logprobs(output: dict[str, Any]) -> tuple[list[int], list[float]]:
    if "output_token_logprobs" not in output.get("meta_info", {}):
        return [], []
    entries = output["meta_info"]["output_token_logprobs"]
    return [item[1] for item in entries], [item[0] for item in entries]


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (str, int, np.integer)):
        return [value]
    return list(value)


def _tokens_end_with(tokens: list[int], suffix: list[int]) -> bool:
    return bool(suffix) and len(suffix) <= len(tokens) and tokens[-len(suffix) :] == suffix


def _hit_stop_sequence(tokenizer: Any, tokens: list[int], sampling_params: dict[str, Any]) -> bool:
    if not tokens:
        return False

    for stop_token in _as_list(sampling_params.get("stop_token_ids")):
        if isinstance(stop_token, (int, np.integer)):
            if tokens[-1] == stop_token:
                return True
        else:
            stop_token_ids = list(stop_token)
            if _tokens_end_with(tokens, stop_token_ids):
                return True

    for stop in _as_list(sampling_params.get("stop")):
        if isinstance(stop, (int, np.integer)):
            if tokens[-1] == stop:
                return True
            continue
        stop_tokens = tokenizer.encode(stop, add_special_tokens=False)
        if _tokens_end_with(tokens, stop_tokens):
            return True

    return False


def _should_run_tt_phase2(
    args: Namespace,
    evaluation: bool,
    generated_tokens: int,
    requested_tokens: int,
    hit_stop_sequence: bool = False,
) -> bool:
    if evaluation:
        return False
    if not getattr(args, "tt_enable_two_phase", False):
        return False
    if requested_tokens <= 0:
        return False
    if hit_stop_sequence:
        return False
    # If sampling stopped early, we assume a stop condition was reached.
    return generated_tokens >= requested_tokens


async def generate(args: Namespace, sample: Sample, sampling_params: dict[str, Any], evaluation: bool = False) -> Sample:
    """Generate using traditional SGLang router with token-based workflow"""
    if args.ci_test:
        assert isinstance(sample.prompt, str)

    state = GenerateState(args)
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"

    assert (
        sample.status == Sample.Status.PENDING or sample.status == Sample.Status.ABORTED
    ), f"Sample status is {sample.status}"

    if state.processor:
        processor_kwargs = build_processor_kwargs(sample.multimodal_inputs)
        processor_output = state.processor(text=sample.prompt, **processor_kwargs)
        prompt_ids = processor_output["input_ids"][0]
        sample.multimodal_train_inputs = {
            k: v for k, v in processor_output.items() if k not in ["input_ids", "attention_mask"]
        } or None
    else:
        prompt_ids = state.tokenizer.encode(sample.prompt, add_special_tokens=False)

    if len(sample.response) > 0:
        sampling_params["max_new_tokens"] -= len(sample.tokens) - len(prompt_ids)

    initial_response_empty = len(sample.response) == 0

    # Optional TT two-phase budget for phase1.
    requested_phase1_tokens = sampling_params["max_new_tokens"]
    if getattr(args, "tt_enable_two_phase", False) and not evaluation:
        prompt_len = len(sample.tokens) if len(sample.response) > 0 else len(prompt_ids)
        phase1_max_tokens = int(getattr(args, "tt_phase1_max_tokens", 26000))
        phase1_budget = phase1_max_tokens - int(prompt_len)
        if phase1_budget <= 0:
            raise ValueError(f"Prompt length {prompt_len} exceeds phase1_max_tokens {phase1_max_tokens}.")
        if phase1_budget > 0:
            if getattr(args, "tt_phase1_ignore_rollout_max_response_len", False):
                sampling_params["max_new_tokens"] = phase1_budget
            else:
                sampling_params["max_new_tokens"] = min(sampling_params["max_new_tokens"], phase1_budget)
        requested_phase1_tokens = sampling_params["max_new_tokens"]

    assert (
        sampling_params["max_new_tokens"] >= 0
    ), f"max_new_tokens: {sampling_params['max_new_tokens']} should not be less than 0"
    if sampling_params["max_new_tokens"] == 0:
        sample.status = Sample.Status.TRUNCATED
        return sample

    # Prepare payload for sglang server
    payload = {
        "sampling_params": sampling_params,
        "return_logprob": True,
    }

    if args.use_rollout_routing_replay:
        payload["return_routed_experts"] = True

    if sample.multimodal_inputs and sample.multimodal_inputs["images"]:
        image_data = sample.multimodal_inputs["images"]
        payload["image_data"] = [encode_image_for_rollout_engine(image) for image in image_data]

    # Use existing tokens for multi-turn or tokenize the new prompt
    if len(sample.response) > 0:
        payload["input_ids"] = sample.tokens
        generation_start_idx = len(sample.tokens)
    else:
        payload["input_ids"] = prompt_ids
        if not sample.tokens:  # Initialize sample.tokens for the first turn
            sample.tokens = prompt_ids
        generation_start_idx = len(prompt_ids)

    # Use session_id for consistent hashing routing if router uses consistent_hashing policy
    headers = None
    if args.sglang_router_policy == "consistent_hashing" and sample.session_id:
        headers = {"X-SMG-Routing-Key": sample.session_id}

    phased_post_kwargs = (
        {
            "max_retries": 1,
            "timeout": GPU_PHASED_GENERATION_REQUEST_TIMEOUT_SECONDS,
        }
        if getattr(args, "tt_gpu_phased_verifier", False)
        else {}
    )
    phase1_started_at = time.time()
    output = await post(url, payload, headers=headers, **phased_post_kwargs)
    phase1_received_at = time.time()

    phase1_diagnostic = phase2_diagnostic = None
    diagnostics_dir = getattr(args, "tt_generation_diagnostics_dir", None)
    if diagnostics_dir:
        from slime.utils.tt_generation_diagnostics import GenerationPhaseDiagnostic

        phase1_diagnostic = GenerationPhaseDiagnostic(
            diagnostics_dir, sample=sample, payload=payload, output=output,
            phase="phase1", evaluation=evaluation, renderer_style=getattr(args, "tt_renderer_style", None),
            started_at_unix_s=phase1_started_at, response_received_at_unix_s=phase1_received_at,
            persist_input_ids=getattr(args, "tt_capture_input_ids", False),
        )

    new_response_tokens: list[int] = []
    if args.use_slime_router and "RadixTreeMiddleware" in args.slime_router_middleware_paths:
        from slime.router.middleware_hub.radix_tree_middleware import postprocess_sample_with_radix_tree

        sample = await postprocess_sample_with_radix_tree(args, sample, output)
        generated_tokens = 0
    else:
        try:
            new_response_tokens, new_response_log_probs = _parse_output_tokens_and_logprobs(output)
        except Exception as exc:
            if phase1_diagnostic is not None:
                phase1_diagnostic.parsing_failed(exc)
            raise
        generated_tokens = len(new_response_tokens)

        # Update sample with tokens directly - avoiding re-tokenization
        sample.tokens = sample.tokens + new_response_tokens
        sample.response_length += len(new_response_tokens)
        sample.response += output["text"]

        # When partial rollout and masking off policy is enabled, update the loss mask
        if sample.loss_mask is not None:
            sample.loss_mask += [1] * len(new_response_tokens)

        if sample.rollout_log_probs is None:
            sample.rollout_log_probs = []
        sample.rollout_log_probs += new_response_log_probs

    if "routed_experts" in output["meta_info"]:
        sample.rollout_routed_experts = np.frombuffer(
            pybase64.b64decode(output["meta_info"]["routed_experts"].encode("ascii")),
            dtype=np.int32,
        ).reshape(
            len(sample.tokens) - 1,
            args.num_layers,
            args.moe_router_topk,
        )

    sample.update_from_meta_info(args, output["meta_info"])

    # Optional phase2 for TT: force a final answer after thinking-budget exhaustion.
    run_phase2 = _should_run_tt_phase2(
        args,
        evaluation=evaluation,
        generated_tokens=generated_tokens,
        requested_tokens=requested_phase1_tokens,
        hit_stop_sequence=_hit_stop_sequence(state.tokenizer, new_response_tokens, sampling_params),
    )
    phase_metrics = None
    if (
        getattr(args, "tt_enable_two_phase", False)
        and not evaluation
        and not getattr(args, "partial_rollout", False)
        and not (args.use_slime_router and "RadixTreeMiddleware" in args.slime_router_middleware_paths)
    ):
        # Preserve both request outcomes: phase2 overwrites sample.status.  These
        # observations do not alter generation, filtering, or loss masks.
        phase_metrics = {
            "phase1_requested_tokens": requested_phase1_tokens,
            "phase1_generated_tokens": generated_tokens,
            "phase1_budget_hit": run_phase2,
            "forced_final_prefill": False,
            "phase2_started": False,
            "phase2_requested_tokens": 0,
            "phase2_generated_tokens": 0,
            "phase2_truncated": False,
            "phase2_no_budget": False,
        }
        if sample.metadata is None:
            sample.metadata = {}
        sample.metadata["tt_two_phase"] = phase_metrics

    if phase1_diagnostic is not None:
        phase1_diagnostic.parsed(sample, new_response_tokens, run_phase2=run_phase2)

    if run_phase2:
        phase2_prefill_text = build_tt_phase2_prefill(
            state.tokenizer,
            getattr(args, "tt_renderer_style", None),
            new_response_tokens,
        )
        prefill_tokens = (
            state.tokenizer.encode(phase2_prefill_text, add_special_tokens=False)
            if phase2_prefill_text is not None
            else []
        )
        context_remaining = (
            int(getattr(args, "tt_context_window", 32768))
            - len(sample.tokens)
            - len(prefill_tokens)
            - int(getattr(args, "tt_context_buffer", 50))
        )
        response_remaining = int(getattr(args, "rollout_max_response_len")) - sample.response_length - len(prefill_tokens)
        phase2_max_tokens = min(context_remaining, response_remaining)
        if phase_metrics is not None:
            phase_metrics["phase2_requested_tokens"] = max(0, phase2_max_tokens)
            phase_metrics["phase2_no_budget"] = phase2_max_tokens <= 0

        if phase2_max_tokens <= 0:
            sample.status = Sample.Status.TRUNCATED
            if response_remaining <= 0:
                sample.metadata["tt_response_cap_truncated"] = True
            else:
                sample.metadata["tt_context_cap_truncated"] = True

        if phase2_max_tokens > 0:
            if phase_metrics is not None:
                phase_metrics["phase2_started"] = True
                # A budget hit may occur after a natural </think>.  Count an
                # inserted final-answer prefill separately from budget hits.
                phase_metrics["forced_final_prefill"] = phase2_prefill_text is not None
            if sample.loss_mask is None:
                sample.loss_mask = [1] * sample.response_length
            if sample.rollout_log_probs is None:
                sample.rollout_log_probs = []
            phase2_sampling_params = sampling_params.copy()
            phase2_sampling_params["max_new_tokens"] = phase2_max_tokens

            phase2_payload = {
                "sampling_params": phase2_sampling_params,
                "return_logprob": True,
                "input_ids": sample.tokens + prefill_tokens,
            }
            if args.use_rollout_routing_replay:
                phase2_payload["return_routed_experts"] = True
            if sample.multimodal_inputs and sample.multimodal_inputs["images"]:
                image_data = sample.multimodal_inputs["images"]
                phase2_payload["image_data"] = [encode_image_for_rollout_engine(image) for image in image_data]

            phase2_started_at = time.time()
            phase2_output = await post(
                url,
                phase2_payload,
                headers=headers,
                **phased_post_kwargs,
            )
            phase2_received_at = time.time()
            if diagnostics_dir:
                phase2_diagnostic = GenerationPhaseDiagnostic(
                    diagnostics_dir, sample=sample, payload=phase2_payload, output=phase2_output,
                    phase="phase2", evaluation=evaluation, renderer_style=getattr(args, "tt_renderer_style", None),
                    started_at_unix_s=phase2_started_at, response_received_at_unix_s=phase2_received_at,
                    persist_input_ids=getattr(args, "tt_capture_input_ids", False),
                )
            try:
                phase2_tokens, phase2_log_probs = _parse_output_tokens_and_logprobs(phase2_output)
            except Exception as exc:
                if phase2_diagnostic is not None:
                    phase2_diagnostic.parsing_failed(exc)
                raise

            sample.tokens = sample.tokens + prefill_tokens + phase2_tokens
            sample.response_length += len(prefill_tokens) + len(phase2_tokens)
            if phase2_prefill_text is not None:
                sample.response += phase2_prefill_text
            sample.response += phase2_output["text"]
            sample.loss_mask += [0] * len(prefill_tokens) + [1] * len(phase2_tokens)
            sample.rollout_log_probs += [0.0] * len(prefill_tokens) + phase2_log_probs

            if "routed_experts" in phase2_output.get("meta_info", {}):
                sample.rollout_routed_experts = np.frombuffer(
                    pybase64.b64decode(phase2_output["meta_info"]["routed_experts"].encode("ascii")),
                    dtype=np.int32,
                ).reshape(
                    len(sample.tokens) - 1,
                    args.num_layers,
                    args.moe_router_topk,
                )

            sample.update_from_meta_info(args, phase2_output["meta_info"])
            if phase_metrics is not None:
                phase_metrics["phase2_generated_tokens"] = len(phase2_tokens)
                phase_metrics["phase2_truncated"] = sample.status == Sample.Status.TRUNCATED
            if sample.status == Sample.Status.TRUNCATED:
                if response_remaining <= context_remaining:
                    sample.metadata["tt_response_cap_truncated"] = True
                else:
                    sample.metadata["tt_context_cap_truncated"] = True

            if phase2_diagnostic is not None:
                phase2_diagnostic.parsed(
                    sample, phase2_tokens, forced_final_prefill=phase2_prefill_text,
                    prefill_token_count=len(prefill_tokens),
                )

    if getattr(args, "tt_renderer_style", None) and initial_response_empty:
        sample.response = extract_tt_response_text(
            state.tokenizer,
            args.tt_renderer_style,
            sample.tokens[generation_start_idx:],
        )

    for diagnostic in (phase1_diagnostic, phase2_diagnostic):
        if diagnostic is not None:
            diagnostic.finalized(
                sample, renderer_applied=bool(getattr(args, "tt_renderer_style", None) and initial_response_empty),
            )

    return sample


def _collect_tt_two_phase_metrics(args: Namespace, all_groups: list) -> dict[str, int | float]:
    """Summarize all generated candidates, including groups excluded from training.

    phase1 ratios use observed_count; phase2 ratios use phase2_started_count.
    Uninstrumented custom/partial samples are reported as unobserved rather than
    silently counted as non-truncated.  This is not a pure thinking-token count:
    phase1 can already include final-answer tokens after a natural </think>.
    """
    if not getattr(args, "tt_enable_two_phase", False):
        return {}
    pending = list(all_groups)
    generated_count = 0
    observed = []
    while pending:
        item = pending.pop()
        if isinstance(item, list):
            pending.extend(item)
            continue
        generated_count += 1
        observation = (item.metadata or {}).get("tt_two_phase")
        if isinstance(observation, dict):
            observed.append(observation)

    started = [item for item in observed if item["phase2_started"]]
    budget_hits = sum(item["phase1_budget_hit"] for item in observed)
    phase2_truncated = sum(item["phase2_truncated"] for item in started)
    values = {
        "generated_count": generated_count,
        "observed_count": len(observed),
        "phase1_budget_hit_count": budget_hits,
        "phase1_budget_hit_ratio": budget_hits / len(observed) if observed else 0.0,
        "forced_final_prefill_count": sum(item["forced_final_prefill"] for item in observed),
        "phase2_started_count": len(started),
        "phase2_truncated_count": phase2_truncated,
        "phase2_truncated_ratio": phase2_truncated / len(started) if started else 0.0,
        "phase2_no_budget_count": sum(item["phase2_no_budget"] for item in observed),
    }
    for phase, population in (("phase1", observed), ("phase2", started)):
        for kind in ("requested", "generated"):
            name = f"{phase}_{kind}_tokens"
            values[f"{name}_mean"] = (
                sum(item[name] for item in population) / len(population) if population else 0.0
            )
    return {f"rollout/tt_two_phase/{key}": value for key, value in values.items()}


async def _generate_only_for_gpu_phased_verifier(
    args: Namespace,
    sample: Sample,
    sampling_params: dict[str, Any],
    completion_sequence: _PhasedCompletionSequence,
) -> Sample:
    """Generate one fresh TT sample without invoking any reward model."""
    if sample.status in {Sample.Status.COMPLETED, Sample.Status.TRUNCATED}:
        raise RuntimeError("phased GPU verifier requires fresh generation samples")
    if getattr(args, "custom_generate_function_path", None) is not None or getattr(
        sample, "generate_function_path", None
    ) is not None:
        raise RuntimeError("phased GPU verifier does not support custom generation functions")

    state = GenerateState(args)
    async with state.semaphore:
        if state.aborted:
            sample.status = Sample.Status.ABORTED
            return sample
        with state.dp_rank_context():
            sample = await asyncio.wait_for(
                generate(args, sample, sampling_params, evaluation=False),
                timeout=GPU_PHASED_GENERATION_SAMPLE_TIMEOUT_SECONDS,
            )
            completion_sequence.attach(sample)
    return sample


async def _generate_only_group_for_gpu_phased_verifier(
    args: Namespace,
    group: list[Sample],
    sampling_params: dict[str, Any],
    completion_sequence: _PhasedCompletionSequence,
) -> list[Sample]:
    state = GenerateState(args)
    for sample in group:
        if sample.session_id is None:
            sample.session_id = str(uuid.uuid4())
    tasks = []
    for index, sample in enumerate(group):
        current_sampling_params = sampling_params.copy()
        if getattr(args, "sglang_enable_deterministic_inference", False):
            current_sampling_params["sampling_seed"] = state.group_sampling_seeds[index]
        tasks.append(
            asyncio.create_task(
                _generate_only_for_gpu_phased_verifier(
                    args,
                    sample,
                    current_sampling_params,
                    completion_sequence,
                )
            )
        )
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        # ``gather`` propagates the first child failure without cancelling its
        # siblings.  Drain every child task before the group task closes so a
        # last-group failure cannot leave a live HTTP generation request hidden
        # from the outer pending-group set.
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


def _validate_gpu_phased_rollout_hooks(args: Namespace) -> None:
    incompatible = {
        "partial_rollout": bool(getattr(args, "partial_rollout", False)),
        "group_rm": bool(getattr(args, "group_rm", False)),
        "buffer_filter_path": getattr(args, "buffer_filter_path", None) is not None,
        "custom_generate_function_path": getattr(args, "custom_generate_function_path", None) is not None,
        "dynamic_sampling_filter_path": getattr(args, "dynamic_sampling_filter_path", None) is not None,
        "rollout_sample_filter_path": getattr(args, "rollout_sample_filter_path", None) is not None,
        "rollout_all_samples_process_path": getattr(args, "rollout_all_samples_process_path", None) is not None,
    }
    enabled = sorted(name for name, value in incompatible.items() if value)
    if enabled:
        raise RuntimeError("phased GPU verifier is incompatible with: " + ", ".join(enabled))
    if getattr(args, "evolving_gym_mode", None) != "tt_discover":
        raise RuntimeError("phased GPU verifier requires evolving_gym_mode=tt_discover")
    if not getattr(args, "evolving_gym", False) or getattr(args, "rm_type", None) != "evolving-gym":
        raise RuntimeError("phased GPU verifier requires the evolving-gym reward path")


async def generate_phased_rollout_async(
    args: Namespace,
    rollout_id: int,
    data_source: Any,
    cancellation_requested: Any = None,
) -> GeneratedRolloutBatch:
    """Complete the whole generation phase while leaving Gym state untouched."""
    _validate_gpu_phased_rollout_hooks(args)
    state = GenerateState(args)
    if state.pendings:
        raise RuntimeError("phased generation started with pending rollout requests")
    state.reset()
    metrics = MetricGatherer()
    completion_sequence = _PhasedCompletionSequence()
    target_parent_count = int(args.rollout_batch_size)

    manager = getattr(data_source, "evolving_gym_manager", None)
    if manager is None:
        raise RuntimeError("phased GPU verifier requires an evolving-gym manager")
    manager.begin_tt_execution_rollout(rollout_id)
    groups = data_source.get_samples(target_parent_count)
    if not groups:
        raise ValueError("phased GPU generation selected zero parent groups")

    sampling_params = state.sampling_params.copy()
    for group in groups:
        state.pendings.add(
            asyncio.create_task(
                _generate_only_group_for_gpu_phased_verifier(
                    args,
                    group,
                    sampling_params,
                    completion_sequence,
                )
            )
        )

    completed_groups: list[list[Sample]] = []
    try:
        while state.pendings:
            if cancellation_requested is not None and cancellation_requested():
                raise RuntimeError(
                    "phased GPU verifier task was canceled during generation"
                )
            done, state.pendings = await asyncio.wait(
                state.pendings,
                timeout=GPU_PHASED_CANCELLATION_POLL_SECONDS,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in done:
                group = task.result()
                if len(group) != args.n_samples_per_prompt:
                    raise RuntimeError(
                        "phased generation group cardinality mismatch: "
                        f"{len(group)} != {args.n_samples_per_prompt}"
                    )
                if any(sample.status == Sample.Status.ABORTED for sample in group):
                    raise RuntimeError("phased generation returned an aborted sample")
                completed_groups.append(group)
    except BaseException:
        # Send abort-all even when the failed task was the final group removed
        # from ``state.pendings``.  Its group helper has already cancelled and
        # drained local child tasks, but SGLang still needs an explicit request
        # to stop any server-side generation work.
        abort_deadline = (
            time.monotonic() + GPU_PHASED_GENERATION_ABORT_TIMEOUT_SECONDS
        )
        try:
            if not state.aborted:
                await asyncio.wait_for(
                    abort(args, rollout_id),
                    timeout=max(0.001, abort_deadline - time.monotonic()),
                )
        except Exception:
            logger.exception("Failed to abort outstanding phased generation requests")
        finally:
            # If router discovery or abort-all itself failed, ``abort`` may not
            # have reached its pending-task drain.  Never let ``state.reset``
            # discard live group tasks; cancellation propagates into each group
            # helper, which drains its child requests before returning.
            outstanding = tuple(state.pendings)
            for task in outstanding:
                if not task.done():
                    task.cancel()
            if outstanding:
                remaining = max(0.001, abort_deadline - time.monotonic())
                try:
                    await asyncio.wait_for(
                        asyncio.gather(*outstanding, return_exceptions=True),
                        timeout=remaining,
                    )
                except asyncio.TimeoutError:
                    logger.error(
                        "Timed out draining phased generation tasks; engine cleanup is required"
                    )
            state.pendings.clear()
        raise
    finally:
        state.reset()

    completed_groups.sort(key=lambda group: min(sample.index for sample in group))
    expected_children = len(groups) * int(args.n_samples_per_prompt)
    actual_children = sum(len(group) for group in completed_groups)
    if actual_children != expected_children:
        raise RuntimeError(
            f"phased generation child cardinality mismatch: {actual_children} != {expected_children}"
        )
    return GeneratedRolloutBatch(rollout_id=rollout_id, groups=completed_groups, metrics=metrics)


def generate_phased_rollout(
    args: Namespace,
    rollout_id: int,
    data_source: Any,
    cancellation_requested: Any = None,
) -> GeneratedRolloutBatch:
    return run(
        generate_phased_rollout_async(
            args,
            rollout_id,
            data_source,
            cancellation_requested,
        )
    )


async def generate_and_rm(
    args: Namespace,
    sample: Sample | list[Sample],
    sampling_params: dict[str, Any],
    evaluation: bool = False,
) -> Sample | list[Sample]:
    # mask previous off-policy generation for partial rollout
    if args.partial_rollout and args.mask_offpolicy_in_partial_rollout and sample.response_length > 0:
        sample.loss_mask = [0] * sample.response_length

    # For samples with existing response, check if they're complete
    if sample.status == Sample.Status.COMPLETED or sample.status == Sample.Status.TRUNCATED:
        assert sample.response is not None
        if not args.group_rm:
            assert sample.reward is not None
        return sample

    state = GenerateState(args)

    # generate
    async with state.semaphore:
        if state.aborted:
            sample.status = Sample.Status.ABORTED
            return sample

        with state.dp_rank_context() as _:
            # Check sample.generate_function_path for per-sample custom_generate_function_path (e.g., from eval dataset config)
            custom_func_path = getattr(sample, "generate_function_path", None) or args.custom_generate_function_path

            if custom_func_path is not None:
                custom_generate_func = load_function(custom_func_path)
                # if signature has evaluation, pass evaluation
                if "evaluation" in inspect.signature(custom_generate_func).parameters:
                    sample = await custom_generate_func(args, sample, sampling_params, evaluation=evaluation)
                else:
                    sample = await custom_generate_func(args, sample, sampling_params)
            else:
                sample = await generate(args, sample, sampling_params, evaluation=evaluation)

    # for the rm that need the whole group, we will not do the rm here
    if args.group_rm:
        return sample

    # multi samples
    if isinstance(sample, list):
        samples = sample
        if any([sample.status == Sample.Status.ABORTED for sample in samples]):
            return samples

        # for multi agent system, the reward of some sample is calculated during generation.
        samples_need_reward = [sample for sample in samples if sample.reward is None]
        rewards = await batched_async_rm(args, samples_need_reward)
        for sample, reward in zip(samples_need_reward, rewards, strict=False):
            sample.reward = reward
        return samples
    else:
        if sample.status == Sample.Status.ABORTED:
            return sample
        # for multi-turn environment, a reward could be assigned to the agent.
        if sample.reward is None:
            sample.reward = await async_rm(args, sample)

    return sample


async def generate_and_rm_group(
    args: Namespace, group: list[Sample], sampling_params: dict[str, Any], evaluation: bool = False
) -> list[Sample]:
    state = GenerateState(args)

    if state.aborted:
        return group

    # Generate a unique session_id for each sample in the group
    for sample in group:
        if sample.session_id is None:
            sample.session_id = str(uuid.uuid4())

    tasks = []
    for idx, sample in enumerate(group):
        current_sampling_params = sampling_params.copy()
        if getattr(args, "sglang_enable_deterministic_inference", False):
            seed = state.group_sampling_seeds[idx]
            current_sampling_params["sampling_seed"] = seed
        tasks.append(
            asyncio.create_task(generate_and_rm(args, sample, current_sampling_params, evaluation=evaluation))
        )

    try:
        group = await asyncio.gather(*tasks)
    except BaseException as exc:
        pending = await _cancel_and_wait_tasks(
            tasks,
            timeout_seconds=TT_FATAL_DRAIN_TIMEOUT_SECONDS,
        )
        if pending:
            diagnostics = {
                "pending_sample_task_count": len(pending),
            }
            raise ResourceContainmentFatal(
                "sample_task_drain_timeout",
                "sample generation/reward tasks did not drain after cancellation",
                diagnostics=diagnostics,
            ) from exc
        raise

    # for the rm that need the whole group, we will do the rm here
    if not state.aborted and args.group_rm:
        rewards = await batched_async_rm(args, group)
        for sample, reward in zip(group, rewards, strict=False):
            sample.reward = reward

    return group


async def _request_sglang_abort_all(args: Namespace) -> None:
    if parse(sglang_router.__version__) <= parse("0.2.1") or args.use_slime_router:
        response = await get(f"http://{args.sglang_router_ip}:{args.sglang_router_port}/list_workers")
        urls = response["urls"]
    else:
        response = await get(f"http://{args.sglang_router_ip}:{args.sglang_router_port}/workers")
        urls = [worker["url"] for worker in response["workers"]]

    logger.info(f"Abort request for {urls}")
    await asyncio.gather(*[post(f"{url}/abort_request", {"abort_all": True}) for url in urls])


async def abort(args: Namespace, rollout_id: int) -> list[list[Sample]]:
    aborted_samples = []

    state = GenerateState(args)
    if not state.aborted:
        state.aborted = True

    await _request_sglang_abort_all(args)

    # make sure all the pending tasks are finished
    count = 0
    while state.pendings:
        done, state.pendings = await asyncio.wait(state.pendings, return_when=asyncio.FIRST_COMPLETED)

        if not args.partial_rollout:
            continue

        # for partial rollout, collect the partial samples into the data buffer
        for task in done:
            group = task.result()
            for sample in group:
                if sample.response and "start_rollout_id" not in sample.metadata:
                    sample.metadata["start_rollout_id"] = rollout_id
            aborted_samples.append(group)
            count += len(group)

    if args.partial_rollout:
        logger.info(f"Collected {count} partial samples into the data buffer")

    return aborted_samples


async def _commit_evolving_gym_rollout(
    args: Namespace,
    rollout_id: int,
    data_source: Any,
    all_data: list[list[Sample]],
    train_data: list[list[Sample]],
) -> None:
    """Commit one fully closed rollout in the RolloutManager owner process."""
    assert args.rm_type == "evolving-gym", f"evolving_gym is only supported for evolving-gym, got {args.rm_type}"
    manager = getattr(data_source, "evolving_gym_manager", None)
    if manager is None or manager.gym is None:
        raise RuntimeError("data_source must own an initialized evolving gym")
    gym = manager.gym
    ac_task = gym._ac_builder_mode() if hasattr(gym, "_ac_builder_mode") else None
    if ac_task:
        log_evolving_gym_rollout_diag(ac_task, all_data)

    try:
        gym.database.update_database_from_temp(verbose=True)
        if getattr(gym, "_tt_sampler", None) is not None:
            if getattr(args, "tt_execution_evidence_v2_enabled", False):
                gym.flush_tt_sampler_execution(rollout_id, defer_evidence_completion=True)
            else:
                gym.flush_tt_sampler_execution(rollout_id)
            logger.info("Flushed TT state sampler after rollout %s database update", rollout_id)
    except Exception:
        # Database merge and sampler flush are the durable core commit.  The
        # caller poisons the run on failure; never continue to train/save.
        raise

    if getattr(args, "tt_execution_evidence_v2_enabled", False):
        try:
            evidence_dir = gym.write_tt_execution_evidence_v2_rollout(
                all_data=all_data,
                train_data=train_data,
                train_reward_key=getattr(args, "reward_key", "reward"),
            )
            if evidence_dir:
                logger.info("Wrote TT execution evidence for rollout %s to %s", rollout_id, evidence_dir)
        except Exception:
            status = gym.tt_evidence_status() if hasattr(gym, "tt_evidence_status") else None
            logger.exception(
                "TT evidence write failed for rollout %s; evidence_status=%s",
                rollout_id,
                status,
            )
    print(f"[SUCCESS] Rollout {rollout_id} database update")

    # Recording/runtime snapshots are observational and remain fail-soft.
    if getattr(args, "evolving_gym_record", False) and gym.recording_enabled:
        try:
            reward_key = getattr(args, "reward_key", "reward")
            flat: list[float] = []
            for group in train_data:
                for sample in group:
                    reward = sample.reward
                    if isinstance(reward, dict):
                        reward = reward.get(reward_key, 0.0)
                    flat.append(float(reward) if isinstance(reward, (int, float)) else 0.0)
            total = len(flat)
            step_metrics = {
                "rollout_id": rollout_id,
                "batch_operations": sum(len(group) for group in train_data),
                "avg_reward": (sum(flat) / total) if total else 0.0,
                "success_rate": (sum(1 for value in flat if value > 0.0) / total) if total else 0.0,
                "database_size": len(gym.database.programs),
            }
            gym.record_progress(
                training_step=rollout_id,
                step_metrics=step_metrics,
                save_checkpoint=False,
                save_historical_records=False,
            )
            if gym.recording_enabled and gym._recorder:
                gym._recorder.print_database_score_distribution()
                gym.database.log_island_status()
            reinit_happened = await gym.check_and_reinit_database(
                current_step=rollout_id,
                add_historical_good_programs=getattr(args, "evolving_gym_add_historical_programs", 0),
                verbose=True,
            )
            if reinit_happened and gym.recording_enabled and gym._recorder:
                gym._recorder.print_database_score_distribution()
        except Exception:
            logger.exception("EvolvingGym observational recording failed at rollout %s", rollout_id)


async def finalize_phased_rollout_async(
    args: Namespace,
    rollout_id: int,
    data_source: Any,
    generated: GeneratedRolloutBatch,
) -> RolloutFnTrainOutput:
    """Filter and durably commit a phased rollout after every child is closed."""
    if generated.rollout_id != rollout_id:
        raise RuntimeError(
            f"generated rollout identity mismatch: {generated.rollout_id} != {rollout_id}"
        )
    all_data = list(generated.groups)
    if not all_data or any(sample.reward is None for group in all_data for sample in group):
        raise RuntimeError("phased rollout cannot commit before every child has a reward")

    if getattr(args, "tt_remove_constant_reward_groups", False):
        reward_key = getattr(args, "reward_key", "reward")
        data = filter_tt_constant_reward_groups(all_data, reward_key, generated.metrics)
    else:
        data = list(all_data)
    if not data:
        logger.warning("All TT groups were filtered; keeping the first submitted group to avoid an empty train batch.")
        data = all_data[:1]

    data.sort(key=lambda group: group[0][0].index if isinstance(group[0], list) else group[0].index)
    await _commit_evolving_gym_rollout(args, rollout_id, data_source, all_data, data)
    return RolloutFnTrainOutput(
        samples=data,
        metrics=generated.metrics.collect() | _collect_tt_two_phase_metrics(args, all_data),
    )


def finalize_phased_rollout(
    args: Namespace,
    rollout_id: int,
    data_source: Any,
    generated: GeneratedRolloutBatch,
) -> RolloutFnTrainOutput:
    return run(finalize_phased_rollout_async(args, rollout_id, data_source, generated))


async def generate_rollout_async(
    args: Namespace, rollout_id: int, data_source: Any
) -> tuple[RolloutFnTrainOutput, list[list[Sample]]]:
    """An example to implement the generate_rollout function for an rule based rm rollout generation.

    Args:
        args: the whole args
        rollout_id: int, the id of the rollout, used for deterministic data generation
        data_source: rollout data source object with `get_samples(...)`

    Returns:
        tuple[RolloutFnTrainOutput, list[list[Sample]]]:
            - data: a list of groups of samples generated by the rollout, length equals `rollout_batch_size`
            - aborted_samples: any partial groups collected during abort when partial_rollout is enabled
    """
    assert (
        (args.rollout_global_dataset and not args.evolving_gym)
        or (not args.rollout_global_dataset and args.evolving_gym)
    ), "Exactly one of global_dataset / evolving_gym must be enabled."

    state = GenerateState(args)

    # instantiate data filters
    dynamic_filter = (
        load_function(args.dynamic_sampling_filter_path) if args.dynamic_sampling_filter_path is not None else None
    )

    metric_gatherer = MetricGatherer()
    tt_no_refill = getattr(args, "evolving_gym_mode", "") == "tt_discover"
    if getattr(args, "tt_batch_audit_enabled", False):
        raise ValueError("Legacy evidence writing is retired; use execution-evidence V2.")

    # target_data_size is the total number of valid samples to get
    target_data_size = args.rollout_batch_size

    data = []
    all_data = []
    do_print = True
    pbar = tqdm(total=target_data_size * args.n_samples_per_prompt, desc="Rollout generation")

    def _abort_tt_execution(
        reason: str,
        exc: BaseException,
        *,
        terminal_event: dict[str, Any] | None = None,
    ) -> None:
        manager = getattr(data_source, "evolving_gym_manager", None)
        gym = getattr(manager, "gym", None)
        if gym is None:
            raise ResourceContainmentFatal(
                "evidence_owner_missing",
                "TT rollout failure has no Gym evidence owner",
                diagnostics={"rollout_id": rollout_id},
            ) from exc
        try:
            gym.abort_tt_execution_rollout(
                rollout_id=rollout_id,
                reason=reason,
                terminal_event=terminal_event,
            )
        except BaseException as evidence_exc:
            status = gym.tt_evidence_status() if hasattr(gym, "tt_evidence_status") else None
            raise ResourceContainmentFatal(
                "evidence_incomplete_seal_failed",
                "failed to seal incomplete TT evidence after structured drain",
                diagnostics={
                    "rollout_id": rollout_id,
                    "evidence_status": status,
                    "exception_type": type(evidence_exc).__name__,
                },
            ) from evidence_exc

        evidence_required = bool(getattr(gym, "tt_execution_evidence_v2_enabled", False))
        status = gym.tt_evidence_status() if hasattr(gym, "tt_evidence_status") else None
        if evidence_required and (
            not isinstance(status, dict) or status.get("state") != "incomplete"
        ):
            raise ResourceContainmentFatal(
                "evidence_incomplete_seal_unverified",
                "TT evidence owner did not report an incomplete terminal state",
                diagnostics={"rollout_id": rollout_id, "evidence_status": status},
            ) from exc

    async def _drain_failed_tt_rollout(exc: BaseException) -> None:
        state.aborted = True
        drain_failure: ResourceContainmentFatal | None = None
        if (
            isinstance(exc, ResourceContainmentFatal)
            and exc.reason_code == "sample_task_drain_timeout"
        ):
            # Inner sample tasks detached from their failed group after
            # suppressing cancellation.  The outer registry cannot prove they
            # are gone, so evidence must remain unsealed for actor fail-stop.
            drain_failure = exc
        abort_error: str | None = None
        abort_task = asyncio.create_task(_request_sglang_abort_all(args))
        _abort_done, abort_pending = await asyncio.wait(
            {abort_task},
            timeout=TT_FATAL_DRAIN_TIMEOUT_SECONDS,
        )
        if abort_pending:
            still_pending = await _cancel_and_wait_tasks(
                abort_pending,
                timeout_seconds=1.0,
            )
            abort_error = "TimeoutError: SGLang abort-all request exceeded deadline"
            if still_pending and drain_failure is None:
                drain_failure = ResourceContainmentFatal(
                    "sglang_abort_task_drain_timeout",
                    "SGLang abort task suppressed cancellation",
                    diagnostics={"rollout_id": rollout_id},
                )
        else:
            try:
                abort_task.result()
            except BaseException as abort_exc:
                abort_error = f"{type(abort_exc).__name__}: {abort_exc}"
                logger.exception("Failed to send bounded SGLang abort-all request")

        outstanding = tuple(state.pendings)
        pending = await _cancel_and_wait_tasks(
            outstanding,
            timeout_seconds=TT_FATAL_DRAIN_TIMEOUT_SECONDS,
        )
        state.pendings = set(pending)
        if pending:
            diagnostics = {
                "rollout_id": rollout_id,
                "pending_group_count": len(pending),
                "sglang_abort_error": abort_error,
            }
            if drain_failure is None:
                drain_failure = ResourceContainmentFatal(
                    "rollout_task_drain_timeout",
                    "TT rollout tasks did not drain after cancellation",
                    diagnostics=diagnostics,
                )

        manager = getattr(data_source, "evolving_gym_manager", None)
        gym = getattr(manager, "gym", None)
        evaluator = getattr(gym, "evaluator", None)
        begin_shutdown = getattr(evaluator, "begin_shutdown", None)
        if callable(begin_shutdown):
            begin_shutdown()
        wait_for_executor_idle = getattr(evaluator, "wait_for_executor_idle", None)
        evaluation_executor_drained = True
        if callable(wait_for_executor_idle):
            evaluation_executor_drained = await asyncio.to_thread(
                wait_for_executor_idle,
                getattr(evaluator, "execution_drain_timeout_seconds", TT_FATAL_DRAIN_TIMEOUT_SECONDS),
            )
        ensure_execution_closed = getattr(evaluator, "ensure_execution_closed", None)
        if evaluation_executor_drained and callable(ensure_execution_closed):
            try:
                ensure_execution_closed()
            except ResourceContainmentFatal as cleanup_exc:
                drain_failure = cleanup_exc

        if drain_failure is None and not evaluation_executor_drained:
            diagnostics = {
                "rollout_id": rollout_id,
                "evaluation_executor_drained": evaluation_executor_drained,
                "sglang_abort_error": abort_error,
            }
            drain_failure = ResourceContainmentFatal(
                "resource_containment_drain_timeout",
                "evaluator executor did not drain after failed rollout",
                diagnostics=diagnostics,
            )

        if drain_failure is not None:
            # A finalized evidence writer cannot safely coexist with tasks or
            # evaluator threads that may still write.  Leave the attempt
            # truthfully unsealed and let the bounded driver disposal kill the
            # RolloutManager actor.
            if drain_failure is exc:
                raise drain_failure
            raise drain_failure from exc

        terminal_event = {
            "event_type": "resource_containment_terminal",
            "reason_code": getattr(exc, "reason_code", type(exc).__name__),
            "rollout_id": rollout_id,
            "outer_tasks_drained": not pending,
            "pending_group_count": len(pending),
            "evaluation_executor_drained": bool(evaluation_executor_drained),
            "sglang_abort_succeeded": abort_error is None,
            "sglang_abort_error": abort_error,
            "drain_failure_reason": (
                None if drain_failure is None else drain_failure.reason_code
            ),
        }
        _abort_tt_execution(
            "rollout_exception_after_structured_drain",
            exc,
            terminal_event=terminal_event,
        )

    if tt_no_refill:
        try:
            candidate_groups = []
            if getattr(data_source, "evolving_gym_manager", None):
                data_source.evolving_gym_manager.begin_tt_execution_rollout(rollout_id)
            samples = data_source.get_samples(target_data_size)
            state.submit_generate_tasks(samples)

            while state.pendings:
                done, state.pendings = await asyncio.wait(state.pendings, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    group: list[Sample] = task.result()

                    if do_print:
                        sample = group[0][0] if isinstance(group[0], list) else group[0]
                        logger.info(
                            f"First rollout sample: {[str(sample.prompt) + sample.response]}, label: {str(sample.label)[:100]}, reward: {sample.reward}",
                        )
                        do_print = False

                    assert len(group) == args.n_samples_per_prompt
                    all_data.append(group)
                    pbar.update(len(group))

                    dynamic_filter_output = call_dynamic_filter(dynamic_filter, args, group)
                    if not dynamic_filter_output.keep:
                        metric_gatherer.on_dynamic_filter_drop(reason=dynamic_filter_output.reason)
                        continue

                    candidate_groups.append(group)

            # Sample indices are assigned in submission order by the data
            # source. Match upstream gather's order before its first-group
            # fallback, while evaluation/sampler updates retain completion order.
            candidate_groups.sort(
                key=lambda group: group[0][0].index if isinstance(group[0], list) else group[0].index
            )
            if getattr(args, "tt_remove_constant_reward_groups", False):
                reward_key = getattr(args, "reward_key", "reward")
                data = filter_tt_constant_reward_groups(candidate_groups, reward_key, metric_gatherer)
            else:
                data = candidate_groups

            if not data and all_data:
                logger.warning("All TT groups were filtered; keeping the first submitted group to avoid an empty train batch.")
                data = [min(
                    all_data,
                    key=lambda group: group[0][0].index if isinstance(group[0], list) else group[0].index,
                )]
        except BaseException as exc:
            await _drain_failed_tt_rollout(exc)
            raise
    else:
        while len(data) < target_data_size:
            while state.remaining_batch_size < target_data_size:
                # get samples from the buffer and submit the generation requests.
                samples = data_source.get_samples(args.over_sampling_batch_size)
                state.submit_generate_tasks(samples)

            # wait for the generation to finish
            done, state.pendings = await asyncio.wait(state.pendings, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                group: list[Sample] = task.result()

                if do_print:
                    sample = group[0][0] if isinstance(group[0], list) else group[0]
                    logger.info(
                        f"First rollout sample: {[str(sample.prompt) + sample.response]}, label: {str(sample.label)[:100]}, reward: {sample.reward}",
                    )
                    do_print = False

                assert len(group) == args.n_samples_per_prompt
                all_data.append(group)
                dynamic_filter_output = call_dynamic_filter(dynamic_filter, args, group)
                if not dynamic_filter_output.keep:
                    metric_gatherer.on_dynamic_filter_drop(reason=dynamic_filter_output.reason)
                    state.remaining_batch_size -= 1
                    continue

                if getattr(args, "tt_remove_constant_reward_groups", False):
                    reward_key = getattr(args, "reward_key", "reward")
                    if is_constant_reward_group(group, reward_key, group_idx=len(all_data) - 1):
                        metric_gatherer.on_dynamic_filter_drop(reason="tt_constant_reward_group")
                        state.remaining_batch_size -= 1
                        continue

                # add the samples to the data
                # NOTE: here we have not stored all the unused samples back to the data buffer.
                if len(data) < target_data_size:
                    data.append(group)
                    pbar.update(args.n_samples_per_prompt)

    pbar.close()
    if not data:
        raise ValueError("Rollout generation produced zero valid groups.")
    sample = data[-1][0][0] if isinstance(data[-1][0], list) else data[-1][0]
    logger.info(
        f"Finish rollout: {[str(sample.prompt) + sample.response]}, label: {str(sample.label)[:100]}, reward: {sample.reward}",
    )

    # there are still some unfinished requests, abort them
    aborted_samples = []
    if state.pendings:
        aborted_samples = await abort(args, rollout_id)

    if not tt_no_refill:
        assert len(data) == args.rollout_batch_size, f"Got {len(data)} samples, expected {args.rollout_batch_size}"
    else:
        assert len(data) <= args.rollout_batch_size, f"Got {len(data)} samples, expected <= {args.rollout_batch_size}"
    data = sorted(data, key=lambda group: group[0][0].index if isinstance(group[0], list) else group[0].index)
    
    # === NEW: evolving-gym database update and recording ===
    if getattr(args, "evolving_gym", False):
        assert args.rm_type == "evolving-gym", f"evolving_gym is only supported for evolving-gym, got {args.rm_type}"
        assert hasattr(data_source, "evolving_gym_manager"), "data_source must have evolving_gym_manager attribute"
        gym = data_source.evolving_gym_manager.gym
        assert gym is not None, "gym must be provided for evolving_gym"
        ac_task = gym._ac_builder_mode() if hasattr(gym, "_ac_builder_mode") else None
        if ac_task:
            log_evolving_gym_rollout_diag(ac_task, all_data)

        try:
            # Update database from temp cache (always do this for evolving_gym)
            gym.database.update_database_from_temp(verbose=True)
            tt_sampler = getattr(gym, "_tt_sampler", None)
            if tt_sampler is not None:
                if getattr(args, "tt_execution_evidence_v2_enabled", False):
                    gym.flush_tt_sampler_execution(
                        rollout_id,
                        defer_evidence_completion=True,
                    )
                else:
                    gym.flush_tt_sampler_execution(rollout_id)
                logger.info("Flushed TT state sampler after rollout %s database update", rollout_id)
        except Exception as exc:
            _abort_tt_execution("rollout_exception_before_writer", exc)
            raise
        if getattr(args, "tt_execution_evidence_v2_enabled", False):
            try:
                evidence_dir = gym.write_tt_execution_evidence_v2_rollout(
                    all_data=all_data,
                    train_data=data,
                    train_reward_key=getattr(args, "reward_key", "reward"),
                )
                if evidence_dir:
                    logger.info(
                        "Wrote TT execution evidence for rollout %s to %s",
                        rollout_id,
                        evidence_dir,
                    )
            except Exception:
                status = gym.tt_evidence_status() if hasattr(gym, "tt_evidence_status") else None
                logger.exception(
                    "TT evidence write failed for rollout %s; evidence_status=%s",
                    rollout_id,
                    status,
                )
        print(f"[SUCCESS] Rollout {rollout_id} database update")

        # Recording (optional, independent of database update)
        if getattr(args, "evolving_gym_record", False) and gym.recording_enabled:
            try:
                # Summarize current round reward and success rate (>0 considered success), using args.reward_key
                reward_key = getattr(args, "reward_key", "reward")
                flat = []
                print("start to flatten the data for reward calculation")
                for group in data:
                    for s in group:
                        r = s.reward
                        if isinstance(r, dict):
                            r = r.get(reward_key, 0.0)
                        if not isinstance(r, (int, float)):
                            r = 0.0
                        flat.append(float(r))
                print(f"flattened data length: {len(flat)}")
                total = len(flat)
                avg_reward = (sum(flat) / total) if total > 0 else 0.0
                success_rate = (sum(1 for x in flat if x > 0.0) / total) if total > 0 else 0.0

                # Database size (convenient for tracking evolution progress)
                db_size = len(gym.database.programs)

                step_metrics = {
                    "rollout_id": rollout_id,
                    "batch_operations": sum(len(group) for group in data),
                    "avg_reward": avg_reward,
                    "success_rate": success_rate,
                    "database_size": db_size,
                }
                print(f"[EvolvingGym Recorder] Rollout {rollout_id} metrics: {step_metrics}")

                # Record data for extracted_code and runtime_environment, but skip redundant visualization
                # (use wandb for real-time monitoring instead)
                
                print(f"start to record progress for rollout {rollout_id}")
                gym.record_progress(
                    training_step=rollout_id,
                    step_metrics=step_metrics,
                    save_checkpoint=False,
                    save_historical_records=False,
                )

                print(f"finish recording progress for rollout {rollout_id}")
                if gym.recording_enabled and gym._recorder:
                    gym._recorder.print_database_score_distribution()

                    gym.database.log_island_status()
                else:
                    print(f"[DEBUG] skipping gym.record_progress since recording_enabled is False")

                # Check and execute database reinitialization (independent of recorder, execute after printing)
                reinit_happened = await gym.check_and_reinit_database(
                    current_step=rollout_id,
                    add_historical_good_programs=getattr(args, "evolving_gym_add_historical_programs", 0),
                    verbose=True
                )
                if reinit_happened:
                    print(f"🔄 [REINIT] Database was reinitialized! New distribution:")
                    # Re-print distribution (if recorder exists)
                    if gym.recording_enabled and gym._recorder:
                        gym._recorder.print_database_score_distribution()
                        # Don't save snapshot as database has been cleared

            except Exception as e:
                # Recording failure doesn't affect training
                import traceback
                print(f"[EvolvingGym Recorder] record failed at rollout {rollout_id}: {e}", flush=True)
                print(f"[EvolvingGym Recorder] Full traceback: {traceback.format_exc()}", flush=True)
    
    all_samples = sorted(
        all_data, key=lambda group: group[0][0].index if isinstance(group[0], list) else group[0].index
    )

    # reset the global state to prevent effects on the next rollout or eval.
    state.reset()
    if args.rollout_sample_filter_path is not None:
        filter_func = load_function(args.rollout_sample_filter_path)
        filter_func(args, data)

    # There can be circumstances where users want to process all samples including filtered ones.
    if args.rollout_all_samples_process_path is not None:
        process_func = load_function(args.rollout_all_samples_process_path)
        process_func(args, all_samples, data_source)

    if getattr(args, "evolving_gym", False):
        # All candidates are closed, the database is merged, and optional
        # recorders/sample consumers have copied any runtime files they need.
        # This also runs when observational recording is disabled.
        gym.prune_tt_runtime_environments()

    return RolloutFnTrainOutput(
        samples=data,
        metrics=metric_gatherer.collect() | _collect_tt_two_phase_metrics(args, all_data),
    ), aborted_samples


EVAL_PROMPT_DATASET = {}


async def eval_rollout(args: Namespace, rollout_id: int) -> tuple[dict[str, dict[str, list[Any]]], list[list[Sample]]]:
    assert not args.group_rm, "Group RM is not supported for eval rollout"

    coros = []
    for dataset_cfg in getattr(args, "eval_datasets", []) or []:
        coros.append(eval_rollout_single_dataset(args, rollout_id, dataset_cfg))
    results_list = await asyncio.gather(*coros)
    results = {}
    for r in results_list:
        results.update(r)
    return RolloutFnEvalOutput(data=results), []


async def eval_rollout_single_dataset(
    args: Namespace, rollout_id: int, dataset_cfg: EvalDatasetConfig
) -> dict[str, dict[str, list[Any]]]:
    """An example to implement the eval_rollout function for an rule based rm rollout generation.

    Args:
        args: the whole args
        rollout_id: int, the id of the rollout, used for deterministic data generation
        dataset_cfg: configuration of the dataset
    """
    assert not args.group_rm, "Group RM is not supported for eval rollout"

    global EVAL_PROMPT_DATASET

    cache_key = dataset_cfg.cache_key + (args.hf_checkpoint, args.apply_chat_template)
    if cache_key not in EVAL_PROMPT_DATASET:
        tokenizer = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
        processor = load_processor(args.hf_checkpoint, trust_remote_code=True)
        EVAL_PROMPT_DATASET[cache_key] = Dataset(
            path=dataset_cfg.path,
            tokenizer=tokenizer,
            processor=processor,
            max_length=args.eval_max_prompt_len,
            prompt_key=dataset_cfg.input_key,
            label_key=dataset_cfg.label_key,
            multimodal_keys=args.multimodal_keys,
            metadata_key=dataset_cfg.metadata_key,
            tool_key=dataset_cfg.tool_key,
            apply_chat_template=args.apply_chat_template,
            apply_chat_template_kwargs=args.apply_chat_template_kwargs,
        )
    dataset = EVAL_PROMPT_DATASET[cache_key]

    base_sampling_params = dict(
        temperature=dataset_cfg.temperature,
        top_p=dataset_cfg.top_p,
        top_k=dataset_cfg.top_k,
        max_new_tokens=dataset_cfg.max_response_len,
        stop=args.rollout_stop,
        stop_token_ids=args.rollout_stop_token_ids,
        skip_special_tokens=args.rollout_skip_special_tokens,
        no_stop_trim=True,
        spaces_between_special_tokens=False,
    )

    tasks = []
    # do multiple samples for eval prompts
    sample_index = 0
    for _i, prompt_sample in enumerate(dataset.samples):
        for j in range(dataset_cfg.n_samples_per_eval_prompt):
            # use the same prompt for multiple samples
            sample = copy.deepcopy(prompt_sample)
            sample.index = sample_index
            sample_index += 1
            sample.metadata = dataset_cfg.inject_metadata(getattr(sample, "metadata", None))
            sample.generate_function_path = getattr(dataset_cfg, "custom_generate_function_path", None)
            sampling_params = base_sampling_params
            if getattr(args, "sglang_enable_deterministic_inference", False):
                sampling_params = base_sampling_params.copy()
                sampling_params["sampling_seed"] = args.rollout_seed + j
            tasks.append(
                asyncio.create_task(
                    generate_and_rm(
                        args,
                        sample,
                        sampling_params=sampling_params,
                        evaluation=True,
                    )
                )
            )

    data = []
    do_print = True
    pbar = tqdm(total=len(tasks), desc=f"Eval {dataset_cfg.name}", disable=not do_print)
    for coro in asyncio.as_completed(tasks):
        sample = await coro
        if do_print:
            logger.info(
                "eval_rollout_single_dataset example data: "
                f"{[str(sample.prompt) + sample.response]} "
                f"reward={sample.reward}"
            )
            do_print = False
        if isinstance(sample, list):
            data.extend(sample)
        else:
            data.append(sample)
        pbar.update(1)
    pbar.close()

    data.sort(key=lambda sample: sample.index)

    reward_key = args.eval_reward_key or args.reward_key
    return {
        dataset_cfg.name: {
            "rewards": [sample.reward if not reward_key else sample.reward[reward_key] for sample in data],
            "truncated": [sample.status == Sample.Status.TRUNCATED for sample in data],
            "samples": data,
        }
    }


def generate_rollout(
    args: Namespace, rollout_id: int, data_source: Any, evaluation: bool = False
) -> RolloutFnTrainOutput | RolloutFnEvalOutput:
    """An example to implement the generate_rollout function for an rule based rm rollout generation.

    Args:
        args: the whole args
        rollout_id: int, the id of the rollout, used for deterministic data generation
        data_source: the data source to fetch / store buffered samples
        evaluation: bool, whether the rollout is for evaluation or not

    Returns:
        list[list[Sample]]: a list of list of samples generated by the rollout
    """
    # assert args.rollout_global_dataset
    assert (
        (args.rollout_global_dataset and not args.evolving_gym)
        or (not args.rollout_global_dataset and args.evolving_gym)
    ), "Exactly one of global_dataset / evolving_gym must be enabled."
    if evaluation:
        output, _ = run(eval_rollout(args, rollout_id))
        return output

    output, aborted_samples = run(generate_rollout_async(args, rollout_id, data_source))
    data_source.add_samples(aborted_samples)
    return output
