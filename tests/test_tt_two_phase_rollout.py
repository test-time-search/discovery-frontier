import asyncio
import ast
import base64
import importlib.util
import logging
import sys
import types
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from upstream_reference_support import reference_root

from openevolve.modular_utils.resource_containment import ResourceContainmentFatal
from slime.utils.types import Sample


def _module(name, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


async def _unused_async_rm(*_args, **_kwargs):
    raise AssertionError("reward model should not be called in two-phase rollout unit tests")


def _load_test_rollout():
    # Load a private copy so production imports never retain the test backends.
    path = Path(__file__).resolve().parents[1] / "slime/rollout/sglang_rollout.py"
    spec = importlib.util.spec_from_file_location("slime.rollout.sglang_rollout", path)
    module = importlib.util.module_from_spec(spec)
    stubs = {
        "pybase64": base64,
        "sglang_router": _module("sglang_router"),
        "slime.utils.data": _module("slime.utils.data", Dataset=object),
        "slime.utils.processing_utils": _module(
            "slime.utils.processing_utils",
            build_processor_kwargs=lambda multimodal_inputs=None: {},
            encode_image_for_rollout_engine=lambda image: image,
            load_processor=lambda *_args, **_kwargs: None,
            load_tokenizer=lambda *_args, **_kwargs: None,
        ),
        "slime.rollout.rm_hub": _module(
            "slime.rollout.rm_hub",
            async_rm=_unused_async_rm,
            batched_async_rm=_unused_async_rm,
        ),
    }
    with pytest.MonkeyPatch.context() as patch:
        for name, stub in stubs.items():
            patch.setitem(sys.modules, name, stub)
        patch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
    return module


sglang_rollout = _load_test_rollout()


class _Tokenizer:
    def __init__(self, mapping=None):
        self.mapping = mapping or {}

    def encode(self, text, add_special_tokens=False):
        if text in self.mapping:
            return list(self.mapping[text])
        if "out of thinking tokens" in text:
            tokens = [700, 701]
            if "</think>" in text:
                tokens += self.encode("</think>", add_special_tokens=False)
            return tokens
        return [ord(ch) % 251 for ch in text]

    def decode(self, tokens):
        return "<decoded>"


def _args(**overrides):
    values = dict(
        ci_test=False,
        sglang_router_ip="127.0.0.1",
        sglang_router_port=30000,
        sglang_router_policy="round_robin",
        use_rollout_routing_replay=False,
        use_slime_router=False,
        slime_router_middleware_paths="",
        num_layers=1,
        moe_router_topk=1,
        partial_rollout=False,
        mask_offpolicy_in_partial_rollout=False,
        sglang_speculative_algorithm=None,
        tt_enable_two_phase=True,
        tt_phase1_max_tokens=5,
        tt_phase1_ignore_rollout_max_response_len=False,
        rollout_max_response_len=16,
        tt_context_window=32,
        tt_context_buffer=1,
        tt_renderer_style="qwen3",
    )
    values.update(overrides)
    return Namespace(**values)


def _install_fake_state(monkeypatch, tokenizer):
    monkeypatch.setattr(
        sglang_rollout,
        "GenerateState",
        lambda _args: SimpleNamespace(tokenizer=tokenizer, processor=None),
    )
    monkeypatch.setattr(
        sglang_rollout,
        "extract_tt_response_text",
        lambda _tokenizer, _style, _tokens: "<decoded-response>",
    )


def _make_fake_post(outputs, calls, finish_types=None):
    finish_types = finish_types or {}

    async def fake_post(_url, payload, headers=None):
        idx = len(calls)
        calls.append(payload)
        tokens = outputs[idx]
        return {
            "text": f"<text-{idx}>",
            "meta_info": {
                "output_token_logprobs": [(-0.1, token) for token in tokens],
                "finish_reason": {"type": finish_types.get(idx, "length" if idx == 0 else "stop")},
            },
        }

    return fake_post


def _run(coro):
    return asyncio.run(coro)


def test_phased_group_preserves_deterministic_per_sample_seeds(monkeypatch):
    observed = []
    monkeypatch.setattr(
        sglang_rollout,
        "GenerateState",
        lambda _args: SimpleNamespace(group_sampling_seeds=[101, 102]),
    )

    async def fake_generate(_args, sample, sampling_params, _completion_sequence):
        observed.append((sample.index, dict(sampling_params)))
        return sample

    monkeypatch.setattr(
        sglang_rollout,
        "_generate_only_for_gpu_phased_verifier",
        fake_generate,
    )
    group = [Sample(index=0), Sample(index=1)]

    result = _run(
        sglang_rollout._generate_only_group_for_gpu_phased_verifier(
            Namespace(sglang_enable_deterministic_inference=True),
            group,
            {"temperature": 0.7},
            object(),
        )
    )

    assert result == group
    assert observed == [
        (0, {"temperature": 0.7, "sampling_seed": 101}),
        (1, {"temperature": 0.7, "sampling_seed": 102}),
    ]


def test_normal_group_failure_cancels_and_drains_sibling(monkeypatch):
    state = SimpleNamespace(aborted=False)
    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda _args: state)
    sibling_started = asyncio.Event()
    sibling_cancelled = asyncio.Event()

    async def fake_generate_and_rm(_args, sample, _sampling_params, evaluation=False):
        if sample.index == 0:
            await sibling_started.wait()
            raise RuntimeError("synthetic normal-group failure")
        sibling_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            sibling_cancelled.set()
            raise

    monkeypatch.setattr(sglang_rollout, "generate_and_rm", fake_generate_and_rm)
    args = Namespace(
        sglang_enable_deterministic_inference=False,
        group_rm=False,
    )

    with pytest.raises(RuntimeError, match="synthetic normal-group failure"):
        _run(
            sglang_rollout.generate_and_rm_group(
                args,
                [Sample(index=0), Sample(index=1)],
                {},
            )
        )

    assert sibling_cancelled.is_set()


def test_group_cancellation_suppression_becomes_containment_fatal(monkeypatch):
    state = SimpleNamespace(aborted=False)
    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda _args: state)
    monkeypatch.setattr(sglang_rollout, "TT_FATAL_DRAIN_TIMEOUT_SECONDS", 0.01)
    sibling_started = asyncio.Event()
    release_sibling = asyncio.Event()
    sibling_tasks = []

    async def fake_generate_and_rm(_args, sample, _sampling_params, evaluation=False):
        if sample.index == 0:
            await sibling_started.wait()
            raise RuntimeError("synthetic group failure")
        sibling_tasks.append(asyncio.current_task())
        sibling_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await release_sibling.wait()

    monkeypatch.setattr(sglang_rollout, "generate_and_rm", fake_generate_and_rm)
    args = Namespace(
        sglang_enable_deterministic_inference=False,
        group_rm=False,
    )

    async def scenario():
        try:
            with pytest.raises(
                ResourceContainmentFatal,
                match="did not drain after cancellation",
            ) as caught:
                await sglang_rollout.generate_and_rm_group(
                    args,
                    [Sample(index=0), Sample(index=1)],
                    {},
                )
            assert caught.value.reason_code == "sample_task_drain_timeout"
        finally:
            release_sibling.set()
            await asyncio.gather(*sibling_tasks, return_exceptions=True)

    _run(scenario())


@pytest.mark.parametrize(
    ("reason_code", "expect_seal"),
    [
        ("synthetic_fatal", True),
        ("sample_task_drain_timeout", False),
    ],
)
def test_fatal_rollout_drains_outer_tasks_before_sealing_evidence(
    monkeypatch,
    tmp_path,
    reason_code,
    expect_seal,
):
    events = []
    sibling_started = asyncio.Event()
    async def failing_group():
        await sibling_started.wait()
        raise ResourceContainmentFatal(reason_code, "synthetic fatal")

    async def blocked_group():
        sibling_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            events.append("outer_sibling_cancelled")
            raise

    class FakeState:
        def __init__(self):
            self.pendings = set()
            self.aborted = False
            self.remaining_batch_size = 0

        def submit_generate_tasks(self, _samples):
            self.pendings = {
                asyncio.create_task(failing_group()),
                asyncio.create_task(blocked_group()),
            }

    state = FakeState()
    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda _args: state)

    async def fake_abort_all(_args):
        events.append("sglang_abort")

    monkeypatch.setattr(sglang_rollout, "_request_sglang_abort_all", fake_abort_all)
    class FakeGym:
        @staticmethod
        def _executor_drain(_timeout):
            events.append("executor_drained")
            return True

        evaluator = SimpleNamespace(wait_for_executor_idle=_executor_drain)

        def abort_tt_execution_rollout(self, **kwargs):
            events.append("evidence_incomplete")
            assert kwargs["terminal_event"]["outer_tasks_drained"] is True
            assert kwargs["terminal_event"]["evaluation_executor_drained"] is True

        def tt_evidence_status(self):
            return {"state": "incomplete"}

    manager = SimpleNamespace(
        gym=FakeGym(),
        begin_tt_execution_rollout=lambda _rollout_id: None,
    )
    data_source = SimpleNamespace(
        evolving_gym_manager=manager,
        get_samples=lambda _count: [[Sample(index=0)]],
    )
    args = _args(
        evolving_gym=True,
        evolving_gym_mode="tt_discover",
        rm_type="evolving-gym",
        rollout_global_dataset=False,
        tt_execution_evidence_v2_enabled=True,
        partial_rollout=False,
        rollout_batch_size=1,
        n_samples_per_prompt=1,
        dynamic_sampling_filter_path=None,
        tt_remove_constant_reward_groups=False,
        save=str(tmp_path),
        hf_checkpoint="synthetic-model",
    )

    async def inline_to_thread(function, *fn_args, **fn_kwargs):
        return function(*fn_args, **fn_kwargs)

    monkeypatch.setattr(sglang_rollout.asyncio, "to_thread", inline_to_thread)

    async def run_with_test_deadline():
        try:
            return await asyncio.wait_for(
                sglang_rollout.generate_rollout_async(args, 3, data_source),
                timeout=2.0,
            )
        except asyncio.TimeoutError as exc:
            raise AssertionError(
                f"fatal rollout drain test timed out; events={events!r}, "
                f"pending={len(state.pendings)}"
            ) from exc

    with pytest.raises(ResourceContainmentFatal, match="synthetic fatal") as caught:
        _run(run_with_test_deadline())

    assert caught.value.reason_code == reason_code
    assert state.pendings == set()
    if expect_seal:
        assert events.index("outer_sibling_cancelled") < events.index("evidence_incomplete")
        assert events.index("executor_drained") < events.index("evidence_incomplete")
    else:
        assert "evidence_incomplete" not in events


def test_unverified_outer_task_drain_does_not_seal_evidence(
    monkeypatch,
    tmp_path,
):
    events = []
    sibling_started = asyncio.Event()
    release_sibling = asyncio.Event()

    async def failing_group():
        await sibling_started.wait()
        raise ResourceContainmentFatal("synthetic_fatal", "synthetic fatal")

    async def cancellation_suppressing_group():
        sibling_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await release_sibling.wait()

    class FakeState:
        def __init__(self):
            self.pendings = set()
            self.aborted = False
            self.remaining_batch_size = 0

        def submit_generate_tasks(self, _samples):
            self.pendings = {
                asyncio.create_task(failing_group()),
                asyncio.create_task(cancellation_suppressing_group()),
            }

    state = FakeState()
    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda _args: state)
    monkeypatch.setattr(sglang_rollout, "TT_FATAL_DRAIN_TIMEOUT_SECONDS", 0.01)

    async def fake_abort_all(_args):
        events.append("sglang_abort")

    monkeypatch.setattr(sglang_rollout, "_request_sglang_abort_all", fake_abort_all)
    class FakeGym:
        evaluator = SimpleNamespace(
            wait_for_executor_idle=lambda _timeout: (
                events.append("executor_drained") or True
            )
        )

        def abort_tt_execution_rollout(self, **_kwargs):
            events.append("evidence_incomplete")

        def tt_evidence_status(self):
            return {"state": "incomplete"}

    manager = SimpleNamespace(
        gym=FakeGym(),
        begin_tt_execution_rollout=lambda _rollout_id: None,
    )
    data_source = SimpleNamespace(
        evolving_gym_manager=manager,
        get_samples=lambda _count: [[Sample(index=0)]],
    )
    args = _args(
        evolving_gym=True,
        evolving_gym_mode="tt_discover",
        rm_type="evolving-gym",
        rollout_global_dataset=False,
        tt_execution_evidence_v2_enabled=True,
        partial_rollout=False,
        rollout_batch_size=1,
        n_samples_per_prompt=1,
        dynamic_sampling_filter_path=None,
        tt_remove_constant_reward_groups=False,
        save=str(tmp_path),
        hf_checkpoint="synthetic-model",
    )

    async def inline_to_thread(function, *fn_args, **fn_kwargs):
        return function(*fn_args, **fn_kwargs)

    monkeypatch.setattr(sglang_rollout.asyncio, "to_thread", inline_to_thread)

    async def scenario():
        try:
            with pytest.raises(ResourceContainmentFatal) as caught:
                await sglang_rollout.generate_rollout_async(args, 4, data_source)
            assert caught.value.reason_code == "rollout_task_drain_timeout"
            assert "evidence_incomplete" not in events
            assert state.pendings
        finally:
            release_sibling.set()
            await asyncio.gather(*tuple(state.pendings), return_exceptions=True)
            state.pendings.clear()

    _run(scenario())


def test_phased_last_group_failure_cancels_sibling_and_sends_abort_all(monkeypatch):
    class FakeGenerateState:
        def __init__(self):
            self.sampling_params = {}
            self.pendings = set()
            self.aborted = False

        def reset(self):
            self.pendings = set()
            self.aborted = False

    state = FakeGenerateState()
    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda _args: state)

    sibling_started = asyncio.Event()
    sibling_cancelled = asyncio.Event()

    async def fail_one_child(_args, sample, _sampling_params, _completion_sequence):
        if sample.index == 0:
            await sibling_started.wait()
            raise RuntimeError("synthetic child generation failure")
        sibling_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            sibling_cancelled.set()
            raise

    monkeypatch.setattr(
        sglang_rollout,
        "_generate_only_for_gpu_phased_verifier",
        fail_one_child,
    )

    abort_calls = []

    async def fake_abort(_args, rollout_id):
        abort_calls.append(rollout_id)
        state.aborted = True
        return []

    monkeypatch.setattr(sglang_rollout, "abort", fake_abort)

    manager = SimpleNamespace(begin_tt_execution_rollout=lambda _rollout_id: None)
    data_source = SimpleNamespace(
        evolving_gym_manager=manager,
        get_samples=lambda _count: [[Sample(index=0), Sample(index=1)]],
    )
    args = _args(
        evolving_gym=True,
        evolving_gym_mode="tt_discover",
        rm_type="evolving-gym",
        group_rm=False,
        custom_generate_function_path=None,
        dynamic_sampling_filter_path=None,
        buffer_filter_path=None,
        rollout_sample_filter_path=None,
        rollout_all_samples_process_path=None,
        rollout_batch_size=1,
        n_samples_per_prompt=2,
        sglang_enable_deterministic_inference=False,
    )

    with pytest.raises(RuntimeError, match="synthetic child generation failure"):
        _run(sglang_rollout.generate_phased_rollout_async(args, 7, data_source))

    assert sibling_cancelled.is_set()
    assert abort_calls == [7]
    assert state.pendings == set()


def test_phased_abort_failure_still_drains_other_groups(monkeypatch):
    class FakeGenerateState:
        def __init__(self):
            self.sampling_params = {}
            self.pendings = set()
            self.aborted = False

        def reset(self):
            self.pendings = set()
            self.aborted = False

    state = FakeGenerateState()
    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda _args: state)

    blocked_started = asyncio.Event()
    blocked_cancelled = asyncio.Event()

    async def fail_one_group(_args, sample, _sampling_params, _completion_sequence):
        if sample.index == 0:
            await blocked_started.wait()
            raise RuntimeError("synthetic group generation failure")
        blocked_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            blocked_cancelled.set()
            raise

    monkeypatch.setattr(
        sglang_rollout,
        "_generate_only_for_gpu_phased_verifier",
        fail_one_group,
    )

    async def failing_abort(_args, _rollout_id):
        raise OSError("synthetic abort transport failure")

    monkeypatch.setattr(sglang_rollout, "abort", failing_abort)
    manager = SimpleNamespace(begin_tt_execution_rollout=lambda _rollout_id: None)
    data_source = SimpleNamespace(
        evolving_gym_manager=manager,
        get_samples=lambda _count: [[Sample(index=0)], [Sample(index=1)]],
    )
    args = _args(
        evolving_gym=True,
        evolving_gym_mode="tt_discover",
        rm_type="evolving-gym",
        group_rm=False,
        custom_generate_function_path=None,
        dynamic_sampling_filter_path=None,
        buffer_filter_path=None,
        rollout_sample_filter_path=None,
        rollout_all_samples_process_path=None,
        rollout_batch_size=2,
        n_samples_per_prompt=1,
        sglang_enable_deterministic_inference=False,
    )

    with pytest.raises(RuntimeError, match="synthetic group generation failure"):
        _run(sglang_rollout.generate_phased_rollout_async(args, 8, data_source))

    assert blocked_cancelled.is_set()
    assert state.pendings == set()


def test_phased_generation_sample_timeout_cancels_blackhole(monkeypatch):
    class RankContext:
        def __enter__(self):
            return 0

        def __exit__(self, *_args):
            return False

    state = SimpleNamespace(
        semaphore=asyncio.Semaphore(1),
        aborted=False,
        dp_rank_context=lambda: RankContext(),
    )
    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda _args: state)
    monkeypatch.setattr(
        sglang_rollout,
        "GPU_PHASED_GENERATION_SAMPLE_TIMEOUT_SECONDS",
        0.01,
    )
    cancelled = asyncio.Event()

    async def blackhole(*_args, **_kwargs):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    monkeypatch.setattr(sglang_rollout, "generate", blackhole)

    with pytest.raises(asyncio.TimeoutError):
        _run(
            sglang_rollout._generate_only_for_gpu_phased_verifier(
                Namespace(custom_generate_function_path=None),
                Sample(index=0),
                {},
                SimpleNamespace(attach=lambda _sample: None),
            )
        )

    assert cancelled.is_set()


def test_phased_cancellation_bounds_blackhole_abort_and_drains_generation(monkeypatch):
    class FakeGenerateState:
        def __init__(self):
            self.sampling_params = {}
            self.pendings = set()
            self.aborted = False

        def reset(self):
            self.pendings = set()
            self.aborted = False

    state = FakeGenerateState()
    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda _args: state)
    monkeypatch.setattr(
        sglang_rollout,
        "GPU_PHASED_GENERATION_ABORT_TIMEOUT_SECONDS",
        0.02,
    )
    generation_cancelled = asyncio.Event()

    async def blocked_group(*_args, **_kwargs):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            generation_cancelled.set()
            raise

    async def blocked_abort(*_args, **_kwargs):
        await asyncio.Event().wait()

    monkeypatch.setattr(
        sglang_rollout,
        "_generate_only_group_for_gpu_phased_verifier",
        blocked_group,
    )
    monkeypatch.setattr(sglang_rollout, "abort", blocked_abort)
    manager = SimpleNamespace(begin_tt_execution_rollout=lambda _rollout_id: None)
    data_source = SimpleNamespace(
        evolving_gym_manager=manager,
        get_samples=lambda _count: [[Sample(index=0)]],
    )
    args = _args(
        evolving_gym=True,
        evolving_gym_mode="tt_discover",
        rm_type="evolving-gym",
        group_rm=False,
        custom_generate_function_path=None,
        dynamic_sampling_filter_path=None,
        buffer_filter_path=None,
        rollout_sample_filter_path=None,
        rollout_all_samples_process_path=None,
        rollout_batch_size=1,
        n_samples_per_prompt=1,
        sglang_enable_deterministic_inference=False,
    )

    with pytest.raises(RuntimeError, match="canceled during generation"):
        _run(
            sglang_rollout.generate_phased_rollout_async(
                args,
                9,
                data_source,
                cancellation_requested=lambda: True,
            )
        )

    assert generation_cancelled.is_set()
    assert state.pendings == set()


def test_two_phase_raises_when_prompt_exceeds_phase1_budget(monkeypatch):
    calls = []
    _install_fake_state(monkeypatch, _Tokenizer({"PROMPT": [1, 2]}))
    monkeypatch.setattr(sglang_rollout, "post", _make_fake_post([[10]], calls))

    sample = Sample(prompt="PROMPT")
    with pytest.raises(ValueError, match="Prompt length 2 exceeds phase1_max_tokens 2"):
        _run(sglang_rollout.generate(_args(tt_phase1_max_tokens=2), sample, {"max_new_tokens": 16}))

    assert calls == []


def test_phased_generation_uses_one_bounded_http_attempt(monkeypatch):
    _install_fake_state(monkeypatch, _Tokenizer({"PROMPT": [1, 2]}))
    observed = []

    async def fake_post(_url, _payload, **kwargs):
        observed.append(kwargs)
        return {
            "text": "done",
            "meta_info": {
                "output_token_logprobs": [(-0.1, 10)],
                "finish_reason": {"type": "stop"},
            },
        }

    monkeypatch.setattr(sglang_rollout, "post", fake_post)
    result = _run(
        sglang_rollout.generate(
            _args(
                tt_enable_two_phase=False,
                tt_gpu_phased_verifier=True,
            ),
            Sample(prompt="PROMPT"),
            {"max_new_tokens": 4},
        )
    )

    assert result.response == "<decoded-response>"
    assert observed == [
        {
            "headers": None,
            "max_retries": 1,
            "timeout": 3600.0,
        }
    ]


@pytest.mark.parametrize("style", ["qwen3", "qwen38_xhigh", "qwen38_medium"])
@pytest.mark.parametrize("phase1_budget", [4, 5])
def test_two_phase_does_not_run_phase2_when_phase1_hits_stop_token(monkeypatch, style, phase1_budget):
    calls = []
    _install_fake_state(monkeypatch, _Tokenizer({"PROMPT": [1, 2]}))
    monkeypatch.setattr(sglang_rollout, "post", _make_fake_post([[42, 99]], calls))

    sample = Sample(prompt="PROMPT")
    result = _run(
        sglang_rollout.generate(
            _args(tt_phase1_max_tokens=phase1_budget, tt_renderer_style=style),
            sample,
            {"max_new_tokens": 16, "stop_token_ids": [99]},
        )
    )

    assert len(calls) == 1
    assert result.response_length == 2
    assert result.loss_mask is None
    assert result.metadata["tt_two_phase"]["phase1_budget_hit"] is False
    assert result.metadata["tt_two_phase"]["phase2_started"] is False


@pytest.mark.parametrize("style", ["qwen3", "qwen38_xhigh", "qwen38_medium"])
def test_two_phase_runs_phase2_and_masks_prefill_when_no_existing_loss_mask(monkeypatch, style):
    calls = []
    tokenizer = _Tokenizer({"PROMPT": [1, 2], "</think>": [800]})
    phase1_tokens = [10, 11, 12]
    phase2_tokens = [20, 21]
    _install_fake_state(monkeypatch, tokenizer)
    monkeypatch.setattr(sglang_rollout, "post", _make_fake_post([phase1_tokens, phase2_tokens], calls))

    sample = Sample(prompt="PROMPT")
    result = _run(
        sglang_rollout.generate(
            _args(tt_phase1_max_tokens=5, tt_context_window=32, tt_renderer_style=style),
            sample,
            {"max_new_tokens": 16},
        )
    )

    assert len(calls) == 2
    prefill = sglang_rollout.build_tt_phase2_prefill(tokenizer, "qwen3", phase1_tokens)
    assert prefill is not None
    prefill_tokens = tokenizer.encode(prefill, add_special_tokens=False)
    assert result.response_length == len(phase1_tokens) + len(prefill_tokens) + len(phase2_tokens)
    assert result.loss_mask == [1] * len(phase1_tokens) + [0] * len(prefill_tokens) + [1] * len(phase2_tokens)
    assert len(result.rollout_log_probs) == result.response_length
    assert result.metadata["tt_two_phase"] == {
        "phase1_requested_tokens": 3,
        "phase1_generated_tokens": 3,
        "phase1_budget_hit": True,
        "forced_final_prefill": True,
        "phase2_started": True,
        "phase2_requested_tokens": calls[1]["sampling_params"]["max_new_tokens"],
        "phase2_generated_tokens": 2,
        "phase2_truncated": False,
        "phase2_no_budget": False,
    }


@pytest.mark.parametrize("prompt_length", (2, 1000, 20000))
@pytest.mark.parametrize("context_window,phase1_max_tokens", ((32768, 26000), (65536, 40000)))
def test_qwen38_budget_uses_remaining_context_for_phase2(monkeypatch, prompt_length, context_window, phase1_max_tokens):
    calls = []
    tokenizer = _Tokenizer({"PROMPT": [1] * prompt_length, "</think>": [800]})
    phase1_tokens = [10] * (phase1_max_tokens - prompt_length)
    prefill = sglang_rollout.build_tt_phase2_prefill(tokenizer, "qwen3", phase1_tokens)
    assert prefill is not None
    prefill_tokens = tokenizer.encode(prefill, add_special_tokens=False)
    phase2_tokens = [20] * (context_window - phase1_max_tokens - len(prefill_tokens) - 50)
    _install_fake_state(monkeypatch, tokenizer)
    monkeypatch.setattr(
        sglang_rollout,
        "post",
        _make_fake_post([phase1_tokens, phase2_tokens], calls, finish_types={1: "length"}),
    )

    result = _run(
        sglang_rollout.generate(
            _args(
                tt_phase1_max_tokens=phase1_max_tokens,
                tt_context_window=context_window,
                tt_context_buffer=50,
                rollout_max_response_len=context_window,
            ),
            Sample(prompt="PROMPT"),
            {"max_new_tokens": context_window},
        )
    )

    assert len(calls) == 2
    assert calls[0]["sampling_params"]["max_new_tokens"] == phase1_max_tokens - prompt_length
    assert calls[1]["sampling_params"]["max_new_tokens"] == len(phase2_tokens)
    assert len(result.tokens) == context_window - 50
    assert result.response_length == context_window - 50 - prompt_length
    assert result.loss_mask == [1] * len(phase1_tokens) + [0] * len(prefill_tokens) + [1] * len(phase2_tokens)
    assert result.status == Sample.Status.TRUNCATED
    assert result.metadata["tt_context_cap_truncated"] is True
    assert "tt_response_cap_truncated" not in result.metadata
    assert result.metadata["tt_two_phase"]["phase1_budget_hit"] is True
    assert result.metadata["tt_two_phase"]["phase2_truncated"] is True


def test_two_phase_marks_context_cap_when_phase2_runs_and_hits_context_limit(monkeypatch):
    calls = []
    tokenizer = _Tokenizer({"PROMPT": [1, 2], "</think>": [800]})
    phase1_tokens = [10, 11, 12]
    phase2_tokens = [20, 21]
    _install_fake_state(monkeypatch, tokenizer)
    monkeypatch.setattr(
        sglang_rollout,
        "post",
        _make_fake_post([phase1_tokens, phase2_tokens], calls, finish_types={1: "length"}),
    )

    sample = Sample(prompt="PROMPT")
    result = _run(
        sglang_rollout.generate(
            _args(tt_phase1_max_tokens=5, tt_context_window=11, tt_context_buffer=1),
            sample,
            {"max_new_tokens": 16},
        )
    )

    assert len(calls) == 2
    assert calls[1]["sampling_params"]["max_new_tokens"] == len(phase2_tokens)
    assert result.status == Sample.Status.TRUNCATED
    assert result.metadata["tt_context_cap_truncated"] is True
    assert "tt_response_cap_truncated" not in result.metadata


def test_two_phase_marks_context_truncation_without_appending_prefill_when_no_context_budget(monkeypatch):
    calls = []
    tokenizer = _Tokenizer({"PROMPT": [1, 2], "</think>": [800]})
    phase1_tokens = [10, 11, 12]
    _install_fake_state(monkeypatch, tokenizer)
    monkeypatch.setattr(sglang_rollout, "post", _make_fake_post([phase1_tokens], calls))

    sample = Sample(prompt="PROMPT")
    result = _run(
        sglang_rollout.generate(
            _args(tt_phase1_max_tokens=5, tt_context_window=8, tt_context_buffer=1),
            sample,
            {"max_new_tokens": 16},
        )
    )

    assert len(calls) == 1
    assert result.status == Sample.Status.TRUNCATED
    assert result.metadata["tt_context_cap_truncated"] is True
    assert "tt_response_cap_truncated" not in result.metadata
    assert result.response_length == len(phase1_tokens)
    assert result.loss_mask is None
    assert len(result.rollout_log_probs) == result.response_length
    assert result.metadata["tt_two_phase"]["phase2_no_budget"] is True
    assert result.metadata["tt_two_phase"]["phase2_started"] is False
    assert result.metadata["tt_two_phase"]["phase2_truncated"] is False
    assert result.metadata["tt_two_phase"]["forced_final_prefill"] is False


def test_two_phase_marks_response_cap_truncation_without_negative_phase2_budget(monkeypatch):
    calls = []
    tokenizer = _Tokenizer({"PROMPT": [1, 2], "</think>": [800]})
    phase1_tokens = [10, 11, 12]
    _install_fake_state(monkeypatch, tokenizer)
    monkeypatch.setattr(sglang_rollout, "post", _make_fake_post([phase1_tokens], calls))

    sample = Sample(prompt="PROMPT")
    result = _run(
        sglang_rollout.generate(
            _args(tt_phase1_max_tokens=5, rollout_max_response_len=5, tt_context_window=32),
            sample,
            {"max_new_tokens": 16},
        )
    )

    assert len(calls) == 1
    assert result.status == Sample.Status.TRUNCATED
    assert result.metadata["tt_response_cap_truncated"] is True
    assert "tt_context_cap_truncated" not in result.metadata
    assert result.response_length == len(phase1_tokens)
    assert result.loss_mask is None
    assert len(result.rollout_log_probs) == result.response_length


def test_gpu_phased_completion_sequence_is_attached_without_overwrite():
    sequence = sglang_rollout._PhasedCompletionSequence()
    first = Sample(metadata={"existing": True})
    second = Sample(metadata=None)

    sequence.attach(first)
    sequence.attach(second)

    assert first.metadata == {"existing": True, "tt_gpu_phased_enqueue_sequence": 0}
    assert second.metadata == {"tt_gpu_phased_enqueue_sequence": 1}


def test_gpu_phased_hook_gate_rejects_stateful_legacy_hooks():
    args = _args(
        evolving_gym=True,
        evolving_gym_mode="tt_discover",
        rm_type="evolving-gym",
        group_rm=False,
        custom_generate_function_path=None,
        dynamic_sampling_filter_path=None,
        rollout_sample_filter_path="pkg:filter",
        rollout_all_samples_process_path=None,
    )

    with pytest.raises(RuntimeError, match="rollout_sample_filter_path"):
        sglang_rollout._validate_gpu_phased_rollout_hooks(args)


def test_finalize_gpu_phased_rollout_requires_full_outcome_closure(monkeypatch):
    sample = Sample()
    sample.index = 0
    generated = sglang_rollout.GeneratedRolloutBatch(
        rollout_id=3,
        groups=[[sample]],
        metrics=sglang_rollout.MetricGatherer(),
    )
    args = _args(
        tt_remove_constant_reward_groups=False,
        reward_key="reward",
    )

    async def forbidden_commit(*_args, **_kwargs):
        raise AssertionError("commit must not run before every reward is present")

    monkeypatch.setattr(sglang_rollout, "_commit_evolving_gym_rollout", forbidden_commit)
    with pytest.raises(RuntimeError, match="before every child has a reward"):
        _run(sglang_rollout.finalize_phased_rollout_async(args, 3, object(), generated))


def test_finalize_gpu_phased_rollout_commits_in_sample_order(monkeypatch):
    high = Sample()
    high.index = 9
    high.reward = {"reward": 1.0}
    low = Sample()
    low.index = 2
    low.reward = {"reward": 0.0}
    generated = sglang_rollout.GeneratedRolloutBatch(
        rollout_id=4,
        groups=[[high], [low]],
        metrics=sglang_rollout.MetricGatherer(),
    )
    args = _args(
        tt_remove_constant_reward_groups=False,
        reward_key="reward",
    )
    observed = {}

    async def capture_commit(_args, rollout_id, _data_source, all_data, train_data):
        observed["rollout_id"] = rollout_id
        observed["all"] = [group[0].index for group in all_data]
        observed["train"] = [group[0].index for group in train_data]

    monkeypatch.setattr(sglang_rollout, "_commit_evolving_gym_rollout", capture_commit)
    output = _run(sglang_rollout.finalize_phased_rollout_async(args, 4, object(), generated))

    assert observed == {"rollout_id": 4, "all": [9, 2], "train": [2, 9]}
    assert [group[0].index for group in output.samples] == [2, 9]


@pytest.mark.parametrize("style", ["qwen3", "qwen38_xhigh", "qwen38_medium"])
def test_two_phase_skips_qwen_prefill_when_thinking_already_closed(monkeypatch, style):
    calls = []
    close_token = 800
    tokenizer = _Tokenizer({"PROMPT": [1, 2], "</think>": [close_token]})
    phase1_tokens = [10, close_token, 12]
    phase2_tokens = [20, 21]
    _install_fake_state(monkeypatch, tokenizer)
    monkeypatch.setattr(sglang_rollout, "post", _make_fake_post([phase1_tokens, phase2_tokens], calls))

    sample = Sample(prompt="PROMPT")
    result = _run(
        sglang_rollout.generate(
            _args(tt_phase1_max_tokens=5, tt_context_window=32, tt_renderer_style=style),
            sample,
            {"max_new_tokens": 16},
        )
    )

    assert len(calls) == 2
    assert calls[1]["input_ids"] == [1, 2] + phase1_tokens
    assert "out of thinking tokens" not in result.response
    assert result.response_length == len(phase1_tokens) + len(phase2_tokens)
    assert result.loss_mask == [1] * len(phase1_tokens) + [1] * len(phase2_tokens)
    assert result.metadata["tt_two_phase"]["phase1_budget_hit"] is True
    assert result.metadata["tt_two_phase"]["forced_final_prefill"] is False
    assert result.metadata["tt_two_phase"]["phase2_started"] is True


def test_two_phase_no_prefill_and_no_phase2_budget_keeps_phase1_mask_state(monkeypatch):
    calls = []
    _install_fake_state(monkeypatch, _Tokenizer({"PROMPT": [1, 2]}))
    monkeypatch.setattr(sglang_rollout, "post", _make_fake_post([[10, 11, 12]], calls))
    monkeypatch.setattr(sglang_rollout, "build_tt_phase2_prefill", lambda *_args, **_kwargs: None)

    sample = Sample(prompt="PROMPT")
    result = _run(
        sglang_rollout.generate(
            _args(tt_phase1_max_tokens=5, tt_context_window=5, tt_context_buffer=1),
            sample,
            {"max_new_tokens": 16},
        )
    )

    assert len(calls) == 1
    assert result.response_length == 3
    assert result.loss_mask is None
    assert len(result.rollout_log_probs) == result.response_length


def test_stop_sequence_helper_supports_string_stops():
    tokenizer = _Tokenizer({"<STOP>": [88, 99]})

    assert sglang_rollout._hit_stop_sequence(tokenizer, [1, 88, 99], {"stop": ["<STOP>"]})
    assert not sglang_rollout._hit_stop_sequence(tokenizer, [1, 88], {"stop": ["<STOP>"]})


@pytest.mark.parametrize(
    "overrides,evaluation",
    [({"tt_enable_two_phase": False}, False), ({}, True), ({"partial_rollout": True}, False)],
)
def test_two_phase_observations_do_not_instrument_other_paths(monkeypatch, overrides, evaluation):
    calls = []
    _install_fake_state(monkeypatch, _Tokenizer({"PROMPT": [1, 2]}))
    monkeypatch.setattr(sglang_rollout, "post", _make_fake_post([[10]], calls, finish_types={0: "stop"}))
    result = _run(
        sglang_rollout.generate(_args(**overrides), Sample(prompt="PROMPT"), {"max_new_tokens": 16}, evaluation)
    )
    assert len(calls) == 1
    assert "tt_two_phase" not in result.metadata


def test_two_phase_observations_record_natural_early_stop_with_no_prior_metadata(monkeypatch):
    calls = []
    _install_fake_state(monkeypatch, _Tokenizer({"PROMPT": [1, 2]}))
    monkeypatch.setattr(sglang_rollout, "post", _make_fake_post([[10]], calls, finish_types={0: "stop"}))
    result = _run(
        sglang_rollout.generate(_args(), Sample(prompt="PROMPT", metadata=None), {"max_new_tokens": 16})
    )
    observation = result.metadata["tt_two_phase"]
    assert len(calls) == 1
    assert observation["phase1_requested_tokens"] == 3
    assert observation["phase1_generated_tokens"] == 1
    assert observation["phase1_budget_hit"] is False
    assert observation["phase2_started"] is False


def _phase_observation(**overrides):
    value = {
        "phase1_requested_tokens": 10,
        "phase1_generated_tokens": 3,
        "phase1_budget_hit": False,
        "forced_final_prefill": False,
        "phase2_started": False,
        "phase2_requested_tokens": 0,
        "phase2_generated_tokens": 0,
        "phase2_truncated": False,
        "phase2_no_budget": False,
    }
    value.update(overrides)
    return value


def test_two_phase_metrics_report_unknown_samples_and_no_budget_separately():
    natural = Sample(metadata={"tt_two_phase": _phase_observation()})
    no_budget = Sample(metadata={"tt_two_phase": _phase_observation(phase1_budget_hit=True, phase2_no_budget=True)})
    unknown = Sample(metadata=None)
    groups = [[natural], [[no_budget, unknown]]]
    metrics = sglang_rollout._collect_tt_two_phase_metrics(_args(), groups)
    prefix = "rollout/tt_two_phase/"
    assert metrics[prefix + "generated_count"] == 3
    assert metrics[prefix + "observed_count"] == 2
    assert metrics[prefix + "phase1_budget_hit_ratio"] == 0.5
    assert metrics[prefix + "phase2_no_budget_count"] == 1
    assert metrics[prefix + "phase2_started_count"] == 0
    assert metrics[prefix + "phase2_truncated_count"] == 0
    assert sglang_rollout._collect_tt_two_phase_metrics(_args(tt_enable_two_phase=False), groups) == {}


@pytest.mark.parametrize("phased", (False, True))
def test_two_phase_metrics_include_constant_reward_groups_excluded_from_training(monkeypatch, phased):
    groups = [
        [
            Sample(index=0, prompt="P", reward={"reward": 0.0}, metadata={"tt_two_phase": _phase_observation()}),
            Sample(index=1, prompt="P", reward={"reward": 1.0}, metadata={"tt_two_phase": _phase_observation()}),
        ],
        [
            Sample(index=2 + index, prompt="P", reward={"reward": 0.0}, metadata={"tt_two_phase": _phase_observation(
                phase1_generated_tokens=10,
                phase1_budget_hit=True,
                forced_final_prefill=True,
                phase2_started=True,
                phase2_requested_tokens=20,
                phase2_generated_tokens=20 if index else 5,
                phase2_truncated=bool(index),
            )})
            for index in range(2)
        ],
    ]
    args = _args(
        evolving_gym=True,
        evolving_gym_mode="tt_discover",
        rm_type="evolving-gym",
        rollout_global_dataset=False,
        tt_execution_evidence_v2_enabled=False,
        evolving_gym_record=False,
        rollout_batch_size=2,
        n_samples_per_prompt=2,
        dynamic_sampling_filter_path=None,
        tt_remove_constant_reward_groups=True,
        rollout_sample_filter_path=None,
        rollout_all_samples_process_path=None,
        reward_key="reward",
    )
    if phased:
        async def no_commit(*_args):
            pass

        monkeypatch.setattr(sglang_rollout, "_commit_evolving_gym_rollout", no_commit)
        generated = sglang_rollout.GeneratedRolloutBatch(0, groups, sglang_rollout.MetricGatherer())
        output = _run(sglang_rollout.finalize_phased_rollout_async(args, 0, object(), generated))
    else:
        runtime_consumers = []

        class State:
            pendings = set()

            def submit_generate_tasks(self, submitted):
                async def complete(group):
                    return group
                self.pendings = {asyncio.create_task(complete(group)) for group in submitted}

            def reset(self):
                pass

        monkeypatch.setattr(sglang_rollout, "GenerateState", lambda _args: State())
        args.rollout_all_samples_process_path = "test.runtime_consumer"
        monkeypatch.setattr(sglang_rollout, "load_function", lambda _path: (
            lambda *_args: runtime_consumers.append("sample_hook")
        ))
        data_source = SimpleNamespace(
            get_samples=lambda _count: groups,
            evolving_gym_manager=SimpleNamespace(
                begin_tt_execution_rollout=lambda _rollout_id: None,
                gym=SimpleNamespace(
                    database=SimpleNamespace(update_database_from_temp=lambda **_kwargs: runtime_consumers.append("merge")),
                    prune_tt_runtime_environments=lambda: runtime_consumers.append("prune"),
                ),
            ),
        )
        output, aborted = _run(sglang_rollout.generate_rollout_async(args, 0, data_source))
        assert aborted == []
        assert runtime_consumers == ["merge", "sample_hook", "prune"]

    assert [[sample.index for sample in group] for group in output.samples] == [[0, 1]]
    prefix = "rollout/tt_two_phase/"
    assert output.metrics[prefix + "generated_count"] == 4
    assert output.metrics[prefix + "observed_count"] == 4
    assert output.metrics[prefix + "phase1_budget_hit_count"] == 2
    assert output.metrics[prefix + "phase1_budget_hit_ratio"] == 0.5
    assert output.metrics[prefix + "phase2_started_count"] == 2
    assert output.metrics[prefix + "phase2_truncated_count"] == 1
    assert output.metrics[prefix + "phase2_truncated_ratio"] == 0.5
    assert output.metrics[prefix + "phase1_generated_tokens_mean"] == 6.5
    assert output.metrics[prefix + "phase2_generated_tokens_mean"] == 12.5
    assert output.metrics["rollout/dynamic_filter/drop_tt_constant_reward_group"] == 1


@pytest.mark.parametrize("completion_order", [(0, 1, 2), (2, 1, 0)])
@pytest.mark.parametrize(("nonconstant_group", "drop_all"), [(None, False), (1, False), (None, True)])
def test_tt_training_groups_match_upstream_submission_order(
    monkeypatch, completion_order, nonconstant_group, drop_all
):
    # Execute both upstream functions from their source, without importing the
    # unrelated Tinker training stack or copying the filtering rule.
    upstream_root = reference_root() / "ttt_discover"
    namespace = {"Any": object, "List": list, "TrajectoryGroup": SimpleNamespace, "logger": logging.getLogger(__name__)}
    for relative_path, name in (
        ("tinker_utils/misc_utils.py", "all_same"),
        ("rl/data_processing.py", "remove_constant_reward_groups"),
    ):
        source_path = upstream_root / relative_path
        source = source_path.read_text()
        node = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == name)
        exec(compile(ast.get_source_segment(source, node), str(source_path), "exec"), namespace)

    groups = [
        [Sample(index=2 * group_index + offset, prompt="P", reward={
            "reward": float(offset if group_index == nonconstant_group else group_index)
        }) for offset in range(2)]
        for group_index in range(3)
    ]
    upstream_groups = [SimpleNamespace(
        samples=group,
        get_total_rewards=lambda group=group: [sample.reward["reward"] for sample in group],
    ) for group in groups]
    expected = [group.samples for group in namespace["remove_constant_reward_groups"](upstream_groups)]
    collected_order = []
    gates = {}

    class State:
        pendings = set()

        def submit_generate_tasks(self, submitted):
            gates.update({index: asyncio.Event() for index in range(3)})
            gates[completion_order[0]].set()

            async def complete(index, group):
                await gates[index].wait()
                return group

            self.pendings = {asyncio.create_task(complete(index, group)) for index, group in enumerate(submitted)}

        def reset(self):
            pass

    def observe_completion(_filter, _args, group):
        collected_order.append(group[0].index // 2)
        if len(collected_order) < len(completion_order):
            gates[completion_order[len(collected_order)]].set()
        return SimpleNamespace(keep=not drop_all, reason="test_drop_all")

    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda _args: State())
    monkeypatch.setattr(sglang_rollout, "call_dynamic_filter", observe_completion)
    args = _args(
        evolving_gym=True, evolving_gym_mode="tt_discover", rm_type="evolving-gym",
        rollout_global_dataset=False, tt_batch_audit_enabled=False,
        tt_execution_evidence_v2_enabled=False, evolving_gym_record=False,
        rollout_batch_size=3, n_samples_per_prompt=2,
        dynamic_sampling_filter_path=None, tt_remove_constant_reward_groups=True,
        rollout_sample_filter_path=None, rollout_all_samples_process_path=None,
        reward_key="reward",
    )
    data_source = SimpleNamespace(
        get_samples=lambda _count: groups,
        evolving_gym_manager=SimpleNamespace(
            begin_tt_execution_rollout=lambda _rollout_id: None,
            gym=SimpleNamespace(
                database=SimpleNamespace(update_database_from_temp=lambda **_kwargs: None),
                prune_tt_runtime_environments=lambda: None,
            ),
        ),
    )
    output, aborted = _run(sglang_rollout.generate_rollout_async(args, 0, data_source))
    assert collected_order == list(completion_order)
    assert aborted == []
    assert [[sample.index for sample in group] for group in output.samples] == [
        [sample.index for sample in group] for group in expected
    ]
