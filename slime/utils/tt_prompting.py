from __future__ import annotations

from datetime import datetime
from typing import Any

# The GPT-OSS prompt markers and system prompt text below intentionally mirror the
# vendored TTT-discover implementation:
# - TTT-discover/ttt_discover/tinker_utils/renderers.py
# - TTT-discover/ttt_discover/discovery.py
# Keeping these strings aligned preserves the rollout prompt contract used by the
# upstream AC1 setup.

QWEN3_PHASE2_PREFILL = "\n\n... okay, I am out of thinking tokens. I need to send my final message now.\n"
QWEN3_PHASE2_CLOSE_THINK_PREFILL = QWEN3_PHASE2_PREFILL + "</think>\n\n"
GPT_OSS_PHASE2_PREFILL = "\n\n... okay, I am out of thinking tokens. I need to send my final message now."
GPT_OSS_FINAL_MARKER = "<|end|><|start|>assistant<|channel|>final<|message|>"
GPT_OSS_FINAL_CHANNEL_INDICATOR = "<|channel|>final<|message|>"
GPT_OSS_END_MARKER = "<|end|>"
DEEPSEEK_R1_QWEN_BOS = "<｜begin▁of▁sentence｜>"
DEEPSEEK_R1_QWEN_EOS = "<｜end▁of▁sentence｜>"
DEEPSEEK_R1_QWEN_USER = "<｜User｜>"
DEEPSEEK_R1_QWEN_ASSISTANT = "<｜Assistant｜>"
GPT_OSS_SYSTEM_PROMPT_PREFIX = (
    "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\n"
    "Knowledge cutoff: 2024-06\n"
)
GPT_OSS_SYSTEM_PROMPT_SUFFIX = (
    "\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>"
)


def _normalize_style(style: str | None) -> str | None:
    if style is None:
        return None
    stripped = style.strip()
    return stripped or None


def build_tt_generation_prompt(
    messages: list[dict[str, str]],
    renderer_style: str,
    tokenizer: Any | None = None,
) -> str:
    style = _normalize_style(renderer_style)
    if style == "qwen3":
        return _build_qwen3_generation_prompt(messages)
    if style in {"qwen38_xhigh", "qwen38_medium"}:
        if tokenizer is None:
            raise ValueError(f"{style} renderer requires the checkpoint tokenizer")
        # Use the checkpoint's effort-aware template.  Medium preserves thinking
        # but omits xhigh's additional instruction; it is not a shorter token cap.
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
            reasoning_effort=style.removeprefix("qwen38_"),
        )
    if style == "deepseek_r1_qwen3":
        return _build_deepseek_r1_qwen_generation_prompt(messages)
    if style == "gpt_oss_high_reasoning":
        return _build_gpt_oss_generation_prompt(messages, reasoning_effort="high")
    raise ValueError(f"Unsupported TT renderer style: {renderer_style}")


def resolve_tt_stop_token_ids(tokenizer: Any, renderer_style: str | None) -> list[int] | None:
    style = _normalize_style(renderer_style)
    if style is None:
        return None

    if style == "deepseek_r1_qwen3":
        eos_token_id = getattr(tokenizer, "eos_token_id", None)
        if isinstance(eos_token_id, int):
            return [eos_token_id]
        token_id = tokenizer.convert_tokens_to_ids(DEEPSEEK_R1_QWEN_EOS)
        if isinstance(token_id, int):
            return [token_id]
        raise ValueError(
            "DeepSeek-R1 Qwen stop token not found "
            f"(eos_token_id={eos_token_id}, convert_tokens_to_ids={token_id})"
        )

    token_text = {
        "qwen3": "<|im_end|>",
        "qwen38_xhigh": "<|im_end|>",
        "qwen38_medium": "<|im_end|>",
        "gpt_oss_high_reasoning": "<|return|>",
    }.get(style)
    if token_text is None:
        raise ValueError(f"Unsupported TT renderer style: {renderer_style}")

    token_id = tokenizer.convert_tokens_to_ids(token_text)
    unk_token_id = getattr(tokenizer, "unk_token_id", None)
    if not isinstance(token_id, int) or token_id == unk_token_id:
        raise ValueError(
            f"Stop token {token_text!r} not found in tokenizer vocabulary "
            f"(got token_id={token_id}, unk_token_id={unk_token_id})"
        )
    return [token_id]


def build_tt_phase2_prefill(tokenizer: Any, renderer_style: str | None, phase1_tokens: list[int]) -> str | None:
    style = _normalize_style(renderer_style)
    if style in {"qwen3", "qwen38_xhigh", "qwen38_medium"}:
        close_think_tokens = tokenizer.encode("</think>", add_special_tokens=False)
        if _contains_subsequence(phase1_tokens, close_think_tokens):
            return None
        return QWEN3_PHASE2_CLOSE_THINK_PREFILL
    if style in {None, "deepseek_r1_qwen3"}:
        return QWEN3_PHASE2_PREFILL
    if style != "gpt_oss_high_reasoning":
        raise ValueError(f"Unsupported TT renderer style: {renderer_style}")

    final_channel_tokens = tokenizer.encode(GPT_OSS_FINAL_CHANNEL_INDICATOR, add_special_tokens=False)
    if _contains_subsequence(phase1_tokens, final_channel_tokens):
        return None

    end_tokens = tokenizer.encode(GPT_OSS_END_MARKER, add_special_tokens=False)
    if _ends_with(phase1_tokens, end_tokens):
        return GPT_OSS_PHASE2_PREFILL + "<|start|>assistant<|channel|>final<|message|>"
    return GPT_OSS_PHASE2_PREFILL + GPT_OSS_FINAL_MARKER


def extract_tt_response_text(tokenizer: Any, renderer_style: str | None, generated_tokens: list[int]) -> str:
    style = _normalize_style(renderer_style)
    if style is None:
        return tokenizer.decode(generated_tokens)
    if style in {"qwen3", "qwen38_xhigh", "qwen38_medium"}:
        return _extract_qwen3_response_text(tokenizer, generated_tokens)
    if style == "deepseek_r1_qwen3":
        return _extract_deepseek_r1_qwen_response_text(tokenizer, generated_tokens)
    if style == "gpt_oss_high_reasoning":
        return _extract_gpt_oss_response_text(tokenizer, generated_tokens)
    raise ValueError(f"Unsupported TT renderer style: {renderer_style}")


def _build_qwen3_generation_prompt(messages: list[dict[str, str]]) -> str:
    parts: list[str] = []
    for idx, message in enumerate(messages):
        role = message["role"]
        content = message["content"]
        prefix = "\n" if idx > 0 else ""
        rendered_prefix = f"{prefix}<|im_start|>{role}\n"
        if role == "assistant":
            content = _strip_qwen3_history_thinking(content)
            if "<think>" not in content:
                rendered_prefix += "<think>\n"
        parts.append(rendered_prefix + content + "<|im_end|>")
    assistant_prefix = "\n" if parts else ""
    parts.append(f"{assistant_prefix}<|im_start|>assistant\n<think>\n")
    return "".join(parts)


def _build_deepseek_r1_qwen_generation_prompt(messages: list[dict[str, str]]) -> str:
    system_parts: list[str] = []
    parts: list[str] = [DEEPSEEK_R1_QWEN_BOS]

    for message in messages:
        role = message["role"]
        content = message["content"]
        if role == "system":
            system_parts.append(content)
            continue
        if role == "user":
            if system_parts:
                parts.append("\n\n".join(system_parts))
                system_parts.clear()
            parts.append(f"{DEEPSEEK_R1_QWEN_USER}{content}{DEEPSEEK_R1_QWEN_ASSISTANT}")
            continue
        if role == "assistant":
            content = _strip_qwen3_history_thinking(content)
            parts.append(f"{content}{DEEPSEEK_R1_QWEN_EOS}")
            continue
        raise ValueError(f"Unsupported role for deepseek_r1_qwen3 renderer: {role}")

    if system_parts:
        parts.append("\n\n".join(system_parts))

    if not messages or messages[-1]["role"] != "user":
        parts.append(DEEPSEEK_R1_QWEN_ASSISTANT)

    return "".join(parts)


def _build_gpt_oss_generation_prompt(messages: list[dict[str, str]], reasoning_effort: str) -> str:
    # Use a live current date here because the vendored GPT-OSS renderer in
    # TTT-discover also includes the current date in the synthesized system prompt.
    system_prompt = (
        GPT_OSS_SYSTEM_PROMPT_PREFIX
        + f"Current date: {datetime.now().strftime('%Y-%m-%d')}\n\n"
        + f"Reasoning: {reasoning_effort}"
        + GPT_OSS_SYSTEM_PROMPT_SUFFIX
    )
    parts = [system_prompt]
    for message in messages:
        role = message["role"]
        content = message["content"]
        parts.append(f"<|start|>{role}<|message|>{content}<|end|>")
    parts.append("<|start|>assistant")
    return "".join(parts)


def _extract_qwen3_response_text(tokenizer: Any, generated_tokens: list[int]) -> str:
    stop_tokens = resolve_tt_stop_token_ids(tokenizer, "qwen3")
    assert stop_tokens is not None
    stop_token = stop_tokens[0]
    if stop_token in generated_tokens:
        generated_tokens = generated_tokens[: generated_tokens.index(stop_token)]
    return tokenizer.decode(generated_tokens)


def _extract_deepseek_r1_qwen_response_text(tokenizer: Any, generated_tokens: list[int]) -> str:
    stop_tokens = resolve_tt_stop_token_ids(tokenizer, "deepseek_r1_qwen3")
    assert stop_tokens is not None
    stop_token = stop_tokens[0]
    if stop_token in generated_tokens:
        generated_tokens = generated_tokens[: generated_tokens.index(stop_token)]
    return tokenizer.decode(generated_tokens)


def _extract_gpt_oss_response_text(tokenizer: Any, generated_tokens: list[int]) -> str:
    stop_tokens = resolve_tt_stop_token_ids(tokenizer, "gpt_oss_high_reasoning")
    assert stop_tokens is not None
    stop_token = stop_tokens[0]
    if stop_token in generated_tokens:
        generated_tokens = generated_tokens[: generated_tokens.index(stop_token)]

    decoded = tokenizer.decode(generated_tokens)
    final_marker_idx = decoded.rfind(GPT_OSS_FINAL_CHANNEL_INDICATOR)
    if final_marker_idx >= 0:
        decoded = decoded[final_marker_idx + len(GPT_OSS_FINAL_CHANNEL_INDICATOR) :]
    decoded = decoded.replace(GPT_OSS_END_MARKER, "")
    return decoded


def _strip_qwen3_history_thinking(content: str) -> str:
    if "</think>" not in content:
        return content
    return content.split("</think>", 1)[1].lstrip()


def _contains_subsequence(tokens: list[int], pattern_tokens: list[int]) -> bool:
    if not pattern_tokens or len(pattern_tokens) > len(tokens):
        return False
    for idx in range(len(tokens) - len(pattern_tokens) + 1):
        if tokens[idx : idx + len(pattern_tokens)] == pattern_tokens:
            return True
    return False


def _ends_with(tokens: list[int], suffix_tokens: list[int]) -> bool:
    if not suffix_tokens or len(suffix_tokens) > len(tokens):
        return False
    return tokens[-len(suffix_tokens) :] == suffix_tokens
