import pytest

from slime.utils.tt_prompting import (
    DEEPSEEK_R1_QWEN_ASSISTANT,
    DEEPSEEK_R1_QWEN_BOS,
    DEEPSEEK_R1_QWEN_EOS,
    DEEPSEEK_R1_QWEN_USER,
    GPT_OSS_FINAL_MARKER,
    GPT_OSS_PHASE2_PREFILL,
    build_tt_generation_prompt,
    build_tt_phase2_prefill,
    extract_tt_response_text,
    resolve_tt_stop_token_ids,
)


class _DummyTokenizer:
    def __init__(self, vocab, unk_token_id=0):
        self._vocab = dict(vocab)
        self.unk_token_id = unk_token_id
        self.eos_token_id = None

    def convert_tokens_to_ids(self, token_text):
        return self._vocab.get(token_text, self.unk_token_id)

    def encode(self, *_args, **_kwargs):
        raise AssertionError("resolve_tt_stop_token_ids should use convert_tokens_to_ids")


class _EncodingTokenizer:
    def __init__(self, mapping):
        self.mapping = dict(mapping)

    def encode(self, text, add_special_tokens=False):
        if text in self.mapping:
            return list(self.mapping[text])
        return [ord(ch) % 251 for ch in text]


class _Qwen38TemplateTokenizer:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return "official-qwen38-prompt"


def test_resolve_tt_stop_token_ids_uses_vocab_lookup_for_qwen3():
    tokenizer = _DummyTokenizer({"<|im_end|>": 151645})

    assert resolve_tt_stop_token_ids(tokenizer, "qwen3") == [151645]


@pytest.mark.parametrize("effort", ["xhigh", "medium"])
def test_qwen38_renderer_uses_official_effort_chat_template(effort):
    tokenizer = _Qwen38TemplateTokenizer()
    messages = [{"role": "user", "content": "Solve AC1."}]

    prompt = build_tt_generation_prompt(messages, f"qwen38_{effort}", tokenizer)

    assert prompt == "official-qwen38-prompt"
    assert tokenizer.calls == [
        (
            messages,
            {
                "tokenize": False,
                "add_generation_prompt": True,
                "enable_thinking": True,
                "reasoning_effort": effort,
            },
        )
    ]


@pytest.mark.parametrize("style", ["qwen38_xhigh", "qwen38_medium"])
def test_qwen38_renderer_rejects_missing_tokenizer(style):
    with pytest.raises(ValueError, match="requires the checkpoint tokenizer"):
        build_tt_generation_prompt([], style)


@pytest.mark.parametrize("style", ["qwen38_xhigh", "qwen38_medium"])
def test_qwen38_stop_and_phase2_match_qwen_contract(style):
    stop_tokenizer = _DummyTokenizer({"<|im_end|>": 248045})
    assert resolve_tt_stop_token_ids(stop_tokenizer, style) == [248045]

    phase2_tokenizer = _EncodingTokenizer({"</think>": [42]})
    assert build_tt_phase2_prefill(
        phase2_tokenizer, style, [1, 2, 3]
    ) == build_tt_phase2_prefill(phase2_tokenizer, "qwen3", [1, 2, 3])
    assert build_tt_phase2_prefill(phase2_tokenizer, style, [1, 42, 3]) is None


@pytest.mark.parametrize("style", ["qwen38_xhigh", "qwen38_medium"])
def test_qwen38_extract_preserves_natural_thinking_and_final_until_eos(style):
    tokenizer = _DummyTokenizer({"<|im_end|>": 248045})
    observed = []

    def decode(tokens):
        observed.append(tokens)
        return "thinking</think>final"

    tokenizer.decode = decode
    assert extract_tt_response_text(tokenizer, style, [7, 8, 9, 248045, 10]) == "thinking</think>final"
    assert observed == [[7, 8, 9]]


def test_resolve_tt_stop_token_ids_uses_vocab_lookup_for_gpt_oss():
    tokenizer = _DummyTokenizer({"<|return|>": 320123})

    assert resolve_tt_stop_token_ids(tokenizer, "gpt_oss_high_reasoning") == [320123]


def test_resolve_tt_stop_token_ids_rejects_missing_special_token():
    tokenizer = _DummyTokenizer({})

    with pytest.raises(ValueError, match="not found in tokenizer vocabulary"):
        resolve_tt_stop_token_ids(tokenizer, "qwen3")


def test_resolve_tt_stop_token_ids_uses_eos_token_for_deepseek_legacy():
    tokenizer = _DummyTokenizer({}, unk_token_id=None)
    tokenizer.eos_token_id = 151643

    assert resolve_tt_stop_token_ids(tokenizer, "deepseek_r1_qwen3") == [151643]


def test_build_tt_generation_prompt_for_deepseek_legacy_renderer():
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Solve AC1."},
    ]

    prompt = build_tt_generation_prompt(messages, "deepseek_r1_qwen3")

    assert prompt == (
        DEEPSEEK_R1_QWEN_BOS
        + "You are a helpful assistant."
        + f"{DEEPSEEK_R1_QWEN_USER}Solve AC1.{DEEPSEEK_R1_QWEN_ASSISTANT}"
    )


def test_build_tt_generation_prompt_for_deepseek_legacy_strips_history_thinking():
    messages = [
        {"role": "user", "content": "Question"},
        {"role": "assistant", "content": "<think>\ninternal\n</think>\nAnswer"},
        {"role": "user", "content": "Follow-up"},
    ]

    prompt = build_tt_generation_prompt(messages, "deepseek_r1_qwen3")

    assert f"Answer{DEEPSEEK_R1_QWEN_EOS}" in prompt
    assert "<think>" not in prompt


@pytest.mark.parametrize("close_tokens", ([42], [42, 43]))
def test_qwen3_phase2_prefill_closes_unclosed_thinking_block(close_tokens):
    tokenizer = _EncodingTokenizer({"</think>": close_tokens})

    prefill = build_tt_phase2_prefill(tokenizer, "qwen3", [1, 2, 3])

    assert prefill is not None
    assert "out of thinking tokens" in prefill
    assert "</think>\n\n" in prefill


@pytest.mark.parametrize("close_tokens", ([42], [42, 43]))
def test_qwen3_phase2_prefill_is_skipped_after_thinking_closed(close_tokens):
    tokenizer = _EncodingTokenizer({"</think>": close_tokens})

    prefill = build_tt_phase2_prefill(tokenizer, "qwen3", [1, *close_tokens, 3])

    assert prefill is None


def test_gpt_oss_phase2_prefill_still_uses_final_channel_marker():
    tokenizer = _EncodingTokenizer(
        {
            "<|channel|>final<|message|>": [301, 302],
            "<|end|>": [303],
        }
    )

    prefill = build_tt_phase2_prefill(tokenizer, "gpt_oss_high_reasoning", [1, 2, 3])

    assert prefill == GPT_OSS_PHASE2_PREFILL + GPT_OSS_FINAL_MARKER
