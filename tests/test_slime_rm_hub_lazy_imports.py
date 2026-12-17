from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_custom_reward_does_not_import_unused_reward_dependencies() -> None:
    code = textwrap.dedent(
        """
        import asyncio
        import sys
        from types import SimpleNamespace

        from slime.rollout import rm_hub
        from slime.rollout.rm_hub import get_deepscaler_rule_based_reward

        calls = []

        async def custom_reward(passed_args, payload, **kwargs):
            calls.append((passed_args, payload, kwargs))
            if isinstance(payload, list):
                return [7 for _sample in payload]
            return 7

        rm_hub.load_function = lambda _path: custom_reward
        args = SimpleNamespace(custom_rm_path="tests.fake.custom_reward", rm_type=None)
        sample = SimpleNamespace(metadata={}, response="unused", label="unused")

        assert asyncio.run(rm_hub.async_rm(args, sample, marker="one")) == 7
        assert asyncio.run(rm_hub.batched_async_rm(args, [sample], marker="batch")) == [7]
        assert calls == [
            (args, sample, {"marker": "one"}),
            (args, [sample], {"marker": "batch"}),
        ]
        assert callable(get_deepscaler_rule_based_reward)
        assert callable(rm_hub.extract_boxed_answer)
        assert callable(rm_hub.grade_answer_verl)
        assert "aiohttp" not in sys.modules
        assert "slime.rollout.rm_hub.deepscaler" not in sys.modules
        assert "slime.rollout.rm_hub.math_utils" not in sys.modules
        """
    )

    subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        check=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
