from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class PromptBuilderContext:
    """Runtime context for task-aware prompt builders."""

    task: str
    problem_type: str
    core_parameters: Dict[str, Any] = field(default_factory=dict)
    language: str = "python"
    tt_state: Optional[Any] = None
    tt_target_metric: Optional[float] = None
    tt_optimize_mode: str = "maximize"
    current_program: str = ""
    program_metrics: Dict[str, Any] = field(default_factory=dict)
    template_variables: Dict[str, Any] = field(default_factory=dict)
