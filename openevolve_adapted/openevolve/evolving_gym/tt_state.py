from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional
import time
import uuid


def _is_fenced_code_block(code: str) -> bool:
    stripped = (code or "").strip()
    return stripped.startswith("```") and stripped.endswith("```")


@dataclass
class TTState:
    """State container for TT-style test-time search."""

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    program_id: str = ""
    parent_state_id: Optional[str] = None
    timestep: int = 0
    value: float = 0.0
    raw_score: float = 0.0
    code: str = ""
    construction: Any = None
    parent_values: list[float] = field(default_factory=list)
    observation: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    historical_lineage_path_ids_root_to_self: list[str] = field(default_factory=list)
    lineage_path_source: str = "historical_snapshot"
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "program_id": self.program_id,
            "parent_state_id": self.parent_state_id,
            "timestep": self.timestep,
            "value": self.value,
            "raw_score": self.raw_score,
            "code": self.code,
            "construction": self.construction,
            "parent_values": list(self.parent_values),
            "observation": self.observation,
            "metadata": self.metadata,
            "historical_lineage_path_ids_root_to_self": list(self.historical_lineage_path_ids_root_to_self),
            "lineage_path_source": self.lineage_path_source,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TTState":
        return cls(
            id=data.get("id", str(uuid.uuid4())),
            program_id=data.get("program_id", ""),
            parent_state_id=data.get("parent_state_id"),
            timestep=int(data.get("timestep", 0)),
            value=float(data.get("value", 0.0)),
            raw_score=float(data.get("raw_score", 0.0)),
            code=data.get("code", ""),
            construction=data.get("construction"),
            parent_values=[float(v) for v in data.get("parent_values", []) or []],
            observation=data.get("observation", ""),
            metadata=data.get("metadata", {}) or {},
            historical_lineage_path_ids_root_to_self=[
                str(v) for v in data.get("historical_lineage_path_ids_root_to_self", []) or []
            ],
            lineage_path_source=str(data.get("lineage_path_source") or "historical_snapshot"),
            created_at=float(data.get("created_at", time.time())),
        )

    def to_prompt(
        self,
        target: float,
        metric_name: str = "value",
        maximize: bool = True,
        language: str = "",
    ) -> str:
        """Render upstream-compatible TTT-discover state context."""
        value_ctx = f"You are iteratively optimizing {metric_name}."
        improvement_direction = "higher" if maximize else "lower"

        has_code = bool(self.code and self.code.strip())
        if has_code:
            value_ctx += "\nHere is the last code we ran:\n"
            # Some upstream TTT-discover envs persist code fences in State.code.
            # Trust an existing single fenced block instead of nesting it.
            if _is_fenced_code_block(self.code):
                value_ctx += self.code
            elif language:
                value_ctx += f"```{language}\n{self.code}\n```"
            else:
                value_ctx += self.code
        else:
            value_ctx += "\nNo previous code available."

        if self.parent_values and self.value is not None and self.construction:
            before_value = self.parent_values[0] if maximize else -self.parent_values[0]
            after_value = self.value if maximize else -self.value
            current_gap = target - after_value if maximize else after_value - target
            value_ctx += (
                f"\nHere is the {metric_name} before and after running the code above "
                f"({improvement_direction} is better): {before_value:.6f} -> {after_value:.6f}"
            )
            value_ctx += (
                f"\nTarget: {target}. Current gap: {current_gap:.6f}. "
                "Further improvements will also be generously rewarded."
            )
        elif self.value is not None:
            after_value = self.value if maximize else -self.value
            current_gap = target - after_value if maximize else after_value - target
            # Deliberate divergence from upstream: upstream hardcodes "higher" here,
            # which is directionally wrong for no-parent minimize states.
            value_ctx += f"\nCurrent {metric_name} ({improvement_direction} is better): {after_value:.6f}"
            value_ctx += (
                f"\nTarget: {target}. Current gap: {current_gap:.6f}. "
                "Further improvements will also be generously rewarded."
            )
        else:
            value_ctx += f"\nTarget {metric_name}: {target}"

        if self.observation and self.observation.strip():
            stdout = self.observation.strip()
            if len(stdout) > 500:
                stdout = "\n\n\t\t ...(TRUNCATED)...\n" + stdout[-500:]
            value_ctx += f"\n\n--- Previous Program Output ---\n{stdout}\n--- End Output ---"

        return value_ctx
