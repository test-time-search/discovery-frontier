"""Typed contracts for externally verified, ordered OpenEvolve evaluations.

The objects in this module contain no evaluator or gym implementation state.  Keeping
them at the top-level package avoids importing ``openevolve.evolving_gym`` (whose
package initializer imports the gym itself) from :mod:`openevolve.evaluator`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Tuple, Union

from openevolve.database import Program


def _require_identity(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


@dataclass(frozen=True)
class PreparedExternalEvaluation:
    """Purely prepared child that still requires an external verifier result."""

    preparation_id: str
    child_program_id: str
    response: str
    parent_program: Program
    tt_context: Optional[Mapping[str, Any]]
    child_code: str
    child_state_code: str
    changes_summary: str
    evaluation_code: str
    iteration_started_at: float
    iteration_found: int

    def __post_init__(self) -> None:
        _require_identity(self.preparation_id, "preparation_id")
        _require_identity(self.child_program_id, "child_program_id")


@dataclass(frozen=True)
class PreparedTerminalFailure:
    """Parse/setup failure that must be committed in normal child order."""

    preparation_id: str
    child_program_id: str
    response: str
    parent_program: Program
    tt_context: Optional[Mapping[str, Any]]
    combined_score: float
    error_message: str
    error_type: str
    child_code: str
    changes_summary: Optional[str]
    artifacts: Mapping[str, Any] = field(default_factory=dict)
    iteration_started_at: float = 0.0

    def __post_init__(self) -> None:
        _require_identity(self.preparation_id, "preparation_id")
        _require_identity(self.child_program_id, "child_program_id")
        _require_identity(self.error_type, "error_type")
        if not isinstance(self.error_message, str) or not self.error_message:
            raise ValueError("error_message must be a non-empty string")


PreparedResponse = Union[PreparedExternalEvaluation, PreparedTerminalFailure]


@dataclass(frozen=True)
class ExternalEvaluationPayload:
    """Source-owned verifier output offered to a manager-side Evaluator.

    Runtime ownership is offered as one all-or-none triple.  The source actor keeps
    its registry entry until the returned handle confirms that the evaluator has
    atomically renamed the directory into manager ownership.
    """

    result_id: str
    preparation_id: str
    child_program_id: str
    metrics: Mapping[str, Any]
    artifacts: Mapping[str, Any] = field(default_factory=dict)
    runtime_environment_path: Optional[str] = None
    source_runtime_root: Optional[str] = None
    ownership_token: Optional[str] = None

    def __post_init__(self) -> None:
        _require_identity(self.result_id, "result_id")
        _require_identity(self.preparation_id, "preparation_id")
        _require_identity(self.child_program_id, "child_program_id")
        if not isinstance(self.metrics, Mapping):
            raise TypeError("metrics must be a mapping")
        if not isinstance(self.artifacts, Mapping):
            raise TypeError("artifacts must be a mapping")
        runtime_fields = (
            self.runtime_environment_path,
            self.source_runtime_root,
            self.ownership_token,
        )
        if any(value is not None for value in runtime_fields):
            if not all(isinstance(value, str) and value.strip() for value in runtime_fields):
                raise ValueError(
                    "runtime_environment_path, source_runtime_root, and ownership_token "
                    "must be supplied together as non-empty strings"
                )


@dataclass(frozen=True)
class AdoptedExternalEvaluation:
    """Opaque, manager-owned handle returned after successful adoption."""

    result_id: str
    preparation_id: str
    child_program_id: str
    runtime_environment_path: Optional[str] = None
    ownership_token: Optional[str] = None

    def __post_init__(self) -> None:
        _require_identity(self.result_id, "result_id")
        _require_identity(self.preparation_id, "preparation_id")
        _require_identity(self.child_program_id, "child_program_id")
        if (self.runtime_environment_path is None) != (self.ownership_token is None):
            raise ValueError(
                "runtime_environment_path and ownership_token must both be set or both be None"
            )
        if self.runtime_environment_path is not None:
            _require_identity(self.runtime_environment_path, "runtime_environment_path")
            _require_identity(self.ownership_token, "ownership_token")


@dataclass(frozen=True)
class ConsumedExternalEvaluation:
    """Detached verifier result consumed exactly once from manager registries."""

    result_id: str
    preparation_id: str
    child_program_id: str
    metrics: Mapping[str, Any]
    artifacts: Mapping[str, Any]
    runtime_environment_path: Optional[str] = None
    ownership_token: Optional[str] = None

    def __post_init__(self) -> None:
        _require_identity(self.result_id, "result_id")
        _require_identity(self.preparation_id, "preparation_id")
        _require_identity(self.child_program_id, "child_program_id")
        if not isinstance(self.metrics, Mapping):
            raise TypeError("metrics must be a mapping")
        if not isinstance(self.artifacts, Mapping):
            raise TypeError("artifacts must be a mapping")
        if (self.runtime_environment_path is None) != (self.ownership_token is None):
            raise ValueError(
                "runtime_environment_path and ownership_token must both be set or both be None"
            )
        if self.runtime_environment_path is not None:
            _require_identity(self.runtime_environment_path, "runtime_environment_path")
            _require_identity(self.ownership_token, "ownership_token")


@dataclass(frozen=True)
class PhasedEvaluationBatch:
    """Minimal cleanup view accepted by the gym's phased abort boundary."""

    rollout_id: int
    adoptions: Tuple[AdoptedExternalEvaluation, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.rollout_id, bool) or not isinstance(self.rollout_id, int):
            raise TypeError("rollout_id must be an integer")
        if self.rollout_id < 0:
            raise ValueError("rollout_id must be non-negative")
        if not isinstance(self.adoptions, tuple):
            raise TypeError("adoptions must be a tuple")
        if not all(isinstance(item, AdoptedExternalEvaluation) for item in self.adoptions):
            raise TypeError("adoptions must contain AdoptedExternalEvaluation handles")


__all__ = [
    "AdoptedExternalEvaluation",
    "ConsumedExternalEvaluation",
    "ExternalEvaluationPayload",
    "PhasedEvaluationBatch",
    "PreparedExternalEvaluation",
    "PreparedResponse",
    "PreparedTerminalFailure",
]
