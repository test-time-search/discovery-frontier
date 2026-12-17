"""Shared execution result transport for isolated CPU evaluation."""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List


@dataclass
class ExecutionResult:
    """Standardized execution result for any program type"""
    success: bool                           # Whether execution completed successfully
    exit_code: int                          # Process exit code
    stdout: str                            # Standard output
    stderr: str                            # Standard error
    runtime_seconds: float                 # Actual runtime
    timeout_occurred: bool                 # Whether timeout was hit
    memory_usage_mb: float = 0.0          # Memory usage if available
    resource_telemetry: Dict[str, Any] = None

    # Additional execution metadata
    command_executed: List[str] = None     # Actual command that was run
    working_directory: str = ""            # Working directory used
    environment_vars: Dict[str, str] = None

    def __post_init__(self):
        if self.command_executed is None:
            self.command_executed = []
        if self.environment_vars is None:
            self.environment_vars = {}
        if self.resource_telemetry is None:
            self.resource_telemetry = {}

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ExecutionResult':
        """Create from dictionary"""
        return cls(**data)
