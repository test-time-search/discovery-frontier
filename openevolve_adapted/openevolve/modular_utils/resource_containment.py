"""Shared fatal error contract for execution containment and lifecycle failures."""

from __future__ import annotations

from typing import Any, Optional


class ResourceContainmentFatal(RuntimeError):
    """A candidate execution escaped, or could not prove, process closure."""

    def __init__(
        self,
        reason_code: str,
        message: str,
        *,
        diagnostics: Optional[dict[str, Any]] = None,
    ) -> None:
        self.message = str(message)
        super().__init__(self.message)
        self.reason_code = str(reason_code)
        self.diagnostics = dict(diagnostics or {})

    def __reduce__(self):
        """Preserve the typed fatal contract across Ray/cloudpickle boundaries."""

        return (
            type(self),
            (self.reason_code, self.message),
            {"diagnostics": dict(self.diagnostics)},
        )
