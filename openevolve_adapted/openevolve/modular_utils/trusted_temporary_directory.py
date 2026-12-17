"""Preserve trusted failure evidence without delaying exception propagation."""
from __future__ import annotations

import tempfile


class TrustedTemporaryDirectory(tempfile.TemporaryDirectory):
    """Clean successful work normally; retain failed work without filesystem I/O.

    Detaching the finalizer is essential: merely skipping ``cleanup`` in an
    exception handler would still remove the directory during GC or interpreter
    shutdown, potentially blocking the fail-stop path again.
    """

    def preserve_for_failure(self, failure):
        self._finalizer.detach()
        try:
            diagnostics = getattr(failure, "diagnostics", None)
            if not isinstance(diagnostics, dict):
                diagnostics = failure.diagnostics = {}
            directories = diagnostics.setdefault("retained_trusted_directories", [])
            if self.name not in directories:
                directories.append(self.name)
        except Exception:
            # Evidence annotation must never replace the originating exception.
            pass

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_value is not None:
            self.preserve_for_failure(exc_value)
            return False
        try:
            return super().__exit__(exc_type, exc_value, traceback)
        except BaseException as exc:
            self.preserve_for_failure(exc)
            raise
