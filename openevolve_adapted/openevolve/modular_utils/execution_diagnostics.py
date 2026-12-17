"""Bounded, durable diagnostics for the first trusted execution failure."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping


_TEXT_LIMIT = 8192
_RECORD_LIMIT = 512 * 1024
_CONTROL_LIMIT = 128 * 1024


def _bounded(value: Any, depth: int = 0) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value[:_TEXT_LIMIT]
    if depth >= 8:
        return "<nested diagnostic omitted>"
    if isinstance(value, Mapping):
        return {str(key)[:256]: _bounded(item, depth + 1)
                for key, item in list(value.items())[:128]}
    if isinstance(value, (tuple, list)):
        return [_bounded(item, depth + 1) for item in value[:128]]
    return str(value)[:_TEXT_LIMIT]


def execution_failure_diagnostics(result: Any, *, trusted_programs=None) -> dict[str, Any]:
    """Snapshot in-memory evidence without delaying propagation of a fatal.

    The diagnostic writer reads retained control files after cancellation.
    Even a bounded read can stall on storage, so no filesystem access belongs
    on this synchronous failure path.
    """
    diagnostics = _bounded(getattr(result, "resource_telemetry", None) or {})
    diagnostics.update({name: _bounded(getattr(result, name, None)) for name in (
        "success", "exit_code", "timeout_occurred", "runtime_seconds", "stdout", "stderr",
    )})
    for name in ("stdout", "stderr"):
        value = str(getattr(result, name, "") or "")
        if len(value) > _TEXT_LIMIT:
            marker = "\n... output truncated ...\n"
            half = (_TEXT_LIMIT - len(marker)) // 2
            diagnostics[name] = value[:half] + marker + value[-half:]
    if trusted_programs:
        diagnostics["trusted_programs"] = {
            name: str(source)[:65536] for name, source in trusted_programs.items()
            if name in {"prepare", "score"}
        }
    return diagnostics


def _control_records(control_dir) -> dict[str, Any]:
    records = {}
    for name in ("request.json", "started.json", "result.json", "launcher.log"):
        try:
            with (Path(control_dir) / name).open("rb") as stream:
                raw = stream.read(_CONTROL_LIMIT + 1)
            if len(raw) > _CONTROL_LIMIT:
                records[name] = {"truncated": True, "text": raw[:_TEXT_LIMIT].decode("utf-8", "replace")}
            elif name.endswith(".json"):
                records[name] = _bounded(json.loads(raw))
            else:
                records[name] = raw[:_TEXT_LIMIT].decode("utf-8", "replace")
        except (OSError, ValueError, RecursionError) as exc:
            records[name] = {"read_error": str(exc)[:1024]}
    return records


def _failure_record(exc: BaseException, context: Any, *, read_local_files: bool | None = None) -> dict[str, Any]:
    diagnostics = getattr(exc, "diagnostics", {})
    if read_local_files is None:
        # A pool worker owns these /tmp paths. The manager keeps its shared
        # archive reference; it must never inspect same-named local paths.
        read_local_files = not isinstance(diagnostics, Mapping) or "remote_diagnostics_rank" not in diagnostics
    record = {
        "schema_version": 1,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "exception_type": type(exc).__name__,
        "reason_code": str(getattr(exc, "reason_code", type(exc).__name__))[:256],
        "message": str(exc)[:_TEXT_LIMIT],
        "diagnostics": _bounded(diagnostics),
        "context": _bounded(context or {}),
    }
    if isinstance(diagnostics, Mapping) and isinstance(diagnostics.get("trusted_programs"), Mapping):
        record["diagnostics"]["trusted_programs"] = {
            name: str(source)[:65536] for name, source in diagnostics["trusted_programs"].items()
            if name in {"prepare", "score"}
        }
    if read_local_files and isinstance(diagnostics, Mapping) and diagnostics.get("control_dir") and "control_records" not in diagnostics:
        record["diagnostics"]["control_records"] = _control_records(diagnostics["control_dir"])
    if read_local_files and isinstance(diagnostics, Mapping) and diagnostics.get("preparation_progress_path") and "preparation_progress" not in diagnostics:
        try:
            with Path(diagnostics["preparation_progress_path"]).open("rb") as stream:
                payload = stream.read(16385)
            progress = json.loads(payload) if len(payload) <= 16384 else {"error": "oversized progress record"}
            record["diagnostics"]["preparation_progress"] = _bounded(progress)
        except (OSError, ValueError, RecursionError) as exc:
            record["diagnostics"]["preparation_progress"] = {"read_error": str(exc)[:1024]}
    return record


def persist_first_failure(exc: BaseException, directory, *, context=None,
                          read_local_files: bool | None = None) -> Path | None:
    """Atomically publish the first record; storage failure never replaces it.

    Callers supply a directory scoped to this evaluator/run. An exclusive hard
    link publishes a fully written file and prevents racing sibling failures
    from overwriting the original. The temporary inode is on the same filesystem.
    A source CPU worker explicitly enables local reads; managers retain the
    remote archive reference without opening paths on another node.
    """
    temporary = None
    try:
        if directory is None:
            directory = (getattr(exc, "diagnostics", {}) or {}).get("control_dir")
        if directory is None:
            directory = tempfile.mkdtemp(prefix="openevolve-execution-failure-")
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        path = destination / "first_failure.json"
        record = _failure_record(exc, context, read_local_files=read_local_files)
        payload = json.dumps(record, ensure_ascii=True, allow_nan=False).encode("utf-8")
        if len(payload) > _RECORD_LIMIT:
            # Preserve the failure identity and phase even for unusually large
            # telemetry. A missing archive must not suppress cancellation.
            original = record["diagnostics"]
            record["diagnostics"] = {name: original[name] for name in (
                "failed_phase", "resource_status", "terminal_status", "exit_code",
                "timeout_occurred", "runtime_seconds", "step_id", "request_token",
                "control_dir", "stdout", "stderr", "phases",
                "remote_diagnostics_rank", "remote_diagnostics_path", "diagnostics_origin_node",
                "remote_diagnostics_status",
            ) if name in original}
            record["diagnostics_truncated"] = True
            payload = json.dumps(record, ensure_ascii=True, allow_nan=False).encode("utf-8")
            if len(payload) > _RECORD_LIMIT:
                record["diagnostics"] = {
                    key: (value if value is None or isinstance(value, (bool, int, float))
                          else str(value)[:1024])
                    for key, value in record["diagnostics"].items() if key != "phases"
                }
                record["context"] = {"truncated": True}
                payload = json.dumps(record, ensure_ascii=True, allow_nan=False).encode("utf-8")
        fd, temporary = tempfile.mkstemp(prefix=".first_failure-", dir=destination)
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            pass
        diagnostics = getattr(exc, "diagnostics", None)
        if isinstance(diagnostics, dict):
            diagnostics["failure_record_path"] = str(path)
        return path
    except Exception as failure:
        diagnostics = getattr(exc, "diagnostics", None)
        if isinstance(diagnostics, dict):
            diagnostics["failure_record_error"] = str(failure)[:1024]
        return None
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except OSError:
                pass
