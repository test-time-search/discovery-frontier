"""Build standalone entrypoint wrappers with importable candidate modules."""

from textwrap import indent


def wrap_candidate_module(module_source: str, invocation: str) -> str:
    """Load candidate code as ``program``, then run the task-owned invocation.

    A real module file also lets multiprocessing's spawn mode import candidate
    helpers. Keep it separate from the wrapper (which may itself be program.py).
    The invocation receives ``_tt_program`` and runs only in the main process.
    All runtime dependencies of this generated loader are in the standard library.
    """
    return f'''import importlib.util as _tt_importlib_util
import os as _tt_os
import sys as _tt_sys
import tempfile as _tt_tempfile

if __name__ == "__main__":
    with _tt_tempfile.TemporaryDirectory(prefix="_tt_candidate_", dir=".") as _tt_module_dir:
        _tt_module_dir = _tt_os.path.abspath(_tt_module_dir)
        _tt_module_path = _tt_os.path.join(_tt_module_dir, "program.py")
        with open(_tt_module_path, "w", encoding="utf-8") as _tt_module_file:
            _tt_module_file.write({module_source!r})

        _tt_program_had_old = "program" in _tt_sys.modules
        _tt_program_old = _tt_sys.modules.get("program")
        _tt_original_path = _tt_sys.path[:]
        try:
            _tt_sys.path.insert(0, _tt_module_dir)
            _tt_spec = _tt_importlib_util.spec_from_file_location("program", _tt_module_path)
            _tt_program = _tt_importlib_util.module_from_spec(_tt_spec)
            _tt_sys.modules["program"] = _tt_program
            _tt_spec.loader.exec_module(_tt_program)
{indent(invocation.strip(), "            ")}
        finally:
            _tt_sys.path[:] = _tt_original_path
            if _tt_program_had_old:
                _tt_sys.modules["program"] = _tt_program_old
            else:
                _tt_sys.modules.pop("program", None)
'''
