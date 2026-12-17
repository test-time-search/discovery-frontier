"""Run-lock regression tests; not executed during local static-only review."""

import fcntl
import os

import pytest

from slime.utils.tt_checkpoint import exclusive_run


@pytest.mark.parametrize("unwind", [False, True])
def test_executor_exit_does_not_unlock_inherited_runtime_descriptor(tmp_path, unwind):
    run = tmp_path / "run"
    inherited = None
    try:
        try:
            with exclusive_run(run) as descriptor:
                # dup shares the open file description, just like the fd
                # inherited by the runtime shell through subprocess.pass_fds.
                inherited = os.dup(descriptor)
                if unwind:
                    raise RuntimeError("executor unwound before runtime exit")
        except RuntimeError:
            if not unwind:
                raise

        with (tmp_path / ".tt_run_locks/run.lock").open("a+") as contender:
            with pytest.raises(BlockingIOError):
                fcntl.flock(contender.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.close(inherited)
            inherited = None
            fcntl.flock(contender.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        if inherited is not None:
            os.close(inherited)
