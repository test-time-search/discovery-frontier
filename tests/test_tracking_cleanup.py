import errno
from types import SimpleNamespace

import pytest

from slime.ray import actor_group
from slime.utils import logging_utils
from slime.utils.misc import SingletonMeta


def _make_args(**overrides):
    data = {
        "use_wandb": True,
        "use_tensorboard": False,
    }
    data.update(overrides)
    return SimpleNamespace(**data)


class _FakeWandb:
    def __init__(self, run=object(), finish_exc=None):
        self.run = run
        self.finish_exc = finish_exc
        self.finish_calls = 0

    def finish(self):
        self.finish_calls += 1
        if self.finish_exc is not None:
            raise self.finish_exc
        self.run = None


def test_finish_tracking_is_noop_when_tracking_disabled(monkeypatch):
    fake_wandb = _FakeWandb(run=None)
    monkeypatch.setattr(logging_utils, "wandb", fake_wandb)
    monkeypatch.setattr(logging_utils, "_TRACKING_INITIALIZED", False)
    monkeypatch.setattr(logging_utils, "_TRACKING_FINISHED", False)

    logging_utils.finish_tracking(_make_args(use_wandb=False, use_tensorboard=False))

    assert fake_wandb.finish_calls == 0


def test_finish_tracking_is_idempotent(monkeypatch):
    fake_wandb = _FakeWandb()
    monkeypatch.setattr(logging_utils, "wandb", fake_wandb)
    monkeypatch.setattr(logging_utils, "_TRACKING_INITIALIZED", True)
    monkeypatch.setattr(logging_utils, "_TRACKING_FINISHED", False)

    args = _make_args()
    logging_utils.finish_tracking(args)
    logging_utils.finish_tracking(args)

    assert fake_wandb.finish_calls == 1


def test_finish_tracking_ignores_benign_wandb_cleanup_errors(monkeypatch):
    fake_wandb = _FakeWandb(finish_exc=BrokenPipeError("broken pipe"))
    monkeypatch.setattr(logging_utils, "wandb", fake_wandb)
    monkeypatch.setattr(logging_utils, "_TRACKING_INITIALIZED", True)
    monkeypatch.setattr(logging_utils, "_TRACKING_FINISHED", False)

    logging_utils.finish_tracking(_make_args())

    assert fake_wandb.finish_calls == 1
    assert logging_utils._TRACKING_FINISHED is True


def test_finish_tracking_ignores_bad_file_descriptor_oserror(monkeypatch):
    fake_wandb = _FakeWandb(finish_exc=OSError(errno.EBADF, "bad file descriptor"))
    monkeypatch.setattr(logging_utils, "wandb", fake_wandb)
    monkeypatch.setattr(logging_utils, "_TRACKING_INITIALIZED", True)
    monkeypatch.setattr(logging_utils, "_TRACKING_FINISHED", False)

    logging_utils.finish_tracking(_make_args())

    assert fake_wandb.finish_calls == 1
    assert logging_utils._TRACKING_FINISHED is True


def test_finish_tracking_raises_on_unknown_cleanup_error(monkeypatch):
    fake_wandb = _FakeWandb(finish_exc=ValueError("bad cleanup"))
    monkeypatch.setattr(logging_utils, "wandb", fake_wandb)
    monkeypatch.setattr(logging_utils, "_TRACKING_INITIALIZED", True)
    monkeypatch.setattr(logging_utils, "_TRACKING_FINISHED", False)

    with pytest.raises(RuntimeError, match="tracking cleanup failed"):
        logging_utils.finish_tracking(_make_args())

    assert logging_utils._TRACKING_INITIALIZED is True
    assert logging_utils._TRACKING_FINISHED is False


def test_finish_tracking_closes_tensorboard_writer(monkeypatch):
    class _Writer:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    writer = _Writer()
    tb = object.__new__(logging_utils._TensorboardAdapter)
    tb._writer = writer
    monkeypatch.setattr(SingletonMeta, "_instances", {logging_utils._TensorboardAdapter: tb})
    fake_wandb = _FakeWandb(run=None)
    monkeypatch.setattr(logging_utils, "wandb", fake_wandb)
    monkeypatch.setattr(logging_utils, "_TRACKING_INITIALIZED", True)
    monkeypatch.setattr(logging_utils, "_TRACKING_FINISHED", False)

    logging_utils.finish_tracking(_make_args(use_wandb=False, use_tensorboard=True))

    assert writer.closed is True
    assert SingletonMeta._instances == {}


class _FakeActor:
    def __init__(self, ref):
        self.ref = ref
        self.calls = 0
        self.close_tracking = self

    def remote(self):
        self.calls += 1
        return self.ref


def test_close_tracking_continues_after_dead_actor(monkeypatch):
    class _FakeRayActorError(RuntimeError):
        pass

    group = object.__new__(actor_group.RayTrainGroup)
    ok_actor = _FakeActor("ok")
    group._actor_handlers = [_FakeActor("dead"), ok_actor]

    monkeypatch.setattr(actor_group.ray.exceptions, "RayActorError", _FakeRayActorError)

    def _fake_ray_get(ref):
        if ref == "dead":
            raise _FakeRayActorError("actor died")
        return None

    monkeypatch.setattr(actor_group.ray, "get", _fake_ray_get)

    group.close_tracking()

    assert ok_actor.calls == 1


def test_close_tracking_raises_after_collecting_non_dead_actor_errors(monkeypatch):
    class _FakeRayActorError(RuntimeError):
        pass

    group = object.__new__(actor_group.RayTrainGroup)
    failing_actor = _FakeActor("bad")
    ok_actor = _FakeActor("ok")
    group._actor_handlers = [failing_actor, ok_actor]

    monkeypatch.setattr(actor_group.ray.exceptions, "RayActorError", _FakeRayActorError)

    def _fake_ray_get(ref):
        if ref == "bad":
            raise ValueError("cleanup failed")
        return None

    monkeypatch.setattr(actor_group.ray, "get", _fake_ray_get)

    with pytest.raises(RuntimeError, match="actor tracking cleanup failed"):
        group.close_tracking()

    assert ok_actor.calls == 1


@pytest.fixture(autouse=True)
def _reset_singletons_and_tracking_state(monkeypatch):
    monkeypatch.setattr(SingletonMeta, "_instances", {})
    yield
    logging_utils._TRACKING_INITIALIZED = False
    logging_utils._TRACKING_FINISHED = False
