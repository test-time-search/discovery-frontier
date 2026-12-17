"""Exercise frozen-model and training startup with CPU-only Ray doubles."""
from types import SimpleNamespace

import pytest

from slime.utils import training_acceptance, tt_checkpoint
from test_gpu_phased_rollout_orchestration import _import_train_module, _RemoteMethod
from test_tt_training_boundary import _exec_function_from_source, ROOT


def _nonphased_driver(monkeypatch, events, *, horizon=1, inference_only=True, fail_readiness=False):
    module, args = _import_train_module(
        monkeypatch, events=events, phased=False, inference_only=inference_only, num_rollout=horizon,
    )
    args.debug_train_only = False
    args.custom_model_provider_path = "qwen38"
    args.evolving_gym = True
    args.train_env_vars = {"TT_TRAINING_ACCEPTANCE": "1"} if inference_only else {}
    manager, _ = module.create_rollout_manager(args, None)

    # Run the real placement code so an accidental initial offload is visible.
    placement = _exec_function_from_source(
        ROOT / "slime/ray/placement_group.py", "create_rollout_manager", {
            "ray": module.ray,
            "QWEN38_27B_PROVIDER_PATH": "qwen38",
            "RolloutManager": SimpleNamespace(
                options=lambda **kwargs: _RemoteMethod(lambda *_: manager),
            ),
        },
    )
    monkeypatch.setattr(module, "create_rollout_manager", placement)
    ready = object()
    manager.get_rollout_engines_and_lock = _RemoteMethod(lambda: ready)
    ray_get = module.ray.get

    def wait_for_ready(ref, **kwargs):
        if ref is ready:
            # Model loading must finish before the separate checksum deadline.
            assert kwargs.get("timeout") is None
            if fail_readiness:
                raise RuntimeError("rollout initialization failed")
            events.append(("rollout_ready",))
        return ray_get(ref, **kwargs)

    monkeypatch.setattr(module.ray, "get", wait_for_ready)
    create = module.create_training_models

    def create_models(*arguments):
        actor, critic = create(*arguments)
        events.append(("create_models",))
        if inference_only:
            actor.update_weights = lambda: None  # Native actor is a no-op in inference mode.
        return actor, critic

    monkeypatch.setattr(module, "create_training_models", create_models)

    def receiver_proof(args, response, *, stage, elapsed):
        assert response == "checksum"
        events.append(("receiver_proof", stage))

    monkeypatch.setattr(training_acceptance, "receiver_checksum_proof", receiver_proof)
    return module, args, manager


@pytest.mark.parametrize("horizon", [1, 3])
def test_native_weights_stay_resident_and_no_train_or_save(monkeypatch, horizon):
    events = []
    module, args, _ = _nonphased_driver(monkeypatch, events, horizon=horizon)
    module.train(args)
    assert events == [
        ("init_tracking",), ("rollout_ready",), ("create_models",),
        ("check_weights", "checksum"), ("receiver_proof", "initial_sync"),
        *(("generate", i) for i in range(horizon)),
        ("actor_close",), ("dispose",), ("finish_tracking",),
    ]
    assert args.offload_rollout is True


def test_readiness_failure_never_generates_and_still_disposes(monkeypatch):
    events = []
    module, args, _ = _nonphased_driver(monkeypatch, events, fail_readiness=True)
    with pytest.raises(RuntimeError, match="rollout initialization failed"):
        module.train(args)
    assert events == [("init_tracking",), ("dispose",), ("finish_tracking",)]


def test_training_offloads_before_initial_sync_and_pauses_after_checkpoint(monkeypatch):
    events = []
    module, args, manager = _nonphased_driver(monkeypatch, events, horizon=50, inference_only=False)
    args.save_interval = args.tt_checkpoint_stop_after = 1
    args.tt_checkpoint_enabled = True
    monkeypatch.setattr(module, "should_run_periodic_action", lambda _, interval, *_args: interval is not None)
    manager.save = _RemoteMethod(lambda rid: events.append(("save", rid)) or {"rollout": rid})
    monkeypatch.setattr(tt_checkpoint, "publish_checkpoint",
                        lambda a, rid, paths: events.append(("commit", rid, paths)) or "manifest")
    monkeypatch.setattr(module, "_record_tt_checkpoint_pause",
                        lambda a, rid, path: events.append(("pause", rid, path)))
    module.train(args)
    assert events == [
        ("init_tracking",), ("manager_offload",), ("create_models",),
        ("onload_weights",), ("update_weights",), ("onload_kv",),
        ("generate", 0), ("manager_offload",), ("train", 0, "batch"),
        ("save_model",), ("save", 0), ("commit", 0, {"rollout": 0}), ("actor_offload",),
        ("pause", 0, "manifest"), ("actor_close",), ("dispose",), ("finish_tracking",),
    ]


@pytest.mark.parametrize("horizon", [1, 2, 3])
def test_phased_tts_restores_native_weights_between_verified_rounds(monkeypatch, horizon):
    events = []
    module, args = _import_train_module(
        monkeypatch, events=events, phased=True, inference_only=True, num_rollout=horizon,
    )
    module.train(args)
    names = [event[0] for event in events]
    assert not set(names) & {"phased_initial_offload", "update_weights", "train", "save_model", "actor_offload"}
    assert names.count("onload_weights") == names.count("onload_kv") == horizon - 1
    flow = [event for event in events if event[0] in {
        "generate", "release_native", "evaluate", "onload_weights", "onload_kv",
    }]
    expected = []
    for index in range(horizon):
        expected.extend([("generate", index), ("release_native", index), ("evaluate", index)])
        if index + 1 < horizon:
            expected.extend([("onload_weights",), ("onload_kv",)])
    assert flow == expected
    assert names.index("dispose") < names.index("actor_close_submit")


@pytest.mark.parametrize("component", ["weights", "kv"])
def test_phased_tts_resume_failure_stops_before_next_generation(monkeypatch, component):
    events = []
    module, args = _import_train_module(
        monkeypatch, events=events, phased=True, inference_only=True, num_rollout=2,
        **{f"initial_{component}_error": TimeoutError("native resume failed")},
    )
    monkeypatch.setattr(module, "_fail_stop_gpu_phased_rollout_manager",
                        lambda *_args: events.append(("native_fail_stop",)))
    with pytest.raises(TimeoutError, match="native resume failed"):
        module.train(args)
    assert [event for event in events if event[0] == "generate"] == [("generate", 0)]
    assert ("native_fail_stop",) in events
    assert not any(event[0] in {"train", "update_weights", "save_model"} for event in events)


@pytest.mark.parametrize("phased", [False, True])
@pytest.mark.parametrize("stop", [None, 25])
def test_search_only_save_cadence_and_resume_boundary(monkeypatch, phased, stop):
    events = []
    if phased:
        module, args = _import_train_module(
            monkeypatch, events=events, phased=True, inference_only=True, num_rollout=50,
        )
        manager, _ = module.create_rollout_manager(args, None)
        # An explicit rollout count has no epoch boundary for periodic saves.
        monkeypatch.setattr(module, "create_rollout_manager", lambda *a, **kw: (manager, None))
    else:
        module, args, manager = _nonphased_driver(monkeypatch, events, horizon=50)
    args.start_rollout_id = 20
    args.save_interval = 5
    args.tt_checkpoint_enabled = True
    args.tt_checkpoint_stop_after = stop
    args.evolving_gym = True
    periodic = _exec_function_from_source(ROOT / "slime/utils/misc.py", "should_run_periodic_action", {})
    monkeypatch.setattr(module, "should_run_periodic_action", periodic)
    manager.save = _RemoteMethod(lambda rid: events.append(("search_save", rid)) or {"rollout": rid})
    monkeypatch.setattr(tt_checkpoint, "publish_checkpoint",
                        lambda a, rid, paths: events.append(("commit", rid, paths)) or f"r{rid}")
    monkeypatch.setattr(module, "_record_tt_checkpoint_pause",
                        lambda a, rid, path: events.append(("pause", rid, path)))
    module.train(args)
    end = stop or 50
    assert [e[1] for e in events if e[0] == "generate"] == list(range(20, end))
    assert [e[1] for e in events if e[0] == "commit"] == list(range(24, end, 5))
    assert not any(e[0] in {"train", "save_model", "update_weights"} for e in events)
    assert ("pause", 24, "r24") in events if stop else not any(e[0] == "pause" for e in events)
    assert sum(e[0] == "onload_weights" for e in events) == (end - 21 if phased else 0)


def test_search_only_pause_requires_a_committed_snapshot(monkeypatch):
    events = []
    module, args, manager = _nonphased_driver(monkeypatch, events, horizon=50)
    args.tt_checkpoint_enabled = True
    args.save_interval = args.tt_checkpoint_stop_after = 1
    monkeypatch.setattr(module, "should_run_periodic_action", lambda *_args: True)
    monkeypatch.setattr(tt_checkpoint, "publish_checkpoint", lambda *_args: pytest.fail("unexpected publish"))
    monkeypatch.setattr(module, "_record_tt_checkpoint_pause", lambda *_args: pytest.fail("unexpected pause"))
    manager.save = _RemoteMethod(lambda rid: {
        "checkpoint_status": "unavailable", "rollout_id": rid, "reason": "incomplete evidence",
    })
    with pytest.raises(RuntimeError, match="without a committed checkpoint"):
        module.train(args)
    assert not any(event[0] in {"save_model", "train"} for event in events)
    assert events[-3:] == [("actor_close",), ("dispose",), ("finish_tracking",)]
