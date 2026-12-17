# Modified from the version distributed with ThetaEvolve for Discovery Frontier.
"""Public gym interfaces, including selectors usable without the training stack."""

from importlib import import_module

__all__ = ["SingleTaskEvolvingGym", "TTState", "TTStateSampler", "TTSamplerConfig"]

_MODULES = {
    "SingleTaskEvolvingGym": ".single_task_gym",
    "TTState": ".tt_state",
    "TTStateSampler": ".tt_sampler",
    "TTSamplerConfig": ".tt_sampler",
}


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(_MODULES[name], __name__), name)
