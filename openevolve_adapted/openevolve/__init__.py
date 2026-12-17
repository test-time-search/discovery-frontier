# Modified from the version distributed with ThetaEvolve for Discovery Frontier.
"""
OpenEvolve: An open-source implementation of AlphaEvolve
"""

from ._version import __version__

__all__ = ["OpenEvolve", "__version__"]


def __getattr__(name):
    if name == "OpenEvolve":
        from .controller import OpenEvolve

        return OpenEvolve
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
