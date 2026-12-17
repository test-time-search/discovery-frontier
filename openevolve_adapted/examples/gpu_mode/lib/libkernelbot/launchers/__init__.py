from .launcher import Launcher

__all__ = ["Launcher", "GitHubLauncher", "ModalLauncher"]


def __getattr__(name):
    if name == "GitHubLauncher":
        from .github import GitHubLauncher

        return GitHubLauncher
    if name == "ModalLauncher":
        from .modal import ModalLauncher

        return ModalLauncher
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
