import errno
import logging

import wandb

from . import wandb_utils
from .tensorboard_utils import _TensorboardAdapter, finish_tensorboard

_LOGGER_CONFIGURED = False
_TRACKING_INITIALIZED = False
_TRACKING_FINISHED = False
logger = logging.getLogger(__name__)


# ref: SGLang
def configure_logger(prefix: str = ""):
    global _LOGGER_CONFIGURED
    if _LOGGER_CONFIGURED:
        return

    _LOGGER_CONFIGURED = True

    logging.basicConfig(
        level=logging.INFO,
        format=f"[%(asctime)s{prefix}] %(filename)s:%(lineno)d - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )


def init_tracking(args, primary: bool = True, **kwargs):
    global _TRACKING_INITIALIZED, _TRACKING_FINISHED
    if primary:
        wandb_utils.init_wandb_primary(args, **kwargs)
    else:
        wandb_utils.init_wandb_secondary(args, **kwargs)
    _TRACKING_INITIALIZED = True
    _TRACKING_FINISHED = False


def _is_benign_tracking_cleanup_error(exc: Exception) -> bool:
    if isinstance(exc, OSError) and exc.errno in (errno.EPIPE, errno.EBADF):
        return True
    if isinstance(exc, ConnectionError):
        return True
    if isinstance(exc, RuntimeError) and "closed" in str(exc).lower():
        return True
    return False


def finish_tracking(args):
    global _TRACKING_FINISHED, _TRACKING_INITIALIZED
    if _TRACKING_FINISHED or not _TRACKING_INITIALIZED:
        return

    errors = []
    try:
        if getattr(args, "use_wandb", False) and getattr(wandb, "run", None) is not None:
            wandb.finish()
    except Exception as exc:
        if _is_benign_tracking_cleanup_error(exc):
            logger.warning("Ignoring benign wandb cleanup error: %s", exc)
        else:
            errors.append(exc)

    try:
        if getattr(args, "use_tensorboard", False):
            finish_tensorboard()
    except Exception as exc:
        errors.append(exc)

    if errors:
        raise RuntimeError(
            "tracking cleanup failed: "
            + "; ".join(f"{type(exc).__name__}: {exc}" for exc in errors)
        ) from errors[0]

    _TRACKING_INITIALIZED = False
    _TRACKING_FINISHED = True


# TODO further refactor, e.g. put TensorBoard init to the "init" part
def log(args, metrics, step_key: str):
    if args.use_wandb:
        wandb.log(metrics)

    if args.use_tensorboard:
        metrics_except_step = {k: v for k, v in metrics.items() if k != step_key}
        _TensorboardAdapter(args).log(data=metrics_except_step, step=metrics[step_key])
