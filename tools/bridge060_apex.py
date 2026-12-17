"""Apex build settings and installation checks for Bridge 0.6."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys


if __package__ in (None, ""):
    # Support both direct execution and the TMS installer's file-based import.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from slime.utils.bridge060_native import (
    APEX_COMMIT,
    APEX_REPOSITORY,
    APEX_REQUIREMENT,
    inspect_apex_installation as inspect_installation,
)


def build_environment() -> dict[str, str]:
    return {"APEX_CPP_EXT": "1", "APEX_CUDA_EXT": "1", "TORCH_CUDA_ARCH_LIST": "9.0",
            "MAX_JOBS": "8", "NVCC_APPEND_FLAGS": "--threads 2"}


def require_apex_only_change(before: list[str], after: list[str], *, allow_missing: bool = False) -> None:
    def without_apex(lines):
        rest = [line for line in lines if not re.match(r"apex(?:\s|[=@<>!~;\[])", line, re.I)]
        if len(lines) - len(rest) > 1:
            raise ValueError("expected at most one Apex requirement")
        return rest

    # Apex may be absent in the original environment, unlike TMS.
    if without_apex(before) != without_apex(after):
        raise ValueError("refusing Apex update: non-Apex packages differ from the saved environment")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inspect",))
    parser.parse_args()
    print(json.dumps(inspect_installation(), sort_keys=True))


if __name__ == "__main__":
    main()
