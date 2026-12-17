"""Independent upstream comparison is opt-in; shipped fixtures are always tested."""
import os
from pathlib import Path

import pytest

from tools.upstream_checkout import upstream_root


def reference_root() -> Path:
    if not os.environ.get("TT_DISCOVER_REFERENCE"):
        pytest.skip("Set TT_DISCOVER_REFERENCE to run the independent upstream comparison")
    return upstream_root()
