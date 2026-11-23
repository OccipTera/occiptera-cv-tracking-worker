"""Pytest path setup for the tracking worker tests.

The SAM 2 scripts import their siblings directly (``from common import ...``), because they run as
scripts; put the package folder on ``sys.path`` the same way.

The ``fake_container`` fixture (in-memory fake repositories, no Azurite) is shared with the API suite until the
fakes move into ``cvf_core.testing`` (plan 22 phase 1d).
"""

import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[3]
for path in (BACKEND_ROOT, BACKEND_ROOT / "services" / "tracking_worker", BACKEND_ROOT / "services" / "tracking_worker" / "tracking_worker"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from foundry_api.tests.conftest import fake_container  # noqa: F401
