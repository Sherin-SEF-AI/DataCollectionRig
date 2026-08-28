"""Pytest bootstrap: make ``src/`` importable without installing the package.

The venv on the target rig deliberately does not have ``blucap`` installed:
on-target debugging runs against the checked-out tree, and an editable install
would shadow the deb-packaged engine under ``/usr/lib``. Tests therefore import
straight from ``src/``.

Kept import-only and idempotent so that any agent or developer adding fixtures
here later can do so without disturbing this path setup.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
