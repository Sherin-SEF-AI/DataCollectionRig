"""Presentation widgets for BluCap Studio.

Every widget here draws with :class:`~PyQt6.QtGui.QPainter` or plain Qt views
and takes already-computed values. The maths lives in
:mod:`blucap.studio.data`, so a plot cannot disagree with the numbers the CLI
prints -- they come from the same function.
"""

from __future__ import annotations

__all__: list[str] = []
