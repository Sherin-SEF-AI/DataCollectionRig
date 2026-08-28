"""Post-recording reports and diagnostics.

* :mod:`blucap.reports.verify` -- ``sync_report.json``: the annotation team's
  answer to "is this session usable?"
* :mod:`blucap.reports.doctor` -- pre-shift diagnostics: is this rig fit to
  record right now?

Both are pure readers. Neither touches capture hardware except where ``doctor
--full`` explicitly runs a live test capture, and neither ever mutates a
recorded session.
"""

from __future__ import annotations

__all__ = ["__doc__"]
