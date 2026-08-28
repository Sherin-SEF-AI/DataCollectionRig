"""``blucap`` -- thin CLI client of the engine's control socket.

The CLI holds no recording state and never touches capture hardware. It opens
the control socket, issues one JSON-RPC call, renders the result and exits.
Killing it, losing the SSH session it runs in, or running ten copies at once
cannot affect a recording.

Everything prints a human table by default and structured JSON with ``--json``,
and every command returns a meaningful exit code so it composes into shift
scripts.
"""

from __future__ import annotations

__all__ = ["__doc__"]
