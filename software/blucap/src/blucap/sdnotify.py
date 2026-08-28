"""Minimal ``sd_notify`` implementation for systemd ``Type=notify`` services.

The protocol is a datagram of ``KEY=VALUE`` lines sent to the AF_UNIX socket
named by ``$NOTIFY_SOCKET``. A leading ``@`` means the abstract namespace, which
is encoded on the wire as a leading NUL byte.

Implementing it here in a few dozen lines avoids a hard dependency on
``python3-systemd`` (which is not installed on a stock JetPack image) and, more
importantly, keeps the watchdog path free of any library that could itself
block. Off systemd -- interactive runs, simulate mode, the test suite --
``$NOTIFY_SOCKET`` is unset and every call becomes a no-op, which is exactly the
stub simulate mode needs.
"""

from __future__ import annotations

import os
import socket
from types import TracebackType

__all__ = ["SdNotifier", "encode_socket_address"]


def encode_socket_address(address: str) -> str | bytes:
    """Translate ``$NOTIFY_SOCKET`` into an address ``socket.sendto`` accepts.

    systemd uses a leading ``@`` to mean the Linux abstract socket namespace,
    where the address is a NUL byte followed by the name. A leading ``/`` is a
    normal filesystem socket.

    Args:
        address: Raw value of ``$NOTIFY_SOCKET``.

    Returns:
        The path as-is for filesystem sockets, or NUL-prefixed bytes for
        abstract-namespace sockets.

    Raises:
        ValueError: If the address is neither absolute nor abstract.
    """
    if address.startswith("@"):
        return b"\0" + address[1:].encode("utf-8")
    if address.startswith("/"):
        return address
    raise ValueError(
        f"NOTIFY_SOCKET must be an absolute path or an abstract '@' name, got {address!r}"
    )


class SdNotifier:
    """Sends readiness, watchdog and status notifications to systemd.

    The notifier is safe to construct and call unconditionally. When the process
    is not running under a ``Type=notify`` unit, :attr:`enabled` is ``False`` and
    every send is a no-op that returns ``False``.

    Sends are best-effort and never raise: failing to ping the watchdog must
    surface as systemd restarting a genuinely hung engine, not as an exception
    inside the asyncio loop that would itself cause the hang.
    """

    def __init__(self, address: str | None = None, *, unset_env: bool = False) -> None:
        """Create a notifier.

        Args:
            address: Override for ``$NOTIFY_SOCKET``; read from the environment
                when None.
            unset_env: Remove ``NOTIFY_SOCKET`` from the environment after
                reading it, matching ``NotifyAccess=main`` hygiene so that
                child processes cannot impersonate the service.
        """
        raw = address if address is not None else os.environ.get("NOTIFY_SOCKET")
        if unset_env:
            os.environ.pop("NOTIFY_SOCKET", None)

        self._address: str | bytes | None = None
        self._socket: socket.socket | None = None
        self._error: str | None = None

        if not raw:
            self._error = "NOTIFY_SOCKET is not set (not running under a systemd Type=notify unit)"
            return

        try:
            self._address = encode_socket_address(raw)
        except ValueError as exc:
            self._error = str(exc)
            return

        try:
            self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM | socket.SOCK_CLOEXEC)
        except OSError as exc:
            self._error = f"cannot create notify socket: {exc}"
            self._address = None

    @property
    def enabled(self) -> bool:
        """True when notifications will actually be delivered to systemd."""
        return self._socket is not None and self._address is not None

    @property
    def error(self) -> str | None:
        """Why the notifier is disabled, or None when it is enabled."""
        return self._error

    @property
    def watchdog_interval_s(self) -> float | None:
        """Recommended ping period derived from ``$WATCHDOG_USEC``.

        systemd sets ``WATCHDOG_USEC`` to the unit's ``WatchdogSec``. The
        documented convention is to ping at half that interval; this returns
        that halved value so callers do not have to re-derive it.

        Returns:
            Seconds between pings, or None if systemd set no watchdog. Also
            returns None when ``$WATCHDOG_PID`` names a different process,
            since the watchdog then belongs to another part of the service.
        """
        raw = os.environ.get("WATCHDOG_USEC")
        if not raw:
            return None
        pid = os.environ.get("WATCHDOG_PID")
        if pid and pid.strip() != str(os.getpid()):
            return None
        try:
            usec = int(raw)
        except ValueError:
            return None
        if usec <= 0:
            return None
        return usec / 2_000_000.0

    def _send(self, message: str) -> bool:
        """Send one datagram. Returns True when it was delivered."""
        if self._socket is None or self._address is None:
            return False
        try:
            self._socket.sendto(message.encode("utf-8"), self._address)
        except OSError:
            return False
        return True

    def ready(self, status: str | None = None) -> bool:
        """Tell systemd initialisation is complete.

        Must be sent only after every pipeline is built, the control socket is
        listening and the engine can genuinely serve requests -- systemd holds
        dependent units until this arrives.

        Args:
            status: Optional one-line status shown by ``systemctl status``.

        Returns:
            True when the notification was delivered.
        """
        message = "READY=1"
        if status:
            message += f"\nSTATUS={_sanitize(status)}"
        message += f"\nMAINPID={os.getpid()}"
        return self._send(message)

    def watchdog(self) -> bool:
        """Send a watchdog keep-alive.

        Called from the asyncio loop, so a stalled loop stops the pings and
        systemd kills and restarts the engine.
        """
        return self._send("WATCHDOG=1")

    def status(self, text: str) -> bool:
        """Update the one-line status shown by ``systemctl status``."""
        return self._send(f"STATUS={_sanitize(text)}")

    def stopping(self, status: str | None = None) -> bool:
        """Announce that shutdown has begun, so systemd stops the watchdog."""
        message = "STOPPING=1"
        if status:
            message += f"\nSTATUS={_sanitize(status)}"
        return self._send(message)

    def reloading(self) -> bool:
        """Announce that a configuration reload has begun."""
        return self._send("RELOADING=1")

    def errno(self, code: int) -> bool:
        """Report a startup failure code to systemd."""
        return self._send(f"ERRNO={int(code)}")

    def close(self) -> None:
        """Release the notify socket. Idempotent."""
        if self._socket is not None:
            try:
                self._socket.close()
            except OSError:
                pass
            self._socket = None

    def __enter__(self) -> SdNotifier:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def _sanitize(text: str) -> str:
    """Flatten a status string to one line.

    A newline inside a value would be read by systemd as the start of a new
    ``KEY=VALUE`` pair, so embedded newlines are replaced rather than passed
    through.
    """
    return text.replace("\n", " ").replace("\r", " ").strip()
