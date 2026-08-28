"""Synchronous JSON-RPC client for the engine control socket.

Deliberately synchronous and dependency-free: a CLI that makes one request and
exits has no use for an event loop, and a plain blocking socket makes failure
modes obvious. ``blucap logs --follow`` and ``status --watch`` stream from the
event socket with the same simple approach.
"""

from __future__ import annotations

import json
import socket
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Final

__all__ = ["EngineClient", "EngineError", "EngineUnavailable", "DEFAULT_TIMEOUT_S"]

DEFAULT_TIMEOUT_S: Final[float] = 30.0
_RECV_CHUNK: Final[int] = 65536


class EngineError(Exception):
    """The engine returned a JSON-RPC error.

    Attributes:
        code: JSON-RPC error code.
        data: Optional structured payload from the engine.
    """

    def __init__(self, message: str, *, code: int = 0, data: Any = None) -> None:
        """Create the error."""
        super().__init__(message)
        self.code = code
        self.data = data


class EngineUnavailable(EngineError):
    """The control socket could not be reached.

    The message includes the concrete next step, because "connection refused"
    on its own does not tell an operator whether the service is stopped, the
    socket path is wrong, or they are not in the ``blucap`` group.
    """


class EngineClient:
    """One connection to the engine's control socket."""

    def __init__(self, socket_path: Path, *, timeout: float = DEFAULT_TIMEOUT_S) -> None:
        """Create a client.

        Args:
            socket_path: Path to ``control.sock``.
            timeout: Socket timeout in seconds.
        """
        self._path = socket_path
        self._timeout = timeout
        self._socket: socket.socket | None = None
        self._buffer = b""
        self._next_id = 0

    def __enter__(self) -> EngineClient:
        self.connect()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def connect(self) -> None:
        """Open the connection.

        Raises:
            EngineUnavailable: If the socket cannot be reached, with guidance.
        """
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(self._timeout)
            sock.connect(str(self._path))
        except FileNotFoundError as exc:
            raise EngineUnavailable(
                f"control socket {self._path} does not exist.\n"
                "  The engine is not running. Start it with:\n"
                "    sudo systemctl start blucap-engine\n"
                "  or run it directly for development:\n"
                "    blucap-engine --simulate"
            ) from exc
        except PermissionError as exc:
            raise EngineUnavailable(
                f"permission denied opening {self._path}.\n"
                "  The socket is mode 0660 owned by group 'blucap'. Add yourself to it:\n"
                "    sudo usermod -aG blucap $USER   (then log out and back in)"
            ) from exc
        except ConnectionRefusedError as exc:
            raise EngineUnavailable(
                f"connection refused on {self._path}.\n"
                "  A stale socket is present but nothing is listening; the engine likely crashed.\n"
                "  Check: systemctl status blucap-engine  and  journalctl -u blucap-engine -n 50"
            ) from exc
        except OSError as exc:
            raise EngineUnavailable(f"cannot connect to {self._path}: {exc}") from exc
        self._socket = sock

    def close(self) -> None:
        """Close the connection. Idempotent."""
        if self._socket is not None:
            try:
                self._socket.close()
            except OSError:
                pass
            self._socket = None

    def call(self, method: str, **params: Any) -> Any:
        """Issue one JSON-RPC request and return its result.

        Args:
            method: Method name.
            **params: Named parameters.

        Returns:
            The ``result`` field of the response.

        Raises:
            EngineUnavailable: If the connection dropped.
            EngineError: If the engine returned an error object.
        """
        if self._socket is None:
            self.connect()
        assert self._socket is not None

        self._next_id += 1
        request = {"jsonrpc": "2.0", "method": method, "params": params, "id": self._next_id}
        payload = (json.dumps(request) + "\n").encode("utf-8")
        try:
            self._socket.sendall(payload)
        except OSError as exc:
            raise EngineUnavailable(f"connection lost while sending {method!r}: {exc}") from exc

        line = self._read_line()
        try:
            response = json.loads(line)
        except json.JSONDecodeError as exc:
            raise EngineError(f"malformed response from engine: {exc}") from exc

        if "error" in response:
            error = response["error"]
            raise EngineError(
                error.get("message", "unknown engine error"),
                code=error.get("code", 0),
                data=error.get("data"),
            )
        return response.get("result")

    def _read_line(self) -> bytes:
        """Read one newline-terminated response.

        Raises:
            EngineUnavailable: If the connection closed or timed out.
        """
        assert self._socket is not None
        while b"\n" not in self._buffer:
            try:
                chunk = self._socket.recv(_RECV_CHUNK)
            except TimeoutError as exc:
                raise EngineUnavailable(
                    f"timed out after {self._timeout:.0f} s waiting for the engine to respond"
                ) from exc
            except OSError as exc:
                raise EngineUnavailable(f"connection lost: {exc}") from exc
            if not chunk:
                raise EngineUnavailable("engine closed the connection")
            self._buffer += chunk
        line, _, self._buffer = self._buffer.partition(b"\n")
        return line


def stream_events(socket_path: Path, *, timeout: float | None = None) -> Iterator[dict[str, Any]]:
    """Yield frames from the event socket until the connection closes.

    Connecting is the subscription. Each yielded frame is one of the engine's
    ``event``, ``status`` or ``thumbnail`` messages.

    Args:
        socket_path: Path to ``events.sock``.
        timeout: Socket timeout, or None to block indefinitely.

    Yields:
        Parsed frames.

    Raises:
        EngineUnavailable: If the socket cannot be reached.
    """
    try:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if timeout is not None:
            sock.settimeout(timeout)
        sock.connect(str(socket_path))
    except FileNotFoundError as exc:
        raise EngineUnavailable(
            f"event socket {socket_path} does not exist; the engine is not running"
        ) from exc
    except OSError as exc:
        raise EngineUnavailable(f"cannot connect to {socket_path}: {exc}") from exc

    buffer = b""
    try:
        while True:
            try:
                chunk = sock.recv(_RECV_CHUNK)
            except TimeoutError:
                continue
            except OSError:
                break
            if not chunk:
                break
            buffer += chunk
            while b"\n" in buffer:
                line, _, buffer = buffer.partition(b"\n")
                if not line.strip():
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue
    finally:
        try:
            sock.close()
        except OSError:
            pass
