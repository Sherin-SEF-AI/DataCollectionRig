"""JSON-RPC 2.0 control socket and the newline-delimited JSON event socket.

Two Unix sockets, both mode 0660 owned by group ``blucap``:

* ``/run/blucap/control.sock`` -- request/response JSON-RPC 2.0. One JSON
  object (or batch array) per line, one response line per request.
* ``/run/blucap/events.sock`` -- connect and receive every event as it happens,
  plus a status frame every 2 s. Connecting *is* the subscription; there is no
  handshake to get wrong.

The engine must survive client disconnects. Every write to a client is
best-effort and bounded: a client that stops reading has its queue overflow and
gets disconnected, rather than applying back-pressure that would reach the
recording path. **A recording never depends on a client process.**
"""

from __future__ import annotations

import asyncio
import contextlib
import grp
import json
import os
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Final

from blucap.events import Event

__all__ = [
    "JsonRpcError",
    "ControlServer",
    "EventServer",
    "PARSE_ERROR",
    "INVALID_REQUEST",
    "METHOD_NOT_FOUND",
    "INVALID_PARAMS",
    "INTERNAL_ERROR",
    "APPLICATION_ERROR",
]

PARSE_ERROR: Final[int] = -32700
INVALID_REQUEST: Final[int] = -32600
METHOD_NOT_FOUND: Final[int] = -32601
INVALID_PARAMS: Final[int] = -32602
INTERNAL_ERROR: Final[int] = -32603
#: Reserved range for engine-level failures such as "a session is already running".
APPLICATION_ERROR: Final[int] = -32000

#: Largest single request accepted, to bound memory from a malformed client.
_MAX_LINE_BYTES: Final[int] = 1 << 20

#: Events queued per event-socket client before it is considered too slow.
#: At roughly 180 frame observations a second the engine can outrun a stalled
#: GUI easily, and dropping that client is far better than blocking the loop.
_EVENT_QUEUE_LIMIT: Final[int] = 2048


class JsonRpcError(Exception):
    """An error to report to the caller as a JSON-RPC error object."""

    def __init__(self, message: str, *, code: int = APPLICATION_ERROR, data: Any = None) -> None:
        """Create the error.

        Args:
            message: Human-readable message returned to the client.
            code: JSON-RPC error code.
            data: Optional structured payload.
        """
        super().__init__(message)
        self.code = code
        self.data = data

    def to_dict(self) -> dict[str, Any]:
        """Render as a JSON-RPC error object."""
        error: dict[str, Any] = {"code": self.code, "message": str(self)}
        if self.data is not None:
            error["data"] = self.data
        return error


def _prepare_socket_path(path: Path, *, group: str | None, mode: int) -> None:
    """Remove a stale socket and prepare its parent directory.

    Args:
        path: The socket path.
        group: Group to own the socket, or None to leave ownership alone.
        mode: Permission bits, applied after binding.

    Raises:
        OSError: If the parent directory cannot be created.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        # A socket left behind by a killed engine would make bind() fail with
        # EADDRINUSE even though nothing is listening.
        with contextlib.suppress(OSError):
            path.unlink()


def _apply_socket_permissions(path: Path, *, group: str | None, mode: int) -> str | None:
    """Apply group ownership and permissions to a bound socket.

    Args:
        path: The bound socket.
        group: Group name that should own it.
        mode: Permission bits.

    Returns:
        A warning string when ownership could not be applied, else None. This is
        deliberately not fatal: on a developer machine there is no ``blucap``
        group, and the engine must still be usable.
    """
    warning: str | None = None
    if group is not None:
        try:
            gid = grp.getgrnam(group).gr_gid
            os.chown(path, -1, gid)
        except (KeyError, PermissionError, OSError) as exc:
            warning = f"could not set group {group!r} on {path}: {exc}"
    with contextlib.suppress(OSError):
        os.chmod(path, mode)
    return warning


class ControlServer:
    """JSON-RPC 2.0 server over a Unix stream socket."""

    def __init__(
        self,
        path: Path,
        handlers: dict[str, Callable[..., Awaitable[Any]]],
        *,
        group: str | None = "blucap",
        mode: int = 0o660,
    ) -> None:
        """Create the control server.

        Args:
            path: Socket path to bind.
            handlers: Method name to coroutine. Each is called with keyword
                arguments taken from the request ``params`` object.
            group: Group that should own the socket.
            mode: Socket permission bits.
        """
        self._path = path
        self._handlers = handlers
        self._group = group
        self._mode = mode
        self._server: asyncio.AbstractServer | None = None
        self._connections: set[asyncio.Task[None]] = set()
        self.warnings: list[str] = []

    @property
    def path(self) -> Path:
        """The bound socket path."""
        return self._path

    async def start(self) -> None:
        """Bind and begin serving.

        Raises:
            OSError: If the socket cannot be created or bound.
        """
        _prepare_socket_path(self._path, group=self._group, mode=self._mode)
        self._server = await asyncio.start_unix_server(self._handle_client, path=str(self._path))
        warning = _apply_socket_permissions(self._path, group=self._group, mode=self._mode)
        if warning:
            self.warnings.append(warning)

    async def stop(self) -> None:
        """Stop serving, close clients and unlink the socket."""
        if self._server is not None:
            self._server.close()
            with contextlib.suppress(Exception):
                await self._server.wait_closed()
            self._server = None
        for task in list(self._connections):
            task.cancel()
        if self._connections:
            await asyncio.gather(*self._connections, return_exceptions=True)
            self._connections.clear()
        with contextlib.suppress(OSError):
            self._path.unlink()

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """Serve one client connection until it disconnects."""
        task = asyncio.current_task()
        if task is not None:
            self._connections.add(task)
        try:
            while True:
                try:
                    line = await reader.readline()
                except (ConnectionResetError, asyncio.IncompleteReadError):
                    break
                if not line:
                    break
                if len(line) > _MAX_LINE_BYTES:
                    await self._write(writer, _error_response(None, PARSE_ERROR, "request too large"))
                    break
                response = await self._dispatch_line(line)
                if response is not None:
                    if not await self._write(writer, response):
                        break
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 -- one bad client must not kill the server
            pass
        finally:
            if task is not None:
                self._connections.discard(task)
            with contextlib.suppress(Exception):
                writer.close()
                await writer.wait_closed()

    async def _write(self, writer: asyncio.StreamWriter, payload: Any) -> bool:
        """Write one JSON line. Returns False when the client has gone."""
        try:
            writer.write((json.dumps(payload, default=str) + "\n").encode("utf-8"))
            await writer.drain()
        except (ConnectionResetError, BrokenPipeError, OSError):
            return False
        return True

    async def _dispatch_line(self, line: bytes) -> Any:
        """Parse and dispatch one request line, returning the response object."""
        try:
            request = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return _error_response(None, PARSE_ERROR, f"invalid JSON: {exc}")

        if isinstance(request, list):
            if not request:
                return _error_response(None, INVALID_REQUEST, "empty batch")
            responses = [r for r in [await self._dispatch_one(item) for item in request] if r is not None]
            return responses or None
        return await self._dispatch_one(request)

    async def _dispatch_one(self, request: Any) -> Any:
        """Dispatch a single JSON-RPC request object."""
        if not isinstance(request, dict):
            return _error_response(None, INVALID_REQUEST, "request must be a JSON object")

        request_id = request.get("id")
        is_notification = "id" not in request

        if request.get("jsonrpc") != "2.0":
            return None if is_notification else _error_response(request_id, INVALID_REQUEST, "jsonrpc must be '2.0'")

        method = request.get("method")
        if not isinstance(method, str):
            return None if is_notification else _error_response(request_id, INVALID_REQUEST, "method must be a string")

        handler = self._handlers.get(method)
        if handler is None:
            if is_notification:
                return None
            return _error_response(
                request_id,
                METHOD_NOT_FOUND,
                f"unknown method {method!r}",
                data={"available": sorted(self._handlers)},
            )

        params = request.get("params", {})
        if params is None:
            params = {}
        if isinstance(params, list):
            return (
                None
                if is_notification
                else _error_response(
                    request_id, INVALID_PARAMS, "positional params are not supported; use a named object"
                )
            )
        if not isinstance(params, dict):
            return None if is_notification else _error_response(request_id, INVALID_PARAMS, "params must be an object")

        try:
            result = await handler(**params)
        except JsonRpcError as exc:
            return None if is_notification else {"jsonrpc": "2.0", "error": exc.to_dict(), "id": request_id}
        except TypeError as exc:
            # Almost always a bad params shape from the client rather than an
            # engine bug, so it maps to INVALID_PARAMS.
            return None if is_notification else _error_response(request_id, INVALID_PARAMS, str(exc))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 -- report, never crash the engine
            return (
                None
                if is_notification
                else _error_response(
                    request_id, INTERNAL_ERROR, f"{type(exc).__name__}: {exc}"
                )
            )

        if is_notification:
            return None
        return {"jsonrpc": "2.0", "result": result, "id": request_id}


def _error_response(request_id: Any, code: int, message: str, *, data: Any = None) -> dict[str, Any]:
    """Build a JSON-RPC error response object."""
    error: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": "2.0", "error": error, "id": request_id}


class EventServer:
    """Streams events and periodic status frames to every connected client.

    Connecting subscribes. Each client has its own bounded queue; a client that
    cannot keep up is disconnected rather than allowed to slow the engine.
    """

    def __init__(
        self,
        path: Path,
        *,
        group: str | None = "blucap",
        mode: int = 0o660,
        queue_limit: int = _EVENT_QUEUE_LIMIT,
    ) -> None:
        """Create the event server.

        Args:
            path: Socket path to bind.
            group: Group that should own the socket.
            mode: Socket permission bits.
            queue_limit: Messages buffered per client before it is dropped.
        """
        self._path = path
        self._group = group
        self._mode = mode
        self._queue_limit = queue_limit
        self._server: asyncio.AbstractServer | None = None
        self._clients: dict[int, asyncio.Queue[str | None]] = {}
        self._next_client_id = 0
        self._tasks: set[asyncio.Task[None]] = set()
        self.warnings: list[str] = []
        self.dropped_clients = 0

    @property
    def path(self) -> Path:
        """The bound socket path."""
        return self._path

    @property
    def client_count(self) -> int:
        """Number of connected subscribers."""
        return len(self._clients)

    async def start(self) -> None:
        """Bind and begin serving.

        Raises:
            OSError: If the socket cannot be created or bound.
        """
        _prepare_socket_path(self._path, group=self._group, mode=self._mode)
        self._server = await asyncio.start_unix_server(self._handle_client, path=str(self._path))
        warning = _apply_socket_permissions(self._path, group=self._group, mode=self._mode)
        if warning:
            self.warnings.append(warning)

    async def stop(self) -> None:
        """Disconnect every client, stop serving and unlink the socket."""
        for queue in list(self._clients.values()):
            with contextlib.suppress(asyncio.QueueFull):
                queue.put_nowait(None)
        if self._server is not None:
            self._server.close()
            with contextlib.suppress(Exception):
                await self._server.wait_closed()
            self._server = None
        for task in list(self._tasks):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
            self._tasks.clear()
        self._clients.clear()
        with contextlib.suppress(OSError):
            self._path.unlink()

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """Serve one subscriber until it disconnects or falls behind."""
        task = asyncio.current_task()
        if task is not None:
            self._tasks.add(task)
        client_id = self._next_client_id
        self._next_client_id += 1
        queue: asyncio.Queue[str | None] = asyncio.Queue(maxsize=self._queue_limit)
        self._clients[client_id] = queue
        try:
            while True:
                payload = await queue.get()
                if payload is None:
                    break
                try:
                    writer.write((payload + "\n").encode("utf-8"))
                    await writer.drain()
                except (ConnectionResetError, BrokenPipeError, OSError):
                    break
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            pass
        finally:
            self._clients.pop(client_id, None)
            if task is not None:
                self._tasks.discard(task)
            with contextlib.suppress(Exception):
                writer.close()
                await writer.wait_closed()

    def _broadcast(self, payload: dict[str, Any]) -> None:
        """Queue a payload for every subscriber, dropping any that are behind."""
        if not self._clients:
            return
        line = json.dumps(payload, separators=(",", ":"), default=str)
        for client_id, queue in list(self._clients.items()):
            try:
                queue.put_nowait(line)
            except asyncio.QueueFull:
                # The client is not reading. Disconnect it rather than let the
                # engine's memory grow or its loop block.
                self.dropped_clients += 1
                self._clients.pop(client_id, None)
                with contextlib.suppress(Exception):
                    queue.put_nowait(None)

    def publish_event(self, event: Event) -> None:
        """Broadcast one operational event.

        Called from the asyncio loop by the event log listener. Must not block.
        """
        self._broadcast({"type": "event", "event": event.to_dict()})

    def publish_status(self, status: dict[str, Any]) -> None:
        """Broadcast a periodic status frame."""
        self._broadcast({"type": "status", "status": status})

    def publish_thumbnail(self, camera_id: str, jpeg_b64: str, mono_ns: int, real_ns: int) -> None:
        """Broadcast one preview frame for a camera.

        Preview frames ride the event socket so that a GUI needs exactly one
        connection and never decodes a full stream.
        """
        self._broadcast(
            {
                "type": "thumbnail",
                "camera_id": camera_id,
                "jpeg_b64": jpeg_b64,
                "ts_mono_ns": mono_ns,
                "ts_real_ns": real_ns,
            }
        )
