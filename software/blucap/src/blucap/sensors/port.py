"""Raw serial port access, without a third-party dependency.

``pyserial`` is deliberately not used. It is present on this host only as a
*system* package (``/usr/lib/python3/dist-packages/serial``), visible because
the venv is built with ``include-system-site-packages`` as the GStreamer
bindings require. Declaring it in ``pyproject.toml`` would make pip install a
second copy inside the venv that shadows the system one -- a needless
deployment variable on a rig where the engine ships as a deb. Everything needed
here is ``os``, ``termios``, ``fcntl`` and ``select`` from the standard library,
which also keeps :mod:`blucap.sensors` importable with no third-party imports at
all, so the protocol and timing tests run anywhere.

Both devices are plain character devices. The Xsens is an FTDI bridge where the
baud rate is real and the ``latency_timer`` matters; the u-blox is USB CDC-ACM,
where the baud rate is ignored because the link runs at USB speed.
"""

from __future__ import annotations

import errno
import fcntl
import os
import select
import termios
from pathlib import Path
from typing import Final

__all__ = ["SerialPort", "SerialPortError", "read_latency_timer", "BAUD_CODES"]


class SerialPortError(OSError):
    """Raised when a port cannot be opened or configured."""


#: ``termios`` baud constants by numeric rate. Only rates the two devices can
#: actually use are listed; an unlisted rate is rejected rather than silently
#: falling back to something else.
BAUD_CODES: Final[dict[int, int]] = {
    9600: termios.B9600,
    19200: termios.B19200,
    38400: termios.B38400,
    57600: termios.B57600,
    115200: termios.B115200,
    230400: termios.B230400,
    460800: termios.B460800,
    921600: termios.B921600,
    1000000: termios.B1000000,
    2000000: termios.B2000000,
}


def read_latency_timer(device: Path) -> int | None:
    """Read an FTDI bridge's ``latency_timer``, in milliseconds.

    The bridge holds received bytes until its buffer fills or this timer
    expires. The factory default of 16 ms exceeds one sample period at 100 Hz
    and quantises every arrival timestamp, so the value bounds the timing
    quality achievable on that port and is recorded in the manifest.

    Args:
        device: Path to the tty, symlink or real node.

    Returns:
        The timer in milliseconds, or ``None`` when the port is not an FTDI
        bridge (a CDC-ACM device has no such control) or the attribute cannot
        be read. ``None`` means "not applicable or unknown" -- never zero.
    """
    try:
        name = os.path.basename(os.path.realpath(device))
        attr = Path("/sys/bus/usb-serial/devices") / name / "latency_timer"
        return int(attr.read_text().strip())
    except (OSError, ValueError):
        return None


class SerialPort:
    """A raw, exclusively-held serial port.

    Owned entirely by one reader thread. Not thread-safe, by the same design
    rule as :class:`blucap.sidecar.SidecarWriter`.
    """

    __slots__ = ("_path", "_baud", "_fd", "_latency_timer")

    def __init__(self, device: str | Path, baudrate: int) -> None:
        """Describe a port. Does not open it; see :meth:`open`.

        Args:
            device: Path to the tty.
            baudrate: Line rate. Ignored by CDC-ACM devices but still applied.

        Raises:
            SerialPortError: If the baud rate is not one this module can set.
        """
        if baudrate not in BAUD_CODES:
            raise SerialPortError(
                f"unsupported baud rate {baudrate}; known: {sorted(BAUD_CODES)}"
            )
        self._path = Path(device)
        self._baud = baudrate
        self._fd: int | None = None
        self._latency_timer: int | None = None

    @property
    def fileno(self) -> int:
        """The open file descriptor.

        Raises:
            SerialPortError: If the port is not open.
        """
        if self._fd is None:
            raise SerialPortError(f"{self._path} is not open")
        return self._fd

    @property
    def is_open(self) -> bool:
        """Whether the port is currently open."""
        return self._fd is not None

    @property
    def latency_timer_ms(self) -> int | None:
        """FTDI latency timer sampled at open, or ``None``."""
        return self._latency_timer

    def open(self) -> None:
        """Open and configure the port.

        Applies a raw line discipline: no canonical mode, no echo, no flow
        control, no character translation, and crucially ``HUPCL`` cleared so
        closing the port does not drop DTR and reset the device.

        ``VMIN=0``/``VTIME=0`` make :meth:`read` non-blocking; readiness comes
        from :func:`select.select` instead, so the reader thread can honour a
        stop request promptly rather than sitting in an uninterruptible read.

        Raises:
            SerialPortError: On any failure, with the underlying reason.
        """
        if self._fd is not None:
            return
        try:
            fd = os.open(self._path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        except OSError as exc:
            hint = ""
            if exc.errno == errno.EACCES:
                hint = " (the blucap user must be in the 'dialout' group)"
            elif exc.errno == errno.ENOENT:
                hint = " (device missing: check the udev rule and the USB connection)"
            raise SerialPortError(f"cannot open {self._path}: {exc.strerror}{hint}") from exc

        try:
            # Refuse to share the port. Two readers of one tty each get a
            # random subset of the bytes, which looks exactly like heavy frame
            # corruption and would waste a great deal of diagnostic time.
            fcntl.ioctl(fd, termios.TIOCEXCL)

            attrs = termios.tcgetattr(fd)
            iflag, oflag, cflag, lflag, ispeed, ospeed, cc = attrs
            code = BAUD_CODES[self._baud]

            iflag &= ~(
                termios.IGNBRK | termios.BRKINT | termios.PARMRK | termios.ISTRIP
                | termios.INLCR | termios.IGNCR | termios.ICRNL
                | termios.IXON | termios.IXOFF | termios.IXANY
            )
            oflag &= ~termios.OPOST
            lflag &= ~(termios.ECHO | termios.ECHONL | termios.ICANON | termios.ISIG | termios.IEXTEN)
            cflag &= ~(termios.CSIZE | termios.PARENB | termios.CSTOPB | termios.HUPCL)
            cflag |= termios.CS8 | termios.CREAD | termios.CLOCAL
            cc = list(cc)
            cc[termios.VMIN] = 0
            cc[termios.VTIME] = 0

            termios.tcsetattr(fd, termios.TCSANOW, [iflag, oflag, cflag, lflag, code, code, cc])
            termios.tcflush(fd, termios.TCIOFLUSH)
        except OSError as exc:
            os.close(fd)
            raise SerialPortError(f"cannot configure {self._path}: {exc}") from exc

        self._fd = fd
        self._latency_timer = read_latency_timer(self._path)

    def close(self) -> None:
        """Close the port. Idempotent, and never raises."""
        if self._fd is None:
            return
        try:
            os.close(self._fd)
        except OSError:
            pass
        finally:
            self._fd = None

    def read(self, timeout_s: float, max_bytes: int = 4096) -> bytes:
        """Wait for data and return whatever arrived.

        Args:
            timeout_s: Maximum wait. Returns ``b""`` on expiry, which the
                caller distinguishes from a hangup by checking :attr:`is_open`.
            max_bytes: Upper bound on one read.

        Returns:
            The bytes read, possibly empty.

        Raises:
            SerialPortError: If the device disappeared -- an unplugged USB
                device surfaces as ``ENODEV``/``EIO``, and is reported so the
                runtime can open a tainted range and try to reconnect rather
                than silently recording nothing.
        """
        if self._fd is None:
            raise SerialPortError(f"{self._path} is not open")
        try:
            ready, _, _ = select.select([self._fd], [], [], timeout_s)
        except OSError as exc:
            raise SerialPortError(f"select failed on {self._path}: {exc}") from exc
        if not ready:
            return b""
        try:
            data = os.read(self._fd, max_bytes)
        except BlockingIOError:
            return b""
        except OSError as exc:
            raise SerialPortError(f"read failed on {self._path}: {exc.strerror}") from exc
        if not data:
            # select() said readable and read() returned nothing: the other end
            # is gone. On a tty this is how a USB unplug presents.
            raise SerialPortError(f"{self._path} returned end-of-file (device disconnected)")
        return data

    def write(self, data: bytes) -> int:
        """Write bytes to the device.

        Args:
            data: Bytes to send.

        Returns:
            Bytes written.

        Raises:
            SerialPortError: If the write fails or the device is gone.
        """
        if self._fd is None:
            raise SerialPortError(f"{self._path} is not open")
        try:
            return os.write(self._fd, data)
        except OSError as exc:
            raise SerialPortError(f"write failed on {self._path}: {exc.strerror}") from exc

    def __enter__(self) -> SerialPort:
        self.open()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
