"""Byte-stream framers for the two serial sensors.

Pure and total. Nothing here reads a clock, opens a file or starts a thread:
a framer is fed bytes and returns whole frames, which is what makes the parser
tests exact rather than timing-dependent (the same property
:mod:`blucap.engine.sync_monitor` relies on).

Both protocols are length-prefixed with a trailing checksum, so a framer has
three jobs and the third is the one that matters in a vehicle:

1. Reassemble frames across arbitrary read boundaries. A USB read returns
   whatever happened to be in the buffer, never a whole frame by arrangement.
2. Reject frames whose checksum fails.
3. **Resynchronise after corruption without losing the rest of the stream.**
   A dropped byte shifts every subsequent length field, so a naive framer that
   trusts the next length after a bad frame will consume megabytes of good data
   before it happens to realign. Both framers here rescan from the byte *after*
   the failed preamble, which bounds the loss to one frame.

Resync counts are surfaced rather than swallowed: a rising resync rate is the
earliest visible symptom of a marginal cable or an overrun receiver, and it
shows up long before the sample rate does.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

__all__ = [
    "Frame",
    "FramerStats",
    "XBusFramer",
    "UBloxFramer",
    "xbus_checksum",
    "ubx_checksum",
    "XBUS_PREAMBLE",
    "XBUS_BID",
    "UBX_SYNC",
]

#: Xsens XBus frames begin ``FA FF``. ``FA`` is the preamble, ``FF`` the bus id
#: used for a device on a point-to-point link.
XBUS_PREAMBLE: Final[int] = 0xFA
XBUS_BID: Final[int] = 0xFF

#: u-blox UBX frames begin ``B5 62``.
UBX_SYNC: Final[bytes] = b"\xb5\x62"

#: Largest payload either framer will wait for. Both protocols carry a 16-bit
#: length, so 65535 is the *protocol* ceiling -- but nothing blucap requests
#: comes close: the largest is ``UBX-RXM-RAWX``, at 16 + 32 bytes per tracked
#: signal, which is under 2 kB even with 60 signals in view, and XBus MTData2
#: at 400 Hz is a few hundred bytes.
#:
#: The cap is set well above those and far below the protocol ceiling because a
#: corrupted length field is otherwise indistinguishable from a legitimately
#: large frame: trusting 65535 would make the framer withhold up to 64 kB of
#: good data waiting for bytes that will never arrive. Treating an implausible
#: length as corruption bounds that stall to this many bytes instead.
_MAX_PAYLOAD: Final[int] = 8192

#: Hard ceiling on retained bytes. Reached only when the stream is garbage --
#: a wrong baud rate produces exactly this. Oldest bytes are discarded and
#: counted so the condition is visible instead of becoming unbounded memory.
_MAX_BUFFER: Final[int] = 4 * _MAX_PAYLOAD


def xbus_checksum(body: bytes) -> int:
    """Checksum byte for an XBus frame body.

    Args:
        body: Everything after the ``FA`` preamble and before the checksum --
            that is ``BID MID LEN [EXTLEN] DATA``.

    Returns:
        The byte which, appended to ``body``, makes the whole sum zero mod 256.
    """
    return (-sum(body)) & 0xFF


def ubx_checksum(body: bytes) -> tuple[int, int]:
    """8-bit Fletcher checksum pair for a UBX frame body.

    Args:
        body: ``CLASS ID LEN_LO LEN_HI PAYLOAD`` -- everything between the
            ``B5 62`` sync and the checksum.

    Returns:
        ``(ck_a, ck_b)``.
    """
    ck_a = 0
    ck_b = 0
    for byte in body:
        ck_a = (ck_a + byte) & 0xFF
        ck_b = (ck_b + ck_a) & 0xFF
    return ck_a, ck_b


@dataclass(frozen=True, slots=True)
class Frame:
    """One validated protocol frame.

    Frozen because instances cross the reader-thread/asyncio boundary.

    Attributes:
        kind: Protocol-specific message identifier. For XBus this is the MID;
            for UBX it is ``(class << 8) | id`` so a single integer identifies
            the message.
        payload: Frame body with framing and checksum stripped.
        raw: The complete frame including framing, retained so the raw log and
            the parsed row can be traced to each other byte for byte.
    """

    kind: int
    payload: bytes
    raw: bytes


@dataclass(slots=True)
class FramerStats:
    """Running framer counters.

    Attributes:
        frames: Frames that passed their checksum.
        checksum_errors: Frames whose length was plausible but whose checksum
            failed. A non-zero value with a healthy frame count usually means
            electrical noise rather than a protocol mismatch.
        resyncs: Times the framer discarded a candidate preamble and rescanned.
        bytes_discarded: Bytes dropped during resync or buffer overflow. Large
            and growing means the stream is not this protocol at all -- most
            often a wrong baud rate.
    """

    frames: int = 0
    checksum_errors: int = 0
    resyncs: int = 0
    bytes_discarded: int = 0

    def as_dict(self) -> dict[str, int]:
        """JSON-safe snapshot for the health record."""
        return {
            "frames": self.frames,
            "checksum_errors": self.checksum_errors,
            "resyncs": self.resyncs,
            "bytes_discarded": self.bytes_discarded,
        }


class _Framer:
    """Shared buffer management for the two protocols."""

    __slots__ = ("_buf", "stats")

    def __init__(self) -> None:
        self._buf = bytearray()
        self.stats = FramerStats()

    def reset(self) -> None:
        """Drop buffered bytes. Called after a port reopen."""
        self.stats.bytes_discarded += len(self._buf)
        self._buf.clear()

    def _trim(self) -> None:
        if len(self._buf) > _MAX_BUFFER:
            excess = len(self._buf) - _MAX_BUFFER
            del self._buf[:excess]
            self.stats.bytes_discarded += excess

    @property
    def buffered(self) -> int:
        """Bytes currently held awaiting more input."""
        return len(self._buf)


class XBusFramer(_Framer):
    """Framer for the Xsens XBus protocol.

    Frame layout::

        FA FF <MID> <LEN> [<EXTLEN_HI> <EXTLEN_LO>] <DATA...> <CHECKSUM>

    ``LEN == 0xFF`` signals that the true length follows as a big-endian 16-bit
    field. The checksum covers everything from ``FF`` up to and including
    itself, and a valid frame sums to zero mod 256.
    """

    __slots__ = ()

    def feed(self, data: bytes) -> list[Frame]:
        """Add received bytes and return every complete frame they produced.

        Args:
            data: Bytes as read from the port. May be empty, may split a frame
                anywhere, may contain several frames.

        Returns:
            Validated frames in arrival order. Never raises.
        """
        self._buf.extend(data)
        self._trim()
        out: list[Frame] = []

        while True:
            start = self._buf.find(bytes((XBUS_PREAMBLE, XBUS_BID)))
            if start < 0:
                # Keep a trailing byte: a preamble may straddle this read and
                # the next. Everything before it is not XBus and is dropped.
                keep = 1 if self._buf and self._buf[-1] == XBUS_PREAMBLE else 0
                if len(self._buf) > keep:
                    self.stats.bytes_discarded += len(self._buf) - keep
                    del self._buf[: len(self._buf) - keep]
                return out
            if start:
                self.stats.bytes_discarded += start
                del self._buf[:start]

            if len(self._buf) < 4:
                return out
            length = self._buf[3]
            header = 4
            if length == 0xFF:
                if len(self._buf) < 6:
                    return out
                length = (self._buf[4] << 8) | self._buf[5]
                header = 6
            if length > _MAX_PAYLOAD:
                self._resync()
                continue

            total = header + length + 1
            if len(self._buf) < total:
                return out

            frame = bytes(self._buf[:total])
            if (sum(frame[1:]) & 0xFF) != 0:
                self.stats.checksum_errors += 1
                self._resync()
                continue

            out.append(Frame(kind=frame[2], payload=frame[header : header + length], raw=frame))
            self.stats.frames += 1
            del self._buf[:total]

    def _resync(self) -> None:
        """Discard one byte so the next scan cannot re-find the same preamble."""
        self.stats.resyncs += 1
        self.stats.bytes_discarded += 1
        del self._buf[:1]


class UBloxFramer(_Framer):
    """Framer for the u-blox UBX protocol.

    Frame layout::

        B5 62 <CLASS> <ID> <LEN_LO> <LEN_HI> <PAYLOAD...> <CK_A> <CK_B>

    Length is little-endian and excludes framing and checksum. The checksum is
    the 8-bit Fletcher pair over ``CLASS`` through the end of ``PAYLOAD``.

    NMEA sentences share the wire on a default-configured receiver. They are
    not framed here -- :meth:`feed` discards anything that is not UBX and
    counts it -- because the engine reconfigures the port to UBX-only at open,
    and treating leftover NMEA as an error makes that misconfiguration visible
    rather than silently doubling the parse work.
    """

    __slots__ = ()

    def feed(self, data: bytes) -> list[Frame]:
        """Add received bytes and return every complete frame they produced.

        Args:
            data: Bytes as read from the port.

        Returns:
            Validated frames in arrival order. Never raises.
        """
        self._buf.extend(data)
        self._trim()
        out: list[Frame] = []

        while True:
            start = self._buf.find(UBX_SYNC)
            if start < 0:
                keep = 1 if self._buf and self._buf[-1] == UBX_SYNC[0] else 0
                if len(self._buf) > keep:
                    self.stats.bytes_discarded += len(self._buf) - keep
                    del self._buf[: len(self._buf) - keep]
                return out
            if start:
                self.stats.bytes_discarded += start
                del self._buf[:start]

            if len(self._buf) < 6:
                return out
            length = self._buf[4] | (self._buf[5] << 8)
            if length > _MAX_PAYLOAD:
                self._resync()
                continue

            total = 6 + length + 2
            if len(self._buf) < total:
                return out

            frame = bytes(self._buf[:total])
            ck_a, ck_b = ubx_checksum(frame[2 : 6 + length])
            if (ck_a, ck_b) != (frame[-2], frame[-1]):
                self.stats.checksum_errors += 1
                self._resync()
                continue

            out.append(
                Frame(kind=(frame[2] << 8) | frame[3], payload=frame[6 : 6 + length], raw=frame)
            )
            self.stats.frames += 1
            del self._buf[:total]

    def _resync(self) -> None:
        """Discard the sync byte so the next scan advances past this frame."""
        self.stats.resyncs += 1
        self.stats.bytes_discarded += 1
        del self._buf[:1]
