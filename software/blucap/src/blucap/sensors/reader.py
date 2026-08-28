"""The reader thread: the only place a serial port is touched.

Thread contract, identical in shape to ``CameraPipeline._pad_probe``
--------------------------------------------------------------------
One daemon thread per device owns the file descriptor and the framer, and
nothing else touches either. It blocks in ``select``, and the instant
``read()`` returns it stamps ``CLOCK_MONOTONIC`` then ``CLOCK_REALTIME`` -- the
same two calls in the same order as the camera pad probe, so a sensor sample
and a camera frame are on exactly the same timebase and are directly
comparable.

It then parses whole frames and hands a frozen :class:`SensorBatch` to the
asyncio loop. It never opens a file, never touches engine state, and never
raises out of its loop: a silently dead reader serving stale data is far worse
than a recorded failure, which is the same conclusion
``TegrastatsProvider._read_loop`` reached.

Why a batch rather than a sample
--------------------------------
With the FTDI latency timer at 1 ms a read returns a fraction of a sample on
average, and at 400 Hz a per-sample cross-thread wakeup would more than double
the whole rig's existing wakeup rate (180/s from six cameras) for no benefit.
One message per ``read()`` carries every sample that read produced. Each keeps
its own arrival stamp -- they genuinely did arrive together -- and the batch
records its size so the batching is visible to an analyst rather than hidden.

Backpressure
------------
The handoff queue is **bounded and its overflow is counted**. An unbounded
``call_soon_threadsafe`` during a loop stall turns a hiccup into an
out-of-memory kill; a bounded queue turns it into a number in the manifest.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Final, Protocol

from blucap.sensors.framing import Frame, UBloxFramer, XBusFramer
from blucap.sensors.port import SerialPort, SerialPortError
from blucap.sensors import ublox, xsens

__all__ = ["SensorBatch", "SensorReader", "XsensDriver", "UbloxDriver", "DeviceInfo"]

#: Batches held for the loop before the oldest is dropped. At 100 Hz with 1 ms
#: reads this is several seconds of slack -- far more than any healthy stall.
_QUEUE_LIMIT: Final[int] = 512

#: How long a read waits before returning empty, so a stop request is honoured
#: promptly instead of after an arbitrary silence.
_READ_TIMEOUT_S: Final[float] = 0.25

#: Reads are coalesced into one hand-off for at most this long. Measured with
#: the FTDI latency timer at 1 ms, posting per read produced 551 wakeups a
#: second for a 100 Hz sensor -- three times the whole six-camera rig -- because
#: a read returns a fraction of a frame. At 20 ms this is ~50/s, and no timing
#: is lost because every sample carries its own arrival stamp.
_POST_INTERVAL_S: Final[float] = 0.020

#: Post early if a burst delivers this many samples, so a 400 Hz sensor cannot
#: build a large batch inside one interval.
_POST_MAX_SAMPLES: Final[int] = 64

#: Budget for one open-and-configure handshake.
_CONFIG_TIMEOUT_S: Final[float] = 3.0


@dataclass(frozen=True, slots=True)
class DeviceInfo:
    """What the device said about itself during the handshake.

    Recorded verbatim in the manifest. ``requested``/``accepted`` exist because
    a device silently rounds a requested rate to something it can actually do,
    and recording the request as though it were achieved would be a fabricated
    number.

    Attributes:
        identity: Free-form device identification strings.
        requested: Configuration asked for.
        accepted: Configuration the device echoed back. Compare the two.
        latency_timer_ms: FTDI bridge latency timer at open, or ``None`` when
            the transport has no such control. Bounds achievable timing.
        warnings: Human-readable mismatches found during the handshake.
    """

    identity: dict[str, Any] = field(default_factory=dict)
    requested: list[Any] = field(default_factory=list)
    accepted: list[Any] = field(default_factory=list)
    latency_timer_ms: int | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form for the manifest."""
        return {
            "identity": self.identity,
            "requested": self.requested,
            "accepted": self.accepted,
            "latency_timer_ms": self.latency_timer_ms,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True, slots=True)
class StampedSample:
    """One decoded sample with the arrival stamps of the read that carried it.

    The stamps live per sample rather than per batch so that batching is a pure
    efficiency decision with no cost in timing fidelity. A sample is dated by
    the read that actually delivered it, no matter how many reads were later
    coalesced into one hand-off.

    Attributes:
        sample: The protocol-specific decoded object.
        mono_ns: ``CLOCK_MONOTONIC`` when its bytes were read.
        real_ns: ``CLOCK_REALTIME`` at the same instant.
    """

    sample: Any
    mono_ns: int
    real_ns: int


@dataclass(frozen=True, slots=True)
class SensorBatch:
    """A coalesced hand-off from the reader thread to the asyncio loop.

    Frozen because it crosses the thread boundary.

    Batching exists because the FTDI latency timer is now 1 ms, so a read
    returns a fraction of a frame and posting per read produced 551 wakeups a
    second -- three times the whole six-camera rig -- for 100 samples of data.
    Coalescing to a bounded interval cuts that by roughly tenfold while
    :class:`StampedSample` preserves every individual arrival time.

    Attributes:
        sensor_id: Which sensor produced it.
        mono_ns: Stamp of the most recent read in the batch, for staleness.
        real_ns: ``CLOCK_REALTIME`` of that read.
        raw: Bytes exactly as read, concatenated in arrival order.
        samples: Decoded samples, each with its own stamps.
        parse_errors: Frames that decoded to nothing.
        reads: How many ``read()`` calls were coalesced.
    """

    sensor_id: str
    mono_ns: int
    real_ns: int
    raw: bytes
    samples: tuple[StampedSample, ...]
    parse_errors: int
    reads: int


class ProtocolDriver(Protocol):
    """What a reader needs to know about a specific device protocol."""

    suffix: str
    """Raw-log file extension."""

    def make_framer(self) -> Any:
        """Return a fresh framer for this protocol."""

    def configure(self, port: SerialPort, emit: Callable[[str], None]) -> DeviceInfo:
        """Take the device from unknown state to streaming.

        Raises:
            SerialPortError: If the device cannot be configured.
        """

    def decode(self, frame: Frame) -> Any | None:
        """Turn one frame into a sample, or ``None`` if it is not one."""


def _drain(port: SerialPort, seconds: float) -> bytes:
    """Read and discard whatever is in flight, returning it for inspection."""
    out = bytearray()
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        try:
            out += port.read(0.05)
        except SerialPortError:
            break
    return bytes(out)


class XsensDriver:
    """Xsens XBus: wake, enter config, identify, set outputs, start streaming."""

    suffix = "xbus"

    def __init__(self, *, rate_hz: int, include_magnetometer: bool, include_quaternion: bool) -> None:
        self._rate_hz = rate_hz
        self._mag = include_magnetometer
        self._quat = include_quaternion

    def make_framer(self) -> XBusFramer:
        return XBusFramer()

    def decode(self, frame: Frame) -> Any | None:
        if frame.kind != xsens.MID_MTDATA2:
            return None
        return xsens.parse_mtdata2(frame.payload)

    def configure(self, port: SerialPort, emit: Callable[[str], None]) -> DeviceInfo:
        framer = XBusFramer()
        warnings: list[str] = []
        identity: dict[str, Any] = {}

        # A device that is already streaming, or still emitting WakeUp after a
        # power cycle, must be brought to a known state before anything else.
        pending = framer.feed(_drain(port, 0.3))
        if any(f.kind == xsens.MID_WAKEUP for f in pending):
            port.write(xsens.build_wakeup_ack())

        def exchange(request: bytes, want: int, timeout: float = 1.0) -> Frame | None:
            port.write(request)
            end = time.monotonic() + timeout
            while time.monotonic() < end:
                for f in framer.feed(port.read(0.1)):
                    if f.kind == xsens.MID_ERROR:
                        code, text = xsens.parse_error(f.payload)
                        raise SerialPortError(f"device returned error 0x{code:02x}: {text}")
                    if f.kind == want:
                        return f
            return None

        # Retry: the device may be mid-stream and needs a moment to notice.
        for _ in range(3):
            if exchange(xsens.build_goto_config(), xsens.MID_GOTO_CONFIG_ACK) is not None:
                break
        else:
            raise SerialPortError("device did not acknowledge GoToConfig")

        for label, request, want in (
            ("device_id", xsens.build_req_device_id(), xsens.MID_DEVICE_ID),
            ("product_code", xsens.build_req_product_code(), xsens.MID_PRODUCT_CODE),
            ("firmware", xsens.build_req_firmware(), xsens.MID_FIRMWARE_REV),
        ):
            reply = exchange(request, want, timeout=0.5)
            if reply is None:
                warnings.append(f"device did not answer {label} request")
                continue
            if label == "product_code":
                identity[label] = reply.payload.decode("ascii", errors="replace").strip()
            elif label == "firmware" and len(reply.payload) >= 3:
                identity[label] = ".".join(str(b) for b in reply.payload[:3])
            else:
                identity[label] = reply.payload.hex()

        requested = xsens.build_output_configuration(
            rate_hz=self._rate_hz,
            include_magnetometer=self._mag,
            include_quaternion=self._quat,
        )
        req_items = xsens.parse_output_configuration(requested[4:-1])
        echo = exchange(requested, xsens.MID_OUTPUT_CONFIG, timeout=1.0)
        if echo is None:
            raise SerialPortError("device did not acknowledge SetOutputConfiguration")
        acc_items = xsens.parse_output_configuration(echo.payload)

        # The device rounds rates it cannot produce. Record what it accepted,
        # and say so -- never report the request as the achieved rate.
        req_map = {i.data_identifier: i.rate_hz for i in req_items}
        for item in acc_items:
            want_rate = req_map.get(item.data_identifier)
            if want_rate is not None and want_rate != item.rate_hz:
                warnings.append(
                    f"device rounded 0x{item.data_identifier:04x} from {want_rate} Hz "
                    f"to {item.rate_hz} Hz"
                )
        if not any(i.data_identifier == xsens.XDI_SAMPLE_TIME_FINE for i in acc_items):
            raise SerialPortError(
                "device did not accept SampleTimeFine; without it no sample can be timed"
            )

        if exchange(xsens.build_goto_measurement(), xsens.MID_GOTO_MEASUREMENT_ACK) is None:
            raise SerialPortError("device did not acknowledge GoToMeasurement")

        for w in warnings:
            emit(w)
        return DeviceInfo(
            identity=identity,
            requested=[{"xdi": f"0x{i.data_identifier:04x}", "rate_hz": i.rate_hz} for i in req_items],
            accepted=[{"xdi": f"0x{i.data_identifier:04x}", "rate_hz": i.rate_hz} for i in acc_items],
            latency_timer_ms=port.latency_timer_ms,
            warnings=warnings,
        )


class UbloxDriver:
    """u-blox UBX: disable NMEA, set rate and dynamic model, enable messages."""

    suffix = "ubx"

    def __init__(
        self,
        *,
        nav_rate_hz: int,
        dynamic_model: str,
        include_nav_sat: bool,
        include_raw_observables: bool,
    ) -> None:
        self._rate = nav_rate_hz
        self._model = dynamic_model
        self._nav_sat = include_nav_sat
        self._rawx = include_raw_observables

    def make_framer(self) -> UBloxFramer:
        return UBloxFramer()

    def decode(self, frame: Frame) -> Any | None:
        if frame.kind == ublox.UBX_NAV_PVT:
            return ublox.parse_nav_pvt(frame.payload)
        if frame.kind == ublox.UBX_NAV_TIMEGPS:
            return ublox.parse_nav_timegps(frame.payload)
        return None

    def configure(self, port: SerialPort, emit: Callable[[str], None]) -> DeviceInfo:
        framer = UBloxFramer()
        warnings: list[str] = []
        identity: dict[str, Any] = {}

        _drain(port, 0.2)

        def wait_ack(timeout: float = 1.0) -> bool | None:
            end = time.monotonic() + timeout
            while time.monotonic() < end:
                for f in framer.feed(port.read(0.1)):
                    parsed = ublox.parse_ack(f.kind, f.payload)
                    if parsed is not None:
                        return parsed[0]
            return None

        port.write(ublox.build_mon_ver())
        end = time.monotonic() + 1.0
        while time.monotonic() < end:
            for f in framer.feed(port.read(0.1)):
                if f.kind == ublox.UBX_MON_VER:
                    parsed = ublox.parse_mon_ver(f.payload)
                    if parsed:
                        identity.update(parsed)
                    end = 0.0
                    break

        frames = ublox.build_configuration(
            nav_rate_hz=self._rate,
            dynamic_model=self._model,
            include_nav_sat=self._nav_sat,
            include_raw_observables=self._rawx,
        )
        for index, frame in enumerate(frames):
            port.write(frame)
            accepted = wait_ack()
            if accepted is None:
                warnings.append(f"configuration batch {index} was not acknowledged")
            elif not accepted:
                # A NAK names a key this firmware does not know. Loud, because
                # the alternative is a receiver that quietly emits nothing.
                warnings.append(f"configuration batch {index} was REJECTED (ACK-NAK)")

        keys = ublox.configuration_keys(
            include_nav_sat=self._nav_sat, include_raw_observables=self._rawx
        )
        port.write(ublox.build_valget(keys))
        _drain(port, 0.3)

        for w in warnings:
            emit(w)
        return DeviceInfo(
            identity=identity,
            requested=[ublox.CONFIG_KEY_NAMES.get(k, f"0x{k:08x}") for k in keys],
            accepted=[],
            latency_timer_ms=port.latency_timer_ms,
            warnings=warnings,
        )


class SensorReader:
    """Daemon thread owning one serial port.

    Args:
        sensor_id: Logical identifier, used in the thread name and messages.
        device: Path to the tty.
        baudrate: Line rate.
        driver: Protocol-specific behaviour.
        loop: The asyncio loop that owns the files.
        on_batch: Called on the loop with each :class:`SensorBatch`.
        on_fault: Called on the loop with a human reason when the link drops.
        reconnect_s: Delay between reopen attempts.
    """

    def __init__(
        self,
        *,
        sensor_id: str,
        device: str,
        baudrate: int,
        driver: ProtocolDriver,
        loop: asyncio.AbstractEventLoop,
        on_batch: Callable[[SensorBatch], None],
        on_fault: Callable[[str], None],
        reconnect_s: float = 2.0,
    ) -> None:
        self._sensor_id = sensor_id
        self._device = device
        self._baud = baudrate
        self._driver = driver
        self._loop = loop
        self._on_batch = on_batch
        self._on_fault = on_fault
        self._reconnect_s = reconnect_s

        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._queue: deque[SensorBatch] = deque(maxlen=_QUEUE_LIMIT)
        self._wake_scheduled = False

        self.device_info: DeviceInfo | None = None
        self.dropped_batches = 0
        self.open_failures = 0
        self.reconnects = 0
        self.framer_stats: dict[str, int] = {}
        self.last_error: str | None = None

    @property
    def is_alive(self) -> bool:
        """Whether the reader thread is running."""
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        """Start the thread. Must not raise and must not block."""
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name=f"blucap-sensor-{self._sensor_id}", daemon=True
        )
        self._thread.start()

    def stop(self, timeout: float = 0.5) -> None:
        """Signal the thread to finish and join briefly.

        The thread is a daemon, so a wedged one can never prevent process exit;
        the join is bounded so a stuck device cannot eat the engine's stop
        budget.
        """
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def _post(self, batch: SensorBatch) -> None:
        """Hand a batch to the loop, coalescing wakeups."""
        with self._lock:
            if len(self._queue) == self._queue.maxlen:
                self.dropped_batches += 1
            self._queue.append(batch)
            wake = not self._wake_scheduled
            self._wake_scheduled = True
        if wake:
            try:
                self._loop.call_soon_threadsafe(self._deliver)
            except RuntimeError:
                # The loop is closing. Late telemetry is dropped, exactly as
                # GLibBridge.to_asyncio does, rather than raising into a thread
                # nobody is watching.
                with self._lock:
                    self._wake_scheduled = False

    def _deliver(self) -> None:
        """Drain the queue on the asyncio loop."""
        with self._lock:
            pending = list(self._queue)
            self._queue.clear()
            self._wake_scheduled = False
        for batch in pending:
            try:
                self._on_batch(batch)
            except Exception:  # noqa: BLE001 -- observability must not break recording
                pass

    def _run(self) -> None:
        """Thread body: open, configure, stream, and reopen on loss."""
        while not self._stop.is_set():
            port = SerialPort(self._device, self._baud)
            try:
                port.open()
                self.device_info = self._driver.configure(port, self._warn)
            except SerialPortError as exc:
                self.open_failures += 1
                self.last_error = str(exc)
                port.close()
                self._fault(f"open failed: {exc}")
                if self._stop.wait(self._reconnect_s):
                    return
                continue

            framer = self._driver.make_framer()
            pending: list[StampedSample] = []
            pending_raw = bytearray()
            pending_errors = 0
            pending_reads = 0
            last_post = time.monotonic()
            last_mono = last_real = 0
            try:
                while not self._stop.is_set():
                    data = port.read(_READ_TIMEOUT_S)
                    # Stamp before any parsing, in the same order as the camera
                    # pad probe, so the two streams share one timebase.
                    mono = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
                    real = time.clock_gettime_ns(time.CLOCK_REALTIME)
                    if data:
                        last_mono, last_real = mono, real
                        pending_raw += data
                        pending_reads += 1
                        for frame in framer.feed(data):
                            decoded = self._driver.decode(frame)
                            if decoded is None:
                                pending_errors += 1
                            else:
                                pending.append(StampedSample(decoded, mono, real))
                        self.framer_stats = framer.stats.as_dict()

                    now = time.monotonic()
                    due = (now - last_post) >= _POST_INTERVAL_S or len(pending) >= _POST_MAX_SAMPLES
                    if pending_raw and due:
                        self._post(
                            SensorBatch(
                                sensor_id=self._sensor_id,
                                mono_ns=last_mono,
                                real_ns=last_real,
                                raw=bytes(pending_raw),
                                samples=tuple(pending),
                                parse_errors=pending_errors,
                                reads=pending_reads,
                            )
                        )
                        pending = []
                        pending_raw = bytearray()
                        pending_errors = 0
                        pending_reads = 0
                        last_post = now
                # Hand over whatever the final partial interval collected, so a
                # clean stop never discards samples already read off the wire.
                if pending_raw:
                    self._post(
                        SensorBatch(
                            sensor_id=self._sensor_id,
                            mono_ns=last_mono,
                            real_ns=last_real,
                            raw=bytes(pending_raw),
                            samples=tuple(pending),
                            parse_errors=pending_errors,
                            reads=pending_reads,
                        )
                    )
            except SerialPortError as exc:
                self.last_error = str(exc)
                self._fault(f"link lost: {exc}")
            except Exception as exc:  # noqa: BLE001 -- a dead reader must be visible
                self.last_error = f"unexpected: {exc!r}"
                self._fault(self.last_error)
            finally:
                port.close()

            if self._stop.is_set():
                return
            self.reconnects += 1
            if self._stop.wait(self._reconnect_s):
                return

    def _fault(self, reason: str) -> None:
        try:
            self._loop.call_soon_threadsafe(self._on_fault, reason)
        except RuntimeError:
            pass

    def _warn(self, message: str) -> None:
        self._fault(f"configuration warning: {message}")
