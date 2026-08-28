"""Metrics collection: provider selection, the GUI ring buffer, ``metrics.jsonl``.

The collector is a **data provider only**. It samples the system, keeps a short
history in memory for charts, and appends the lines the engine composes to
``metrics.jsonl``. It deliberately owns no policy: it never decides that a
temperature is too high, that a disk is too full, or that the SoC is
throttling. Those judgements belong to the engine watchdog, which holds the
configured thresholds and the session state needed to act on them. Splitting
measurement from judgement means a threshold change can never alter what was
measured, and the recorded metrics stay comparable across config revisions.

The single event this module ever emits is ``metrics.degraded``, exactly once
per collector lifetime, when full telemetry stops being available. Once is the
right number: a rig without ``tegrastats`` would otherwise emit that warning
every sampling interval for the length of a shift and bury every real incident
in the event log.

Nothing here may take down a recording. Provider start-up, sampling, ring
insertion and file writes are all individually guarded, and every failure path
ends in "record less, keep recording".
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import math
import os
import random
import threading
from collections import deque
from pathlib import Path
from typing import Any, Final, TextIO

from blucap.clocks import mono_ns, real_ns
from blucap.config import MetricsConfig
from blucap.events import Category, EventLog, Severity
from blucap.metrics.sysfs import SysfsProvider
from blucap.metrics.tegrastats import (
    PROVIDER_FAKE,
    PROVIDER_NONE,
    PROVIDER_SYSFS,
    SystemSnapshot,
    TegrastatsProvider,
)

__all__ = ["MetricsCollector", "FakeProvider", "AnyProvider"]

_LOG: Final[logging.Logger] = logging.getLogger("blucap.metrics.collector")

#: How long to wait for the first parsable ``tegrastats`` sample before giving
#: up and degrading. Expressed as a multiple of the configured interval, with a
#: floor, because a rig under heavy load can be slow to schedule the first line.
_FIRST_SAMPLE_INTERVALS: Final[int] = 4
_FIRST_SAMPLE_MIN_S: Final[float] = 2.0
_FIRST_SAMPLE_POLL_S: Final[float] = 0.05

#: Smallest ring the collector will allocate, so a long sampling interval still
#: leaves the GUI something to draw.
_MIN_RING_SAMPLES: Final[int] = 64

#: Complain about metrics write failures this many times, then stay quiet. A
#: full or read-only disk would otherwise produce one log line per sample.
_MAX_WRITE_ERROR_LOGS: Final[int] = 3


class FakeProvider:
    """Deterministic simulated metrics for ``--simulate`` on a dev machine.

    Exists so the GUI, the control API and the metrics writer can be developed
    and demonstrated on a laptop that has neither a Tegra nor a camera. It is
    labelled as fake in **every** sample it produces -- ``provider="fake"`` and
    ``degraded=True`` -- so no simulated number can ever be mistaken for a
    measurement, in a chart, in a log, or in a file recovered from a vehicle
    months later.

    Determinism comes from a seeded PRNG keyed on the sample counter, never on
    wall-clock time. Two runs that take N samples produce byte-identical
    series, which is what makes a simulated session usable as a test fixture
    and makes GUI regressions reproducible.
    """

    #: Nominal core count of the simulated SoC (AGX Orin: 12 Cortex-A78AE).
    _CORES: Final[int] = 12
    #: Nominal RAM of the simulated board, in MB, matching a 64 GB AGX Orin as
    #: ``tegrastats`` reports it.
    _RAM_TOTAL_MB: Final[float] = 62817.0

    def __init__(self, *, seed: int = 0x1AB0C0DE) -> None:
        """Create a simulated provider.

        Args:
            seed: PRNG seed. Two providers with the same seed emit the same
                series, which tests rely on.
        """
        self._seed = int(seed)
        self._counter = 0
        self._lock = threading.Lock()
        self._started = False

    @property
    def name(self) -> str:
        """Provider identifier written into every sample."""
        return PROVIDER_FAKE

    @property
    def degraded(self) -> bool:
        """Always True: simulated values are not measurements.

        Reported as degraded so that any consumer honouring the flag refuses to
        present simulated data as telemetry, even if it ignores ``provider``.
        """
        return True

    @property
    def failed(self) -> bool:
        """Always False: a simulator has nothing to lose."""
        return False

    @property
    def failure_reason(self) -> str | None:
        """Always ``None``."""
        return None

    @property
    def sample_count(self) -> int:
        """Number of samples emitted so far; drives the deterministic drift."""
        with self._lock:
            return self._counter

    def start(self) -> None:
        """Reset the counter so a restarted simulation replays from the top."""
        with self._lock:
            self._counter = 0
            self._started = True

    def stop(self) -> None:
        """Mark the simulation stopped. Idempotent."""
        with self._lock:
            self._started = False

    def latest(self) -> SystemSnapshot | None:
        """Return the next simulated sample.

        Values drift slowly along a sine of the sample index with a small
        seeded jitter, which produces charts that look like a real idle rig
        rather than white noise.

        The fields that are unmeasurable on the real target -- GPU clock,
        encoder utilisation, memory-controller utilisation -- are ``None``
        here too. Simulating numbers the production platform cannot produce
        would let a GUI ship a panel that is permanently blank on real
        hardware.

        Returns:
            The simulated snapshot. Never ``None``.
        """
        with self._lock:
            index = self._counter
            self._counter += 1

        rng = random.Random(self._seed * 1_000_003 + index)
        phase = index / 60.0

        cpu = _clamp(22.0 + 8.0 * math.sin(phase) + rng.uniform(-1.5, 1.5), 0.0, 100.0)
        per_cpu = [_clamp(cpu + rng.uniform(-6.0, 6.0), 0.0, 100.0) for _ in range(self._CORES)]
        base_freq = 1200.0 + 500.0 * math.sin(phase * 0.5)
        freqs = [int(_clamp(base_freq + rng.uniform(-120.0, 120.0), 729.0, 2201.0)) for _ in range(self._CORES)]

        cpu_c = 48.0 + 4.0 * math.sin(phase * 0.8) + rng.uniform(-0.4, 0.4)
        return SystemSnapshot(
            ts_mono_ns=mono_ns(),
            ts_real_ns=real_ns(),
            cpu_util_pct=sum(per_cpu) / len(per_cpu),
            per_cpu_util_pct=per_cpu,
            cpu_freqs_mhz=freqs,
            gpu_util_pct=_clamp(18.0 + 12.0 * math.sin(phase * 0.7) + rng.uniform(-2.0, 2.0), 0.0, 100.0),
            gpu_freq_mhz=None,
            encoder_util_pct=None,
            emc_util_pct=None,
            ram_used_mb=round(12000.0 + 600.0 * math.sin(phase * 0.3) + rng.uniform(-40.0, 40.0), 1),
            ram_total_mb=self._RAM_TOTAL_MB,
            # Kernel thermal-zone names, the same vocabulary the tegrastats and
            # sysfs providers publish, so a simulated session exercises the
            # thermal watchdog and the config allow-list exactly as a real one.
            thermal_c={
                "cpu-thermal": round(cpu_c, 3),
                "gpu-thermal": round(cpu_c - 4.0 + rng.uniform(-0.3, 0.3), 3),
                "soc0-thermal": round(cpu_c - 2.0 + rng.uniform(-0.3, 0.3), 3),
                "soc1-thermal": round(cpu_c - 3.5 + rng.uniform(-0.3, 0.3), 3),
                "soc2-thermal": round(cpu_c - 2.7 + rng.uniform(-0.3, 0.3), 3),
                "tj-thermal": round(cpu_c + 0.5 + rng.uniform(-0.3, 0.3), 3),
            },
            power_mw={
                "VDD_GPU_SOC": round(5900.0 + 900.0 * math.sin(phase * 0.6) + rng.uniform(-80.0, 80.0), 1),
                "VDD_CPU_CV": round(1500.0 + 1200.0 * math.sin(phase * 0.9) + rng.uniform(-60.0, 60.0), 1),
                "VIN_SYS_5V0": round(5500.0 + 300.0 * math.sin(phase * 0.4) + rng.uniform(-50.0, 50.0), 1),
            },
            provider=PROVIDER_FAKE,
            degraded=True,
        )


def _clamp(value: float, low: float, high: float) -> float:
    """Constrain ``value`` to ``[low, high]``."""
    return max(low, min(high, value))


#: Concrete provider union. The public :class:`~blucap.metrics.MetricsProvider`
#: protocol describes what consumers may rely on; the collector additionally
#: needs ``failed``/``failure_reason`` to decide when to fall back, and every
#: provider in this package supplies them.
AnyProvider = TegrastatsProvider | SysfsProvider | FakeProvider


class MetricsCollector:
    """Samples system metrics, keeps a ring for charts, writes ``metrics.jsonl``.

    Lifecycle::

        collector = MetricsCollector(config=cfg.metrics, event_log=events)
        await collector.start()
        collector.attach_session(paths.metrics)
        ...                                   # engine calls write_sample() per tick
        collector.detach_session()
        await collector.stop()

    Provider selection at :meth:`start`:

    * ``simulate=True``            -> :class:`FakeProvider`,
    * ``tegrastats_enabled=False`` -> :class:`~blucap.metrics.sysfs.SysfsProvider`
      with **no** degradation event: an operator who configured the sysfs path
      already knows GPU telemetry is unavailable, and warning about a chosen
      configuration trains people to ignore warnings,
    * otherwise :class:`~blucap.metrics.tegrastats.TegrastatsProvider`, falling
      back to sysfs -- with exactly one ``metrics.degraded`` WARN event -- if it
      cannot be started, dies, stalls or stops being parseable.
    """

    def __init__(
        self,
        *,
        config: MetricsConfig,
        event_log: EventLog,
        simulate: bool = False,
        tegrastats_binary: str | None = None,
    ) -> None:
        """Create a collector. Nothing is sampled until :meth:`start`.

        Args:
            config: Validated metrics configuration.
            event_log: Engine event log; receives at most one
                ``metrics.degraded`` event for the collector's lifetime.
            simulate: Use :class:`FakeProvider` instead of real hardware.
            tegrastats_binary: Override the ``tegrastats`` executable. Useful
                on rigs that install it outside ``PATH`` and in tests that need
                a deterministic or deliberately broken binary.
        """
        self._config = config
        self._event_log = event_log
        self._simulate = simulate
        self._tegrastats_binary = tegrastats_binary

        self._provider: AnyProvider | None = None
        self._latest: SystemSnapshot | None = None
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._degraded_event_emitted = False

        capacity = int(config.ring_minutes * 60 / config.interval_seconds) + 8
        self._ring_capacity = max(_MIN_RING_SAMPLES, capacity)
        self._ring_age_ns = int(config.ring_minutes * 60 * 1e9)
        self._ring: deque[tuple[int, dict[str, Any]]] = deque(maxlen=self._ring_capacity)

        self._io_lock = threading.Lock()
        self._metrics_fh: TextIO | None = None
        self._metrics_path: Path | None = None
        self._samples_written = 0
        self._write_errors = 0

    # ------------------------------------------------------------- lifecycle

    async def start(self) -> None:
        """Select and start a provider, then begin the sampling task.

        Blocks only for as long as it takes ``tegrastats`` to produce its first
        parsable line (bounded by :data:`_FIRST_SAMPLE_MIN_S` and the configured
        interval). Waiting is what makes the fallback deterministic: the engine
        knows which provider it has before it starts a session, so the session
        manifest records the truth from the first sample onward.
        """
        if self._running:
            return
        self._running = True

        provider = self._select_initial_provider()
        self._start_provider(provider)
        self._provider = provider

        if isinstance(provider, TegrastatsProvider):
            if not await self._await_first_sample(provider):
                reason = provider.failure_reason or (
                    f"no parsable tegrastats output within {self._first_sample_deadline_s():.1f}s"
                )
                self._degrade(reason)

        self._sample_once()
        self._task = asyncio.create_task(self._sample_loop(), name="blucap-metrics-collector")

    async def stop(self) -> None:
        """Stop sampling, release the provider and close ``metrics.jsonl``.

        Idempotent, and safe to call when :meth:`start` never ran or raised.
        """
        self._running = False

        task = self._task
        self._task = None
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:  # noqa: BLE001 -- shutdown must not surface metrics faults
                _LOG.warning("metrics sampling task ended with an error", exc_info=True)

        provider = self._provider
        if provider is not None:
            try:
                provider.stop()
            except Exception:  # noqa: BLE001 -- provider teardown must not raise
                _LOG.warning("metrics provider stop failed", exc_info=True)

        self.detach_session()

    # -------------------------------------------------------------- accessors

    @property
    def provider_name(self) -> str:
        """Identifier of the active provider, or ``"none"`` before start."""
        provider = self._provider
        return provider.name if provider is not None else PROVIDER_NONE

    @property
    def degraded(self) -> bool:
        """Whether the active provider cannot deliver full telemetry."""
        provider = self._provider
        return True if provider is None else provider.degraded

    @property
    def samples_written(self) -> int:
        """Lines successfully appended to ``metrics.jsonl`` since attach."""
        with self._io_lock:
            return self._samples_written

    @property
    def write_errors(self) -> int:
        """Failed ``metrics.jsonl`` writes; non-zero means the file has gaps."""
        with self._io_lock:
            return self._write_errors

    def latest(self) -> SystemSnapshot | None:
        """Return the most recent snapshot, or ``None`` if none has been taken."""
        return self._latest

    def system_fields(self) -> dict[str, Any]:
        """Return the system half of a ``metrics.jsonl`` line.

        Delegates to :meth:`~blucap.metrics.SystemSnapshot.system_fields` so the
        field names live in exactly one place. When no sample exists yet the
        same keys are returned with ``None`` values and the provider recorded,
        so an early metrics line still has a stable shape and still states
        honestly that nothing had been measured.

        Returns:
            The system portion of a metrics sample.
        """
        snapshot = self._latest
        if snapshot is not None:
            return snapshot.system_fields()
        return {
            "cpu_util_pct": None,
            "gpu_util_pct": None,
            "encoder_util_pct": None,
            "emc_util_pct": None,
            "ram_used_mb": None,
            "ram_total_mb": None,
            "thermal": {},
            "power_mw": {},
            "metrics_provider": self.provider_name,
            "metrics_degraded": self.degraded,
        }

    def ring(self, seconds: int | None = None) -> list[dict[str, Any]]:
        """Return recent samples for GUI charts, oldest first.

        The ring holds exactly what was handed to :meth:`write_sample`, so a
        chart and the on-disk record can never disagree. Ageing uses
        CLOCK_MONOTONIC captured at write time rather than the sample's
        ``ts_real_ns``: an NTP step during a session would otherwise silently
        empty or freeze the chart.

        Args:
            seconds: Only return samples younger than this. ``None`` returns
                the whole ring.

        Returns:
            Copies of the samples. Combined with the isolating copy taken in
            :meth:`write_sample`, a caller cannot reach into stored history --
            including through the nested ``per_camera`` and ``thermal`` maps,
            which are the parts a chart is most likely to rewrite in place.
        """
        with self._io_lock:
            entries = list(self._ring)
        if seconds is not None:
            cutoff = mono_ns() - int(max(0, seconds) * 1e9)
            entries = [entry for entry in entries if entry[0] >= cutoff]
        return [_isolated(sample) for _, sample in entries]

    # ------------------------------------------------------------- session IO

    def attach_session(self, metrics_path: Path) -> None:
        """Open a session's ``metrics.jsonl`` for appending.

        A failure to open the file is recorded and logged but never raised: a
        session that cannot write metrics is still a session worth recording,
        whereas an exception here would abort a start that was otherwise fine.

        Args:
            metrics_path: Destination file; parent directories are created.
        """
        with self._io_lock:
            self._close_metrics_locked()
            try:
                metrics_path.parent.mkdir(parents=True, exist_ok=True)
                self._metrics_fh = metrics_path.open("a", encoding="utf-8")
                self._metrics_path = metrics_path
                self._samples_written = 0
                self._write_errors = 0
            except OSError as exc:
                self._metrics_fh = None
                self._metrics_path = None
                _LOG.error("cannot open metrics file %s: %s", metrics_path, exc)

    def detach_session(self) -> None:
        """Flush, fsync and close ``metrics.jsonl``. Idempotent."""
        with self._io_lock:
            self._close_metrics_locked()

    def _close_metrics_locked(self) -> None:
        """Close the metrics file. Caller must hold ``_io_lock``."""
        handle = self._metrics_fh
        self._metrics_fh = None
        self._metrics_path = None
        if handle is None:
            return
        try:
            handle.flush()
            os.fsync(handle.fileno())
        except (OSError, ValueError):
            pass
        try:
            handle.close()
        except OSError:
            pass

    def write_sample(self, sample: dict[str, Any]) -> None:
        """Append one engine-composed sample and push it into the ring.

        The engine owns the shape of a metrics line -- it is the only component
        that knows the per-camera counters, the disk state and the clock trust
        level -- so this method takes the finished dictionary and does not
        second-guess it.

        Never raises. A sample that cannot be serialised is sanitised (values
        JSON cannot express become ``null``) rather than dropped, because a line
        with a hole in it still carries the rest of the sample.

        The ring keeps an isolated copy rather than the caller's object. The
        engine hands over dictionaries it also publishes on the event socket
        and keeps as ``_last_status``; without the copy, a later in-place edit
        by any of those consumers would silently rewrite recorded history.

        Args:
            sample: The complete metrics record to record.
        """
        stamp = mono_ns()
        try:
            entry = dict(sample)
        except Exception:  # noqa: BLE001 -- a hostile mapping must not break metrics
            _LOG.warning("metrics sample could not be copied; dropping", exc_info=True)
            return

        stored = _isolated(entry)

        try:
            line = _dumps(entry)
        except (KeyboardInterrupt, SystemExit):
            # Shutdown signals belong to the caller; everything else does not.
            raise
        except BaseException as exc:  # noqa: BLE001 -- last line of defence
            # _dumps handles json's own TypeError/ValueError, but serialising a
            # caller-supplied structure runs arbitrary code and walks arbitrary
            # nesting, so the exception surface is not bounded by json's. This
            # is the outermost guard: nothing from the observability path may
            # propagate into the engine's status tick. The ring below still
            # receives the sample.
            _LOG.error("metrics sample serialisation raised %r; writing a failure record", exc)
            line = json.dumps(
                {"error": "metrics sample serialisation failed", "ts_real_ns": real_ns()},
                separators=(",", ":"),
            )

        with self._io_lock:
            self._ring.append((stamp, stored))
            self._trim_ring_locked(stamp)
            handle = self._metrics_fh
            if handle is None:
                return
            try:
                handle.write(line + "\n")
                handle.flush()
                self._samples_written += 1
            except (OSError, ValueError) as exc:
                self._write_errors += 1
                if self._write_errors <= _MAX_WRITE_ERROR_LOGS:
                    _LOG.error("metrics write failed (%d): %s", self._write_errors, exc)

    def _trim_ring_locked(self, now_mono_ns: int) -> None:
        """Drop entries older than the configured window.

        ``deque(maxlen=...)`` already bounds memory; this additionally bounds
        *age*, so a collector whose engine writes faster than the configured
        interval still serves a window of the promised length rather than a few
        seconds of very dense history.
        """
        cutoff = now_mono_ns - self._ring_age_ns
        while self._ring and self._ring[0][0] < cutoff:
            self._ring.popleft()

    # -------------------------------------------------------------- sampling

    def _select_initial_provider(self) -> AnyProvider:
        """Choose the provider to start with, per the documented policy."""
        if self._simulate:
            return FakeProvider()
        if not self._config.tegrastats_enabled:
            # A configured choice, not a fault: no degradation event.
            return SysfsProvider()
        return TegrastatsProvider(
            interval_ms=self._config.tegrastats_interval_ms,
            binary=self._tegrastats_binary,
        )

    def _start_provider(self, provider: AnyProvider) -> None:
        """Start a provider without letting a start-up fault escape.

        Providers record their own start-up failures and report them through
        ``failed``/``failure_reason``; this only guards against one raising
        instead, which would abort :meth:`start` and take a session with it.
        A provider that raised here is still polled, and its own ``failed``
        state -- checked on every :meth:`_sample_once` -- drives the fallback.
        """
        try:
            provider.start()
        except Exception:  # noqa: BLE001 -- provider start must never raise out
            _LOG.warning("metrics provider %s failed to start", provider.name, exc_info=True)

    def _first_sample_deadline_s(self) -> float:
        """Seconds to wait for ``tegrastats`` to produce its first sample."""
        interval_s = self._config.tegrastats_interval_ms / 1000.0
        return max(_FIRST_SAMPLE_MIN_S, _FIRST_SAMPLE_INTERVALS * interval_s)

    async def _await_first_sample(self, provider: TegrastatsProvider) -> bool:
        """Wait for the first parsable ``tegrastats`` line.

        Args:
            provider: The provider being probed.

        Returns:
            True if a snapshot arrived, False if the provider failed or the
            deadline passed.
        """
        deadline = mono_ns() + int(self._first_sample_deadline_s() * 1e9)
        while mono_ns() < deadline:
            if provider.failed:
                return False
            if provider.latest() is not None:
                return True
            await asyncio.sleep(_FIRST_SAMPLE_POLL_S)
        return provider.latest() is not None

    async def _sample_loop(self) -> None:
        """Poll the provider forever at the configured interval.

        Sampling happens in a worker thread: the sysfs path performs a few
        dozen small ``/proc`` and ``/sys`` reads, and a wedged driver must not
        be able to stall the asyncio loop that also drives the control socket
        and the systemd watchdog ping.
        """
        interval = self._config.interval_seconds
        while self._running:
            try:
                await asyncio.sleep(interval)
                await asyncio.to_thread(self._sample_once)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 -- the loop must outlive any fault
                _LOG.warning("metrics sample failed; continuing", exc_info=True)

    def _sample_once(self) -> None:
        """Take one sample, degrading the provider if it has failed."""
        provider = self._provider
        if provider is None:
            return
        try:
            if provider.failed:
                self._degrade(provider.failure_reason or f"{provider.name} provider failed")
                provider = self._provider
                if provider is None:
                    return
            snapshot = provider.latest()
        except Exception as exc:  # noqa: BLE001 -- never let a provider break the loop
            _LOG.warning("metrics provider %s raised while sampling: %r", provider.name, exc)
            return
        if snapshot is not None:
            self._latest = snapshot

    def _degrade(self, reason: str) -> None:
        """Switch to the sysfs provider and report it exactly once.

        Args:
            reason: Human-readable cause, recorded in the event details so an
                operator reading ``events.ndjson`` months later can tell a
                missing binary from a format change from a killed process.
        """
        previous = self._provider
        if isinstance(previous, SysfsProvider):
            return

        previous_name = previous.name if previous is not None else PROVIDER_NONE
        if previous is not None:
            try:
                previous.stop()
            except Exception:  # noqa: BLE001 -- teardown of a broken provider
                _LOG.warning("stopping failed provider %s raised", previous_name, exc_info=True)

        fallback = SysfsProvider()
        self._start_provider(fallback)
        self._provider = fallback

        if self._degraded_event_emitted:
            return
        self._degraded_event_emitted = True
        try:
            self._event_log.emit(
                Category.METRICS_DEGRADED,
                Severity.WARN,
                {
                    "provider": PROVIDER_SYSFS,
                    "reason": reason,
                    "previous_provider": previous_name,
                    "unavailable_fields": ["gpu_util_pct", "encoder_util_pct", "emc_util_pct", "power_mw"],
                },
            )
        except Exception:  # noqa: BLE001 -- even the event log must not break metrics
            _LOG.error("failed to emit metrics.degraded event: %s", reason, exc_info=True)


def _isolated(sample: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``sample`` that shares no mutable structure with it.

    Used on both sides of the ring: on the way in so a later edit by the engine
    cannot rewrite recorded history, and on the way out so a GUI that rewrites
    a series in place cannot corrupt the ring it just read.

    Args:
        sample: The record to copy.

    Returns:
        A deep copy, or a shallow copy if some value refuses to be deep-copied.
        Degrading to a shallow copy keeps the sample; raising would lose it.
    """
    try:
        return copy.deepcopy(sample)
    except Exception:  # noqa: BLE001 -- an uncopyable value must not lose the sample
        _LOG.debug("metrics sample could not be deep-copied; using a shallow copy", exc_info=True)
        return dict(sample)


def _dumps(sample: dict[str, Any]) -> str:
    """Serialise a metrics sample to one JSON line.

    ``NaN``/``Infinity`` are rejected first (they are not valid JSON and would
    break any strict downstream parser); on rejection the sample is sanitised
    and re-serialised so the line is still written.

    Serialisation executes third-party ``__str__`` and walks caller-supplied
    structures, so the exception surface is wider than ``json``'s own
    ``TypeError``/``ValueError`` -- a self-referential sample raises
    ``RecursionError``. Those are caught here as well, and
    :meth:`MetricsCollector.write_sample` keeps one more guard around the call
    so that no serialisation failure can ever reach the engine's status tick.

    Args:
        sample: The record to serialise.

    Returns:
        A single-line JSON object. Falls back to a record *of the failure*
        rather than a fabricated sample, so a hole in ``metrics.jsonl`` is
        visible to whoever reads the file rather than silent.
    """
    try:
        return json.dumps(sample, separators=(",", ":"), allow_nan=False, default=_json_fallback)
    except (TypeError, ValueError, RecursionError):
        pass
    try:
        return json.dumps(
            _sanitize(sample), separators=(",", ":"), allow_nan=False, default=_json_fallback
        )
    except (TypeError, ValueError, RecursionError):
        _LOG.error("metrics sample could not be serialised; writing a placeholder record")
        return json.dumps(
            {"error": "unserialisable metrics sample", "ts_real_ns": real_ns()},
            separators=(",", ":"),
        )


def _json_fallback(value: Any) -> Any:
    """Render a value ``json`` cannot express, matching :mod:`blucap.events`.

    ``str()`` on an arbitrary object runs that object's ``__str__``, which may
    itself raise. A metrics line must never be lost to one bad value, so the
    failure collapses to a marker naming the offending type.
    """
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (set, frozenset)):
        try:
            return sorted(str(item) for item in value)
        except Exception:  # noqa: BLE001 -- a hostile __str__ must not lose the line
            return f"<unrenderable {type(value).__name__}>"
    try:
        return str(value)
    except Exception:  # noqa: BLE001 -- likewise
        return f"<unrenderable {type(value).__name__}>"


#: Depth beyond which a metrics sample is treated as pathological. Bounds
#: :func:`_sanitize` so a self-referential or absurdly nested structure cannot
#: exhaust the C stack on the engine's status tick.
_MAX_SANITIZE_DEPTH: Final[int] = 32


def _sanitize(value: Any, depth: int = 0) -> Any:
    """Recursively replace non-finite floats and unrepresentable keys.

    ``NaN`` means "no measurement" far more often than it means anything else,
    so it becomes ``null`` -- which is how the rest of blucap spells exactly
    that.

    Args:
        value: The value to sanitise.
        depth: Current recursion depth, used to bound the walk.

    Returns:
        A JSON-expressible equivalent. Structure deeper than
        :data:`_MAX_SANITIZE_DEPTH` is replaced by a marker rather than
        followed, which also terminates a cycle.
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if depth >= _MAX_SANITIZE_DEPTH:
        return "<nesting too deep>"
    if isinstance(value, dict):
        return {str(key): _sanitize(item, depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(item, depth + 1) for item in value]
    return value
