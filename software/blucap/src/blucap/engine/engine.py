"""The recording engine orchestrator.

Owns the session lifecycle, both sockets, every camera runtime and all periodic
work. Runs entirely on the asyncio loop; every interaction with GStreamer goes
through :class:`blucap.engine.glib_bridge.GLibBridge`.

Periodic work is split by cadence so that a slow task can never delay a fast
one:

======  ==========================================================
period  work
======  ==========================================================
1 s     sync evaluation, per-second frame-count shortfall check,
        stall watchdogs, health ticks, sidecar flush
2 s     metrics sample, disk/thermal/throttle policy, status frame
5 s     ``WATCHDOG=1`` to systemd
60 s    clock synchronisation probe
======  ==========================================================

The systemd watchdog ping is sent **from the asyncio loop**, which is the point:
if the loop stalls the pings stop, systemd kills the engine, and the next start
detects and closes out the orphaned session. A watchdog fed from a background
thread would keep a wedged engine alive, which is worse than a restart.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import signal
import time
from pathlib import Path
from typing import Any, Final

from blucap.clocks import ClockSyncProbe, mono_ns, real_ns, probe_tsc_offset
from blucap.config import BluCapConfig
from blucap.engine.camera import (
    BusMessage,
    EncodedMessage,
    CameraPipeline,
    CameraRuntime,
    CameraState,
    DropEvent,
    FrameMessage,
    InjectionState,
    SegmentMessage,
    ThumbnailMessage,
)
from blucap.engine.glib_bridge import GLibBridge
from blucap.engine.health import CameraHealth, EngineHealth, HealthState, HealthTransition
from blucap.engine.preflight import PreflightError, assert_no_clamp, run_preflight
from blucap.engine.rpc import ControlServer, EventServer, JsonRpcError
from blucap.engine.sync_monitor import SyncMonitor, SyncState
from blucap.engine.watchdog import DiskWatchdog, StallWatchdog, ThermalWatchdog, ThrottleDetector
from blucap.events import Category, Event, EventLog, Severity
from blucap.manifest import Manifest, SegmentRecord
from blucap.metrics import MetricsCollector
from blucap.platform_info import collect_platform_info
from blucap.sdnotify import SdNotifier
from blucap.sensors.reader import SensorBatch, SensorReader, UbloxDriver, XsensDriver
from blucap.sensors.runtime import GnssRuntime, ImuRuntime, SensorRuntime
from blucap.session import SessionPaths, SessionStore, new_session_id, utc_iso
from blucap.version import SENSOR_HEALTH_SCHEMA_VERSION, METRICS_SCHEMA_VERSION, __version__

__all__ = ["Engine", "EngineState"]

_TICK_1S: Final[float] = 1.0
_STATUS_PERIOD_S: Final[float] = 2.0
_CLOCK_PERIOD_S: Final[float] = 60.0
_THUMBNAIL_POLL_S: Final[float] = 0.2
#: Hard budget for a clean stop. The engine promises exit in under 5 s, and the
#: systemd unit's TimeoutStopSec is set above this with margin. The budget covers
#: EOS, pipeline teardown, manifest and report writing together -- each phase
#: draws from it rather than having its own independent timeout, because six
#: sequential teardowns at 10 s each overran it threefold in testing.
_STOP_BUDGET_S: Final[float] = 3.5

#: CPU utilisation at or above which a reduced clock is treated as throttling
#: rather than as ordinary DVFS idling. Measured on the target rig, a healthy
#: six-camera 1920x1536 recording runs at 31-37 % CPU because NVENC does the
#: encoding, so anything below this is the governor behaving correctly.
_THROTTLE_BUSY_CPU_PCT: Final[float] = 70.0

#: Share of the stop budget spent waiting for EOS to drain through the muxers.
#: Segments are finalised by splitmuxsink on EOS, so this wait is what makes the
#: last segment of a session playable with a full index.
_EOS_WAIT_S: Final[float] = 1.5


class EngineState:
    """Engine lifecycle states, reported by ``status()`` and ``engine.state``."""

    STARTING: Final[str] = "starting"
    IDLE: Final[str] = "idle"
    PREPARING: Final[str] = "preparing"
    RECORDING: Final[str] = "recording"
    STOPPING: Final[str] = "stopping"
    SHUTDOWN: Final[str] = "shutdown"
    FAULTED: Final[str] = "faulted"


class Engine:
    """The blucap recording daemon."""

    def __init__(
        self,
        config: BluCapConfig,
        *,
        simulate: bool = False,
        force: bool = False,
        socket_group: str | None = "blucap",
        inject_drops: dict[str, int] | None = None,
        inject_spread_us: int = 0,
    ) -> None:
        """Create the engine.

        Args:
            config: Validated configuration, read once at start.
            simulate: Run the simulate pipelines on a non-Jetson machine.
            force: Start despite a software baseline mismatch, recording it as a
                WARN incident.
            socket_group: Group that should own the control and event sockets.
            inject_drops: Camera id to "drop one frame in N", for fault
                injection. Exercises the production detection path.
            inject_spread_us: Microseconds of synthetic timestamp skew applied
                to every camera except the first, to drive the sync monitor.
        """
        self.config = config
        self.simulate = simulate
        self.force = force
        self._socket_group = socket_group
        self._inject_drops = dict(inject_drops or {})
        self._inject_spread_us = inject_spread_us

        self.state = EngineState.STARTING
        self.started_mono_ns = mono_ns()

        self.event_log = EventLog(
            engine_log_path=config.runtime.engine_event_log,
            max_bytes=config.runtime.engine_event_log_max_bytes,
            backups=config.runtime.engine_event_log_backups,
            journald_mirror=config.runtime.journald_mirror,
        )
        self.store = SessionStore(config.storage.root)
        self.clock_probe = ClockSyncProbe(interval_s=_CLOCK_PERIOD_S)
        self.metrics = MetricsCollector(config=config.metrics, event_log=self.event_log, simulate=simulate)
        self.notifier = SdNotifier()

        self.bridge: GLibBridge | None = None
        self.control: ControlServer | None = None
        self.events: EventServer | None = None

        self.engine_health = EngineHealth()
        self.disk_watchdog = DiskWatchdog(
            config.storage, expected_bytes_per_second=config.estimated_bytes_per_second()
        )
        self.thermal_watchdog = ThermalWatchdog(config.thermal)
        self.throttle_detector = ThrottleDetector()

        # Session state; all None while idle.
        self.session_id: str | None = None
        self.paths: SessionPaths | None = None
        self.manifest: Manifest | None = None
        self.runtimes: dict[str, CameraRuntime] = {}
        self.pipelines: dict[str, CameraPipeline] = {}
        self.health: dict[str, CameraHealth] = {}
        self.stall_watchdogs: dict[str, StallWatchdog] = {}
        self.sync_monitor: SyncMonitor | None = None
        self.injections: dict[str, InjectionState] = {}
        self.thumbnail_cameras: set[str] = set()
        # Serial sensors are a third kind of stream, kept beside the cameras
        # rather than inside self.runtimes: the GUI and CLI both render
        # status["cameras"] as one row per camera, and an IMU in that map would
        # appear as a camera with no frames.
        self.sensors: dict[str, SensorRuntime] = {}
        self.sensor_readers: dict[str, SensorReader] = {}
        self.sensor_stall_watchdogs: dict[str, StallWatchdog] = {}
        self._sensor_health_handle: Any = None
        self._sensor_link_down: dict[str, int] = {}
        self._gnss_had_fix: dict[str, bool] = {}
        self._sensor_announced: set[str] = set()

        self._tasks: list[asyncio.Task[Any]] = []
        self._stop_event = asyncio.Event()
        self._session_lock = asyncio.Lock()
        self._last_status: dict[str, Any] = {}
        self._shutdown_reason = "signal"
        self._shutdown_requested_mono_ns: int | None = None
        self._preflight_report: dict[str, Any] = {}

    # ------------------------------------------------------------- lifecycle

    async def run(self) -> int:
        """Start the engine, serve until stopped, then shut down cleanly.

        Returns:
            Process exit code: 0 on a clean shutdown, 1 if startup failed.
        """
        try:
            await self._startup()
        except Exception as exc:  # noqa: BLE001 -- report and exit non-zero
            self.state = EngineState.FAULTED
            self._emit(
                Category.ENGINE_ERROR,
                Severity.CRITICAL,
                {"message": f"startup failed: {exc}", "type": type(exc).__name__},
            )
            self.notifier.errno(1)
            with contextlib.suppress(Exception):
                await self._shutdown()
            return 1

        self.notifier.ready(f"blucap {__version__} ready ({'simulate' if self.simulate else 'hardware'})")
        self._set_state(EngineState.IDLE, "startup complete")

        await self._stop_event.wait()
        await self._shutdown()
        return 0

    async def _startup(self) -> None:
        """Bring up the bridge, sockets, metrics and periodic tasks.

        Raises:
            PreflightError: If a fatal preflight check failed.
            OSError: If a socket or the storage root cannot be created.
        """
        loop = asyncio.get_running_loop()

        report, baseline_block = run_preflight(self.config, simulate=self.simulate, force=self.force)
        self._preflight_report = report.to_dict()
        self._baseline_block = baseline_block
        for check in report.checks:
            if not check.passed:
                self._emit(
                    Category.ENGINE_PREFLIGHT,
                    Severity.ERROR if check.fatal else Severity.WARN,
                    {"check": check.name, "outcome": "fail", "summary": check.summary, **check.detail},
                )
        if not report.passed:
            raise PreflightError(report.failure_message())
        if baseline_block.get("forced"):
            self._emit(
                Category.ENGINE_PREFLIGHT,
                Severity.WARN,
                {
                    "check": "baseline",
                    "outcome": "forced_mismatch",
                    "mismatches": baseline_block.get("mismatches"),
                },
            )

        self.store.ensure_root()
        self.config.runtime.runtime_dir.mkdir(parents=True, exist_ok=True)

        self.bridge = GLibBridge(loop)
        self.bridge.start()

        self.events = EventServer(self.config.runtime.event_socket, group=self._socket_group)
        await self.events.start()
        self.event_log.add_listener(self._on_event_emitted)

        self.control = ControlServer(
            self.config.runtime.control_socket, self._rpc_handlers(), group=self._socket_group
        )
        await self.control.start()

        await self.metrics.start()
        self.clock_probe.sample(force=True)

        for signame in (signal.SIGTERM, signal.SIGINT):
            with contextlib.suppress(NotImplementedError):
                loop.add_signal_handler(signame, self._request_shutdown, signame.name)

        await self._recover_orphans()

        self._tasks = [
            asyncio.create_task(self._tick_1s(), name="blucap-tick-1s"),
            asyncio.create_task(self._tick_status(), name="blucap-tick-status"),
            asyncio.create_task(self._tick_watchdog(), name="blucap-tick-watchdog"),
            asyncio.create_task(self._tick_clock(), name="blucap-tick-clock"),
            asyncio.create_task(self._tick_thumbnails(), name="blucap-tick-thumbs"),
        ]

    def _request_shutdown(self, reason: str) -> None:
        """Signal handler: request a clean shutdown."""
        self._shutdown_reason = reason
        self._shutdown_requested_mono_ns = mono_ns()
        self._stop_event.set()

    async def _shutdown(self) -> None:
        """Stop the session, cancel tasks and release every resource."""
        self._set_state(EngineState.STOPPING, self._shutdown_reason)
        self.notifier.stopping("stopping")

        if self.session_id is not None:
            # stop_session manages its own deadline internally. It must NOT be
            # wrapped in wait_for: cancelling it mid-flight aborts the run before
            # the manifest is written, which left a cleanly-terminated session
            # marked complete=false and indistinguishable from a crash.
            try:
                await self.stop_session(
                    reason=f"engine_shutdown:{self._shutdown_reason}", teardown=False
                )
            except Exception as exc:  # noqa: BLE001 -- shutdown must continue regardless
                self._emit(
                    Category.ENGINE_ERROR,
                    Severity.ERROR,
                    {"message": f"session stop during shutdown failed: {exc}"},
                )

        for task in self._tasks:
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()

        with contextlib.suppress(Exception):
            await self.metrics.stop()
        if self.control is not None:
            with contextlib.suppress(Exception):
                await self.control.stop()
        if self.events is not None:
            with contextlib.suppress(Exception):
                await self.events.stop()
        if self.bridge is not None:
            # Short join: the GLib thread is a daemon, so a pipeline still
            # unwinding cannot keep the process alive.
            self.bridge.stop(timeout=1.0)

        if self._shutdown_requested_mono_ns is not None:
            self._emit(
                Category.ENGINE_STATE,
                Severity.INFO,
                {
                    "old": EngineState.STOPPING,
                    "new": EngineState.SHUTDOWN,
                    "cause": self._shutdown_reason,
                    "shutdown_seconds": round(
                        (mono_ns() - self._shutdown_requested_mono_ns) / 1e9, 3
                    ),
                },
            )
        self._set_state(EngineState.SHUTDOWN, self._shutdown_reason)
        self.event_log.close()
        self.notifier.close()

    # ------------------------------------------------------------ orphan recovery

    async def _recover_orphans(self) -> None:
        """Close out sessions abandoned by a crashed or restarted engine.

        A manifest with ``complete: false`` can only mean the engine died mid
        recording. Leaving it ambiguous would let a broken session look like a
        good one, so it is closed out, its unfinalised segments are marked
        failed and a tainted range is recorded.
        """
        from blucap.manifest import close_out_orphan

        for session_id in self.store.find_orphans():
            paths = self.store.paths(session_id)
            try:
                document = close_out_orphan(
                    paths.root, reason="engine_restart", now_real_ns=real_ns(), now_mono_ns=mono_ns()
                )
            except OSError as exc:
                self._emit(
                    Category.ENGINE_ERROR,
                    Severity.ERROR,
                    {"message": f"could not close out orphan session {session_id}: {exc}"},
                )
                continue
            if document is None:
                continue
            self._emit(
                Category.SESSION_STOP,
                Severity.WARN,
                {
                    "start_ns": document.get("started_real_ns"),
                    "end_ns": document.get("ended_real_ns"),
                    "cameras": sorted((document.get("per_camera_totals") or {})),
                    "reason": "engine_restart",
                    "orphan_recovery": document.get("orphan_recovery"),
                },
                session_id=session_id,
            )

    # --------------------------------------------------------------- sessions

    def _probe_tsc_offset(self, selected: list[Any]) -> dict[str, Any] | None:
        """Measure the camera hardware clock against CLOCK_MONOTONIC.

        Best-effort by design: this is provenance, not a gate. A rig that cannot
        be probed still records a session, it just records that the offset is
        unknown rather than inventing one.
        """
        if self.simulate or not self.config.clocks.probe_tsc_offset:
            return None
        for camera in selected:
            device = getattr(camera, "device", None)
            if not device:
                continue
            offset = probe_tsc_offset(device, frames=self.config.clocks.tsc_probe_frames)
            if offset is not None:
                return offset.to_dict()
        return None

    async def start_session(self, note: str | None = None, cameras: list[str] | None = None) -> str:
        """Begin a recording session.

        Args:
            note: Free-text operator note recorded in the manifest.
            cameras: Subset of camera ids to record, or None for all enabled.

        Returns:
            The new session id.

        Raises:
            JsonRpcError: If a session is already running, the camera selection
                is invalid, disk space is insufficient, or a pipeline fails.
        """
        async with self._session_lock:
            if self.session_id is not None:
                raise JsonRpcError(
                    f"a session is already running: {self.session_id}",
                    data={"session_id": self.session_id},
                )

            selected = self.config.enabled_cameras
            if cameras:
                known = {c.id for c in self.config.cameras}
                unknown = [c for c in cameras if c not in known]
                if unknown:
                    raise JsonRpcError(
                        f"unknown camera ids: {unknown}", data={"known": sorted(known)}
                    )
                selected = [c for c in self.config.cameras if c.id in set(cameras)]
            if not selected:
                raise JsonRpcError("no cameras selected")

            _total, _used, free_gb = self.store.disk_usage()
            if free_gb < self.config.storage.min_free_gb:
                raise JsonRpcError(
                    f"refusing to start: {free_gb:.1f} GB free, minimum is "
                    f"{self.config.storage.min_free_gb:.1f} GB",
                    data={"free_gb": round(free_gb, 2), "min_free_gb": self.config.storage.min_free_gb},
                )

            self._set_state(EngineState.PREPARING, "start requested")
            session_id = new_session_id()
            camera_ids = [c.id for c in selected]
            sensor_ids = [s.id for s in self.config.enabled_sensors]
            try:
                paths = self.store.create(session_id, camera_ids, sensor_ids)
            except OSError as exc:
                self._set_state(EngineState.IDLE, "start failed")
                raise JsonRpcError(f"cannot create session directory: {exc}") from exc

            self.session_id = session_id
            self.paths = paths
            self.event_log.attach_session(session_id, paths.events)
            self.metrics.attach_session(paths.metrics)
            self._sync_health_handle = paths.sync_health.open("a", encoding="utf-8")
            if sensor_ids:
                self._sensor_health_handle = paths.sensor_health.open("a", encoding="utf-8")

            clock_state = self.clock_probe.sample(force=True)
            platform = collect_platform_info()
            started_real = real_ns()
            started_mono = mono_ns()

            self.runtimes = {}
            self.pipelines = {}
            self.health = {}
            self.stall_watchdogs = {}
            self.injections = {}
            self.sync_monitor = SyncMonitor(config=self.config.sync, camera_ids=camera_ids)

            camera_map: dict[str, dict[str, Any]] = {}
            for camera in selected:
                camera_map[camera.id] = {
                    "device": camera.device,
                    "role": camera.role,
                    "position": camera.position,
                    "bitrate": camera.bitrate,
                    "width": camera.width,
                    "height": camera.height,
                    "framerate": camera.framerate,
                    "negotiated_caps": None,
                }
                self.runtimes[camera.id] = CameraRuntime(
                    camera, self.config, camera_dir=paths.camera_dir(camera.id)
                )
                self.health[camera.id] = CameraHealth(camera.id, watchdog=self.config.watchdog)
                self.stall_watchdogs[camera.id] = StallWatchdog(
                    camera.id,
                    stall_ms=self.config.watchdog.stall_ms,
                    restart_window_s=self.config.watchdog.restart_window_s,
                    max_restarts=self.config.watchdog.max_restarts_in_window,
                )

            from blucap.engine.pipeline import encoder_profile

            profile = encoder_profile(
                simulate=self.simulate,
                codec=self.config.encoder.codec,
                capture_timestamps=self.config.clocks.capture_timestamps,
            )
            self.manifest = Manifest(
                session_id=session_id,
                session_dir=paths.root,
                mode="simulate" if self.simulate else "hardware",
                note=note,
                config_snapshot=self.config.snapshot(),
                platform_snapshot=platform.to_dict(),
                camera_map=camera_map,
                started_real_ns=started_real,
                started_mono_ns=started_mono,
                clock_at_start=clock_state,
                encoder_snapshot={**self.config.encoder.model_dump(mode="json"), **profile.to_dict()},
            )
            self.manifest.baseline = getattr(self, "_baseline_block", self.manifest.baseline)
            self.manifest.preflight = self._preflight_report
            self.manifest.capture_timestamps = self.config.clocks.capture_timestamps
            # Must run BEFORE the pipelines claim the devices: the probe streams
            # a few frames itself and would fail with EBUSY afterwards.
            self.manifest.tsc_offset_at_start = self._probe_tsc_offset(selected)

            try:
                await self._build_and_start_pipelines(selected)
            except Exception as exc:  # noqa: BLE001 -- unwind a partial start
                await self._teardown_pipelines()
                await self._close_session_files()
                self.session_id = None
                self.paths = None
                self.manifest = None
                self._set_state(EngineState.IDLE, "start failed")
                raise JsonRpcError(f"failed to start capture: {exc}") from exc

            # Sensors start after the cameras are streaming. A sensor that
            # cannot be opened never aborts a session that already has video
            # running unless it was declared required, in which case preflight
            # has already refused to get this far.
            self._start_sensors()
            self.manifest.sensor_map = {
                cfg.id: {
                    "kind": kind,
                    "device": cfg.device,
                    "baudrate": cfg.baudrate,
                    "required": cfg.required,
                    "log_raw": cfg.log_raw,
                    **({"rate_hz": cfg.rate_hz} if kind == "imu" else
                       {"nav_rate_hz": cfg.nav_rate_hz, "dynamic_model": cfg.dynamic_model}),
                }
                for cfg, kind in ((self.config.imu, "imu"), (self.config.gnss, "gnss"))
                if cfg.enabled
            }

            self.manifest.save()
            self._emit(
                Category.SESSION_START,
                Severity.INFO,
                {
                    "start_ns": started_real,
                    "cameras": camera_ids,
                    "note": note,
                    "mode": self.manifest.mode,
                    "clock_trust": str(clock_state.trust),
                },
            )
            self._set_state(EngineState.RECORDING, "session started")
            self.notifier.status(f"recording {session_id} ({len(camera_ids)} cameras)")
            return session_id

    # ---------------------------------------------------------------- sensors

    def _start_sensors(self) -> None:
        """Create a runtime and reader for every enabled serial sensor.

        Never raises. An optional sensor that cannot start is recorded as
        ``sensor.absent`` at WARN and the session continues -- a loose USB plug
        must not cost a drive. A *required* sensor has already been checked by
        preflight, so reaching here with one missing means it vanished in the
        interval since, which is still reported rather than hidden.
        """
        assert self.paths is not None
        self.sensors = {}
        self.sensor_readers = {}
        self.sensor_stall_watchdogs = {}
        self._sensor_link_down = {}
        self._gnss_had_fix = {}
        self._sensor_announced = set()

        loop = asyncio.get_running_loop()
        segment_seconds = self.config.storage.segment_seconds

        for cfg, kind in ((self.config.imu, "imu"), (self.config.gnss, "gnss")):
            if not cfg.enabled:
                continue
            directory = self.paths.sensor_dir(cfg.id)
            if kind == "imu":
                runtime: SensorRuntime = ImuRuntime(
                    sensor_id=cfg.id, directory=directory, segment_seconds=segment_seconds,
                    log_raw=cfg.log_raw, timebase_window=cfg.timebase_window,
                    timebase_min_samples=cfg.timebase_min_samples,
                )
                driver: Any = XsensDriver(
                    rate_hz=cfg.rate_hz,
                    include_magnetometer=cfg.include_magnetometer,
                    include_quaternion=cfg.include_quaternion,
                )
            else:
                runtime = GnssRuntime(
                    sensor_id=cfg.id, directory=directory, segment_seconds=segment_seconds,
                    log_raw=cfg.log_raw, timebase_window=cfg.timebase_window,
                    timebase_min_samples=cfg.timebase_min_samples,
                )
                driver = UbloxDriver(
                    nav_rate_hz=cfg.nav_rate_hz,
                    dynamic_model=cfg.dynamic_model,
                    include_nav_sat=cfg.include_nav_sat,
                    include_raw_observables=cfg.include_raw_observables,
                )

            self.sensors[cfg.id] = runtime
            self.sensor_stall_watchdogs[cfg.id] = StallWatchdog(
                cfg.id,
                stall_ms=cfg.stall_ms,
                restart_window_s=self.config.watchdog.restart_window_s,
                max_restarts=self.config.watchdog.max_restarts_in_window,
            )
            # Seed the stall clock at start. StallWatchdog.poll returns None
            # while last_sample is None, so a sensor that opens and then never
            # emits a single byte would otherwise be silent forever.
            runtime.last_mono_ns = mono_ns()

            reader = SensorReader(
                sensor_id=cfg.id,
                device=cfg.device,
                baudrate=cfg.baudrate,
                driver=driver,
                loop=loop,
                on_batch=self._on_sensor_batch,
                on_fault=lambda reason, sid=cfg.id: self._on_sensor_fault(sid, reason),
            )
            self.sensor_readers[cfg.id] = reader
            reader.start()

    def _on_sensor_batch(self, batch: SensorBatch) -> None:
        """Route one batch to its runtime. Runs on the asyncio loop."""
        runtime = self.sensors.get(batch.sensor_id)
        if runtime is None or self.state != EngineState.RECORDING:
            return
        try:
            runtime.handle(batch)
        except Exception as exc:  # noqa: BLE001 -- recording must survive this
            self._emit(
                Category.ENGINE_ERROR,
                Severity.ERROR,
                {"message": f"sensor {batch.sensor_id} write failed: {exc!r}"},
            )
            return

        watchdog = self.sensor_stall_watchdogs.get(batch.sensor_id)
        if watchdog is not None:
            watchdog.note_frame()

        down_since = self._sensor_link_down.pop(batch.sensor_id, None)
        if down_since is not None:
            self._emit(
                Category.SENSOR_LINK_RESTORED,
                Severity.INFO,
                {
                    "sensor_id": batch.sensor_id,
                    "downtime_ms": round((mono_ns() - down_since) / 1e6, 1),
                    "fit_epoch": runtime.fit.fit_epoch,
                },
            )
            if self.manifest is not None:
                self.manifest.close_tainted_ranges(
                    real_ns=real_ns(), mono_ns=mono_ns(),
                    reason=f"sensor_link_lost:{batch.sensor_id}",
                )

        if isinstance(runtime, GnssRuntime):
            self._track_gnss_fix(runtime)

    def _track_gnss_fix(self, runtime: GnssRuntime) -> None:
        """Emit one event per fix acquisition or loss, never one per sample."""
        fix = runtime.last_fix
        if fix is None:
            return
        has_fix = bool(fix.fix_ok and fix.fix_type in (2, 3, 4))
        had = self._gnss_had_fix.get(runtime.sensor_id)
        if had is not None and had == has_fix:
            return
        self._gnss_had_fix[runtime.sensor_id] = has_fix
        if had is None and not has_fix:
            return
        if has_fix:
            self._emit(
                Category.GNSS_FIX_ACQUIRED, Severity.INFO,
                {"sensor_id": runtime.sensor_id, "fix_type": fix.fix_type,
                 "num_sv": fix.num_sv, "pdop": fix.pdop},
            )
        else:
            self._emit(
                Category.GNSS_FIX_LOST, Severity.WARN,
                {"sensor_id": runtime.sensor_id, "fix_type": fix.fix_type,
                 "num_sv": fix.num_sv, "samples_recorded": runtime.samples_recorded},
            )

    def _on_sensor_fault(self, sensor_id: str, reason: str) -> None:
        """Record a reader-thread fault. Runs on the asyncio loop."""
        runtime = self.sensors.get(sensor_id)
        cfg = self.config.imu if (self.config.imu.enabled and self.config.imu.id == sensor_id) else self.config.gnss

        if reason.startswith("configuration warning:"):
            self._emit(
                Category.SENSOR_CONFIG_MISMATCH, Severity.WARN,
                {"sensor_id": sensor_id, "requested": None, "accepted": reason},
            )
            return

        if sensor_id in self._sensor_link_down:
            return  # already down; one event per episode, not one per retry

        self._sensor_link_down[sensor_id] = mono_ns()
        if runtime is not None:
            # The counter restarts across a device reset, so a fit that spanned
            # the break would produce nonsense that looks precise.
            runtime.new_epoch()

        if reason.startswith("open failed"):
            self._emit(
                Category.SENSOR_ABSENT, Severity.WARN,
                {"sensor_id": sensor_id, "device": cfg.device, "reason": reason,
                 "required": cfg.required},
            )
        else:
            self._emit(
                Category.SENSOR_LINK_LOST, Severity.WARN,
                {"sensor_id": sensor_id, "reason": reason,
                 "samples_recorded": runtime.samples_recorded if runtime else 0},
            )
        if self.manifest is not None:
            self.manifest.open_tainted_range(
                real_ns=real_ns(), mono_ns=mono_ns(),
                reason=f"sensor_link_lost:{sensor_id}", cameras=[],
            )
        self.engine_health.set_system(
            f"sensor:{sensor_id}", HealthState.DEGRADED, {"reason": reason}
        )

    def _tick_sensors(self, now_mono_ns: int) -> None:
        """Per-second sensor work: flush, re-fit, publish, watch for stalls."""
        for sensor_id, runtime in self.sensors.items():
            runtime.flush()
            fit = runtime.evaluate_fit()
            reader = self.sensor_readers.get(sensor_id)

            # Announce the device once the handshake has actually told us what
            # it is. Emitting at spawn time would record identity=None and
            # latency_timer=None for every session, which is worse than silence.
            if reader is not None and reader.device_info is not None and sensor_id not in self._sensor_announced:
                self._sensor_announced.add(sensor_id)
                info = reader.device_info
                self._emit(
                    Category.SENSOR_STARTED, Severity.INFO,
                    {"sensor_id": sensor_id,
                     "device": info.identity.get("product_code") or "unknown",
                     "identity": info.identity,
                     "latency_timer_ms": info.latency_timer_ms},
                )
                if info.warnings:
                    self._emit(
                        Category.SENSOR_CONFIG_MISMATCH, Severity.WARN,
                        {"sensor_id": sensor_id, "requested": info.requested,
                         "accepted": info.accepted},
                    )

            if self._sensor_health_handle is not None:
                import json

                record = {
                    "schema_version": SENSOR_HEALTH_SCHEMA_VERSION,
                    "ts_mono_ns": now_mono_ns,
                    "ts_real_ns": real_ns(),
                    "session_id": self.session_id,
                    "sensor_id": sensor_id,
                    "samples": runtime.samples_recorded,
                    "rate_hz": runtime.rate_hz(now_mono_ns),
                    "counter_gaps": runtime.counter_gaps,
                    "counter_wraps": runtime.counter_wraps,
                    "parse_errors": runtime.parse_errors,
                    "framer": reader.framer_stats if reader else {},
                    "dropped_batches": reader.dropped_batches if reader else 0,
                    "time_fit": fit.to_dict(),
                }
                with contextlib.suppress(OSError):
                    self._sensor_health_handle.write(
                        json.dumps(record, separators=(",", ":"), default=str) + "\n"
                    )
                    self._sensor_health_handle.flush()

            watchdog = self.sensor_stall_watchdogs.get(sensor_id)
            if watchdog is not None and sensor_id not in self._sensor_link_down:
                decision = watchdog.poll(
                    now_mono_ns=now_mono_ns, last_frame_mono_ns=runtime.last_mono_ns
                )
                if decision is not None:
                    self._emit(
                        Category.SENSOR_STALL, Severity.WARN,
                        {"sensor_id": sensor_id,
                         "ms_since_last_sample": decision.ms_since_last_frame,
                         "action": decision.action,
                         "restart_count": decision.restart_count},
                    )
                    self.engine_health.set_system(
                        f"sensor:{sensor_id}", HealthState.DEGRADED,
                        {"stalled_ms": decision.ms_since_last_frame},
                    )
            elif sensor_id not in self._sensor_link_down:
                self.engine_health.set_system(
                    f"sensor:{sensor_id}", HealthState.OK,
                    {"samples": runtime.samples_recorded,
                     "converged": fit.converged},
                )

    async def _stop_sensors(self) -> None:
        """Stop reader threads and close writers. Never raises."""
        for reader in self.sensor_readers.values():
            with contextlib.suppress(Exception):
                reader.stop(timeout=0.3)
        for runtime in self.sensors.values():
            with contextlib.suppress(Exception):
                runtime.flush()
                runtime.close()
        for sensor_id in list(self.sensors):
            self.engine_health.clear_system(f"sensor:{sensor_id}")
        self.sensor_readers = {}
        self.sensors = {}
        self.sensor_stall_watchdogs = {}
        if self._sensor_health_handle is not None:
            with contextlib.suppress(OSError):
                self._sensor_health_handle.close()
            self._sensor_health_handle = None

    async def _build_and_start_pipelines(self, selected: list[Any]) -> None:
        """Build and start every camera pipeline, then verify negotiated caps.

        Raises:
            RuntimeError: If a pipeline fails to build or reach PLAYING, or if a
                driver clamped the requested resolution.
        """
        assert self.bridge is not None and self.paths is not None and self.manifest is not None

        for camera in selected:
            injection = InjectionState(
                drop_one_in=self._inject_drops.get(camera.id, 0),
                spread_us=self._inject_spread_us if camera.id != selected[0].id else 0,
            )
            self.injections[camera.id] = injection
            pipeline = CameraPipeline(
                camera,
                self.config,
                self.bridge,
                location_pattern=self.paths.segment_pattern(camera.id),
                simulate=self.simulate,
                on_frame=self._on_frame,
                on_bus=self._on_bus,
                on_segment=self._on_segment,
                on_encoded=self._on_encoded,
                on_thumbnail=self._on_thumbnail,
            )
            pipeline.injection = injection
            self.pipelines[camera.id] = pipeline
            await self.bridge.call(pipeline.build, timeout=20.0)

        # Pin every camera to the same clock so their PTS share one timebase.
        # NOTE: only the *clock* is shared, not the base time. Forcing a common
        # base time was tried and rejected: a base time even slightly in the
        # future makes live sources wait on a negative running time and preroll
        # never completes, which hung session start. Cameras remain individually
        # based, and inter-camera alignment is established by the hardware
        # trigger and measured -- not asserted -- by the sync monitor.
        shared_clock = await self.bridge.call(self._shared_clock, timeout=5.0)
        for camera in selected:
            await self.bridge.call(self.pipelines[camera.id].apply_shared_clock, shared_clock, timeout=5.0)

        # Start every camera concurrently. Starting them one at a time would
        # make each camera's capture begin only after the previous pipeline had
        # finished prerolling -- with six 1920x1536 encoders that is seconds of
        # skew between the first and last camera, and the first camera would
        # record several seconds the last one never saw.
        # Phase 1: ask every pipeline to go PLAYING. request_state returns
        # immediately, so all cameras transition at the same time on their own
        # GStreamer threads instead of one after another.
        pending: list[str] = []
        for camera in selected:
            result = await self.bridge.call(
                self.pipelines[camera.id].request_state, "playing", timeout=10.0
            )
            if result in ("failure", "GST_STATE_CHANGE_FAILURE"):
                raise RuntimeError(f"camera {camera.id}: pipeline rejected the PLAYING transition")
            # A live source pipeline returns NO_PREROLL, not ASYNC: it is already
            # in its target state and there is nothing to wait for. Calling
            # get_state() on it would simply block for the whole timeout.
            if result == "async":
                pending.append(camera.id)
            else:
                self.runtimes[camera.id].state = CameraState.RUNNING

        # Phase 2: collect only the genuinely asynchronous transitions. They
        # have been running concurrently, so the wait is the slowest camera
        # rather than the sum of all of them.
        for camera_id in pending:
            result = await self.bridge.call(
                self.pipelines[camera_id].await_state, 20_000_000_000, timeout=30.0
            )
            if result in ("failure", "GST_STATE_CHANGE_FAILURE"):
                raise RuntimeError(f"camera {camera_id}: pipeline failed to reach PLAYING")
            self.runtimes[camera_id].state = CameraState.RUNNING

        # Caps are only meaningful once data is flowing; give the slowest camera
        # a moment to negotiate before asserting no clamp occurred.
        await asyncio.sleep(0.5)
        for camera in selected:
            pipeline = self.pipelines[camera.id]
            caps = await self.bridge.call(lambda p=pipeline: p.negotiated_caps, timeout=5.0)
            runtime = self.runtimes[camera.id]
            runtime.negotiated_caps = caps
            self.manifest.camera_map[camera.id]["negotiated_caps"] = caps
            self._emit(
                Category.CAMERA_STARTED,
                Severity.INFO,
                {"device": camera.device, "negotiated_caps": caps, "pipeline": pipeline.description},
                camera_id=camera.id,
            )
            if not self.simulate:
                clamp = assert_no_clamp(camera, caps)
                if not clamp.passed:
                    raise RuntimeError(f"camera {camera.id}: {clamp.summary}")

    def _shared_clock(self) -> Any:
        """Return the ``Gst.Clock`` every camera pipeline will use.

        Runs on the GLib thread. Sharing one clock object across all pipelines
        guarantees they measure time against the same source, which is what
        makes their PTS values comparable at all.

        Returns:
            The shared ``Gst.SystemClock``.
        """
        assert self.bridge is not None
        return self.bridge.gst.SystemClock.obtain()

    async def stop_session(self, reason: str = "api", *, teardown: bool = True) -> dict[str, Any]:
        """Stop the active session cleanly and finalise every artefact.

        Sends EOS to every pipeline so ``splitmuxsink`` finalises its current
        segment, waits for it, flushes sidecars, writes the manifest and the
        sync report, and returns a summary.

        Args:
            reason: Why the session is stopping, recorded in the manifest.
            teardown: Release the GStreamer pipelines afterwards. Set False only
                when the process is exiting anyway, where the teardown is pure
                latency -- see the comment at the call site.

        Returns:
            The session summary.

        Raises:
            JsonRpcError: If no session is running.
        """
        if self.session_id is None:
            raise JsonRpcError("no session is running")

        self._set_state(EngineState.STOPPING, reason)
        session_id = self.session_id
        assert self.manifest is not None and self.paths is not None

        # The whole stop must fit inside _STOP_BUDGET_S so the process exits well
        # within the unit's TimeoutStopSec. The budget is divided explicitly
        # rather than letting each phase use its own generous timeout: six
        # sequential pipeline teardowns at 10 s each took 13.5 s in testing.
        deadline = time.monotonic() + _STOP_BUDGET_S

        def _remaining(minimum: float = 0.2) -> float:
            """Seconds left in the stop budget, never below ``minimum``."""
            return max(deadline - time.monotonic(), minimum)

        # EOS to every pipeline so each muxer finalises its current segment.
        # Requests are issued to all cameras before waiting on any of them.
        if self.bridge is not None:
            for pipeline in self.pipelines.values():
                with contextlib.suppress(Exception):
                    await self.bridge.call(pipeline.send_eos, timeout=min(1.0, _remaining()))
            eos_deadline = time.monotonic() + min(_EOS_WAIT_S, _remaining())
            while time.monotonic() < eos_deadline:
                await asyncio.sleep(0.05)
                if all(rt.state != CameraState.RUNNING for rt in self.runtimes.values()):
                    break

        if teardown:
            await self._teardown_pipelines(timeout=_remaining(0.5))
        else:
            # Process exit: skip the graceful teardown. set_state(NULL) blocks
            # the GLib thread, and because every call is marshalled onto that one
            # thread the six teardowns serialise no matter how they are awaited
            # -- measured at ~8 s, which alone blew the 5 s stop budget. The data
            # is already safe at this point: EOS has drained and every segment is
            # finalised. The remaining GStreamer resources are reclaimed by the
            # kernel when the process exits, which is exactly as thorough and
            # takes no time at all.
            for camera_id, runtime in self.runtimes.items():
                if runtime.state != CameraState.DISABLED:
                    runtime.state = CameraState.STOPPED

        # Sensors stop here, after the pipelines have drained and before the
        # permanent record is written. The reader threads are daemons with a
        # bounded join, so a wedged device cannot eat the stop budget.
        if self.manifest is not None:
            for sid, rt in self.sensors.items():
                reader = self.sensor_readers.get(sid)
                info = reader.device_info if reader else None
                self.manifest.sensor_totals[sid] = {
                    "samples_recorded": rt.samples_recorded,
                    "counter_gaps": rt.counter_gaps,
                    "counter_wraps": rt.counter_wraps,
                    "parse_errors": rt.parse_errors,
                    "first_mono_ns": rt.first_mono_ns,
                    "last_mono_ns": rt.last_mono_ns,
                    "fit_epochs": rt.fit.fit_epoch + 1,
                    "final_time_fit": rt.last_fit.to_dict() if rt.last_fit else None,
                    "framer": reader.framer_stats if reader else {},
                    "dropped_batches": reader.dropped_batches if reader else 0,
                    "reconnects": reader.reconnects if reader else 0,
                    "device": info.to_dict() if info else None,
                }
        await self._stop_sensors()

        # Everything from here writes the session's permanent record. It runs
        # under try/finally so that a failure while flushing one camera's sidecar
        # can never prevent the manifest from being marked complete -- a session
        # left complete=false is indistinguishable from a crashed one, and would
        # be closed out as an orphan by the next engine start.
        now_real, now_mono = real_ns(), mono_ns()
        try:
            for runtime in self.runtimes.values():
                try:
                    for record in runtime.close():
                        with contextlib.suppress(OSError):
                            runtime.sidecar.write(record)
                    runtime.sidecar.close()
                except OSError as exc:
                    self._emit(
                        Category.ENGINE_ERROR,
                        Severity.ERROR,
                        {"message": f"could not flush sidecar for {runtime.camera.id}: {exc}"},
                        camera_id=runtime.camera.id,
                    )

            self._refresh_totals()

            for segment in self.manifest.segments:
                if segment.closed_real_ns is None:
                    segment.closed_real_ns = now_real
                    segment.closed_mono_ns = now_mono
                path = self.paths.root / segment.path
                with contextlib.suppress(OSError):
                    segment.bytes = path.stat().st_size
        finally:
            # Pipelines are down by now, so the devices are free to probe again.
            # Differencing this against tsc_offset_at_start is what shows whether
            # the camera clock and CLOCK_MONOTONIC drifted across the session --
            # CLOCK_MONOTONIC is NTP-slewed and the TSC is not.
            self.manifest.tsc_offset_at_stop = self._probe_tsc_offset(
                [runtime.camera for runtime in self.runtimes.values()]
            )
            self.manifest.close_tainted_ranges(real_ns=now_real, mono_ns=now_mono)
            self.manifest.ended_real_ns = now_real
            self.manifest.ended_mono_ns = now_mono
            self.manifest.stop_reason = reason
            self.manifest.save()

        self._emit(
            Category.SESSION_STOP,
            Severity.INFO,
            {
                "start_ns": self.manifest.started_real_ns,
                "end_ns": now_real,
                "cameras": sorted(self.manifest.totals),
                "reason": reason,
            },
        )

        summary = self._session_summary()

        # The sync report is written after the stop event so that it can include it.
        try:
            from blucap.reports.verify import verify_session, write_sync_report

            report = verify_session(self.paths.root)
            write_sync_report(self.paths.sync_report, report)
            summary["verdict"] = report.get("verdict", summary.get("verdict"))
        except Exception as exc:  # noqa: BLE001 -- a report failure must not lose the session
            self._emit(
                Category.ENGINE_ERROR,
                Severity.ERROR,
                {"message": f"could not write sync_report.json: {exc}"},
            )

        await self._close_session_files()
        self.session_id = None
        self.paths = None
        self.manifest = None
        self.runtimes = {}
        self.pipelines = {}
        self.health = {}
        self.stall_watchdogs = {}
        self.sync_monitor = None
        self.thumbnail_cameras.clear()
        self.engine_health = EngineHealth()
        self._set_state(EngineState.IDLE, f"session {session_id} stopped")
        self.notifier.status("idle")
        return summary

    async def _teardown_pipelines(self, *, timeout: float = 10.0) -> None:
        """Set every pipeline to NULL and release GStreamer resources.

        All six teardowns are issued concurrently and share one timeout. Doing
        them one at a time, each with its own generous timeout, made a clean stop
        take 13.5 s against a 5 s budget -- the pipelines are independent and
        there is no reason to serialise them.

        A teardown that does not finish in time is left to the GLib thread; the
        thread is a daemon and process exit will reclaim it, which is preferable
        to blocking shutdown on a wedged ``v4l2src``.

        Args:
            timeout: Total seconds allowed for all pipelines together.
        """
        if self.bridge is None:
            return
        per_call = max(timeout, 0.5)
        results = await asyncio.gather(
            *(
                self.bridge.call(pipeline.teardown, timeout=per_call)
                for pipeline in self.pipelines.values()
            ),
            return_exceptions=True,
        )
        stuck = [
            camera_id
            for camera_id, outcome in zip(self.pipelines, results)
            if isinstance(outcome, BaseException)
        ]
        if stuck:
            self._emit(
                Category.ENGINE_ERROR,
                Severity.WARN,
                {
                    "message": (
                        f"pipeline teardown did not complete within {per_call:.1f} s for "
                        f"{stuck}; continuing shutdown"
                    )
                },
            )
        for camera_id in self.pipelines:
            runtime = self.runtimes.get(camera_id)
            if runtime is not None and runtime.state != CameraState.DISABLED:
                runtime.state = CameraState.STOPPED

    async def _close_session_files(self) -> None:
        """Detach per-session sinks."""
        self.event_log.detach_session()
        self.metrics.detach_session()
        handle = getattr(self, "_sync_health_handle", None)
        if handle is not None:
            with contextlib.suppress(OSError):
                handle.flush()
                handle.close()
            self._sync_health_handle = None

    def _session_summary(self) -> dict[str, Any]:
        """Build the summary returned by ``stop()``."""
        if self.manifest is None:
            return {}
        document = self.manifest.to_dict()
        return {
            "session_id": self.manifest.session_id,
            "path": str(self.manifest.session_dir),
            "started_real_ns": self.manifest.started_real_ns,
            "ended_real_ns": self.manifest.ended_real_ns,
            "started_iso": utc_iso(self.manifest.started_real_ns),
            "ended_iso": utc_iso(self.manifest.ended_real_ns),
            "duration_s": (
                (self.manifest.ended_mono_ns - self.manifest.started_mono_ns) / 1e9
                if self.manifest.ended_mono_ns
                else None
            ),
            "mode": self.manifest.mode,
            "stop_reason": self.manifest.stop_reason,
            "verdict": document["verdict"],
            "segments": len(self.manifest.segments),
            "per_camera_totals": {k: v.to_dict() for k, v in self.manifest.totals.items()},
            "tainted_ranges": [r.to_dict() for r in self.manifest.tainted_ranges],
            "incidents": len(self.manifest.incidents),
        }

    # --------------------------------------------------- GStreamer callbacks

    def _on_frame(self, message: FrameMessage) -> None:
        """Handle one frame observation. Runs on the asyncio loop."""
        runtime = self.runtimes.get(message.camera_id)
        if runtime is None:
            return
        try:
            records, drop = runtime.observe_frame(message)
            for record in records:
                runtime.sidecar.write(record)
            if self.sync_monitor is not None:
                # The sync monitor needs an index that *gaps* when a frame is
                # lost, so that an inter-frame delta spanning a dropped frame is
                # rejected instead of reading as the trigger halving its rate.
                # ``frames_recorded`` counts delivered frames and therefore never
                # gaps; the v4l2 sequence does. Fall back to the dense counter
                # only when the driver did not populate ``GstBuffer.offset``,
                # because a constant would disable the period measurement.
                index = (
                    message.v4l2_sequence
                    if message.v4l2_sequence >= 0
                    else runtime.frames_recorded
                )
                self.sync_monitor.add_frame(message.camera_id, message.mono_ns, index)
            watchdog = self.stall_watchdogs.get(message.camera_id)
            if watchdog is not None:
                watchdog.note_frame()
            health = self.health.get(message.camera_id)
            if health is not None:
                health.on_frame(message.mono_ns)
            if drop is not None:
                self._report_drop(drop)
        except OSError as exc:
            self._emit(
                Category.ENGINE_ERROR,
                Severity.ERROR,
                {"message": f"sidecar write failed for {message.camera_id}: {exc}"},
                camera_id=message.camera_id,
            )
        except Exception as exc:  # noqa: BLE001 -- never let telemetry kill the loop
            self._emit(
                Category.ENGINE_ERROR,
                Severity.ERROR,
                {"message": f"frame handling failed for {message.camera_id}: {exc}"},
                camera_id=message.camera_id,
            )

    def _report_drop(self, drop: DropEvent) -> None:
        """Emit a frame-drop event and feed the health machine."""
        details = {
            "expected_seq": drop.expected_seq,
            "got_seq": drop.got_seq,
            "gap_size": drop.gap_size,
            "frame_idx": drop.frame_idx,
            "segment": drop.segment,
            "running_drop_total": drop.running_drop_total,
            "source": drop.source,
            "startup_settling": drop.startup_settling,
        }
        # Startup gaps are a deterministic GMSL link-lock artefact. They are
        # still recorded in full, but at INFO and outside the verdict maths, so
        # that a real mid-session drop is not lost in the noise.
        severity = Severity.INFO if drop.startup_settling else Severity.WARN
        self._emit(Category.CAMERA_FRAME_DROP, severity, details, camera_id=drop.camera_id)
        if drop.startup_settling:
            return
        health = self.health.get(drop.camera_id)
        if health is not None:
            self._apply_transition(health.on_drops(drop.gap_size, drop.mono_ns))
        if self.manifest is not None:
            segment = self.manifest.find_segment(drop.camera_id, drop.segment or 0)
            if segment is not None:
                segment.drops += drop.gap_size

    def _on_encoded(self, message: EncodedMessage) -> None:
        """Handle an encoded-frame count from the parser probe."""
        runtime = self.runtimes.get(message.camera_id)
        if runtime is None:
            return
        try:
            drop = runtime.observe_encoded(message)
        except Exception:  # noqa: BLE001 -- accounting must never break the loop
            return
        if drop is not None:
            self._report_drop(drop)

    def _on_bus(self, message: BusMessage) -> None:
        """Handle a GStreamer bus message. Runs on the asyncio loop."""
        runtime = self.runtimes.get(message.camera_id)
        if message.kind == "error":
            self._emit(
                Category.CAMERA_PIPELINE_ERROR,
                Severity.ERROR,
                {
                    "source": message.source,
                    "code": message.code,
                    "message": message.message,
                    "debug": message.debug,
                },
                camera_id=message.camera_id,
            )
            health = self.health.get(message.camera_id)
            if health is not None:
                self._apply_transition(health.on_pipeline_error(message.mono_ns))
            if runtime is not None:
                runtime.state = CameraState.ERROR
            asyncio.create_task(self._restart_camera(message.camera_id, "pipeline_error"))
        elif message.kind == "warning":
            # "Signal lost" from v4l2src is expected while the GMSL link locks at
            # stream start; it is recorded but is not a fault on its own.
            self._emit(
                Category.CAMERA_PIPELINE_WARNING,
                Severity.WARN,
                {"source": message.source, "message": message.message, "debug": message.debug},
                camera_id=message.camera_id,
            )
        elif message.kind == "eos":
            if runtime is not None and runtime.state == CameraState.RUNNING:
                runtime.state = CameraState.STOPPED
        elif message.kind == "state" and runtime is not None and message.debug:
            runtime.negotiated_caps = message.debug

    def _on_segment(self, message: SegmentMessage) -> None:
        """Handle a splitmuxsink fragment transition."""
        if self.manifest is None or self.paths is None:
            return
        runtime = self.runtimes.get(message.camera_id)
        if runtime is None or message.segment_index is None:
            return

        if message.kind == "opened":
            for record in runtime.assembler.on_segment_opened(
                message.segment_index, message.running_time_ns
            ):
                with contextlib.suppress(OSError):
                    runtime.sidecar.write(record)
            segment = SegmentRecord(
                camera_id=message.camera_id,
                index=message.segment_index,
                path=self.paths.relative(self.paths.segment_path(message.camera_id, message.segment_index)),
                sidecar=self.paths.relative(runtime.sidecar.path_for(message.segment_index)),
                opened_real_ns=message.real_ns,
                opened_mono_ns=message.mono_ns,
                first_frame_idx=runtime.frames_recorded,
            )
            self.manifest.add_segment(segment)
            self._emit(
                Category.SESSION_SEGMENT,
                Severity.DEBUG,
                {"camera_id": message.camera_id, "segment": message.segment_index, "path": segment.path},
                camera_id=message.camera_id,
            )
        else:
            segment = self.manifest.find_segment(message.camera_id, message.segment_index)
            if segment is not None:
                segment.closed_real_ns = message.real_ns
                segment.closed_mono_ns = message.mono_ns
                path = self.paths.root / segment.path
                with contextlib.suppress(OSError):
                    segment.bytes = path.stat().st_size
            # Refresh the running totals before persisting. Totals used to be
            # computed only in stop_session(), so an engine killed mid-session
            # left a manifest claiming zero frames for every camera while the
            # sidecars held thousands -- which verify correctly flagged as a
            # manifest/sidecar disagreement, but which was really just missing
            # bookkeeping. Updating here costs one pass per segment rollover and
            # bounds the loss from a crash to a single segment.
            self._refresh_totals()
            # Persist on every rollover so a power cut leaves a manifest that
            # describes everything up to the last completed segment.
            with contextlib.suppress(OSError):
                self.manifest.save()

    def _refresh_totals(self) -> None:
        """Copy live per-camera counters into the manifest totals.

        Called on every segment rollover and again at stop, so the manifest on
        disk always describes what had actually been recorded as of the last
        completed segment.
        """
        if self.manifest is None:
            return
        for camera_id, runtime in self.runtimes.items():
            totals = self.manifest.totals.get(camera_id)
            if totals is None:
                continue
            totals.frames_recorded = runtime.frames_recorded
            totals.drops_seq_gap = runtime.drops_seq_gap
            totals.drops_count_shortfall = runtime.drops_count_shortfall
            totals.drops_encoder_backlog = runtime.drops_encoder_backlog
            totals.frames_encoded = runtime.frames_encoded
            totals.restarts = runtime.restarts
            totals.disabled = runtime.state == CameraState.DISABLED
            totals.disabled_reason = runtime.disabled_reason
            totals.first_frame_mono_ns = runtime.first_frame_mono_ns
            totals.last_frame_mono_ns = runtime.last_frame_mono_ns
            health = self.health.get(camera_id)
            if health is not None:
                totals.final_health = str(health.state)

    def _on_thumbnail(self, message: ThumbnailMessage) -> None:
        """Forward a preview frame to event-socket subscribers."""
        if self.events is None or message.camera_id not in self.thumbnail_cameras:
            return
        self.events.publish_thumbnail(
            message.camera_id,
            base64.b64encode(message.jpeg).decode("ascii"),
            message.mono_ns,
            message.real_ns,
        )

    def _on_event_emitted(self, event: Event) -> None:
        """Event log listener: fan out and record incidents in the manifest."""
        if self.events is not None:
            self.events.publish_event(event)
        if self.manifest is not None:
            self.manifest.record_incident(event)

    # ------------------------------------------------------------- periodics

    async def _tick_1s(self) -> None:
        """Per-second work: sync, shortfall, stalls, health, sidecar flush."""
        while True:
            try:
                await asyncio.sleep(_TICK_1S)
                # Only account while actually recording. During STOPPING the
                # pipelines are draining after EOS, so frames legitimately stop
                # arriving; continuing to accrue an expected-frame deficit there
                # would manufacture drops that never happened.
                if self.session_id is None or self.state != EngineState.RECORDING:
                    continue
                now = mono_ns()
                self._evaluate_sync(now)
                for runtime in list(self.runtimes.values()):
                    drop = runtime.check_count_shortfall(now)
                    if drop is not None:
                        self._report_drop(drop)
                    runtime.sidecar.flush(now_mono_ns=now)
                self._tick_sensors(now)
                self._check_stalls(now)
                for camera_id, health in list(self.health.items()):
                    self._apply_transition(health.tick(now))
                    self.engine_health.set_camera(camera_id, health.state)
                self._apply_transition(self.engine_health.poll(now))
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._emit(Category.ENGINE_ERROR, Severity.ERROR, {"message": f"1 s tick failed: {exc}"})

    def _evaluate_sync(self, now_mono_ns: int) -> None:
        """Run the sync monitor and act on its verdict."""
        if self.sync_monitor is None or self.manifest is None:
            return
        tick = self.sync_monitor.evaluate(now_mono_ns)
        self._last_sync_tick = tick

        handle = getattr(self, "_sync_health_handle", None)
        if handle is not None:
            import json

            with contextlib.suppress(OSError):
                handle.write(json.dumps(tick.to_dict(), separators=(",", ":"), default=str) + "\n")
                handle.flush()

        worst = tick.worst_slot
        if tick.state_changed:
            if tick.state == SyncState.FAIL:
                self._emit(
                    Category.SYNC_SPREAD_FAIL,
                    Severity.ERROR,
                    {
                        "slot_mono_ns": worst.slot_mono_ns if worst else now_mono_ns,
                        "spread_us": tick.max_spread_us,
                        "per_camera_ts": worst.per_camera_ts if worst else {},
                    },
                )
                self.manifest.open_tainted_range(
                    real_ns=real_ns(),
                    mono_ns=now_mono_ns,
                    reason="sync_spread_fail",
                    cameras=tick.cameras_reporting,
                )
                for health in self.health.values():
                    self._apply_transition(health.on_sync_state(True, now_mono_ns))
            elif tick.state == SyncState.WARN:
                self._emit(
                    Category.SYNC_SPREAD_WARN,
                    Severity.WARN,
                    {
                        "slot_mono_ns": worst.slot_mono_ns if worst else now_mono_ns,
                        "spread_us": tick.max_spread_us,
                        "per_camera_ts": worst.per_camera_ts if worst else {},
                    },
                )
            else:
                closed = self.manifest.close_tainted_ranges(
                    real_ns=real_ns(), mono_ns=now_mono_ns, reason="sync_spread_fail"
                )
                self._emit(
                    Category.SYNC_SPREAD_RECOVERED,
                    Severity.INFO,
                    {
                        "slot_mono_ns": worst.slot_mono_ns if worst else now_mono_ns,
                        "spread_us": tick.max_spread_us,
                        "recovered_after_s": tick.recovered_after_s,
                    },
                )
                for rng in closed:
                    self._emit(
                        Category.SESSION_TAINTED_RANGE,
                        Severity.WARN,
                        {
                            "start_ns": rng.start_real_ns,
                            "end_ns": rng.end_real_ns,
                            "reason": rng.reason,
                            "cameras": rng.cameras,
                        },
                    )
                for health in self.health.values():
                    self._apply_transition(health.on_sync_state(False, now_mono_ns))

        if tick.trigger_anomaly is not None:
            anomaly = tick.trigger_anomaly
            self._emit(
                Category.SYNC_TRIGGER_ANOMALY,
                Severity.WARN,
                {
                    "expected_period_us": anomaly.expected_period_us,
                    "observed_period_us": anomaly.observed_period_us,
                    "deviation_ppm": anomaly.deviation_ppm,
                    "sustained_s": anomaly.sustained_s,
                },
                camera_id=anomaly.camera_id,
            )

    def _check_stalls(self, now_mono_ns: int) -> None:
        """Poll every stall watchdog and act on its decision."""
        for camera_id, watchdog in list(self.stall_watchdogs.items()):
            runtime = self.runtimes.get(camera_id)
            if runtime is None or runtime.state not in (CameraState.RUNNING,):
                continue
            decision = watchdog.poll(now_mono_ns=now_mono_ns, last_frame_mono_ns=runtime.last_frame_mono_ns)
            if decision is None:
                continue
            self._emit(Category.CAMERA_STALL, Severity.ERROR, decision.to_dict(), camera_id=camera_id)
            health = self.health.get(camera_id)
            if health is not None:
                self._apply_transition(health.on_stall(decision.ms_since_last_frame, now_mono_ns))
            if decision.action == "restart":
                asyncio.create_task(self._restart_camera(camera_id, "stall"))
            else:
                asyncio.create_task(self._disable_camera(camera_id, "repeated_stall"))

    async def _restart_camera(self, camera_id: str, reason: str) -> None:
        """Restart one camera's pipeline without disturbing the others."""
        pipeline = self.pipelines.get(camera_id)
        runtime = self.runtimes.get(camera_id)
        if pipeline is None or runtime is None or self.bridge is None:
            return
        if runtime.state in (CameraState.DISABLED, CameraState.RESTARTING):
            return
        runtime.state = CameraState.RESTARTING
        began = mono_ns()
        outcome = "failed"
        try:
            await self.bridge.call(pipeline.set_state, "null", timeout=10.0)
            await asyncio.sleep(0.2)
            result = await self.bridge.call(pipeline.set_state, "playing", timeout=20.0)
            if result not in ("failure", "GST_STATE_CHANGE_FAILURE"):
                outcome = "recovered"
                runtime.state = CameraState.RUNNING
        except Exception:  # noqa: BLE001 -- the outcome is reported below
            outcome = "failed"
        downtime_ms = (mono_ns() - began) / 1e6
        runtime.restarts += 1
        self._emit(
            Category.CAMERA_RESTART,
            Severity.WARN if outcome == "recovered" else Severity.ERROR,
            {"outcome": outcome, "downtime_ms": round(downtime_ms, 1), "reason": reason},
            camera_id=camera_id,
        )
        health = self.health.get(camera_id)
        if health is not None:
            self._apply_transition(health.on_restart(outcome, mono_ns()))
        if outcome != "recovered":
            await self._disable_camera(camera_id, f"restart_failed:{reason}")

    async def _disable_camera(self, camera_id: str, reason: str) -> None:
        """Disable a camera and continue the session in a DEGRADED state."""
        runtime = self.runtimes.get(camera_id)
        pipeline = self.pipelines.get(camera_id)
        if runtime is None or runtime.state == CameraState.DISABLED:
            return
        runtime.state = CameraState.DISABLED
        runtime.disabled_reason = reason
        if pipeline is not None and self.bridge is not None:
            with contextlib.suppress(Exception):
                await self.bridge.call(pipeline.set_state, "null", timeout=10.0)
        if self.sync_monitor is not None:
            active = [
                cid for cid, rt in self.runtimes.items() if rt.state not in (CameraState.DISABLED,)
            ]
            self.sync_monitor.set_active_cameras(active)
        self._emit(
            Category.CAMERA_DISABLED,
            Severity.CRITICAL,
            {"reason": reason, "total_frames_recorded": runtime.frames_recorded},
            camera_id=camera_id,
        )
        health = self.health.get(camera_id)
        if health is not None:
            self._apply_transition(health.on_disabled(reason, mono_ns()))

    def _apply_transition(self, transition: HealthTransition | None) -> None:
        """Log a health transition as an ``engine.state`` event."""
        if transition is None:
            return
        severity = Severity.WARN
        if transition.new == HealthState.FAILED:
            severity = Severity.CRITICAL
        elif transition.new == HealthState.OK:
            severity = Severity.INFO
        self._emit(
            Category.ENGINE_STATE,
            severity,
            {
                "old": str(transition.old),
                "new": str(transition.new),
                "cause": transition.cause,
                **transition.detail,
            },
            camera_id=transition.camera_id,
        )

    async def _tick_status(self) -> None:
        """Metrics sampling, system policy and the 2 s status frame."""
        while True:
            try:
                await asyncio.sleep(_STATUS_PERIOD_S)
                now = mono_ns()
                status = self.status_snapshot(now)
                self._last_status = status
                if self.events is not None:
                    self.events.publish_status(status)
                if self.session_id is not None:
                    self.metrics.write_sample(self._metrics_sample(status, now))
                self._apply_system_policy(status, now)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._emit(Category.ENGINE_ERROR, Severity.ERROR, {"message": f"status tick failed: {exc}"})

    def _metrics_sample(self, status: dict[str, Any], now_mono_ns: int) -> dict[str, Any]:
        """Compose one ``metrics.jsonl`` line."""
        per_camera: dict[str, Any] = {}
        for camera_id, runtime in self.runtimes.items():
            spread = None
            offsets = status.get("sync", {}).get("per_camera_median_offset_us") or {}
            if camera_id in offsets:
                spread = offsets[camera_id]
            per_camera[camera_id] = {
                "fps_1s": runtime.fps_1s(now_mono_ns),
                "fps_60s": round(runtime.fps_60s(now_mono_ns), 3),
                "drops_total": runtime.drops_total,
                "last_frame_age_ms": runtime.last_frame_age_ms(now_mono_ns),
                "spread_us_last": spread,
            }
        return {
            "schema_version": METRICS_SCHEMA_VERSION,
            "ts_real_ns": real_ns(),
            "ts_mono_ns": now_mono_ns,
            "session_id": self.session_id,
            "per_camera": per_camera,
            **self.metrics.system_fields(),
            "disk": status.get("disk", {}),
            "clock_synced": status.get("clock", {}).get("synchronized"),
            "per_sensor": {
                sid: {
                    "rate_hz": rt.rate_hz(now_mono_ns),
                    "samples_total": rt.samples_recorded,
                    "counter_gaps": rt.counter_gaps,
                    "last_sample_age_ms": rt.last_sample_age_ms(now_mono_ns),
                    "drift_ppm": (rt.last_fit.drift_ppm if rt.last_fit else None),
                    "residual_p95_ns": (rt.last_fit.residual_p95_ns if rt.last_fit else None),
                    **(
                        {
                            "fix_type": rt.last_fix.fix_type if rt.last_fix else None,
                            "num_sv": rt.last_fix.num_sv if rt.last_fix else None,
                            "pdop": rt.last_fix.pdop if rt.last_fix else None,
                        }
                        if isinstance(rt, GnssRuntime)
                        else {}
                    ),
                }
                for sid, rt in self.sensors.items()
            },
        }

    def _apply_system_policy(self, status: dict[str, Any], now_mono_ns: int) -> None:
        """Evaluate disk, thermal and throttle policy and act on it."""
        snapshot = self.metrics.latest()
        disk = status.get("disk", {})
        free_gb = float(disk.get("free_gb") or 0.0)
        bytes_written = None
        if self.paths is not None:
            from blucap.session import _directory_size

            with contextlib.suppress(OSError):
                bytes_written = _directory_size(self.paths.root)

        disk_status = self.disk_watchdog.poll(
            now_mono_ns=now_mono_ns, free_gb=free_gb, bytes_written=bytes_written
        )
        if disk_status.changed and disk_status.level != "ok":
            self._emit(
                Category.DISK_CRITICAL if disk_status.level == "critical" else Category.DISK_WARN,
                Severity.CRITICAL if disk_status.level == "critical" else Severity.WARN,
                disk_status.to_dict(),
            )
            self.engine_health.set_system(
                "disk",
                HealthState.FAILED if disk_status.level == "critical" else HealthState.WARN,
                disk_status.to_dict(),
            )
        elif disk_status.level == "ok" and disk_status.changed:
            self.engine_health.clear_system("disk")
        if disk_status.should_stop and self.session_id is not None:
            asyncio.create_task(self._auto_stop("disk_critical"))

        thermal = self.thermal_watchdog.poll(snapshot.thermal_c if snapshot else {})
        if thermal.changed and thermal.level != "ok":
            self._emit(
                Category.THERMAL_CRITICAL if thermal.level == "critical" else Category.THERMAL_WARN,
                Severity.CRITICAL if thermal.level == "critical" else Severity.WARN,
                thermal.to_dict(),
            )
            self.engine_health.set_system(
                "thermal",
                HealthState.FAILED if thermal.level == "critical" else HealthState.WARN,
                thermal.to_dict(),
            )
        elif thermal.level == "ok" and thermal.changed:
            self.engine_health.clear_system("thermal")
        if thermal.should_stop and self.session_id is not None:
            asyncio.create_task(self._auto_stop("thermal_critical"))

        if snapshot is not None:
            # Throttling means "the CPU wants to run fast but is not allowed to",
            # so it can only be inferred when the CPU is genuinely loaded. Gating
            # this on "a session is running" was wrong: during a healthy
            # six-camera recording NVENC does the encoding and the CPU sits at
            # 31-37 %, so it legitimately clocks down from 2201 MHz to ~880 MHz.
            # That is DVFS working correctly, but it was being reported as a 60 %
            # throttle -- a WARN on every single recording, which is exactly the
            # kind of false positive that teaches operators to ignore the log.
            busy = (snapshot.cpu_util_pct or 0.0) >= _THROTTLE_BUSY_CPU_PCT
            throttle = self.throttle_detector.poll(
                cpu_freqs_mhz=snapshot.cpu_freqs_mhz, gpu_freq_mhz=snapshot.gpu_freq_mhz, busy=busy
            )
            if throttle.changed and throttle.throttled:
                self._emit(Category.SYSTEM_THROTTLE, Severity.WARN, throttle.to_dict())
                self.engine_health.set_system("throttle", HealthState.WARN, throttle.to_dict())
            elif throttle.changed:
                self.engine_health.clear_system("throttle")

    async def _auto_stop(self, reason: str) -> None:
        """Stop the session because a system threshold was breached."""
        if self.session_id is None:
            return
        with contextlib.suppress(Exception):
            await self.stop_session(reason=reason)

    async def _tick_watchdog(self) -> None:
        """Ping the systemd watchdog from the asyncio loop."""
        interval = self.notifier.watchdog_interval_s or self.config.watchdog.systemd_watchdog_interval_s
        while True:
            try:
                await asyncio.sleep(interval)
                self.notifier.watchdog()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 -- never let the watchdog task die
                pass

    async def _tick_clock(self) -> None:
        """Probe clock synchronisation and report transitions."""
        while True:
            try:
                await asyncio.sleep(_CLOCK_PERIOD_S)
                state, transition = self.clock_probe.poll_transition()
                if self.manifest is not None:
                    self.manifest.record_clock_sample(state)
                if transition == "lost":
                    self._emit(
                        Category.CLOCK_SYNC_LOST,
                        Severity.WARN,
                        {"offset": state.offset_s, "source": state.source},
                    )
                    self.engine_health.set_system("clock", HealthState.WARN, state.to_dict())
                elif transition == "regained":
                    self._emit(
                        Category.CLOCK_SYNC_REGAINED,
                        Severity.INFO,
                        {"offset": state.offset_s, "source": state.source},
                    )
                    self.engine_health.clear_system("clock")
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                pass

    async def _tick_thumbnails(self) -> None:
        """Pull preview frames for cameras that have them enabled."""
        while True:
            try:
                await asyncio.sleep(_THUMBNAIL_POLL_S)
                if not self.thumbnail_cameras or self.bridge is None:
                    continue
                for camera_id in list(self.thumbnail_cameras):
                    pipeline = self.pipelines.get(camera_id)
                    if pipeline is not None:
                        self.bridge.post(pipeline.pull_thumbnail)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------- reporting

    def status_snapshot(self, now_mono_ns: int | None = None) -> dict[str, Any]:
        """Build the full status document returned by ``status()``."""
        now = now_mono_ns if now_mono_ns is not None else mono_ns()
        snapshot = self.metrics.latest()
        _total, _used, free_gb = self.store.disk_usage()
        clock = self.clock_probe.state

        cameras = {cid: rt.stats(now) for cid, rt in self.runtimes.items()}
        for camera_id, health in self.health.items():
            if camera_id in cameras:
                cameras[camera_id]["health"] = str(health.state)
                cameras[camera_id]["drops_60s"] = health.drops_60s

        sync_block: dict[str, Any] = {"state": "unknown"}
        if self.sync_monitor is not None:
            sync_block = {
                "state": str(self.sync_monitor.state),
                "active_cameras": self.sync_monitor.active_cameras,
            }
            last = getattr(self, "_last_sync_tick", None)
            if last is not None:
                sync_block.update(
                    {
                        "max_spread_us": last.max_spread_us,
                        "mean_spread_us": last.mean_spread_us,
                        "per_camera_median_offset_us": last.per_camera_median_offset_us,
                    }
                )

        est_minutes = None
        rate = self.config.estimated_bytes_per_second()
        if rate > 0:
            usable = max(free_gb - self.config.storage.autostop_free_gb, 0.0)
            est_minutes = (usable * (1024.0**3) / rate) / 60.0

        return {
            "engine": {
                "state": self.state,
                "version": __version__,
                "mode": "simulate" if self.simulate else "hardware",
                "uptime_s": (now - self.started_mono_ns) / 1e9,
                "pid": __import__("os").getpid(),
                "health": str(self.engine_health.state),
            },
            "health": self.engine_health.tree(),
            "session": {
                "session_id": self.session_id,
                "recording": self.session_id is not None,
                "started_real_ns": self.manifest.started_real_ns if self.manifest else None,
                "started_iso": utc_iso(self.manifest.started_real_ns) if self.manifest else None,
                "note": self.manifest.note if self.manifest else None,
                "segments": len(self.manifest.segments) if self.manifest else 0,
                "path": str(self.paths.root) if self.paths else None,
            },
            "cameras": cameras,
            # A sibling block, never inside "cameras": the CLI and the GUI both
            # render that map as one row per camera, so an IMU placed there
            # would be drawn as a camera with no frames and no fps.
            "sensors": {sid: rt.stats(now) for sid, rt in self.sensors.items()},
            "sync": sync_block,
            "disk": {
                "free_gb": round(free_gb, 2),
                "min_free_gb": self.config.storage.min_free_gb,
                "warn_free_gb": self.config.storage.warn_free_gb,
                "autostop_free_gb": self.config.storage.autostop_free_gb,
                "est_minutes_left": round(est_minutes, 1) if est_minutes is not None else None,
                "level": self.disk_watchdog.level,
            },
            "thermal": {
                "zones": snapshot.thermal_c if snapshot else {},
                "warn_c": self.config.thermal.warn_c,
                "critical_c": self.config.thermal.critical_c,
                "level": self.thermal_watchdog.level,
            },
            "system": {
                "cpu_util_pct": snapshot.cpu_util_pct if snapshot else None,
                "gpu_util_pct": snapshot.gpu_util_pct if snapshot else None,
                "encoder_util_pct": snapshot.encoder_util_pct if snapshot else None,
                "emc_util_pct": snapshot.emc_util_pct if snapshot else None,
                "ram_used_mb": snapshot.ram_used_mb if snapshot else None,
                "ram_total_mb": snapshot.ram_total_mb if snapshot else None,
                "metrics_provider": self.metrics.provider_name,
                "metrics_degraded": self.metrics.degraded,
            },
            "clock": clock.to_dict(),
            "ts_real_ns": real_ns(),
            "ts_mono_ns": now,
        }

    def _emit(
        self,
        category: Category,
        severity: Severity,
        details: dict[str, Any],
        *,
        camera_id: str | None = None,
        session_id: str | None = None,
    ) -> Event:
        """Emit an operational event."""
        return self.event_log.emit(
            category, severity, details, camera_id=camera_id, session_id=session_id
        )

    def _set_state(self, new_state: str, cause: str) -> None:
        """Transition engine state and record it."""
        old = self.state
        if old == new_state:
            return
        self.state = new_state
        self._emit(Category.ENGINE_STATE, Severity.INFO, {"old": old, "new": new_state, "cause": cause})

    # ----------------------------------------------------------- RPC methods

    def _rpc_handlers(self) -> dict[str, Any]:
        """Map JSON-RPC method names to their coroutines."""
        return {
            "start": self.rpc_start,
            "stop": self.rpc_stop,
            "status": self.rpc_status,
            "sessions": self.rpc_sessions,
            "verify": self.rpc_verify,
            "doctor": self.rpc_doctor,
            "rm": self.rpc_rm,
            "export_mcap": self.rpc_export_mcap,
            "metrics_window": self.rpc_metrics_window,
            "subscribe": self.rpc_subscribe,
            "inject": self.rpc_inject,
            "thumbnails": self.rpc_thumbnails,
            "shutdown": self.rpc_shutdown,
        }

    async def rpc_start(self, note: str | None = None, cameras: list[str] | None = None) -> dict[str, Any]:
        """``start(note?, cameras?)`` -> session id."""
        session_id = await self.start_session(note=note, cameras=cameras)
        return {"session_id": session_id, "path": str(self.paths.root) if self.paths else None}

    async def rpc_stop(self) -> dict[str, Any]:
        """``stop()`` -> session summary."""
        return await self.stop_session(reason="api")

    async def rpc_status(self) -> dict[str, Any]:
        """``status()`` -> full health tree and live statistics."""
        return self.status_snapshot()

    async def rpc_sessions(self, limit: int | None = None) -> list[dict[str, Any]]:
        """``sessions()`` -> summaries of sessions on disk, newest first."""
        return [s.to_dict() for s in self.store.list_summaries(limit=limit)]

    async def rpc_verify(self, session_id: str) -> dict[str, Any]:
        """``verify(id)`` -> the sync report for a recorded session."""
        from blucap.reports.verify import verify_session

        if session_id == self.session_id:
            raise JsonRpcError("cannot verify the active session; stop it first")
        try:
            paths = self.store.paths(session_id)
        except ValueError as exc:
            raise JsonRpcError(str(exc)) from exc
        if not paths.root.is_dir():
            raise JsonRpcError(f"no such session: {session_id}")
        return await asyncio.to_thread(verify_session, paths.root)

    async def rpc_doctor(self, full: bool = False) -> dict[str, Any]:
        """``doctor(full?)`` -> diagnostic report."""
        from blucap.reports.doctor import run_doctor

        if full and self.session_id is not None:
            raise JsonRpcError("doctor --full cannot run while a session is recording")
        return await asyncio.to_thread(run_doctor, self.config, full=full, simulate=self.simulate)

    async def rpc_rm(self, session_id: str, confirm: bool = False) -> dict[str, Any]:
        """``rm(id)`` -> delete a session. Refuses the active session."""
        if session_id == self.session_id:
            raise JsonRpcError(f"refusing to remove the active session {session_id}")
        if not confirm:
            raise JsonRpcError("removal requires confirm=true")
        try:
            freed = await asyncio.to_thread(self.store.remove, session_id)
        except (ValueError, FileNotFoundError, OSError) as exc:
            raise JsonRpcError(str(exc)) from exc
        return {"session_id": session_id, "freed_bytes": freed, "freed_gb": round(freed / (1024**3), 3)}

    async def rpc_export_mcap(
        self, session_id: str, cameras: list[str] | None = None, output: str | None = None
    ) -> dict[str, Any]:
        """``export_mcap(id, cameras?)`` -> remux a session into one MCAP file."""
        from blucap.export.mcap_export import export_session

        if session_id == self.session_id:
            raise JsonRpcError("cannot export the active session; stop it first")
        try:
            paths = self.store.paths(session_id)
        except ValueError as exc:
            raise JsonRpcError(str(exc)) from exc
        if not paths.root.is_dir():
            raise JsonRpcError(f"no such session: {session_id}")
        result = await asyncio.to_thread(
            export_session, paths.root, Path(output) if output else None, cameras=cameras
        )
        return result.to_dict()

    async def rpc_metrics_window(self, seconds: int = 600) -> list[dict[str, Any]]:
        """``metrics_window(seconds)`` -> the in-memory metrics ring buffer."""
        return self.metrics.ring(seconds)

    async def rpc_subscribe(self) -> dict[str, Any]:
        """``subscribe()`` -> where to connect for the event stream."""
        return {
            "event_socket": str(self.config.runtime.event_socket),
            "protocol": "newline-delimited JSON",
            "frames": ["event", "status", "thumbnail"],
            "status_period_s": _STATUS_PERIOD_S,
            "subscribers": self.events.client_count if self.events else 0,
        }

    async def rpc_inject(
        self, camera: str | None = None, drop_one_in: int | None = None, spread_us: int | None = None
    ) -> dict[str, Any]:
        """``inject(camera?, drop_one_in?, spread_us?)`` -> configure fault injection.

        Injection withholds observations at the pad probe rather than adding a
        test-only branch, so the production detectors do the detecting.

        Raises:
            JsonRpcError: If no session is running or the camera is unknown.
        """
        if self.session_id is None:
            raise JsonRpcError("no session is running")
        targets = list(self.pipelines) if camera is None else [camera]
        for target in targets:
            pipeline = self.pipelines.get(target)
            if pipeline is None:
                raise JsonRpcError(f"unknown camera {target!r}", data={"known": sorted(self.pipelines)})
            current = self.injections.get(target, InjectionState())
            updated = InjectionState(
                drop_one_in=current.drop_one_in if drop_one_in is None else max(0, drop_one_in),
                spread_us=current.spread_us if spread_us is None else spread_us,
            )
            self.injections[target] = updated
            pipeline.injection = updated
        return {cid: state.to_dict() for cid, state in self.injections.items()}

    async def rpc_thumbnails(self, camera: str, enabled: bool = True) -> dict[str, Any]:
        """``thumbnails(camera, enabled)`` -> toggle the preview branch."""
        pipeline = self.pipelines.get(camera)
        if pipeline is None:
            raise JsonRpcError(f"unknown or inactive camera {camera!r}")
        if self.bridge is not None:
            await self.bridge.call(pipeline.set_thumbnails, enabled, timeout=5.0)
        if enabled:
            self.thumbnail_cameras.add(camera)
        else:
            self.thumbnail_cameras.discard(camera)
        return {"camera": camera, "enabled": enabled, "active": sorted(self.thumbnail_cameras)}

    async def rpc_shutdown(self) -> dict[str, Any]:
        """``shutdown()`` -> stop the engine cleanly."""
        self._shutdown_reason = "api"
        self._stop_event.set()
        return {"ok": True}
