"""Frame-sync preflight: the engine must never *assume* the trigger is live.

The ``frame_sync_mode`` control defaults to 0 and does not survive a reboot, and
a rig that has silently reverted to free-running looks perfectly healthy in every
other metric. These tests pin the behaviour that makes that failure visible.
"""

from __future__ import annotations

import pytest

from blucap.config import BluCapConfig
from blucap.engine import preflight


def _config(**frame_sync: object) -> BluCapConfig:
    return BluCapConfig.model_validate(
        {
            "cameras": [
                {"id": "front_wide", "device": "/dev/cam_front_wide", "role": "wide", "position": "front"},
                {"id": "left", "device": "/dev/cam_left", "role": "wide", "position": "left"},
            ],
            "frame_sync": frame_sync,
        }
    )


@pytest.fixture
def ctrl(monkeypatch: pytest.MonkeyPatch) -> dict[str, int | None]:
    """Fake the V4L2 control plane: a dict of device -> current value."""
    state: dict[str, int | None] = {"/dev/cam_front_wide": 0, "/dev/cam_left": 0}

    def fake_run(args: list[str]) -> str | None:
        device = args[args.index("-d") + 1]
        if "-c" in args:                                    # write
            _, _, value = args[args.index("-c") + 1].partition("=")
            if state.get(device) is not None:
                state[device] = int(value)
            return ""
        return None

    def fake_read(device: str, control: str) -> int | None:
        return state.get(device)

    monkeypatch.setattr(preflight, "_run_v4l2", fake_run)
    monkeypatch.setattr(preflight, "_read_ctrl", fake_read)
    return state


def _by_name(results: list[preflight.CheckResult]) -> dict[str, preflight.CheckResult]:
    return {r.name: r for r in results}


def test_enabled_applies_and_verifies(ctrl: dict[str, int | None]) -> None:
    results = _by_name(preflight.check_frame_sync(_config(enabled=True)))
    assert all(v == 1 for v in ctrl.values())
    assert results["frame_sync"].passed
    assert results["frame_sync"].detail["observed"] == {"front_wide": 1, "left": 1}


def test_camera_that_refuses_the_control_fails_fatally(ctrl: dict[str, int | None]) -> None:
    """A node that does not expose the control must block the session."""
    ctrl["/dev/cam_left"] = None
    results = _by_name(preflight.check_frame_sync(_config(enabled=True)))
    assert not results["frame_sync:left"].passed
    assert results["frame_sync:left"].fatal
    assert not results["frame_sync"].passed


def test_require_false_downgrades_to_warning(ctrl: dict[str, int | None]) -> None:
    ctrl["/dev/cam_left"] = None
    results = _by_name(preflight.check_frame_sync(_config(enabled=True, require=False)))
    assert not results["frame_sync:left"].passed
    assert not results["frame_sync:left"].fatal


def test_disabled_still_records_a_stray_trigger(ctrl: dict[str, int | None]) -> None:
    """Not requesting sync must not mean not looking: an out-of-band script that
    left a camera triggered is recorded, but does not block an otherwise valid
    session."""
    ctrl["/dev/cam_front_wide"] = 1
    results = _by_name(preflight.check_frame_sync(_config(enabled=False)))
    assert not results["frame_sync:front_wide"].passed
    assert not results["frame_sync:front_wide"].fatal
    assert results["frame_sync"].detail["observed"] == {"front_wide": 1, "left": 0}
    # and it must not have written anything
    assert ctrl["/dev/cam_left"] == 0


def test_disabled_does_not_write(ctrl: dict[str, int | None]) -> None:
    preflight.check_frame_sync(_config(enabled=False))
    assert ctrl == {"/dev/cam_front_wide": 0, "/dev/cam_left": 0}


def test_triggered_period_is_not_the_nominal_one() -> None:
    """The shipped hardware configs must not expect 33333 us while triggered.

    A correctly triggered rig runs on the mcu_pwm generator at ~33345 us; the
    nominal value puts it 780 ppm out and fires sync.trigger_anomaly forever.
    """
    from blucap.config import load_config

    for path in ("examples/hardware-bench.yaml", "examples/full-rig.yaml"):
        cfg = load_config(path)
        if not cfg.frame_sync.enabled:
            continue
        deviation_ppm = abs(cfg.sync.trigger_period_us - 33333) / 33333 * 1e6
        assert deviation_ppm > cfg.sync.trigger_ppm_tolerance, (
            f"{path}: triggered period {cfg.sync.trigger_period_us} us is within "
            "tolerance of the free-running period, so a camera that drops out of "
            "trigger would not be detected"
        )
