"""Tests for the ``tegrastats`` line parser.

The two ``R39_*`` constants below are **verbatim** lines captured from
``tegrastats`` on the target rig (Jetson AGX Orin 64 GB, JetPack 7.2 /
L4T R39.2.0) on 2026-07-31 -- one while idle and one while the hardware H.265
encoder was actively encoding 1920x1536@30 UYVY from the ISX031 sensors.

They are the regression anchor for the platform's single most surprising
property: this release emits **no** ``NVENC`` field and **no** ``EMC_FREQ``
field, even under sustained encode. Any change that starts reporting a number
for encoder or memory-controller utilisation on this platform is fabricating
it, and these tests exist to fail loudly when that happens.
"""

from __future__ import annotations

from blucap.metrics import (
    PROVIDER_TEGRASTATS,
    SystemSnapshot,
    has_timestamp_prefix,
    parse_tegrastats_line,
)

# --------------------------------------------------------------------------
# Verbatim capture: JetPack 7.2 / L4T R39.2.0, idle.
# --------------------------------------------------------------------------
R39_IDLE = (
    "07-31-2026 09:39:46 RAM 12006/62817MB (lfb 45x4MB) "
    "CPU [33%@729,14%@729,8%@729,19%@729,23%@1113,35%@1113,24%@1113,38%@1113,"
    "6%@806,8%@806,13%@806,20%@806] GR3D_FREQ 42% "
    "cpu@49.75C/49.75C soc2@47.093C/47.093C soc0@47.562C/47.562C gpu@45.5C/45.5C "
    "tj@50C/50C soc1@46.125C/46.125C "
    "VDD_GPU_SOC 5976mW/5976mW/5976mW VDD_CPU_CV 1195mW/1195mW/1195mW "
    "VIN_SYS_5V0 5535mW/5535mW/5535mW"
)

# --------------------------------------------------------------------------
# Verbatim capture: same rig, hardware H.265 encoder actively encoding
# 1920x1536@30 UYVY. Note there is still no NVENC and no EMC_FREQ field.
# --------------------------------------------------------------------------
R39_ENCODING = (
    "07-31-2026 09:41:37 RAM 12160/62817MB (lfb 45x4MB) "
    "CPU [38%@2201,13%@2201,25%@2201,14%@2201,25%@1651,22%@1651,29%@1651,34%@1651,"
    "12%@729,31%@729,42%@729,13%@729] GR3D_FREQ 47% "
    "cpu@51.593C/51.593C soc2@48.031C/48.031C soc0@48.281C/48.281C gpu@46.093C/46.25C "
    "tj@51.593C/51.593C soc1@46.718C/46.718C "
    "VDD_GPU_SOC 6767mW/6968mW/7168mW VDD_CPU_CV 3584mW/3385mW/3584mW "
    "VIN_SYS_5V0 5937mW/5887mW/5937mW"
)

# --------------------------------------------------------------------------
# Synthetic JetPack 4.x/5.x line. NOT from this rig: it exercises the fields
# older releases emit that R39 does not, so a fleet unit one JetPack behind
# still reports usable metrics. Note the two `off` cores, the `@freq` suffix on
# GR3D_FREQ, the unitless power rails and the PMIC placeholder zone.
# --------------------------------------------------------------------------
LEGACY_JETPACK = (
    "07-31-2026 09:41:37 RAM 12160/62817MB (lfb 45x4MB) SWAP 0/31408MB (cached 0MB) "
    "CPU [38%@2201,13%@2201,25%@2201,14%@2201,off,off,29%@1651,34%@1651,"
    "12%@729,31%@729,42%@729,13%@729] "
    "EMC_FREQ 0%@2133 GR3D_FREQ 42%@624 NVENC 716 APE 174 "
    "AO@40C GPU@45.5C PMIC@100C AUX@41C CPU@49.75C thermal@45.2C "
    "VDD_IN 4160/4160 VDD_CPU_GPU_CV 1195/1195 VDD_SOC 1200/1200"
)


def _idle() -> SystemSnapshot:
    """Parse the idle capture, asserting it parsed at all."""
    snapshot = parse_tegrastats_line(R39_IDLE)
    assert snapshot is not None
    return snapshot


def _encoding() -> SystemSnapshot:
    """Parse the encoding capture, asserting it parsed at all."""
    snapshot = parse_tegrastats_line(R39_ENCODING)
    assert snapshot is not None
    return snapshot


# --------------------------------------------------------------------------
# The two verbatim R39 lines
# --------------------------------------------------------------------------


def test_r39_idle_line_parses_every_field() -> None:
    snapshot = _idle()

    assert snapshot.provider == PROVIDER_TEGRASTATS
    assert snapshot.degraded is False

    assert snapshot.ram_used_mb == 12006.0
    assert snapshot.ram_total_mb == 62817.0

    assert len(snapshot.per_cpu_util_pct) == 12
    assert snapshot.per_cpu_util_pct[0] == 33.0
    assert snapshot.per_cpu_util_pct[-1] == 20.0
    assert snapshot.cpu_util_pct is not None
    assert snapshot.cpu_util_pct == 241.0 / 12.0

    assert snapshot.cpu_freqs_mhz == [729] * 4 + [1113] * 4 + [806] * 4

    assert snapshot.gpu_util_pct == 42.0
    # R39 emits a bare "GR3D_FREQ 42%" with no @freq suffix.
    assert snapshot.gpu_freq_mhz is None

    # Keyed by the kernel /sys/class/thermal "type" name, not the short label
    # tegrastats prints, so every provider speaks one vocabulary.
    assert snapshot.thermal_c == {
        "cpu-thermal": 49.75,
        "soc2-thermal": 47.093,
        "soc0-thermal": 47.562,
        "gpu-thermal": 45.5,
        "tj-thermal": 50.0,
        "soc1-thermal": 46.125,
    }

    assert snapshot.power_mw == {
        "VDD_GPU_SOC": 5976.0,
        "VDD_CPU_CV": 1195.0,
        "VIN_SYS_5V0": 5535.0,
    }


def test_r39_idle_line_has_no_encoder_or_emc_fields() -> None:
    """L4T R39 emits no NVENC and no EMC_FREQ; both must stay None."""
    snapshot = _idle()
    assert snapshot.encoder_util_pct is None
    assert snapshot.emc_util_pct is None


def test_r39_encoding_line_parses_every_field() -> None:
    snapshot = _encoding()

    assert snapshot.ram_used_mb == 12160.0
    assert snapshot.ram_total_mb == 62817.0

    assert len(snapshot.per_cpu_util_pct) == 12
    assert snapshot.cpu_util_pct is not None
    assert snapshot.cpu_util_pct == 298.0 / 12.0
    assert snapshot.cpu_freqs_mhz == [2201] * 4 + [1651] * 4 + [729] * 4

    assert snapshot.gpu_util_pct == 47.0
    assert snapshot.gpu_freq_mhz is None

    assert set(snapshot.thermal_c) == {
        "cpu-thermal",
        "gpu-thermal",
        "tj-thermal",
        "soc0-thermal",
        "soc1-thermal",
        "soc2-thermal",
    }
    assert snapshot.thermal_c["cpu-thermal"] == 51.593
    assert snapshot.thermal_c["tj-thermal"] == 51.593

    assert snapshot.power_mw["VDD_CPU_CV"] == 3584.0
    assert snapshot.power_mw["VDD_GPU_SOC"] == 6767.0
    assert snapshot.power_mw["VIN_SYS_5V0"] == 5937.0


def test_r39_encoding_line_still_has_no_encoder_or_emc_fields() -> None:
    """The decisive case: the encoder was saturated and NVENC is still absent.

    Reporting anything but None here would mean inventing a measurement the
    platform never made.
    """
    snapshot = _encoding()
    assert snapshot.encoder_util_pct is None
    assert snapshot.emc_util_pct is None


def test_temperature_takes_current_not_running_maximum() -> None:
    """``gpu@46.093C/46.25C`` must yield 46.093, not the 46.25 running max."""
    snapshot = _encoding()
    assert snapshot.thermal_c["gpu-thermal"] == 46.093


def test_integer_temperature_without_decimal_point() -> None:
    """``tj@50C/50C`` has no decimal point but is still a temperature."""
    assert _idle().thermal_c["tj-thermal"] == 50.0


def test_timestamp_prefix_recognised() -> None:
    assert has_timestamp_prefix(R39_IDLE) is True
    assert has_timestamp_prefix(R39_ENCODING) is True
    assert has_timestamp_prefix("RAM 1/2MB") is False


def test_snapshot_timestamps_are_populated() -> None:
    snapshot = _idle()
    assert snapshot.ts_mono_ns > 0
    assert snapshot.ts_real_ns > 0


# --------------------------------------------------------------------------
# Backward compatibility with older JetPacks
# --------------------------------------------------------------------------


def test_legacy_jetpack_line_populates_emc_encoder_and_gpu_freq() -> None:
    """Proves the parser is not hard-wired to the fields R39 happens to emit."""
    snapshot = parse_tegrastats_line(LEGACY_JETPACK)
    assert snapshot is not None

    assert snapshot.emc_util_pct == 0.0
    assert snapshot.encoder_util_pct == 716.0
    assert snapshot.gpu_util_pct == 42.0
    assert snapshot.gpu_freq_mhz == 624


def test_legacy_jetpack_line_handles_off_cores() -> None:
    """An ``off`` core contributes to neither list and does not skew the mean."""
    snapshot = parse_tegrastats_line(LEGACY_JETPACK)
    assert snapshot is not None

    assert len(snapshot.per_cpu_util_pct) == 10
    assert len(snapshot.cpu_freqs_mhz) == 10
    assert snapshot.cpu_util_pct is not None
    assert snapshot.cpu_util_pct == sum(snapshot.per_cpu_util_pct) / 10


def test_legacy_jetpack_line_parses_unitless_power_rails() -> None:
    snapshot = parse_tegrastats_line(LEGACY_JETPACK)
    assert snapshot is not None
    assert snapshot.power_mw == {
        "VDD_IN": 4160.0,
        "VDD_CPU_GPU_CV": 1195.0,
        "VDD_SOC": 1200.0,
    }
    # "APE 174" is a clock, not a rail, and must not be mistaken for one.
    assert "APE" not in snapshot.power_mw


def test_legacy_jetpack_line_drops_the_pmic_placeholder_zone() -> None:
    """PMIC always reads a constant 100 C; it is not a sensor reading."""
    snapshot = parse_tegrastats_line(LEGACY_JETPACK)
    assert snapshot is not None
    assert "PMIC" not in snapshot.thermal_c
    assert snapshot.thermal_c["AO"] == 40.0
    assert snapshot.thermal_c["GPU"] == 45.5
    assert snapshot.thermal_c["thermal"] == 45.2


def test_swap_field_is_not_mistaken_for_ram() -> None:
    snapshot = parse_tegrastats_line(LEGACY_JETPACK)
    assert snapshot is not None
    assert snapshot.ram_used_mb == 12160.0
    assert snapshot.ram_total_mb == 62817.0


# --------------------------------------------------------------------------
# Robustness: the parser may never raise
# --------------------------------------------------------------------------


def test_unparseable_lines_return_none_without_raising() -> None:
    for line in (
        "",
        "   ",
        "\n",
        "hello world",
        "tegrastats is already running",
        "{\"json\": true}",
        "07-31-2026 09:39:46",
        "\x00\xff binary garbage \x01",
        "RAM",
        "CPU",
        "GR3D_FREQ",
    ):
        assert parse_tegrastats_line(line) is None


def test_partial_line_still_parses_what_is_present() -> None:
    """A truncated line yields the fields it does carry, and None for the rest."""
    snapshot = parse_tegrastats_line("RAM 100/200MB (lfb 1x4MB) CPU [10%@729,20%@729]")
    assert snapshot is not None
    assert snapshot.ram_used_mb == 100.0
    assert snapshot.ram_total_mb == 200.0
    assert snapshot.per_cpu_util_pct == [10.0, 20.0]
    assert snapshot.gpu_util_pct is None
    assert snapshot.thermal_c == {}
    assert snapshot.power_mw == {}


def test_all_cores_off_yields_no_cpu_measurement() -> None:
    """Every core parked means no utilisation was reported -- not zero load."""
    snapshot = parse_tegrastats_line("RAM 1/2MB CPU [off,off,off]")
    assert snapshot is not None
    assert snapshot.cpu_util_pct is None
    assert snapshot.per_cpu_util_pct == []
    assert snapshot.cpu_freqs_mhz == []


def test_implausible_temperature_sentinel_is_dropped() -> None:
    snapshot = parse_tegrastats_line("RAM 1/2MB cpu@-274C/-274C gpu@45.5C/45.5C")
    assert snapshot is not None
    assert "cpu-thermal" not in snapshot.thermal_c
    assert snapshot.thermal_c["gpu-thermal"] == 45.5


def test_line_without_timestamp_prefix_still_parses() -> None:
    stripped = R39_IDLE.split(" ", 2)[2]
    snapshot = parse_tegrastats_line(stripped)
    assert snapshot is not None
    assert snapshot.ram_used_mb == 12006.0


def test_trailing_newline_and_whitespace_tolerated() -> None:
    assert parse_tegrastats_line("  " + R39_IDLE + "  \n") is not None


# --------------------------------------------------------------------------
# Snapshot serialisation contract
# --------------------------------------------------------------------------


def test_to_dict_round_trips_every_field() -> None:
    payload = _idle().to_dict()
    assert payload["provider"] == PROVIDER_TEGRASTATS
    assert payload["degraded"] is False
    assert payload["encoder_util_pct"] is None
    assert payload["emc_util_pct"] is None
    assert payload["gpu_freq_mhz"] is None
    assert payload["ram_used_mb"] == 12006.0
    assert len(payload["per_cpu_util_pct"]) == 12
    assert payload["thermal_c"]["tj-thermal"] == 50.0


def test_system_fields_are_the_metrics_jsonl_system_half() -> None:
    fields = _idle().system_fields()
    assert set(fields) == {
        "cpu_util_pct",
        "gpu_util_pct",
        "encoder_util_pct",
        "emc_util_pct",
        "ram_used_mb",
        "ram_total_mb",
        "thermal",
        "power_mw",
        "metrics_provider",
        "metrics_degraded",
    }
    assert fields["encoder_util_pct"] is None
    assert fields["emc_util_pct"] is None
    assert fields["metrics_provider"] == PROVIDER_TEGRASTATS
    assert fields["metrics_degraded"] is False


def test_system_fields_thermal_is_a_copy() -> None:
    """The engine folds camera entries into ``thermal``; it must not alias."""
    snapshot = _idle()
    fields = snapshot.system_fields()
    fields["thermal"]["injected"] = 1.0
    assert "injected" not in snapshot.thermal_c


# --------------------------------------------------------------------------
# Thermal zone naming
# --------------------------------------------------------------------------


def test_zone_names_use_the_kernel_thermal_type_vocabulary() -> None:
    """tegrastats' short labels are canonicalised to the sysfs ``type`` names.

    ``thermal.zones`` in ``config.yaml`` is an allow-list matched by name and is
    documented and shipped containing ``cpu-thermal``/``tj-thermal``. If the
    tegrastats provider published ``cpu``/``tj`` instead, that allow-list could
    never match under the default provider and ``ThermalWatchdog`` would report
    ``ok`` forever -- silently disabling the thermal critical auto-stop.
    """
    zones = _idle().thermal_c
    assert set(zones) == {
        "cpu-thermal",
        "gpu-thermal",
        "tj-thermal",
        "soc0-thermal",
        "soc1-thermal",
        "soc2-thermal",
    }
    # The short forms must not leak through under any spelling.
    for short in ("cpu", "gpu", "tj", "soc0", "soc1", "soc2"):
        assert short not in zones


def test_canonicalisation_is_a_rename_not_a_new_reading() -> None:
    """Every canonical key carries exactly the value tegrastats printed."""
    zones = _idle().thermal_c
    assert zones["cpu-thermal"] == 49.75
    assert zones["gpu-thermal"] == 45.5
    assert zones["tj-thermal"] == 50.0
    assert zones["soc0-thermal"] == 47.562
    assert zones["soc1-thermal"] == 46.125
    assert zones["soc2-thermal"] == 47.093
    assert len(zones) == 6  # nothing invented, nothing dropped


def test_unknown_zone_labels_are_not_given_an_invented_suffix() -> None:
    """A label with no verified kernel zone passes through untouched.

    Appending ``-thermal`` to e.g. the Xavier-era ``AO`` would assert the
    existence of a kernel zone nobody has checked for on that platform.
    """
    snapshot = parse_tegrastats_line(LEGACY_JETPACK)
    assert snapshot is not None
    assert "AO" in snapshot.thermal_c
    assert "AO-thermal" not in snapshot.thermal_c
    # Upper-case legacy labels are a different platform's zones and must not be
    # folded onto the Orin names.
    assert snapshot.thermal_c["CPU"] == 49.75
    assert snapshot.thermal_c["GPU"] == 45.5
    assert "cpu-thermal" not in snapshot.thermal_c
    assert "gpu-thermal" not in snapshot.thermal_c


def test_has_timestamp_prefix_never_raises_on_non_string_input() -> None:
    """A diagnostics helper on the observability path may not raise."""
    for value in (None, 42, b"07-31-2026 09:39:46", object()):
        assert has_timestamp_prefix(value) is False  # type: ignore[arg-type]
