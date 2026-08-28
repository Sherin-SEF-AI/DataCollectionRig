"""Headless tests for Studio's theme, icons and widgets.

Run under ``QT_QPA_PLATFORM=offscreen``, following the pattern the existing
``test_gui.py`` established, so they work over SSH and in CI with no display.

The icon tests matter more than they look. The set is drawn with QPainter rather
than loaded from files, so a typo in a glyph function produces a silently blank
button rather than a missing-file error -- there is nothing for Qt to complain
about. Rendering every glyph and asserting it marks pixels is the only way that
failure gets caught.
"""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtGui import QColor  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from blucap.studio import icons, theme  # noqa: E402
from blucap.studio.widgets.graph import Graph, Series  # noqa: E402
from blucap.studio.widgets.panel import DASH, FieldRow, Panel  # noqa: E402
from blucap.studio.widgets.syncview import (  # noqa: E402
    FRAME_PERIOD_US,
    SpreadHistogram,
    unwrap_offset,
)


@pytest.fixture(scope="module")
def app() -> QApplication:
    """A single QApplication for the module; Qt allows only one."""
    existing = QApplication.instance()
    return existing or QApplication([])


class TestTheme:
    def test_every_palette_renders_without_unresolved_tokens(self) -> None:
        """An unresolved %TOKEN% is invisible: Qt drops the rule silently."""
        for name in theme.PALETTES:
            rendered = theme.stylesheet(name)
            assert theme.unresolved_tokens(rendered) == []
            assert "%" not in rendered.replace("%%", "")

    def test_both_palettes_define_the_same_tokens(self) -> None:
        """Switching theme must not leave a widget with an undefined colour."""
        keys = [set(pal.tokens) for pal in theme.PALETTES.values()]
        assert all(key == keys[0] for key in keys)

    def test_unknown_palette_raises(self) -> None:
        with pytest.raises(KeyError, match="unknown palette"):
            theme.palette("solarized")

    def test_absent_state_is_muted_not_healthy(self) -> None:
        """An unknown state must never render as OK."""
        pal = theme.palette()
        assert theme.state_colour(None) == pal["TEXT_MUTE"]
        assert theme.state_colour("something-new") == pal["TEXT_MUTE"]
        assert theme.state_colour("clean") == pal["OK"]
        assert theme.state_colour("failed") == pal["ERR"]

    def test_camera_colours_are_stable_and_distinct(self) -> None:
        first = [theme.camera_colour(c) for c in theme.CAMERA_COLOURS]
        second = [theme.camera_colour(c) for c in theme.CAMERA_COLOURS]
        assert first == second
        assert len(set(first)) == len(first)

    def test_unknown_camera_gets_a_deterministic_colour(self) -> None:
        """Older sessions use address-derived ids like cam0_9_0043."""
        assert theme.camera_colour("cam0_9_0043") == theme.camera_colour("cam0_9_0043")


class TestIcons:
    def test_every_icon_renders_visible_pixels(self, app: QApplication) -> None:
        """A blank glyph is an invisible toolbar button with no error."""
        blank = []
        for name in icons.icon_names():
            image = icons.pixmap(name, 32).toImage()
            marked = sum(
                1
                for y in range(image.height())
                for x in range(image.width())
                if image.pixelColor(x, y).alpha() > 0
            )
            if marked < 20:
                blank.append(name)
        assert blank == [], f"blank glyphs: {blank}"

    def test_icons_render_at_toolbar_size(self, app: QApplication) -> None:
        """16 px is the real size; a glyph that only works at 32 is no use."""
        for name in icons.icon_names():
            image = icons.pixmap(name, 16).toImage()
            assert image.width() == 16
            marked = sum(
                1
                for y in range(16)
                for x in range(16)
                if image.pixelColor(x, y).alpha() > 0
            )
            assert marked > 4, f"{name} is nearly blank at 16 px"

    def test_unknown_icon_raises(self, app: QApplication) -> None:
        """Returning a blank icon would ship invisible buttons."""
        with pytest.raises(KeyError, match="unknown icon"):
            icons.pixmap("no-such-glyph", 16)

    def test_icon_set_covers_the_ui(self, app: QApplication) -> None:
        """Names the application actually asks for must exist."""
        required = {
            "session", "camera", "camera_six", "sync", "imu", "gnss", "miner",
            "detector", "drivable", "lane", "depth", "export", "play", "pause",
            "settings", "clock", "chip", "grid_one", "grid_six", "montage",
        }
        assert required <= set(icons.icon_names())


class TestGraph:
    def test_absent_samples_break_the_line(self, app: QApplication) -> None:
        """A None must not be drawn as zero, and must not crash the painter."""
        graph = Graph("test", "u")
        graph.resize(300, 120)
        graph.set_series([Series("s", "#ffffff", [(0.0, 1.0), (1.0, None), (2.0, 3.0)])])
        graph.set_time_range(0.0, 2.0)
        graph.grab()  # exercises paintEvent

    def test_all_absent_series_reports_no_data(self, app: QApplication) -> None:
        graph = Graph("test", "u")
        graph.resize(300, 120)
        graph.set_series([Series("s", "#ffffff", [(0.0, None), (1.0, None)])])
        graph.grab()

    def test_value_range_ignores_absent(self, app: QApplication) -> None:
        series = Series("s", "#fff", [(0.0, 2.0), (1.0, None), (2.0, 8.0)])
        assert series.value_range() == (2.0, 8.0)

    def test_series_with_no_values_has_no_range(self, app: QApplication) -> None:
        assert Series("s", "#fff", [(0.0, None)]).value_range() is None


class TestSyncView:
    def test_unwrap_folds_a_whole_period_jump(self) -> None:
        """Nearest-neighbour aliasing looks like jitter until it is unwrapped."""
        assert unwrap_offset(0.0) == pytest.approx(0.0)
        assert unwrap_offset(FRAME_PERIOD_US) == pytest.approx(0.0, abs=1e-6)
        assert unwrap_offset(-FRAME_PERIOD_US) == pytest.approx(0.0, abs=1e-6)

    def test_unwrap_result_is_within_half_a_period(self) -> None:
        for raw in (-90000.0, -16000.0, 0.0, 16000.0, 42000.0, 99000.0):
            folded = unwrap_offset(raw)
            assert -FRAME_PERIOD_US / 2 - 1e-6 <= folded <= FRAME_PERIOD_US / 2 + 1e-6

    def test_unwrap_preserves_a_small_offset(self) -> None:
        assert unwrap_offset(-13794.0) == pytest.approx(-13794.0)

    def test_histogram_handles_empty_input(self, app: QApplication) -> None:
        histogram = SpreadHistogram()
        histogram.resize(300, 120)
        histogram.set_values([])
        histogram.grab()


class TestPanel:
    def test_panel_collapses(self, app: QApplication) -> None:
        panel = Panel("Title", "settings")
        assert panel.is_expanded()
        panel.set_expanded(False)
        assert not panel.is_expanded()

    def test_field_row_renders_none_as_a_dash(self, app: QApplication) -> None:
        row = FieldRow("Label")
        row.set_value(None)
        assert row.value_widget.text() == DASH
        row.set_value("42")
        assert row.value_widget.text() == "42"

    def test_setting_a_value_on_a_non_label_row_raises(self, app: QApplication) -> None:
        """Silently ignoring it would hide a caller bug."""
        from PyQt6.QtWidgets import QComboBox

        row = FieldRow("Label", QComboBox())
        with pytest.raises(TypeError):
            row.set_value("x")
