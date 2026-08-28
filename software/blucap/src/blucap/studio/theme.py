"""Blender-derived theming, as token sets substituted into one stylesheet.

Two palettes ship. ``blender_279`` reproduces the mid-grey of Blender 2.79 --
the version in the reference screenshot -- and is the default. ``blender_dark``
is the darker 2.8-era preset, whose exact values (``#1d1d1d`` ground,
``#303030`` panel, ``#545454`` field, ``#4772b3`` selection blue) are already
used by three other applications on this machine, so the two read as one family.

Colours are defined **once**, in a token set. The stylesheet references them as
``%NAME%`` and :func:`stylesheet` substitutes them, raising if the sheet names a
token that does not exist -- Qt silently ignores an unresolved ``%ACCENT%`` and
renders a subtly broken UI, which is far harder to notice than an exception.

Design rules carried from Blender and applied throughout:

* Flat matte surfaces, 1 px borders, 3-4 px radii. No gradients, no shadows.
* Monospace for every numeric readout, so digits align in a column and a
  changing value does not reflow the row.
* Compact metrics: 20 px control height, 4 px gutters. Blender fits a great deal
  on screen by refusing to pad.
* Colour carries state and nothing else. A control is grey until it means
  something.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Final, Mapping

__all__ = [
    "Palette",
    "PALETTES",
    "DEFAULT_PALETTE",
    "palette",
    "stylesheet",
    "unresolved_tokens",
    "state_colour",
    "verdict_colour",
    "CAMERA_COLOURS",
    "camera_colour",
]


@dataclass(frozen=True, slots=True)
class Palette:
    """One complete set of theme colours and metrics.

    Attributes:
        name: Identifier used to select the palette.
        label: Human-readable name for the menu.
        tokens: ``NAME -> value`` map substituted into the stylesheet.
    """

    name: str
    label: str
    tokens: Mapping[str, str]

    def __getitem__(self, key: str) -> str:
        return self.tokens[key]

    def get(self, key: str, default: str = "") -> str:
        """Look up a token, returning ``default`` when it is not defined."""
        return self.tokens.get(key, default)


#: Shared metrics and semantic state colours. Identical across palettes so a
#: green "ok" means the same thing whichever theme is active.
_COMMON: Final[dict[str, str]] = {
    "OK": "#6fa85c",
    "WARN": "#d9a23c",
    "ERR": "#c4453c",
    "CRIT": "#e0603a",
    "INFO": "#4ec9c9",
    "RADIUS": "3px",
    "BORDER_W": "1px",
    "ROW_H": "20px",
    "FONT_UI": '"DejaVu Sans", "Noto Sans", sans-serif',
    "FONT_UI_SIZE": "11px",
    "FONT_MONO": '"DejaVu Sans Mono", "Liberation Mono", monospace',
    "FONT_MONO_SIZE": "11px",
}

#: Blender 2.79's mid-grey, matching the reference screenshot.
_TOKENS_279: Final[dict[str, str]] = {
    **_COMMON,
    "BG_WINDOW": "#2b2b2b",
    "BG_AREA": "#3c3c3c",
    "BG_PANEL": "#454545",
    "BG_PANEL_HI": "#4d4d4d",
    "BG_HEADER": "#4b4b4b",
    "BG_INPUT": "#333333",
    "BG_ROW": "#414141",
    "BG_ROW_ALT": "#3a3a3a",
    "VIEWPORT": "#393939",
    "TEXT": "#e6e6e6",
    "TEXT_DIM": "#a8a8a8",
    "TEXT_MUTE": "#787878",
    "BORDER": "#232323",
    "BORDER_SOFT": "#525252",
    "WIDGET": "#595959",
    "WIDGET_HI": "#666666",
    "ACCENT": "#4772b3",
    "ACCENT_HOVER": "#5b8ad1",
    "ACCENT_PRESS": "#3b5f95",
    "ACTIVE": "#e87d0d",
}

#: The darker 2.8-era preset, shared with DrivyX, DashLab and econ-setup.
_TOKENS_DARK: Final[dict[str, str]] = {
    **_COMMON,
    "BG_WINDOW": "#1d1d1d",
    "BG_AREA": "#282828",
    "BG_PANEL": "#303030",
    "BG_PANEL_HI": "#383838",
    "BG_HEADER": "#232323",
    "BG_INPUT": "#1a1a1a",
    "BG_ROW": "#2a2a2a",
    "BG_ROW_ALT": "#252525",
    "VIEWPORT": "#1f1f1f",
    "TEXT": "#e8e8e8",
    "TEXT_DIM": "#a0a0a0",
    "TEXT_MUTE": "#6e6e6e",
    "BORDER": "#151515",
    "BORDER_SOFT": "#3a3a3a",
    "WIDGET": "#545454",
    "WIDGET_HI": "#656565",
    "ACCENT": "#4772b3",
    "ACCENT_HOVER": "#5b8ad1",
    "ACCENT_PRESS": "#3b5f95",
    "ACTIVE": "#e87d0d",
}

PALETTES: Final[dict[str, Palette]] = {
    "blender_279": Palette("blender_279", "Blender 2.79", _TOKENS_279),
    "blender_dark": Palette("blender_dark", "Blender Dark", _TOKENS_DARK),
}

#: Default palette name. 2.79 matches the layout this UI reproduces.
DEFAULT_PALETTE: Final[str] = "blender_279"

#: Stable per-camera hues for timeline tracks, sync plots and tile borders.
#: Chosen to stay distinguishable on a grey ground and against each other; the
#: front pair are warm, the sides cool, the rear pair violet, so a glance at a
#: legend maps to a mental picture of the vehicle.
CAMERA_COLOURS: Final[dict[str, str]] = {
    "front_wide": "#e8913c",
    "front_narrow": "#d9c23c",
    "left": "#5cb85c",
    "right": "#4ec9c9",
    "rear_wide": "#6f8ad1",
    "rear_narrow": "#a97bd0",
}

#: Fallback cycle for cameras not in the map above, e.g. the older
#: address-derived ``cam0_9_0043`` names.
_FALLBACK_CYCLE: Final[tuple[str, ...]] = (
    "#e8913c", "#d9c23c", "#5cb85c", "#4ec9c9", "#6f8ad1", "#a97bd0",
    "#c4453c", "#6fa85c", "#b58ad1", "#3cb0a8",
)

_RE_COMMENT: Final[re.Pattern[str]] = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_PLACEHOLDER: Final[re.Pattern[str]] = re.compile(r"%([A-Z_][A-Z0-9_]*)%")


#: The stylesheet. Written against object names the widgets set, so a rule
#: applies to one thing rather than leaking across the UI.
_QSS: Final[str] = """
/* Never set background-color on the bare QWidget selector: every QLabel then
 * paints an opaque rectangle over whatever card it sits on. Set colours on
 * containers, and keep labels transparent. */
QWidget { color: %TEXT%; font-family: %FONT_UI%; font-size: %FONT_UI_SIZE%; }
QMainWindow, QDialog { background: %BG_WINDOW%; }
QLabel { background: transparent; }
QLabel[dim="true"] { color: %TEXT_DIM%; }
QLabel[mute="true"] { color: %TEXT_MUTE%; }
QLabel[mono="true"] { font-family: %FONT_MONO%; font-size: %FONT_MONO_SIZE%; }
QLabel#title { font-weight: bold; }

/* Editor areas: the panes Blender tiles the window with. */
QFrame#editor { background: %BG_AREA%; border: %BORDER_W% solid %BORDER%; }
QWidget#editorHeader { background: %BG_HEADER%;
                       border-bottom: %BORDER_W% solid %BORDER%; }
QWidget#editorFooter { background: %BG_HEADER%;
                       border-top: %BORDER_W% solid %BORDER%; }
QLabel#editorTitle { color: %TEXT_DIM%; font-weight: bold; }

/* Info header: the top strip carrying menus and global state. */
QWidget#infoHeader { background: %BG_HEADER%;
                     border-bottom: %BORDER_W% solid %BORDER%; }
QLabel#stats { font-family: %FONT_MONO%; font-size: %FONT_MONO_SIZE%;
               color: %TEXT_DIM%; }

/* N-panel: a flat clickable header strip over a body. */
QFrame#panel { background: %BG_PANEL%; border: %BORDER_W% solid %BORDER%;
               border-radius: %RADIUS%; }
QWidget#panelHeader { background: %BG_PANEL_HI%;
                      border-top-left-radius: %RADIUS%;
                      border-top-right-radius: %RADIUS%; }
QWidget#panelHeader:hover { background: %WIDGET%; }
QLabel#panelTitle { font-weight: bold; }
QWidget#panelBody { background: %BG_PANEL%;
                    border-bottom-left-radius: %RADIUS%;
                    border-bottom-right-radius: %RADIUS%; }

QPushButton { background: %WIDGET%; border: %BORDER_W% solid %BORDER%;
              border-radius: %RADIUS%; padding: 3px 10px; min-height: %ROW_H%; }
QPushButton:hover { background: %WIDGET_HI%; }
QPushButton:pressed { background: %ACCENT_PRESS%; }
QPushButton:checked, QPushButton[primary="true"] { background: %ACCENT%;
              color: #ffffff; }
QPushButton[primary="true"]:hover { background: %ACCENT_HOVER%; }
QPushButton:disabled { background: %BG_PANEL%; color: %TEXT_MUTE%; }
QPushButton[flat="true"] { background: transparent; border: none;
              padding: 2px 6px; }
QPushButton[flat="true"]:hover { background: %WIDGET%; }
QPushButton[flat="true"]:checked { background: %ACCENT%; }

QToolButton { background: transparent; border: none; border-radius: %RADIUS%;
              padding: 2px; }
QToolButton:hover { background: %WIDGET%; }
QToolButton:checked { background: %ACCENT%; }

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
              background: %BG_INPUT%; border: %BORDER_W% solid %BORDER%;
              border-radius: %RADIUS%; padding: 2px 6px; min-height: %ROW_H%;
              selection-background-color: %ACCENT%; }
QLineEdit:focus, QComboBox:focus { border-color: %ACCENT%; }
QComboBox::drop-down { border: none; width: 14px; }
QComboBox QAbstractItemView { background: %BG_INPUT%;
              border: %BORDER_W% solid %BORDER%;
              selection-background-color: %ACCENT%; outline: none; }
QSpinBox, QDoubleSpinBox { font-family: %FONT_MONO%; }

QCheckBox { background: transparent; spacing: 5px; }
QCheckBox::indicator { width: 12px; height: 12px; background: %BG_INPUT%;
              border: %BORDER_W% solid %BORDER%; border-radius: 2px; }
QCheckBox::indicator:checked { background: %ACCENT%; }
QCheckBox::indicator:hover { border-color: %ACCENT%; }

/* Outliner and every other tree. */
QTreeWidget, QTreeView, QListWidget { background: %BG_AREA%; border: none;
              outline: none; alternate-background-color: %BG_ROW_ALT%; }
QTreeWidget::item, QTreeView::item, QListWidget::item { min-height: %ROW_H%;
              border: none; padding-left: 2px; }
QTreeWidget::item:hover, QListWidget::item:hover { background: %BG_ROW%; }
QTreeWidget::item:selected, QTreeView::item:selected,
QListWidget::item:selected { background: %ACCENT%; color: #ffffff; }
QTreeWidget::branch { background: transparent; }

QTableWidget, QTableView { background: %BG_INPUT%; gridline-color: %BORDER%;
              border: %BORDER_W% solid %BORDER%; border-radius: %RADIUS%;
              alternate-background-color: %BG_ROW_ALT%; outline: none; }
QTableWidget::item:selected, QTableView::item:selected { background: %ACCENT%;
              color: #ffffff; }
QHeaderView::section { background: %BG_HEADER%; color: %TEXT_DIM%;
              padding: 3px 6px; border: none;
              border-right: %BORDER_W% solid %BORDER%;
              border-bottom: %BORDER_W% solid %BORDER%; }
QTableCornerButton::section { background: %BG_HEADER%; border: none; }

/* Properties tab strip: icon-only vertical tabs, Blender's right column. */
QTabWidget::pane { border: %BORDER_W% solid %BORDER%; background: %BG_AREA%;
              top: -1px; }
QTabBar::tab { background: %BG_HEADER%; color: %TEXT_DIM%; padding: 5px 12px;
              border: %BORDER_W% solid %BORDER%; border-bottom: none;
              border-top-left-radius: %RADIUS%;
              border-top-right-radius: %RADIUS%; }
QTabBar::tab:selected { background: %BG_AREA%; color: %TEXT%; }
QTabBar::tab:hover:!selected { background: %WIDGET%; color: %TEXT%; }
QTabBar#propTabs::tab { padding: 6px 6px; margin: 0px; border-radius: 0px; }

QScrollBar:vertical { background: %BG_WINDOW%; width: 10px; margin: 0; }
QScrollBar:horizontal { background: %BG_WINDOW%; height: 10px; margin: 0; }
QScrollBar::handle:vertical, QScrollBar::handle:horizontal {
              background: %WIDGET%; border-radius: 3px;
              min-height: 22px; min-width: 22px; }
QScrollBar::handle:hover { background: %WIDGET_HI%; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; width: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }

QSplitter::handle { background: %BG_WINDOW%; }
QSplitter::handle:horizontal { width: 3px; }
QSplitter::handle:vertical { height: 3px; }

QScrollArea { background: %BG_AREA%; border: none; }
QScrollArea > QWidget > QWidget { background: transparent; }

QMenuBar { background: %BG_HEADER%; }
QMenuBar::item { background: transparent; padding: 4px 9px; }
QMenuBar::item:selected { background: %ACCENT%; }
QMenu { background: %BG_PANEL%; border: %BORDER_W% solid %BORDER%; }
QMenu::item { padding: 4px 22px; }
QMenu::item:selected { background: %ACCENT%; }
QMenu::separator { height: 1px; background: %BORDER%; margin: 3px 0; }

QStatusBar { background: %BG_HEADER%; border-top: %BORDER_W% solid %BORDER%; }
QStatusBar::item { border: none; }
QStatusBar QLabel { font-family: %FONT_MONO%; font-size: %FONT_MONO_SIZE%;
              color: %TEXT_DIM%; }

QProgressBar { background: %BG_INPUT%; border: %BORDER_W% solid %BORDER%;
              border-radius: %RADIUS%; text-align: center; max-height: 14px;
              font-family: %FONT_MONO%; }
QProgressBar::chunk { background: %ACCENT%; border-radius: 2px; }

QSlider::groove:horizontal { background: %BG_INPUT%; height: 4px;
              border-radius: 2px; }
QSlider::handle:horizontal { background: %WIDGET_HI%; width: 10px;
              margin: -5px 0; border-radius: 2px; }
QSlider::handle:horizontal:hover { background: %ACCENT%; }
QSlider::sub-page:horizontal { background: %ACCENT%; border-radius: 2px; }

QPlainTextEdit, QTextEdit { background: %BG_INPUT%;
              border: %BORDER_W% solid %BORDER%; border-radius: %RADIUS%;
              font-family: %FONT_MONO%; font-size: %FONT_MONO_SIZE%; }

QToolTip { background: %BG_HEADER%; color: %TEXT%;
              border: %BORDER_W% solid %BORDER%; padding: 3px; }

QGroupBox { border: %BORDER_W% solid %BORDER%; border-radius: %RADIUS%;
              margin-top: 8px; padding-top: 6px; }
QGroupBox::title { subcontrol-origin: margin; left: 7px; padding: 0 3px;
              color: %TEXT_DIM%; }
"""


def palette(name: str | None = None) -> Palette:
    """Return a palette by name.

    Args:
        name: Palette identifier, or ``None`` for the default.

    Returns:
        The palette.

    Raises:
        KeyError: If the name is not a known palette. Failing loudly beats
            silently falling back, which would leave the UI looking correct but
            ignoring the user's choice.
    """
    if name is None:
        return PALETTES[DEFAULT_PALETTE]
    if name not in PALETTES:
        raise KeyError(f"unknown palette {name!r}; have {', '.join(sorted(PALETTES))}")
    return PALETTES[name]


def unresolved_tokens(rendered: str) -> list[str]:
    """Placeholders still present after substitution, ignoring comments.

    Args:
        rendered: A substituted stylesheet.

    Returns:
        Sorted, de-duplicated token names that were never replaced.
    """
    return sorted(set(_RE_PLACEHOLDER.findall(_RE_COMMENT.sub("", rendered))))


@lru_cache(maxsize=len(PALETTES))
def stylesheet(name: str = DEFAULT_PALETTE) -> str:
    """Render the stylesheet for a palette.

    Args:
        name: Palette identifier.

    Returns:
        The substituted QSS.

    Raises:
        KeyError: If the palette does not exist.
        ValueError: If the stylesheet references an undefined token. Qt would
            otherwise ignore the malformed rule and render a subtly wrong UI.
    """
    chosen = palette(name)
    rendered = _QSS
    # Longest first, so %ACCENT_HOVER% is consumed before %ACCENT% can match it.
    for token in sorted(chosen.tokens, key=len, reverse=True):
        rendered = rendered.replace(f"%{token}%", chosen.tokens[token])

    missing = unresolved_tokens(rendered)
    if missing:
        raise ValueError(
            f"stylesheet references undefined tokens: {', '.join(missing)}. "
            f"Known: {', '.join(sorted(chosen.tokens))}"
        )
    return rendered


def state_colour(state: str | None, name: str = DEFAULT_PALETTE) -> str:
    """Map a health or job state to its colour.

    Args:
        state: State word such as ``OK``, ``WARN``, ``FAILED``. ``None`` and
            unknown values fall through to the muted text colour, so an
            unrecognised state reads as "no information" rather than as healthy.
        name: Palette to resolve against.

    Returns:
        A hex colour.
    """
    chosen = palette(name)
    if state is None:
        return chosen["TEXT_MUTE"]
    return {
        "ok": chosen["OK"],
        "clean": chosen["OK"],
        "done": chosen["OK"],
        "running": chosen["ACCENT"],
        "warn": chosen["WARN"],
        "warning": chosen["WARN"],
        "tainted": chosen["WARN"],
        "degraded": chosen["ACTIVE"],
        "err": chosen["ERR"],
        "error": chosen["ERR"],
        "failed": chosen["ERR"],
        "critical": chosen["CRIT"],
        "fatal": chosen["CRIT"],
        "info": chosen["INFO"],
    }.get(state.strip().lower(), chosen["TEXT_MUTE"])


def verdict_colour(verdict: str | None, name: str = DEFAULT_PALETTE) -> str:
    """Colour for a session verdict badge."""
    return state_colour(verdict, name)


def camera_colour(camera_id: str) -> str:
    """Stable colour for a camera.

    Args:
        camera_id: Logical camera name.

    Returns:
        The mapped colour, or a deterministic fallback for names outside the
        known six, so older address-derived ids still get consistent colours
        across restarts.
    """
    if camera_id in CAMERA_COLOURS:
        return CAMERA_COLOURS[camera_id]
    return _FALLBACK_CYCLE[sum(camera_id.encode()) % len(_FALLBACK_CYCLE)]
