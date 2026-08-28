"""Blender's N-panel: a collapsible section with a flat clickable header.

The tool shelf and the properties column are both stacks of these. Blender fits
a great deal into a narrow column by keeping every row 20 px, every gutter 4 px,
and every label short -- this module supplies the primitives that enforce that
rather than leaving each call site to choose its own spacing.
"""

from __future__ import annotations

from typing import Callable

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from blucap.studio.icons import icon

__all__ = ["Panel", "FieldRow", "value_label", "section_label", "DASH"]

#: Rendered in place of a value that is absent. Never a zero, which would read
#: as a measurement.
DASH = "–"


def value_label(text: str = DASH, *, mono: bool = True, dim: bool = False) -> QLabel:
    """A right-aligned readout label.

    Args:
        text: Initial text.
        mono: Use the monospace face, so digits align down a column and a
            changing value does not reflow the row.
        dim: Render in the dimmed text colour.

    Returns:
        The label, styled via dynamic properties the stylesheet targets.
    """
    label = QLabel(text)
    label.setProperty("mono", "true" if mono else "false")
    if dim:
        label.setProperty("dim", "true")
    label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return label


def section_label(text: str) -> QLabel:
    """A small dimmed caption used to group rows inside a panel."""
    label = QLabel(text)
    label.setProperty("dim", "true")
    return label


class FieldRow(QWidget):
    """One ``label   value`` row, the unit the property column is built from.

    Args:
        name: Left-hand caption.
        widget: Right-hand widget. Defaults to a monospace readout label.
        parent: Optional parent.
    """

    def __init__(self, name: str, widget: QWidget | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.value_widget = widget if widget is not None else value_label()

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        caption = QLabel(name)
        caption.setProperty("dim", "true")
        caption.setMinimumWidth(84)
        layout.addWidget(caption)
        layout.addStretch(1)
        layout.addWidget(self.value_widget)

    def set_value(self, text: str | None) -> None:
        """Set the readout, rendering ``None`` as a dash.

        Raises:
            TypeError: If the row was built with a widget that is not a label,
                since setting text on a combo box or button would be a bug in
                the caller rather than something to silently ignore.
        """
        if not isinstance(self.value_widget, QLabel):
            raise TypeError("set_value requires a label-backed row")
        self.value_widget.setText(DASH if text is None else text)

    def set_colour(self, colour: str | None) -> None:
        """Tint the readout, or clear the tint when ``None``."""
        if not isinstance(self.value_widget, QLabel):
            return
        self.value_widget.setStyleSheet(f"color: {colour};" if colour else "")


class Panel(QFrame):
    """A collapsible titled section.

    Args:
        title: Header text.
        icon_name: Glyph shown in the header.
        collapsed: Whether it starts closed.
        parent: Optional parent.

    Signals:
        toggled: Emitted with the new expanded state.
    """

    toggled = pyqtSignal(bool)

    def __init__(
        self,
        title: str,
        icon_name: str | None = None,
        *,
        collapsed: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("panel")
        self._expanded = not collapsed

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._header = QWidget()
        self._header.setObjectName("panelHeader")
        self._header.setCursor(Qt.CursorShape.PointingHandCursor)
        self._header.setFixedHeight(22)
        header_layout = QHBoxLayout(self._header)
        header_layout.setContentsMargins(5, 0, 6, 0)
        header_layout.setSpacing(5)

        self._arrow = QLabel()
        self._arrow.setFixedWidth(9)
        header_layout.addWidget(self._arrow)

        if icon_name is not None:
            glyph = QLabel()
            glyph.setPixmap(icon(icon_name, 13).pixmap(13, 13))
            header_layout.addWidget(glyph)

        self._title = QLabel(title)
        self._title.setObjectName("panelTitle")
        header_layout.addWidget(self._title)
        header_layout.addStretch(1)

        self._badge = QLabel()
        self._badge.setProperty("mono", "true")
        self._badge.setProperty("dim", "true")
        header_layout.addWidget(self._badge)

        outer.addWidget(self._header)

        self._body = QWidget()
        self._body.setObjectName("panelBody")
        self._layout = QVBoxLayout(self._body)
        self._layout.setContentsMargins(7, 6, 7, 7)
        self._layout.setSpacing(4)
        outer.addWidget(self._body)

        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        self._header.mousePressEvent = self._on_header_click  # type: ignore[method-assign]
        self._refresh()

    # ------------------------------------------------------------- content
    def body(self) -> QVBoxLayout:
        """The layout callers add rows to."""
        return self._layout

    def add(self, widget: QWidget) -> QWidget:
        """Append a widget to the body and return it."""
        self._layout.addWidget(widget)
        return widget

    def add_row(self, name: str, widget: QWidget | None = None) -> FieldRow:
        """Append a ``label value`` row and return it."""
        row = FieldRow(name, widget)
        self._layout.addWidget(row)
        return row

    def add_button(self, text: str, icon_name: str | None = None, *, primary: bool = False) -> QPushButton:
        """Append a full-width button."""
        button = QPushButton(text)
        if icon_name:
            button.setIcon(icon(icon_name, 14))
        if primary:
            button.setProperty("primary", "true")
        self._layout.addWidget(button)
        return button

    def add_checkbox(self, text: str, checked: bool = False) -> QCheckBox:
        """Append a checkbox."""
        box = QCheckBox(text)
        box.setChecked(checked)
        self._layout.addWidget(box)
        return box

    def add_choice(self, name: str, options: list[str]) -> QComboBox:
        """Append a labelled combo box and return it."""
        combo = QComboBox()
        combo.addItems(options)
        self._layout.addWidget(FieldRow(name, combo))
        return combo

    def set_badge(self, text: str | None) -> None:
        """Set the small right-aligned header annotation, e.g. a count."""
        self._badge.setText(text or "")

    # ------------------------------------------------------------- state
    def is_expanded(self) -> bool:
        """Whether the body is visible."""
        return self._expanded

    def set_expanded(self, expanded: bool) -> None:
        """Show or hide the body."""
        if expanded == self._expanded:
            return
        self._expanded = expanded
        self._refresh()
        self.toggled.emit(expanded)

    def _on_header_click(self, event: object) -> None:
        """Toggle when the header is clicked."""
        self.set_expanded(not self._expanded)

    def _refresh(self) -> None:
        """Sync the body visibility and the disclosure arrow."""
        self._body.setVisible(self._expanded)
        # Drawn as text rather than an icon: at 9 px a triangle glyph is one
        # shape, and a character renders it more crisply than a scaled path.
        self._arrow.setText("▾" if self._expanded else "▸")
        self._arrow.setProperty("dim", "true")
