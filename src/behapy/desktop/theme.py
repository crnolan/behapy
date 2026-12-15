"""The colours of the plots, which follow the light or dark mode of the app.

pyqtgraph draws a plot in the colours it is given, not in those of the
window around it. ``colors()`` picks them from the palette of the
application: the background, the axes and their text, and the colours
that stand where light mode draws black or dark red. ``restyle(widget)``
gives every plot in a widget those colours, and ``theme().watch(window)``
restyles every plot of the app when the palette goes from light to dark
or back, as when the system changes its mode, and then emits
``theme().changed`` for the views to draw their curves again.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

__all__ = [
    "PALETTE", "STALE_OPACITY", "Colors", "Theme", "Tone", "colors", "error_style", "is_dark",
    "restyle", "theme", "type_color", "type_colors",
]


@dataclass(frozen=True)
class Tone:
    """The colours of a bar or a box in one state: its background and its
    border, and the background and the text of its pill (a short label
    with rounded ends)."""

    background: str
    border: str
    pill: str
    text: str


@dataclass(frozen=True)
class Colors:
    """The colours of the plots in one mode.

    Attributes:
        dark: Whether the mode is dark.
        background: Of a plot.
        foreground: Of the axes, their text and the titles.
        ink: Where light mode draws black: the fit of the templates and
            the template that the curves of a panel belong to.
        legend: The background of a legend, with its alpha.
        trace: The grey of the trace of a recording.
        error: The text of an error.
        warning: The text of a warning.
        muted: Text that says less, such as what a dialog leaves out.
        link: The text of a link.
        quiet: The result bar of a tab with no result yet.
        notice: The result bar of a result not saved, and a warning box.
        good: The result bar of a result saved.
        stale: The result bar of a result out of date.
    """

    dark: bool
    background: str
    foreground: tuple
    ink: str
    legend: tuple
    trace: str
    error: str
    warning: str
    muted: str
    link: str
    quiet: Tone
    notice: Tone
    good: Tone
    stale: Tone


LIGHT = Colors(
    dark=False, background="#ffffff", foreground=(150, 150, 150), ink="#000000",
    legend=(255, 255, 255, 190), trace="#707070", error="#c00000", warning="#b35c00",
    muted="#666666", link="#0b57d0",
    quiet=Tone("#f5f5f5", "#d6d6d6", "#e4e4e4", "#555555"),
    notice=Tone("#fff4e0", "#e9b96e", "#f6d9a4", "#6b4300"),
    good=Tone("#e9f5ea", "#9dcfa3", "#c6e6ca", "#1f5a2a"),
    stale=Tone("#efefef", "#c4c4c4", "#dcdcdc", "#4a4a4a"),
)
DARK = Colors(
    dark=True, background="#1e1e1e", foreground=(190, 190, 190), ink="#f2f2f2",
    legend=(40, 40, 40, 200), trace="#a0a0a0", error="#ff6b6b", warning="#f0a030",
    muted="#a8a8a8", link="#8ab4f8",
    quiet=Tone("#2a2a2a", "#454545", "#3a3a3a", "#c8c8c8"),
    notice=Tone("#382b16", "#7a5a22", "#5a4219", "#f3c97a"),
    good=Tone("#1b3220", "#3d6b45", "#2b4d31", "#a9dfb1"),
    stale=Tone("#2c2c2c", "#555555", "#454545", "#c4c4c4"),
)


def is_dark() -> bool:
    """Whether the app is in dark mode: its windows are darker than mid-grey."""
    app = QtWidgets.QApplication.instance()
    if app is None:
        return False
    return app.palette().color(QtGui.QPalette.ColorRole.Window).lightness() < 128


def colors() -> Colors:
    """The colours of the plots in the mode of the app now. In dark mode
    the background of a plot is that of a text field of the palette."""
    if not is_dark():
        return LIGHT
    base = QtWidgets.QApplication.instance().palette().color(QtGui.QPalette.ColorRole.Base)
    return replace(DARK, background=base.name())


# the opacity of a plot that is out of date
STALE_OPACITY = 0.35

# A palette that people with the common colour blindness tell apart
# (Okabe and Ito), in the order the types are listed
PALETTE = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9", "#E69F00", "#000000")


def type_color(n: int) -> str:
    """The colour of the n-th type of a list: black is white in dark mode."""
    color = PALETTE[n % len(PALETTE)]
    return colors().ink if color == "#000000" else color


def type_colors(types) -> dict:
    """The colour of each event type: that of its place among the sorted
    types, as the views and the trace of a recording colour them."""
    return {name: type_color(n) for n, name in enumerate(sorted(types))}


def error_style(warning: bool = False) -> str:
    """The style sheet of a label that shows an error, or a warning."""
    c = colors()
    return f"color: {c.warning if warning else c.error}"


def restyle(widget: QtWidgets.QWidget) -> None:
    """Give the plots in a widget, and the widget if it is one, the
    colours of the mode of the app: the background, the axes, the titles
    and the legends. Curves keep theirs."""
    c = colors()
    # what a plot made later takes when it is given no colour
    pg.setConfigOption("foreground", c.foreground)
    views = widget.findChildren(pg.GraphicsView)
    if isinstance(widget, pg.GraphicsView):
        views.append(widget)
    for view in views:
        view.setBackground(c.background)
        for item in view.scene().items():
            if isinstance(item, pg.AxisItem):
                item.setPen(c.foreground)
                item.setTextPen(c.foreground)
            elif isinstance(item, pg.LegendItem):
                item.setBrush(c.legend)
                item.setLabelTextColor(c.foreground)
                for _, label in item.items:
                    label.setText(label.text)
            elif isinstance(item, pg.PlotItem) and item.titleLabel.text:
                item.titleLabel.setText(item.titleLabel.text, color=c.foreground)


class Theme(QtCore.QObject):
    """Restyles the plots of the app when it goes from light to dark mode
    or back.

    ``watch(window)`` looks at the palette of a window: when it changes
    and the mode with it, every plot of every window is restyled and
    ``changed`` is emitted.
    """

    changed = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.dark = is_dark()
        hints = QtGui.QGuiApplication.styleHints()
        if hasattr(hints, "colorSchemeChanged"):
            # the palette follows the scheme after the signal
            hints.colorSchemeChanged.connect(lambda *_: QtCore.QTimer.singleShot(0, self.check))

    def watch(self, window: QtWidgets.QWidget) -> None:
        """Check the mode whenever the palette of a window changes."""
        window.installEventFilter(self)

    def eventFilter(self, watched, event) -> bool:
        if event.type() in (QtCore.QEvent.Type.PaletteChange, QtCore.QEvent.Type.ApplicationPaletteChange):
            QtCore.QTimer.singleShot(0, self.check)
        return False

    def check(self) -> None:
        """Restyle every plot and emit ``changed`` if the mode changed."""
        dark = is_dark()
        if dark == self.dark:
            return
        self.dark = dark
        for widget in QtWidgets.QApplication.topLevelWidgets():
            restyle(widget)
        self.changed.emit()


_THEME: Theme | None = None


def theme() -> Theme:
    """The one ``Theme`` of the application."""
    global _THEME
    app = QtWidgets.QApplication.instance()
    try:
        alive = _THEME is not None and _THEME.parent() is app
    except RuntimeError:  # the object of an app that is gone
        alive = False
    if not alive:
        _THEME = Theme(app)
    return _THEME
