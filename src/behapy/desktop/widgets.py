"""Small widgets of the app: a table of a DataFrame, a tree of a dict,
and the log pane."""

from __future__ import annotations

import logging
import math
import time

import numpy as np
import pandas as pd
from PySide6 import QtCore, QtGui, QtWidgets

from .theme import colors

__all__ = ["DictTree", "FrameModel", "LogPane", "QtLogHandler", "cell_text"]

# A list or array of numbers is shown on one line up to this length
_INLINE = 12
# The most items of a list that a tree shows
_MAX_ITEMS = 500


def cell_text(value) -> str:
    """How a table cell shows a value."""
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else ""
    if isinstance(value, dict):
        return ", ".join(f"{k}: {v}" for k, v in value.items())
    if isinstance(value, (tuple, list)):
        return ", ".join(str(v) for v in value)
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value)


class FrameModel(QtCore.QAbstractTableModel):
    """A DataFrame as a table that cannot be edited: the levels of its
    index first, then its columns.

    Args:
        frame: The frame; None for an empty table.
        headers: Column name to the header shown, for those to rename.
    """

    def __init__(self, frame: pd.DataFrame | None = None, headers: dict | None = None, parent=None):
        super().__init__(parent)
        self._headers = dict(headers or {})
        self.set_frame(frame)

    def set_frame(self, frame: pd.DataFrame | None) -> None:
        self.beginResetModel()
        self._frame = pd.DataFrame() if frame is None else frame
        plain = isinstance(self._frame.index, pd.RangeIndex) and self._frame.index.name is None
        self._flat = self._frame if plain else self._frame.reset_index()
        self._cells = [[cell_text(v) for v in row] for row in self._flat.itertuples(index=False)]
        self.endResetModel()

    def frame(self) -> pd.DataFrame:
        return self._frame

    def key(self, row: int):
        """The index of the frame at ``row``."""
        return self._frame.index[row]

    def row_of(self, key) -> int | None:
        """The row of an index of the frame, or None."""
        try:
            return int(self._frame.index.get_loc(key))
        except (KeyError, TypeError):
            return None

    def rowCount(self, parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(self._cells)

    def columnCount(self, parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(self._flat.columns)

    def data(self, index, role=QtCore.Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        if role in (QtCore.Qt.ItemDataRole.DisplayRole, QtCore.Qt.ItemDataRole.ToolTipRole):
            return self._cells[index.row()][index.column()]
        return None

    def headerData(self, section, orientation, role=QtCore.Qt.ItemDataRole.DisplayRole):
        if role != QtCore.Qt.ItemDataRole.DisplayRole:
            return None
        if orientation == QtCore.Qt.Orientation.Horizontal:
            name = str(self._flat.columns[section])
            return self._headers.get(name, name)
        return str(section + 1)


def _is_scalar(value) -> bool:
    return value is None or isinstance(value, (str, bytes, bool, int, float, np.generic))


def _short(value) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, np.floating):
        return f"{float(value):.6g}"
    return str(value)


class DictTree(QtWidgets.QTreeWidget):
    """Nested dicts and lists as a tree of keys and values."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setColumnCount(2)
        self.setHeaderLabels(["Key", "Value"])
        self.setAlternatingRowColors(True)
        self.header().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)

    def add_root(self, title: str, value, expand: int = 1) -> QtWidgets.QTreeWidgetItem:
        """Add ``value`` under a top item named ``title``, its first
        ``expand`` levels open."""
        item = QtWidgets.QTreeWidgetItem([title, ""])
        self.addTopLevelItem(item)
        self._fill(item, value)
        self._expand(item, expand)
        return item

    def _expand(self, item, depth):
        if depth <= 0:
            return
        item.setExpanded(True)
        for i in range(item.childCount()):
            self._expand(item.child(i), depth - 1)

    def _fill(self, item, value) -> None:
        if isinstance(value, dict):
            if not value:
                item.setText(1, "(empty)")
            for key, inner in value.items():
                self._add(item, str(key), inner)
            return
        if isinstance(value, np.ndarray):
            if value.size <= _INLINE:
                item.setText(1, ", ".join(_short(v) for v in value.ravel()))
            else:
                item.setText(1, f"array of shape {value.shape}")
            return
        if isinstance(value, (list, tuple)):
            if all(_is_scalar(v) for v in value) and len(value) <= _INLINE:
                item.setText(1, "[" + ", ".join(_short(v) for v in value) + "]")
                return
            item.setText(1, f"{len(value)} items")
            for i, inner in enumerate(value[:_MAX_ITEMS]):
                self._add(item, str(i), inner)
            if len(value) > _MAX_ITEMS:
                QtWidgets.QTreeWidgetItem(item, ["…", f"{len(value) - _MAX_ITEMS} more"])
            return
        item.setText(1, _short(value))

    def _add(self, parent, key, value):
        child = QtWidgets.QTreeWidgetItem(parent, [key, ""])
        self._fill(child, value)
        return child

    def find(self, *path) -> QtWidgets.QTreeWidgetItem | None:
        """The item at a path of keys from a top item, or None."""
        items = [self.topLevelItem(i) for i in range(self.topLevelItemCount())]
        item = None
        for key in path:
            item = next((i for i in items if i.text(0) == key), None)
            if item is None:
                return None
            items = [item.child(i) for i in range(item.childCount())]
        return item


class _Emitter(QtCore.QObject):
    record = QtCore.Signal(int, str, str, float)


class QtLogHandler(logging.Handler):
    """Hands the log records of this process to the window, through a
    signal (``emitter.record``), so that records of other threads arrive
    in the window's thread."""

    def __init__(self, level=logging.INFO):
        super().__init__(level)
        self.emitter = _Emitter()

    def emit(self, record):
        try:
            message = record.getMessage()
            if record.exc_info:
                message += "\n" + self.formatException(record.exc_info)
            self.emitter.record.emit(record.levelno, record.name, message, record.created)
        except Exception:  # pragma: no cover
            self.handleError(record)


class LogPane(QtWidgets.QPlainTextEdit):
    """The log of the window: its own records and those of its jobs."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setMaximumBlockCount(5000)
        self.entries: list[tuple] = []

    def add(self, level: int, logger: str, message: str, created: float | None = None,
            source: str = "") -> None:
        """Add one record; ``source`` names the job it came from."""
        created = time.time() if created is None else created
        self.entries.append((level, logger, message, source))
        stamp = time.strftime("%H:%M:%S", time.localtime(created))
        where = f" [{source}]" if source else ""
        text = f"{stamp} {logging.getLevelName(level)}{where} {logger}: {message}"
        c = colors()
        color = {logging.WARNING: c.warning, logging.ERROR: c.error, logging.CRITICAL: c.error}.get(level)
        fmt = QtGui.QTextCharFormat()
        if color:
            fmt.setForeground(QtGui.QColor(color))
        cursor = self.textCursor()
        cursor.movePosition(QtGui.QTextCursor.MoveOperation.End)
        if not self.document().isEmpty():
            cursor.insertBlock()
        cursor.insertText(text, fmt)
        self.setTextCursor(cursor)
        self.ensureCursorVisible()

    def text(self) -> str:
        return self.toPlainText()
