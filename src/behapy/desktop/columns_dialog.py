"""The columns of the recordings of a project, edited in a dialog.

A column (``behapy.columns.Column``) gives each recording a value that
some of its names decide, such as the region of a label or the
condition of a subject. The dialog lists the columns of the project; a
column has a name, the recording levels that set it ("Set by") and a
table with a row per value of those levels that the recordings have,
whose values are typed or pasted. A value left empty is flagged: the
recordings that have it cannot be used with the column. The
preprocessing window keeps the columns in ``etc/columns.json`` of the
project (``Dataset.save_columns``), and event extraction offers them as
levels of the templates.
"""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from behapy.columns import Column
from behapy.dataset import RecordingId
from behapy.workbench import column_keys

from .theme import error_style

__all__ = ["ColumnsDialog"]

_LEVELS = tuple(RecordingId.LEVELS)
# the background of a value that is missing
_MISSING = QtGui.QColor(255, 196, 120, 110)


class ColumnsDialog(QtWidgets.QDialog):
    """Add, edit and remove the columns of the recordings.

    Args:
        columns: The ``Column`` of the project, in order.
        recordings: The recordings of the project, a MultiIndex of their
            five names (the index of ``ProjectSession.status``).

    ``columns()`` gives the columns as they are in the dialog (raising
    ValueError for one that ``Column`` refuses); the dialog is accepted
    only when they are all valid.
    """

    def __init__(self, columns, recordings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Columns of the recordings")
        self.resize(760, 480)
        self.recordings = recordings
        # each column as it is edited: its name, by and values
        self.items = [
            {"name": c.name, "by": tuple(c.by), "values": dict(c.values)} for c in columns
        ]
        self._filling = False

        self.list = QtWidgets.QListWidget()
        self.list.setMaximumWidth(200)
        self.list.currentRowChanged.connect(lambda _: self._show_item())
        add = QtWidgets.QPushButton("Add column")
        add.clicked.connect(self.add_column)
        self.remove_button = QtWidgets.QPushButton("Remove")
        self.remove_button.clicked.connect(self.remove_column)
        left = QtWidgets.QVBoxLayout()
        left.addWidget(self.list, 1)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(add)
        row.addWidget(self.remove_button)
        left.addLayout(row)

        self.name = QtWidgets.QLineEdit()
        self.name.setPlaceholderText("region")
        self.name.setToolTip("The name of the column, as it is named in the levels of the templates")
        self.name.textEdited.connect(self._name_edited)
        self.by = {}
        by_row = QtWidgets.QHBoxLayout()
        for level in _LEVELS:
            box = QtWidgets.QCheckBox(level)
            box.setToolTip(f"The value of the column is set by the {level} of a recording")
            box.toggled.connect(lambda _, level=level: self._by_edited())
            self.by[level] = box
            by_row.addWidget(box)
        by_row.addStretch(1)
        self.table = QtWidgets.QTableWidget()
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.itemChanged.connect(self._value_edited)
        self.table.installEventFilter(self)
        self.note = QtWidgets.QLabel("")
        self.note.setWordWrap(True)
        form = QtWidgets.QFormLayout()
        form.addRow("Name", self.name)
        form.addRow("Set by", by_row)
        self.editor = QtWidgets.QWidget()
        right = QtWidgets.QVBoxLayout(self.editor)
        right.setContentsMargins(0, 0, 0, 0)
        right.addLayout(form)
        right.addWidget(QtWidgets.QLabel(
            "The value for each, typed or pasted (Ctrl+V fills the cells down from the one chosen):"
        ))
        right.addWidget(self.table, 1)
        right.addWidget(self.note)

        self.empty = QtWidgets.QLabel(
            "The project has no columns. A column gives each recording a value that its names "
            "decide, such as the region of a label or the condition of a subject; the templates "
            "can then name it as a level, in Groups, Pooling levels or Group levels."
        )
        self.empty.setWordWrap(True)
        self.pages = QtWidgets.QStackedWidget()
        self.pages.addWidget(self.empty)
        self.pages.addWidget(self.editor)

        self.error = QtWidgets.QLabel("")
        self.error.setWordWrap(True)
        self.error.setStyleSheet(error_style())
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Save
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        body = QtWidgets.QHBoxLayout()
        body.addLayout(left)
        body.addWidget(self.pages, 1)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(body, 1)
        layout.addWidget(self.error)
        layout.addWidget(buttons)
        for item in self.items:
            self.list.addItem(item["name"])
        if self.items:
            self.list.setCurrentRow(0)
        self._show_item()

    # ------------------------------------------------------------------
    # The columns

    def current(self) -> dict | None:
        row = self.list.currentRow()
        return self.items[row] if 0 <= row < len(self.items) else None

    def add_column(self) -> None:
        """A new column, set by the label until another level is chosen."""
        taken = {item["name"] for item in self.items}
        name, k = "column", 1
        while name in taken:
            k += 1
            name = f"column{k}"
        self.items.append({"name": name, "by": ("label",), "values": {}})
        self.list.addItem(name)
        self.list.setCurrentRow(len(self.items) - 1)
        self.name.setFocus()
        self.name.selectAll()

    def remove_column(self) -> None:
        row = self.list.currentRow()
        if not 0 <= row < len(self.items):
            return
        del self.items[row]
        self.list.takeItem(row)
        self._show_item()

    def _show_item(self) -> None:
        item = self.current()
        self.pages.setCurrentIndex(0 if item is None else 1)
        self.remove_button.setEnabled(item is not None)
        if item is None:
            return
        self._filling = True
        self.name.setText(item["name"])
        for level, box in self.by.items():
            box.setChecked(level in item["by"])
        self._filling = False
        self._fill_table()

    def _name_edited(self, text: str) -> None:
        item = self.current()
        if item is None:
            return
        item["name"] = text.strip()
        self.list.currentItem().setText(item["name"])
        header = QtWidgets.QTableWidgetItem(item["name"] or "value")
        self.table.setHorizontalHeaderItem(len(item["by"]), header)
        self.error.setText("")

    def _by_edited(self) -> None:
        item = self.current()
        if item is None or self._filling:
            return
        by = tuple(level for level in _LEVELS if self.by[level].isChecked())
        if by != item["by"]:
            # the values were those of other keys
            item["values"] = {}
        item["by"] = by
        self._fill_table()

    def keys(self, item: dict) -> list:
        """The rows of the table of a column: the values of its levels that
        the recordings have, then those that only its values have."""
        found = column_keys(self.recordings, item["by"]) if item["by"] else []
        extra = [key for key in item["values"] if key not in set(found)]
        return found + extra

    def _fill_table(self) -> None:
        item = self.current()
        self._filling = True
        self.table.clear()
        by = item["by"] if item else ()
        keys = self.keys(item) if item else []
        found = set(column_keys(self.recordings, by)) if by else set()
        self.table.setColumnCount(len(by) + 1)
        self.table.setHorizontalHeaderLabels([*by, item["name"] if item and item["name"] else "value"])
        self.table.setRowCount(len(keys))
        for row, key in enumerate(keys):
            parts = key if isinstance(key, tuple) else (key,)
            for col, part in enumerate(parts):
                cell = QtWidgets.QTableWidgetItem(str(part))
                cell.setFlags(cell.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
                if key not in found:
                    font = cell.font()
                    font.setItalic(True)
                    cell.setFont(font)
                    cell.setToolTip("No recording of the project has this value")
                self.table.setItem(row, col, cell)
            self.table.setItem(row, len(by), QtWidgets.QTableWidgetItem(item["values"].get(key, "")))
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setStretchLastSection(True)
        self._filling = False
        self._mark_missing()

    def _value_edited(self, cell: QtWidgets.QTableWidgetItem) -> None:
        item = self.current()
        if self._filling or item is None or cell.column() != len(item["by"]):
            return
        key = self.keys(item)[cell.row()]
        text = cell.text().strip()
        if text:
            item["values"][key] = text
        else:
            item["values"].pop(key, None)
        self.error.setText("")
        self._mark_missing()

    def _mark_missing(self) -> None:
        """Flag the values that are missing, in the table and in a note."""
        item = self.current()
        if item is None:
            return
        if not item["by"]:
            self.note.setStyleSheet(error_style())
            self.note.setText("Choose the recording levels that set the value of the column.")
            return
        found = column_keys(self.recordings, item["by"])
        missing = [key for key in found if key not in item["values"]]
        column = len(item["by"])
        self._filling = True
        for row, key in enumerate(self.keys(item)):
            cell = self.table.item(row, column)
            if cell is not None:
                cell.setBackground(_MISSING if key in missing else QtGui.QBrush())
        self._filling = False
        name = item["name"] or "value"
        what = f"{item['by'][0]}s" if len(item["by"]) == 1 else f"values of the {' and '.join(item['by'])}"
        if missing:
            n = len(missing)
            self.note.setStyleSheet(error_style(warning=True))
            self.note.setText(
                f"{n} of the {len(found)} {what} {'has' if n == 1 else 'have'} no {name} yet: "
                f"{'its' if n == 1 else 'their'} recordings cannot be fitted with {name} as a level."
            )
        else:
            self.note.setStyleSheet("")
            every = f"{item['by'][0]}" if len(item["by"]) == 1 else f"value of the {' and '.join(item['by'])}"
            self.note.setText(f"Every {every} has a {name} ({len(found)}).")

    def eventFilter(self, watched, event) -> bool:
        if (
            watched is self.table
            and event.type() == QtCore.QEvent.Type.KeyPress
            and event.matches(QtGui.QKeySequence.StandardKey.Paste)
        ):
            self.paste(QtWidgets.QApplication.clipboard().text())
            return True
        return super().eventFilter(watched, event)

    def paste(self, text: str) -> None:
        """Fill the values from the chosen row down, one line of ``text``
        each (the last cell of a line copied from a sheet)."""
        item = self.current()
        if item is None:
            return
        lines = [line.split("\t")[-1].strip() for line in text.splitlines()]
        while lines and not lines[-1]:
            lines.pop()
        start = max(self.table.currentRow(), 0)
        column = len(item["by"])
        for k, value in enumerate(lines):
            row = start + k
            if row >= self.table.rowCount():
                break
            self.table.item(row, column).setText(value)

    # ------------------------------------------------------------------
    # The result

    def columns(self) -> list:
        """The columns as ``Column``, in order; a value left empty is
        left out of its values.

        Raises:
            ValueError: If a column has no name, the name of a recording
                level or of another column, or ``Column`` refuses it.
        """
        out = []
        names = []
        for item in self.items:
            name = item["name"]
            if not name:
                raise ValueError("A column has no name.")
            if name in _LEVELS:
                raise ValueError(f"A column cannot be called {name!r}: a level has that name.")
            if name in names:
                raise ValueError(f"Two columns are called {name!r}.")
            if not item["by"]:
                raise ValueError(f"Choose the levels that set the column {name!r}.")
            names.append(name)
            out.append(Column(name, item["by"], item["values"]))
        return out

    def accept(self) -> None:
        try:
            self.columns()
        except (ValueError, TypeError) as e:
            self.error.setText(str(e))
            return
        super().accept()
