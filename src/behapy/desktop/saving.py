"""The result bar of a tab of results, and the dialogs that save a result
as an analysis of the project and export it.

Each tab of results of the event extraction window (the ERTs, the
templates) holds its own result: the last run of its kind, or a saved
analysis of that kind opened. Its ``ResultBar``, on top of the tab, says
what the result is and its state as a pill (nothing yet, not saved,
saved, a saved analysis opened, out of date), and holds Save and
Export. Save opens ``SaveDialog``: the name, the folder that the
analysis goes to, the files that go in it and what each holds, what is
not saved, and a warning when the name is that of a saved analysis,
which the save replaces. ``ExportDialog`` asks for the format and the
folder of an export. The dialogs call back to save or to export, and
stay open with the error when that fails. ``table_notes`` and
``result_counts`` say in words what the tables of a result hold.
"""

from __future__ import annotations

import datetime
from html import escape as _escape

from PySide6 import QtCore, QtGui, QtWidgets

from behapy.dataset import RecordingId

from . import export as _export
from .theme import colors, error_style

__all__ = [
    "ExportDialog", "ResultBar", "SaveDialog", "escape", "result_counts", "table_notes", "when_text",
]

_LEVELS = list(RecordingId.LEVELS)
# the most names of event types said in a line
_MOST_NAMES = 6


def escape(text) -> str:
    """Text to put in rich text: ``&``, ``<`` and ``>`` escaped."""
    return _escape(str(text), quote=False)


def _n(n: int, word: str) -> str:
    """A number of things: 1 event, 2 events."""
    return f"{n} {word}{'' if n == 1 else 's'}"


def _names(names) -> str:
    """Names in a line, the first few of many."""
    names = [str(name) for name in names]
    if len(names) > _MOST_NAMES:
        return ", ".join(names[:_MOST_NAMES]) + f" and {len(names) - _MOST_NAMES} more"
    return ", ".join(names)


def _types(frame) -> list:
    return sorted(set(frame.index.get_level_values("event_id")))


def _groups(frame) -> list:
    """The levels of templates other than ``event_id`` and ``offset``."""
    return [name for name in frame.index.names if name not in ("event_id", "offset")]


def _n_traces(erts) -> int:
    """The number of events of traces of ``extract_erts``."""
    return int(erts.droplevel(["time", "offset"]).index.unique().size) if len(erts) else 0


def _total(frame) -> int:
    return int(frame.to_numpy().sum()) if frame is not None and frame.size else 0


def result_counts(tables: dict) -> str:
    """The events and types of the tables of a result, in words: "3379
    events of 2 types"; "" for tables of neither ERTs nor templates."""
    if "erts" in tables:
        erts = tables["erts"]
        return f"{_n(_n_traces(erts), 'event')} of {_n(len(_types(erts)), 'type')}"
    if "templates" in tables:
        total = _total(tables.get("n_events"))
        return f"{_n(total, 'event')} of {_n(len(_types(tables['templates'])), 'type')}"
    return ""


def table_notes(tables: dict) -> list:
    """What each table of a result holds, in words: ``(name, text)`` per
    table, in the order of the tables."""
    notes = []
    for name, frame in tables.items():
        if name == "erts":
            types = _types(frame)
            text = (f"the traces of {_n(_n_traces(frame), 'event')} of {_n(len(types), 'type')} "
                    f"({_names(types)}), each cut to its window")
        elif name == "templates":
            types = _types(frame)
            groups = _groups(frame)
            if not groups:
                per = "one of all recordings"
            elif groups == _LEVELS:
                per = "one per recording"
            else:
                per = "one per " + " × ".join(groups)
            text = f"the templates of {_n(len(types), 'event type')} ({_names(types)}), {per}"
        elif name == "intercepts":
            text = f"the constant of each of the {_n(len(frame), 'recording')}"
        elif name == "n_events":
            text = (f"the number of events of each type placed in each recording "
                    f"({_total(frame)} in all)")
        elif name == "n_unmatched":
            text = (f"the number of events of each recording skipped, with no sample at "
                    f"their onset ({_total(frame)} in all)")
        elif name == "scales":
            text = f"the scale of each of the {_n(len(frame), 'event')}"
            if "status" in frame.columns:
                text += f" ({int((frame['status'] == 'ok').sum())} fitted)"
        elif name.startswith("group_templates_"):
            groups = _groups(frame)
            if groups:
                text = (f"the templates of the groups per {' × '.join(groups)}, which those "
                        f"below are pulled towards")
            else:
                text = "the template of all recordings, which the groups are pulled towards"
        else:
            text = f"a table of {_n(len(frame), 'row')}"
        notes.append((name, text))
    return notes


def when_text(when: datetime.datetime, now: datetime.datetime | None = None) -> str:
    """A time to the minute: "12:41" today, "14 Dec 16:02" this year,
    "14 Dec 2025 16:02" before."""
    now = now or datetime.datetime.now()
    if when.date() == now.date():
        return when.strftime("%H:%M")
    if when.year == now.year:
        return f"{when.day} {when.strftime('%b %H:%M')}"
    return f"{when.day} {when.strftime('%b %Y %H:%M')}"


class _Line(QtWidgets.QLabel):
    """A label of rich text that asks for the width of its text in one
    line, and wraps only when it gets less."""

    def sizeHint(self) -> QtCore.QSize:
        hint = super().sizeHint()
        document = QtGui.QTextDocument()
        document.setDefaultFont(self.font())
        document.setDocumentMargin(0)
        document.setHtml(self.text())
        margins = self.contentsMargins()
        width = int(document.idealWidth()) + 2 + 2 * self.margin() + margins.left() + margins.right()
        return QtCore.QSize(width, hint.height())


def _pill_style(tone) -> str:
    return (f"QLabel {{ background: {tone.pill}; color: {tone.text}; border-radius: 9px; "
            f"padding: 1px 8px; font-weight: 600; }}")


def _box_style(tone) -> str:
    return (f"QLabel {{ background: {tone.background}; border: 1px solid {tone.border}; "
            f"border-radius: 4px; padding: 6px 8px; color: {tone.text}; }}")


class ResultBar(QtWidgets.QFrame):
    """The bar on top of a tab of results: what the result of the tab is,
    its state as a pill, and the buttons that save it, export it and run
    it again.

    Args:
        run: The name of the results in a sentence: "ERTs", "templates".

    Attributes:
        state: ``"none"`` (no result yet), ``"not saved"``, ``"saved"``,
            ``"opened"`` (a saved analysis opened) or ``"out of date"``.

    Signals:
        saveClicked, exportClicked, runClicked: Its buttons were clicked.
        showSavedClicked: "Show in Saved analyses" was clicked.
    """

    saveClicked = QtCore.Signal()
    exportClicked = QtCore.Signal()
    runClicked = QtCore.Signal()
    showSavedClicked = QtCore.Signal()

    def __init__(self, run: str, parent=None):
        super().__init__(parent)
        self.setObjectName("resultBar")
        self.run_name = run
        self.state = "none"
        self._tone = "quiet"
        self._note_error = False
        self.text = _Line()
        self.text.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.text.setWordWrap(True)
        self.saved_pill = QtWidgets.QLabel()
        self.stale_pill = QtWidgets.QLabel()
        for pill in (self.saved_pill, self.stale_pill):
            pill.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.link = QtWidgets.QLabel()
        self.link.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.link.setToolTip("Select it in the list of the saved analyses, on the left")
        self.link.linkActivated.connect(lambda _: self.showSavedClicked.emit())
        self.run_button = QtWidgets.QPushButton("Run again")
        self.run_button.setToolTip(
            f"Run the {run} again with the data, the events and the form as they are now"
        )
        self.run_button.clicked.connect(self.runClicked)
        self.save_button = QtWidgets.QPushButton("Save to the project…")
        self.save_button.clicked.connect(self.saveClicked)
        self.export_button = QtWidgets.QPushButton("Export…")
        self.export_button.setToolTip(
            f"Write the tables of these {run}, their recipe (recipe.json) and the script that "
            f"makes them (script.py) into a folder"
        )
        self.export_button.clicked.connect(self.exportClicked)
        # what a save or an export did, under the line
        self.note = QtWidgets.QLabel()
        self.note.setWordWrap(True)
        self.note.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.note.hide()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 6, 4)
        layout.setSpacing(2)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.text, 0)
        for widget in (self.saved_pill, self.stale_pill, self.link):
            row.addWidget(widget, 0, QtCore.Qt.AlignmentFlag.AlignVCenter)
        row.addStretch(1)
        for button in (self.run_button, self.save_button, self.export_button):
            row.addWidget(button, 0, QtCore.Qt.AlignmentFlag.AlignVCenter)
        layout.addLayout(row)
        layout.addWidget(self.note)
        self.show_none("")

    def pills(self) -> list:
        """The texts of the pills shown."""
        return [pill.text() for pill in (self.saved_pill, self.stale_pill) if not pill.isHidden()]

    def show_none(self, hint: str) -> None:
        """No result yet: a hint of how to make one, as rich text."""
        self.state = "none"
        self._tone = "quiet"
        self.text.setText(hint)
        self.saved_pill.hide()
        self.stale_pill.hide()
        self.link.hide()
        self.run_button.hide()
        self._save_button("Save to the project…", False,
                          f"Run the {self.run_name} first, then save them to the project (Ctrl+S)")
        self.export_button.setEnabled(False)
        self.refresh_colors()

    def show_result(self, text: str, *, name: str | None, opened: bool, stale: str | None,
                    can_run: bool) -> None:
        """A result.

        Args:
            text: What the result is, as rich text.
            name: The name of the analysis it is saved as, or None.
            opened: Whether it is a saved analysis opened, which has no
                run to save.
            stale: What changed since it ran ("the events changed"), or
                None while it is up to date.
            can_run: Whether its run can run again now.
        """
        run = self.run_name
        self.text.setText(text)
        self.saved_pill.setVisible(name is not None)
        self.link.setVisible(name is not None)
        if name is not None:
            self.saved_pill.setText(f"Saved analysis {name}" if opened else f"Saved as {name}")
        elif stale is None:
            self.saved_pill.setText("Not saved")
            self.saved_pill.show()
        self.stale_pill.setVisible(stale is not None)
        if stale is not None:
            self.stale_pill.setText(f"Out of date: {stale}")
        self.run_button.setVisible(stale is not None)
        self.run_button.setEnabled(can_run)
        if opened:
            self.state = "out of date" if stale else "opened"
            self._save_button(
                "Save to the project…", False,
                "A saved analysis opened is saved already: run it again to save a new result",
            )
        elif stale is not None:
            self.state = "out of date"
            self._save_button(
                "Save as they ran…", True,
                f"Save these {run} as they ran, with the recipe they ran with, not the forms "
                f"as they are now (Ctrl+S)",
            )
        elif name is not None:
            self.state = "saved"
            self._save_button(
                "Save as…", True,
                f"Save these {run} again, as another analysis or in place of one (Ctrl+S)",
            )
        else:
            self.state = "not saved"
            self._save_button("Save to the project…", True,
                              f"Save these {run} as an analysis of the project (Ctrl+S)")
            self.save_button.setDefault(True)
        self.export_button.setEnabled(True)
        if stale is not None:
            self._tone = "stale"
        elif name is not None:
            self._tone = "good"
        else:
            self._tone = "notice"
        self.refresh_colors()

    def _save_button(self, text: str, enabled: bool, tip: str) -> None:
        self.save_button.setText(text)
        self.save_button.setEnabled(enabled)
        self.save_button.setToolTip(tip)
        self.save_button.setDefault(False)

    def message(self, text: str, error: bool = False) -> None:
        """Say what a save or an export did, under the line; "" says
        nothing."""
        self._note_error = error
        self.note.setText(text)
        self.note.setStyleSheet(error_style() if error else "")
        self.note.setVisible(bool(text))

    def refresh_colors(self) -> None:
        """Draw the bar in the colours of its state, in the mode of the app."""
        c = colors()
        tone = getattr(c, self._tone)
        self.setStyleSheet(
            f"QFrame#resultBar {{ background: {tone.background}; border: 1px solid {tone.border}; "
            f"border-radius: 4px; }}"
        )
        self.text.setStyleSheet(f"color: {c.muted}" if self._tone == "stale" else "")
        saved = c.notice if self.saved_pill.text() == "Not saved" else c.good
        self.saved_pill.setStyleSheet(_pill_style(saved))
        self.stale_pill.setStyleSheet(_pill_style(c.stale))
        self.link.setText(f'<a href="saved" style="color: {c.link};">Show in Saved analyses</a>')
        if self.note.text():
            self.note.setStyleSheet(error_style() if self._note_error else "")


class SaveDialog(QtWidgets.QDialog):
    """The dialog that saves a result as an analysis of the project.

    It says what an analysis is, and holds its name, the folder it goes
    to, the files that go in it and what each holds, and what is not
    saved. When the name is that of a saved analysis it says so, and its
    button reads Replace. Its button calls ``save``; an error that it
    gives is shown, and the dialog stays open.

    Args:
        parent: The window.
        title: The title of the dialog.
        intro: What a save does, as rich text.
        name: The name to start with.
        folder: The folder of the analyses (``derivatives`` of the
            project), as text with a separator at its end.
        files: ``(file, text)`` of each file that goes in the folder.
        left_out: What is not saved, in words.
        stale: Why the result is saved as it ran, when it is out of
            date; None otherwise.
        existing: Gives the warning of a name that is that of a saved
            analysis, as rich text, or None for a free name.
        save: Saves under ``(name, overwrite)``; gives the error as
            text, or None when it saved.
    """

    def __init__(self, parent, *, title: str, intro: str, name: str, folder: str, files: list,
                 left_out: str, stale: str | None, existing, save):
        super().__init__(parent)
        self.setWindowTitle(title)
        self._folder = folder
        self._existing = existing
        self._save = save
        self.clash = False
        layout = QtWidgets.QVBoxLayout(self)
        self.intro = QtWidgets.QLabel(intro)
        self.intro.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.intro.setWordWrap(True)
        layout.addWidget(self.intro)
        form = QtWidgets.QFormLayout()
        self.name = QtWidgets.QLineEdit(name)
        self.name.setPlaceholderText("the name of the analysis")
        self.name.setToolTip("The name of the folder of the analysis in derivatives/ of the project")
        self.folder = QtWidgets.QLabel()
        self.folder.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.folder.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addRow("<b>Name</b>", self.name)
        form.addRow("<b>Folder</b>", self.folder)
        layout.addLayout(form)
        layout.addSpacing(6)
        layout.addWidget(QtWidgets.QLabel("<b>What goes in it</b>"))
        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setColumnStretch(1, 1)
        fixed = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont)
        self.files = []
        for row, (file, text) in enumerate(files):
            file_label = QtWidgets.QLabel(file)
            file_label.setFont(fixed)
            text_label = QtWidgets.QLabel(text)
            text_label.setWordWrap(True)
            grid.addWidget(file_label, row, 0, QtCore.Qt.AlignmentFlag.AlignTop)
            grid.addWidget(text_label, row, 1)
            self.files.append((file, text_label))
        layout.addLayout(grid)
        self.stale = QtWidgets.QLabel(stale or "")
        self.stale.setWordWrap(True)
        self.stale.setVisible(bool(stale))
        layout.addWidget(self.stale)
        self.left_out = QtWidgets.QLabel(left_out)
        self.left_out.setWordWrap(True)
        layout.addWidget(self.left_out)
        self.warning = QtWidgets.QLabel()
        self.warning.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.warning.setWordWrap(True)
        self.warning.hide()
        layout.addWidget(self.warning)
        self.error = QtWidgets.QLabel()
        self.error.setWordWrap(True)
        self.error.hide()
        layout.addWidget(self.error)
        # room to spare goes above the buttons, not between the lines
        layout.addStretch(1)
        self.buttons = QtWidgets.QDialogButtonBox()
        self.ok_button = self.buttons.addButton("Save", QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole)
        self.ok_button.setDefault(True)
        self.buttons.addButton(QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self.try_save)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.name.textChanged.connect(self._name_changed)
        self.setMinimumWidth(600)
        self.refresh_colors()
        self._name_changed()
        self.name.selectAll()

    def _name_changed(self) -> None:
        name = self.name.text().strip()
        folder = self.fontMetrics().elidedText(self._folder, QtCore.Qt.TextElideMode.ElideMiddle, 360)
        self.folder.setText(f"{escape(folder)}<b>{escape(name)}</b>")
        self.folder.setToolTip(self._folder + name)
        warning = self._existing(name) if name else None
        self.clash = warning is not None
        self.warning.setText(warning or "")
        self.warning.setVisible(self.clash)
        self.ok_button.setText("Replace" if self.clash else "Save")
        self.ok_button.setEnabled(bool(name))
        self.error.hide()

    def try_save(self) -> bool:
        """Save under the name; close when it saved, else show the error."""
        error = self._save(self.name.text().strip(), self.clash)
        if error is not None:
            self.error.setText(error)
            self.error.show()
            return False
        self.accept()
        return True

    def refresh_colors(self) -> None:
        """Draw the dialog in the colours of the mode of the app."""
        c = colors()
        self.left_out.setStyleSheet(f"color: {c.muted}")
        self.stale.setStyleSheet(error_style(warning=True))
        self.warning.setStyleSheet(_box_style(c.notice))
        self.error.setStyleSheet(error_style())


class ExportDialog(QtWidgets.QDialog):
    """The dialog that exports a result into a folder: its format and the
    folder. Its button calls ``export``; an error that it gives is shown,
    and the dialog stays open.

    Args:
        parent: The window.
        title: The title of the dialog.
        intro: What an export does, as rich text.
        tables: The names of the tables.
        extra: The other files written, such as ``recipe.json``.
        folder: The folder to start with, or "".
        fmt: The format to start with, one of ``export.FORMATS``.
        export: Exports into ``(folder, fmt)``; gives the error as
            text, or None when it exported.
    """

    def __init__(self, parent, *, title: str, intro: str, tables: list, extra: list, folder: str,
                 fmt: str, export):
        super().__init__(parent)
        self.setWindowTitle(title)
        self._tables = list(tables)
        self._extra = list(extra)
        self._export = export
        layout = QtWidgets.QVBoxLayout(self)
        self.intro = QtWidgets.QLabel(intro)
        self.intro.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.intro.setWordWrap(True)
        layout.addWidget(self.intro)
        form = QtWidgets.QFormLayout()
        self.format = QtWidgets.QComboBox()
        self.format.addItems(_export.FORMATS)
        self.format.setCurrentText(fmt)
        self.format.setToolTip("The format of the files of the tables")
        self.folder = QtWidgets.QLineEdit(folder)
        self.folder.setPlaceholderText("a folder outside the project")
        self.browse_button = QtWidgets.QPushButton("Browse…")
        self.browse_button.clicked.connect(self.browse)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.folder, 1)
        row.addWidget(self.browse_button)
        form.addRow("Format", self.format)
        form.addRow("Folder", row)
        layout.addLayout(form)
        self.writes = QtWidgets.QLabel()
        self.writes.setWordWrap(True)
        layout.addWidget(self.writes)
        self.error = QtWidgets.QLabel()
        self.error.setWordWrap(True)
        self.error.hide()
        layout.addWidget(self.error)
        layout.addStretch(1)
        self.buttons = QtWidgets.QDialogButtonBox()
        self.ok_button = self.buttons.addButton(
            "Export", QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole
        )
        self.ok_button.setDefault(True)
        self.buttons.addButton(QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self.try_export)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.format.currentIndexChanged.connect(lambda _: self._changed())
        self.folder.textChanged.connect(lambda _: self._changed())
        self.setMinimumWidth(520)
        self.refresh_colors()
        self._changed()

    def _changed(self) -> None:
        fmt = self.format.currentText()
        files = [f"{name}.{fmt}" for name in self._tables] + self._extra
        written = ", ".join(files[:-1]) + f" and {files[-1]}" if len(files) > 1 else "".join(files)
        self.writes.setText(
            f"Writes {written} into the folder; files of the same names there are replaced."
        )
        self.ok_button.setEnabled(bool(self.folder.text().strip()))
        self.error.hide()

    def browse(self) -> None:
        """Choose the folder in a dialog of the system."""
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Export into a folder", self.folder.text())
        if folder:
            self.folder.setText(QtCore.QDir.toNativeSeparators(folder))

    def try_export(self) -> bool:
        """Export; close when it exported, else show the error."""
        error = self._export(self.folder.text().strip(), self.format.currentText())
        if error is not None:
            self.error.setText(error)
            self.error.show()
            return False
        self.accept()
        return True

    def refresh_colors(self) -> None:
        """Draw the dialog in the colours of the mode of the app."""
        self.error.setStyleSheet(error_style())
