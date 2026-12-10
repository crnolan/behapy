"""The forms of the app: the config of the project and the settings of a
recording."""

from __future__ import annotations

import logging
import re

from PySide6 import QtCore, QtWidgets

from behapy.config import CONFIG_FIELDS, ConfigField, PreprocessConfig
from behapy.dataset import Dataset

from .theme import error_style
from .widgets import DictTree

__all__ = ["ConfigForm", "RecordingSettingsForm", "parse_value", "value_text"]

logger = logging.getLogger(__name__)

# The sections of the config, each in a box of its own, in order
SECTIONS = (
    (None, "Downsample and start"),
    ("normalisation", "Normalisation"),
    ("detrend", "Detrend"),
    ("joint", "Joint fit"),
)
# The kinds whose value is a list; an empty field is null for a window
_LIST_KINDS = ("numbers or null", "window", "times")


def _number(value) -> str:
    return str(value) if isinstance(value, int) and not isinstance(value, bool) else repr(float(value))


def value_text(kind: str, value) -> str:
    """How a field of ``kind`` shows a value of the config."""
    if value is None:
        return ""
    if kind in _LIST_KINDS:
        return ", ".join(_number(v) for v in value)
    if kind in ("number", "number or null", "seconds"):
        return _number(value)
    return str(value)


def _numbers(text: str) -> list:
    parts = [p for p in re.split(r"[,\s]+", text.strip().strip("[]()")) if p]
    try:
        return [float(p) for p in parts]
    except ValueError:
        raise ValueError(f"{text!r} is not a list of numbers.") from None


def _steps_text(steps) -> str:
    """Fixed steps as the settings form shows them: the times, ``none``
    for none, and an empty field for those of the project (None)."""
    if steps is None:
        return ""
    return ", ".join(_number(s) for s in steps) if len(steps) else "none"


def parse_value(kind: str, text: str):
    """The value of the config that the text of a field of ``kind`` gives.

    An empty field is None for ``number or null`` and ``window``, and an
    empty list for the other lists, as the dashboard has it.

    Raises:
        ValueError: If the text is not a value of that kind.
    """
    text = text.strip()
    if kind == "whole":
        try:
            return int(text)
        except ValueError:
            raise ValueError(f"{text!r} is not a whole number.") from None
    if kind in ("number", "number or null", "seconds"):
        if not text:
            if kind != "number or null":
                raise ValueError("A number is needed.")
            return None
        try:
            return float(text)
        except ValueError:
            raise ValueError(f"{text!r} is not a number.") from None
    if kind in _LIST_KINDS:
        values = _numbers(text)
        if kind == "window" and not values:
            return None
        return values
    raise ValueError(f"A field of kind {kind!r} has no text.")


def _field_value(stored: dict, f: ConfigField):
    return stored[f.key] if f.section is None else stored[f.section][f.key]


class ConfigForm(QtWidgets.QWidget):
    """A field for every key of the preprocess config but
    ``default_derivative``, generated from ``CONFIG_FIELDS``.

    ``show_project(dataset)`` shows the config of a project. A changed field is
    put into the config with ``PreprocessConfig.with_overrides`` and the
    config is saved with ``Dataset.save_config``; a value the config
    refuses is not saved, the field goes back to the config's value and
    the form says why. A config that does not load is shown as an error,
    and the form cannot be edited until a project whose config loads is
    shown.

    Signals:
        saved(): The config was saved.
    """

    saved = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.config = PreprocessConfig()
        self._dataset: Dataset | None = None
        self._loading = False
        self.error = QtWidgets.QLabel()
        self.error.setWordWrap(True)
        self.error.setStyleSheet(error_style())
        self.error.hide()
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.error)
        self.fields: dict = {}
        for section, title in SECTIONS:
            box = QtWidgets.QGroupBox(title)
            form = QtWidgets.QFormLayout(box)
            for f in CONFIG_FIELDS:
                if f.section != section:
                    continue
                widget = self._widget(f)
                widget.setToolTip(f.help)
                label = QtWidgets.QLabel(f.label)
                label.setToolTip(f.help)
                form.addRow(label, widget)
                self.fields[(f.section, f.key)] = (f, widget)
            layout.addWidget(box)
        layout.addStretch(1)
        self.setEnabled(False)

    def _widget(self, f: ConfigField):
        if f.kind == "method":
            widget = QtWidgets.QComboBox()
            widget.addItems(list(f.choices))
            widget.currentTextChanged.connect(lambda text, f=f: self._changed(f, text))
        elif f.kind == "bool":
            widget = QtWidgets.QCheckBox()
            widget.toggled.connect(lambda on, f=f: self._changed(f, bool(on)))
        else:
            widget = QtWidgets.QLineEdit()
            if f.kind in _LIST_KINDS:
                widget.setPlaceholderText("none" if f.kind == "window" else "numbers, separated by commas")
            elif f.kind == "number or null":
                widget.setPlaceholderText("none")
            widget.editingFinished.connect(lambda f=f, w=widget: self._edited(f, w))
        return widget

    # -- showing

    def show_project(self, dataset: Dataset | None) -> bool:
        """Show the config of a project; None for none.

        Returns:
            Whether the config loaded.
        """
        self._dataset = None
        self.config = PreprocessConfig()
        if dataset is None:
            self._show_error("")
            self._set_widgets()
            self.setEnabled(False)
            return False
        try:
            self.config = dataset.load_config()
        except ValueError as e:
            self._show_error(f"The config of the project does not load: {e}")
            self._set_widgets()
            self.setEnabled(False)
            return False
        self._dataset = dataset
        self._show_error("")
        self._set_widgets()
        self.setEnabled(True)
        return True

    def _set_widgets(self) -> None:
        stored = self.config.to_dict()
        self._loading = True
        try:
            for f, widget in self.fields.values():
                value = _field_value(stored, f)
                if f.kind == "method":
                    widget.setCurrentText(str(value))
                elif f.kind == "bool":
                    widget.setChecked(bool(value))
                else:
                    widget.setText(value_text(f.kind, value))
        finally:
            self._loading = False

    def _show_error(self, text: str) -> None:
        self.error.setText(text)
        self.error.setVisible(bool(text))

    def field(self, section, key):
        """The widget of a key of the config."""
        return self.fields[(section, key)][1]

    # -- editing

    def _edited(self, f: ConfigField, widget) -> None:
        if self._loading:
            return
        stored = _field_value(self.config.to_dict(), f)
        if widget.text().strip() == value_text(f.kind, stored):
            return
        try:
            value = parse_value(f.kind, widget.text())
        except ValueError as e:
            self._refused(f, str(e))
            return
        self._changed(f, value)

    def _changed(self, f: ConfigField, value) -> None:
        if self._loading or self._dataset is None:
            return
        if value == _field_value(self.config.to_dict(), f):
            return
        overrides = {f.key: value} if f.section is None else {f.section: {f.key: value}}
        try:
            config = self.config.with_overrides(overrides)
            self._dataset.save_config(config)
        except ValueError as e:
            self._refused(f, str(e))
            return
        name = f.key if f.section is None else f"{f.section}.{f.key}"
        logger.info(f"The config of the project: {name} set to {value!r}.")
        self.config = config
        self._show_error("")
        self._set_widgets()
        self.saved.emit()

    def _refused(self, f: ConfigField, reason: str) -> None:
        self._show_error(f"{f.label}: {reason} Nothing was saved.")
        self._set_widgets()


class RecordingSettingsForm(QtWidgets.QWidget):
    """The seconds rejected at the start, the reference window and the
    fixed steps of the open recording, and what its settings file holds
    and the config it gets.

    The form shows; the window edits: ``startEdited``, ``windowEdited``
    and ``stepsEdited`` say what was typed, and the window hands it to
    the recording editor, so that the window and the steps can be undone
    as a gesture can.

    Signals:
        startEdited(object): The seconds rejected at the start, or None
            to take the setting of the project.
        windowEdited(object): ``(start, end)`` in s, or None to take the
            window of the project.
        stepsEdited(object): The fixed steps in s, a tuple; empty for
            none (typed as ``none``), or None to take those of the
            project (an empty field).
    """

    startEdited = QtCore.Signal(object)
    windowEdited = QtCore.Signal(object)
    stepsEdited = QtCore.Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._window = None
        self._steps = None
        self._reject_start = None
        self.reject_start = QtWidgets.QLineEdit()
        self.reject_start.setPlaceholderText("that of the project")
        self.start = QtWidgets.QLineEdit()
        self.end = QtWidgets.QLineEdit()
        self.steps = QtWidgets.QLineEdit()
        for w in (self.start, self.end):
            w.setPlaceholderText("that of the project")
        self.steps.setPlaceholderText("those of the project")
        self.clear_window = QtWidgets.QPushButton("Take the project's window")
        self.automatic = QtWidgets.QLabel()
        self.automatic.setWordWrap(True)
        self.message = QtWidgets.QLabel()
        self.message.setWordWrap(True)
        self.message.setStyleSheet(error_style())
        self.message.hide()
        self.tree = DictTree()
        form = QtWidgets.QFormLayout()
        form.addRow("Reject at the start (s)", self.reject_start)
        form.addRow("Reference window start (s)", self.start)
        form.addRow("Reference window end (s)", self.end)
        form.addRow("", self.clear_window)
        form.addRow("Fixed steps (s)", self.steps)
        help_text = QtWidgets.QLabel(
            "Empty fields take the setting of the project; 'none' in Fixed steps "
            "gives the recording no fixed steps. These settings are saved in the "
            "recording's settings file, which keeps its other keys."
        )
        help_text.setWordWrap(True)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.message)
        layout.addLayout(form)
        layout.addWidget(help_text)
        layout.addWidget(self.automatic)
        layout.addWidget(self.tree, 1)
        self.reject_start.editingFinished.connect(self._start_typed)
        self.start.editingFinished.connect(self._window_typed)
        self.end.editingFinished.connect(self._window_typed)
        self.steps.editingFinished.connect(self._steps_typed)
        self.clear_window.clicked.connect(lambda: self.windowEdited.emit(None))
        self.setEnabled(False)

    def show_recording(self, marks, settings: dict, effective: dict | None, problem: str = "") -> None:
        """Show the settings of the open recording; ``marks`` None for no
        recording.

        Args:
            marks: The editor's ``Marks``.
            settings: What the settings file holds.
            effective: The config the recording gets, in its dict form;
                None when it cannot be made.
            problem: Why the settings file does not load, or ``""``.
        """
        self.setEnabled(marks is not None)
        self._window = None if marks is None else marks.reference_window
        self._steps = None if marks is None else marks.fixed_steps
        self._reject_start = None if marks is None else settings.get("reject_start_s")
        self.reject_start.setText("" if self._reject_start is None else _number(self._reject_start))
        self.start.setText("" if self._window is None else _number(self._window[0]))
        self.end.setText("" if self._window is None else _number(self._window[1]))
        self.steps.setText(_steps_text(self._steps))
        project = None if effective is None else effective.get("joint", {}).get("fixed_steps")
        self.steps.setPlaceholderText(
            "those of the project"
            + ("" if self._steps is not None or project is None else f": {_steps_text(project)}")
        )
        self.set_message(problem)
        self.tree.clear()
        if marks is not None:
            self.tree.add_root("Settings file of the recording", settings, expand=2)
            if effective is not None:
                self.tree.add_root("Config the recording gets", effective, expand=1)

    def set_message(self, text: str) -> None:
        self.message.setText(text)
        self.message.setVisible(bool(text))

    def set_automatic(self, text: str) -> None:
        self.automatic.setText(text)

    def _start_typed(self) -> None:
        text = self.reject_start.text().strip()
        try:
            start_s = None if not text else float(text)
        except ValueError:
            self.set_message(f"{text!r} is not a number of seconds.")
            return
        self.set_message("")
        if start_s != self._reject_start:
            self.startEdited.emit(start_s)

    def _window_typed(self) -> None:
        start, end = self.start.text().strip(), self.end.text().strip()
        if not start and not end:
            window = None
        elif not start or not end:
            self.set_message("Set both ends of the reference window, or neither.")
            return
        else:
            try:
                window = tuple(sorted((float(start), float(end))))
            except ValueError:
                self.set_message("The ends of the reference window must be numbers.")
                return
        self.set_message("")
        if window != self._window:
            self.windowEdited.emit(window)

    def _steps_typed(self) -> None:
        text = self.steps.text().strip()
        try:
            if not text:
                steps = None
            elif text.lower() == "none":
                steps = ()
            else:
                steps = tuple(sorted(_numbers(text)))
        except ValueError as e:
            self.set_message(f"{e} Type the times, 'none', or nothing for those of the project.")
            return
        self.set_message("")
        if steps != self._steps:
            self.stepsEdited.emit(steps)
