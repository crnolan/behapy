"""The forms of event extraction: the steps of an events recipe, and the
arguments of the event-related transients (ERTs) and of the templates.

Each form shows the values of a recipe of ``behapy.workbench`` as text
and gives them back; what the recipe refuses is shown by the window,
with the recipe's own message. The text forms:

- names: ``"mag, pel"``;
- a window: ``"-1, 2"``, or one per event type,
  ``"REWmag: -1, 2; pel: -0.5, 1.5"`` (the windows as text);
- the names of a relabel step: one line per value of the level,
  ``"RDMS: rlp=ipsilp, llp=contralp"``;
- the levels of a ``Group`` or ``Shrink``: empty for the default (the
  recording site), ``"()"`` for no level, ``"subject, label"`` for one
  grouping, ``"subject, label; cohort"`` for nested pooling levels
  (Shrink);
- the groups of a ``Shrink``: ``"subject, label, task"``, empty for all
  recordings in one group;
- the penalty of a ``Shrink``: ``"cv"``, or numbers in events, one per
  edge of the tree, each a number or a list per event type:
  ``"30, inf"``, ``"[30, 60], inf"``.

The traces and the templates take one set of windows (``TypeWindows``):
the types after the steps of the events recipe, with the window of each,
and for the traces the baseline of each. Every type has the window of
all types until it is given its own. Each run checks the types it takes
(``TypeChecks``), in a table (``WindowTable``): the types of the traces
are opt-in (each comes unchecked) and those of the templates come
checked. The table of the traces edits the windows, and the panels of
the view of the traces (``behapy.desktop.window_panels``), one per type
checked, drag them on the traces; that of the templates shows them. The
forms of the runs signal ``changed`` when any of their fields changes.
"""

from __future__ import annotations

import ast
import math
import re

from PySide6 import QtCore, QtGui, QtWidgets

from behapy.dataset import RecordingId
from behapy.templates import Group, Shrink
from behapy.workbench import (
    CombineTypes,
    EventEnds,
    FindEvents,
    KeepEvents,
    LeaveOutEvents,
    Relabel,
    SelectTypes,
)
from behapy.workbench.recipes import (
    BASIS_FUNCTIONS,
    MARGIN,
    basis_matrix,
    basis_peaks,
    basis_size,
    basis_spec,
    default_basis,
)

from .theme import error_style, type_colors

__all__ = [
    "CombineTypesForm",
    "BASE_END",
    "BASE_START",
    "BASIS",
    "BASIS_KINDS",
    "BasisDialog",
    "CHECK_TYPES",
    "NO_TYPES",
    "TypeBases",
    "USE_TYPES",
    "VALUES",
    "basis_text",
    "END",
    "ErtForm",
    "EventEndsForm",
    "FindEventsForm",
    "KeepEventsForm",
    "LeaveOutEventsForm",
    "RESET",
    "RelabelForm",
    "STEP_FORMS",
    "START",
    "SelectTypesForm",
    "StepDialog",
    "TemplateForm",
    "TypeChecks",
    "TypeWindows",
    "WindowTable",
    "WindowTextDialog",
    "describe_step",
    "levels_text",
    "names_text",
    "parse_levels",
    "parse_names",
    "parse_penalty",
    "parse_relabel",
    "parse_window",
    "penalty_text",
    "relabel_text",
    "type_colors",
    "window_text",
]

_POOLINGS = {
    "recording": "One template per recording",
    "all": "One template for all recordings",
    "group": "One template per group (Group)",
    "shrink": "Per recording, shrunk towards its groups (Shrink)",
}
# what the run of the ERTs asks for while no type is checked: its button
# says it, and the form refuses with it
CHECK_TYPES = "Check the event types to cut"
# what the runs ask for while the events after the steps have no type
# (none of the events files is checked, as none is at first): their
# buttons say it, and the forms and the views of the ERTs say NO_TYPES
USE_TYPES = "Check the event types on the Events tab"
NO_TYPES = (
    "No event types after the steps of the Events tab: check the types to use in its "
    "Events files."
)
# the event_types of no recipe given back
_UNGIVEN = object()


# ----------------------------------------------------------------------
# Values as text


def _number(value) -> str:
    value = float(value)
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return repr(value)


def _float(text: str, what: str) -> float:
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"{what}: {text!r} is not a number.") from None


def names_text(names) -> str:
    if names is None:
        return ""
    if isinstance(names, str):
        return names
    return ", ".join(names)


def parse_names(text: str) -> tuple:
    """Names separated by commas; empty gives ``()``."""
    return tuple(p.strip() for p in text.split(",") if p.strip())


def _pair_text(pair) -> str:
    return f"{_number(pair[0])}, {_number(pair[1])}"


def _parse_pair(text: str, what: str) -> tuple:
    parts = [p for p in re.split(r"[,\s]+", text.strip().strip("()[]")) if p]
    if len(parts) != 2:
        raise ValueError(f"{what}: give the start and the end in seconds, as '-1, 2'.")
    return (_float(parts[0], what), _float(parts[1], what))


def window_text(window) -> str:
    """One window, or one per event type."""
    if window is None:
        return ""
    if isinstance(window, dict):
        return "; ".join(f"{k}: {_pair_text(v)}" for k, v in window.items())
    return _pair_text(window)


def parse_window(text: str, what: str = "The window"):
    """``(start, end)``, or a dict of them by event type; None for an
    empty text."""
    text = text.strip()
    if not text:
        return None
    if ":" not in text:
        return _parse_pair(text, what)
    window = {}
    for part in text.split(";"):
        if not part.strip():
            continue
        name, sep, pair = part.partition(":")
        if not sep or not name.strip():
            raise ValueError(f"{what}: write 'type: start, end' for each event type.")
        window[name.strip()] = _parse_pair(pair, f"{what} of {name.strip()!r}")
    return window


def relabel_text(names: dict) -> str:
    return "\n".join(
        f"{value}: " + ", ".join(f"{a}={b}" for a, b in renames.items())
        for value, renames in names.items()
    )


def parse_relabel(text: str) -> dict:
    """One line per value of the level: ``value: old=new, old=new``."""
    names = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        value, sep, renames = line.partition(":")
        if not sep or not value.strip():
            raise ValueError(f"Write each line as 'value: old=new, old=new', not {line!r}.")
        pairs = {}
        for item in renames.split(","):
            if not item.strip():
                continue
            old, sep, new = item.partition("=")
            if not sep or not old.strip() or not new.strip():
                raise ValueError(f"Write each renaming as 'old=new', not {item.strip()!r}.")
            pairs[old.strip()] = new.strip()
        names[value.strip()] = pairs
    return names


def levels_text(levels) -> str:
    if levels is None:
        return ""
    if isinstance(levels, str):
        return levels
    if isinstance(levels, list):
        return "; ".join(names_text(group) for group in levels)
    return names_text(levels) if levels else "()"


def parse_levels(text: str):
    """None for an empty text, ``()`` for ``"()"``, a tuple of names, or
    a list of tuples for groups separated by ``;``."""
    text = text.strip()
    if not text:
        return None
    if text == "()":
        return ()
    if ";" in text:
        return [parse_names(part) for part in text.split(";") if part.strip()]
    return parse_names(text)


def penalty_text(penalty) -> str:
    if isinstance(penalty, str):
        return penalty
    if isinstance(penalty, (list, tuple)):
        return ", ".join(
            "[" + ", ".join(_number(v) for v in p) + "]" if isinstance(p, (list, tuple))
            else _number(p)
            for p in penalty
        )
    return _number(penalty)


def parse_penalty(text: str):
    """``"cv"``, a number, or a list of numbers or lists of numbers."""
    text = text.strip()
    if text == "cv":
        return "cv"
    try:
        value = ast.literal_eval(re.sub(r"\binf\b", "1e999", text))
    except (ValueError, SyntaxError):
        raise ValueError(
            f"The penalty is 'cv' or numbers in events, such as '30, inf', not {text!r}."
        ) from None

    def check(v, depth):
        if isinstance(v, bool) or not isinstance(v, (int, float, list, tuple)):
            raise ValueError(f"The penalty holds {v!r}, which is not a number.")
        if isinstance(v, (list, tuple)):
            if depth > 1:
                raise ValueError("The penalty is numbers, or lists of numbers per event type.")
            return [check(x, depth + 1) for x in v]
        return float(v)

    return check(value, 0)


# ----------------------------------------------------------------------
# The steps of an events recipe


def describe_find(step: FindEvents) -> str:
    """What a find step finds, as a sentence: "For each pel, the first
    mag after it, within 5 s → REWmag; the other mag → NOREWmag"."""
    source, reference = names_text(step.source), names_text(step.reference)
    if step.direction == "forward":
        text = f"For each {source}, the first {reference} after it"
    else:
        text = f"For each {source}, the last {reference} before it"
    if step.tolerance is not None:
        text += f", within {step.tolerance:g} s"
    if step.reject:
        text += f", unless {names_text(step.reject)} comes between"
    if not step.allow_exact_matches:
        text += ", not at the same time"
    if step.bins is not None:
        text += f"; named by the delay: {names_text(step.labels)}"
    elif step.concatenate_as is not None:
        text += f" → {step.concatenate_as}"
    if step.add_inverse_as is not None:
        text += f"; the other {reference} → {step.add_inverse_as}"
    return text


def describe_step(step) -> str:
    """One line that says what a step does."""
    if isinstance(step, Relabel):
        parts = [
            f"{value}: " + ", ".join(f"{a}→{b}" for a, b in renames.items())
            for value, renames in step.names.items()
        ]
        return f"Rename by {step.level}: " + "; ".join(parts)
    if isinstance(step, FindEvents):
        return describe_find(step)
    if isinstance(step, CombineTypes):
        text = f"Combine {names_text(step.types)} → {step.name}"
        return text if step.keep else text + " (replacing them)"
    if isinstance(step, SelectTypes):
        return "Keep " + names_text(step.types)
    if isinstance(step, KeepEvents):
        text = f"{names_text(step.types)} where {step.where}"
        if step.name is not None:
            text += f" → {step.name}"
        if step.others is not None:
            text += f"; the others → {step.others}"
        elif step.keep:
            text += f" (keeping {names_text(step.types)})"
        else:
            text += "; the others are left out"
        return text
    if isinstance(step, EventEnds):
        text = f"The end of each {names_text(step.types)} → {step.name}"
        return text if step.keep else text + " (replacing them)"
    if isinstance(step, LeaveOutEvents):
        reasons = sorted({pick[3] for pick in step.picks if pick[3]})
        n = step.n_events
        text = f"Leave out {n} event{'s' if n != 1 else ''} by hand"
        return text + (f" ({', '.join(reasons)})" if reasons else "")
    raise TypeError(f"Not a step: {step!r}.")


def _form_layout(widget) -> QtWidgets.QFormLayout:
    layout = QtWidgets.QFormLayout(widget)
    layout.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    return layout


def _line(tooltip: str, text: str = "") -> QtWidgets.QLineEdit:
    field = QtWidgets.QLineEdit(text)
    field.setToolTip(tooltip)
    return field


def _watch(form: QtWidgets.QWidget) -> None:
    """Emit ``form.changed`` when any field of the form changes; a table
    of the types tells through its ``TypeChecks``."""

    def changed(*_):
        form.changed.emit()

    def own(field) -> bool:
        parent = field.parentWidget()
        while parent is not None and parent is not form:
            if isinstance(parent, WindowTable):
                return False
            parent = parent.parentWidget()
        return True

    for field in form.findChildren(QtWidgets.QLineEdit):
        # the line edits of the spin boxes are left to their boxes
        if own(field) and not isinstance(field.parentWidget(), QtWidgets.QAbstractSpinBox):
            field.textChanged.connect(changed)
    for field in form.findChildren(QtWidgets.QPlainTextEdit):
        if own(field):
            field.textChanged.connect(changed)
    for field in form.findChildren(QtWidgets.QComboBox):
        if own(field):
            field.currentIndexChanged.connect(changed)
    for field in form.findChildren(QtWidgets.QAbstractButton):
        if field.isCheckable() and own(field):
            field.toggled.connect(changed)
    for field in form.findChildren(QtWidgets.QAbstractSpinBox):
        if own(field):
            field.valueChanged.connect(changed)
    for table in form.findChildren(WindowTable):
        table.checks.changed.connect(changed)
        if table.bases is not None:
            table.bases.changed.connect(changed)


_NAME = QtCore.Qt.ItemDataRole.UserRole
# the columns of the table of the event types
_TYPE, _EVENTS, _START, _END, _BASE_START, _BASE_END, _RESET, _BASIS, _VALUES = range(9)
_HEADERS = ("Event type", "Events", "Start", "End", "Base start", "Base end", "", "Basis", "Values")
_BOXES = (_START, _END, _BASE_START, _BASE_END)
_WHAT = {
    _START: "start of the window", _END: "end of the window",
    _BASE_START: "start of the baseline", _BASE_END: "end of the baseline",
}
# the columns of the boxes, by name, for the views and the tests
START, END, BASE_START, BASE_END, RESET, BASIS, VALUES = (
    _START, _END, _BASE_START, _BASE_END, _RESET, _BASIS, _VALUES
)


def _pair(value) -> tuple:
    return (float(value[0]), float(value[1]))


def _check_pair(pair: tuple, what: str) -> None:
    if not pair[1] > pair[0]:
        raise ValueError(f"{what} must end after it starts.")


class TypeWindows(QtCore.QObject):
    """The windows of the event types, one set for the traces and the
    templates: the event types after the steps of the events recipe with
    their numbers of events (``set_types``), the window of all types and
    the windows of the types given their own, and, for the traces with a
    method, the baseline of all types and those of the types given their
    own.

    Every type has the window of all types (``window()``) until it is
    given its own (``set_own_window``), and ``reset`` gives it that of
    all types again; the same goes for the baselines. Which types a run
    takes is not here: each run has its own ``TypeChecks`` over these
    windows, so that the traces can cut a type that the templates do not
    fit.

    Signals:
        changed: A window or a baseline changed.
        types_changed: The types after the steps, or their numbers of
            events, changed.
    """

    changed = QtCore.Signal()
    types_changed = QtCore.Signal()

    def __init__(self, window=(-1.0, 2.0), baseline=(-1.0, 0.0), parent=None):
        super().__init__(parent)
        self._types: list = []
        self._counts: dict = {}
        self._window = _pair(window)
        self._own: dict = {}
        self._baseline = _pair(baseline)
        self._own_baselines: dict = {}

    # ------------------------------------------------------------------
    # The types

    def types(self) -> list:
        """The event types after the steps, as ``set_types`` gave them."""
        return list(self._types)

    def count(self, name: str) -> int | None:
        """The number of events of a type after the steps; None when it is
        not known."""
        return self._counts.get(name)

    def has_events(self, name: str) -> bool:
        """Whether a name is a type of the events after the steps."""
        return name in self._types

    def set_types(self, types, counts=None) -> None:
        """The event types after the steps, and the number of events of
        each. The windows of the types stay, those of a type that is gone
        too, for when it comes back."""
        types = list(types)
        counts = {name: int(n) for name, n in dict(counts or {}).items()}
        if types == self._types and counts == self._counts:
            return
        self._types = types
        self._counts = counts
        self.types_changed.emit()

    # ------------------------------------------------------------------
    # The windows

    def window(self) -> tuple:
        """The window of all types."""
        return self._window

    def set_window(self, window) -> None:
        """The window of every type that has not been given its own."""
        window = _pair(window)
        if window != self._window:
            self._window = window
            self.changed.emit()

    def own_window(self, name: str) -> tuple | None:
        """The window given to a type, or None when it has that of all
        types."""
        return self._own.get(name)

    def window_of(self, name: str) -> tuple:
        """The window of a type: its own, or that of all types."""
        return self._own.get(name, self._window)

    def set_own_window(self, name: str, window) -> None:
        """Give a type its own window."""
        window = _pair(window)
        if self._own.get(name) != window:
            self._own[name] = window
            self.changed.emit()

    def own_windows(self) -> dict:
        """The windows of the types given their own."""
        return dict(self._own)

    def baseline(self) -> tuple:
        """The baseline of all types."""
        return self._baseline

    def set_baseline(self, baseline) -> None:
        """The baseline of every type that has not been given its own."""
        baseline = _pair(baseline)
        if baseline != self._baseline:
            self._baseline = baseline
            self.changed.emit()

    def own_baseline(self, name: str) -> tuple | None:
        """The baseline given to a type, or None."""
        return self._own_baselines.get(name)

    def baseline_of(self, name: str) -> tuple:
        """The baseline of a type: its own, or that of all types."""
        return self._own_baselines.get(name, self._baseline)

    def set_own_baseline(self, name: str, baseline) -> None:
        """Give a type its own baseline."""
        baseline = _pair(baseline)
        if self._own_baselines.get(name) != baseline:
            self._own_baselines[name] = baseline
            self.changed.emit()

    def own_baselines(self) -> dict:
        """The baselines of the types given their own."""
        return dict(self._own_baselines)

    def has_own(self, name: str, baseline: bool = True) -> bool:
        """Whether a type has its own window, or its own baseline."""
        return name in self._own or (baseline and name in self._own_baselines)

    def reset(self, name: str, baseline: bool = True) -> None:
        """Give a type the window of all types again, and the baseline of
        all types."""
        changed = self._own.pop(name, None) is not None
        if baseline:
            changed |= self._own_baselines.pop(name, None) is not None
        if changed:
            self.changed.emit()

    def set_windows(self, window, baseline=None, *, baselines: bool = False) -> None:
        """The windows of a recipe: one pair is the window of all types,
        and no type has its own; a dict makes its first value the window
        of all types and gives every type in it its own. With
        ``baselines``, the same for the baselines of a recipe of the
        traces (None keeps the baseline of all types, and no type has
        its own)."""
        if isinstance(window, dict):
            self._window = _pair(next(iter(window.values()), self._window))
            self._own = {name: _pair(w) for name, w in window.items()}
        else:
            self._window = _pair(window)
            self._own = {}
        if baselines:
            if isinstance(baseline, dict):
                self._baseline = _pair(next(iter(baseline.values()), self._baseline))
                self._own_baselines = {name: _pair(b) for name, b in baseline.items()}
            else:
                if baseline is not None:
                    self._baseline = _pair(baseline)
                self._own_baselines = {}
        self.changed.emit()


class TypeChecks(QtCore.QObject):
    """The event types that one run takes, over the windows of a
    ``TypeWindows``: what the table of a run form shows and edits.

    The types are those of the windows (after the steps of the events
    recipe). A type new to the table comes checked, or, with ``checked``
    False (the traces: the types are opt-in), unchecked; one checked or
    unchecked keeps its check while it is gone and when it comes back,
    until ``reset``. ``names()`` gives the checked types in the order of
    the table, as ``event_types`` takes them: None when they are all the
    types in the order of their names, which is what None fits. The
    table is in the order of the names, but after ``set_names`` of names
    in another order: that order matters to the penalties per event type
    of a ``Shrink``. A name given to ``set_names`` that the events do not
    have stays in the table while it is checked, marked "no events".

    The values of a form come from the windows and the checks:

    - the templates (``template_values``): without an own window among
      the checked types, the window of all types and ``event_types`` as
      ``names()`` gives them; with one, a dict of the window of each
      checked type, and ``event_types`` None when every type is checked
      in the order of the names, else the checked types, so that the
      fit has no warning of the types without a window;
    - the traces (``trace_values``): ``event_types`` None when every
      type is checked, else the checked types; the window of all types
      when no checked type has its own, else a dict of the window of
      each checked type; the baseline of all types when no checked type
      has its own baseline, else a dict over the checked types.

    A recipe given back (``set_template_recipe``, ``set_trace_recipe``)
    puts its windows into the ``TypeWindows`` (``set_windows``), which
    the other run shares, and gives back the same values: the types of
    its ``event_types`` are checked, or every type of a dict without
    them, or every type, and the others unchecked. A recipe with a dict
    and ``event_types`` None is given back with ``event_types`` None
    until a type is checked or unchecked, and a recipe of the traces
    with its ``event_types`` as it gave them.

    Args:
        windows: The windows of the types, which another run may share;
            None makes them.
        checked: Whether a type new to the table comes checked.

    Signals:
        changed: A type was checked or unchecked, the types changed, or
            a window or a baseline.
        rows_changed: The rows of the table changed: the types, their
            order or their numbers of events.
    """

    changed = QtCore.Signal()
    rows_changed = QtCore.Signal()

    def __init__(self, windows: TypeWindows | None = None, parent=None, *, checked: bool = True):
        super().__init__(parent)
        self.windows = TypeWindows() if windows is None else windows
        self._default = bool(checked)
        # the names in the order of the table, those whose check is not
        # the default and the names of set_names
        self._order: list = []
        self._flipped: set = set()
        self._named: set = set()
        # whether the types fitted are those of the windows of a template
        # recipe given (a dict, event_types None), and the event_types of
        # a recipe of the traces given, until a check changes
        self._types_of_windows = False
        self._given = _UNGIVEN
        self.windows.changed.connect(self.changed.emit)
        self.windows.types_changed.connect(self._types_changed)
        self._types_changed()

    # ------------------------------------------------------------------
    # The types

    def _shown(self) -> list:
        """The names of the table: the types, and the names of set_names
        that are checked."""
        types = set(self.windows.types())
        return [
            n for n in self._order
            if n in types or (n in self._named and self.is_checked(n))
        ]

    def _emit(self, rows: bool = False) -> None:
        if rows:
            self._order = self._shown()
            self.rows_changed.emit()
        self.changed.emit()

    def _forget_recipe(self) -> None:
        """A check changed: the values are those of the checks."""
        self._types_of_windows = False
        self._given = _UNGIVEN

    def _types_changed(self) -> None:
        """A type not in the table comes checked (or unchecked, as
        ``checked`` of the constructor says), unless it was checked or
        unchecked before; one that is gone leaves the table."""
        in_order = self._order == sorted(self._order)
        self._order += [n for n in self.windows.types() if n not in self._order]
        if in_order:
            self._order.sort()
        self._emit(rows=True)

    @property
    def comes_checked(self) -> bool:
        """Whether a type new to the table comes checked."""
        return self._default

    def rows(self) -> list:
        """The names in the table, in its order."""
        return list(self._order)

    def _set_names(self, names) -> None:
        types = self.windows.types()
        if names is None:
            self._order = sorted(types)
            checked = set(types)
            self._named = set()
        else:
            names = list(dict.fromkeys(names))
            rest = sorted(set(types) - set(names))
            self._order = sorted(names + rest) if names == sorted(names) else names + rest
            checked = set(names)
            self._named = set(names)
        # the types of the table checked are those of checked
        self._flipped = set(types) - checked if self._default else checked
        self._forget_recipe()

    def set_names(self, names) -> None:
        """Check these types, in this order, and uncheck the others; None
        checks every type."""
        self._set_names(names)
        self._emit(rows=True)

    def reset(self) -> None:
        """Every type takes the check of a type new to the table, and the
        names of ``set_names`` without events leave it; the table is in
        the order of the names."""
        self._flipped = set()
        self._named = set()
        self._order.sort()
        self._forget_recipe()
        self._emit(rows=True)

    def checked(self) -> list:
        """The checked types, in the order of the table."""
        return [n for n in self._shown() if self.is_checked(n)]

    def is_checked(self, name: str) -> bool:
        return (name in self._flipped) != self._default

    def names(self) -> tuple | None:
        """The checked types in the order of the table; None when they
        are all the types in the order of their names."""
        checked = self.checked()
        if checked == sorted(self.windows.types()):
            return None
        return tuple(checked)

    def set_checked(self, name: str, checked: bool) -> None:
        """Check a type, or uncheck it."""
        if bool(checked) == self.is_checked(name):
            return
        self._flipped ^= {name}
        self._forget_recipe()
        self._emit()

    def check_all(self, checked: bool) -> None:
        """Check every type of the table, or uncheck every one."""
        for name in self._shown():
            if self.is_checked(name) != bool(checked):
                self._flipped ^= {name}
        self._forget_recipe()
        self._emit(rows=True)

    def windows_of_checked(self) -> dict:
        """The window of each checked type, in the order of the table."""
        return {name: self.windows.window_of(name) for name in self.checked()}

    def baselines_of_checked(self) -> dict:
        """The baseline of each checked type, in the order of the table."""
        return {name: self.windows.baseline_of(name) for name in self.checked()}

    # ------------------------------------------------------------------
    # The values of the forms

    def _check(self, values: dict, own: dict, what: str) -> None:
        for name, pair in values.items():
            _check_pair(pair, f"The {what} of {name!r}" if name in own else f"The {what} of all types")

    def template_values(self) -> dict:
        """``window`` and ``event_types`` as ``TemplateRecipe`` takes them.

        Raises:
            ValueError: If no type is checked, or a window does not end
                after it starts.
        """
        checked = self.checked()
        own = self.windows.own_windows()
        if not checked:
            raise ValueError("Check at least one event type to fit.")
        if not any(name in own for name in checked):
            _check_pair(self.windows.window(), "The window of all types")
            return {"window": self.windows.window(), "event_types": self.names()}
        window = self.windows_of_checked()
        self._check(window, own, "window")
        every = self._types_of_windows or self.names() is None
        types = None if every and checked == sorted(checked) else tuple(checked)
        return {"window": window, "event_types": types}

    def trace_values(self, method, keep_baseline: bool = False) -> dict:
        """``window``, ``method``, ``baseline_window`` and ``event_types``
        as ``ErtRecipe`` takes them: the baseline with a method, or with
        ``keep_baseline``, else None.

        Raises:
            ValueError: If there are types and none is checked, or a
                window or a baseline does not end after it starts.
        """
        checked = self.checked()
        windows = self.windows
        types = windows.types()
        if types and not checked:
            raise ValueError(f"{CHECK_TYPES}: none is checked.")
        own = windows.own_windows()
        if any(name in own for name in checked):
            window = self.windows_of_checked()
            self._check(window, own, "window")
        else:
            window = windows.window()
            _check_pair(window, "The window of all types")
        if self._given is not _UNGIVEN:
            # a recipe given back, its checks unchanged
            event_types = self._given
        elif set(checked) == set(types):
            event_types = None
        else:
            event_types = tuple(checked)
        baseline = None
        if method is not None or keep_baseline:
            own = windows.own_baselines()
            if any(name in own for name in checked):
                baseline = self.baselines_of_checked()
                self._check(baseline, own, "baseline")
            else:
                baseline = windows.baseline()
                _check_pair(baseline, "The baseline of all types")
        return {
            "window": window, "method": method, "baseline_window": baseline,
            "event_types": event_types,
        }

    def set_template_recipe(self, window, event_types) -> None:
        """The window and the event types of a template recipe."""
        self.windows.set_windows(window)
        if isinstance(window, dict):
            names = sorted(window) if event_types is None else event_types
        else:
            names = event_types
        self._set_names(names)
        self._types_of_windows = isinstance(window, dict) and event_types is None
        self._emit(rows=True)

    def set_trace_recipe(self, window, baseline, event_types=None) -> None:
        """The window, the baseline window and the event types of a
        recipe of the traces: the types of ``event_types`` are checked,
        or, without them, those of a dict of windows, or every type."""
        self.windows.set_windows(window, baseline, baselines=True)
        if event_types is not None:
            names = event_types
        elif isinstance(window, dict):
            names = sorted(window)
        else:
            names = None
        self._set_names(names)
        # given back as the recipe has them while the checks stay; one of
        # one window for every type takes the types checked
        if event_types is not None or isinstance(window, dict):
            self._given = None if event_types is None else tuple(event_types)
        self._emit(rows=True)

    # ------------------------------------------------------------------
    # As text

    def windows_text(self) -> str:
        """The window of all types, ``"-1.0, 2.0"``, or, when a checked
        type has its own, the window of each checked type,
        ``"REWmag: -1.0, 2.0; pel: -0.5, 1.5"``."""
        own = self.windows.own_windows()
        if any(name in own for name in self.checked()):
            return window_text(self.windows_of_checked())
        return window_text(self.windows.window())

    def baselines_text(self) -> str:
        """The baselines as ``windows_text`` gives the windows."""
        own = self.windows.own_baselines()
        if any(name in own for name in self.checked()):
            return window_text(self.baselines_of_checked())
        return window_text(self.windows.baseline())

    def set_text(self, windows: str, baselines: str | None = None) -> None:
        """The windows, and the baselines, as text: one window is that of
        all types; one per type is read as a recipe's, the window of all
        types its first and the types not in it unchecked.

        Raises:
            ValueError: If a text does not read; nothing is changed then.
        """
        window = parse_window(windows, "The windows")
        if window is None:
            raise ValueError("The windows: give one, '-1, 2', or one per type, 'pel: -0.5, 1.5'.")
        baseline = None if baselines is None else parse_window(baselines, "The baselines")
        self.windows.set_windows(window, baseline, baselines=baselines is not None)
        if isinstance(window, dict):
            self._set_names(list(window))
        self._emit(rows=True)


# the basis a type takes while it has none of its own: that of its
# window (default_basis), and what a recipe given back held
_DEFAULT = object()
_NOTHING = object()
# the bases of the table, by name, as the combo box of a row lists them
BASIS_KINDS = {None: "free", "bspline": "B-spline", "raised_cosine": "raised cosine", "break": "break"}


def basis_text(spec) -> str:
    """A basis of a recipe in a few words: "free", "break, 32 · 0, 120 s"."""
    if spec is None:
        return "free"
    text = f"{BASIS_KINDS[spec[0]]}, {spec[1]}"
    keywords = dict(spec[2]) if len(spec) == 3 else {}
    breaks = keywords.pop("breaks", None)
    if breaks is not None:
        text += " · " + ", ".join(f"{b:g}" for b in breaks) + " s"
    if keywords:
        text += " · " + ", ".join(f"{k} {v:g}" for k, v in keywords.items())
    return text


class TypeBases(QtCore.QObject):
    """The basis of each event type that the templates fit, over the
    windows of a ``TypeWindows``: what the Basis column of the table of
    the templates shows and sets.

    A type takes the basis that the guidance gives its window
    (``default_basis``: one free value per offset for a short window,
    ``break_basis`` for a long one, with a break at the end of events of
    a fixed duration) until it is given its own (``set_basis``), and
    ``reset`` gives it the default again. The default needs the rate of
    the signal and the durations of the events (``set_context``); before
    them, it is one free value per offset.

    ``recipe_value(names)`` gives the basis of ``TemplateRecipe`` for
    the types fitted: None when every type is free, one basis when every
    type has the same, else a dict of the types with a basis. A recipe
    given back (``set_recipe``) gives each type the basis that it gives
    it, a type that it does not name included, and ``recipe_value`` gives
    the recipe's own back while the bases of the types fitted are those.

    Signals:
        changed: A basis, a window or the context changed.
    """

    changed = QtCore.Signal()

    def __init__(self, windows: TypeWindows, parent=None):
        super().__init__(parent)
        self.windows = windows
        self._own: dict = {}
        self._rest = _DEFAULT
        self._given = _NOTHING
        self._fs = None
        self._durations: dict = {}
        windows.changed.connect(self.changed.emit)

    def set_context(self, fs, durations=None) -> None:
        """The rate of the signal and the duration of the events of each
        type with a fixed one (``fixed_durations``), for the defaults."""
        durations = dict(durations or {})
        if fs == self._fs and durations == self._durations:
            return
        self._fs, self._durations = fs, durations
        self.changed.emit()

    def fs(self):
        return self._fs

    def default_of(self, name: str):
        """The basis that the guidance gives the window of a type."""
        if self._fs is None:
            return None
        return default_basis(self.windows.window_of(name), self._fs, self._durations.get(name))

    def basis_of(self, name: str):
        """The basis of a type, as ``basis_spec`` gives it."""
        spec = self._own.get(name, self._rest)
        return self.default_of(name) if spec is _DEFAULT else spec

    def has_own(self, name: str) -> bool:
        """Whether a type has a basis of its own, set here or by a recipe."""
        return self._own.get(name, self._rest) is not _DEFAULT

    def set_basis(self, name: str, spec) -> None:
        """Give a type its own basis (None: one free value per offset)."""
        self._own[name] = basis_spec(spec, f"The basis of {name!r}")
        self.changed.emit()

    def reset(self, name: str) -> None:
        """Give a type the default of its window again."""
        self._own[name] = _DEFAULT
        self.changed.emit()

    def suggested(self, name: str, kind):
        """The basis of a kind that a type is given when it is chosen in
        the table: its number of functions kept from the basis it has, and
        for ``"break"`` the breaks of the default."""
        if kind is None:
            return None
        spec = self.basis_of(name)
        if spec is not None and spec[0] == kind:
            return spec
        n = spec[1] if spec is not None else (BASIS_FUNCTIONS if kind == "break" else 8)
        if self._fs is not None:
            n = min(n, max(basis_size(None, self.windows.window_of(name), self._fs), 1))
        if kind != "break" or self._fs is None:
            return basis_spec((kind, n))
        window = self.windows.window_of(name)
        duration = self._durations.get(name)
        breaks = (0.0,)
        if duration is not None and window[0] < duration < window[1]:
            breaks = (0.0, float(duration))
        return basis_spec((kind, n, {"breaks": breaks}))

    def size_of(self, name: str) -> int | None:
        """The number of values of the template of a type; None before the
        rate of the signal is known."""
        if self._fs is None:
            return None
        return basis_size(self.basis_of(name), self.windows.window_of(name), self._fs)

    def peaks(self, names) -> dict:
        """Where the functions of the basis of each type are largest, in
        seconds, for the types with a basis."""
        if self._fs is None:
            return {}
        found = {}
        for name in names:
            spec = self.basis_of(name)
            window = self.windows.window_of(name)
            if spec is not None and window[1] > window[0]:
                try:
                    found[name] = basis_peaks(spec, window, self._fs)
                except ValueError:
                    pass
        return found

    def check(self, name: str) -> None:
        """Raise the ValueError of a basis that its window refuses: too
        few functions for its breaks, or more than its samples."""
        spec = self.basis_of(name)
        if spec is None or self._fs is None:
            return
        window = self.windows.window_of(name)
        n = basis_size(None, window, self._fs)
        if spec[1] > n:
            raise ValueError(
                f"The basis of {name!r} has {spec[1]} functions for the {n} samples of its window."
            )
        try:
            basis_matrix(spec, window, self._fs)
        except ValueError as e:
            raise ValueError(f"The basis of {name!r}: {e}") from None

    def set_recipe(self, basis) -> None:
        """The bases of a recipe given back: each type gets the basis that
        the recipe gives it."""
        if isinstance(basis, dict):
            self._own, self._rest = dict(basis), None
        else:
            self._own, self._rest = {}, basis
        self._given = basis
        self.changed.emit()

    def recipe_value(self, names):
        """The basis of ``TemplateRecipe`` for the types fitted."""
        names = list(names)
        specs = {name: self.basis_of(name) for name in names}
        for name in names:
            self.check(name)
        if self._given is not _NOTHING:
            given = self._given
            if specs == {n: (given.get(n) if isinstance(given, dict) else given) for n in names}:
                return given
        values = list(specs.values())
        if values and all(v == values[0] for v in values):
            return values[0]
        return {name: spec for name, spec in specs.items() if spec is not None} or None


class BasisDialog(QtWidgets.QDialog):
    """The basis of one event type, with the keywords of its function:
    the breaks (in seconds from the onset), the spacing of the knots at a
    break (in samples) and their growth, and how often the knot at a
    break is repeated, for ``break_basis``; the degree of the splines."""

    def __init__(self, bases: TypeBases, name: str, parent=None):
        super().__init__(parent)
        self.bases, self.name = bases, name
        self.setWindowTitle(f"The basis of {name}")
        spec = bases.basis_of(name)
        keywords = dict(spec[2]) if spec is not None and len(spec) == 3 else {}
        self.kind = QtWidgets.QComboBox()
        for key, text in BASIS_KINDS.items():
            self.kind.addItem(text, key)
        self.kind.setCurrentIndex(self.kind.findData(None if spec is None else spec[0]))
        self.n_basis = QtWidgets.QSpinBox()
        self.n_basis.setRange(1, 100_000)
        self.n_basis.setValue(BASIS_FUNCTIONS if spec is None else spec[1])
        self.n_basis.setToolTip("The number of basis functions: the values of the template to fit")
        defaults = {
            "breaks": (0.0,), "first": 1.0, "ratio": 1.5, "degree": 3, "multiplicity": 3,
        }
        values = {**defaults, **keywords}
        self.breaks = _line(
            "The breaks in seconds from the onset, where the knots are dense: '0' for the "
            "onset, '0, 120' for events that last 120 s",
            ", ".join(f"{b:g}" for b in values["breaks"]),
        )
        self.first = QtWidgets.QDoubleSpinBox()
        self.first.setRange(0.01, 1e6)
        self.first.setDecimals(2)
        self.first.setValue(values["first"])
        self.first.setToolTip("The spacing of the knots at a break, in samples: about 1 or more")
        self.ratio = QtWidgets.QDoubleSpinBox()
        self.ratio.setRange(1.01, 100.0)
        self.ratio.setDecimals(2)
        self.ratio.setSingleStep(0.1)
        self.ratio.setValue(values["ratio"])
        self.ratio.setToolTip("How fast the spacing of the knots grows after a break, at least")
        self.multiplicity = QtWidgets.QSpinBox()
        self.multiplicity.setRange(1, 6)
        self.multiplicity.setValue(values["multiplicity"])
        self.multiplicity.setToolTip(
            "How often the knot at a break is repeated: 3 lets the slope of the template jump "
            "there, 4 its value too"
        )
        self.degree = QtWidgets.QSpinBox()
        self.degree.setRange(1, 5)
        self.degree.setValue(values["degree"])
        self.degree.setToolTip("The degree of the splines")
        self.error = QtWidgets.QLabel("")
        self.error.setWordWrap(True)
        self.error.setStyleSheet(error_style())
        form = QtWidgets.QFormLayout()
        form.addRow("Basis", self.kind)
        form.addRow("Functions", self.n_basis)
        form.addRow("Breaks (s)", self.breaks)
        form.addRow("Knot spacing at a break (samples)", self.first)
        form.addRow("Growth of the spacing", self.ratio)
        form.addRow("Knot repeated at a break", self.multiplicity)
        form.addRow("Degree", self.degree)
        self._rows = form
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.error)
        layout.addWidget(buttons)
        self.kind.currentIndexChanged.connect(self._enable)
        self._enable()

    def _enable(self, *_) -> None:
        kind = self.kind.currentData()
        for field in (self.breaks, self.first, self.ratio, self.multiplicity):
            self._rows.setRowVisible(field, kind == "break")
        self._rows.setRowVisible(self.degree, kind in ("break", "bspline"))
        self._rows.setRowVisible(self.n_basis, kind is not None)

    def value(self):
        """The basis of the fields, as ``basis_spec`` gives it."""
        kind = self.kind.currentData()
        if kind is None:
            return None
        keywords = {}
        if kind == "break":
            keywords = {
                "breaks": tuple(_float(t, "A break") for t in self.breaks.text().split(",") if t.strip()),
                "first": self.first.value(),
                "ratio": self.ratio.value(),
                "multiplicity": self.multiplicity.value(),
                "degree": self.degree.value(),
            }
        elif kind == "bspline":
            keywords = {"degree": self.degree.value()}
        return basis_spec((kind, self.n_basis.value(), keywords))

    def accept(self) -> None:
        previous = self.bases.basis_of(self.name)
        own = self.bases.has_own(self.name)
        try:
            self.bases.set_basis(self.name, self.value())
            self.bases.check(self.name)
        except (TypeError, ValueError) as e:
            if own:
                self.bases.set_basis(self.name, previous)
            else:
                self.bases.reset(self.name)
            self.error.setText(str(e))
            return
        super().accept()


class _BasisCell(QtWidgets.QWidget):
    """The basis of a type in the table of the templates: its kind, its
    number of functions, its keywords (…) and ↺, which gives the type
    the default of its window again."""

    def __init__(self, bases: TypeBases, name: str):
        super().__init__()
        self.bases, self.name = bases, name
        self.kind = QtWidgets.QComboBox()
        for key, text in BASIS_KINDS.items():
            self.kind.addItem(text, key)
        self.kind.setToolTip(
            f"The basis of the template of {name!r}: free, one value per sample of its window, "
            "or a sum of basis functions; 'break' packs them after the onset and the end of "
            "an event, for long windows"
        )
        self.n_basis = QtWidgets.QSpinBox()
        self.n_basis.setRange(1, 100_000)
        self.n_basis.setToolTip("The number of basis functions")
        self.n_basis.setKeyboardTracking(False)
        self.more = QtWidgets.QToolButton()
        self.more.setText("…")
        self.more.setAutoRaise(True)
        self.more.setToolTip("The breaks and the other keywords of the basis")
        self.reset = QtWidgets.QToolButton()
        self.reset.setText("↺")
        self.reset.setAutoRaise(True)
        self.reset.setToolTip(f"Give {name!r} the basis that the guidance gives its window again")
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(2, 0, 2, 0)
        layout.setSpacing(2)
        layout.addWidget(self.kind)
        layout.addWidget(self.n_basis)
        layout.addWidget(self.more)
        layout.addWidget(self.reset)
        self.kind.currentIndexChanged.connect(self._kind_changed)
        self.n_basis.valueChanged.connect(self._n_changed)
        self.more.clicked.connect(self.edit)
        self.reset.clicked.connect(lambda: bases.reset(name))

    def edit(self) -> bool:
        """The dialog of the keywords; whether it was accepted."""
        dialog = BasisDialog(self.bases, self.name, self)
        return dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted

    def _kind_changed(self, *_) -> None:
        self.bases.set_basis(self.name, self.bases.suggested(self.name, self.kind.currentData()))

    def _n_changed(self, value: int) -> None:
        spec = self.bases.basis_of(self.name)
        if spec is not None and spec[1] != value:
            self.bases.set_basis(self.name, (spec[0], value, *spec[2:]))

    def show_basis(self, enabled: bool) -> None:
        """Show the basis of the type and whether it is its own."""
        spec = self.bases.basis_of(self.name)
        own = self.bases.has_own(self.name)
        for widget in (self.kind, self.n_basis):
            widget.blockSignals(True)
        self.kind.setCurrentIndex(self.kind.findData(None if spec is None else spec[0]))
        if spec is not None:
            self.n_basis.setValue(spec[1])
        for widget in (self.kind, self.n_basis):
            widget.blockSignals(False)
        self.n_basis.setVisible(spec is not None)
        self.more.setVisible(spec is not None)
        self.reset.setEnabled(own)
        _set_own(self.kind, own)
        _set_own(self.n_basis, own)
        self.setToolTip(basis_text(spec))
        for widget in (self.kind, self.n_basis, self.more):
            widget.setEnabled(enabled)


class _SecondsBox(QtWidgets.QDoubleSpinBox):
    """A time in seconds, without arrows; the wheel turns it only once it
    has the focus, so that the wheel scrolls the form past it. Its value
    is sent once it is typed (Enter, or the focus leaves it)."""

    def __init__(self, value: float = 0.0):
        super().__init__()
        self.setRange(-1e5, 1e5)
        self.setDecimals(3)
        self.setSingleStep(0.1)
        self.setValue(value)
        self.setButtonSymbols(QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.setKeyboardTracking(False)
        self.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.setFixedWidth(self.fontMetrics().horizontalAdvance("-000.000") + 12)

    def wheelEvent(self, event) -> None:
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()

    def set_quiet(self, value: float) -> None:
        """Show a value without sending it."""
        if self.value() != round(value, self.decimals()):
            self.blockSignals(True)
            self.setValue(value)
            self.blockSignals(False)

    def is_own(self) -> bool:
        """Whether the value shown is the type's own (bold)."""
        return self.font().bold()

    def set_own(self, own: bool) -> None:
        """Bold for a value of the type's own, grey italic for one it
        takes from all types."""
        _set_own(self, own)


def _set_own(widget, own: bool) -> None:
    """Bold for a value of a type's own, grey italic for one it takes
    from all types."""
    font = QtGui.QFont(widget.font())
    font.setBold(own)
    font.setItalic(not own)
    widget.setFont(font)
    palette = QtGui.QPalette(widget.palette())
    app = QtWidgets.QApplication.palette()
    role = QtGui.QPalette.ColorRole.Text if own else QtGui.QPalette.ColorRole.PlaceholderText
    palette.setColor(QtGui.QPalette.ColorRole.Text, app.color(role))
    palette.setColor(QtGui.QPalette.ColorRole.WindowText, app.color(role))
    widget.setPalette(palette)


class _SecondsLabel(QtWidgets.QLabel):
    """A time in seconds that is shown, not edited: a window of the
    traces in the table of the templates."""

    def __init__(self):
        super().__init__()
        self.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
        self.setContentsMargins(4, 0, 6, 0)
        self.setMinimumWidth(self.fontMetrics().horizontalAdvance("-000.00") + 12)

        self._value = 0.0

    def value(self) -> float:
        return self._value

    def set_quiet(self, value: float) -> None:
        self._value = float(value)
        self.setText(f"{value:.2f}" if round(value, 2) == value else f"{value:g}")

    def is_own(self) -> bool:
        return self.font().bold()

    def set_own(self, own: bool) -> None:
        _set_own(self, own)


def _swatch(color: str | None) -> QtGui.QIcon:
    """A square of a colour; an empty one for None."""
    pixmap = QtGui.QPixmap(11, 11)
    pixmap.fill(QtGui.QColor(color) if color else QtCore.Qt.GlobalColor.transparent)
    return QtGui.QIcon(pixmap)


class WindowTextDialog(QtWidgets.QDialog):
    """The windows of a ``TypeChecks`` as text, to copy or to paste: one
    window, ``"-1, 2"``, or one per type, ``"REWmag: -1, 2; pel: -0.5,
    1.5"`` (the types not named are unchecked), and the baselines in the
    same form. The text is read when the dialog is accepted; one that
    does not read is not accepted, and the dialog says why."""

    def __init__(self, checks: TypeChecks, baselines: bool = False, parent=None):
        super().__init__(parent)
        self.setWindowTitle("The windows as text")
        self.checks = checks
        self.windows = QtWidgets.QLineEdit(checks.windows_text())
        self.windows.setToolTip(
            "One window for every type, '-1, 2', or one per type, "
            "'REWmag: -1, 2; pel: -0.5, 1.5'; the types not named are unchecked"
        )
        self.baselines = None
        layout = _form_layout(self)
        layout.addRow("Windows (s)", self.windows)
        if baselines:
            self.baselines = QtWidgets.QLineEdit(checks.baselines_text())
            self.baselines.setToolTip("The baselines, in the form of the windows")
            layout.addRow("Baselines (s)", self.baselines)
        self.error = QtWidgets.QLabel()
        self.error.setWordWrap(True)
        self.error.setStyleSheet(error_style())
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(self.error)
        layout.addRow(buttons)
        self.resize(560, self.sizeHint().height())

    def accept(self) -> None:
        try:
            self.checks.set_text(
                self.windows.text(), None if self.baselines is None else self.baselines.text()
            )
        except ValueError as e:
            self.error.setText(str(e))
            return
        super().accept()


class WindowTable(QtWidgets.QWidget):
    """The event types of a run in a table, with the window of each: the
    view of a ``TypeChecks`` in a run form.

    A row per type holds its check box, its colour and its name, its
    number of events after the steps (with ``counts``), and the start
    and the end of its window. A value of the type's own is bold, one it
    takes from all types grey italic.

    In the form of the traces (``editable``), the windows are edited
    here: above the table is the window of all types and, with
    ``set_baselines_shown(True)``, the baseline of all types; each row
    has the start and the end of its baseline too, and a button (↺) that
    gives the type the window and the baseline of all types again.
    Changing a value gives the type its own. Under the table: All, None
    and "As text…".

    In the form of the templates, the windows are those of the traces,
    shown and not edited, and the check boxes say which types are
    fitted; "Set them on the traces…" emits ``traces_requested``. With
    ``bases``, a row has the basis of its type too (see ``TypeBases``)
    and the number of values that its template takes.

    Args:
        checks: The types of the run and their windows; None makes them.
        editable: Whether the windows are edited here.
        counts: Whether to show the numbers of events.
        bases: The bases of the types, or None for no Basis column.

    Signals:
        traces_requested: "Set them on the traces…" was clicked.
    """

    traces_requested = QtCore.Signal()

    def __init__(self, checks: TypeChecks | None = None, *, editable: bool = True,
                 counts: bool = False, bases: TypeBases | None = None, parent=None):
        super().__init__(parent)
        self.checks = TypeChecks() if checks is None else checks
        self.windows = self.checks.windows
        self.bases = bases
        self._editable = editable
        self._counts = counts
        self._baselines = False
        windows = self.windows
        # the window and the baseline of all types
        self.all_start = _SecondsBox(windows.window()[0])
        self.all_end = _SecondsBox(windows.window()[1])
        self.all_base_start = _SecondsBox(windows.baseline()[0])
        self.all_base_end = _SecondsBox(windows.baseline()[1])
        for box, what in (
            (self.all_start, "The start of the window"),
            (self.all_end, "The end of the window"),
            (self.all_base_start, "The start of the baseline"),
            (self.all_base_end, "The end of the baseline"),
        ):
            box.setToolTip(
                f"{what} of all types in seconds from the event: that of each type "
                "without its own"
            )
            box.set_own(True)
        self.all_start.valueChanged.connect(lambda v: windows.set_window((v, windows.window()[1])))
        self.all_end.valueChanged.connect(lambda v: windows.set_window((windows.window()[0], v)))
        self.all_base_start.valueChanged.connect(
            lambda v: windows.set_baseline((v, windows.baseline()[1]))
        )
        self.all_base_end.valueChanged.connect(
            lambda v: windows.set_baseline((windows.baseline()[0], v))
        )
        self.all_row = QtWidgets.QWidget()
        top = QtWidgets.QHBoxLayout(self.all_row)
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(QtWidgets.QLabel("All types"))
        top.addWidget(self.all_start)
        top.addWidget(QtWidgets.QLabel("to"))
        top.addWidget(self.all_end)
        top.addWidget(QtWidgets.QLabel("s"))
        self.baseline_row = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(self.baseline_row)
        row.setContentsMargins(12, 0, 0, 0)
        row.addWidget(QtWidgets.QLabel("baseline"))
        row.addWidget(self.all_base_start)
        row.addWidget(QtWidgets.QLabel("to"))
        row.addWidget(self.all_base_end)
        top.addWidget(self.baseline_row)
        top.addStretch(1)
        self.all_row.setVisible(editable)

        self.table = QtWidgets.QTableWidget(0, len(_HEADERS))
        self.table.setHorizontalHeaderLabels(list(_HEADERS))
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        # the table is as wide as its columns (_fit_height), so it never
        # scrolls sideways
        self.table.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(_TYPE, QtWidgets.QHeaderView.ResizeMode.Stretch)
        for column in range(1, len(_HEADERS)):
            header.setSectionResizeMode(column, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.table.setToolTip(
            "The event types after the steps of the Events tab: those checked are "
            + ("cut. " if editable else "fitted. ")
            + f"A type that a step adds comes {'checked' if self.checks.comes_checked else 'unchecked'}."
        )
        self.table.itemChanged.connect(self._item_changed)
        self.table.setColumnHidden(_RESET, not editable)
        self.table.setColumnHidden(_BASIS, bases is None)
        self.table.setColumnHidden(_VALUES, bases is None)
        self.table.horizontalHeaderItem(_BASIS).setToolTip(
            "Free: one value per sample of the window. A basis: the template is a sum of "
            "functions, fewer values; 'break' packs them after the onset and the end of an "
            "event. The default follows the window: free up to a few seconds, break beyond"
        )
        self.table.horizontalHeaderItem(_VALUES).setToolTip(
            "The values of the template of each type that the fit takes from the data"
        )

        self.all_button = QtWidgets.QPushButton("All")
        self.all_button.setToolTip("Check every event type")
        self.all_button.clicked.connect(lambda: self.checks.check_all(True))
        self.none_button = QtWidgets.QPushButton("None")
        self.none_button.setToolTip("Uncheck every event type")
        self.none_button.clicked.connect(lambda: self.checks.check_all(False))
        self.text_button = QtWidgets.QPushButton("As text…")
        self.text_button.setToolTip("The windows as text, to copy or to paste")
        self.text_button.clicked.connect(self.edit_as_text)
        self.text_button.setVisible(editable)
        self.traces_button = QtWidgets.QPushButton("Set them on the ERTs…")
        self.traces_button.setToolTip(
            "The Event-related transients tab, with the window of each type on its traces"
        )
        self.traces_button.clicked.connect(self.traces_requested.emit)
        self.traces_button.setVisible(not editable)
        self.note = QtWidgets.QLabel(
            "The templates use the windows of the ERTs. Set them in the Event-related "
            "transients tab, on the transients or in its form."
        )
        self.note.setWordWrap(True)
        self.note.setVisible(not editable)
        buttons = QtWidgets.QHBoxLayout()
        buttons.addWidget(self.all_button)
        buttons.addWidget(self.none_button)
        buttons.addStretch(1)
        buttons.addWidget(self.text_button)
        buttons.addWidget(self.traces_button)
        self.hint = QtWidgets.QLabel("")
        self.hint.setWordWrap(True)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.note)
        layout.addWidget(self.all_row)
        layout.addWidget(self.table)
        layout.addLayout(buttons)
        layout.addWidget(self.hint)
        self.checks.rows_changed.connect(self._fill)
        self.checks.changed.connect(self._update)
        if bases is not None:
            bases.changed.connect(self._update)
        self.set_baselines_shown(False)
        self._fill()

    # ------------------------------------------------------------------
    # What the forms ask of the types

    def set_types(self, types, counts=None) -> None:
        """The event types after the steps, and their numbers of events."""
        self.windows.set_types(types, counts)

    def set_names(self, names) -> None:
        """Check these types, in this order, and uncheck the others; None
        checks every type."""
        self.checks.set_names(names)

    def names(self) -> tuple | None:
        """The checked types, or None for all of them in name order."""
        return self.checks.names()

    def checked(self) -> list:
        """The checked types, in the order of the table."""
        return self.checks.checked()

    def window_of(self, name: str) -> tuple:
        """The window of a type."""
        return self.windows.window_of(name)

    # ------------------------------------------------------------------

    def is_editable(self) -> bool:
        return self._editable

    def set_baselines_shown(self, shown: bool) -> None:
        """Show the baselines, or not: those of the traces with a method."""
        self._baselines = bool(shown) and self._editable
        self.baseline_row.setVisible(self._baselines)
        for column in (_BASE_START, _BASE_END):
            self.table.setColumnHidden(column, not self._baselines)
        self.table.setColumnHidden(_EVENTS, not self._counts)
        self._update()

    def baselines_shown(self) -> bool:
        return self._baselines

    def edit_as_text(self) -> bool:
        """The dialog of the windows as text; whether it was accepted."""
        dialog = WindowTextDialog(self.checks, self._baselines, self)
        return dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted

    def row_of(self, name: str) -> int:
        """The row of a type in the table."""
        return self.checks.rows().index(name)

    def box(self, name: str, column: int):
        """The box of a type in a column: ``START``, ``END``,
        ``BASE_START`` or ``BASE_END``; in the table of the templates, a
        label of ``START`` or ``END``."""
        return self.table.cellWidget(self.row_of(name), column)

    def reset_button(self, name: str) -> QtWidgets.QToolButton:
        """The button that gives a type the window of all types again."""
        return self.table.cellWidget(self.row_of(name), _RESET)

    def basis_cell(self, name: str) -> _BasisCell:
        """The basis of a type in the table of the templates."""
        return self.table.cellWidget(self.row_of(name), _BASIS)

    def refresh_colors(self) -> None:
        """Draw the colours of the types and of the values again, in the
        mode of the app."""
        for box in (self.all_start, self.all_end, self.all_base_start, self.all_base_end):
            box.set_own(True)
        self._fill()

    def _fill(self) -> None:
        checks, windows = self.checks, self.windows
        names = checks.rows()
        colors = type_colors(windows.types())
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        self.table.setRowCount(len(names))
        for row, name in enumerate(names):
            has_events = windows.has_events(name)
            item = QtWidgets.QTableWidgetItem(name if has_events else f"{name} (no events)")
            item.setData(_NAME, name)
            item.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
            item.setIcon(_swatch(colors.get(name)))
            if not has_events:
                item.setToolTip("No events of this type after the steps")
            self.table.setItem(row, _TYPE, item)
            count = windows.count(name)
            item = QtWidgets.QTableWidgetItem("" if count is None else str(count))
            item.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled)
            item.setTextAlignment(
                QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter
            )
            self.table.setItem(row, _EVENTS, item)
            for column in _BOXES:
                if self._editable:
                    box = _SecondsBox()
                    box.setToolTip(
                        f"The {_WHAT[column]} of {name!r} in seconds from the event; changing "
                        "it gives the type its own"
                    )
                    box.valueChanged.connect(
                        lambda value, name=name, column=column: self._box_changed(name, column, value)
                    )
                else:
                    box = _SecondsLabel()
                    box.setToolTip(
                        f"The {_WHAT[column]} of {name!r} in seconds from the event, as the "
                        "ERTs have it"
                    )
                self.table.setCellWidget(row, column, box)
            if self._editable:
                button = QtWidgets.QToolButton()
                button.setText("↺")
                button.setAutoRaise(True)
                button.setToolTip(f"Give {name!r} the window of all types again")
                button.clicked.connect(lambda _=False, name=name: windows.reset(name, self._baselines))
                self.table.setCellWidget(row, _RESET, button)
            if self.bases is not None:
                self.table.setCellWidget(row, _BASIS, _BasisCell(self.bases, name))
                label = QtWidgets.QLabel()
                label.setContentsMargins(4, 0, 6, 0)
                self.table.setCellWidget(row, _VALUES, label)
        self.table.blockSignals(False)
        self._update()

    def _update(self) -> None:
        """Show the checks, the values and which are the types' own."""
        checks, windows = self.checks, self.windows
        names = checks.rows()
        if self.table.rowCount() != len(names):
            return
        self.all_start.set_quiet(windows.window()[0])
        self.all_end.set_quiet(windows.window()[1])
        self.all_base_start.set_quiet(windows.baseline()[0])
        self.all_base_end.set_quiet(windows.baseline()[1])
        self.table.blockSignals(True)
        for row, name in enumerate(names):
            checked = checks.is_checked(name)
            self.table.item(row, _TYPE).setCheckState(
                QtCore.Qt.CheckState.Checked if checked else QtCore.Qt.CheckState.Unchecked
            )
            window, baseline = windows.window_of(name), windows.baseline_of(name)
            for column, value, own in (
                (_START, window[0], windows.own_window(name) is not None),
                (_END, window[1], windows.own_window(name) is not None),
                (_BASE_START, baseline[0], windows.own_baseline(name) is not None),
                (_BASE_END, baseline[1], windows.own_baseline(name) is not None),
            ):
                box = self.table.cellWidget(row, column)
                box.set_quiet(value)
                box.set_own(own)
                # the windows are those of both runs: one of a type that
                # the traces do not cut is still set here
                box.setEnabled(checked or self._editable)
            if self._editable:
                self.table.cellWidget(row, _RESET).setEnabled(windows.has_own(name, self._baselines))
            if self.bases is not None:
                self._show_basis(row, name, checked)
        self.table.blockSignals(False)
        own = [name for name in names if windows.has_own(name, self._baselines)]
        values = "window or baseline" if self._baselines else "window"
        if not names:
            self.hint.setText(NO_TYPES)
        elif not self._editable and self.bases is not None:
            self.hint.setText(
                "Check boxes: the types fitted. Basis: grey italic follows the window (free "
                "when it is short, break when it is long); bold is a type's own, and ↺ gives "
                "it the default again."
            )
        elif not self._editable:
            self.hint.setText("Check boxes: the types fitted.")
        elif names and not checks.checked():
            self.hint.setText(
                f"{CHECK_TYPES}: none is checked. A type checked is cut, and gets a panel in "
                "the windows views, to set its window on its traces."
            )
        elif own:
            self.hint.setText(
                f"{len(own)} of {len(names)} types have their own {values} (bold); the "
                "others take that of all types. ↺ gives a type that of all types again."
            )
        else:
            self.hint.setText(
                f"Every type takes the {values} of all types; a value changed in the table, "
                "or a window dragged on the ERTs, gives a type its own."
            )
        self._fit_height()

    def _show_basis(self, row: int, name: str, checked: bool) -> None:
        """The basis of a type and the number of values of its template."""
        bases = self.bases
        self.table.cellWidget(row, _BASIS).show_basis(checked)
        label = self.table.cellWidget(row, _VALUES)
        n = bases.size_of(name)
        window = self.windows.window_of(name)
        samples = None if bases.fs() is None or not window[1] > window[0] \
            else basis_size(None, window, bases.fs())
        spec = bases.basis_of(name)
        if n is None or samples is None:
            label.setText("")
            label.setToolTip("")
        elif spec is None:
            label.setText(f"{n}, one per sample")
            label.setToolTip(
                f"The template of {name!r} has a free value at each of the {samples} samples "
                f"of its window: {n} values to fit"
            )
        else:
            label.setText(f"{n} for {samples} samples")
            label.setToolTip(
                f"The template of {name!r} is a sum of {n} functions ({basis_text(spec)}) over "
                f"the {samples} samples of its window: {n} values to fit, and its resolution is "
                "where the functions are (the ticks on the panels of the ERTs)"
            )
        try:
            bases.check(name)
        except ValueError as e:
            label.setText("refused")
            label.setToolTip(str(e))
        label.setEnabled(checked)

    def _fit_height(self) -> None:
        """As tall as the rows, from two to eight, and the header; at
        least as wide as the columns, with room for a name."""
        rows = min(max(self.table.rowCount(), 2), 8)
        header = self.table.horizontalHeader().sizeHint().height()
        row = self.table.verticalHeader().defaultSectionSize()
        self.table.setFixedHeight(header + rows * row + 2 * self.table.frameWidth())
        names = max(
            [self.fontMetrics().horizontalAdvance("Event type")]
            + [self.fontMetrics().horizontalAdvance(f"{n} (no events)") for n in self.checks.rows()
               if not self.windows.has_events(n)]
            + [self.fontMetrics().horizontalAdvance(n) for n in self.checks.rows()]
        )
        # the columns as wide as their contents ask, which the header
        # gives them only once it is laid out
        header = self.table.horizontalHeader()
        width = min(names, 200) + 60 + sum(
            max(self.table.sizeHintForColumn(column), header.sectionSizeHint(column))
            for column in range(1, self.table.columnCount()) if not self.table.isColumnHidden(column)
        )
        scroll = self.table.verticalScrollBar().sizeHint().width() if self.table.rowCount() > 8 else 0
        self.table.setMinimumWidth(width + scroll + 2 * self.table.frameWidth())

    def _box_changed(self, name: str, column: int, value: float) -> None:
        windows = self.windows
        if column == _START:
            windows.set_own_window(name, (value, windows.window_of(name)[1]))
        elif column == _END:
            windows.set_own_window(name, (windows.window_of(name)[0], value))
        elif column == _BASE_START:
            windows.set_own_baseline(name, (value, windows.baseline_of(name)[1]))
        else:
            windows.set_own_baseline(name, (windows.baseline_of(name)[0], value))

    def _item_changed(self, item: QtWidgets.QTableWidgetItem) -> None:
        if item.column() != _TYPE:
            return
        self.checks.set_checked(item.data(_NAME), item.checkState() == QtCore.Qt.CheckState.Checked)


class RelabelForm(QtWidgets.QWidget):
    """A ``Relabel`` step: rename event types by the value of a level."""

    kind = "Relabel"
    title = "Rename event types by a recording level"
    changed = QtCore.Signal()

    def __init__(self, step: Relabel | None = None, types=(), parent=None):
        super().__init__(parent)
        layout = _form_layout(self)
        self.level = QtWidgets.QComboBox()
        self.level.addItems(RecordingId.LEVELS)
        self.level.setCurrentText("label")
        self.names = QtWidgets.QPlainTextEdit()
        self.names.setPlaceholderText("RDMS: rlp=ipsilp, llp=contralp\nLDMS: rlp=contralp, llp=ipsilp")
        self.names.setToolTip(
            "One line per value of the level: the event types renamed for the "
            "recordings of that value"
        )
        layout.addRow("Level", self.level)
        layout.addRow("Renamings", self.names)
        layout.addRow(QtWidgets.QLabel(f"Types here: {names_text(sorted(types)) or 'none'}"))
        if step is not None:
            self.level.setCurrentText(step.level)
            self.names.setPlainText(relabel_text(step.names))
        _watch(self)

    def value(self) -> Relabel:
        return Relabel(self.level.currentText(), parse_relabel(self.names.toPlainText()))


def _types_completer(field: QtWidgets.QLineEdit, types) -> None:
    """Complete the last of the names typed in ``field`` from ``types``."""
    types = sorted(types)
    if not types:
        return
    completer = QtWidgets.QCompleter(types, field)
    completer.setCaseSensitivity(QtCore.Qt.CaseSensitivity.CaseInsensitive)
    completer.setCompletionMode(QtWidgets.QCompleter.CompletionMode.PopupCompletion)

    def typed(text: str) -> None:
        last = re.split(r"[,\s]+", text)[-1]
        completer.setCompletionPrefix(last)
        if last and field.hasFocus():
            completer.complete()

    def chosen(name: str) -> None:
        parts = re.split(r"([,\s]+)", field.text())
        parts[-1] = name
        field.setText("".join(parts))

    completer.setWidget(field)
    field.textEdited.connect(typed)
    completer.activated.connect(chosen)


def _checked_line(check: QtWidgets.QCheckBox, field: QtWidgets.QLineEdit) -> None:
    """A field that its check box turns on: typing in it checks it, and
    the field is greyed while it is unchecked."""
    field.setEnabled(check.isChecked())
    check.toggled.connect(field.setEnabled)

    def typed(text: str) -> None:
        if text.strip() and not check.isChecked():
            check.setChecked(True)

    field.textChanged.connect(typed)


class FindEventsForm(QtWidgets.QWidget):
    """A ``FindEvents`` step, as a sentence: "For each pel, find the
    first mag after it, within 5 s, unless lp comes between them; name
    the events found REWmag, and the other mag NOREWmag"."""

    kind = "FindEvents"
    title = "Find events around others"
    changed = QtCore.Signal()

    def __init__(self, step: FindEvents | None = None, types=(), parent=None):
        super().__init__(parent)
        grid = QtWidgets.QGridLayout(self)
        grid.setColumnStretch(1, 1)
        self.source = _line("The event types each of whose events looks for one of the others: 'pel'")
        self.reference = _line("The event types whose events are found: 'mag'")
        self.reject = _line("Event types whose events, between the two, make it no match: 'lp'")
        for field in (self.source, self.reference, self.reject):
            _types_completer(field, types)
        self.direction = QtWidgets.QComboBox()
        self.direction.addItem("first", "forward")
        self.direction.addItem("last", "backward")
        self.direction.setToolTip(
            "first … after it: each source event finds the next reference event; "
            "last … before it: the reference event just before it"
        )
        self.side = QtWidgets.QLabel("after it")
        self.within = QtWidgets.QCheckBox("within")
        self.tolerance = _line("The longest time between the two events, in seconds", "")
        self.tolerance.setMaximumWidth(90)
        self.unless = QtWidgets.QCheckBox("unless")
        self.concatenate_as = _line("The new event type of the events found: 'REWmag'")
        self.inverse = QtWidgets.QCheckBox("Name the other")
        self.add_inverse_as = _line("The new event type of the events of the reference types not found")
        self.split = QtWidgets.QCheckBox("Split the found by delay")
        self.bins = _line("A number of bins of the delay, or their edges in seconds: '0, 1, 2, 5'")
        self.labels = _line("The new event type of each bin: 'fast, mid, slow'")
        self.exact = QtWidgets.QCheckBox("An event at the same moment counts")
        self.exact.setChecked(True)
        _checked_line(self.within, self.tolerance)
        _checked_line(self.unless, self.reject)
        _checked_line(self.inverse, self.add_inverse_as)
        _checked_line(self.split, self.bins)
        _checked_line(self.split, self.labels)
        row = 0
        grid.addWidget(QtWidgets.QLabel("For each"), row, 0)
        grid.addWidget(self.source, row, 1, 1, 3)
        row += 1
        grid.addWidget(QtWidgets.QLabel("find the"), row, 0)
        line = QtWidgets.QHBoxLayout()
        line.addWidget(self.direction)
        line.addWidget(self.reference, 1)
        line.addWidget(self.side)
        grid.addLayout(line, row, 1, 1, 3)
        row += 1
        grid.addWidget(self.within, row, 0)
        line = QtWidgets.QHBoxLayout()
        line.addWidget(self.tolerance)
        line.addWidget(QtWidgets.QLabel("s"))
        line.addStretch(1)
        grid.addLayout(line, row, 1, 1, 3)
        row += 1
        grid.addWidget(self.unless, row, 0)
        line = QtWidgets.QHBoxLayout()
        line.addWidget(self.reject, 1)
        line.addWidget(QtWidgets.QLabel("comes between them"))
        grid.addLayout(line, row, 1, 1, 3)
        row += 1
        grid.addWidget(QtWidgets.QLabel("Name the events found"), row, 0)
        grid.addWidget(self.concatenate_as, row, 1, 1, 3)
        row += 1
        grid.addWidget(self.inverse, row, 0)
        grid.addWidget(self.add_inverse_as, row, 1, 1, 3)
        row += 1
        grid.addWidget(self.split, row, 0)
        grid.addWidget(self.bins, row, 1)
        grid.addWidget(self.labels, row, 2, 1, 2)
        row += 1
        grid.addWidget(self.exact, row, 0, 1, 4)
        row += 1
        self.types_label = QtWidgets.QLabel(f"Types here: {names_text(sorted(types)) or 'none'}")
        self.types_label.setWordWrap(True)
        grid.addWidget(self.types_label, row, 0, 1, 4)
        self.direction.currentIndexChanged.connect(self._direction_changed)
        self.reference.textChanged.connect(self._reference_changed)
        if step is not None:
            self.reference.setText(names_text(step.reference))
            self.source.setText(names_text(step.source))
            self.reject.setText(names_text(step.reject))
            self.direction.setCurrentIndex(self.direction.findData(step.direction))
            self.exact.setChecked(step.allow_exact_matches)
            self.tolerance.setText("" if step.tolerance is None else _number(step.tolerance))
            self.concatenate_as.setText(step.concatenate_as or "")
            self.add_inverse_as.setText(step.add_inverse_as or "")
            if isinstance(step.bins, tuple):
                self.bins.setText(", ".join(_number(b) for b in step.bins))
            elif step.bins is not None:
                self.bins.setText(str(step.bins))
            self.labels.setText(names_text(step.labels))
        self._reference_changed()
        _watch(self)

    def _direction_changed(self, *_) -> None:
        self.side.setText("after it" if self.direction.currentData() == "forward" else "before it")

    def _reference_changed(self, *_) -> None:
        names = parse_names(self.reference.text()) if self.reference.text().strip() else ()
        self.inverse.setText(f"Name the other {names_text(names)}" if len(names) == 1 else "Name the others")

    def value(self) -> FindEvents:
        bins = None
        bins_text = self.bins.text().strip() if self.split.isChecked() else ""
        if bins_text:
            if re.fullmatch(r"\d+", bins_text):
                bins = int(bins_text)
            else:
                bins = tuple(_float(b, "The bins") for b in re.split(r"[,\s]+", bins_text) if b)
        tolerance = self.tolerance.text().strip() if self.within.isChecked() else ""
        labels = self.labels.text().strip() if self.split.isChecked() else ""
        inverse = self.add_inverse_as.text().strip() if self.inverse.isChecked() else ""
        return FindEvents(
            parse_names(self.reference.text()),
            parse_names(self.source.text()),
            reject=parse_names(self.reject.text()) if self.unless.isChecked() else (),
            direction=self.direction.currentData(),
            allow_exact_matches=self.exact.isChecked(),
            tolerance=_float(tolerance, "The time 'within'") if tolerance else None,
            concatenate_as=self.concatenate_as.text().strip() or None,
            add_inverse_as=inverse or None,
            bins=bins,
            labels=parse_names(labels) if labels else None,
        )


# what "Add a condition" puts into the condition of a keep step, with the
# name of the menu entry
CONDITIONS = (
    ("Time in the session", "60 <= onset < 600"),
    ("Number among its type", "number <= 4"),
    ("Delay to the next event of another type", 'after("mag") <= 2'),
    ("Delay since the last event of another type", 'before("mag") > 5'),
    ("Inside an event of another type", 'during("CS")'),
    ("A recording name", 'session in ("1", "2")'),
)


class KeepEventsForm(QtWidgets.QWidget):
    """A ``KeepEvents`` step: the events of some types that meet a
    condition, named, and the others named or left out."""

    kind = "KeepEvents"
    title = "Keep events where…"
    changed = QtCore.Signal()

    def __init__(self, step: KeepEvents | None = None, types=(), parent=None, *, columns=()):
        super().__init__(parent)
        layout = _form_layout(self)
        self.types = _line("The event types whose events are tested: 'CS'")
        _types_completer(self.types, types)
        self.where = _line(
            "What an event must meet to be kept, such as '1 <= trial <= 4', 'onset < 600', "
            "'after(\"mag\") <= 2' or 'during(\"CS\")'"
        )
        self.add_condition = QtWidgets.QToolButton()
        self.add_condition.setText("Add a condition")
        self.add_condition.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QtWidgets.QMenu(self.add_condition)
        for text, condition in CONDITIONS:
            menu.addAction(text, lambda condition=condition: self.insert(condition))
        self.columns_menu = menu.addMenu("A column of the events file")
        self.add_condition.setMenu(menu)
        self.name = _line("The new type of the events kept; empty: they keep their type")
        self.others_named = QtWidgets.QRadioButton("are named")
        self.others_out = QtWidgets.QRadioButton("are left out")
        self.others_named.setChecked(True)
        self.others = _line("The new type of the events not kept: 'CS_late'")
        self.others_named.toggled.connect(self.others.setEnabled)
        self.keep = QtWidgets.QCheckBox("Keep their events as they are too, beside the new types")
        self.keep.setToolTip("The events are copied into the new types rather than renamed")
        self.leak = QtWidgets.QLabel(
            "Events left out are still in the data: their response goes into the templates "
            "of the events around them. Naming them keeps them in the fit."
        )
        self.leak.setWordWrap(True)
        self.leak.setStyleSheet(error_style(warning=True))
        self.names_label = QtWidgets.QLabel("")
        self.names_label.setWordWrap(True)
        layout.addRow("Of the events of", self.types)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.where, 1)
        row.addWidget(self.add_condition)
        layout.addRow("keep those where", row)
        layout.addRow("Name the events kept", self.name)
        others = QtWidgets.QHBoxLayout()
        others.addWidget(self.others_named)
        others.addWidget(self.others, 1)
        others.addWidget(self.others_out)
        layout.addRow("The others", others)
        layout.addRow("", self.keep)
        layout.addRow(self.leak)
        layout.addRow(self.names_label)
        self.set_context(types, columns)
        if step is not None:
            self.types.setText(names_text(step.types))
            self.where.setText(step.where)
            self.name.setText(step.name or "")
            if step.others is None and not step.keep:
                self.others_out.setChecked(True)
            self.others.setText(step.others or "")
            self.keep.setChecked(step.keep)
        self.others_out.toggled.connect(self._show_leak)
        self.keep.toggled.connect(self._show_leak)
        self._show_leak()
        _watch(self)

    def set_context(self, types, columns=()) -> None:
        """The types and the columns of the events that the step is given."""
        self.columns_menu.clear()
        for column in columns:
            self.columns_menu.addAction(column, lambda column=column: self.insert(f"{column} == 1"))
        self.columns_menu.setEnabled(bool(columns))
        names = ["onset", "duration", "number", "count", *columns]
        self.names_label.setText(
            f"It can read {', '.join(names)}, the names of the recording (subject, session …), "
            f"and after(\"type\"), before(\"type\") and during(\"type\"). "
            f"Types here: {names_text(sorted(types)) or 'none'}"
        )

    def insert(self, condition: str) -> None:
        """Add a condition to those typed, with "and"."""
        text = self.where.text().strip()
        self.where.setText(f"{text} and {condition}" if text else condition)
        self.where.setFocus()

    def _show_leak(self, *_) -> None:
        self.leak.setVisible(self.others_out.isChecked() and not self.keep.isChecked())

    def value(self) -> KeepEvents:
        others = self.others.text().strip() if self.others_named.isChecked() else ""
        return KeepEvents(
            parse_names(self.types.text()),
            self.where.text().strip(),
            name=self.name.text().strip() or None,
            others=others or None,
            keep=self.keep.isChecked(),
        )


class EventEndsForm(QtWidgets.QWidget):
    """An ``EventEnds`` step: an event at the end of each long one."""

    kind = "EventEnds"
    title = "The ends of long events"
    changed = QtCore.Signal()

    def __init__(self, step: EventEnds | None = None, types=(), parent=None):
        super().__init__(parent)
        layout = _form_layout(self)
        self.types = _line("The event types whose events last: 'CS'")
        _types_completer(self.types, types)
        self.name = _line("The new event type at the end of each: 'CS_off'")
        self.keep = QtWidgets.QCheckBox("Keep the long events too")
        self.keep.setChecked(True)
        layout.addRow("At the end of each", self.types)
        layout.addRow("an event named", self.name)
        layout.addRow("", self.keep)
        layout.addRow(QtWidgets.QLabel(f"Types here: {names_text(sorted(types)) or 'none'}"))
        if step is not None:
            self.types.setText(names_text(step.types))
            self.name.setText(step.name)
            self.keep.setChecked(step.keep)
        _watch(self)

    def value(self) -> EventEnds:
        return EventEnds(parse_names(self.types.text()), self.name.text().strip(), keep=self.keep.isChecked())


def recording_text(key) -> str:
    """A recording by the names that tell recordings apart: "s3 · 4"."""
    return " · ".join(str(v) for v in key)


class LeaveOutEventsForm(QtWidgets.QWidget):
    """A ``LeaveOutEvents`` step: the events picked by hand, a row per
    pick; picks are made in the raster of the Events tab."""

    kind = "LeaveOutEvents"
    title = "Leave out by hand"
    changed = QtCore.Signal()

    def __init__(self, step: LeaveOutEvents | None = None, types=(), parent=None, *, short=None):
        super().__init__(parent)
        # the names of a recording as shown: those that vary
        self.short = short or recording_text
        self.picks: list = list(step.picks) if step is not None else []
        self.table = QtWidgets.QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Recording", "Type", "From", "To", "Events", "Reason"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemChanged.connect(self._reason_typed)
        self.remove_button = QtWidgets.QPushButton("Remove")
        self.remove_button.clicked.connect(self.remove_selected)
        help_label = QtWidgets.QLabel(
            "Events picked in the view: choose 'picks events' to drag over them, or Alt+click one. "
            "The recipe keeps each pick by recording, type and onset, so the script leaves out the "
            "same events; if an events file changes and a pick no longer matches an event, the step "
            "says so rather than leaving out a neighbour."
        )
        help_label.setWordWrap(True)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(help_label)
        layout.addWidget(self.table, 1)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.remove_button)
        row.addStretch(1)
        layout.addLayout(row)
        self._fill()

    def _fill(self) -> None:
        from .raster import time_text

        self.table.blockSignals(True)
        self.table.setRowCount(len(self.picks))
        for i, (rec, name, onsets, reason) in enumerate(self.picks):
            values = [self.short(rec), name, time_text(min(onsets), True),
                      time_text(max(onsets), True) if len(onsets) > 1 else "", str(len(onsets)), reason]
            for j, value in enumerate(values):
                item = QtWidgets.QTableWidgetItem(value)
                flags = QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsSelectable
                if j == 5:
                    flags |= QtCore.Qt.ItemFlag.ItemIsEditable
                item.setFlags(flags)
                self.table.setItem(i, j, item)
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.blockSignals(False)

    def _reason_typed(self, item) -> None:
        if item.column() == 5:
            rec, name, onsets, _ = self.picks[item.row()]
            self.picks[item.row()] = (rec, name, onsets, item.text().strip())
            self.changed.emit()

    def add(self, picks) -> None:
        """Add picks, ``(recording, type, onsets, reason)``."""
        self.picks.extend(picks)
        self._fill()
        self.changed.emit()

    def remove_selected(self) -> None:
        rows = sorted({index.row() for index in self.table.selectionModel().selectedRows()}, reverse=True)
        for row in rows:
            del self.picks[row]
        if rows:
            self._fill()
            self.changed.emit()

    def value(self) -> LeaveOutEvents:
        return LeaveOutEvents(self.picks)


class CombineTypesForm(QtWidgets.QWidget):
    """A ``CombineTypes`` step: a new event type made of the events of
    several."""

    kind = "CombineTypes"
    title = "Combine event types into a new one"
    changed = QtCore.Signal()

    def __init__(self, step: CombineTypes | None = None, types=(), parent=None):
        super().__init__(parent)
        layout = _form_layout(self)
        self.types = _line("The event types whose events make the new type: 'pel, suc'")
        self.name = _line("The name of the new event type: 'rew'")
        self.keep = QtWidgets.QCheckBox("Keep the events of these types too")
        self.keep.setChecked(True)
        self.keep.setToolTip(
            "Off: the events of these types become events of the new type, as a rename"
        )
        layout.addRow("Types", self.types)
        layout.addRow("New type", self.name)
        layout.addRow("", self.keep)
        layout.addRow(QtWidgets.QLabel(f"Types here: {names_text(sorted(types)) or 'none'}"))
        if step is not None:
            self.types.setText(names_text(step.types))
            self.name.setText(step.name)
            self.keep.setChecked(step.keep)
        _watch(self)

    def value(self) -> CombineTypes:
        return CombineTypes(parse_names(self.types.text()), self.name.text().strip(), self.keep.isChecked())


class SelectTypesForm(QtWidgets.QWidget):
    """A ``SelectTypes`` step: keep the events of some types only."""

    kind = "SelectTypes"
    title = "Keep some event types only"
    changed = QtCore.Signal()

    def __init__(self, step: SelectTypes | None = None, types=(), parent=None):
        super().__init__(parent)
        layout = _form_layout(self)
        self.types = _line("The event types that are kept")
        layout.addRow("Types kept", self.types)
        layout.addRow(QtWidgets.QLabel(f"Types here: {names_text(sorted(types)) or 'none'}"))
        if step is not None:
            self.types.setText(names_text(step.types))
        elif types:
            self.types.setText(names_text(sorted(types)))
        _watch(self)

    def value(self) -> SelectTypes:
        return SelectTypes(parse_names(self.types.text()))


STEP_FORMS = {
    form.kind: form for form in (
        RelabelForm, FindEventsForm, CombineTypesForm, SelectTypesForm, KeepEventsForm,
        EventEndsForm, LeaveOutEventsForm,
    )
}


class StepDialog(QtWidgets.QDialog):
    """A dialog that makes or edits one step; ``step`` holds it once the
    dialog is accepted. A step that its class refuses is not accepted,
    and the dialog shows why.

    Args:
        kind: ``"Relabel"``, ``"FindEvents"``, ``"CombineTypes"`` or
            ``"SelectTypes"``.
        step: The step to edit, or None for a new one.
        types: The event types that the step is given, to name them.
    """

    def __init__(self, kind: str, step=None, types=(), parent=None):
        super().__init__(parent)
        self.form = STEP_FORMS[kind](step, types)
        self.setWindowTitle(self.form.title)
        self.step = None
        self.error = QtWidgets.QLabel()
        self.error.setWordWrap(True)
        self.error.setStyleSheet(error_style())
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.form)
        layout.addWidget(self.error)
        layout.addWidget(buttons)
        self.resize(520, self.sizeHint().height())

    def accept(self) -> None:
        try:
            self.step = self.form.value()
        except (ValueError, TypeError) as e:
            self.error.setText(str(e))
            return
        super().accept()


# ----------------------------------------------------------------------
# The analyses


class ErtForm(QtWidgets.QWidget):
    """The arguments of ``extract_erts`` (the event-related transients)
    but the data and the events: ``values()`` gives them as
    ``ErtRecipe`` takes them.

    The event types are those after the steps, which ``set_types``
    gives, in a table with the window of each and, with a method, the
    baseline of each (``WindowTable``), where the windows are edited.
    The types are opt-in: each comes unchecked, and those checked are
    the ``event_types`` of the recipe (None while every type is). The
    window and the baseline of all types are pairs while no checked type
    has its own (see ``TypeChecks.trace_values``). The windows are those
    of the templates too. A recipe given checks exactly its types, and
    one whose baseline is given without a method is given back as it is
    until the method changes.

    The margin (``margin_value``) is not a part of the recipe: the app
    cuts the traces wider than their windows by it, to see them past
    each window (``ErtRecipe.wide``), and saves and exports them cut to
    the windows.

    Args:
        windows: The windows of the types, shared with the form of the
            templates; None makes them.

    Signals:
        changed: A field changed, the event types or their windows.
    """

    changed = QtCore.Signal()

    def __init__(self, windows: TypeWindows | None = None, parent=None):
        super().__init__(parent)
        layout = _form_layout(self)
        self.method = QtWidgets.QComboBox()
        self.method.addItem("None", None)
        self.method.addItem("Subtract the baseline", "baseline")
        self.method.addItem("z-score to the baseline", "z")
        self.method.setToolTip("What each trace is made relative to")
        self.margin_share = QtWidgets.QSpinBox()
        self.margin_share.setRange(0, 500)
        self.margin_share.setSuffix(" %")
        self.margin_share.setValue(round(MARGIN[0] * 100))
        self.margin_share.setToolTip("The margin each side of a window, as a share of its length")
        self.margin_least = QtWidgets.QDoubleSpinBox()
        self.margin_least.setRange(0.0, 1e4)
        self.margin_least.setDecimals(1)
        self.margin_least.setSuffix(" s")
        self.margin_least.setValue(MARGIN[1])
        self.margin_least.setToolTip("The least margin each side of a window")
        margin = QtWidgets.QHBoxLayout()
        margin.addWidget(self.margin_share)
        margin.addWidget(QtWidgets.QLabel("each side, at least"))
        margin.addWidget(self.margin_least)
        margin.addStretch(1)
        self.margin_note = QtWidgets.QLabel(
            "The traces are cut this much wider than their windows, to be seen past them; "
            "what is saved and exported is cut to the windows."
        )
        self.margin_note.setWordWrap(True)
        # the types are opt-in: each comes unchecked
        self.event_types = WindowTable(TypeChecks(windows, checked=False), editable=True)
        layout.addRow("Relative to", self.method)
        layout.addRow("Margin", margin)
        layout.addRow("", self.margin_note)
        layout.addRow(QtWidgets.QLabel("<b>Windows (s)</b>, of the ERTs and the templates"))
        layout.addRow(self.event_types)
        # the baseline of a recipe without a method, given back until the
        # method changes
        self._kept_baseline = False
        self.method.currentIndexChanged.connect(self._method_changed)
        self._method_changed()
        _watch(self)

    @property
    def checks(self) -> TypeChecks:
        """The types that the traces take, over the shared windows."""
        return self.event_types.checks

    def _method_changed(self, *_) -> None:
        self._kept_baseline = False
        self.event_types.set_baselines_shown(self.method.currentData() is not None)

    def set_types(self, types, counts=None) -> None:
        """The event types after the steps of the events recipe, and the
        number of events of each."""
        self.event_types.set_types(types, counts)

    def margin_value(self) -> tuple:
        """``(share, seconds)`` of the margin, as ``ErtRecipe.wide`` takes
        it."""
        return (self.margin_share.value() / 100.0, self.margin_least.value())

    def values(self) -> dict:
        return self.checks.trace_values(
            self.method.currentData(), keep_baseline=self._kept_baseline
        )

    def set_recipe(self, recipe) -> None:
        self.method.setCurrentIndex(
            0 if recipe.method is None else self.method.findData(recipe.method)
        )
        self.checks.set_trace_recipe(recipe.window, recipe.baseline_window, recipe.event_types)
        self._kept_baseline = recipe.method is None and recipe.baseline_window is not None
        self.changed.emit()


class TemplateForm(QtWidgets.QWidget):
    """The arguments of ``two_level_fit`` but the data and the events:
    ``values()`` gives them as ``TemplateRecipe`` takes them.

    The event types are those after the steps, which ``set_types``
    gives, in a table with the window of each (``WindowTable``): the
    windows are those of the traces, shown and not edited, and the check
    boxes say which types are fitted. The window is that of all types
    while no checked type has its own, else a dict of the window of each
    checked type (see ``TypeChecks.template_values``). Each type has its
    basis in the table (``TypeBases``), whose defaults need the rate of
    the signal and the durations of the events (``set_context``).

    Args:
        windows: The windows of the types, shared with the form of the
            traces; None makes them.

    Signals:
        changed: A field changed, the event types or their windows.
    """

    changed = QtCore.Signal()

    def __init__(self, windows: TypeWindows | None = None, parent=None):
        super().__init__(parent)
        layout = _form_layout(self)
        self.pooling = QtWidgets.QComboBox()
        for key, text in _POOLINGS.items():
            self.pooling.addItem(text, key)
        self.levels = _line(
            "The recording levels of a group: empty for the recording site, '()' for "
            "none, 'subject, label'; for Shrink, the pooling levels between a recording "
            "and its group, nested as 'subject; cohort', each within the groups"
        )
        self.groups = _line(
            "The recording levels whose values each get a template of their own, never "
            "pooled with each other: 'subject, label, task'; empty for all recordings "
            "in one group"
        )
        self.penalty = _line(
            "'cv' to choose the penalties by cross-validation, or penalties in events "
            "per edge of the tree, from the recording upwards: '30, inf'",
            "cv",
        )
        self.block_s = QtWidgets.QDoubleSpinBox()
        self.block_s.setRange(0.001, 1e6)
        self.block_s.setDecimals(3)
        self.block_s.setValue(300.0)
        self.block_s.setToolTip("The length of the time blocks of the cross-validation")
        self.folds = QtWidgets.QSpinBox()
        self.folds.setRange(2, 1000)
        self.folds.setValue(6)
        self.intercept = QtWidgets.QCheckBox("A constant per recording")
        self.intercept.setChecked(True)
        self.min_events = QtWidgets.QSpinBox()
        self.min_events.setRange(0, 1_000_000)
        self.min_events.setValue(10)
        self.min_events.setToolTip("The fewest events of a type that a template is fitted from")
        checks = TypeChecks(windows)
        self.bases = TypeBases(checks.windows, self)
        self.event_types = WindowTable(checks, editable=False, bases=self.bases)
        self.per_event = QtWidgets.QCheckBox("Fit the scale of every event")
        self.per_event.setChecked(True)
        self.non_negative = QtWidgets.QCheckBox("Hold the scales at zero or above")
        self.non_negative.setChecked(True)
        self.non_negative.setToolTip(
            "A response that goes the other way, or none, gets the scale 0; off: "
            "the unconstrained scales, negative ones included"
        )
        layout.addRow(QtWidgets.QLabel("<b>Windows (s) and bases</b>"))
        layout.addRow(self.event_types)
        layout.addRow("Pooling", self.pooling)
        layout.addRow("Groups", self.groups)
        layout.addRow("Group levels", self.levels)
        # the columns of the recordings that the levels can name
        self.columns_note = QtWidgets.QLabel("")
        self.columns_note.setWordWrap(True)
        self.set_columns(())
        layout.addRow("", self.columns_note)
        layout.addRow("Penalty", self.penalty)
        layout.addRow("Block (s)", self.block_s)
        layout.addRow("Folds", self.folds)
        layout.addRow("", self.intercept)
        layout.addRow("Fewest events", self.min_events)
        layout.addRow("", self.per_event)
        layout.addRow("", self.non_negative)
        self.pooling.currentIndexChanged.connect(self._enable)
        self.per_event.toggled.connect(self._enable)
        self._enable()
        _watch(self)

    @property
    def checks(self) -> TypeChecks:
        """The types that the templates fit, over the shared windows."""
        return self.event_types.checks

    def set_types(self, types, counts=None) -> None:
        """The event types after the steps of the events recipe, and the
        number of events of each."""
        self.event_types.set_types(types, counts)

    def set_context(self, fs, durations=None) -> None:
        """The rate of the signal and the durations of the events of the
        types with a fixed one, for the default bases."""
        self.bases.set_context(fs, durations)

    def set_columns(self, columns) -> None:
        """The columns of the recordings of the project (``Column``),
        named under the levels: they can be named as levels."""
        if columns:
            named = ", ".join(f"{c.name} (by {' and '.join(c.by)})" for c in columns)
            self.columns_note.setText(f"Columns of the recordings, to name as levels: {named}.")
        else:
            self.columns_note.setText(
                "Columns of the recordings, such as a region, are added on the Recordings tab "
                "of preprocessing (Columns of the recordings…)."
            )

    def _enable(self, *_) -> None:
        pooling = self.pooling.currentData()
        self.levels.setEnabled(pooling in ("group", "shrink"))
        self.columns_note.setVisible(pooling in ("group", "shrink"))
        # the levels of a Group are its groups; those of a Shrink pool
        # within its groups
        label = self.layout().labelForField(self.levels)
        if label is not None:
            label.setText("Pooling levels" if pooling == "shrink" else "Group levels")
        for field in (self.groups, self.penalty, self.block_s, self.folds):
            field.setEnabled(pooling == "shrink")
        self.non_negative.setEnabled(self.per_event.isChecked())

    def pooling_value(self):
        pooling = self.pooling.currentData()
        if pooling == "group":
            return Group(parse_levels(self.levels.text()))
        if pooling == "shrink":
            return Shrink(
                parse_levels(self.levels.text()),
                parse_penalty(self.penalty.text()),
                self.block_s.value(),
                self.folds.value(),
                groups=parse_names(self.groups.text()),
            )
        return pooling

    def values(self) -> dict:
        windows = self.checks.template_values()
        return {
            "window": windows["window"],
            "pooling": self.pooling_value(),
            "intercept": self.intercept.isChecked(),
            "basis": self.bases.recipe_value(self.checks.checked()),
            "min_events": self.min_events.value(),
            "event_types": windows["event_types"],
            "per_event": self.per_event.isChecked(),
            "non_negative": self.non_negative.isChecked(),
        }

    def set_recipe(self, recipe) -> None:
        pooling = recipe.pooling
        if isinstance(pooling, Group):
            key = "group"
        elif isinstance(pooling, Shrink):
            key = "shrink"
            self.penalty.setText(penalty_text(pooling.penalty))
            self.block_s.setValue(pooling.block_s)
            self.folds.setValue(pooling.folds)
            self.groups.setText(names_text(pooling.groups))
        else:
            key = pooling
        if isinstance(pooling, (Group, Shrink)):
            self.levels.setText(levels_text(pooling.levels))
        self.pooling.setCurrentIndex(self.pooling.findData(key))
        self.intercept.setChecked(recipe.intercept)
        self.bases.set_recipe(recipe.basis)
        self.min_events.setValue(recipe.min_events)
        self.checks.set_template_recipe(recipe.window, recipe.event_types)
        self.per_event.setChecked(recipe.per_event)
        self.non_negative.setChecked(recipe.non_negative)
        self._enable()
        self.changed.emit()
