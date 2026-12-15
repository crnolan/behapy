"""Recipes: the event-extraction half of the workbench, as data.

A recipe holds the arguments of the calls of an analysis, and nothing
else. ``run(derivative)`` makes the calls on a ``Derivative``, and
``to_script(derivative)`` writes a Python script that makes the same
calls with the same arguments, importing only behapy, numpy and pandas,
so that what the app computes can be computed again without it, to the
last bit.

- ``EventsRecipe``: the events of the derivative, without the
  recordings it leaves out (``exclude_levels``, which the other recipes
  leave out of their data too) and the event types it leaves out
  (``exclude_types``), changed by its steps in order: ``Relabel`` (rename event types by the value of a recording
  level, as ``examples/analyse.py`` does by recording site),
  ``FindEvents`` (``behapy.events.find_events``), ``CombineTypes`` (a
  new type made of the events of several, ``behapy.events.combine_events``),
  ``KeepEvents`` (the events that meet a condition,
  ``behapy.events.keep_events``), ``EventEnds`` (an event at the end of
  each long one, ``behapy.events.event_ends``), ``LeaveOutEvents``
  (events picked by hand, ``behapy.events.leave_out_events``) and
  ``SelectTypes``. Single recordings can be left out too
  (``exclude_recordings``), and stretches of time, of the events and of
  the data (``exclude_stretches`` and ``time_range``).
- ``ErtRecipe``: ``behapy.events.extract_erts`` (event-related
  transients) on the dF/F or the z of one signal, with the events of its
  events recipe, of every type or of the types it names. ``wide`` gives the
  same recipe with its windows widened (``widened``), so that the traces
  can be seen past them, and ``crop`` cuts what it gives back to the
  windows: what ``run`` gives, to the last bit.
- ``TemplateRecipe``: ``behapy.templates.two_level_fit`` (the templates
  of ``build_templates``, then the scales of ``fit_event_scales``) on the
  dF/F or the z of one signal, with the events of its events recipe.

``tables(result)`` gives the outputs of a recipe as frames by name: the
script writes each to ``<name>.parquet`` in its output folder.
``save_analysis(derivative, result, name)`` saves them as an
analysis of the project (``Dataset.save_analysis``), with the recipe
and its script.

``recipe_to_dict`` and ``recipe_from_dict`` give a recipe as a value
that JSON holds, and back: the form in which an analysis keeps it.
"""

from __future__ import annotations

import inspect
import math
import numbers
from dataclasses import dataclass, field, fields, replace

import numpy as np
import pandas as pd

from behapy import __version__
from behapy.columns import Column, add_columns
from behapy.containers import Derivative
from behapy.dataset import RecordingId
from behapy.events import (
    check_condition,
    combine_events,
    event_ends,
    extract_erts,
    find_events,
    keep_events,
    leave_out_events,
    leave_out_stretches,
)
from behapy.templates import (
    Group,
    Shrink,
    TwoLevelFit,
    break_basis,
    bspline_basis,
    raised_cosine_basis,
    two_level_fit,
)

__all__ = [
    "BASES",
    "BASIS_FUNCTIONS",
    "BASIS_SECONDS",
    "FREE_OFFSETS",
    "MARGIN",
    "CombineTypes",
    "EventEnds",
    "EventsRecipe",
    "ErtRecipe",
    "FindEvents",
    "KeepEvents",
    "LeaveOutEvents",
    "QUANTITIES",
    "Relabel",
    "SelectTypes",
    "TemplateRecipe",
    "basis_matrix",
    "basis_peaks",
    "basis_size",
    "basis_spec",
    "default_basis",
    "fixed_durations",
    "pooling_columns",
    "recipe_from_dict",
    "recipe_to_dict",
    "widened",
]

# The quantities of a signal that a recipe can analyse: the methods of
# Derivative of the same names
QUANTITIES = ("dff", "z")
# The bases of a template, by name: the functions of behapy.templates
BASES = {"bspline": bspline_basis, "raised_cosine": raised_cosine_basis, "break": break_basis}
# The keywords of a basis that a recipe gives in seconds, by basis: the
# function takes them in samples
BASIS_SECONDS = {"break": ("breaks",)}
# The guidance of break_basis, as default_basis follows it: a window of up
# to this many samples needs no basis, and a longer one is fitted on
# break_basis with this many functions
FREE_OFFSETS = 128
BASIS_FUNCTIONS = 32
# The fewest samples from the onset to the end of an event for a break
# at its end: closer, the knots after the onset are dense there already
_END_BREAK = 16
# The margin of the traces cut wider than their windows: a share of the
# length of a window each side, and at least this many seconds
MARGIN = (0.25, 2.0)


def widened(window, margin=MARGIN) -> tuple:
    """A window with a margin each side, to see the traces past it.

    The margin is a share of the length of the window, and at least some
    seconds: with the default, a quarter of the window and at least 2 s,
    a window of -1 to 2 s becomes -3 to 4 s and one of -4 to 132 s
    becomes -38 to 166 s. The window widened holds the onset (0) too.

    Args:
        window: ``(start, end)`` in seconds.
        margin: ``(share, seconds)``: the share of the length of the
            window, and the least margin in seconds.
    """
    start, end = _pair(window, "The window")
    share, least = _pair(margin, "The margin")
    if not end > start:
        raise ValueError(f"The window must end after it starts, not {window!r}.")
    if share < 0 or least < 0:
        raise ValueError(f"A margin is not negative, not {margin!r}.")
    pad = max(share * (end - start), least)
    return (min(start - pad, 0.0), max(end + pad, 0.0))


# ----------------------------------------------------------------------
# Values and code


def _literal(value) -> str:
    """Python code for a value of a recipe, that gives the value back."""
    if value is None or isinstance(value, (bool, str)):
        return repr(value)
    if isinstance(value, numbers.Integral):
        return repr(int(value))
    if isinstance(value, numbers.Real):
        value = float(value)
        if math.isnan(value):
            return 'float("nan")'
        if math.isinf(value):
            return 'float("inf")' if value > 0 else '-float("inf")'
        return repr(value)
    if isinstance(value, tuple):
        items = [_literal(v) for v in value]
        return "(" + ", ".join(items) + ("," if len(items) == 1 else "") + ")"
    if isinstance(value, list):
        return "[" + ", ".join(_literal(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{_literal(k)}: {_literal(v)}" for k, v in value.items()) + "}"
    if isinstance(value, (Group, Shrink)):
        arguments = ", ".join(f"{f.name}={_literal(getattr(value, f.name))}" for f in fields(value))
        return f"{type(value).__name__}({arguments})"
    if isinstance(value, Column):
        return f"Column({_literal(value.name)}, {_literal(value.by)}, {_literal(value.values)})"
    raise TypeError(f"A recipe cannot hold {value!r}.")


def _call(target: str, function: str, positional, keywords: dict) -> list:
    """The lines of ``target = function(*positional, **keywords)``."""
    arguments = [*positional, *(f"{k}={v}" for k, v in keywords.items())]
    return [f"{target} = {function}(", *(f"    {a}," for a in arguments), ")"]


def _number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a number, not {value!r}.")
    return float(value)


def _pair(value, name: str) -> tuple:
    """``(start, end)`` in seconds, as floats."""
    try:
        start, end = value
    except (TypeError, ValueError):
        raise TypeError(f"{name} must be (start, end) in seconds, not {value!r}.") from None
    return (_number(start, name), _number(end, name))


def _window(value, name: str):
    """One window, or one per event type in a dict."""
    if isinstance(value, dict):
        return {str(k): _pair(v, f"{name}[{k!r}]") for k, v in value.items()}
    return _pair(value, name)


def _names(value, name: str) -> tuple:
    """One name or several, as a tuple of strings."""
    if isinstance(value, str):
        return (value,)
    names = tuple(value)
    if not all(isinstance(n, str) for n in names):
        raise TypeError(f"{name} must be names of event types, not {value!r}.")
    return names


def _level_pairs(value) -> tuple:
    """Recordings left out, as sorted (name, value) pairs."""
    if isinstance(value, dict):
        value = [
            (name, v) for name, given in value.items()
            for v in ((given,) if isinstance(given, str) else given)
        ]
    pairs = []
    for pair in value:
        if not (isinstance(pair, (tuple, list)) and len(pair) == 2):
            raise TypeError(f"exclude_levels must be (name, value) pairs, not {value!r}.")
        name, v = pair
        if name not in RecordingId.LEVELS:
            raise TypeError(
                f"{name!r} is not a name of a recording; they are {', '.join(RecordingId.LEVELS)}."
            )
        if not isinstance(v, str):
            raise TypeError(f"The value of {name} left out must be a string, not {v!r}.")
        pairs.append((name, v))
    return tuple(sorted(set(pairs)))


def _recording(value, what: str) -> tuple:
    """A recording as the five strings of its names."""
    from dataclasses import astuple

    key = astuple(value) if isinstance(value, RecordingId) else value
    if (
        not isinstance(key, (tuple, list)) or len(key) != len(RecordingId.LEVELS)
        or not all(isinstance(v, str) for v in key)
    ):
        raise TypeError(
            f"{what} names a recording by the five strings of its names "
            f"({', '.join(RecordingId.LEVELS)}), not {value!r}."
        )
    return tuple(key)


def _stretches(value) -> tuple:
    """Stretches left out as ``(recording or None, start, end, reason)``,
    sorted."""
    out = []
    for stretch in value:
        if not isinstance(stretch, (tuple, list)) or len(stretch) not in (3, 4):
            raise TypeError(
                "A stretch left out is (recording, start, end) or (recording, start, "
                f"end, reason), not {stretch!r}."
            )
        recording, start, end = stretch[:3]
        reason = str(stretch[3]) if len(stretch) == 4 else ""
        recording = None if recording is None else _recording(recording, "A stretch")
        start, end = _number(start, "The start of a stretch"), _number(end, "The end of a stretch")
        if not end > start:
            raise ValueError(f"A stretch must end after it starts, not {stretch!r}.")
        out.append((recording, start, end, reason))
    return tuple(sorted(out, key=lambda s: (s[0] is not None, s[0] or (), s[1], s[2], s[3])))


def _set(obj, **values):
    for key, value in values.items():
        object.__setattr__(obj, key, value)


# ----------------------------------------------------------------------
# The events


@dataclass(frozen=True)
class Relabel:
    """Rename event types by the value of one recording level.

    For example ``Relabel("label", {"RDMS": {"rlp": "ipsilp", "llp":
    "contralp"}, "LDMS": {"rlp": "contralp", "llp": "ipsilp"}})`` names
    the lever presses by the side of the recording site. An event of a
    recording whose value has no entry, or of a type that the entry does
    not name, keeps its type.

    Attributes:
        level: The recording level, such as ``"label"``.
        names: For each value of the level, the new name of each event
            type that is renamed.
    """

    level: str
    names: dict

    def __post_init__(self):
        if self.level not in RecordingId.LEVELS:
            raise ValueError(f"level must be one of {RecordingId.LEVELS}, not {self.level!r}.")
        _set(self, names={str(k): {str(a): str(b) for a, b in v.items()} for k, v in self.names.items()})

    def apply(self, events: pd.DataFrame) -> pd.DataFrame:
        events = events.reset_index("event_id")
        events["event_id"] = [
            self.names.get(value, {}).get(event, event)
            for value, event in zip(events.index.get_level_values(self.level), events["event_id"])
        ]
        return events.set_index("event_id", append=True).sort_index()

    def code(self, n: int) -> list:
        names = f"names_{n}"
        return [
            f"# event types renamed by the value of {self.level!r}",
            f"{names} = {_literal(self.names)}",
            'events = events.reset_index("event_id")',
            'events["event_id"] = [',
            f"    {names}.get(value, {{}}).get(event, event)",
            "    for value, event in zip(",
            f'        events.index.get_level_values({self.level!r}), events["event_id"]',
            "    )",
            "]",
            'events = events.set_index("event_id", append=True).sort_index()',
        ]


@dataclass(frozen=True)
class FindEvents:
    """``behapy.events.find_events``, the events it finds added as a new type.

    The attributes are the arguments of ``find_events``, but
    ``tolerance``, which is in seconds here (as a window is) and a
    Timedelta there. A step adds what it finds to the events, so it
    needs ``concatenate_as`` or ``bins``. What ``find_events`` takes
    today is checked here: ``add_inverse_as`` needs one reference type,
    and ``bins`` (a number of bins, or their edges in seconds) needs a
    label for each bin.
    """

    reference: tuple
    source: tuple
    reject: tuple = ()
    direction: str = "forward"
    allow_exact_matches: bool = True
    tolerance: float | None = None
    concatenate_as: str | None = None
    add_inverse_as: str | None = None
    bins: int | tuple | None = None
    labels: tuple | None = None

    def __post_init__(self):
        if self.concatenate_as is None and self.bins is None:
            raise ValueError(
                "A step of an events recipe adds the events it finds to the "
                "events: give concatenate_as or bins."
            )
        if self.direction not in ("forward", "backward"):
            raise ValueError(f"direction must be 'forward' or 'backward', not {self.direction!r}.")
        reference = _names(self.reference, "reference")
        if self.add_inverse_as is not None and len(reference) != 1:
            raise ValueError("add_inverse_as needs one reference event type.")
        bins, labels = self.bins, self.labels
        if bins is not None:
            if isinstance(bins, numbers.Integral) and not isinstance(bins, bool) and bins > 0:
                bins, n_bins = int(bins), int(bins)
            elif isinstance(bins, (str, numbers.Number)):
                raise ValueError("bins must be a number of bins, or their edges in seconds.")
            else:
                bins = tuple(_number(b, "bins") for b in bins)
                n_bins = len(bins) - 1
            if labels is None or len(labels) != n_bins:
                raise ValueError("bins needs labels: one name for each bin.")
            labels = tuple(str(x) for x in labels)
        _set(
            self,
            reference=reference,
            source=_names(self.source, "source"),
            reject=_names(self.reject, "reject"),
            allow_exact_matches=bool(self.allow_exact_matches),
            tolerance=None if self.tolerance is None else _number(self.tolerance, "tolerance"),
            bins=bins,
            labels=labels,
        )

    def _keywords(self) -> dict:
        """The arguments of find_events but the events, those that are not
        their defaults; ``tolerance`` in seconds. One reference or source
        type is given as its name and several as a list, and the other
        names as lists, as ``find_events`` takes them."""
        keywords = {"reference": self.reference, "source": self.source}
        for f in fields(self)[2:]:
            value = getattr(self, f.name)
            if value != f.default:
                keywords[f.name] = value
        for name in ("reference", "source"):
            if len(keywords[name]) == 1:
                keywords[name] = keywords[name][0]
        return {k: list(v) if isinstance(v, tuple) else v for k, v in keywords.items()}

    def apply(self, events: pd.DataFrame) -> pd.DataFrame:
        keywords = self._keywords()
        if "tolerance" in keywords:
            keywords["tolerance"] = pd.to_timedelta(keywords["tolerance"], unit="s")
        return find_events(events, **keywords)

    def code(self, n: int) -> list:
        keywords = {k: _literal(v) for k, v in self._keywords().items()}
        if "tolerance" in keywords:
            keywords["tolerance"] = f'pd.to_timedelta({keywords["tolerance"]}, unit="s")'
        return _call("events", "find_events", ["events"], keywords)


@dataclass(frozen=True)
class CombineTypes:
    """``behapy.events.combine_events``: a new event type made of the
    events of several, such as ``CombineTypes(["pel", "suc"], "rew")``.

    Attributes:
        types: The event types whose events are combined.
        name: The type of the new events.
        keep: Whether the events of ``types`` stay; False replaces them
            by the new events.
    """

    types: tuple
    name: str
    keep: bool = True

    def __post_init__(self):
        types = _names(self.types, "types")
        if not types:
            raise ValueError("types must name at least one event type.")
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"name must be the name of an event type, not {self.name!r}.")
        if self.keep and self.name in types:
            raise ValueError(
                f"{self.name!r} is one of the types combined, so its events would be "
                "repeated: give another name, or do not keep the types."
            )
        _set(self, types=types, keep=bool(self.keep))

    def _keywords(self) -> dict:
        keywords = {"types": list(self.types), "name": self.name}
        if not self.keep:
            keywords["keep"] = False
        return keywords

    def apply(self, events: pd.DataFrame) -> pd.DataFrame:
        return combine_events(events, **self._keywords())

    def code(self, n: int) -> list:
        keywords = {k: _literal(v) for k, v in self._keywords().items()}
        return _call("events", "combine_events", ["events"], keywords)


@dataclass(frozen=True)
class SelectTypes:
    """Keep the events of some types only.

    Attributes:
        types: The event types that are kept.
    """

    types: tuple

    def __post_init__(self):
        _set(self, types=_names(self.types, "types"))

    def apply(self, events: pd.DataFrame) -> pd.DataFrame:
        return events.loc[events.index.get_level_values("event_id").isin(self.types)]

    def code(self, n: int) -> list:
        return [
            "events = events.loc[",
            f'    events.index.get_level_values("event_id").isin({_literal(self.types)})',
            "]",
        ]


@dataclass(frozen=True)
class KeepEvents:
    """``behapy.events.keep_events``: the events of some types that meet a
    condition, named, such as ``KeepEvents("CS", "1 <= trial <= 4",
    name="CS_early", others="CS_late")``.

    Attributes:
        types: The event types whose events are tested.
        where: The condition, as ``keep_events`` reads it.
        name: The new type of the events that meet it; None keeps their
            type.
        others: The new type of the others; None leaves them out.
        keep: Whether the events of ``types`` stay as they are too.
    """

    types: tuple
    where: str
    name: str | None = None
    others: str | None = None
    keep: bool = False

    def __post_init__(self):
        types = _names(self.types, "types")
        if not types:
            raise ValueError("types must name at least one event type.")
        if not isinstance(self.where, str):
            raise TypeError(f"where must be a condition as text, not {self.where!r}.")
        check_condition(self.where)
        for attribute in ("name", "others"):
            value = getattr(self, attribute)
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(
                    f"{attribute} must be the name of an event type or None, not {value!r}."
                )
        if self.keep and self.name is None:
            raise ValueError("With keep, the events found are added as a new type: give name.")
        if self.keep and (self.name in types or self.others in types):
            raise ValueError(
                "With keep, the new types must not be one of the types tested, or their "
                "events would be repeated."
            )
        _set(self, types=types, where=self.where.strip(), keep=bool(self.keep))

    def _keywords(self) -> dict:
        keywords = {}
        if self.name is not None:
            keywords["name"] = self.name
        if self.others is not None:
            keywords["others"] = self.others
        if self.keep:
            keywords["keep"] = True
        return keywords

    def _types(self):
        return self.types[0] if len(self.types) == 1 else list(self.types)

    def apply(self, events: pd.DataFrame) -> pd.DataFrame:
        return keep_events(events, self._types(), self.where, **self._keywords())

    def code(self, n: int) -> list:
        keywords = {k: _literal(v) for k, v in self._keywords().items()}
        return _call(
            "events", "keep_events",
            ["events", _literal(self._types()), _literal(self.where)], keywords,
        )


@dataclass(frozen=True)
class EventEnds:
    """``behapy.events.event_ends``: an event at the end of each event of
    some types, such as ``EventEnds("CS", "CS_off")``.

    Attributes:
        types: The event types whose ends are found.
        name: The type of the new events.
        keep: Whether the events of ``types`` stay.
    """

    types: tuple
    name: str
    keep: bool = True

    def __post_init__(self):
        types = _names(self.types, "types")
        if not types:
            raise ValueError("types must name at least one event type.")
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"name must be the name of an event type, not {self.name!r}.")
        if self.keep and self.name in types:
            raise ValueError(
                f"{self.name!r} is one of the types, so the events and their ends would "
                "share a type: give another name."
            )
        _set(self, types=types, keep=bool(self.keep))

    def _arguments(self) -> tuple:
        types = self.types[0] if len(self.types) == 1 else list(self.types)
        return types, ({} if self.keep else {"keep": False})

    def apply(self, events: pd.DataFrame) -> pd.DataFrame:
        types, keywords = self._arguments()
        return event_ends(events, types, self.name, **keywords)

    def code(self, n: int) -> list:
        types, keywords = self._arguments()
        return _call(
            "events", "event_ends", ["events", _literal(types), _literal(self.name)],
            {k: _literal(v) for k, v in keywords.items()},
        )


@dataclass(frozen=True)
class LeaveOutEvents:
    """``behapy.events.leave_out_events``: events picked by hand, left out.

    Attributes:
        picks: Each ``(recording, event_id, onsets, reason)``: the
            recording as the five strings of its names, the type, the
            onsets in seconds (sorted) and why, as text. A pick that no
            longer matches an event makes the step fail and say so.
    """

    picks: tuple = ()

    def __post_init__(self):
        picks = []
        for pick in self.picks:
            if not isinstance(pick, (tuple, list)) or len(pick) not in (3, 4):
                raise TypeError(
                    f"A pick is (recording, event_id, onsets, reason), not {pick!r}."
                )
            recording, event_id, onsets = pick[:3]
            if not isinstance(event_id, str) or not event_id:
                raise TypeError(f"The type of a pick must be a name, not {event_id!r}.")
            onsets = (onsets,) if isinstance(onsets, numbers.Real) else tuple(onsets)
            onsets = tuple(sorted(_number(t, "An onset of a pick") for t in onsets))
            if not onsets:
                raise ValueError(f"A pick holds at least one onset: {pick!r}.")
            reason = str(pick[3]) if len(pick) == 4 else ""
            picks.append((_recording(recording, "A pick"), event_id, onsets, reason))
        _set(self, picks=tuple(picks))

    @property
    def n_events(self) -> int:
        """The onsets picked."""
        return sum(len(p[2]) for p in self.picks)

    def apply(self, events: pd.DataFrame) -> pd.DataFrame:
        return leave_out_events(events, self.picks)

    def code(self, n: int) -> list:
        lines = ["# events picked by hand: (recording, type, onsets in s, reason)", f"picks_{n} = ["]
        lines += [f"    {_literal(pick)}," for pick in self.picks]
        lines += ["]", f"events = leave_out_events(events, picks_{n})"]
        return lines


STEPS = (Relabel, FindEvents, CombineTypes, KeepEvents, EventEnds, LeaveOutEvents, SelectTypes)
# the function of behapy.events that each step calls, for the imports of a script
_STEP_FUNCTIONS = {
    FindEvents: "find_events", CombineTypes: "combine_events", KeepEvents: "keep_events",
    EventEnds: "event_ends", LeaveOutEvents: "leave_out_events",
}


def _check_whole(derivative: Derivative) -> None:
    """A script reads the whole derivative; refuse one made with filters."""
    stored = set(derivative.dataset.preprocessed(derivative.name))
    held = {RecordingId(*key[:-1]) for key in derivative.recordings.index}
    if held != stored:
        raise ValueError(
            f"The derivative {derivative.name!r} holds {len(stored)} recordings and "
            f"this Derivative {len(held)}: a script reads the whole derivative, so "
            "give the Derivative of Dataset.derivative(name) without filters."
        )


class _Script:
    """What a recipe adds to the parts of a script."""

    title = ""

    def _imports(self) -> dict:
        return {}

    def _lines(self) -> list:
        return []

    def _writes(self) -> list:
        """(name, expression) of each table that the script writes."""
        return []

    def _more_writes(self) -> list:
        """Lines that write the tables whose number the result decides."""
        return []

    def to_script(self, derivative: Derivative, output=None, *, analysis=None) -> str:
        """A Python script that makes the calls of ``run`` on the derivative.

        It imports only behapy, numpy and pandas, and reads the derivative
        through ``Dataset(root).derivative(name)``.

        Args:
            derivative: The derivative, which must hold all its
                recordings (a Derivative made without filters).
            output: A folder into which the script writes each table of
                ``tables`` as ``<name>.parquet``, or None for a script
                that writes nothing.
            analysis: The name of an analysis, for the script that
                ``save_analysis`` keeps as
                ``derivatives/<analysis>/script.py``:
                it finds the project from its own path, two folders up,
                and writes the tables beside itself, so that it still
                runs when the project is moved. Not with ``output``.

        Raises:
            ValueError: If the Derivative was made with filters, or both
                ``output`` and ``analysis`` are given.
        """
        _check_whole(derivative)
        if output is not None and analysis is not None:
            raise ValueError("Give output or analysis, not both.")
        imports = {"behapy.dataset": {"Dataset"}}
        for module, names in self._imports().items():
            imports.setdefault(module, set()).update(names)
        lines = [
            f'"""{self.title}.',
            "",
            f"Written by the behapy workbench (behapy {__version__}).",
            '"""',
        ]
        lines += ["from pathlib import Path", "", "import numpy as np", "import pandas as pd", ""]
        for module in sorted(imports):
            lines.append(f"from {module} import {', '.join(sorted(imports[module]))}")
        root = f"Path({_literal(str(derivative.dataset.root))})"
        folder = None if output is None else f"Path({_literal(str(output))})"
        if analysis is not None:
            # the script is derivatives/<analysis>/script.py
            root = "Path(__file__).resolve().parents[2]"
            folder = "Path(__file__).resolve().parent"
        lines += ["", f"ROOT = {root}", f"DERIVATIVE = {_literal(derivative.name)}"]
        if folder is not None:
            lines.append(f"OUTPUT = {folder}")
        lines += ["", "pre = Dataset(ROOT).derivative(DERIVATIVE)", ""]
        lines += self._lines()
        if folder is not None:
            lines += ["", "OUTPUT.mkdir(parents=True, exist_ok=True)"]
            for name, expression in self._writes():
                lines.append(f'{expression}.to_parquet(OUTPUT / "{name}.parquet")')
            lines += self._more_writes()
        return "\n".join(lines) + "\n"

    def save_analysis(self, derivative: Derivative, result, name: str, *,
                      overwrite: bool = False):
        """Save a result of ``run`` as an analysis of the project.

        ``Dataset.save_analysis`` writes ``derivatives/<name>/``: the
        tables of the result, this recipe (``recipe_to_dict``) and its
        script (``to_script`` with ``analysis=name``), which makes the
        tables again.

        Args:
            derivative: The derivative that ``run`` was given, which must
                hold all its recordings.
            result: What ``run`` returned.
            name: The name of the analysis.
            overwrite: Whether to replace an analysis of that name.

        Returns:
            The folder of the analysis, a ``pathlib.Path``.

        Raises:
            ValueError, FileExistsError, FileNotFoundError: As
            ``Dataset.save_analysis``; ValueError also if the Derivative
            was made with filters.
        """
        script = self.to_script(derivative, analysis=name)
        return derivative.dataset.save_analysis(
            name,
            self.tables(result),
            source=derivative.name,
            recipe=recipe_to_dict(self),
            script=script,
            overwrite=overwrite,
        )


@dataclass(frozen=True)
class EventsRecipe(_Script):
    """The events of a derivative, changed by steps in order.

    Attributes:
        steps: The steps: ``Relabel``, ``FindEvents``, ``CombineTypes``,
            ``KeepEvents``, ``EventEnds``, ``LeaveOutEvents`` and
            ``SelectTypes``.
        exclude_types: Event types of the events files whose events are
            left out before the steps, sorted. A name that the events do
            not hold leaves out nothing.
        exclude_levels: The recordings left out, by the values of their
            names: ``(name, value)`` pairs, sorted, such as
            ``(("subject", "s3"),)``; a dict of a name to one value or
            several is taken too. A recording that has one of them is
            left out: its events here, and its data in the ``ErtRecipe``
            or ``TemplateRecipe`` that has these events
            (``Derivative.without``).
        exclude_recordings: Recordings left out one by one, each as the
            five strings of its names (or a ``RecordingId``), sorted: as
            with ``exclude_levels``, its events and its data.
        exclude_stretches: Stretches of time left out, each
            ``(recording, start, end, reason)``: the recording as the
            five strings of its names, or None for every recording, and
            start and end in seconds. Their events are left out before
            the steps, and their data in the runs
            (``behapy.events.leave_out_stretches``).
        time_range: ``(start, end)`` in seconds of each recording that is
            analysed, either end None; what lies outside is left out as
            a stretch is. None analyses the whole of each recording.
    """

    steps: tuple = ()
    exclude_types: tuple = ()
    exclude_levels: tuple = ()
    exclude_recordings: tuple = ()
    exclude_stretches: tuple = ()
    time_range: tuple | None = None

    def __post_init__(self):
        steps = tuple(self.steps)
        for step in steps:
            if not isinstance(step, STEPS):
                raise TypeError(f"A step of an events recipe is one of {[s.__name__ for s in STEPS]}, not {step!r}.")
        excluded = tuple(sorted(set(_names(self.exclude_types, "exclude_types"))))
        recordings = tuple(sorted({_recording(r, "exclude_recordings") for r in self.exclude_recordings}))
        time_range = self.time_range
        if time_range is not None:
            try:
                start, end = time_range
            except (TypeError, ValueError):
                raise TypeError(
                    f"time_range must be (start, end) in seconds, not {time_range!r}."
                ) from None
            start = None if start is None else _number(start, "The start of time_range")
            end = None if end is None else _number(end, "The end of time_range")
            if start is not None and end is not None and not end > start:
                raise ValueError(f"time_range must end after it starts, not {time_range!r}.")
            time_range = None if start is None and end is None else (start, end)
        _set(self, steps=steps, exclude_types=excluded,
             exclude_levels=_level_pairs(self.exclude_levels),
             exclude_recordings=recordings,
             exclude_stretches=_stretches(self.exclude_stretches),
             time_range=time_range)

    def levels(self) -> dict:
        """``exclude_levels`` as the arguments of ``Derivative.without``."""
        out = {}
        for name, value in self.exclude_levels:
            out.setdefault(name, []).append(value)
        return out

    def kept(self, derivative: Derivative) -> Derivative:
        """The derivative without the recordings left out."""
        if not (self.exclude_levels or self.exclude_recordings):
            return derivative
        return derivative.without(*self.exclude_recordings, **self.levels())

    def cuts_time(self) -> bool:
        """Whether stretches of time are left out."""
        return bool(self.exclude_stretches) or self.time_range is not None

    def cut(self, frame):
        """Events or data without the stretches of time left out
        (``leave_out_stretches``)."""
        if not self.cuts_time():
            return frame
        return leave_out_stretches(frame, self.exclude_stretches, keep=self.time_range)

    def _cut_code(self, target: str) -> list:
        """The line that leaves the stretches out of ``target``."""
        if not self.cuts_time():
            return []
        keep = "" if self.time_range is None else f", keep={_literal(self.time_range)}"
        return [f"{target} = leave_out_stretches({target}, STRETCHES{keep})"]

    @property
    def title(self) -> str:
        return "The events of the events recipe"

    def apply(self, events: pd.DataFrame) -> pd.DataFrame:
        """The events without the recordings and the types left out, after
        each step in turn."""
        for name, value in self.exclude_levels:
            events = events.loc[events.index.get_level_values(name) != value]
        if self.exclude_recordings and len(events):
            names = pd.MultiIndex.from_arrays(
                [events.index.get_level_values(n) for n in RecordingId.LEVELS]
            )
            events = events.loc[~np.asarray(names.isin(list(self.exclude_recordings)))]
        if self.exclude_types:
            events = events.loc[~events.index.get_level_values("event_id").isin(self.exclude_types)]
        events = self.cut(events)
        for step in self.steps:
            events = step.apply(events)
        return events

    def run(self, derivative: Derivative) -> pd.DataFrame:
        """The events of the derivative after each step in turn."""
        return self.apply(derivative.events)

    def tables(self, events: pd.DataFrame) -> dict:
        return {"events": events}

    def _imports(self) -> dict:
        names = {_STEP_FUNCTIONS[type(step)] for step in self.steps if type(step) in _STEP_FUNCTIONS}
        if self.cuts_time():
            names.add("leave_out_stretches")
        return {"behapy.events": names} if names else {}

    def _lines(self) -> list:
        lines = []
        if self.exclude_levels or self.exclude_recordings:
            arguments = ", ".join([
                *(_literal(r) for r in self.exclude_recordings),
                *(f"{name}={_literal(tuple(values))}" for name, values in self.levels().items()),
            ])
            lines += ["# the recordings left out, with their events", f"pre = pre.without({arguments})"]
        lines += ["events = pre.events"]
        if self.exclude_types:
            lines += [
                "# the event types left out",
                "events = events.loc[",
                f'    ~events.index.get_level_values("event_id").isin({_literal(self.exclude_types)})',
                "]",
            ]
        if self.cuts_time():
            lines += [
                "# the stretches of time left out, of the events and of the data:",
                "# (recording or None for every one, start s, end s, reason)",
                "STRETCHES = [",
                *(f"    {_literal(stretch)}," for stretch in self.exclude_stretches),
                "]",
                *self._cut_code("events"),
            ]
        for n, step in enumerate(self.steps, start=1):
            lines += step.code(n)
        return lines

    def _writes(self) -> list:
        return [("events", "events")]


def _data_lines(signal: str, quantity: str, mixed_methods: str, events: EventsRecipe) -> list:
    return [
        f"SIGNAL = {_literal(signal)}",
        f"data = pre.{quantity}(SIGNAL, mixed_methods={_literal(mixed_methods)})",
        *events._cut_code("data"),
        "fs = pre.fs(SIGNAL)",
    ]


def _check_data(quantity: str, mixed_methods: str) -> None:
    if quantity not in QUANTITIES:
        raise ValueError(f"quantity must be one of {QUANTITIES}, not {quantity!r}.")
    if mixed_methods not in ("raise", "allow"):
        raise ValueError(f"mixed_methods must be 'raise' or 'allow', not {mixed_methods!r}.")


def _data(derivative: Derivative, signal: str, quantity: str, mixed_methods: str) -> pd.Series:
    return getattr(derivative, quantity)(signal, mixed_methods=mixed_methods)


@dataclass(frozen=True)
class ErtRecipe(_Script):
    """Event-related transients of one signal: ``behapy.events.extract_erts``.

    Attributes:
        signal: The signal.
        window: ``(start, end)`` of a trace in seconds, or one such pair
            per event type in a dict.
        method: None, ``"baseline"`` or ``"z"``, as in ``extract_erts``.
        baseline_window: As in ``extract_erts``: one pair, or one per
            event type in a dict, with either form of ``window``; needed
            with ``method``.
        event_types: The event types whose events the traces are cut
            around, or None for every type. The events of the other
            types are left out before the cut, so a type left out on
            purpose gets no warning, and one pair ``window`` serves the
            types named. With a dict ``window`` every type named needs a
            window, and with ``method`` and a dict ``baseline_window`` a
            baseline; the windows and the baselines of the types not
            named are dropped.
        quantity: ``"dff"`` or ``"z"``: ``Derivative.dff`` or
            ``Derivative.z``.
        mixed_methods: As in ``Derivative.dff``.
        events: The events recipe.
    """

    signal: str
    window: object
    method: str | None = None
    baseline_window: object = None
    event_types: tuple | None = None
    quantity: str = "dff"
    mixed_methods: str = "raise"
    events: EventsRecipe = field(default_factory=EventsRecipe)

    def __post_init__(self):
        _check_data(self.quantity, self.mixed_methods)
        if self.method not in (None, "baseline", "z"):
            raise ValueError(f"method must be None, 'baseline' or 'z', not {self.method!r}.")
        window = _window(self.window, "window")
        baseline = (
            None if self.baseline_window is None
            else _window(self.baseline_window, "baseline_window")
        )
        types = self.event_types
        if types is not None:
            types = tuple(dict.fromkeys(_names(types, "event_types")))
            if isinstance(window, dict):
                missing = [name for name in types if name not in window]
                if missing:
                    raise ValueError(f"event_types names types without a window: {missing}.")
                window = {name: w for name, w in window.items() if name in types}
            if isinstance(baseline, dict):
                missing = [name for name in types if name not in baseline]
                if missing and self.method is not None:
                    raise ValueError(f"event_types names types without a baseline: {missing}.")
                baseline = {name: b for name, b in baseline.items() if name in types}
        _set(self, window=window, baseline_window=baseline, event_types=types)

    @property
    def title(self) -> str:
        return f"Event-related transients of the {self.quantity} of {self.signal!r}"

    def cut_events(self, events: pd.DataFrame) -> pd.DataFrame:
        """The events of the types that the traces are cut around: those
        of ``event_types``, or all of them."""
        if self.event_types is None:
            return events
        return events.loc[events.index.get_level_values("event_id").isin(self.event_types)]

    def _keywords(self) -> dict:
        return {
            "window": self.window,
            "method": self.method,
            "baseline_window": self.baseline_window,
        }

    def run(self, derivative: Derivative, *, progress=None) -> pd.DataFrame:
        """The traces, as ``extract_erts`` returns them.

        Args:
            derivative: The derivative.
            progress: As in ``extract_erts``.
        """
        # without the recordings that the events recipe leaves out
        derivative = self.events.kept(derivative)
        data = self.events.cut(_data(derivative, self.signal, self.quantity, self.mixed_methods))
        events = self.cut_events(self.events.run(derivative))
        return extract_erts(
            data, events, **self._keywords(), progress=progress, fs=derivative.fs(self.signal)
        )

    def tables(self, erts: pd.DataFrame) -> dict:
        return {"erts": erts}

    def _imports(self) -> dict:
        imports = {"behapy.events": {"extract_erts"}}
        for module, names in self.events._imports().items():
            imports.setdefault(module, set()).update(names)
        return imports

    def _lines(self) -> list:
        keywords = {k: _literal(v) for k, v in self._keywords().items()}
        types = []
        if self.event_types is not None:
            types = [
                "# the event types that the traces are cut around",
                "events = events.loc[",
                f'    events.index.get_level_values("event_id").isin({_literal(self.event_types)})',
                "]",
            ]
        return [
            *self.events._lines(),
            *types,
            "",
            *_data_lines(self.signal, self.quantity, self.mixed_methods, self.events),
            "",
            *_call("erts", "extract_erts", ["data", "events"], {**keywords, "fs": "fs"}),
        ]

    def _writes(self) -> list:
        return [("erts", "erts")]

    def wide(self, margin=MARGIN) -> "ErtRecipe":
        """The same recipe with each window widened by ``margin``
        (``widened``), to see the traces past their windows; ``crop``
        cuts what it gives back to the windows of this recipe."""
        window = self.window
        if isinstance(window, dict):
            window = {name: widened(w, margin) for name, w in window.items()}
        else:
            window = widened(window, margin)
        return replace(self, window=window)

    def crop(self, erts: pd.DataFrame) -> pd.DataFrame:
        """Traces cut wider than the windows of this recipe, by the run of
        a recipe that ``wide`` gave, cut to them: equal to what ``run``
        gives, to the last bit.

        A trace is cut as ``extract_erts`` cuts it: the samples from the
        start to the end of the window of its type, both included, from
        the sample matched to its event, which is at offset 0 of the
        wide traces.

        Raises:
            ValueError: If an event of the traces has no sample at offset
                0, which the traces of ``wide`` always have.
        """
        if len(erts) == 0:
            return erts
        index = erts.index
        offsets = index.get_level_values("offset").to_numpy()
        times = index.get_level_values("time")
        codes, _ = pd.factorize(index.droplevel(["time", "offset"]))
        at_zero = offsets == 0
        n_events = int(codes.max()) + 1
        if np.unique(codes[at_zero]).size != n_events:
            raise ValueError("Each event of the traces needs its sample at offset 0.")
        # the time of the sample matched to each event, as extract_erts
        # takes it, and the ends of the window of each row
        matched = np.empty(n_events, dtype="timedelta64[ns]")
        matched[codes[at_zero]] = times[at_zero].to_numpy()
        matched = pd.TimedeltaIndex(matched[codes])
        window = self.window
        if isinstance(window, dict):
            ids = index.get_level_values("event_id")
            start = np.empty(len(erts), dtype="timedelta64[ns]")
            end = np.empty(len(erts), dtype="timedelta64[ns]")
            for name in pd.unique(ids):
                if name not in window:
                    raise ValueError(f"The recipe has no window for the traces of {name!r}.")
                rows = np.asarray(ids == name)
                ends = pd.to_timedelta(np.array(window[name]), unit="s")
                start[rows], end[rows] = ends[0].to_timedelta64(), ends[1].to_timedelta64()
            start, end = pd.TimedeltaIndex(start), pd.TimedeltaIndex(end)
        else:
            start, end = pd.to_timedelta(np.array(window), unit="s")
        keep = np.asarray((times >= matched + start) & (times <= matched + end))
        return erts.loc[keep]


# ----------------------------------------------------------------------
# The bases of the templates


def _basis_keywords(function) -> dict:
    """The keywords of a basis function past the offsets and the number of
    functions, with their defaults."""
    parameters = list(inspect.signature(function).parameters.values())[2:]
    return {p.name: p.default for p in parameters if p.default is not inspect.Parameter.empty}


def basis_spec(value, what: str = "The basis"):
    """A basis of a template as a recipe holds it.

    None is one free value per offset. ``(name, n_basis)`` is the
    function of ``BASES`` of that name with ``n_basis`` functions, and
    ``(name, n_basis, keywords)`` passes it more keywords: for
    ``"break"``, ``breaks`` in seconds from the onset (put in samples at
    the rate of the signal), and ``first``, ``ratio``, ``degree`` and
    ``multiplicity`` as ``break_basis`` takes them (``first`` in
    samples); for ``"bspline"``, ``degree``. A keyword at its default is
    left out, and so are the keywords when none is left.

    Raises:
        ValueError: If the name is not one of ``BASES``, the number of
            functions is not a whole number above 0, or a keyword is not
            one that the function takes.
    """
    if value is None:
        return None
    if isinstance(value, str) or not isinstance(value, (tuple, list)) or len(value) not in (2, 3):
        raise ValueError(
            f"{what} must be None, (name, n_basis) or (name, n_basis, keywords), not {value!r}."
        )
    name, n_basis = value[0], value[1]
    if name not in BASES:
        raise ValueError(f"{what} must be one of {list(BASES)}, not {name!r}.")
    if isinstance(n_basis, bool) or not isinstance(n_basis, numbers.Real) or n_basis != int(n_basis) \
            or n_basis < 1:
        raise ValueError(f"{what} needs a whole number of functions above 0, not {n_basis!r}.")
    given = value[2] if len(value) == 3 else {}
    if not isinstance(given, dict):
        raise ValueError(f"{what} takes its keywords in a dict, not {given!r}.")
    defaults = _basis_keywords(BASES[name])
    keywords = {}
    for key, v in given.items():
        if key not in defaults:
            raise ValueError(
                f"{what}: {BASES[name].__name__} takes {list(defaults)}, not {key!r}."
            )
        if key in BASIS_SECONDS.get(name, ()):
            v = tuple(_number(b, f"{what}: {key}") for b in ((v,) if isinstance(v, numbers.Real) else v))
        elif isinstance(defaults[key], int):
            if isinstance(v, bool) or not isinstance(v, numbers.Real) or v != int(v):
                raise ValueError(f"{what}: {key} must be a whole number, not {v!r}.")
            v = int(v)
        else:
            v = _number(v, f"{what}: {key}")
        if v != defaults[key]:
            keywords[key] = v
    return (name, int(n_basis), keywords) if keywords else (name, int(n_basis))


def _offsets(window, fs: float) -> np.ndarray:
    """The sample offsets of a window in seconds, as the fits take them."""
    return np.arange(*np.round(np.array(window) * fs).astype(int))


def _basis_arguments(spec, fs: float) -> dict:
    """The keywords of a basis, those in seconds put in samples."""
    name = spec[0]
    keywords = dict(spec[2]) if len(spec) == 3 else {}
    for key in BASIS_SECONDS.get(name, ()):
        if key in keywords:
            keywords[key] = np.array(keywords[key]) * fs
    return keywords


def basis_matrix(spec, window, fs: float):
    """A basis of a recipe (see ``basis_spec``) at the sample offsets of a
    window, as ``TemplateRecipe`` gives it to the fit: an array with a
    row per offset and a column per function, or None for one free value
    per offset.

    Args:
        spec: The basis.
        window: ``(start, end)`` in seconds.
        fs: The sampling rate of the signal.
    """
    spec = basis_spec(spec)
    if spec is None:
        return None
    return BASES[spec[0]](_offsets(window, fs), spec[1], **_basis_arguments(spec, fs))


def basis_size(spec, window, fs: float) -> int:
    """The number of values of a template that a fit gives a type: the
    number of functions of its basis, or of the offsets of its window
    without one."""
    spec = basis_spec(spec)
    return len(_offsets(window, fs)) if spec is None else spec[1]


def basis_peaks(spec, window, fs: float):
    """Where each function of a basis is largest, in seconds from the
    onset: where the basis puts its resolution. None without a basis."""
    matrix = basis_matrix(spec, window, fs)
    if matrix is None:
        return None
    return _offsets(window, fs)[np.argmax(matrix, axis=0)] / fs


def fixed_durations(events: pd.DataFrame, fs: float) -> dict:
    """The duration of each event type whose events all last as long, to
    within half a sample, and more than half a sample: the duration in
    seconds by type, the median of those of its events, or None."""
    if "duration" not in events.columns or len(events) == 0:
        return {}
    durations = pd.Series(events["duration"].to_numpy(dtype=float),
                          index=events.index.get_level_values("event_id"))
    found = {}
    for name, of in durations.groupby(level=0):
        values = of.dropna().to_numpy()
        median = float(np.median(values)) if len(values) else 0.0
        same = len(values) == len(of) and np.all(np.abs(values - median) <= 0.5 / fs)
        found[str(name)] = median if same and median > 0.5 / fs else None
    return found


def default_basis(window, fs: float, duration=None):
    """The basis that the guidance of ``break_basis`` gives a window: one
    free value per offset for a window of up to ``FREE_OFFSETS`` samples,
    else ``break_basis`` with ``BASIS_FUNCTIONS`` functions, with a break
    at the onset and, for events of a fixed ``duration`` in seconds that
    end inside the window and 16 samples or more after their onset, one
    at their end."""
    offsets = _offsets(window, fs)
    if len(offsets) <= FREE_OFFSETS:
        return None
    breaks = (0.0,)
    if duration is not None and _END_BREAK <= duration * fs < offsets[-1]:
        breaks = (0.0, float(duration))
    return basis_spec(("break", BASIS_FUNCTIONS, {"breaks": breaks}))


def _basis_call(spec, offsets: str) -> str:
    """Python code for a basis at the offsets of the code ``offsets``."""
    name, n_basis = spec[0], spec[1]
    arguments = [offsets, _literal(n_basis)]
    for key, value in (spec[2] if len(spec) == 3 else {}).items():
        if key in BASIS_SECONDS.get(name, ()):
            arguments.append(f"{key}=np.array({_literal(value)}) * fs")
        else:
            arguments.append(f"{key}={_literal(value)}")
    return f"{BASES[name].__name__}({', '.join(arguments)})"


@dataclass(frozen=True)
class TemplateRecipe(_Script):
    """Templates and event scales of one signal: ``behapy.templates.two_level_fit``.

    Attributes:
        signal: The signal.
        window: ``(start, end)`` of the templates in seconds, or one
            such pair per event type in a dict, as in
            ``build_templates``: a type without a window is left out
            unless ``event_types`` names it, which is an error.
        pooling: ``"all"``, ``"recording"``, a ``Group`` or a ``Shrink``,
            as in ``build_templates``.
        intercept: As in ``build_templates``.
        basis: None for one free value per offset; ``(name, n_basis)``
            or ``(name, n_basis, keywords)``, a basis of ``BASES``
            (``"bspline"``, ``"raised_cosine"`` or ``"break"``) as
            ``basis_spec`` takes it, for every event type; or a dict of
            such a basis, or None, by event type, a type that it does
            not name having None. Each basis is evaluated at the sample
            offsets of the window of its type,
            ``np.arange(*np.round(np.array(window) * fs).astype(int))``.
            A type whose window has a few tens of samples needs no
            basis, and a long event is best fitted on ``"break"``, with
            breaks at its onset and, if it lasts a fixed time, its end
            (``default_basis``). A dict without a basis for any type is
            None.
        min_events: As in ``build_templates``.
        event_types: As in ``build_templates``; None for all.
        per_event: As in ``two_level_fit``: whether the scale of every
            event is fitted.
        non_negative: As in ``two_level_fit``: whether the scales are
            held at zero or above.
        quantity: ``"dff"`` or ``"z"``: ``Derivative.dff`` or
            ``Derivative.z``.
        mixed_methods: As in ``Derivative.dff``.
        events: The events recipe.
        columns: Columns of the recordings (``behapy.columns.Column``),
            added to the data and the events as recording levels before
            the fit (``add_columns``), so that ``pooling`` can name them,
            such as ``Shrink("subject", groups="region")``; the tables of
            the fit then have them as levels too. A recording without a
            value of a column is an error that names it.
    """

    signal: str
    window: object
    pooling: object = "recording"
    intercept: bool = True
    basis: tuple | None = None
    min_events: int = 10
    event_types: tuple | None = None
    per_event: bool = True
    non_negative: bool = True
    quantity: str = "dff"
    mixed_methods: str = "raise"
    events: EventsRecipe = field(default_factory=EventsRecipe)
    columns: tuple = ()

    def __post_init__(self):
        _check_data(self.quantity, self.mixed_methods)
        columns = (self.columns,) if isinstance(self.columns, Column) else tuple(self.columns)
        for column in columns:
            if not isinstance(column, Column):
                raise TypeError(f"columns must be Column of behapy.columns, not {column!r}.")
        names = [column.name for column in columns]
        if len(set(names)) < len(names):
            raise ValueError(f"Two columns have the same name: {names}.")
        _set(self, columns=columns)
        if not (isinstance(self.pooling, (Group, Shrink)) or self.pooling in ("all", "recording")):
            raise ValueError(
                f"pooling must be 'all', 'recording', a Group or a Shrink, not {self.pooling!r}."
            )
        window = _window(self.window, "window")
        basis = self.basis
        if isinstance(basis, dict):
            basis = {
                str(k): spec for k, v in basis.items()
                if (spec := basis_spec(v, f"The basis of {k!r}")) is not None
            }
            if isinstance(window, dict):
                missing = sorted(set(basis) - set(window))
                if missing:
                    raise ValueError(f"The basis names types without a window: {missing}.")
            basis = basis or None
        else:
            basis = basis_spec(basis)
        _set(
            self,
            window=window,
            basis=basis,
            intercept=bool(self.intercept),
            per_event=bool(self.per_event),
            non_negative=bool(self.non_negative),
            min_events=int(self.min_events),
            event_types=None if self.event_types is None else _names(self.event_types, "event_types"),
        )

    @property
    def title(self) -> str:
        return f"Templates and event scales of the {self.quantity} of {self.signal!r}"

    def window_of(self, event_type: str) -> tuple | None:
        """The window of an event type: that of every type, or its own in
        a dict of windows, where a type without one has None."""
        if isinstance(self.window, dict):
            return self.window.get(event_type)
        return self.window

    def basis_of(self, event_type: str):
        """The basis of an event type, as ``basis_spec`` gives it, or None
        for one free value per offset."""
        if isinstance(self.basis, dict):
            return self.basis.get(event_type)
        return self.basis

    def basis_array(self, fs: float):
        """The basis at the sample offsets of the window, or None; with a
        window per event type, or a basis per type, a dict of the basis
        of each type (``basis_matrix``)."""
        if self.basis is None:
            return None
        if isinstance(self.basis, dict):
            return {
                event: basis_matrix(spec, self.window_of(event), fs)
                for event, spec in self.basis.items()
            }
        if isinstance(self.window, dict):
            return {event: basis_matrix(self.basis, window, fs) for event, window in self.window.items()}
        return basis_matrix(self.basis, self.window, fs)

    def run(self, derivative: Derivative, *, progress=None) -> TwoLevelFit:
        """The fit, as ``two_level_fit`` returns it.

        Args:
            derivative: The derivative.
            progress: As in ``two_level_fit``.
        """
        # without the recordings that the events recipe leaves out
        derivative = self.events.kept(derivative)
        data = self.events.cut(_data(derivative, self.signal, self.quantity, self.mixed_methods))
        fs = derivative.fs(self.signal)
        events = self.events.run(derivative)
        if self.columns:
            data = add_columns(data, self.columns)
            events = add_columns(events, self.columns)
        return two_level_fit(
            data,
            events,
            self.window,
            fs=fs,
            pooling=self.pooling,
            per_event=self.per_event,
            non_negative=self.non_negative,
            progress=progress,
            intercept=self.intercept,
            basis=self.basis_array(fs),
            min_events=self.min_events,
            event_types=self.event_types,
        )

    def tables(self, fit: TwoLevelFit) -> dict:
        tables = {
            "templates": fit.fit.templates.to_frame(),
            "intercepts": fit.fit.intercepts.to_frame(),
            "n_events": fit.fit.n_events,
            "n_unmatched": fit.fit.n_unmatched.to_frame(),
        }
        if fit.scales is not None:
            tables["scales"] = fit.scales
        # with Shrink, the templates of the nodes of each pooling level
        # and of the groups, or of all recordings, from the recording
        # upwards
        for k, group in enumerate(fit.fit.group_templates or ()):
            tables[f"group_templates_{k}"] = group.to_frame()
        return tables

    def _imports(self) -> dict:
        names = {"two_level_fit"}
        if isinstance(self.pooling, (Group, Shrink)):
            names.add(type(self.pooling).__name__)
        specs = self.basis.values() if isinstance(self.basis, dict) else [self.basis]
        names.update(BASES[spec[0]].__name__ for spec in specs if spec is not None)
        imports = {"behapy.templates": names}
        if self.columns:
            imports["behapy.columns"] = {"Column", "add_columns"}
        for module, more in self.events._imports().items():
            imports.setdefault(module, set()).update(more)
        return imports

    def _lines(self) -> list:
        lines = [
            *self.events._lines(),
            "",
            *_data_lines(self.signal, self.quantity, self.mixed_methods, self.events),
            "",
        ]
        if self.columns:
            lines += [
                "# the columns of the recordings, added to the data and the events as",
                "# recording levels",
                "COLUMNS = [",
                *(f"    {_literal(column)}," for column in self.columns),
                "]",
                "data = add_columns(data, COLUMNS)",
                "events = add_columns(events, COLUMNS)",
                "",
            ]
        basis = "None"
        if isinstance(self.basis, dict):
            lines += [
                "# the basis of each event type at the sample offsets of its window; a",
                "# type not named has one free value per offset",
                "basis = {",
            ]
            for event, spec in self.basis.items():
                offsets = (
                    f"np.arange(*np.round(np.array({_literal(self.window_of(event))}) * fs)"
                    ".astype(int))"
                )
                lines += [f"    {_literal(event)}: {_basis_call(spec, offsets)},"]
            lines += ["}"]
            basis = "basis"
        elif self.basis is not None and isinstance(self.window, dict):
            lines += [
                "# the basis at the sample offsets of the window of each event type",
                "basis = {",
                "    event: "
                + _basis_call(self.basis, "np.arange(*np.round(np.array(window) * fs).astype(int))"),
                f"    for event, window in {_literal(self.window)}.items()",
                "}",
            ]
            basis = "basis"
        elif self.basis is not None:
            lines += [
                "# the basis at the sample offsets of the window",
                f"offsets = np.arange(*np.round(np.array({_literal(self.window)}) * fs).astype(int))",
                f"basis = {_basis_call(self.basis, 'offsets')}",
            ]
            basis = "basis"
        keywords = {
            "fs": "fs",
            "pooling": _literal(self.pooling),
            "per_event": _literal(self.per_event),
            "non_negative": _literal(self.non_negative),
            "intercept": _literal(self.intercept),
            "basis": basis,
            "min_events": _literal(self.min_events),
            "event_types": _literal(self.event_types),
        }
        lines += _call("fit", "two_level_fit", ["data", "events", _literal(self.window)], keywords)
        return lines

    def _writes(self) -> list:
        writes = [
            ("templates", "fit.fit.templates.to_frame()"),
            ("intercepts", "fit.fit.intercepts.to_frame()"),
            ("n_events", "fit.fit.n_events"),
            ("n_unmatched", "fit.fit.n_unmatched.to_frame()"),
        ]
        if self.per_event:
            writes.append(("scales", "fit.scales"))
        return writes

    def _more_writes(self) -> list:
        if not isinstance(self.pooling, Shrink):
            return []
        return [
            "# the templates of each pooling level and of the groups (or of all recordings)",
            "for k, group in enumerate(fit.fit.group_templates):",
            '    group.to_frame().to_parquet(OUTPUT / f"group_templates_{k}.parquet")',
        ]


def pooling_columns(pooling, columns) -> tuple:
    """The columns of the recordings that a pooling names.

    Args:
        pooling: A pooling of ``TemplateRecipe``: ``"all"``,
            ``"recording"``, a ``Group`` or a ``Shrink``.
        columns: The ``Column`` of a project.

    Returns:
        Those of ``columns`` whose names are among the levels of a
        ``Group``, or the pooling levels or the groups of a ``Shrink``,
        in the order of ``columns``: what ``TemplateRecipe.columns`` needs
        for the pooling.
    """
    def flat(value):
        # a name, or nested tuples of names
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        return [name for part in value for name in flat(part)]

    names = set()
    if isinstance(pooling, (Group, Shrink)):
        names.update(flat(pooling.levels))
    if isinstance(pooling, Shrink):
        names.update(flat(pooling.groups))
    return tuple(column for column in columns if column.name in names)


# ----------------------------------------------------------------------
# A recipe as a value of JSON

# The classes that a recipe holds, by name
_TYPES = {
    cls.__name__: cls
    for cls in (EventsRecipe, ErtRecipe, TemplateRecipe, *STEPS, Group, Shrink, Column)
}
# The forms of a JSON object that stand for what JSON does not hold
_TAGS = ({"type", "args"}, {"list"}, {"float"}, {"dict"})


def _encode(value):
    if isinstance(value, Column):
        # its values as rows of the values of by and the value, as a dict
        # of JSON holds string keys only
        rows = [[*(key if isinstance(key, tuple) else (key,)), v] for key, v in value.values.items()]
        return {"type": "Column", "args": {"name": value.name, "by": list(value.by), "values": rows}}
    if isinstance(value, tuple(_TYPES.values())):
        args = {f.name: _encode(getattr(value, f.name)) for f in fields(value)}
        return {"type": type(value).__name__, "args": args}
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        value = float(value)
        return value if math.isfinite(value) else {"float": repr(value)}
    if isinstance(value, tuple):
        return [_encode(v) for v in value]
    if isinstance(value, list):
        return {"list": [_encode(v) for v in value]}
    if isinstance(value, dict):
        encoded = {str(k): _encode(v) for k, v in value.items()}
        return {"dict": encoded} if set(encoded) in _TAGS else encoded
    raise TypeError(f"A recipe cannot hold {value!r}.")


def _decode(value):
    if isinstance(value, list):
        return tuple(_decode(v) for v in value)
    if not isinstance(value, dict):
        return value
    keys = set(value)
    if keys == {"type", "args"} and isinstance(value["type"], str):
        cls = _TYPES.get(value["type"])
        if cls is None or not isinstance(value["args"], dict):
            raise ValueError(f"Not a part of a recipe: {value!r}.")
        args = {k: _decode(v) for k, v in value["args"].items()}
        if cls is Column and isinstance(args.get("values"), tuple):
            try:
                args["values"] = {tuple(row[:-1]): row[-1] for row in args["values"]}
            except (TypeError, IndexError):
                raise ValueError(f"Not the values of a Column: {value['args']['values']!r}.") from None
        try:
            return cls(**args)
        except TypeError as e:
            raise ValueError(f"Not the arguments of {cls.__name__}: {e}") from None
    if keys == {"list"} and isinstance(value["list"], list):
        return [_decode(v) for v in value["list"]]
    if keys == {"float"} and value["float"] in ("inf", "-inf", "nan"):
        return float(value["float"])
    if keys == {"dict"} and isinstance(value["dict"], dict):
        value = value["dict"]
    return {k: _decode(v) for k, v in value.items()}


def recipe_to_dict(recipe) -> dict:
    """A recipe as a value that JSON holds, without loss.

    A recipe, a step, a ``Group`` or a ``Shrink`` is ``{"type": <class
    name>, "args": {<attribute>: <value>}}``, and so is a ``Column``,
    its values a list of rows of the values of its ``by`` and the value;
    a tuple is a JSON array,
    a list is ``{"list": [...]}``, a number that is not finite is
    ``{"float": "inf"}`` (or ``"-inf"``, ``"nan"``), and a dict whose
    keys are those of one of these forms is ``{"dict": {...}}``.
    ``recipe_from_dict`` gives the recipe back, equal to this one.

    Args:
        recipe: An ``EventsRecipe``, ``ErtRecipe`` or ``TemplateRecipe``.
    """
    if not isinstance(recipe, _Script):
        raise TypeError(f"Not a recipe: {recipe!r}.")
    return _encode(recipe)


def recipe_from_dict(data: dict):
    """The recipe of a value that ``recipe_to_dict`` gave.

    Raises:
        ValueError: If the value is not a recipe of this version: a
            class that it does not know, arguments that the class does
            not take, or values that the class refuses.
    """
    try:
        recipe = _decode(data)
    except TypeError as e:
        raise ValueError(f"Not a recipe: {e}") from None
    if not isinstance(recipe, _Script):
        raise ValueError(f"Not a recipe: {data!r}.")
    return recipe
