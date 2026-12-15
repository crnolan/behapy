"""Columns of the recordings: values that their recording levels decide.

A column gives every recording a value that one or more of its
recording levels decide: the region of a label (``RDMS`` and ``LDMS``
are in ``DMS``), the condition of a subject, the stage of a session.
Added to a frame as a recording level by ``add_columns``, a column can
be named wherever a recording level can, for example in the groups or
the pooling levels of ``behapy.templates.Shrink`` and in
``behapy.templates.Group``::

    region = Column("region", "label", {"RDMS": "DMS", "LDMS": "DMS",
                                        "RNAc": "NAc", "LNAc": "NAc"})
    data, events = add_columns(data, region), add_columns(events, region)
    fit = build_templates(data, events, (-1, 2), fs=fs,
                          pooling=Shrink("subject", groups="region"))

The columns of a project are kept in its ``etc/columns.json``
(``behapy.dataset.Dataset.load_columns`` and ``save_columns``), written
and read by ``columns_to_json`` and ``columns_from_json``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

__all__ = [
    "Column",
    "add_columns",
    "columns_from_json",
    "columns_to_json",
]

# Names that the index levels of behapy's frames use for what is not a
# recording level, and the name of the root of a shrunk fit: no column
# can take them.
RESERVED = ("time", "onset", "event_id", "offset", "signal", "all")

# The levels that the columns are put before, the first one found
_AFTER_RECORDING = ("time", "onset")


def _text(value, what: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{what} must be a non-empty string, not {value!r}")
    return value


@dataclass(frozen=True)
class Column:
    """A column of the recordings.

    Attributes:
        name: The name of the column, which is the name of the level
            that ``add_columns`` adds.
        by: The names of the recording levels that decide the value of
            the column: one name, or a tuple of names, for example
            ``"label"`` or ``("subject", "label")``. Kept as a tuple.
        values: The value of the column, a string, for each value of
            ``by``: keyed by the value of the level when ``by`` is one
            name, and by the tuple of the values of the levels, in the
            order of ``by``, when it is several. Kept as a dict, in the
            order given.

    Raises:
        ValueError: If the name is empty or one of ``RESERVED``, ``by``
            is empty, repeats a name or holds the name of the column, or
            a key or value of ``values`` is not a string, or a tuple of
            as many strings as ``by`` has names.
    """

    name: str
    by: tuple
    values: Mapping

    def __post_init__(self):
        name = _text(self.name, "The name of a column")
        if name in RESERVED:
            raise ValueError(
                f"A column cannot be called {name!r}: the names {list(RESERVED)} "
                "are taken"
            )
        by = (self.by,) if isinstance(self.by, str) else self.by
        try:
            by = tuple(by)
        except TypeError:
            by = None
        if not by:
            raise ValueError(
                f"by of the column {name!r} must be the name of a recording "
                f"level, or a tuple of names, not {self.by!r}"
            )
        by = tuple(_text(level, f"A level of by of the column {name!r}") for level in by)
        if len(set(by)) < len(by) or name in by:
            raise ValueError(
                f"by of the column {name!r} must name different levels, and not "
                f"the column itself, not {by!r}"
            )
        if not isinstance(self.values, Mapping):
            raise ValueError(
                f"values of the column {name!r} must be a dict of the value of "
                f"the column for each value of {by}, not {self.values!r}"
            )
        values = {}
        for key, value in self.values.items():
            if len(by) == 1 and isinstance(key, tuple) and len(key) == 1:
                key = key[0]
            if len(by) == 1:
                ok = isinstance(key, str) and key
            else:
                ok = (
                    isinstance(key, tuple)
                    and len(key) == len(by)
                    and all(isinstance(k, str) and k for k in key)
                )
            if not ok:
                what = "a string" if len(by) == 1 else f"a tuple of {len(by)} strings"
                raise ValueError(
                    f"A key of the values of the column {name!r} must be {what}, "
                    f"the value of {by[0] if len(by) == 1 else by}, not {key!r}"
                )
            values[key] = _text(value, f"The value of the column {name!r} for {key!r}")
        object.__setattr__(self, "by", by)
        object.__setattr__(self, "values", values)


def _columns(columns) -> list:
    """``columns`` as a list of Column, with different names."""
    if isinstance(columns, Column):
        columns = [columns]
    columns = list(columns)
    for column in columns:
        if not isinstance(column, Column):
            raise TypeError(f"columns must be Column, not {column!r}")
    names = [column.name for column in columns]
    if len(set(names)) < len(names):
        raise ValueError(f"Two columns have the same name: {names}")
    return columns


def add_columns(frame: pd.DataFrame | pd.Series, columns, *, before: str | None = None):
    """``frame`` with each column as a level of its index.

    Each column is a level of the index with its value for every row,
    put after the recording levels: before the level ``before``, or
    without it before ``time`` or ``onset``, the first that the index
    has (as data, events and event-related transients have), or at the
    end of an index with neither. The columns are in the order given.
    The rows, the values and ``attrs`` are those of ``frame``; the frame
    is not copied.

    Args:
        frame: A DataFrame or Series indexed by recording levels, for
            example data or events, in which every level of ``by`` of
            every column is an index level.
        columns: A Column, or several.
        before: The name of the index level to put the columns before.

    Returns:
        The frame with the columns as index levels, a shallow copy.

    Raises:
        TypeError: If a column is not a Column.
        ValueError: If a level of ``by`` is not an index level of
            ``frame``, a column has the name of an index level or of
            another column, ``before`` is not an index level, or a row
            has a value of ``by`` that the values of its column do not
            have: the message names those values, and the frame is not
            changed.
    """
    columns = _columns(columns)
    index = frame.index
    if not isinstance(index, pd.MultiIndex):
        index = pd.MultiIndex.from_arrays([index], names=[index.name])
    names = list(index.names)
    if before is not None and before not in names:
        raise ValueError(f"before {before!r} is not an index level: the levels are {names}")
    if before is None:
        before = next((name for name in _AFTER_RECORDING if name in names), None)
    at = names.index(before) if before is not None else len(names)
    levels, codes = list(index.levels), list(index.codes)
    new_levels, new_codes = [], []
    for column in columns:
        if column.name in names:
            raise ValueError(
                f"The column {column.name!r} has the name of an index level: the "
                f"levels are {names}"
            )
        missing_levels = [level for level in column.by if level not in names]
        if missing_levels:
            raise ValueError(
                f"The column {column.name!r} is decided by {missing_levels}, which "
                f"are not index levels: the levels are {names}"
            )
        positions = [names.index(level) for level in column.by]
        if len(positions) == 1:
            keys = pd.Index(levels[positions[0]], dtype=object)
            key_codes = np.asarray(codes[positions[0]])
        else:
            key_codes, keys = pd.MultiIndex(
                levels=[levels[i] for i in positions],
                codes=[codes[i] for i in positions],
                verify_integrity=False,
            ).factorize()
            keys = pd.Index(list(keys), dtype=object, tupleize_cols=False)
        found = np.array([key in column.values for key in keys], dtype=bool)
        used = np.zeros(len(keys), dtype=bool)
        used[key_codes[key_codes >= 0]] = True
        absent = [keys[i] for i in np.flatnonzero(used & ~found)]
        if (key_codes < 0).any():
            absent.append(None)
        if absent:
            shown = ", ".join(repr(key) for key in absent[:10])
            more = f" and {len(absent) - 10} more" if len(absent) > 10 else ""
            raise ValueError(
                f"The column {column.name!r} has no value for the "
                f"{'/'.join(column.by)} {shown}{more}"
            )
        value_of = np.array(
            [column.values.get(key, "") for key in keys], dtype=object
        )
        value_codes, value_levels = pd.factorize(value_of[key_codes], sort=True)
        # strings as those of the levels that decide them: the string
        # dtype of pandas 3, or objects
        dtype = levels[positions[0]].dtype
        new_levels.append(
            pd.Index(value_levels, dtype=dtype if isinstance(dtype, pd.StringDtype) else object)
        )
        new_codes.append(value_codes)
    out = frame.copy(deep=False)
    out.index = pd.MultiIndex(
        levels=levels[:at] + new_levels + levels[at:],
        codes=codes[:at] + new_codes + codes[at:],
        names=names[:at] + [column.name for column in columns] + names[at:],
        verify_integrity=False,
    )
    return out


def columns_to_json(columns) -> dict:
    """The columns as a value of JSON, as ``etc/columns.json`` holds them.

    ``{"columns": [{"name": ..., "by": [...], "values": [[key, ...,
    value], ...]}, ...]}``: each row of ``values`` is the value of each
    level of ``by`` and then the value of the column.
    """
    out = []
    for column in _columns(columns):
        rows = [
            [*(key if isinstance(key, tuple) else (key,)), value]
            for key, value in column.values.items()
        ]
        out.append({"name": column.name, "by": list(column.by), "values": rows})
    return {"columns": out}


def columns_from_json(value) -> list:
    """The columns of a value of JSON that ``columns_to_json`` gave.

    Raises:
        ValueError: If the value is not of that form, or a column is not
            valid (``Column``).
    """
    if not isinstance(value, Mapping) or not isinstance(value.get("columns"), list):
        raise ValueError('The columns must be {"columns": [...]}')
    columns = []
    for item in value["columns"]:
        if not isinstance(item, Mapping) or set(item) != {"name", "by", "values"}:
            raise ValueError(
                'Each column must be {"name": ..., "by": [...], "values": [...]}, '
                f"not {item!r}"
            )
        by = item["by"]
        if not isinstance(by, list) or not isinstance(item["values"], list):
            raise ValueError(f"by and values of a column must be lists, not {item!r}")
        values = {}
        for row in item["values"]:
            if not isinstance(row, list) or len(row) != len(by) + 1:
                raise ValueError(
                    f"A row of the values of the column {item['name']!r} must hold "
                    f"the value of each of {by} and the value of the column, not {row!r}"
                )
            key = row[0] if len(by) == 1 else tuple(row[:-1])
            values[key] = row[-1]
        columns.append(Column(item["name"], tuple(by), values))
    return _columns(columns)
