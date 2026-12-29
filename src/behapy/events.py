from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Dict, Literal, Mapping, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from .containers import _checked_fs
from .fp.io import index_seconds

logger = logging.getLogger(__name__)


def _checked_progress(progress):
    """``progress`` if it is None or can be called; TypeError otherwise."""
    if progress is not None and not callable(progress):
        raise TypeError(
            "progress must be None or a function called as progress(done, total, "
            f"recording), not {progress!r}"
        )
    return progress


def check_events(events: pd.DataFrame, event_id: bool = True) -> None:
    """Raise unless ``events`` has the form of an events frame.

    An events frame is indexed by the recording levels (none for one
    recording), then by ``onset`` as Timedelta and by ``event_id``, the
    type of the event. Its columns are ``duration`` and whatever else
    the events file holds.

    Args:
        events: The frame to check.
        event_id: If False, only the level ``onset`` is asked for, as
            for events without a type.

    Raises:
        ValueError: If ``event_id`` is a column of ``events``, or a
            level that is asked for is missing from its index.
    """
    if event_id and "event_id" in events.columns:
        raise ValueError(
            "events must have event_id as an index level "
            "(events.set_index('event_id', append=True)), not as a column"
        )
    wanted = ("onset", "event_id") if event_id else ("onset",)
    names = list(events.index.names)
    missing = [name for name in wanted if name not in names]
    if missing:
        raise ValueError(
            f"the index of events must have the levels {list(wanted)}; "
            f"it has {names}"
        )


def _nothing_found(events: pd.DataFrame, include_latency: bool) -> pd.DataFrame:
    """The result of a search that found no event.

    It has the index and the dtypes of a result with rows. A frame of
    object columns would, when it is concatenated with the events
    found in other recordings, turn their ``duration`` into objects
    (pandas 3) or give a FutureWarning (pandas 2).
    """
    found = events.iloc[:0].loc[:, ["duration"]]
    if include_latency:
        found["latency"] = pd.Series(dtype="timedelta64[ns]")
    return found


def _as_event_list(value) -> list:
    """Wrap a bare event type (str, bytes, or non-iterable) in a list,
    or convert any iterable of event types to a list."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        return [value]
    return list(value)


def _find_events(
    events: pd.DataFrame,
    reference: str | Iterable[str],
    source: str | Iterable[str],
    reject: Iterable[str] = [],
    direction: Literal["backward", "forward"] = "forward",
    allow_exact_matches: bool = True,
    tolerance: pd.Timedelta = None,
    include_latency: bool = False,
) -> pd.DataFrame:
    reference = _as_event_list(reference)
    source = _as_event_list(source)
    reject = _as_event_list(reject) + source
    if len(events.index.names) > 1:
        index_cols = [
            n for n in events.index.names if n in (set(events.index.names) - {"onset"})
        ]
        _events = events.droplevel(index_cols)
    else:
        _events = events
    rdf = (
        _events.loc[_events["event_id"].isin(reference)]
        .reset_index()
        .set_index("onset", drop=False)
    )
    tdf = (
        _events.loc[_events["event_id"].isin(reject), ["event_id"]]
        .rename(columns={"event_id": "source_event_id"})
    )
    tdf.index = tdf.index.set_names("source_onset")
    if len(tdf) == 0 or len(rdf) == 0:
        return _nothing_found(_events, include_latency)
    df = (
        pd.merge_asof(
            tdf,
            rdf,
            left_index=True,
            right_index=True,
            direction=direction,
            allow_exact_matches=allow_exact_matches,
            tolerance=tolerance,
        )
        # a source event without a reference event; the other columns of
        # the events, such as a trial number of some types only, may be
        # NaN in a match
        .dropna(subset=["onset"])
        # the source onset is a column before duplicates are dropped:
        # several events of one type that precede (or follow) the same
        # reference event are each a row, and the nearest of them is
        # kept below. Only the same event twice is dropped.
        .reset_index()
        .drop_duplicates()
    )

    if direction == "forward":
        df["latency"] = df["onset"] - df["source_onset"]
    else:
        df["latency"] = df["source_onset"] - df["onset"]

    # each reference event keeps the events nearest to it, in the order
    # of the reference events and, among those of one, of the events
    nearest = df["latency"] == df.groupby("onset")["latency"].transform("min")
    df2 = df.loc[nearest].set_index("onset").sort_index(kind="stable")
    # Filter to source events, then keep one match per reference onset
    # so tied source events emit a single new event.
    df2 = df2.loc[df2.source_event_id.isin(source)]
    df2 = df2.loc[~df2.index.duplicated(keep="first")]
    if df2.empty:
        return _nothing_found(_events, include_latency)
    if include_latency:
        return df2.loc[:, ["duration", "latency"]]
    return df2.loc[:, ["duration"]]


def _find_events_by_recording(
    events: pd.DataFrame,
    index_cols: list,
    reference,
    source,
    reject=(),
    direction="forward",
    allow_exact_matches=True,
    tolerance=None,
    include_latency=False,
) -> pd.DataFrame:
    """``_find_events`` in each recording, in one pass over all of them.

    It gives what ``events.groupby(index_cols).apply(_find_events, ...)``
    gives, row for row, without a call per recording: the recordings
    are told apart by a number, which ``merge_asof`` matches by.
    """
    reference = _as_event_list(reference)
    source = _as_event_list(source)
    reject = _as_event_list(reject) + source
    latency_columns = ["duration", "latency"] if include_latency else ["duration"]
    columns = list(events.columns)
    flat = events.reset_index()
    flat["_rec"] = events.groupby(index_cols, sort=True).ngroup().to_numpy()
    flat["_pos"] = np.arange(len(flat))
    rdf = flat.loc[flat["event_id"].isin(reference).to_numpy(), ["_rec", "onset", *columns]]
    tdf = flat.loc[flat["event_id"].isin(reject).to_numpy(), ["_rec", "_pos", "onset", "event_id"]]
    tdf = tdf.rename(columns={"onset": "source_onset", "event_id": "source_event_id"})
    keys = flat.groupby("_rec", sort=True)[index_cols].first()
    df = pd.DataFrame()
    if len(rdf) and len(tdf):
        df = pd.merge_asof(
            tdf.sort_values("source_onset", kind="stable"),
            rdf.sort_values("onset", kind="stable"),
            left_on="source_onset",
            right_on="onset",
            by="_rec",
            direction=direction,
            allow_exact_matches=allow_exact_matches,
            tolerance=tolerance,
        )
        # back in the order of the events of each recording, as each
        # recording on its own gives them; a source event without a
        # reference event goes, and so does the same event twice (several
        # events of one type that lead to one reference event stay: the
        # nearest of them is kept below)
        df = df.sort_values(["_rec", "_pos"], kind="stable").dropna(subset=["onset"])
        df = df.drop_duplicates(subset=["_rec", "source_onset", "source_event_id", *columns, "onset"])
    if len(df):
        if direction == "forward":
            df["latency"] = df["onset"] - df["source_onset"]
        else:
            df["latency"] = df["source_onset"] - df["onset"]
        nearest = df["latency"] == df.groupby(["_rec", "onset"])["latency"].transform("min")
        df = df.loc[nearest].sort_values(["_rec", "onset"], kind="stable")
        df = df.loc[df["source_event_id"].isin(source).to_numpy()]
        df = df.drop_duplicates(subset=["_rec", "onset"], keep="first")
    if not len(df):
        levels = [flat[name].iloc[:0] for name in index_cols] + [flat["onset"].iloc[:0]]
        index = pd.MultiIndex.from_arrays(levels, names=[*index_cols, "onset"])
        empty = {name: pd.Series(dtype=events["duration"].dtype if name == "duration" else "timedelta64[ns]")
                 for name in latency_columns}
        return pd.DataFrame({name: column.to_numpy() for name, column in empty.items()}, index=index)
    names = keys.loc[df["_rec"].to_numpy()]
    index = pd.MultiIndex.from_arrays(
        [names[name].to_numpy() for name in index_cols] + [df["onset"].to_numpy()],
        names=[*index_cols, "onset"],
    )
    return pd.DataFrame({name: df[name].to_numpy() for name in latency_columns}, index=index)


def find_events(
    events: pd.DataFrame,
    reference: str | Iterable[str],
    source: str | Iterable[str],
    reject: Iterable[str] = [],
    direction: Literal["backward", "forward"] = "forward",
    allow_exact_matches: bool = True,
    tolerance: pd.Timedelta | None = None,
    concatenate_as: str | None = None,
    add_inverse_as: str | None = None,
    bins: int | Iterable | None = None,
    labels: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Find events relative to other events and return their latencies.

    Args:
        events (pd.DataFrame): Events frame: indexed by the recording
            levels, ``onset`` and ``event_id`` (see ``check_events``).
        reference (str): Event of interest.
        source (str): Event by which to filter the reference event.
        reject (Iterable[str]): Events that can act as interrupting events
            between source and reference events.
        direction (Literal['backward', 'forward']):
            Direction of the reference event _from_ the source event.
        allow_exact_matches (bool):
            Whether to allow exact time matches.
        tolerance (pd.Timedelta):
            Maximum latency between source and reference.
        concatenate_as (str):
            Name for the new event to concatenate to the events
            dataframe. If None, return only the new events without an
            event id column.
        add_inverse_as (str):
            Name for a second new event that consists of all reference
            events not returned by the search.
        bins (Union[int, Iterable, None]):
            If set, the latencies will be binned into this number of
            equal-width bins, or into the provided bin edges. If set,
            concatenate_as is ignored.
        labels (Union[Iterable[str], None]):
            If bins is set, the labels for the bins. If None, integer
            labels will be used. Must be the same length as bins - 1.

    Returns:
        pd.DataFrame: With concatenate_as or bins, the events with the
            new events added, as an events frame sorted by its index
            (the recording levels, ``onset``, ``event_id``). Otherwise
            only the events found, without an ``event_id``: indexed by
            the recording levels and ``onset``, with the column
            ``duration``.

    Raises:
        ValueError: If ``events`` has ``event_id`` as a column or lacks
            the level ``onset`` or ``event_id``.
    """
    check_events(events)
    # The search works on events with event_id as a column.
    events = events.reset_index("event_id")
    events = events[[c for c in events.columns if c != "event_id"] + ["event_id"]]
    found = _find_events_columns(
        events,
        reference=reference,
        source=source,
        reject=reject,
        direction=direction,
        allow_exact_matches=allow_exact_matches,
        tolerance=tolerance,
        concatenate_as=concatenate_as,
        add_inverse_as=add_inverse_as,
        bins=bins,
        labels=labels,
    )
    if concatenate_as is None and bins is None:
        return found
    return found.set_index("event_id", append=True).sort_index()


def combine_events(
    events: pd.DataFrame,
    types: str | Iterable[str],
    name: str,
    *,
    keep: bool = True,
) -> pd.DataFrame:
    """A new event type made of the events of several: each event of any
    of ``types`` again as an event of type ``name``.

    For example ``combine_events(events, ["pel", "suc"], "rew")`` adds a
    ``rew`` event at each pellet and each sucrose delivery. Each event
    gives one new event with its columns, so two events of the types at
    one onset give two.

    Args:
        events: An events frame (see ``check_events``).
        types: The event types whose events are combined: one name or
            several.
        name: The type of the new events. It may be a type that the
            events hold already, which then has the new events too.
        keep: Whether the events of ``types`` stay as they are. With
            False they are replaced by the new events, as a rename of
            the types to ``name``.

    Returns:
        The events with the new ones, as an events frame sorted by its
        index (the recording levels, ``onset``, ``event_id``), as
        ``find_events`` returns them with ``concatenate_as``. A type of
        ``types`` without events adds none.

    Raises:
        ValueError: If ``events`` is not an events frame, ``types`` is
            empty, or ``keep`` is True and ``name`` is one of ``types``,
            which would repeat its events.
    """
    check_events(events)
    types = [types] if isinstance(types, str) else list(types)
    if not types:
        raise ValueError("types must name at least one event type")
    if keep and name in types:
        raise ValueError(
            f"name {name!r} is one of types, so its events would be repeated; "
            "give another name, or keep=False to rename the types to it"
        )
    of_types = events.index.get_level_values("event_id").isin(types)
    new = events.loc[of_types].reset_index("event_id")
    new["event_id"] = name
    new = new.set_index("event_id", append=True).reorder_levels(events.index.names)
    rest = events if keep else events.loc[~of_types]
    return pd.concat([rest, new]).sort_index()


# ----------------------------------------------------------------------
# Events kept by a condition, the ends of long events, and events left out


def _recording_names(events: pd.DataFrame) -> list:
    """The index levels of an events frame that name its recordings."""
    return [name for name in events.index.names if name not in ("onset", "event_id")]


def _recording_codes(events: pd.DataFrame) -> np.ndarray:
    """A whole number per event that is the same for the events of one
    recording; zeros for events of one recording without levels."""
    names = _recording_names(events)
    if not names:
        return np.zeros(len(events), dtype=np.int64)
    return events.groupby(level=names, sort=False, dropna=False).ngroup().to_numpy()


def _seconds_of(index: pd.Index) -> np.ndarray:
    return np.asarray(index_seconds(index), dtype=float)


# The names that a condition of keep_events reads besides the columns
_CONDITION_NAMES = ("onset", "duration", "number", "count")
_CONDITION_FUNCTIONS = ("after", "before", "during")


class _Condition:
    """A condition of ``keep_events``, read with ``ast`` and evaluated on
    arrays; nothing in it is run as Python code."""

    _COMPARE = {
        "Eq": np.equal, "NotEq": np.not_equal, "Lt": np.less, "LtE": np.less_equal,
        "Gt": np.greater, "GtE": np.greater_equal,
    }
    _BINARY = {
        "Add": np.add, "Sub": np.subtract, "Mult": np.multiply, "Div": np.true_divide,
        "BitAnd": np.logical_and, "BitOr": np.logical_or,
    }

    def __init__(self, text: str):
        import ast

        if not isinstance(text, str) or not text.strip():
            raise ValueError("where must be a condition, such as 'onset < 600'")
        try:
            self.tree = ast.parse(text.strip(), mode="eval").body
        except SyntaxError as e:
            raise ValueError(f"where {text!r} does not read: {e.msg}") from None
        self.text = text

    def names(self) -> set:
        """The names that the condition reads, but those of functions."""
        import ast

        called = {
            id(node.func) for node in ast.walk(self.tree)
            if isinstance(node, ast.Call)
        }
        return {
            node.id for node in ast.walk(self.tree)
            if isinstance(node, ast.Name) and id(node) not in called
        }

    def calls(self) -> list:
        """``(function, types)`` of each call of a function of the
        condition, such as ``("after", ("pel",))``."""
        import ast

        out = []
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name) or node.func.id not in _CONDITION_FUNCTIONS:
                    what = ast.unparse(node.func)
                    raise ValueError(
                        f"where can call {', '.join(_CONDITION_FUNCTIONS)}, not {what}"
                    )
                if node.keywords or not node.args or not all(
                    isinstance(a, ast.Constant) and isinstance(a.value, str) for a in node.args
                ):
                    raise ValueError(
                        f"{node.func.id}() takes the names of event types, such as "
                        f"{node.func.id}(\"pel\")"
                    )
                out.append((node.func.id, tuple(a.value for a in node.args)))
        return out

    def evaluate(self, values: dict, calls: dict) -> np.ndarray:
        result = self._eval(self.tree, values, calls)
        result = np.asarray(result)
        if result.dtype != bool:
            raise ValueError(
                f"where {self.text!r} must give True or False for each event, "
                "such as 'onset < 600', not a value"
            )
        return result

    def _eval(self, node, values, calls):
        import ast

        if isinstance(node, ast.Constant):
            if isinstance(node.value, (bool, int, float, str)):
                return node.value
            raise ValueError(f"where cannot hold {node.value!r}")
        if isinstance(node, ast.Name):
            if node.id in ("True", "False"):
                return node.id == "True"
            if node.id not in values:
                raise ValueError(
                    f"where reads {node.id!r}, which is not a name it knows: "
                    f"{', '.join(sorted(values))}"
                )
            return values[node.id]
        if isinstance(node, (ast.Tuple, ast.List)):
            items = [self._eval(e, values, calls) for e in node.elts]
            if not all(np.isscalar(i) for i in items):
                raise ValueError("A list in where holds values, such as ('1', '2')")
            return items
        if isinstance(node, ast.Call):
            return calls[(node.func.id, tuple(a.value for a in node.args))]
        if isinstance(node, ast.BoolOp):
            parts = [np.asarray(self._eval(v, values, calls), dtype=bool) for v in node.values]
            combine = np.logical_and if isinstance(node.op, ast.And) else np.logical_or
            out = parts[0]
            for part in parts[1:]:
                out = combine(out, part)
            return out
        if isinstance(node, ast.UnaryOp):
            operand = self._eval(node.operand, values, calls)
            if isinstance(node.op, (ast.Not, ast.Invert)):
                return np.logical_not(np.asarray(operand, dtype=bool))
            if isinstance(node.op, ast.USub):
                return np.negative(operand)
            if isinstance(node.op, ast.UAdd):
                return operand
        if isinstance(node, ast.BinOp) and type(node.op).__name__ in self._BINARY:
            left = self._eval(node.left, values, calls)
            right = self._eval(node.right, values, calls)
            return self._BINARY[type(node.op).__name__](left, right)
        if isinstance(node, ast.Compare):
            left = self._eval(node.left, values, calls)
            out = None
            for op, comparator in zip(node.ops, node.comparators):
                right = self._eval(comparator, values, calls)
                name = type(op).__name__
                if name in ("In", "NotIn"):
                    if not isinstance(right, list):
                        raise ValueError("'in' takes a list of values, such as session in ('1', '2')")
                    part = np.isin(np.asarray(left, dtype=object), np.asarray(right, dtype=object))
                    if name == "NotIn":
                        part = ~part
                elif name in self._COMPARE:
                    try:
                        part = self._COMPARE[name](left, right)
                    except TypeError as e:
                        raise ValueError(
                            f"where {self.text!r} compares values of different kinds: {e}"
                        ) from None
                else:
                    raise ValueError(f"where cannot compare with {ast.unparse(op)}")
                out = part if out is None else np.logical_and(out, part)
                left = right
            return out
        raise ValueError(f"where cannot hold {ast.unparse(node)}")


def check_condition(where: str) -> None:
    """Raise ValueError unless ``where`` reads as a condition of
    ``keep_events``; the names it reads are not checked here."""
    _Condition(where).calls()


def condition_names(where: str) -> tuple:
    """The names that a condition of ``keep_events`` reads, sorted, and the
    event types that its functions name, sorted: ``(names, types)``.

    Raises:
        ValueError: If ``where`` does not read as a condition.
    """
    condition = _Condition(where)
    types = sorted({t for _, names in condition.calls() for t in names})
    return tuple(sorted(condition.names())), tuple(types)


def _delays(onsets: np.ndarray, codes: np.ndarray, own: np.ndarray, targets: np.ndarray,
            direction: str) -> np.ndarray:
    """Seconds from each event to the next event of ``targets`` in its
    recording (``"after"``) or since the last one (``"before"``); NaN when
    there is none. An event of a target type does not find itself."""
    out = np.full(len(onsets), np.nan)
    for code in np.unique(codes):
        rows = np.flatnonzero(codes == code)
        times = np.sort(onsets[rows[targets[rows]]])
        if len(times) == 0:
            continue
        t = onsets[rows]
        self_ = own[rows]
        if direction == "after":
            k = np.where(self_, np.searchsorted(times, t, "right"), np.searchsorted(times, t, "left"))
            found = k < len(times)
            out[rows[found]] = times[k[found]] - t[found]
        else:
            k = np.where(self_, np.searchsorted(times, t, "left"), np.searchsorted(times, t, "right")) - 1
            found = k >= 0
            out[rows[found]] = t[found] - times[k[found]]
    return out


def _during(onsets: np.ndarray, durations: np.ndarray, codes: np.ndarray,
            targets: np.ndarray) -> np.ndarray:
    """Whether each event falls within an event of ``targets`` of its
    recording: from its onset to its onset plus its duration, the end
    left out."""
    out = np.zeros(len(onsets), dtype=bool)
    for code in np.unique(codes):
        rows = np.flatnonzero(codes == code)
        of = rows[targets[rows]]
        if len(of) == 0:
            continue
        starts = onsets[of]
        order = np.argsort(starts, kind="stable")
        starts = starts[order]
        ends = np.maximum.accumulate((starts + np.nan_to_num(durations[of][order])))
        k = np.searchsorted(starts, onsets[rows], "right") - 1
        inside = k >= 0
        inside[inside] = ends[k[inside]] > onsets[rows][inside]
        out[rows] = inside
    return out


def event_values(events: pd.DataFrame, types: str | Iterable[str] | None = None) -> pd.DataFrame:
    """What a condition of ``keep_events`` reads about each event.

    Args:
        events: An events frame (see ``check_events``).
        types: The event types whose rows are given; None for every
            event.

    Returns:
        One row per event of ``types``, on the index of ``events``, with
        the columns of ``events`` but ``duration``, then ``onset`` (in
        seconds from the start of its recording), ``duration`` (in
        seconds), ``number`` (1 for the first event of its type in its
        recording, by onset) and ``count`` (the events of its type in its
        recording).
    """
    check_events(events)
    ids = events.index.get_level_values("event_id")
    codes = _recording_codes(events)
    onsets = _seconds_of(events.index.get_level_values("onset"))
    frame = events.drop(columns=["duration"], errors="ignore").copy()
    frame["onset"] = onsets
    frame["duration"] = (
        events["duration"].to_numpy(dtype=float) if "duration" in events
        else np.zeros(len(events))
    )
    keys = pd.DataFrame({"code": codes, "type": np.asarray(ids, dtype=object), "onset": onsets})
    ranked = keys.groupby(["code", "type"], sort=False)["onset"]
    frame["number"] = ranked.rank(method="first").to_numpy(dtype=int)
    frame["count"] = ranked.transform("size").to_numpy(dtype=int)
    if types is not None:
        types = [types] if isinstance(types, str) else list(types)
        frame = frame.loc[np.asarray(ids.isin(types))]
    return frame


def _condition_inputs(events: pd.DataFrame, of_types: np.ndarray, condition: "_Condition"):
    """What a condition reads, for the events of ``of_types``: their
    positions, the values of the names it reads, and of the calls."""
    ids = events.index.get_level_values("event_id")
    values = event_values(events)
    columns = {c: values[c].to_numpy() for c in values.columns}
    for level in _recording_names(events):
        columns[level] = np.asarray(events.index.get_level_values(level), dtype=object)
    unknown = condition.names() - set(columns) - {"True", "False"}
    if unknown:
        raise ValueError(
            f"where reads {', '.join(map(repr, sorted(unknown)))}, which the events do not "
            f"have; it can read {', '.join(sorted(columns))}"
        )
    codes = _recording_codes(events)
    onsets = columns["onset"]
    calls = {}
    for function, names in condition.calls():
        targets = np.asarray(ids.isin(names))
        if function == "during":
            calls[(function, names)] = _during(onsets, columns["duration"], codes, targets)
        else:
            calls[(function, names)] = _delays(onsets, codes, targets, targets, function)
    rows = np.flatnonzero(of_types)
    return (
        rows,
        {k: v[rows] for k, v in columns.items()},
        {k: v[rows] for k, v in calls.items()},
    )


def _call_text(function: str, names: tuple) -> str:
    inner = ", ".join(f'"{n}"' for n in names)
    return f"{function}({inner})"


def condition_table(events: pd.DataFrame, types: str | Iterable[str], where: str) -> pd.DataFrame:
    """What a condition of ``keep_events`` reads of each event of some
    types, and whether it meets it.

    Args:
        events: An events frame (see ``check_events``).
        types: The event types whose events are tested.
        where: The condition, as ``keep_events`` takes it.

    Returns:
        A frame with the index of the events of ``types``: a column for
        each name that ``where`` reads (``onset``, ``number``, a column
        of the events, a recording name), one for each call, named as it
        is written (``after("mag")``, in seconds; ``during("CS")``, True
        or False), and ``meets``.

    Raises:
        ValueError: As ``keep_events`` does.
    """
    check_events(events)
    types = [types] if isinstance(types, str) else list(types)
    condition = _Condition(where)
    of_types = np.asarray(events.index.get_level_values("event_id").isin(types))
    rows, columns, calls = _condition_inputs(events, of_types, condition)
    table = pd.DataFrame(index=events.index[rows])
    for name in sorted(condition.names() - {"True", "False"}):
        table[name] = columns[name]
    for (function, names), values in calls.items():
        table[_call_text(function, names)] = values
    if len(rows):
        meets = condition.evaluate(columns, calls)
        table["meets"] = np.broadcast_to(meets, (len(rows),)).copy()
    else:
        table["meets"] = np.zeros(0, dtype=bool)
    return table


def keep_events(
    events: pd.DataFrame,
    types: str | Iterable[str],
    where: str,
    *,
    name: str | None = None,
    others: str | None = None,
    keep: bool = False,
) -> pd.DataFrame:
    """Keep the events of some types that meet a condition, and name them.

    The condition is an expression such as ``"1 <= trial <= 4"``,
    ``"onset < 1800 and number <= 10"`` or ``'after("pel") <= 3'``. It
    reads, for each event of ``types``:

    - every column of the events, such as ``trial`` of the events file;
    - ``onset``: seconds from the start of its recording;
    - ``duration``: in seconds;
    - ``number``: 1 for the first event of its type in its recording,
      by onset; ``count``: the events of its type in its recording;
    - the names of its recording, such as ``subject`` and ``session``,
      as strings: ``session in ("3", "4")``;
    - ``after("pel")``: the seconds to the next ``pel`` of its recording
      (NaN, which meets no comparison, when none follows); ``before
      ("pel")``: the seconds since the last one; several types may be
      named, ``after("pel", "suc")``. An event of a named type does not
      find itself;
    - ``during("CS")``: whether the event falls within a ``CS`` of its
      recording, from its onset to its onset plus its duration.

    It may combine them with ``and``, ``or``, ``not`` (or ``&``, ``|``,
    ``~``), comparisons (chained ones too), ``in`` and ``not in`` a list
    of values, and ``+ - * /``. Nothing in it is run as Python code.

    Args:
        events: An events frame (see ``check_events``).
        types: The event types whose events are tested: one name or
            several. The events of other types stay as they are.
        where: The condition.
        name: The new type of the events that meet it; None keeps
            their type.
        others: The new type of the events of ``types`` that do not
            meet it; None leaves them out.
        keep: Whether the events of ``types`` also stay as they are, the
            events found added as new types: ``name`` is then needed.

    Returns:
        The events, as an events frame sorted by its index, as
        ``find_events`` returns them with ``concatenate_as``.

    Raises:
        ValueError: If ``events`` is not an events frame, ``types`` is
            empty, ``where`` does not read or reads a name it does not
            know, does not give True or False, or ``keep`` is True
            without ``name`` or with a new name that is one of
            ``types``.
    """
    check_events(events)
    types = [types] if isinstance(types, str) else list(types)
    if not types:
        raise ValueError("types must name at least one event type")
    if keep and name is None:
        raise ValueError("keep=True adds the events found as a new type: give name")
    if keep and (name in types or others in types):
        raise ValueError(
            f"with keep=True the new types must not be one of types {types}, or "
            "their events would be repeated"
        )
    condition = _Condition(where)
    ids = events.index.get_level_values("event_id")
    of_types = np.asarray(ids.isin(types))
    if not of_types.any():
        # a condition that cannot be read is still refused
        condition.calls()
        return events.sort_index()
    rows, columns, calls = _condition_inputs(events, of_types, condition)
    meets = condition.evaluate(columns, calls)
    if meets.shape != (len(rows),):
        meets = np.broadcast_to(meets, (len(rows),)).copy()
    found = np.zeros(len(events), dtype=bool)
    found[rows[meets]] = True
    missed = of_types & ~found

    def named(mask, new):
        part = events.loc[mask].reset_index("event_id")
        part["event_id"] = new
        return part.set_index("event_id", append=True).reorder_levels(events.index.names)

    parts = [events.loc[~of_types]]
    if keep:
        parts += [events.loc[of_types], named(found, name)]
        if others is not None:
            parts.append(named(missed, others))
    else:
        parts.append(events.loc[found] if name is None else named(found, name))
        if others is not None:
            parts.append(named(missed, others))
    return pd.concat(parts).sort_index()


def event_ends(
    events: pd.DataFrame,
    types: str | Iterable[str],
    name: str,
    *,
    keep: bool = True,
) -> pd.DataFrame:
    """A new event type at the end of each event of some types: its onset
    plus its duration, such as ``CS_off`` at the end of each ``CS``.

    Each new event has the columns of the event it ends, and a duration
    of 0. An event whose duration is NaN has no end, and one warning
    gives their number.

    Args:
        events: An events frame (see ``check_events``).
        types: The event types whose ends are found: one name or
            several.
        name: The type of the new events.
        keep: Whether the events of ``types`` stay; False replaces them
            by their ends.

    Returns:
        The events with the new ones, as an events frame sorted by its
        index.

    Raises:
        ValueError: If ``events`` is not an events frame or has no
            ``duration``, ``types`` is empty, or ``name`` is one of
            ``types`` while ``keep`` is True.
    """
    check_events(events)
    types = [types] if isinstance(types, str) else list(types)
    if not types:
        raise ValueError("types must name at least one event type")
    if keep and name in types:
        raise ValueError(
            f"name {name!r} is one of types, so the events and their ends would share "
            "a type; give another name, or keep=False"
        )
    if "duration" not in events.columns:
        raise ValueError("events has no column duration, so its events have no end")
    of_types = np.asarray(events.index.get_level_values("event_id").isin(types))
    durations = events["duration"].to_numpy(dtype=float)
    no_end = of_types & np.isnan(durations)
    if no_end.any():
        logger.warning(f"{int(no_end.sum())} events of {types} have no duration and no end")
    ends = events.loc[of_types & ~no_end].reset_index(["onset", "event_id"])
    ends["onset"] = ends["onset"] + pd.to_timedelta(ends["duration"], unit="s")
    ends["duration"] = 0.0
    ends["event_id"] = name
    ends = ends.set_index(["onset", "event_id"], append=bool(_recording_names(events)))
    ends = ends.reorder_levels(events.index.names)
    rest = events if keep else events.loc[~of_types]
    return pd.concat([rest, ends]).sort_index()


# Two onsets closer than this name one event
_ONSET_TOLERANCE_S = 1e-6


def _recording_key(value) -> tuple:
    """A recording as the tuple of the values of its names."""
    if hasattr(value, "__dataclass_fields__"):
        from dataclasses import astuple

        return astuple(value)
    if isinstance(value, str):
        return (value,)
    return tuple(value) if value is not None else ()


def leave_out_events(
    events: pd.DataFrame,
    picks: Iterable,
    *,
    missing: Literal["raise", "warn", "ignore"] = "raise",
) -> pd.DataFrame:
    """Leave out events picked one by one, by their recording, type and
    onset, such as the presses of a stuck lever.

    Args:
        events: An events frame (see ``check_events``).
        picks: Each ``(recording, event_id, onsets)``, or ``(recording,
            event_id, onsets, reason)``: the recording as the tuple of
            the values of its names in the order of the index of
            ``events`` (``()`` for events of one recording without
            names), the type, and the onsets in seconds, one number or
            several. The reason is not read; it says why. Every event of
            that type in that recording within a microsecond of an
            onset is left out.
        missing: What an onset that matches no event does: ``"raise"``
            a ValueError that names it (so that a changed events file
            does not leave out another event unseen), ``"warn"`` once, or
            ``"ignore"``.

    Returns:
        The events without those picked, sorted by their index.

    Raises:
        ValueError: If ``events`` is not an events frame, a pick does
            not have its form, or, with ``missing="raise"``, an onset
            matches no event.
    """
    check_events(events)
    if missing not in ("raise", "warn", "ignore"):
        raise ValueError(f"missing must be 'raise', 'warn' or 'ignore', not {missing!r}")
    names = _recording_names(events)
    onsets = _seconds_of(events.index.get_level_values("onset"))
    ids = np.asarray(events.index.get_level_values("event_id"), dtype=object)
    if names:
        keys = pd.MultiIndex.from_arrays([events.index.get_level_values(n) for n in names])
        position = {}
        for i, key in enumerate(keys):
            position.setdefault(key if isinstance(key, tuple) else (key,), []).append(i)
    else:
        position = {(): list(range(len(events)))}
    drop = np.zeros(len(events), dtype=bool)
    unmatched = []
    for pick in picks:
        if not isinstance(pick, (tuple, list)) or len(pick) not in (3, 4):
            raise ValueError(
                f"A pick is (recording, event_id, onsets) or (recording, event_id, onsets, "
                f"reason), not {pick!r}"
            )
        recording, event_id, times = pick[:3]
        recording = _recording_key(recording)
        if len(recording) != len(names):
            raise ValueError(
                f"The recording of a pick names {len(recording)} values, and the "
                f"recordings of events {len(names)} ({names}): {pick!r}"
            )
        times = np.atleast_1d(np.asarray(times, dtype=float))
        rows = np.asarray(position.get(recording, []), dtype=int)
        rows = rows[ids[rows] == event_id] if len(rows) else rows
        for t in times:
            hit = rows[np.abs(onsets[rows] - t) <= _ONSET_TOLERANCE_S] if len(rows) else rows
            if len(hit) == 0:
                unmatched.append((recording, event_id, float(t)))
            drop[hit] = True
    if unmatched and missing != "ignore":
        shown = "; ".join(
            f"{'/'.join(map(str, r)) or 'the recording'} {e} at {t:.6g} s"
            for r, e, t in unmatched[:5]
        )
        more = f" and {len(unmatched) - 5} more" if len(unmatched) > 5 else ""
        text = (
            f"{len(unmatched)} picked events are not in the events: {shown}{more}. An "
            "events file may have changed since they were picked"
        )
        if missing == "raise":
            raise ValueError(text)
        logger.warning(text)
    return events.loc[~drop].sort_index()


def leave_out_stretches(
    frame: pd.DataFrame | pd.Series,
    stretches: Iterable = (),
    *,
    keep: Tuple[float | None, float | None] | None = None,
) -> pd.DataFrame | pd.Series:
    """Leave out stretches of time, of events or of data.

    Events (a frame indexed by ``onset``) in a stretch are left out;
    samples of data (indexed by ``time``) in a stretch become NaN, as
    rejected samples are, so that neither the traces nor the templates
    use them.

    Args:
        frame: An events frame (see ``check_events``), or data indexed
            by the recording levels and ``time``, such as
            ``Derivative.dff(signal)``.
        stretches: Each ``(recording, start, end)`` or ``(recording,
            start, end, reason)``: the recording as the tuple of the
            values of its names, in the order of the index of ``frame``,
            or None for every recording; start and end in seconds, the
            start in the stretch and the end not. The reason is not
            read.
        keep: ``(start, end)`` in seconds: what lies outside it in
            every recording is left out too. Either end may be None.

    Returns:
        The frame without the events of the stretches, or with the
        samples of the stretches NaN.

    Raises:
        ValueError: If the frame has neither ``onset`` nor ``time``, or a
            stretch does not have its form.
    """
    names_in = list(frame.index.names)
    level = "onset" if "onset" in names_in else "time" if "time" in names_in else None
    if level is None:
        raise ValueError("leave_out_stretches takes events (with onset) or data (with time)")
    names = [n for n in names_in if n not in ("onset", "event_id", "time")]
    seconds = _seconds_of(frame.index.get_level_values(level))
    out = np.zeros(len(frame), dtype=bool)
    if keep is not None:
        start, end = keep
        if start is not None:
            out |= seconds < float(start)
        if end is not None:
            out |= seconds >= float(end)
    if names:
        keys = pd.MultiIndex.from_arrays([frame.index.get_level_values(n) for n in names])
    for stretch in stretches:
        if not isinstance(stretch, (tuple, list)) or len(stretch) not in (3, 4):
            raise ValueError(
                f"A stretch is (recording, start, end) or (recording, start, end, reason), "
                f"not {stretch!r}"
            )
        recording, start, end = stretch[:3]
        inside = (seconds >= float(start)) & (seconds < float(end))
        if recording is not None:
            recording = _recording_key(recording)
            if len(recording) != len(names):
                raise ValueError(
                    f"The recording of a stretch names {len(recording)} values, and the "
                    f"recordings of the frame {len(names)} ({names}): {stretch!r}"
                )
            if names:
                inside &= np.asarray(keys.isin([recording]))
        out |= inside
    if not out.any():
        return frame
    if level == "onset":
        return frame.loc[~out]
    return frame.mask(pd.Series(out, index=frame.index) if isinstance(frame, pd.Series)
                      else np.broadcast_to(out[:, None], frame.shape))


def _find_events_columns(
    events: pd.DataFrame,
    reference,
    source,
    reject,
    direction,
    allow_exact_matches,
    tolerance,
    concatenate_as,
    add_inverse_as,
    bins,
    labels,
) -> pd.DataFrame:
    """``find_events`` for events that have ``event_id`` as a column.

    Returns the result with ``event_id`` as a column, sorted by the
    recording levels and ``onset``.
    """
    reference = _as_event_list(reference)
    source = _as_event_list(source)
    reject = _as_event_list(reject)
    if len(events.index.names) > 1:
        index_cols = [
            n for n in events.index.names if n in (set(events.index.names) - {"onset"})
        ]
        new_events = _find_events_by_recording(
            events,
            index_cols,
            reference=reference,
            source=source,
            reject=reject,
            direction=direction,
            allow_exact_matches=allow_exact_matches,
            tolerance=tolerance,
            include_latency=bins is not None,
        )
    else:
        new_events = _find_events(
            events,
            reference=reference,
            source=source,
            reject=reject,
            direction=direction,
            allow_exact_matches=allow_exact_matches,
            tolerance=tolerance,
            include_latency=bins is not None,
        )
    if not isinstance(new_events, pd.DataFrame):
        new_events = new_events.to_frame()
    # Index is unsortable for some reason, so reset and sort
    column_order = new_events.index.names
    new_events = new_events.reset_index().set_index(column_order).sort_index()
    if concatenate_as is None and bins is None:
        return new_events

    if bins is not None:
        # Ignore concatenate_as if bins is set
        if isinstance(bins, (int, np.integer)):
            n_bins = int(bins)
        elif isinstance(bins, pd.IntervalIndex):
            n_bins = len(bins)
        else:
            bins = list(bins)
            n_bins = len(bins) - 1
        if labels is None:
            if pd.api.types.is_numeric_dtype(events["event_id"]):
                labels = list(range(n_bins))
            else:
                labels = [str(i) for i in range(n_bins)]
        elif not isinstance(labels, bool):
            labels = list(labels)
        if new_events.empty:
            new_events = new_events.copy()
            new_events["event_id"] = pd.Series(dtype=events["event_id"].dtype, index=new_events.index)
        else:
            new_events["event_id"] = pd.cut(
                new_events.latency / pd.to_timedelta("1s"),
                bins=bins,
                labels=labels,
            )
            new_events = new_events.dropna(subset=["event_id"])
        if new_events.empty:
            all_events = events.copy()
        else:
            all_events = pd.concat(
                [events, new_events[["duration", "event_id"]]]
            ).sort_index()
    else:
        new_events["event_id"] = concatenate_as
        all_events = pd.concat([events, new_events]).sort_index()
    if add_inverse_as is not None:
        non_events = (
            events.loc[events["event_id"].isin(reference), ["duration"]]
            .merge(
                new_events.loc[:, []],
                how="left",
                left_index=True,
                right_index=True,
                indicator=True,
            )
            .query('_merge == "left_only"')
            .loc[:, ["duration"]]
        )
        non_events = non_events.loc[~non_events.index.duplicated(keep="first")]
        non_events["event_id"] = add_inverse_as
        all_events = pd.concat([all_events, non_events])
    # Index is unsortable for some reason, so reset and sort
    column_order = all_events.index.names
    return all_events.reset_index().set_index(column_order).sort_index()


def _matching_samples(data: pd.DataFrame, events: pd.DataFrame, fs: float) -> np.ndarray:
    """Row of ``data`` nearest the onset of each event.

    Args:
        data: Samples of one recording, indexed by ``time`` as Timedelta.
        events: Events whose index has a level ``onset`` as Timedelta.
        fs: The sampling rate of ``data`` in Hz.

    Returns:
        One row number of ``data`` per event, -1 for an event with no
        sample within half a sample (``0.5 / fs`` seconds) of its onset.
    """
    tolerance = pd.to_timedelta(0.5 / fs, unit="s")
    return data.index.get_level_values("time").get_indexer(
        events.index.get_level_values("onset"), method="nearest", tolerance=tolerance
    )


def _empty_erts(data: pd.DataFrame, *leading: pd.Index) -> pd.DataFrame:
    """Event-related transients without rows.

    Args:
        data: The data the traces would be cut from; its columns and
            their dtypes are those of the result.
        leading: One index per index level that precedes ``time`` and
            ``offset`` in the result. Its name and dtype are used.

    Returns:
        A frame without rows, with the columns of ``data`` and the index
        levels of ``leading`` followed by ``time`` and ``offset``.
    """
    levels = [index[:0] for index in leading]
    levels.append(data.index.get_level_values("time")[:0])
    levels.append(pd.Index([], dtype="int64", name="offset"))
    empty = data.iloc[:0].copy()
    empty.index = pd.MultiIndex.from_arrays(
        levels, names=[*(index.name for index in leading), "time", "offset"]
    )
    return empty


def fixed_window_erts(
    data: pd.DataFrame,
    events: pd.DataFrame,
    window: Tuple[float, float],
    method: Literal["baseline", "z"] | None = None,
    baseline_window: Tuple[float, float] | None = None,
    *,
    fs: float,
) -> pd.DataFrame:
    """Event-related transients of one recording, one window for all events.

    The trace of an event is the stretch of ``data`` from ``window[0]``
    to ``window[1]`` around the sample nearest its onset. An event with
    no data sample within half a sample of its onset gets no trace, and
    one warning gives the number of such events.

    Args:
        data: Samples of one recording, indexed by ``time`` as Timedelta.
        events: The events of the recording. Their index has a level
            ``onset`` as Timedelta.
        window: ``(start, end)`` of a trace relative to the matched
            sample, in seconds. Both ends are part of the trace.
        method: None, ``"baseline"`` (the mean of the data within
            ``baseline_window`` is subtracted from the trace) or ``"z"``
            (the trace is then also divided by the standard deviation of
            the data within ``baseline_window``).
        baseline_window: ``(start, end)`` relative to the matched sample,
            in seconds. It is needed with ``method`` and ignored
            without.
        fs: The sampling rate of ``data`` in Hz. It has no default, and
            ``data.attrs`` is not read.

    Returns:
        DataFrame with the columns of ``data``, indexed by the index
        levels of ``events``, then ``time`` and ``offset``, the number of
        samples from the matched sample. Only events with a data sample
        have rows. If none has one, or ``events`` has no rows, the frame
        has no rows and the same columns and index levels.

    Raises:
        ValueError: If ``method`` is given without ``baseline_window``.
        TypeError: If ``fs`` is not given.
    """
    fs = _checked_fs(fs)
    if method is not None and baseline_window is None:
        raise ValueError("If method is set, baseline_window must also be set")
    if method is None and baseline_window is not None:
        logger.warning(
            "baseline_window is set but method is None, ignoring baseline_window"
        )
    half_sample = 0.5 / fs
    time_index = _matching_samples(data, events, fs)
    window_times = pd.to_timedelta(np.array(window), unit="s")
    erts = []
    matched = []
    for i, ti in enumerate(time_index):
        if ti < 0:
            # get_indexer gives -1 when no sample lies within the tolerance
            logger.debug(
                f"Event at time {events.index.get_level_values('onset')[i]}"
                f" has no data sample within {half_sample:g} s, skipping"
            )
            continue
        ert = data.loc[
            data.index[ti] + window_times[0] : data.index[ti] + window_times[1]
        ].copy()
        if method is not None and baseline_window is not None:
            baseline_window_times = pd.to_timedelta(np.array(baseline_window), unit="s")
            base = data.loc[
                data.index[ti]
                + baseline_window_times[0] : data.index[ti]
                + baseline_window_times[1]
            ]
            ert = ert - base.mean()
            if method == "z":
                ert = ert / base.std()
        ert["offset"] = (
            (index_seconds(ert.index - data.index[ti]) * fs)
            .round()
            .astype(int)
        )
        ert = ert.set_index("offset", append=True)
        erts.append(ert)
        matched.append(i)
    unmatched = len(time_index) - len(matched)
    if unmatched:
        logger.warning(
            f"{unmatched} of {len(time_index)} events have no data sample within "
            f"half a sample ({half_sample:g} s) of their onset and get no trace"
        )
    if not erts:
        return _empty_erts(
            data, *(events.index.get_level_values(i) for i in range(events.index.nlevels))
        )
    return pd.concat(erts, keys=events.index[matched])


def per_event_erts(
    data: pd.DataFrame,
    events: pd.DataFrame,
    window: Dict[str, Tuple[float, float]] | Tuple[float, float],
    method: Literal["baseline", "z"] | None = None,
    baseline_window: Dict[str, Tuple[float, float]] | Tuple[float, float] | None = None,
    *,
    fs: float,
) -> pd.DataFrame:
    """Event-related transients of one recording, one window per event type.

    ``fixed_window_erts`` is called for the events of each type. A type
    without a window is skipped with a warning. So is a type of which no
    event has a data sample within half a sample of its onset; the
    warning names the type.

    Args:
        data: Samples of one recording, indexed by ``time`` as Timedelta.
        events: The events of the recording, as an events frame: indexed
            by ``onset`` as Timedelta and ``event_id`` (see
            ``check_events``).
        window: ``(start, end)`` of a trace for each event type, relative
            to the matched sample, in seconds; or one ``(start, end)``
            for every type.
        method: As in ``fixed_window_erts``.
        baseline_window: ``(start, end)`` for each event type, relative
            to the matched sample, in seconds; or one ``(start, end)``
            for every type. It is needed with ``method``.
        fs: The sampling rate of ``data`` in Hz. It has no default, and
            ``data.attrs`` is not read.

    Returns:
        DataFrame with the columns of ``data``, indexed by the index
        levels of ``events``, then ``time`` and ``offset``, as
        ``fixed_window_erts`` returns it, and sorted by that index.
        Types that are skipped have no rows. If every type is skipped,
        the frame has no rows and the same columns and index levels.

    Raises:
        ValueError: If ``events`` is not an events frame, or ``method``
            and a dict ``baseline_window`` are given and an event type
            with a window has no baseline window.
        TypeError: If ``fs`` is not given.
    """
    fs = _checked_fs(fs)
    check_events(events)
    event_ids = events.index.get_level_values("event_id")
    parts = []
    for event in event_ids.unique():
        ev = events.loc[event_ids == event]
        if isinstance(window, Mapping) and event not in window:
            logger.warning(f"Missing window for event {event}, skipping")
            continue
        event_window = window[event] if isinstance(window, Mapping) else window
        options = {}
        if method is not None and baseline_window is not None:
            if isinstance(baseline_window, Mapping):
                if event not in baseline_window:
                    raise ValueError(
                        f"Event {event} not found in baseline_window dictionary, must provide a baseline_window for each event"
                    )
                event_baseline = baseline_window[event]
            else:
                event_baseline = baseline_window
            options = {"method": method, "baseline_window": event_baseline}
        if not (_matching_samples(data, ev, fs) >= 0).any():
            logger.warning(
                f"None of the {len(ev)} events of type {event} has a data sample "
                f"within half a sample ({0.5 / fs:g} s) of its onset, "
                "skipping the type"
            )
            continue
        parts.append(fixed_window_erts(data, ev, window=event_window, fs=fs, **options))
    if not parts:
        return _empty_erts(data, *_levels(events))
    return pd.concat(parts).sort_index()


def _levels(events: pd.DataFrame, names: Iterable[str] | None = None) -> list:
    """The index levels of ``events`` (or those of ``names``), one Index each."""
    if names is None:
        names = events.index.names
    return [events.index.get_level_values(name) for name in names]


def extract_erts(
    data: pd.DataFrame | pd.Series,
    events: pd.DataFrame,
    window: Tuple[float, float] | Dict[str, Tuple[float, float]],
    method: Literal["baseline", "z"] | None = None,
    baseline_window: Tuple[float, float] | Dict[str, Tuple[float, float]] | None = None,
    *,
    progress=None,
    fs: float,
) -> pd.DataFrame:
    """Event-related transients (ERTs) of one recording or of several.

    The traces of each recording of ``data`` are cut around its events:
    with one window for all events (``fixed_window_erts``) or with one
    window per event type (``per_event_erts``).

    Args:
        data: Samples indexed by the recording levels (none for one
            recording) and then by ``time`` as Timedelta. A Series, such
            as ``Derivative.dff(signal)``, is taken as a frame of one
            column (``Series.to_frame()``), as ``build_templates`` takes
            it.
        events: An events frame: indexed by the same recording levels,
            ``onset`` as Timedelta and ``event_id`` (see
            ``check_events``).
        window: ``(start, end)`` of a trace relative to the matched
            sample, in seconds; or one such pair per event type, in a
            dict keyed by ``event_id``. With a dict, the events of a type
            without a window get no trace, and a warning names the type.
        method: None, ``"baseline"`` or ``"z"``, as in
            ``fixed_window_erts``.
        baseline_window: ``(start, end)`` in seconds for every type, or
            one pair per event type in a dict keyed by ``event_id``;
            either goes with either form of ``window``. It is needed
            with ``method``, and with a dict, for every type that has a
            window.
        progress: None, or a function called as ``progress(done,
            total, recording)`` after each recording: ``done`` recordings
            of ``total``, and ``recording`` the tuple of the values of its
            recording levels (``()`` for data without any). An exception
            that it raises ends the call. None shows a ``tqdm`` bar for
            several recordings.
        fs: The sampling rate of ``data`` in Hz, the same for every
            recording. It has no default, and ``data.attrs`` is not
            read.

    Returns:
        DataFrame with the columns of ``data``, indexed by the recording
        levels, the other index levels of ``events`` (``onset``,
        ``event_id``), ``time`` and ``offset``, the number of samples
        from the matched sample. Both kinds of window give this layout.
        For several recordings the rows are sorted by the index. A
        recording without events, or without an event that has a data
        sample, has no rows. If no recording has a trace, the frame has
        no rows and the same columns and index levels.

    Raises:
        ValueError: If ``data`` has no level ``time``, ``events`` is not
            an events frame, the recording levels of the two differ, or
            ``method`` is given without ``baseline_window``.
        TypeError: If ``fs`` is not given.
        RuntimeError: If the traces of one of several recordings cannot
            be cut. The message names the recording, and the original
            error is the cause (``__cause__``). The call stops at the
            first such recording.
    """
    fs = _checked_fs(fs)
    progress = _checked_progress(progress)
    if isinstance(data, pd.Series):
        data = data.to_frame()
    if "time" not in data.index.names:
        raise ValueError("Data index must contain a 'time' column")
    check_events(events)
    id_names = [name for name in data.index.names if name != "time"]
    if set(id_names) != set(events.index.names) - {"onset", "event_id"}:
        raise ValueError(
            "Data and events must have the same grouping columns in their index"
        )
    if method is not None and baseline_window is None:
        raise ValueError("If method is set, baseline_window must also be set")
    event_names = [name for name in events.index.names if name not in id_names]

    def traces(d, ev):
        if isinstance(window, Mapping) or isinstance(baseline_window, Mapping):
            return per_event_erts(
                d, ev, window=window, method=method, baseline_window=baseline_window, fs=fs
            )
        return fixed_window_erts(
            d, ev, window=window, method=method, baseline_window=baseline_window, fs=fs
        )

    if not id_names:
        # One recording without recording levels
        if data.empty or events.empty:
            erts = _empty_erts(data, *_levels(events))
        else:
            erts = traces(data, events)
        if progress is not None:
            progress(1, 1, ())
        return erts
    if data.empty:
        return _empty_erts(data, *_levels(data, id_names), *_levels(events, event_names))
    # Several recordings: the traces of each, one below the other
    by = id_names if len(id_names) > 1 else id_names[0]
    recording_events = {
        (key if isinstance(key, tuple) else (key,)): ev.droplevel(id_names)
        for key, ev in events.groupby(level=by, sort=False)
    }
    no_events = events.iloc[:0].droplevel(id_names)
    ert_dfs = {}
    groups = data.groupby(level=by, sort=True)
    total = groups.ngroups
    pbar = tqdm(groups, total=total) if progress is None else None
    for done, (key, d) in enumerate(groups if pbar is None else pbar, start=1):
        key = key if isinstance(key, tuple) else (key,)
        if pbar is not None:
            pbar.set_description(f"Extracting ERTs for session {key}")
        d = d.droplevel(id_names)
        try:
            # a recording without events has no rows
            ert_dfs[key] = traces(d, recording_events.get(key, no_events))
        except Exception as error:
            recording = ", ".join(
                f"{name}={value!r}" for name, value in zip(id_names, key)
            )
            raise RuntimeError(
                f"extract_erts failed for the recording {recording}: "
                f"{type(error).__name__}: {error}"
            ) from error
        if progress is not None:
            progress(done, total, key)
    return pd.concat(ert_dfs, axis=0, names=id_names).sort_index()


def mean_erts(
    erts: pd.DataFrame | pd.Series,
    unit: str | Iterable[str] | None = "subject",
    by: str | Iterable[str] = (),
) -> pd.DataFrame:
    """The mean event-related transient of each event type, with its spread
    across units, in each group.

    The traces of each unit (each subject, say) are averaged first, over
    all of its events of a type in a group; then the means of the units
    are averaged, so that each unit counts once whatever its number of
    events. For example ``mean_erts(erts, unit="subject",
    by="session")`` gives, for each session and event type, the mean of
    the subject means and their spread across the subjects.

    Args:
        erts: The traces, as ``extract_erts`` returns them, of one
            column (a Series is taken as one column).
        unit: The recording levels whose values make a unit: one name,
            such as ``"subject"``, or several (all the recording levels
            make each recording a unit). None makes each event a unit:
            the mean over the events, and their spread.
        by: The recording levels whose values make the groups, such as
            ``"session"`` or ``["task", "session"]``; none for one group.
            They are not levels of ``unit``.

    Returns:
        Indexed by the levels of ``by``, ``event_id`` and ``offset`` (the
        number of samples from the event, as in ``extract_erts``),
        sorted; the columns ``mean`` (the mean of the unit means),
        ``sd`` (their standard deviation, NaN for one unit), ``sem``
        (their standard error, ``sd`` over the square root of ``n``) and
        ``n`` (the number of units with a value at that offset). A unit
        whose traces have no value at an offset is not counted there.

    Raises:
        ValueError: If ``erts`` has more than one column, a level of
            ``unit`` or ``by`` is not one of its recording levels, or one
            level is in both.
    """
    if isinstance(erts, pd.DataFrame):
        if erts.shape[1] != 1:
            raise ValueError(
                f"erts must have one column, not {list(erts.columns)}: "
                "select one, as erts[[column]]"
            )
        values = erts.iloc[:, 0]
    else:
        values = erts
    for level in ("event_id", "offset"):
        if level not in values.index.names:
            raise ValueError(
                f"erts must be indexed as extract_erts returns them, with {level!r}"
            )
    recording = [
        n for n in values.index.names if n not in ("onset", "event_id", "time", "offset")
    ]

    def names(value, what) -> list:
        value = [] if value is None else [value] if isinstance(value, str) else list(value)
        wrong = [n for n in value if n not in recording]
        if wrong:
            raise ValueError(
                f"{what} must name recording levels of erts ({recording}), not {wrong}"
            )
        return value

    by = names(by, "by")
    unit = None if unit is None else names(unit, "unit")
    if unit is not None and set(unit) & set(by):
        raise ValueError(f"{sorted(set(unit) & set(by))} cannot be in both unit and by")
    keys = [*by, "event_id", "offset"]
    if unit is not None:
        values = values.groupby(level=[*by, *unit, "event_id", "offset"], dropna=False).mean()
    grouped = values.groupby(level=keys, dropna=False)
    summary = pd.DataFrame(
        {"mean": grouped.mean(), "sd": grouped.std(), "n": grouped.count()}
    )
    summary["sem"] = summary["sd"] / np.sqrt(summary["n"])
    return summary[["mean", "sd", "sem", "n"]].sort_index()
