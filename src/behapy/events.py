from __future__ import annotations

import logging
from typing import Dict, Iterable, Literal, Mapping, Tuple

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
    reference = [reference] if isinstance(reference, str) else reference
    source = [source] if isinstance(source, str) else source
    reject = reject + source
    if len(events.index.names) > 1:
        index_cols = [
            n for n in events.index.names if n in (set(events.index.names) - {"onset"})
        ]
        _events = events.droplevel(index_cols)
    else:
        _events = events
    rdf = (
        _events.query(f"event_id.isin({reference})")
        .reset_index()
        .set_index("onset", drop=False)
    )
    tdf = (
        _events.query(f"event_id.isin({reject})")
        .loc[:, ["event_id"]]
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
        .dropna()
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

    # I'm sure this can be done in a quicker and neater way
    df2 = (
        df.set_index("onset")
        .groupby("onset", group_keys=False)
        .apply(lambda x: x.loc[x.latency == x.latency.min()])
    )
    # Add the group keys back
    if df2.empty:
        return _nothing_found(_events, include_latency)
    if include_latency:
        return df2.loc[df2.source_event_id.isin(source), ["duration", "latency"]]
    return df2.loc[df2.source_event_id.isin(source), ["duration"]]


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
    if len(events.index.names) > 1:
        index_cols = [
            n for n in events.index.names if n in (set(events.index.names) - {"onset"})
        ]
        groups = events.groupby(index_cols)
        new_events = groups.apply(
            _find_events,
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
        if labels is None:
            labels = list(str(range(len(bins) - 1)))
        new_events["event_id"] = pd.cut(
            new_events.latency / pd.to_timedelta("1s"),
            bins=bins,
            labels=labels,
        )
        all_events = pd.concat(
            [events, new_events[["duration", "event_id"]]]
        ).sort_index()
    else:
        new_events["event_id"] = concatenate_as
        all_events = pd.concat([events, new_events]).sort_index()
    if add_inverse_as is not None:
        non_events = (
            events.loc[events["event_id"] == reference, ["duration"]]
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
    """Event-related traces without rows.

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
    """Event-related traces of one recording, one window for all events.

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
    """Event-related traces of one recording, one window per event type.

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
    """Event-related traces of one recording or of several.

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
    """The mean event-related trace of each event type, with its spread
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
