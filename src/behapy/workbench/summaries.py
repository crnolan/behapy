"""What the views of event extraction show, as frames.

The desktop app draws these; they are plain pandas, so a script can
make the same summaries of the tables of a recipe or of a saved
analysis.

- ``event_counts``: the events per recording and event type.
- ``ert_summary``: the mean of the event-related transients per event type
  and offset, with their spread across events or across the means of
  units (subjects, say), in each group of a recording level
  (``behapy.events.mean_erts``).
- ``ert_matrix``: the traces of one event type, one row per event.
- ``ert_recording_means``: the mean trace of one event type per
  recording; ``ert_unit_means`` per recording or per value of some
  recording levels, sorted by the levels chosen.
- ``only_recordings``: the rows of the recordings that have some values
  of their levels (some sessions, say).
- ``template_curves``: the templates of one event type, one row per
  recording or group.
- ``template_top``: per event type, the template of all recordings, or
  the mean and standard error of the templates of the recordings or
  groups.
- ``template_panels``: the templates of one event type at each level of
  the fit, from the groups of the top level down to the recordings,
  each with the group it belongs to in the level above.
- ``template_fit``: the fit of the templates, or of the scales of the
  events, on the trace of one recording.
- ``relative_onsets``: for each event, where the other events of its
  recording fall around it.
- ``window_overlaps``: for each event type, the share of its events
  whose window holds an event of each type, and how many such events a
  window holds on average.

An offset of ``extract_erts`` is a number of samples; these give it in
seconds, as ``offset_s``, which needs the sampling rate.
"""

from __future__ import annotations

import re
from dataclasses import astuple, dataclass

import numpy as np
import pandas as pd

from behapy.dataset import RecordingId
from behapy.events import check_events, mean_erts

__all__ = [
    "ert_matrix",
    "ert_recording_means",
    "ert_summary",
    "ert_unit_means",
    "event_counts",
    "only_recordings",
    "relative_onsets",
    "LevelMeans",
    "TemplatePanel",
    "group_template_tables",
    "level_facets",
    "level_means",
    "level_order",
    "template_curves",
    "template_fit",
    "template_panels",
    "template_top",
    "window_overlaps",
]

LEVELS = list(RecordingId.LEVELS)


def event_counts(events: pd.DataFrame) -> pd.DataFrame:
    """The number of events of each type in each recording.

    Args:
        events: An events frame, indexed by the recording levels,
            ``onset`` and ``event_id``.

    Returns:
        One row per recording that has events, indexed by the recording
        levels, and one column per event type (columns named
        ``event_id``), sorted; 0 where a recording has no event of a
        type.
    """
    if len(events) == 0:
        index = pd.MultiIndex.from_tuples([], names=LEVELS)
        return pd.DataFrame(index=index, columns=pd.Index([], name="event_id"), dtype=int)
    counts = events.groupby(level=[*LEVELS, "event_id"]).size()
    return counts.unstack("event_id", fill_value=0).sort_index(axis=0).sort_index(axis=1)


def _traces(erts: pd.DataFrame) -> pd.Series:
    """The values of the traces: the one column of ``extract_erts``."""
    if erts.shape[1] != 1:
        raise ValueError(
            f"The traces of extract_erts have one column, not {list(erts.columns)}."
        )
    return erts.iloc[:, 0]


def _seconds(index: pd.Index, fs: float) -> pd.Index:
    return pd.Index(np.asarray(index, dtype=float) / fs, name="offset_s")


def ert_summary(erts: pd.DataFrame, fs: float, unit=None, by=()) -> pd.DataFrame:
    """The mean trace of each event type, with its spread, in each group.

    Args:
        erts: The traces, as ``extract_erts`` returns them.
        fs: The sampling rate of the traces in Hz.
        unit: As in ``behapy.events.mean_erts``: the recording levels
            whose values make a unit, whose traces are averaged before
            the units are; None (the default) makes each event a unit.
        by: As in ``mean_erts``: the recording levels whose values make
            the groups; none for one group.

    Returns:
        Indexed by the levels of ``by``, ``event_id`` and ``offset_s``
        (the offset in seconds), sorted; the columns ``mean``, ``sd``
        and ``sem`` (the standard deviation and the standard error of
        the means of the units, or of the events, NaN for one) and
        ``n`` (the number of units, or of events, with a value there).
    """
    summary = mean_erts(_traces(erts), unit=unit, by=by)
    names = summary.index.names
    arrays = [summary.index.get_level_values(n) for n in names[:-1]]
    summary.index = pd.MultiIndex.from_arrays(
        [*arrays, _seconds(summary.index.get_level_values("offset"), fs)]
    )
    return summary


def _of_type(erts: pd.DataFrame, event_type: str) -> pd.Series:
    values = _traces(erts)
    types = values.index.get_level_values("event_id")
    if event_type not in set(types):
        raise KeyError(f"The traces have no event of type {event_type!r}.")
    return values[types == event_type].droplevel(["event_id", "time"])


def ert_matrix(erts: pd.DataFrame, event_type: str, fs: float) -> pd.DataFrame:
    """The traces of one event type, one row per event.

    Args:
        erts: The traces, as ``extract_erts`` returns them.
        event_type: The event type.
        fs: The sampling rate of the traces in Hz.

    Returns:
        One row per event, indexed by the recording levels, ``onset`` and
        ``n`` (which tells apart events of the type at the same onset),
        in the order of the traces; one column per offset in seconds
        (named ``offset_s``). NaN where an event has no value.

    Raises:
        KeyError: If the traces have no event of the type.
    """
    values = _of_type(erts, event_type)
    keys = [*LEVELS, "onset"]
    n = values.groupby(level=[*keys, "offset"], sort=False).cumcount()
    values = values.set_axis(
        pd.MultiIndex.from_arrays(
            [values.index.get_level_values(k) for k in keys]
            + [n.to_numpy(), values.index.get_level_values("offset")],
            names=[*keys, "n", "offset"],
        )
    )
    matrix = values.unstack("offset").sort_index(axis=1)
    matrix.columns = _seconds(matrix.columns, fs)
    return matrix


def ert_recording_means(erts: pd.DataFrame, event_type: str, fs: float) -> pd.DataFrame:
    """The mean trace of one event type in each recording.

    Returns:
        One row per recording that has events of the type, indexed by
        the recording levels; one column per offset in seconds (named
        ``offset_s``).

    Raises:
        KeyError: If the traces have no event of the type.
    """
    values = _of_type(erts, event_type)
    means = values.groupby(level=[*LEVELS, "offset"]).mean().unstack("offset")
    means = means.sort_index(axis=1)
    means.columns = _seconds(means.columns, fs)
    return means


def template_curves(templates: pd.DataFrame | pd.Series, event_type: str) -> pd.DataFrame:
    """The templates of one event type, one row per recording or group.

    Args:
        templates: ``TemplateFit.templates``, or the frame of it that a
            recipe saves (one column, ``template``).
        event_type: The event type.

    Returns:
        One row per recording or group, indexed by the levels of the
        templates other than ``event_id`` and ``offset`` (a single row
        named ``"all"`` when all recordings share one template); one
        column per offset in seconds (named ``offset_s``).

    Raises:
        KeyError: If the templates have no event type of that name.
    """
    if isinstance(templates, pd.DataFrame):
        templates = templates.iloc[:, 0]
    types = templates.index.get_level_values("event_id")
    if event_type not in set(types):
        raise KeyError(f"The templates have no event type {event_type!r}.")
    of_type = templates[types == event_type].droplevel("event_id")
    if of_type.index.nlevels == 1:
        curves = of_type.to_frame("all").T
    else:
        curves = of_type.unstack("offset")
    curves = curves.sort_index(axis=1)
    curves.columns = pd.Index(np.asarray(curves.columns, dtype=float), name="offset_s")
    return curves


def group_template_tables(tables: dict) -> list:
    """The templates of the groups of a shrunk fit, in its tables.

    Args:
        tables: The tables of a ``TemplateRecipe``, or of a saved
            analysis of one.

    Returns:
        The tables ``group_templates_<k>`` in the order of k: the
        pooling levels from the recording upwards and then the groups,
        or the root without groups, as ``TemplateFit.group_templates``;
        empty for a fit that was not shrunk.
    """
    found = []
    for name in tables:
        match = re.fullmatch(r"group_templates_(\d+)", name)
        if match:
            found.append((int(match.group(1)), name))
    return [tables[name] for _, name in sorted(found)]


def _group_names(templates) -> list:
    """The levels of templates other than ``event_id`` and ``offset``."""
    return [name for name in templates.index.names if name not in ("event_id", "offset")]


def _types(templates) -> list:
    return sorted(set(templates.index.get_level_values("event_id")))


def template_top(tables: dict) -> pd.DataFrame:
    """What the templates of a fit are on top of the tree, per event type.

    With pooling ``"all"`` it is the template of all recordings, and
    with ``Shrink`` without groups the root, the template towards which
    those of the groups are pulled: one template, without an error.
    Otherwise the templates are those of the recordings or of the
    groups (of a ``Group``, or of a ``Shrink`` with groups), and it is
    their mean, with its standard error across them.

    Args:
        tables: The tables of a ``TemplateRecipe``, or of a saved
            analysis of one.

    Returns:
        Indexed by ``event_id`` and ``offset_s``, sorted; the columns
        ``mean``, ``sem`` (NaN for a single template, and where fewer
        than two templates have a value) and ``n``, the number of
        templates with a value.
    """
    groups = group_template_tables(tables)
    templates = groups[-1] if groups else tables["templates"]
    parts = {}
    for name in _types(templates):
        curves = template_curves(templates, name).to_numpy(dtype=float)
        n = np.isfinite(curves).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            total = np.nansum(curves, axis=0)
            mean = np.where(n > 0, total / np.maximum(n, 1), np.nan)
            deviation = np.where(np.isfinite(curves), curves - mean, 0.0)
            variance = (deviation ** 2).sum(axis=0) / np.maximum(n - 1, 1)
            sem = np.where(n > 1, np.sqrt(variance / np.maximum(n, 1)), np.nan)
        offsets = template_curves(templates, name).columns
        parts[name] = pd.DataFrame({"mean": mean, "sem": sem, "n": n}, index=offsets)
    if not parts:
        index = pd.MultiIndex.from_arrays(
            [np.array([], dtype=object), np.array([], dtype=float)], names=("event_id", "offset_s")
        )
        return pd.DataFrame({"mean": [], "sem": [], "n": np.array([], dtype=int)}, index=index)
    return pd.concat(parts, names=["event_id"]).sort_index()


@dataclass(frozen=True)
class TemplatePanel:
    """The templates of one event type at one level of a fit.

    Attributes:
        title: ``"recording"``, or the names of the levels of the groups
            joined by ``" × "``.
        curves: One row per recording or group, as ``template_curves``
            gives them.
        parents: For each row of ``curves``, the position of the row of
            the group it belongs to in the curves of the panel before;
            None in the first panel, whose templates belong to the top.
        names: The names of the levels of the rows of ``curves``: the
            recording levels in the panel of the recordings.
    """

    title: str
    curves: pd.DataFrame
    parents: list | None
    names: tuple = ()


def _key(value) -> tuple:
    return value if isinstance(value, tuple) else (value,)


def template_panels(tables: dict, event_type: str) -> list:
    """The templates of one event type at each level of a fit.

    The levels go from the top down: with ``Shrink``, its groups when
    it has any (the root of a ``Shrink`` without groups is that of
    ``template_top``), then the nodes of its top pooling level, then
    those of the level below, and so on, and then the recordings; with
    ``"recording"`` or ``Group``, the recordings or the groups alone;
    with ``"all"``, none, as the template is that of ``template_top``.

    Args:
        tables: The tables of a ``TemplateRecipe``, or of a saved
            analysis of one.
        event_type: The event type.

    Returns:
        A list of ``TemplatePanel``.

    Raises:
        KeyError: If the templates have no event type of that name.
    """
    templates = tables["templates"]
    groups = group_template_tables(tables)
    # the last of them is the root, without levels, unless the fit has
    # groups
    if groups and not _group_names(groups[-1]):
        groups = groups[:-1]
    levels = [*reversed(groups), templates]
    if not _group_names(templates):
        template_curves(templates, event_type)
        return []
    # the recording levels: those of the constants of the recordings
    if "intercepts" in tables:
        recordings = tables["intercepts"].index.to_frame(index=False)
    else:
        recordings = templates.index.droplevel(["event_id", "offset"]).unique().to_frame(index=False)
    recording_levels = list(recordings.columns)
    panels = []
    before = None
    for table in levels:
        names = _group_names(table)
        curves = template_curves(table, event_type)
        title = "recording" if names == recording_levels else " × ".join(names)
        parents = None
        if before is not None:
            own = [tuple(row) for row in recordings[names].itertuples(index=False)]
            above = [tuple(row) for row in recordings[before[0]].itertuples(index=False)]
            group_of = dict(zip(own, above))
            position = {_key(key): i for i, key in enumerate(before[1].index)}
            parents = [position.get(group_of.get(_key(key))) for key in curves.index]
        panels.append(TemplatePanel(title=title, curves=curves, parents=parents, names=tuple(names)))
        before = (names, curves)
    return panels


def _nanoseconds(index: pd.Index) -> np.ndarray:
    """Times in nanoseconds: of an index of timedeltas, or of seconds."""
    if isinstance(index, pd.TimedeltaIndex):
        return np.asarray(index.as_unit("ns").asi8, dtype=np.int64)
    return np.rint(np.asarray(index, dtype=float) * 1e9).astype(np.int64)


def _of_recording(frame, recording: tuple):
    """The rows of one recording, without its levels; None without any."""
    if frame is None or len(frame) == 0:
        return None
    try:
        return frame.xs(recording, level=LEVELS, drop_level=True)
    except KeyError:
        return None


def template_fit(
    trace: pd.Series,
    recording,
    events: pd.DataFrame | None,
    templates: pd.DataFrame | pd.Series,
    *,
    fs: float,
    intercepts: pd.DataFrame | pd.Series | None = None,
    scales: pd.DataFrame | None = None,
) -> pd.Series:
    """The fit of the templates on the trace of one recording.

    A template is placed as ``build_templates`` and ``fit_event_scales``
    place it: at the sample nearest the onset of its event, within half a
    sample (an event without one is left out), with its offsets rounded
    to samples; the templates of the recording are those whose levels
    other than ``event_id`` and ``offset`` equal its own: its names, and
    the values of the columns of the recordings (``behapy.columns``) that
    the constants of the recordings have as levels. Where the templates
    of events overlap, they add.

    Without ``scales`` it is the fit of the templates: the constant of the
    recording (``intercepts``; 0 when it is NaN or not given) plus the
    template of each event. With ``scales`` it is the fit of the scales of
    the events: the constant of the event's cluster plus the template of
    each event times its scale; an event whose ``status`` is not ``"ok"``
    is left out.

    Args:
        trace: The data of the recording, indexed by ``time`` (timedeltas,
            or seconds), increasing: the dF/F or z of a signal of a
            ``Preprocessed``.
        recording: The recording: a ``RecordingId`` or the tuple of its
            five values.
        events: An events frame; the events of other recordings are left
            out. Not read with ``scales``, which has a row per event.
        templates: ``TemplateFit.templates``, or the frame of it that a
            recipe saves (one column, ``template``).
        fs: The sampling rate of the trace in Hz.
        intercepts: ``TemplateFit.intercepts``, or the frame of it that a
            recipe saves, indexed by the recording levels.
        scales: The table of ``fit_event_scales``.

    Returns:
        A Series named ``fit`` on the index of ``trace``: NaN at the
        samples that no template covers.
    """
    if isinstance(recording, RecordingId):
        recording = astuple(recording)
    recording = tuple(recording)
    if isinstance(templates, pd.DataFrame):
        templates = templates.iloc[:, 0]
    nothing = pd.Series(np.nan, index=trace.index, name="fit")
    if len(trace) == 0:
        return nothing
    if isinstance(intercepts, pd.DataFrame):
        intercepts = intercepts.iloc[:, 0]
    # the values of the recording: its names, and those of the columns of
    # the recordings that the constants of the recordings have as levels
    values = dict(zip(LEVELS, recording))
    if intercepts is not None and len(intercepts) and list(intercepts.index.names) != LEVELS:
        of_recording = _of_recording(intercepts, recording)
        if of_recording is not None and len(of_recording) and of_recording.index.nlevels:
            names = [n for n in of_recording.index.names if n is not None]
            first = of_recording.index[0]
            values.update(zip(names, first if isinstance(first, tuple) else (first,)))
    # the templates of the recording: {event type: (sample offsets, values)}
    levels = [n for n in templates.index.names if n not in ("event_id", "offset")]
    own = templates
    if levels:
        if any(n not in values for n in levels):
            return nothing
        try:
            own = templates.xs(tuple(values[n] for n in levels), level=levels, drop_level=True)
        except KeyError:
            return nothing
    placed = {}
    for name, values in own.groupby(level="event_id", sort=False):
        offsets = values.index.get_level_values("offset").to_numpy(dtype=float)
        placed[name] = (np.rint(offsets * fs).astype(np.int64), values.to_numpy(dtype=float))
    # the events, with their weight and the constant under them
    if scales is not None:
        rows = _of_recording(scales, recording)
        if rows is None:
            return nothing
        rows = rows[rows["status"].to_numpy() == "ok"]
        weights = rows["scale"].to_numpy(dtype=float)
        constants = rows["cluster_intercept"].to_numpy(dtype=float)
    else:
        rows = _of_recording(events, recording)
        if rows is None:
            return nothing
        constant = np.nan
        if intercepts is not None:
            if list(intercepts.index.names) == LEVELS:
                constant = intercepts.get(recording, np.nan)
            else:
                # with the columns of the recordings as levels as well
                of_recording = _of_recording(intercepts, recording)
                constant = np.nan if of_recording is None or not len(of_recording) else of_recording.iloc[0]
        weights = np.ones(len(rows))
        constants = np.full(len(rows), float(constant) if np.isfinite(constant) else 0.0)
    # the samples of the trace on their grid, and the sample of each event
    time = _nanoseconds(pd.Index(trace.index))
    grid = np.rint((time - time[0]) * (fs / 1e9)).astype(np.int64)
    n_grid = int(grid[-1]) + 1
    onsets = _nanoseconds(pd.Index(rows.index.get_level_values("onset")))
    nearest = pd.Index(time).get_indexer(
        pd.Index(onsets), method="nearest", tolerance=pd.to_timedelta(0.5 / fs, unit="s").value
    )
    fit = np.zeros(n_grid)
    base = np.full(n_grid, np.nan)
    for i, name in enumerate(rows.index.get_level_values("event_id")):
        if nearest[i] < 0 or name not in placed:
            continue
        offsets, values = placed[name]
        at = grid[nearest[i]] + offsets
        inside = (at >= 0) & (at < n_grid)
        np.add.at(fit, at[inside], weights[i] * values[inside])
        base[at[inside]] = constants[i]
    return pd.Series((base + fit)[grid], index=trace.index, name="fit")


def _span_ns(span, what: str) -> tuple:
    """``(start, end)`` in seconds as whole nanoseconds; the end after
    the start."""
    try:
        start, end = (float(v) for v in span)
    except (TypeError, ValueError):
        raise TypeError(f"{what} must be (start, end) in seconds, not {span!r}.") from None
    if not end > start:
        raise ValueError(f"{what} must end after it starts, not {span!r}.")
    return int(round(start * 1e9)), int(round(end * 1e9))


def _pairs(events: pd.DataFrame, start: int, end: int, first_of=None) -> tuple:
    """The pairs of events of one recording in which the second starts
    from ``start`` to ``end`` nanoseconds after the first, the end
    excluded and the event itself left out: the positions in ``events``
    of the first and of the second, and the time from the first to the
    second in nanoseconds, in the order of the recordings, of the onsets
    of the first and of the latencies. ``first_of``, a mask of the rows
    of ``events``, takes the first of a pair among them only."""
    index = events.index
    empty = np.array([], dtype=np.int64)
    if len(index) == 0:
        return empty, empty, empty
    onsets = _nanoseconds(pd.Index(index.get_level_values("onset")))
    levels = [name for name in index.names if name not in ("onset", "event_id")]
    if levels:
        codes, uniques = pd.factorize(index.droplevel(["onset", "event_id"]))
        n_recordings = len(uniques)
    else:
        codes, n_recordings = np.zeros(len(index), dtype=np.int64), 1
    # the events of each recording, by onset
    order = np.lexsort((onsets, codes))
    bounds = np.searchsorted(codes[order], np.arange(n_recordings + 1))
    first, second, latency = [], [], []
    for k in range(n_recordings):
        rows = order[bounds[k]:bounds[k + 1]]
        t = onsets[rows]
        lo = np.searchsorted(t, t + start, "left")
        hi = np.searchsorted(t, t + end, "left")
        counts = hi - lo
        if first_of is not None:
            counts = np.where(first_of[rows], counts, 0)
        total = int(counts.sum())
        if total == 0:
            continue
        ref = np.repeat(np.arange(len(t)), counts)
        other = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts) + np.repeat(lo, counts)
        keep = other != ref
        first.append(rows[ref[keep]])
        second.append(rows[other[keep]])
        latency.append(t[other[keep]] - t[ref[keep]])
    if not first:
        return empty, empty, empty
    return np.concatenate(first), np.concatenate(second), np.concatenate(latency)


def relative_onsets(events: pd.DataFrame, span=(-5.0, 10.0), event_types=None) -> pd.DataFrame:
    """Where the other events of a recording fall around each event.

    For each event, the onsets of the other events of the same recording
    from ``start`` to ``end`` seconds of its onset: one row per pair of
    the event and another event. An event of another recording is never
    in the span, however close in time. The event itself is left out by
    its position, so that another event of the same type at the same
    onset is counted.

    Args:
        events: An events frame, indexed by the recording levels (none
            for one recording), ``onset`` and ``event_id``.
        span: ``(start, end)`` in seconds from the onset of an event; the
            start is in the span and the end is not.
        event_types: The types of the events whose spans are taken, the
            others being found around them only; None for every type.

    Returns:
        Indexed by ``event``, the position in ``events`` of the event
        whose span it is; the columns ``event_id`` (its type), ``other``
        (the type of the other event), both categoricals of the sorted
        types of ``events``, and ``latency``, the onset of the other
        event from that of the event in seconds. The rows are in the
        order of the recordings, of the onsets of the events, and of the
        latencies.

    Raises:
        ValueError: If ``events`` is not an events frame, or ``span``
            does not end after it starts.
    """
    check_events(events)
    start, end = _span_ns(span, "The span")
    ids = events.index.get_level_values("event_id")
    first_of = None
    if event_types is not None:
        names = [event_types] if isinstance(event_types, str) else list(event_types)
        first_of = np.asarray(ids.isin(names))
    first, second, latency = _pairs(events, start, end, first_of)
    types = sorted(set(ids))
    codes = pd.Categorical(ids, categories=types).codes
    return pd.DataFrame(
        {
            "event_id": pd.Categorical.from_codes(codes[first], categories=types),
            "other": pd.Categorical.from_codes(codes[second], categories=types),
            "latency": latency / 1e9,
        },
        index=pd.Index(first, name="event"),
    )


def window_overlaps(events: pd.DataFrame, windows) -> pd.DataFrame:
    """How often the window of an event holds an event of another type.

    The window of an event is that of its type, from its onset: an
    event of the same recording whose onset is in it, from the start to
    the end (the end excluded), is held. The event itself is not; another
    event of the same type is.

    Args:
        events: An events frame, indexed by the recording levels (none
            for one recording), ``onset`` and ``event_id``.
        windows: The window ``(start, end)`` in seconds of each event
            type, in a dict keyed by ``event_id``; one pair is the window
            of every type of ``events``.

    Returns:
        Indexed by ``event_id`` (each type of ``windows``, in its order)
        and ``other`` (each type of ``events``, sorted); the columns
        ``n``, the number of events of the type, ``share``, the share of
        them whose window holds at least one event of the other type,
        and ``per_window``, the mean number of events of the other type
        that a window holds, which says more of a long window, whose
        windows all hold some (NaN for a type without events).

    Raises:
        ValueError: If ``events`` is not an events frame, or a window
            does not end after it starts.
    """
    check_events(events)
    ids = events.index.get_level_values("event_id")
    types = sorted(set(ids))
    if not isinstance(windows, dict):
        windows = {name: windows for name in types}
    bounds = {name: _span_ns(w, f"The window of {name!r}") for name, w in windows.items()}
    codes = pd.Categorical(ids, categories=types).codes.astype(np.int64)
    n_types = len(types)
    rows = []
    for name, (start, end) in bounds.items():
        of_type = np.asarray(ids == name)
        n = int(of_type.sum())
        held = np.zeros(n_types, dtype=np.int64)
        total = np.zeros(n_types, dtype=np.int64)
        if n:
            # the pairs of each type over its own window, so that a long
            # window of one type does not make those of the others long
            first, second, _ = _pairs(events, start, end, of_type)
            total = np.bincount(codes[second], minlength=n_types)
            # each event counted once per other type
            pairs = np.unique(first * n_types + codes[second])
            held = np.bincount(pairs % n_types, minlength=n_types)
        for k, other in enumerate(types):
            rows.append((name, other, n, held[k] / n if n else np.nan, total[k] / n if n else np.nan))
    frame = pd.DataFrame(rows, columns=["event_id", "other", "n", "share", "per_window"])
    frame["n"] = frame["n"].astype(np.int64)
    frame["share"] = frame["share"].astype(float)
    frame["per_window"] = frame["per_window"].astype(float)
    return frame.set_index(["event_id", "other"])


def only_recordings(frame: pd.DataFrame, only: dict | None) -> pd.DataFrame:
    """The rows of the recordings that have the values given of their
    levels: traces, events or any frame indexed by the recording levels.

    Args:
        frame: A frame indexed by recording levels, among others.
        only: The values kept of each recording level, such as
            ``{"session": ["1", "2"]}``; a level not named keeps every
            value. None or ``{}`` keeps every row.

    Raises:
        ValueError: If a level named is not one of the index.
    """
    if not only:
        return frame
    keep = np.ones(len(frame), dtype=bool)
    for level, values in only.items():
        if level not in frame.index.names:
            raise ValueError(f"{level!r} is not a level of the index ({list(frame.index.names)}).")
        values = [values] if isinstance(values, str) else list(values)
        keep &= np.asarray(frame.index.get_level_values(level).isin(values))
    return frame.loc[keep]


def ert_unit_means(erts: pd.DataFrame, event_type: str, fs: float, unit=None, order=None) -> pd.DataFrame:
    """The mean trace of one event type in each unit: each recording, or
    each value of some recording levels (each subject, say).

    Args:
        erts: The traces, as ``extract_erts`` returns them.
        event_type: The event type.
        fs: The sampling rate of the traces in Hz.
        unit: The recording levels whose values make a unit; None for
            every recording level, so that each recording is a unit.
        order: The levels of ``unit`` that the rows are sorted by first,
            in this order, such as ``["session", "subject"]``; the other
            levels of ``unit`` follow in their order. None sorts by the
            levels of ``unit`` in their order.

    Returns:
        One row per unit that has events of the type, indexed by the
        levels of ``unit`` in the order of ``order``, sorted; one column
        per offset in seconds (named ``offset_s``). NaN where a unit has
        no value.

    Raises:
        KeyError: If the traces have no event of the type.
        ValueError: If a level of ``order`` is not one of ``unit``.
    """
    unit = list(LEVELS) if unit is None else ([unit] if isinstance(unit, str) else list(unit))
    order = [] if order is None else list(order)
    wrong = [level for level in order if level not in unit]
    if wrong:
        raise ValueError(f"{wrong} are not levels of the unit {unit}.")
    levels = [*order, *(level for level in unit if level not in order)]
    values = _of_type(erts, event_type)
    means = values.groupby(level=[*levels, "offset"]).mean().unstack("offset")
    means = means.sort_index(axis=0).sort_index(axis=1)
    means.columns = _seconds(means.columns, fs)
    return means


def _values(panel: TemplatePanel, name: str) -> list:
    """The value of the level ``name`` of each row of a panel."""
    if name not in panel.names:
        raise KeyError(f"The level {name!r} is not one of the panel, which are {list(panel.names)}")
    position = list(panel.names).index(name)
    return [_key(key)[position] for key in panel.curves.index]


def level_facets(panel: TemplatePanel, rows: str | None = None, columns: str | None = None) -> dict:
    """The rows of a panel in a grid of small plots, by two of its levels.

    Args:
        panel: A panel of ``template_panels``.
        rows: The level whose values are the rows of the grid, or None
            for one row.
        columns: The level whose values are its columns, or None for one
            column.

    Returns:
        ``{(row value, column value): [positions of rows of
        panel.curves]}``, with None for the value of a level not given,
        in the sorted order of the values, rows first; a cell without a
        curve is left out.

    Raises:
        KeyError: If ``rows`` or ``columns`` is not a level of the panel.
    """
    n = len(panel.curves)
    row_of = _values(panel, rows) if rows is not None else [None] * n
    column_of = _values(panel, columns) if columns is not None else [None] * n
    cells: dict = {}
    for position, cell in enumerate(zip(row_of, column_of)):
        cells.setdefault(cell, []).append(position)

    def order(cell):
        return tuple((value is None, str(value)) for value in cell)

    return {cell: cells[cell] for cell in sorted(cells, key=order)}


@dataclass(frozen=True)
class LevelMeans:
    """The templates of a panel averaged over one of its levels.

    Attributes:
        names: The levels that are left, which index the rows.
        mean: One row per value of those levels (one row named
            ``"all"`` when none is left), one column per offset in
            seconds: the mean of the templates.
        sem: The standard error of the mean across the templates, NaN
            where fewer than two have a value.
        n: The number of templates with a value at each offset.
    """

    names: tuple
    mean: pd.DataFrame
    sem: pd.DataFrame
    n: pd.DataFrame


def level_means(panel: TemplatePanel, over: str) -> LevelMeans:
    """The mean of the templates of a panel over one of its levels.

    Each template counts once. The mean is over the templates that
    share the values of the other levels, such as the mean over subjects
    of each task.

    Args:
        panel: A panel of ``template_panels``.
        over: The level averaged over.

    Raises:
        KeyError: If ``over`` is not a level of the panel.
    """
    _values(panel, over)
    names = tuple(name for name in panel.names if name != over)
    curves = panel.curves
    if names:
        positions = [list(panel.names).index(name) for name in names]
        keys = [tuple(_key(key)[i] for i in positions) for key in curves.index]
        index = pd.MultiIndex.from_tuples(keys, names=list(names))
        if len(names) == 1:
            index = index.get_level_values(0)
    else:
        index = pd.Index(["all"] * len(curves))
    values = curves.set_axis(index)
    grouped = values.groupby(level=0 if len(names) <= 1 else list(names), sort=True)
    n = grouped.count()
    mean = grouped.mean()
    with np.errstate(invalid="ignore", divide="ignore"):
        sem = (grouped.std(ddof=1) / np.sqrt(n)).where(n > 1)
    return LevelMeans(names=names, mean=mean, sem=sem, n=n)


def level_order(panel: TemplatePanel, by: list | tuple) -> tuple:
    """The rows of a panel sorted by some of its levels, for a heat map.

    Args:
        panel: A panel of ``template_panels``.
        by: The levels to sort by, the first first; the other levels of
            the panel follow in their order.

    Returns:
        ``(order, blocks)``: the positions of the rows of
        ``panel.curves`` in the sorted order, and the blocks of rows that
        share the value of the first level of ``by``, each ``(start,
        stop, value)`` in the sorted order; no blocks without ``by``.

    Raises:
        KeyError: If a level of ``by`` is not a level of the panel.
    """
    by = list(by)
    for name in by:
        _values(panel, name)
    names = by + [name for name in panel.names if name not in by]
    columns = [_values(panel, name) for name in names]
    order = sorted(
        range(len(panel.curves)), key=lambda i: tuple(str(column[i]) for column in columns)
    )
    blocks = []
    if by:
        first = _values(panel, by[0])
        start = 0
        for k in range(1, len(order) + 1):
            if k == len(order) or first[order[k]] != first[order[start]]:
                blocks.append((start, k, first[order[start]]))
                start = k
    return order, blocks
