"""What the views of event extraction show, as frames.

The desktop app draws these; they are plain pandas, so a script can
make the same summaries of the tables of a recipe or of a saved
analysis.

- ``event_counts``: the events per recording and event type.
- ``ert_summary``: the mean, standard error and number of the
  event-related traces per event type and offset.
- ``ert_matrix``: the traces of one event type, one row per event.
- ``ert_recording_means``: the mean trace of one event type per
  recording.
- ``template_curves``: the templates of one event type, one row per
  recording or group.

An offset of ``extract_erts`` is a number of samples; these give it in
seconds, as ``offset_s``, which needs the sampling rate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from behapy.dataset import RecordingId

__all__ = [
    "ert_matrix",
    "ert_recording_means",
    "ert_summary",
    "event_counts",
    "template_curves",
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


def ert_summary(erts: pd.DataFrame, fs: float) -> pd.DataFrame:
    """The mean trace of each event type, with its spread.

    Args:
        erts: The traces, as ``extract_erts`` returns them.
        fs: The sampling rate of the traces in Hz.

    Returns:
        Indexed by ``event_id`` and ``offset_s`` (the offset in seconds),
        sorted; the columns ``mean``, ``sem`` (the standard error of the
        mean over the events, NaN for one event) and ``n`` (the number
        of events with a value there).
    """
    values = _traces(erts)
    grouped = values.groupby(level=["event_id", "offset"])
    summary = pd.DataFrame(
        {"mean": grouped.mean(), "sem": grouped.sem(), "n": grouped.count()}
    ).sort_index()
    offsets = summary.index.get_level_values("offset")
    summary.index = pd.MultiIndex.from_arrays(
        [summary.index.get_level_values("event_id"), _seconds(offsets, fs)]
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
