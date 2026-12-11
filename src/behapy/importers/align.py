"""Moving events of a second device (a MedPC box) onto the clock of the
recording, with events that both devices saw.

The ``align`` of an ``EventStore``:

- ``{"to": "events", "by": ["ledon", "ledoff"]}``: the events of these
  types in the file being imported are paired, in order, with the events
  of the same types in the events file ``to`` of the run (written by the
  import of the recording); ``by`` can map a type of the file being
  imported to a type of the other, ``{"LEDOn": "led"}``. A line through
  the pairs (an offset and a drift) moves every event, and the import of
  a run fails when the line misses a pair by more than ``max_residual``
  seconds (0.05 unless given) or the counts of a type differ.
- ``{"offset": 1.5}``: every onset moves by a fixed number of seconds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..dataset import Dataset, RecordingId

__all__ = ["align_events", "fit_clock", "MAX_RESIDUAL"]

#: How far, in seconds, the line may miss a pair of sync events
MAX_RESIDUAL = 0.05

_KEYS = {"to", "by", "max_residual", "offset"}


def _pairs(by) -> dict:
    if isinstance(by, str):
        return {by: by}
    if isinstance(by, dict):
        return {str(k): str(v) for k, v in by.items()}
    return {str(name): str(name) for name in by}


def fit_clock(source: np.ndarray, target: np.ndarray, max_residual: float = MAX_RESIDUAL) -> dict:
    """The line that takes the times of one clock to another.

    Args:
        source: Times of sync events on the clock of the file.
        target: The times of the same events on the clock of the
            recording, in the same order.
        max_residual: The largest miss allowed, in seconds.

    Returns:
        ``{"slope", "offset", "pairs", "max_residual"}``: target =
        slope * source + offset; with one pair the slope is 1.

    Raises:
        ValueError: No pair, or a miss above ``max_residual``.
    """
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    if len(source) != len(target):
        raise ValueError(f"{len(source)} sync events against {len(target)}")
    if len(source) == 0:
        raise ValueError("there are no sync events to align by")
    if len(source) == 1:
        slope, offset = 1.0, float(target[0] - source[0])
    else:
        slope, offset = (float(v) for v in np.polyfit(source, target, 1))
    miss = float(np.max(np.abs(slope * source + offset - target)))
    if miss > max_residual:
        raise ValueError(
            f"the line through the sync events misses one by {miss:.3f} s, more than "
            f"{max_residual:g} s: the sync events do not pair up"
        )
    return {"slope": slope, "offset": offset, "pairs": int(len(source)), "max_residual": miss}


def align_events(dataset: Dataset, rec: RecordingId, events: pd.DataFrame, align: dict) -> tuple:
    """Events moved onto the clock of the recording of their run.

    Args:
        dataset: The project, which holds the events file ``to`` of the
            run.
        rec: A recording of the run.
        events: The events to move: the columns ``onset``, ``duration``
            and ``event_id``.
        align: The ``align`` of the event store (see the module).

    Returns:
        ``(events, fit)``: the moved events, and what to record of the fit.

    Raises:
        ValueError: An unknown key, counts that differ, a poor fit.
        FileNotFoundError: The run has no events file ``to``.
    """
    unknown = sorted(set(align) - _KEYS)
    if unknown:
        raise ValueError(f"unknown keys of align: {', '.join(unknown)}")
    events = events.copy()
    if "by" not in align:
        if "offset" not in align:
            raise ValueError("align needs 'by' (sync events) or 'offset' (seconds)")
        offset = float(align["offset"])
        events["onset"] = events["onset"] + offset
        return events, {"slope": 1.0, "offset": offset, "pairs": 0}
    to = align.get("to", "events")
    target = dataset.load_events(rec, name=to).reset_index()
    target_onsets = target["onset"].dt.total_seconds()
    source_times, target_times = [], []
    for name, other in _pairs(align["by"]).items():
        mine = np.sort(events.loc[events["event_id"] == name, "onset"].to_numpy(float))
        theirs = np.sort(target_onsets[target["event_id"] == other].to_numpy(float))
        if len(mine) != len(theirs):
            raise ValueError(
                f"{len(mine)} {name!r} events in this file, {len(theirs)} {other!r} events "
                f"in the events file {to!r} of the run"
            )
        source_times.append(mine)
        target_times.append(theirs)
    fit = fit_clock(np.concatenate(source_times), np.concatenate(target_times),
                    float(align.get("max_residual", MAX_RESIDUAL)))
    events["onset"] = fit["slope"] * events["onset"] + fit["offset"]
    events["duration"] = fit["slope"] * events["duration"]
    fit = {"to": to, "by": _pairs(align["by"]), **fit}
    return events, fit
