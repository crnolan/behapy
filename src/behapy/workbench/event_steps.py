"""The events recipe step by step: what each step did, where each event
went, and what the previews of the steps of the app show.

Plain pandas and numpy, without a window, so that what the Events tab
of the app shows can be made, and checked, without one.

- ``step_trail``: the events before the steps and after each, and the
  step that fails, if one does.
- ``type_origins``: for each event type, the step that made it and the
  type it was made from (``CS_early`` from ``CS``), or the events files.
- ``step_changes``: the events of each type that a step added or took.
- ``rejected_intervals``: the rejected intervals of each recording, as
  the rejections files hold them.
- ``in_intervals``: whether each event falls in an interval of its
  recording.
- ``accounting``: every event of the events files, followed to the end
  of the steps and into the runs: a row per type.
- ``methods_text``: a paragraph for the methods of a paper, written from
  the recipe and the numbers.
- ``find_preview``: what a ``FindEvents`` step matched, for its preview:
  the source and reference event of each match, the delay from each
  source event to the next reference event, and the share of the source
  events matched in each recording.
- ``event_rows``: the samples of the data around events, one row per
  event, for heat maps and means.
- ``raster_layers``: what the session raster draws: the events of each
  type after a step in rows and lanes, those that are gone in grey (but
  for the types it is told to skip), the rejected data and the time left
  out.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from behapy.dataset import RecordingId

from .recipes import (
    CombineTypes,
    EventEnds,
    EventsRecipe,
    FindEvents,
    KeepEvents,
    LeaveOutEvents,
    Relabel,
    SelectTypes,
)

__all__ = [
    "LONG_S",
    "Origin",
    "RasterLayers",
    "Trail",
    "accounting",
    "event_rows",
    "find_preview",
    "group_picks",
    "in_intervals",
    "map_picks",
    "methods_text",
    "raster_layers",
    "rejected_intervals",
    "step_changes",
    "step_trail",
    "type_origins",
]

LEVELS = list(RecordingId.LEVELS)


def _types(events: pd.DataFrame) -> pd.Series:
    """The events of each type, by type."""
    if events is None or len(events) == 0:
        return pd.Series(dtype=int)
    return events.index.get_level_values("event_id").value_counts()


def _seconds(events: pd.DataFrame) -> np.ndarray:
    return np.asarray(events.index.get_level_values("onset").total_seconds(), dtype=float)


def _recordings(events: pd.DataFrame) -> list:
    """The recording of each event, as the tuple of its five names."""
    return list(zip(*(events.index.get_level_values(n) for n in LEVELS))) if len(events) else []


# ----------------------------------------------------------------------
# The steps


@dataclass
class Trail:
    """The events of a recipe step by step.

    Attributes:
        frames: The events before the steps (without the recordings, the
            types and the stretches left out), then after each step that
            ran: ``frames[k]`` is after step ``k`` (counted from 1).
        failed: The number of the step that failed (from 1), or None.
        error: Its message, or "".
    """

    frames: list = field(default_factory=list)
    failed: int | None = None
    error: str = ""
    # the recipe without its steps, and the steps that ran: what a later
    # trail may take frames from
    base: EventsRecipe | None = None
    steps: tuple = ()

    @property
    def last(self) -> pd.DataFrame | None:
        """The events after the steps, or None when a step failed."""
        return None if self.failed is not None or not self.frames else self.frames[-1]

    def after(self, k: int) -> pd.DataFrame | None:
        """The events after step ``k`` (0: before the steps); None when it
        did not run."""
        return self.frames[k] if 0 <= k < len(self.frames) else None


def step_trail(recipe: EventsRecipe, events: pd.DataFrame, *, start=None) -> Trail:
    """The events of the recipe before its steps and after each.

    Args:
        recipe: The events recipe.
        events: The events of the derivative (``Derivative.events``).
        start: A trail of the same events and of a recipe that differs
            from this one from a step on: the frames before that step
            are taken from it rather than made again.

    Returns:
        A ``Trail``. A step that raises stops the trail; its number and
        message are kept.
    """
    base = replace(recipe, steps=())
    frames = []
    reuse = 0
    if start is not None and start.frames and start.base == base:
        steps = start.steps
        while (
            reuse < len(recipe.steps) and reuse < len(steps) and reuse + 1 < len(start.frames)
            and recipe.steps[reuse] == steps[reuse]
        ):
            reuse += 1
        frames = list(start.frames[: reuse + 1])
    if not frames:
        frames = [base.apply(events)]
    trail = Trail(frames, base=base)
    for n, step in enumerate(recipe.steps[reuse:], start=reuse + 1):
        try:
            trail.frames.append(step.apply(trail.frames[-1]))
        except Exception as e:  # what a step refuses is shown with the step
            trail.failed = n
            trail.error = f"{type(e).__name__}: {e}"
            break
    trail.steps = recipe.steps[: len(trail.frames) - 1]
    return trail


@dataclass(frozen=True)
class Origin:
    """Where an event type comes from.

    Attributes:
        step: The number of the step that made it (from 1); 0 for a type
            of the events files.
        source: The type it was made from, such as ``CS`` for
            ``CS_early``; None for a type of the events files.
        role: How: ``"file"``, ``"renamed"``, ``"found"``, ``"others"``
            (the reference events a find step did not match, or the
            events a keep step did not keep), ``"bin"``, ``"combined"``,
            ``"kept"`` or ``"ends"``.
    """

    step: int
    source: str | None
    role: str


def _made(step) -> dict:
    """The types a step may make: name to (source, role)."""
    if isinstance(step, Relabel):
        made = {}
        for names in step.names.values():
            for old, new in names.items():
                made.setdefault(new, (old, "renamed"))
        return made
    if isinstance(step, FindEvents):
        made = {}
        if step.bins is not None:
            made.update({label: (step.reference[0], "bin") for label in step.labels})
        elif step.concatenate_as is not None:
            made[step.concatenate_as] = (step.reference[0], "found")
        if step.add_inverse_as is not None:
            made[step.add_inverse_as] = (step.reference[0], "others")
        return made
    if isinstance(step, CombineTypes):
        return {step.name: (step.types[0], "combined")}
    if isinstance(step, KeepEvents):
        made = {}
        if step.name is not None:
            made[step.name] = (step.types[0], "kept")
        if step.others is not None:
            made[step.others] = (step.types[0], "others")
        return made
    if isinstance(step, EventEnds):
        return {step.name: (step.types[0], "ends")}
    return {}


def type_origins(trail: Trail, steps) -> dict:
    """Where each event type of the trail comes from.

    Args:
        trail: The trail of the recipe.
        steps: Its steps.

    Returns:
        Type name to its ``Origin``. A type is given the first step after
        which it has events and that names it; a type of the events
        before the steps comes from the events files.
    """
    origins = {}
    if not trail.frames:
        return origins
    for name in sorted(_types(trail.frames[0]).index):
        origins[name] = Origin(0, None, "file")
    for n, step in enumerate(steps[: len(trail.frames) - 1], start=1):
        made = _made(step)
        for name in sorted(_types(trail.frames[n]).index):
            if name in origins:
                continue
            source, role = made.get(name, (None, "made"))
            origins[name] = Origin(n, source, role)
    return origins


def step_changes(trail: Trail, n: int) -> dict:
    """The events of each type that step ``n`` added (above 0) or took
    (below 0), by type, without the types it did not change."""
    before, after = trail.after(n - 1), trail.after(n)
    if before is None or after is None:
        return {}
    a, b = _types(before), _types(after)
    names = sorted(set(a.index) | set(b.index))
    changes = {name: int(b.get(name, 0)) - int(a.get(name, 0)) for name in names}
    return {name: d for name, d in changes.items() if d}


# ----------------------------------------------------------------------
# Rejected data


def rejected_intervals(derivative) -> dict:
    """The rejected intervals of each recording of a derivative, as its
    rejections file holds them: the recording (as the tuple of its five
    names) to a sorted array of ``(start, end)`` in seconds. A recording
    without a rejections file has none."""
    out = {}
    for key in dict.fromkeys(k[:5] for k in derivative.recordings.index):
        rec = RecordingId(*key)
        try:
            tree = derivative.dataset.load_rejections(rec)
        except (OSError, ValueError):
            tree = None
        spans = sorted((float(i.begin), float(i.end)) for i in tree) if tree else []
        out[key] = np.asarray(spans, dtype=float).reshape(-1, 2)
    return out


def in_intervals(events: pd.DataFrame, intervals: dict, window=(0.0, 0.0)) -> np.ndarray:
    """Whether the window of each event overlaps an interval of its
    recording.

    Args:
        events: An events frame of the five names.
        intervals: The recording to ``(start, end)`` pairs in seconds,
            as ``rejected_intervals`` gives them.
        window: ``(start, end)`` around the onset, in seconds; ``(0,
            0)`` asks whether the onset itself falls in an interval.
    """
    out = np.zeros(len(events), dtype=bool)
    if not len(events):
        return out
    onsets = _seconds(events)
    codes = events.groupby(level=LEVELS, sort=False).ngroup().to_numpy()
    keys = _recordings(events)
    for code in np.unique(codes):
        rows = np.flatnonzero(codes == code)
        spans = intervals.get(keys[rows[0]])
        if spans is None or len(spans) == 0:
            continue
        a, b = onsets[rows] + window[0], onsets[rows] + window[1]
        starts, ends = spans[:, 0], np.maximum.accumulate(spans[:, 1])
        # the last interval that starts at or before the end of the window
        k = np.searchsorted(starts, b, "right") - 1
        hit = k >= 0
        hit[hit] = ends[k[hit]] > a[hit]
        out[rows] = hit
    return out


# ----------------------------------------------------------------------
# Where the events go


ACCOUNTING_COLUMNS = (
    "events files", "recordings left out", "time left out", "picked out",
    "after the steps", "onset in rejected data", "in the ERTs", "in the templates",
)


def accounting(
    derivative,
    recipe: EventsRecipe,
    trail: Trail,
    origins: dict,
    *,
    rejected: dict | None = None,
    traced=None,
    fitted=None,
) -> pd.DataFrame:
    """Every event of the events files, followed to the runs.

    Args:
        derivative: The derivative, with all its recordings.
        recipe: The events recipe.
        trail: Its trail (``step_trail``).
        origins: The origins of the types (``type_origins``).
        rejected: The rejected intervals (``rejected_intervals``); None
            counts no event as rejected.
        traced: The types that the event-related transients (ERTs) cut,
            or None for every type.
        fitted: The types that the templates fit, or None for every type.

    Returns:
        A row per type, indexed by ``event_id``, with the columns
        ``source`` (the type it was made from, or None), ``step`` (the
        step that made it, 0 for the events files), ``role`` and the
        counts of ``ACCOUNTING_COLUMNS``: the events of the events
        files, those of the recordings left out, of the stretches of
        time left out and picked out by hand (negative), those after the
        steps, those of them whose onset is in rejected data, and those
        that the ERTs and the templates take (NaN for a type they do not
        take). The counts before the steps are those of the types of
        the events files only.
    """
    raw = _types(derivative.events)
    kept = recipe.kept(derivative)
    in_kept = _types(kept.events)
    # the types left out are not counted as cut by time
    no_types = replace(recipe, steps=(), exclude_types=())
    uncut = _types(replace(no_types, exclude_stretches=(), time_range=None).apply(kept.events))
    cut = _types(no_types.apply(kept.events))
    picked = {}
    for n, step in enumerate(recipe.steps[: len(trail.frames) - 1], start=1):
        if isinstance(step, LeaveOutEvents):
            for name, d in step_changes(trail, n).items():
                picked[name] = picked.get(name, 0) + d
    last = trail.last
    after = _types(last) if last is not None else pd.Series(dtype=int)
    no_data = pd.Series(dtype=int)
    if last is not None and rejected is not None and len(last):
        hit = in_intervals(last, rejected)
        no_data = pd.Series(last.index.get_level_values("event_id")[hit]).value_counts()
    rows = []
    for name, origin in origins.items():
        row = {"event_id": name, "source": origin.source, "step": origin.step, "role": origin.role}
        if origin.step == 0:
            row["events files"] = int(raw.get(name, 0))
            row["recordings left out"] = int(in_kept.get(name, 0)) - int(raw.get(name, 0))
            row["time left out"] = int(cut.get(name, 0)) - int(uncut.get(name, 0))
        row["picked out"] = picked.get(name, 0)
        n_after = int(after.get(name, 0)) if last is not None else np.nan
        row["after the steps"] = n_after
        row["onset in rejected data"] = int(no_data.get(name, 0)) if rejected is not None else np.nan
        usable = n_after - (row["onset in rejected data"] if rejected is not None else 0)
        present = last is not None and name in after.index
        row["in the ERTs"] = usable if present and (traced is None or name in traced) else np.nan
        row["in the templates"] = usable if present and (fitted is None or name in fitted) else np.nan
        rows.append(row)
    for name in sorted(set(raw.index) - set(origins)):
        # a type of the events files left out before the steps
        rows.append({
            "event_id": name, "source": None, "step": 0, "role": "left out",
            "events files": int(raw.get(name, 0)),
            "recordings left out": int(in_kept.get(name, 0)) - int(raw.get(name, 0)),
        })
    frame = pd.DataFrame(rows, columns=["event_id", "source", "step", "role", *ACCOUNTING_COLUMNS])
    return frame.set_index("event_id")


def _n(n: int, word: str, plural: str | None = None) -> str:
    return f"{n:,} {word if n == 1 else plural or word + 's'}"


def _names(names) -> str:
    names = list(names)
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def _minutes(seconds: float) -> str:
    minutes = seconds / 60
    return f"{minutes:.1f} min" if minutes < 10 else f"{minutes:.0f} min"


def methods_text(derivative, recipe: EventsRecipe, trail: Trail, table: pd.DataFrame) -> str:
    """A paragraph for the methods of a paper, written from the recipe and
    the numbers of ``accounting``.

    It says which recordings and events were taken, what each step did,
    with its numbers, and how many events fell in rejected data. It is a
    draft to be checked and edited: it describes the calls, not why they
    were made.
    """
    index = derivative.recordings.index.droplevel("signal").unique()
    kept_index = recipe.kept(derivative).recordings.index.droplevel("signal").unique()
    varied = [n for n in LEVELS if index.get_level_values(n).nunique() > 1]
    parts = []
    text = f"Events were taken from {len(kept_index)} of {_n(len(index), 'recording')}"
    if varied:
        counts = ", ".join(_n(index.get_level_values(n).nunique(), n) for n in varied)
        text += f" ({counts})"
    out = []
    for name, value in recipe.exclude_levels:
        out.append(f"{name} {value}")
    for key in recipe.exclude_recordings:
        out.append(" ".join(f"{n} {v}" for n, v in zip(LEVELS, key) if n in varied) or "/".join(key))
    if out:
        text += f"; {_names(out)} {'was' if len(out) == 1 else 'were'} left out"
    parts.append(text + ".")
    if recipe.exclude_types:
        parts.append(f"The events of the types {_names(recipe.exclude_types)} were not used.")
    if recipe.time_range is not None:
        start, end = recipe.time_range
        if start is not None and end is not None:
            parts.append(f"Only {_minutes(start)} to {_minutes(end)} of each recording was analysed.")
        elif start is not None:
            parts.append(f"The first {_minutes(start)} of each recording was not analysed.")
        else:
            parts.append(f"Each recording was analysed up to {_minutes(end)}.")
    stretches = [s for s in recipe.exclude_stretches]
    if stretches:
        total = sum(e - s for _, s, e, _ in stretches if np.isfinite(e - s))
        reasons = sorted({r for *_, r in stretches if r})
        why = f" ({_names(reasons)})" if reasons else ""
        parts.append(
            f"{_n(len(stretches), 'stretch', 'stretches')} of time, {_minutes(total)} in all{why}, "
            "were left out of the events and the data."
        )
    for n, step in enumerate(recipe.steps[: len(trail.frames) - 1], start=1):
        changes = step_changes(trail, n)
        sentence = _step_sentence(step, changes, trail, n)
        if sentence:
            parts.append(sentence)
    if trail.failed is not None:
        parts.append(f"(Step {trail.failed} fails, so the steps after it are not described.)")
    if "onset in rejected data" in table and table["onset in rejected data"].notna().any():
        rejected = int(table["onset in rejected data"].fillna(0).sum())
        if rejected:
            parts.append(
                f"{_n(rejected, 'event')} fell in data rejected in preprocessing and had no data "
                "at their onset."
            )
    return " ".join(parts)


def _step_sentence(step, changes: dict, trail: Trail, n: int) -> str:
    def count(name):
        return changes.get(name, 0)

    if isinstance(step, LeaveOutEvents):
        reasons = sorted({p[3] for p in step.picks if p[3]})
        taken = -sum(d for d in changes.values() if d < 0)
        why = f" ({_names(reasons)})" if reasons else ""
        return f"{_n(taken, 'event')} {'was' if taken == 1 else 'were'} left out by hand{why}."
    if isinstance(step, FindEvents):
        source, reference = _names(step.source), _names(step.reference)
        where = "first" if step.direction == "forward" else "last"
        side = "after" if step.direction == "forward" else "before"
        within = f" within {step.tolerance:g} s" if step.tolerance is not None else ""
        unless = f", with no {_names(step.reject)} between them" if step.reject else ""
        if step.bins is not None:
            return (
                f"Each {reference} found as the {where} {reference} {side} a {source}{unless} was "
                f"named by its delay: {_names(step.labels)}."
            )
        found = step.concatenate_as
        text = (
            f"A {reference} was named {found} ({count(found):,}) when it was the {where} "
            f"{reference} {side} a {source}{within}{unless}"
        )
        before = trail.after(n - 1)
        if before is not None:
            n_source = int(before.index.get_level_values("event_id").isin(step.source).sum())
            if n_source:
                text += (
                    f"; {100 * count(found) / n_source:.0f}% of the {n_source:,} {source} "
                    f"{'were' if n_source != 1 else 'was'} matched"
                )
        text += "."
        if step.add_inverse_as is not None:
            text += f" The other {count(step.add_inverse_as):,} were named {step.add_inverse_as}."
        return text
    if isinstance(step, KeepEvents):
        types = _names(step.types)
        if step.name is None and step.others is None:
            taken = -sum(d for d in changes.values() if d < 0)
            return f"Of the {types} events, those where {step.where} were kept ({_n(taken, 'event')} left out)."
        text = f"The {types} events where {step.where} were named {step.name or types}"
        text += f" ({count(step.name):,})" if step.name else ""
        if step.others is not None:
            text += f", and the others {step.others} ({count(step.others):,})"
        return text + "."
    if isinstance(step, EventEnds):
        return f"The end of each {_names(step.types)} was marked as {step.name} ({count(step.name):,})."
    if isinstance(step, CombineTypes):
        return f"{step.name} was made of the events of {_names(step.types)} ({count(step.name):,})."
    if isinstance(step, Relabel):
        return f"Event types were renamed by the {step.level} of the recording."
    if isinstance(step, SelectTypes):
        return ""
    return ""


# ----------------------------------------------------------------------
# The preview of a find step


def _next_delays(source_t, source_rec, ref_t, ref_rec, direction):
    """Seconds from each source event to the next reference event of its
    recording (forward) or since the last one (backward); NaN when none."""
    out = np.full(len(source_t), np.nan)
    for rec in np.unique(source_rec):
        rows = np.flatnonzero(source_rec == rec)
        times = np.sort(ref_t[ref_rec == rec])
        if len(times) == 0:
            continue
        t = source_t[rows]
        if direction == "forward":
            k = np.searchsorted(times, t, "left")
            ok = k < len(times)
            out[rows[ok]] = times[k[ok]] - t[ok]
        else:
            k = np.searchsorted(times, t, "right") - 1
            ok = k >= 0
            out[rows[ok]] = t[ok] - times[k[ok]]
    return out


def find_preview(before: pd.DataFrame, after: pd.DataFrame | None, step: FindEvents) -> dict:
    """What a find step matched, for its preview.

    Args:
        before: The events the step was given.
        after: What it gave, or None when it failed.
        step: The step.

    Returns:
        A dict of:

        - ``sources``: a frame of the source events, a row each, with
          ``recording`` (the tuple of its names), ``onset`` (s),
          ``delay`` (s to the next reference event, or since the last
          one backward, whatever comes between; NaN when none) and
          ``matched`` (whether a reference event was found for it);
        - ``pairs``: a frame of the matches, ``recording``,
          ``source_onset`` and ``reference_onset`` (s);
        - ``share``: the share of the source events matched, per
          recording (a Series indexed by the tuple of its names);
        - ``found``: the events found (the type of ``concatenate_as``,
          or of the bins), and ``others``, those of ``add_inverse_as``.
    """
    ids = before.index.get_level_values("event_id")
    sources = before.loc[np.asarray(ids.isin(step.source))]
    refs = before.loc[np.asarray(ids.isin(step.reference))]
    s_rec = np.array(_recordings(sources), dtype=object)
    r_rec = np.array(_recordings(refs), dtype=object)
    s_t, r_t = _seconds(sources), _seconds(refs)
    # recordings as whole numbers
    keys = {k: i for i, k in enumerate(dict.fromkeys([*map(tuple, s_rec), *map(tuple, r_rec)]))}
    s_code = np.array([keys[tuple(k)] for k in s_rec], dtype=int)
    r_code = np.array([keys[tuple(k)] for k in r_rec], dtype=int)
    delays = _next_delays(s_t, s_code, r_t, r_code, step.direction)
    new_types = list(step.labels) if step.bins is not None else [step.concatenate_as]
    found = others = None
    pairs = pd.DataFrame(columns=["recording", "source_onset", "reference_onset"])
    matched = np.zeros(len(sources), dtype=bool)
    if after is not None:
        a_ids = after.index.get_level_values("event_id")
        found = after.loc[np.asarray(a_ids.isin(new_types))]
        if step.add_inverse_as is not None:
            others = after.loc[np.asarray(a_ids == step.add_inverse_as)]
        f_rec = [tuple(k) for k in _recordings(found)]
        f_t = _seconds(found)
        f_code = np.array([keys.get(k, -1) for k in f_rec], dtype=int)
        rows = []
        # the source event of each match: the nearest one before it
        # (after it, backward), as find_events matches them
        for code in np.unique(f_code[f_code >= 0]):
            of = np.flatnonzero(s_code == code)
            if not len(of):
                continue
            of = of[np.argsort(s_t[of], kind="stable")]
            times = s_t[of]
            fi = np.flatnonzero(f_code == code)
            if step.direction == "forward":
                k = np.searchsorted(times, f_t[fi], "right") - 1
                ok = k >= 0
            else:
                k = np.searchsorted(times, f_t[fi], "left")
                ok = k < len(times)
            matched[of[k[ok]]] = True
            rows += [(f_rec[i], float(times[j]), float(f_t[i])) for i, j in zip(fi[ok], k[ok])]
        pairs = pd.DataFrame(rows, columns=["recording", "source_onset", "reference_onset"])
    frame = pd.DataFrame({
        "recording": list(map(tuple, s_rec)), "onset": s_t, "delay": delays, "matched": matched,
    })
    share = frame.groupby("recording", sort=True)["matched"].mean() if len(frame) else pd.Series(dtype=float)
    return {"sources": frame, "pairs": pairs, "share": share, "found": found, "others": others}


# ----------------------------------------------------------------------
# The data around events


def event_rows(data: dict, fs: float, events: pd.DataFrame, window) -> np.ndarray:
    """The samples around each event, one row per event.

    Args:
        data: The recording (the tuple of its five names) to its samples,
            a 1-d array from time 0 at ``fs``; NaN where rejected.
        fs: The sampling rate in Hz.
        events: The events, of the five names.
        window: ``(start, end)`` in seconds around the onset.

    Returns:
        An array of a row per event and a column per sample of the
        window, NaN where the window leaves the data of its recording or
        the recording has none.
    """
    a = int(round(window[0] * fs))
    b = int(round(window[1] * fs))
    offsets = np.arange(a, b + 1)
    out = np.full((len(events), len(offsets)), np.nan)
    if not len(events):
        return out
    onsets = _seconds(events)
    keys = _recordings(events)
    order = {}
    for i, key in enumerate(keys):
        order.setdefault(key, []).append(i)
    for key, rows in order.items():
        values = data.get(key)
        if values is None or len(values) == 0:
            continue
        rows = np.asarray(rows)
        at = np.round(onsets[rows] * fs).astype(int)[:, None] + offsets[None, :]
        inside = (at >= 0) & (at < len(values))
        block = np.full(at.shape, np.nan)
        block[inside] = values[at[inside]]
        out[rows] = block
    return out


# ----------------------------------------------------------------------
# The session raster


# A type whose events last this long (the median, in seconds) is drawn as
# bands behind the others rather than as ticks in a lane
LONG_S = 5.0


@dataclass
class RasterLayers:
    """What the session raster draws, in seconds and in rows.

    Row ``i`` of ``keys`` spans ``y0[i]`` to ``y0[i] + 1``; a lane of a
    row spans the part of it that ``lanes`` gives.

    Attributes:
        keys: The recordings drawn, as the tuples of their names, top to
            bottom.
        y0: The top of the row of each.
        lanes: Lane name to ``(top, bottom)`` within a row (0 to 1): a
            lane for each type of the events files whose events are
            short, which holds the types made from it.
        lane_of: Event type to its lane.
        ticks: Type to ``(onset, top, bottom, row)`` arrays of its short
            events after the steps shown.
        spans: Type to ``(start, end, top, bottom, row)`` arrays of its
            long events, drawn behind the ticks.
        grey_ticks, grey_spans: The same, of the events of the events
            files that are not there after the steps (left out with their
            recording, their type, a stretch of time or a step), but for
            those of the types skipped.
        rejected: ``(start, end, top, bottom, row)`` of the rejected data.
        cut: ``(start, end, top, bottom, row)`` of the stretches of time
            left out by the recipe and of the time outside its range.
        left_out: The rows of the recordings left out.
        end: The end of the latest event or interval, in seconds.
    """

    keys: list
    y0: np.ndarray
    lanes: dict
    lane_of: dict
    ticks: dict
    spans: dict
    grey_ticks: tuple
    grey_spans: tuple
    rejected: tuple
    cut: tuple
    left_out: np.ndarray
    end: float


def _root(name: str, origins: dict, seen=None) -> str:
    """The type of the events files that a type was made from."""
    seen = set() if seen is None else seen
    origin = origins.get(name)
    if origin is None or origin.source is None or name in seen:
        return name
    seen.add(name)
    return _root(origin.source, origins, seen)


def map_picks(picks, frame: pd.DataFrame | None, origins: dict) -> tuple:
    """Events picked in one view, as the events of another frame.

    An event picked after the steps may be of a type that a step made
    (``REWmag``); a step that leaves it out earlier takes the event of
    its input at the same onset (``mag``).

    Args:
        picks: ``(recording, type, onset)`` each: the recording as the
            tuple of its five names and the onset in seconds.
        frame: The events the picks are taken from (the input of the step
            that leaves them out), or None.
        origins: Where each type comes from (``type_origins``).

    Returns:
        The picks as ``(recording, type, onset)`` of ``frame``, and those
        that ``frame`` has no event for. Of several events at the onset,
        one of the same type is taken, then the only one, then one whose
        type the picked type was made from.
    """
    picks = [(tuple(rec), name, float(t)) for rec, name, t in picks]
    if frame is None or not len(frame):
        return [], picks
    recs = frame.index.droplevel([n for n in frame.index.names if n not in LEVELS]).reorder_levels(LEVELS)
    seconds = _seconds(frame)
    names = np.asarray(frame.index.get_level_values("event_id"))
    keys = pd.MultiIndex.from_tuples([p[0] for p in picks], names=LEVELS)
    codes = keys.unique()
    rec_code = codes.get_indexer(recs)
    mapped, missing = [], []
    for (rec, name, t), code in zip(picks, codes.get_indexer(keys)):
        at = np.flatnonzero((rec_code == code) & (np.abs(seconds - t) < 1e-6))
        here = list(dict.fromkeys(names[at]))
        chain, n = [], name
        while n in origins and origins[n].source is not None and n not in chain:
            chain.append(n)
            n = origins[n].source
        chain.append(n)
        if name in here:
            mapped.append((rec, name, t))
        elif len(here) == 1:
            mapped.append((rec, here[0], t))
        elif any(c in here for c in chain):
            mapped.append((rec, next(c for c in chain if c in here), t))
        else:
            missing.append((rec, name, t))
    return mapped, missing


def group_picks(picks, reason: str = "") -> list:
    """``(recording, type, onset)`` picks as the picks of a
    ``LeaveOutEvents`` step: one per recording and type, with ``reason``."""
    grouped = {}
    for rec, name, t in picks:
        grouped.setdefault((tuple(rec), name), set()).add(float(t))
    return [(rec, name, tuple(sorted(onsets)), reason) for (rec, name), onsets in sorted(grouped.items())]


def _long_types(events: pd.DataFrame, long_s: float) -> set:
    if events is None or not len(events) or "duration" not in events:
        return set()
    medians = events["duration"].groupby(level="event_id").median()
    return set(medians.index[medians.to_numpy() >= long_s])


def _rows_of(events: pd.DataFrame, index: pd.MultiIndex) -> np.ndarray:
    """The row of the recording of each event in ``index`` (of the
    recordings drawn), or -1."""
    if not len(events):
        return np.zeros(0, dtype=np.int64)
    names = events.index.droplevel([n for n in events.index.names if n not in LEVELS])
    return index.get_indexer(names.reorder_levels(LEVELS)).astype(np.int64)


def _in_events(events: pd.DataFrame, other: pd.DataFrame, index: pd.MultiIndex) -> np.ndarray:
    """Whether each event has an event of ``other`` in its recording at
    its onset."""
    rows, other_rows = _rows_of(events, index) + 1, _rows_of(other, index) + 1
    ns = events.index.get_level_values("onset").asi8
    other_ns = other.index.get_level_values("onset").asi8
    low = min(ns.min(initial=0), other_ns.min(initial=0))
    span = int(max(ns.max(initial=0), other_ns.max(initial=0)) - low) + 1
    if span * (len(index) + 2) < 2 ** 62:
        # a hash table, several times quicker than np.isin's sort for
        # hundreds of thousands of events
        keys = pd.Series(rows * span + (ns - low))
        return keys.isin(other_rows * span + (other_ns - low)).to_numpy()
    return np.asarray(pd.MultiIndex.from_arrays([rows, ns]).isin(pd.MultiIndex.from_arrays([other_rows, other_ns])))


def raster_layers(
    keys,
    y0,
    raw: pd.DataFrame,
    shown: pd.DataFrame | None,
    origins: dict,
    *,
    rejected: dict | None = None,
    recipe: EventsRecipe | None = None,
    left_out=(),
    long_s: float = LONG_S,
    skip_types=(),
) -> RasterLayers:
    """The layers of the session raster.

    Args:
        keys: The recordings, as the tuples of their names, in the order
            of the rows.
        y0: The top of the row of each.
        raw: The events of the events files of all the recordings.
        shown: The events after the steps shown, or None when a step
            before them fails.
        origins: Where each type comes from (``type_origins``).
        rejected: The rejected intervals (``rejected_intervals``).
        recipe: The events recipe, for its stretches and time range.
        left_out: The recordings left out, as tuples of their names.
        long_s: The median duration from which a type is drawn as bands.
        skip_types: Types of the events files whose events are not drawn
            at all, not even in grey, and that get no lane: the types the
            recipe leaves out, say, which can hold most of the events.
            The time axis still reaches their last event.
    """
    keys = [tuple(k) for k in keys]
    y0 = np.asarray(y0, dtype=float)
    codes = {key: i for i, key in enumerate(keys)}
    index = pd.MultiIndex.from_tuples(keys, names=LEVELS) if keys else pd.MultiIndex.from_arrays(
        [[]] * len(LEVELS), names=LEVELS)
    end = 0.0
    skip = set(skip_types)
    if skip and len(raw):
        # the end of the events skipped too, so that the time axis does
        # not change with the types drawn
        end = float(raw.index.get_level_values("onset").max().total_seconds())
        level = raw.index.names.index("event_id")
        names = raw.index.levels[level]
        drop = np.flatnonzero(names.isin(sorted(skip)))
        if len(drop):
            raw = raw.iloc[np.flatnonzero(~np.isin(raw.index.codes[level], drop))]
    long_raw = _long_types(raw, long_s)
    long_shown = _long_types(shown, long_s)
    shown_types = sorted(set(shown.index.get_level_values("event_id"))) if shown is not None and len(shown) else []
    raw_types = sorted(set(raw.index.get_level_values("event_id"))) if len(raw) else []
    lane_of = {}
    for name in raw_types:
        if name not in long_raw:
            lane_of[name] = name
    for name in shown_types:
        if name not in long_shown:
            lane_of[name] = _root(name, origins)
    names = sorted(set(lane_of.values()))
    n = max(len(names), 1)
    margin = 0.08
    height = (1 - 2 * margin) / n
    lanes = {name: (margin + k * height + 0.12 * height, margin + (k + 1) * height - 0.12 * height)
             for k, name in enumerate(names)}

    def points(frame, name):
        rows = _rows_of(frame, index)
        ok = rows >= 0
        on = _seconds(frame)[ok]
        rows = rows[ok]
        top, bottom = lanes[lane_of[name]]
        return on, y0[rows] + top, y0[rows] + bottom, rows

    def bands(frame):
        rows = _rows_of(frame, index)
        ok = rows >= 0
        on = _seconds(frame)[ok]
        rows = rows[ok]
        duration = np.nan_to_num(frame["duration"].to_numpy(dtype=float)[ok]) if "duration" in frame else 0 * on
        return on, on + duration, y0[rows] + 0.03, y0[rows] + 0.97, rows

    ticks, spans = {}, {}
    if shown is not None and len(shown):
        type_codes, uniques = pd.factorize(shown.index.get_level_values("event_id"))
        for k, name in enumerate(uniques):
            frame = shown.iloc[np.flatnonzero(type_codes == k)]
            if name in long_shown:
                spans[name] = bands(frame)
                if len(spans[name][1]):
                    end = max(end, float(spans[name][1].max()))
            else:
                ticks[name] = points(frame, name)
                if len(ticks[name][0]):
                    end = max(end, float(ticks[name][0].max()))
    # the events of the events files that the steps shown do not hold
    gone = raw
    if shown is not None and len(shown) and len(raw):
        gone = raw.iloc[np.flatnonzero(~_in_events(raw, shown, index))]
    empty4 = tuple(np.zeros(0) for _ in range(4))
    empty5 = tuple(np.zeros(0) for _ in range(5))
    grey_ticks, grey_spans = empty4, empty5
    if len(gone):
        ids = gone.index.get_level_values("event_id")
        long_mask = np.asarray(ids.isin(sorted(long_raw)))
        type_codes, uniques = pd.factorize(ids)
        parts = [points(gone.iloc[np.flatnonzero(type_codes == k)], name)
                 for k, name in enumerate(uniques) if name not in long_raw]
        if parts:
            grey_ticks = tuple(np.concatenate([p[i] for p in parts]) for i in range(4))
        if long_mask.any():
            grey_spans = bands(gone.iloc[np.flatnonzero(long_mask)])
        if len(raw):
            end = max(end, float(_seconds(raw).max()))
    rej = empty5
    if rejected:
        parts = [(s[:, 0], s[:, 1], np.full(len(s), y0[codes[k]]), np.full(len(s), y0[codes[k]] + 1.0),
                  np.full(len(s), codes[k])) for k, s in rejected.items() if k in codes and len(s)]
        if parts:
            rej = tuple(np.concatenate([p[i] for p in parts]) for i in range(5))
            end = max(end, float(rej[1].max()))
    cut = empty5
    if recipe is not None:
        boxes = []
        for rec, a, b, _ in recipe.exclude_stretches:
            rows = range(len(keys)) if rec is None else [codes[tuple(rec)]] if tuple(rec) in codes else []
            boxes += [(a, b, r) for r in rows]
        if recipe.time_range is not None:
            start, stop = recipe.time_range
            for r in range(len(keys)):
                if start is not None and start > 0:
                    boxes.append((0.0, start, r))
                if stop is not None:
                    boxes.append((stop, np.inf, r))
        if boxes:
            a, b, r = (np.array(v) for v in zip(*boxes))
            r = r.astype(int)
            cut = (a.astype(float), b.astype(float), y0[r], y0[r] + 1.0, r)
    out = np.array([codes[tuple(k)] for k in left_out if tuple(k) in codes], dtype=int)
    if len(cut[1]):
        finite = cut[1][np.isfinite(cut[1])]
        if len(finite):
            end = max(end, float(finite.max()))
    return RasterLayers(keys, y0, lanes, lane_of, ticks, spans, grey_ticks, grey_spans, rej, cut, out, end)
