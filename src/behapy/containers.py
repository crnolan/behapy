"""What a recording is at each stage, with its metadata as fields.

- ``Raw``: the channels of one recording in raw units, as
  ``Dataset.load_raw`` returns them.
- ``Preprocessed``: one recording after ``behapy.fp.normalise``, as
  ``Dataset.preprocess`` stores it and ``Dataset.load_preprocessed``
  returns it.
- ``Derivative``: one derivative of a project, as ``Dataset.derivative``
  returns it: the table of its recordings, their events, and the dF/F of
  all recordings of a signal.
- ``Analysis``: an analysis of a derivative saved in the project, as
  ``Dataset.load_analysis`` returns it: its recipe, its tables, the
  script that makes them, and what it was made from.

Nothing here is kept in ``DataFrame.attrs``: the sampling rate, the
types and references of the channels and the fit records are fields.
"""
from __future__ import annotations

import datetime
import math
import numbers
from dataclasses import astuple, dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .dataset import Dataset, RecordingId

__all__ = ["Raw", "Preprocessed", "Derivative", "Analysis", "OldFormatError", "QUANTITIES"]

# The quantities that a preprocessed recording can hold for a signal, in
# the order of its columns. A method writes those it produces.
QUANTITIES = (
    "dff",               # dF/F, as a fraction
    "raw",               # the signal as it was normalised
    "baseline",          # the fitted baseline of the signal
    "control_raw",       # the reference channel of the signal
    "control_baseline",  # the fitted baseline of the control
    "control_ratio",     # joint: signal = baseline * control_ratio * (1 + dff)
    "highpass",          # detrend: the high-pass filtered signal
    "lowpass",           # detrend: the low-pass filtered signal
)


class OldFormatError(ValueError):
    """A derivative, or a file of one, was written before format 2.

    Such a derivative holds columns named by channel and no
    ``format_version``. This version of behapy does not read it and does
    not write into its folder.
    """


def concat_by_key(frames: dict, names) -> pd.DataFrame:
    """``pd.concat(frames, names=names)`` for frames that share the names
    of their index: the keys of ``frames`` become the first levels.

    pandas joins the levels of the frames one frame at a time, and for a
    level of times it infers a frequency on each join: seconds for the
    events of a few hundred recordings. Here the index is made once.
    Each level of the frames is joined as pandas joins it, with
    ``Index.append``, which gives a level the type of the frames that
    have rows: under pandas 3 a frame without events (a level of
    ``object``) leaves the event types ``str``, where joining them as
    columns made them ``object``.
    """
    keys = list(frames)
    names = list(names)
    if not keys:
        raise ValueError("No objects to concatenate")
    first = frames[keys[0]]
    inner = list(first.index.names)
    if any(list(f.index.names) != inner for f in frames.values()) or None in inner:
        return pd.concat(frames, names=names)
    parts = list(frames.values())
    flat = pd.concat([f.reset_index(drop=True) for f in parts], ignore_index=True)
    lengths = [len(f) for f in parts]
    outer = []
    for i in range(len(names)):
        values = np.empty(len(keys), dtype=object)
        values[:] = [k[i] if isinstance(k, tuple) else k for k in keys]
        outer.append(np.repeat(values, lengths))
    levels = [
        first.index.get_level_values(n).append(
            [f.index.get_level_values(n) for f in parts[1:]]
        )
        for n in inner
    ]
    index = pd.MultiIndex.from_arrays([*outer, *levels], names=[*names, *inner])
    return flat.set_axis(index, axis=0)


def _checked_fs(fs) -> float:
    is_number = isinstance(fs, numbers.Real) and not isinstance(fs, bool)
    if not is_number or not math.isfinite(fs) or fs <= 0:
        raise ValueError(
            f"fs must be the sampling rate in Hz, a positive number, not {fs!r}."
        )
    return float(fs)


def _checked_channels(data, types, references) -> tuple[dict, dict]:
    """The types and references of the channels of ``data``, checked.

    Returns:
        ``types`` as a dict, and ``references`` with an entry for every
        channel (None for a channel that has none).
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            f"data must be a DataFrame with one column per channel, not "
            f"{type(data).__name__}."
        )
    types = dict(types)
    references = dict(references)
    untyped = [ch for ch in data.columns if ch not in types]
    if untyped:
        raise ValueError(
            f"types has no entry for the channel(s) {untyped}; it gives each "
            "channel its type, for example 'signal' or 'isosbestic'."
        )
    for ch, ref in references.items():
        if ref is not None and ref not in data.columns:
            raise ValueError(
                f"The reference of channel {ch!r} is {ref!r}, which is not a "
                f"channel of the recording ({list(data.columns)})."
            )
    return types, {ch: references.get(ch) for ch in data.columns}


@dataclass(eq=False)
class Raw:
    """The channels of one recording, in raw units.

    Args:
        data: One column per channel, indexed by ``time``: a
            TimedeltaIndex on the clock of the recording, or seconds.
        fs: The sampling rate in Hz.
        types: Channel name to its type: ``"signal"``, or the type of a
            reference channel (``"isosbestic"``, ``"control"``,
            ``"ratiometric"``); any other text for a channel that is
            neither.
        references: Signal name to the name of its reference channel, or
            None. A channel without an entry has none.
        id: The recording, for one of a ``Dataset``; None otherwise.

    Raises:
        ValueError: If ``fs`` is not a positive finite number, a channel
            has no type, or a reference is not a channel of ``data``.
    """

    data: pd.DataFrame
    fs: float
    types: dict
    references: dict
    id: RecordingId | None = None

    def __post_init__(self):
        self.fs = _checked_fs(self.fs)
        self.types, self.references = _checked_channels(
            self.data, self.types, self.references
        )

    @property
    def signals(self) -> list:
        """The channels of type ``"signal"``, in the order of the columns."""
        return [ch for ch in self.data.columns if self.types[ch] == "signal"]

    def __repr__(self):
        return (
            f"Raw({'' if self.id is None else str(self.id) + ': '}"
            f"{len(self.data)} samples at {self.fs:g} Hz, "
            f"channels {list(self.data.columns)})"
        )


@dataclass(eq=False)
class Preprocessed:
    """One recording, normalised.

    Args:
        data: Indexed by ``time`` as the raw recording was. The columns
            have the two levels ``(signal, quantity)``. The quantities of
            a signal are those of ``QUANTITIES`` that its method
            produces: always ``dff`` (dF/F as a fraction, NaN at rejected
            samples) and ``raw`` (the signal as it was normalised);
            ``control_raw`` for a signal with a reference channel;
            ``baseline``, ``control_baseline`` and ``control_ratio`` for
            the methods that fit them; ``highpass`` and ``lowpass`` for
            ``detrend``.
        fs: The sampling rate in Hz.
        fits: Signal name to its fit record: ``method``, ``zero_level``,
            ``channels``, ``settings``, ``baselines`` and ``diagnostics``
            (``behapy.fp.normalise``).
        types: Channel name to its type, for every channel of the raw
            recording.
        references: Channel name to the name of its reference channel,
            or None. ``control_raw`` of a signal is that channel.
        id: The recording, for one of a ``Dataset``; None otherwise.
        config: The preprocess config that was applied, in its dict form
            (``PreprocessConfig.to_dict``), with the settings of the
            recording in it.
    """

    data: pd.DataFrame
    fs: float
    fits: dict
    types: dict
    references: dict
    id: RecordingId | None = None
    config: dict | None = None

    def __post_init__(self):
        self.fs = _checked_fs(self.fs)
        if not isinstance(self.data, pd.DataFrame) or self.data.columns.nlevels != 2:
            raise ValueError(
                "data must be a DataFrame with the two column levels "
                "(signal, quantity)."
            )

    @property
    def signals(self) -> list:
        """The signals, in the order of the columns."""
        return list(dict.fromkeys(self.data.columns.get_level_values(0)))

    def __getitem__(self, signal) -> pd.DataFrame:
        """The columns of one signal, named by their quantity.

        ``pre["dLight"].dff`` is the dF/F of the signal ``dLight``,
        whatever its control is called.

        Raises:
            KeyError: If the recording has no such signal.
        """
        if signal not in self.signals:
            raise KeyError(
                f"The recording has no signal {signal!r}; its signals are "
                f"{self.signals}."
            )
        return self.data[signal]

    def z(self, signal) -> pd.Series:
        """The dF/F of a signal as a z-score.

        Returns:
            ``(dff - mean) / std`` over the samples of the recording
            that are not NaN, with the sample standard deviation
            (``ddof=1``), named ``z``.
        """
        dff = self[signal]["dff"]
        z = (dff - dff.mean()) / dff.std()
        return z.rename("z")

    def __repr__(self):
        return (
            f"Preprocessed({'' if self.id is None else str(self.id) + ': '}"
            f"{len(self.data)} samples at {self.fs:g} Hz, "
            f"signals {self.signals})"
        )


@dataclass(eq=False)
class Derivative:
    """One derivative of a project, loaded.

    ``Dataset.derivative`` makes it. The samples stay on disk: ``dff``
    and ``z`` read them when they are called.

    Args:
        dataset: The project that the derivative belongs to. The raw
            recordings, the rejected intervals and the other derivatives
            are reached through it.
        name: The name of the derivative.
        recordings: One row per recording and signal, sorted, indexed by
            the five names of the recording and ``signal``. Columns:
            ``fs`` (Hz); ``method`` and ``zero_level`` of the fit;
            ``control`` and ``control_type``, the control channel that
            the method used and its type (None for a method without
            one); ``n_samples`` and ``duration_s`` of the stored
            recording; ``n_valid``, the samples at which the dF/F of the
            signal is a number; ``behapy_version``, the version that
            wrote the file.
        events: The events of the recordings, indexed by the five names,
            ``onset`` and ``event_id`` (``Dataset.load_events``). A
            recording without an events file has no rows.
    """

    dataset: Dataset
    name: str
    recordings: pd.DataFrame
    events: pd.DataFrame

    @property
    def signals(self) -> list:
        """Every signal that a recording of the derivative has, sorted."""
        return sorted(set(self.recordings.index.get_level_values("signal")))

    def _rows(self, signal) -> pd.DataFrame:
        """The rows of ``recordings`` for one signal, indexed by the five names."""
        if signal not in self.signals:
            raise KeyError(
                f"No recording of the derivative {self.name!r} has a signal "
                f"{signal!r}; its signals are {self.signals}."
            )
        return self.recordings.xs(signal, level="signal")

    def _ids(self, signal) -> list:
        from .dataset import RecordingId

        return [RecordingId(*key) for key in self._rows(signal).index]

    def load(self, rec: RecordingId) -> Preprocessed:
        """One preprocessed recording of the derivative."""
        return self.dataset.load_preprocessed(rec, self.name)

    def raw(self, rec: RecordingId) -> Raw:
        """The raw recording of a preprocessed one."""
        return self.dataset.load_raw(rec)

    def fs(self, signal) -> float:
        """The sampling rate of a signal in Hz.

        Raises:
            KeyError: If no recording has the signal.
            ValueError: If the recordings that have the signal differ in
                their sampling rate; ``recordings`` shows the rate of
                each.
        """
        rates = self._rows(signal)["fs"].value_counts().sort_index()
        if len(rates) > 1:
            found = ", ".join(f"{rate:g} Hz: {n}" for rate, n in rates.items())
            raise ValueError(
                f"The recordings of the signal {signal!r} in the derivative "
                f"{self.name!r} differ in their sampling rate ({found} "
                "recordings). 'recordings' shows the rate of each."
            )
        return float(rates.index[0])

    def _check_methods(self, signal, mixed_methods) -> None:
        if mixed_methods not in ("raise", "allow"):
            raise ValueError(
                f"mixed_methods must be 'raise' or 'allow', not {mixed_methods!r}."
            )
        methods = self._rows(signal)["method"].value_counts().sort_index()
        if len(methods) > 1 and mixed_methods == "raise":
            found = ", ".join(f"{method}: {n}" for method, n in methods.items())
            raise ValueError(
                f"The recordings of the signal {signal!r} in the derivative "
                f"{self.name!r} were normalised with different methods ({found} "
                "recordings). The zero of dF/F differs between the methods, so "
                "their dF/F does not mean the same thing. 'recordings' shows "
                "the method of each; mixed_methods='allow' returns them all."
            )

    def _series(self, signal, mixed_methods, quantity) -> pd.Series:
        self._check_methods(signal, mixed_methods)
        from .dataset import RecordingId

        parts = {}
        for rec in self._ids(signal):
            pre = self.load(rec)
            parts[astuple(rec)] = pre.z(signal) if quantity == "z" else pre[signal]["dff"]
        return pd.concat(parts, names=RecordingId.LEVELS).rename(quantity)

    def dff(self, signal, *, mixed_methods: str = "raise") -> pd.Series:
        """The dF/F of a signal in every recording that has it.

        Args:
            signal: The signal.
            mixed_methods: What to do when the recordings were normalised
                with different methods: ``"raise"``, or ``"allow"`` to
                return them all.

        Returns:
            A Series named ``dff``, indexed by the five names of the
            recording and ``time``, with the recordings in the order of
            ``recordings``. Rejected samples are NaN.

        Raises:
            KeyError: If no recording has the signal.
            ValueError: If the recordings of the signal differ in their
                method and ``mixed_methods`` is ``"raise"``.
        """
        return self._series(signal, mixed_methods, "dff")

    def z(self, signal, *, mixed_methods: str = "raise") -> pd.Series:
        """The dF/F of a signal as z-scores, each recording with its own.

        The z-score of a recording is ``Preprocessed.z``: its dF/F minus
        its mean, divided by its standard deviation. The arguments and
        errors are those of ``dff``; the Series is named ``z``.
        """
        return self._series(signal, mixed_methods, "z")

    def without(self, *recordings, **levels) -> "Derivative":
        """The derivative without some of its recordings.

        Args:
            recordings: Recordings left out one by one: each a
                ``RecordingId``, or the tuple of the values of its five
                names, as in ``without(("s4", "6", "cs", "1", "DMS"))``.
            levels: For any of the five names of a recording, one value
                or several, as in ``without(subject="s3", task=["a",
                "b"])``. A recording that has one of them is left out,
                with its events.

        Returns:
            A Derivative of the same project and name that holds the
            other recordings and their events. A value that no recording
            has leaves out nothing. ``Dataset.derivative`` with filters
            keeps recordings by their names; this leaves them out.

        Raises:
            TypeError: For a name that is not one of the five, a value
                that is not a string, or a recording that is not five
                strings.
        """
        from .dataset import RecordingId

        ones = set()
        for rec in recordings:
            key = astuple(rec) if isinstance(rec, RecordingId) else tuple(rec)
            if len(key) != len(RecordingId.LEVELS) or not all(isinstance(v, str) for v in key):
                raise TypeError(
                    f"A recording left out is a RecordingId or the five strings of its "
                    f"names ({', '.join(RecordingId.LEVELS)}), not {rec!r}."
                )
            ones.add(key)

        unknown = [name for name in levels if name not in RecordingId.LEVELS]
        if unknown:
            raise TypeError(
                f"Unknown name(s) {', '.join(map(repr, unknown))}; recordings are "
                f"named by {', '.join(RecordingId.LEVELS)}."
            )
        values = {
            name: (value,) if isinstance(value, str) else tuple(value)
            for name, value in levels.items()
        }
        for name, given in values.items():
            if not all(isinstance(v, str) for v in given):
                raise TypeError(f"The values of {name} must be strings, not {levels[name]!r}.")

        def kept(index: pd.MultiIndex) -> np.ndarray:
            keep = np.ones(len(index), dtype=bool)
            for name, given in values.items():
                keep &= ~index.get_level_values(name).isin(given)
            if ones and len(index):
                names = pd.MultiIndex.from_arrays(
                    [index.get_level_values(n) for n in RecordingId.LEVELS]
                )
                keep &= ~np.asarray(names.isin(list(ones)))
            return keep

        return replace(
            self,
            recordings=self.recordings.loc[kept(self.recordings.index)],
            events=self.events.loc[kept(self.events.index)],
        )

    def __repr__(self):
        n = len(self.recordings.index.droplevel("signal").unique())
        return (
            f"Derivative({self.name!r} of {self.dataset!r}: {n} recordings, "
            f"signals {self.signals})"
        )


@dataclass(eq=False)
class Analysis:
    """An analysis of a derivative, saved in the project.

    ``Dataset.save_analysis`` writes it to ``derivatives/<name>/`` and
    ``Dataset.load_analysis`` reads it back.

    Args:
        name: The name of the analysis, the name of its folder.
        source: The name of the derivative it analysed.
        tables: Its outputs, frames by name; empty when it was loaded
            without them.
        table_names: The names of its tables, sorted.
        recipe: The arguments of the calls that made it, in a form JSON
            holds (the recipes of ``behapy.workbench`` give theirs with
            ``recipe_to_dict``), or None.
        script: A Python script that makes the tables again, or None.
        recordings: The recordings of the source that it read, sorted.
        fingerprints: The SHA-256 of the stored files of each of those
            recordings and of its events file, by recording, when it was
            saved: ``Dataset.analysis_is_stale`` compares them with the
            files as they are.
        configs: The config each of those recordings was preprocessed
            with (``Preprocessed.config``), by recording.
        behapy_version: The version of behapy that saved it.
        saved: When it was saved, in local time: when its
            ``analysis.json`` was last written. None when not known.
    """

    name: str
    source: str
    tables: dict
    table_names: list
    recipe: dict | None
    script: str | None
    recordings: list
    fingerprints: dict
    configs: dict
    behapy_version: str
    saved: datetime.datetime | None = None

    def __repr__(self):
        return (
            f"Analysis({self.name!r} of {self.source!r}: tables {self.table_names}, "
            f"{len(self.recordings)} recordings)"
        )
