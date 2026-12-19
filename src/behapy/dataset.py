"""A project folder and the recordings in it.

``RecordingId`` is the identity of one recording: its subject, session,
task, run and label (the recording site). ``Dataset`` is one project
folder. Every file of a project that belongs to a recording is found,
read and written through it, and every path is built here, from
``RecordingId.stem``::

    <root>/
      etc/preprocess.json                      the preprocess config
      etc/columns.json                         the columns of the recordings
      etc/import/<profile>.json                an import profile
      etc/import/<profile>-<time>.csv          the plan of an import
      rawdata/sub-<subject>/ses-<session>/
        <run stem>_events.csv                  the events of a run
        fp/<stem>_channel-<channel>.npy|.json  a raw recording, per channel
        fp/<stem>.parquet|.json                a raw recording, one file
      derivatives/preprocess/sub-<subject>/ses-<session>/
        <stem>_rejected-intervals.csv          hand-made inputs to
        <stem>_preprocess.json                 preprocessing
      derivatives/<name>/
        dataset_description.json               the derivative, described
        sub-<subject>/ses-<session>/fp/
          <stem>.parquet|.json                 a preprocessed recording
      derivatives/<analysis>/                  an analysis of a derivative
        dataset_description.json               (save_analysis)
        analysis.json
        <table>.parquet
        script.py

with ``<stem>`` =
``sub-<subject>_ses-<session>_task-<task>_run-<run>_label-<label>`` and
``<run stem>`` the same without the label.

A preprocessed recording is stored in format ``FORMAT_VERSION``: the
parquet file holds the samples with the column levels ``(signal,
quantity)`` (``behapy.containers.Preprocessed``), and the JSON file
holds ``format_version``, ``behapy_version``, ``id``, ``fs``,
``n_samples``, ``duration_s``, ``n_valid`` per signal, ``types``,
``references``, ``fits`` and ``config``. A JSON file without
``format_version`` was written before this format, and so was a parquet
file without a JSON file beside it: a derivative that holds one is of
the old format, is not read and is never written into.
"""
from __future__ import annotations

import datetime
import enum
import glob
import hashlib
import json
import logging
import numbers
import os
import re
from dataclasses import astuple, dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
from intervaltree import IntervalTree

from . import __version__
from . import columns as _columns
from . import config as _config
from .containers import Analysis, Derivative, OldFormatError, Preprocessed, Raw, concat_by_key
from .fp.io import downsample
from .fp.normalise import normalise
from .fp.rejection import interval_steps, merge_kinds, reject
from .fp.steps import GAP_STEP_KINDS

__all__ = [
    "RecordingId",
    "PreprocessStatus",
    "Dataset",
    "RESERVED_DERIVATIVE",
    "FORMAT_VERSION",
    "name_problem",
    "PROFILE_RE",
]

logger = logging.getLogger(__name__)

# The folder of derivatives/ that holds the hand-made inputs to
# preprocessing. It is not a derivative and cannot be the name of one.
RESERVED_DERIVATIVE = "preprocess"

_PART = r"([^_]+)"
_STEM_RE = re.compile(
    rf"sub-{_PART}_ses-{_PART}_task-{_PART}_run-{_PART}_label-{_PART}"
)

# The format of a stored preprocessed recording, in its JSON file.
FORMAT_VERSION = 2

# The files at the top of a folder of derivatives/: the BIDS description
# of a derivative or an analysis, and what only an analysis has
_DESCRIPTION_FILE = "dataset_description.json"
_ANALYSIS_FILE = "analysis.json"
_SCRIPT_FILE = "script.py"
_BIDS_VERSION = "1.10.0"
# The preprocess configs that load_config found missing and said so:
# once for each file in a process, not at every recording
_MISSING_CONFIGS: set[Path] = set()
# The format of analysis.json
_ANALYSIS_FORMAT = 1
# The name of a table of an analysis, the stem of its parquet file
_TABLE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")

# The code that reads a derivative of the old format.
_OLD_FORMAT_READER = (
    "an earlier version of behapy reads it; this version "
    "does not. Dataset.preprocess writes the new format under another "
    "derivative name."
)


@dataclass(frozen=True, order=True)
class RecordingId:
    """The identity of one recording.

    Recordings compare and sort by their five names, in the order of
    ``LEVELS``. A whole number given for a name is converted to its
    string, so that ``run=1`` and ``run="1"`` name the same recording.
    The names are parts of file names, joined by underscores: a name
    that holds an underscore can be read and written, but the listings
    of ``Dataset``, which read the names back from the file names, do
    not find it.

    Args:
        subject: The subject.
        session: The session.
        task: The task.
        run: The run of the task within the session.
        label: The recording site, for example ``"LDMS"``.
    """

    subject: str
    session: str
    task: str
    run: str
    label: str

    # The names of the five parts, in the order of the fields. They are
    # also the names of the index levels of frames that hold several
    # recordings.
    LEVELS: ClassVar[tuple[str, ...]] = ("subject", "session", "task", "run", "label")

    def __post_init__(self):
        for level in self.LEVELS:
            value = getattr(self, level)
            is_number = isinstance(value, numbers.Integral) and not isinstance(
                value, bool
            )
            if not (is_number or isinstance(value, str)):
                raise TypeError(
                    f"The {level} of a recording must be a string, not {value!r}."
                )
            # A plain str, also for a number or a numpy string of a table row.
            object.__setattr__(self, level, str(value))

    @property
    def stem(self) -> str:
        """The start of the name of every file of the recording."""
        return f"{self.run_stem}_label-{self.label}"

    @property
    def run_stem(self) -> str:
        """The start of the name of the files of the run, which have no label."""
        return (
            f"sub-{self.subject}_ses-{self.session}_task-{self.task}_run-{self.run}"
        )

    @property
    def session_folder(self) -> str:
        """The folder of the session, relative to ``rawdata`` or a derivative."""
        return f"sub-{self.subject}/ses-{self.session}"

    @classmethod
    def from_stem(cls, stem: str) -> RecordingId:
        """The recording that a stem names; ValueError if it names none."""
        match = _STEM_RE.fullmatch(stem)
        if match is None:
            raise ValueError(f"Not the stem of a recording: {stem!r}.")
        return cls(*match.groups())

    def __str__(self):
        return self.stem


class PreprocessStatus(enum.Enum):
    """What ``Dataset.preprocess`` did with a recording.

    Only ``WRITTEN`` is true in a condition, as the True that the
    function returned before; the other members are false.
    """

    # The recording was processed and stored.
    WRITTEN = "written"
    # A result is stored and ``overwrite`` is false; nothing was written.
    EXISTS = "exists"
    # The recording has no rejections file; nothing was written.
    NO_REJECTIONS_FILE = "no_rejections_file"
    # The folder of the derivative holds data of the old format; nothing
    # was written, for this recording or any other.
    OLD_FORMAT = "old_format"

    def __bool__(self):
        return self is PreprocessStatus.WRITTEN


def _interval_list(intervals: IntervalTree) -> list:
    """Intervals as the sorted list of their [start, end], for a JSON file;
    [start, end, kind] for one marked with the kind of its step."""
    return [
        [float(i.begin), float(i.end)] + ([i.data] if i.data is not None else [])
        for i in sorted(intervals)
    ]


def _filters(filters: dict) -> dict:
    """The filters of a listing as strings; TypeError for an unknown name."""
    unknown = [key for key in filters if key not in RecordingId.LEVELS]
    if unknown:
        raise TypeError(
            f"Unknown filter(s) {', '.join(map(repr, unknown))}; recordings are "
            f"selected by {', '.join(RecordingId.LEVELS)}."
        )
    out = {}
    for key, value in filters.items():
        if value is None:
            continue
        if isinstance(value, numbers.Integral) and not isinstance(value, bool):
            value = str(value)
        if not isinstance(value, str):
            raise TypeError(f"The filter {key} must be a string, not {value!r}.")
        out[key] = str(value)
    return out


# What follows the stem in the name of a file that makes a recording.
_PARQUET = (".parquet", r"\.parquet")
_CHANNEL_NPY = ("_channel-*.npy", r"_channel-[^_]+\.npy")


def _list_stems(base: Path, filters: dict, suffixes: tuple) -> list:
    """Recordings that have a file under ``base``, each once, sorted.

    Args:
        base: ``rawdata`` or the folder of a derivative.
        filters: Level name to the value a recording must have.
        suffixes: What may follow the stem in the name of a file under
            ``sub-*/ses-*/fp/``, each as a pair of a ``glob`` pattern
            and a regular expression.

    Returns:
        A sorted list of RecordingId. A file whose name gives another
        subject or session than its folder is left out with a warning.
    """
    part = {
        level: glob.escape(filters[level]) if level in filters else "*"
        for level in RecordingId.LEVELS
    }
    stem = (
        f"sub-{part['subject']}_ses-{part['session']}_task-{part['task']}"
        f"_run-{part['run']}_label-{part['label']}"
    )
    folder = f"sub-{part['subject']}/ses-{part['session']}/fp"
    found = set()
    for pattern, tail in suffixes:
        name_re = re.compile(_STEM_RE.pattern + tail)
        for fn in base.glob(f"{folder}/{stem}{pattern}"):
            match = name_re.fullmatch(fn.name)
            if match is None:
                continue
            rec = RecordingId(*match.groups()[:5])
            if any(getattr(rec, key) != value for key, value in filters.items()):
                continue
            if fn.parent.parent.relative_to(base).as_posix() != rec.session_folder:
                logger.warning(
                    f"{fn} is not in the folder of its subject and session "
                    f"({rec.session_folder}) and is left out."
                )
                continue
            found.add(rec)
    return sorted(found)


def _check_overrides(overrides, source: str) -> dict:
    """Checked copy of the settings of one recording; ValueError that names ``source``.

    Args:
        overrides: A partial config in the dict form (``behapy.config``).
        source: The file, or what else to call the settings in a message.

    Returns:
        The settings as the config keeps them, without sections that
        hold nothing.
    """
    try:
        if isinstance(overrides, dict) and "default_derivative" in overrides:
            raise ValueError(
                "'default_derivative' cannot be set for one recording; it "
                "belongs to the config of the project."
            )
        checked = _config.check_config_dict(overrides)
    except ValueError as e:
        raise ValueError(f"{source}: {e}") from None
    return {key: value for key, value in checked.items() if value != {}}


# What a name of a recording, a channel or an events file cannot hold:
# the listings split the names of files at "_", and the rest cannot be
# in the name of a file on every system.
_BAD_NAME_RE = re.compile(r'[_/\\\s<>:"|?*\x00-\x1f]')
# The name of an import profile (etc/import/<name>.json)
PROFILE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*")
# The bytes of the start and of the end of a raw file that its
# fingerprint reads (Dataset.raw_fingerprint)
_FINGERPRINT_BYTES = 65536


def name_problem(value, what: str = "name") -> str:
    """Why a value cannot be a name of a recording, a channel or an
    events file, or ``""`` when it can.

    A name is a non-empty string without ``_``, ``/``, ``\\``, white
    space, control characters or any of ``<>:"|?*``. ``Dataset`` reads
    names back from the names of files, which it splits at ``_``.

    Args:
        value: The name.
        what: What the name is, for the message, such as ``"subject"``.
    """
    if not isinstance(value, str) or value == "":
        return f"the {what} is empty"
    bad = sorted(set(_BAD_NAME_RE.findall(value)))
    if bad:
        shown = ", ".join("white space" if c.isspace() else repr(c) for c in bad)
        return f"the {what} {value!r} holds {shown}"
    if value in (".", ".."):
        return f"the {what} cannot be {value!r}"
    return ""


def _write_atomic(fn: Path, write) -> Path:
    """Write a file through a temporary file beside it, which replaces it
    once written; ``write(file)`` writes to the binary file."""
    fn.parent.mkdir(parents=True, exist_ok=True)
    tmp = fn.with_name(fn.name + ".tmp")
    try:
        with open(tmp, "wb") as file:
            write(file)
        tmp.replace(fn)
    finally:
        if tmp.exists():
            tmp.unlink()
    return fn


def _json_bytes(data) -> bytes:
    return (json.dumps(data, indent=4) + "\n").encode("utf-8")


def _timedelta_index(data: pd.DataFrame) -> pd.DataFrame:
    """``data`` with its index, given in seconds, as a TimedeltaIndex named ``time``."""
    if not pd.api.types.is_timedelta64_dtype(data.index):
        data.index = pd.to_timedelta(data.index, unit="s")
        data.index.name = "time"
    return data


def _format_version(meta_fn: Path):
    """``format_version`` of the JSON file of a preprocessed recording.

    Returns:
        None for a file of the old format: one without the key, or one
        that is not a JSON object.
    """
    try:
        with open(meta_fn, "r") as file:
            meta = json.load(file)
    except json.JSONDecodeError:
        return None
    if not isinstance(meta, dict):
        return None
    return meta.get("format_version")


def _check_format(version, fn: Path) -> None:
    """ValueError for a ``format_version`` that this version does not read."""
    if version != FORMAT_VERSION:
        raise ValueError(
            f"{fn} has format_version {version!r}, and this version of behapy "
            f"reads and writes format {FORMAT_VERSION}: a later version wrote "
            "the file."
        )


class Dataset:
    """One project folder: raw data, the hand-made inputs to preprocessing, and its derivatives.

    - ``rawdata/`` holds the raw recordings and the events files.
    - ``derivatives/<name>/`` holds one derivative: the recordings as
      ``preprocess`` normalised them under that name.
    - ``derivatives/preprocess/`` is not a derivative. It holds the
      hand-made inputs to preprocessing, per recording: the rejected
      intervals (``<stem>_rejected-intervals.csv``) and the settings of
      the recording (``<stem>_preprocess.json``, a partial preprocess
      config). Its name is reserved: no derivative can be called
      ``preprocess``.
    - ``etc/preprocess.json`` is the preprocess config
      (``behapy.config.PreprocessConfig``).

    Where a method takes the name of a derivative and none is given, the
    name is the argument ``derivative`` of the Dataset, and without that
    the value of ``default_derivative`` in the preprocess config. With
    neither, the call raises ValueError; the one derivative of a project
    that has exactly one is not taken.

    Args:
        root: The root folder of the project.
        derivative: The name of the derivative to use where a method is
            given none.
    """

    def __init__(self, root, derivative: str | None = None):
        self.root = Path(root)
        self._derivative = derivative
        # derivative name -> the JSON files that are known to be of the
        # current format (see _old_format_file)
        self._current_format = {}

    def __repr__(self):
        if self._derivative is None:
            return f"Dataset({str(self.root)!r})"
        return f"Dataset({str(self.root)!r}, derivative={self._derivative!r})"

    # ------------------------------------------------------------------
    # Paths

    def config_path(self) -> Path:
        """Path of the preprocess config, ``etc/preprocess.json``."""
        return _config.preprocess_config_path(self.root)

    def columns_path(self) -> Path:
        """Path of the columns of the recordings, ``etc/columns.json``."""
        return self.root / "etc" / "columns.json"

    def session_path(self, rec: RecordingId, name: str | None = None) -> Path:
        """Folder of the session of a recording.

        Args:
            rec: The recording.
            name: None for the folder under ``rawdata``; otherwise the
                name of a folder of ``derivatives``, which may be
                ``"preprocess"``.
        """
        base = "rawdata" if name is None else f"derivatives/{name}"
        return self.root / base / rec.session_folder

    def raw_path(
        self, rec: RecordingId, channel: str | None = None, ext: str | None = None
    ) -> Path:
        """Path of a file of a raw recording.

        Args:
            rec: The recording.
            channel: The channel, for a recording stored per channel;
                None for a recording stored as one file.
            ext: The extension without its dot: ``"npy"`` (the default
                with a channel) or ``"parquet"`` (the default without)
                for the samples, ``"json"`` for the metadata beside them.
        """
        if channel is None:
            name = f"{rec.stem}.{ext or 'parquet'}"
        else:
            name = f"{rec.stem}_channel-{channel}.{ext or 'npy'}"
        return self.session_path(rec) / "fp" / name

    def events_path(self, rec: RecordingId, name: str = "events") -> Path:
        """Path of the events file of the run of a recording.

        The file belongs to the run and has no label in its name, so the
        recordings of one run share it.

        Args:
            rec: A recording of the run.
            name: The last part of the name of the file. ``tdt2bids``
                writes one file per epoc stream and gives it the label
                of the stream here.
        """
        return self.session_path(rec) / f"{rec.run_stem}_{name}.csv"

    def rejections_path(self, rec: RecordingId) -> Path:
        """Path of the rejections file of a recording."""
        return (
            self.session_path(rec, RESERVED_DERIVATIVE)
            / f"{rec.stem}_rejected-intervals.csv"
        )

    def overrides_path(self, rec: RecordingId) -> Path:
        """Path of the settings of one recording (see load_overrides)."""
        return (
            self.session_path(rec, RESERVED_DERIVATIVE)
            / f"{rec.stem}_preprocess.json"
        )

    def _old_settings_path(self, rec: RecordingId) -> Path:
        """Path of the settings file of earlier versions, which held two
        settings of the joint fit; ``behapy.convert`` rewrites it."""
        return (
            self.session_path(rec, RESERVED_DERIVATIVE)
            / f"{rec.stem}_joint-settings.json"
        )

    def preprocessed_path(
        self, rec: RecordingId, name: str | None = None, ext: str = "parquet"
    ) -> Path:
        """Path of a file of a preprocessed recording.

        Args:
            rec: The recording.
            name: The derivative; None for the default derivative.
            ext: ``"parquet"`` for the samples, ``"json"`` for their
                metadata.
        """
        name = self._derivative_name(name)
        return self.session_path(rec, name) / "fp" / f"{rec.stem}.{ext}"

    # ------------------------------------------------------------------
    # Config

    def has_config(self) -> bool:
        """Whether the project has its preprocess config,
        ``etc/preprocess.json``; without it ``load_config`` gives the
        default config."""
        return self.config_path().is_file()

    def load_config(self) -> _config.PreprocessConfig:
        """The preprocess config of the project.

        Returns:
            The config that ``etc/preprocess.json`` holds, with the
            default for every key that the file does not have; the
            default config for a project without the file, which is
            logged once for each file in a process. The file is not
            written: ``Dataset.create`` writes it for a new project, and
            ``save_config`` writes it.

        Raises:
            ValueError: If the file is not a preprocess config: it holds
                a section or key that the config does not have, an
                invalid method name or a value of the wrong kind
                (``PreprocessConfig.from_dict``), or it is not JSON. The
                message names the file. A file that an earlier version
                of behapy wrote holds such keys, and ``behapy convert``
                rewrites it; the message says so when the converter
                would change the file (``behapy.convert.convert_config``).
        """
        fn = self.config_path()
        try:
            with open(fn, "r") as file:
                stored = json.load(file)
        except FileNotFoundError:
            if fn.absolute() not in _MISSING_CONFIGS:
                _MISSING_CONFIGS.add(fn.absolute())
                logger.info(f"No preprocess config found at {fn}, using default config.")
            return _config.PreprocessConfig()
        except json.JSONDecodeError as e:
            raise ValueError(f"{fn} is not a preprocess config: not JSON ({e}).") from None
        try:
            return _config.PreprocessConfig.from_dict(stored)
        except ValueError as e:
            message = f"{fn} is not a preprocess config of this version of behapy: {e}"
        from .convert import convert_config

        if convert_config(stored)[0] != stored:
            message += (
                " It holds what an earlier version wrote, and the converter "
                f"changes it: 'behapy convert {self.root} --apply' (without "
                "--apply it reports what it would change)."
            )
        raise ValueError(message)

    def save_config(self, config: _config.PreprocessConfig) -> None:
        """Write the preprocess config of the project.

        Args:
            config: The config. Its dict form is checked before anything
                is written, and written as ``etc/preprocess.json``.

        Raises:
            TypeError: If ``config`` is not a PreprocessConfig.
            ValueError: If it holds a value that ``from_dict`` refuses;
                the file is then left as it is.
        """
        if not isinstance(config, _config.PreprocessConfig):
            raise TypeError(
                "config must be a behapy.config.PreprocessConfig, not "
                f"{type(config).__name__}; PreprocessConfig.from_dict makes "
                "one from a dict."
            )
        stored = _config.PreprocessConfig.from_dict(config.to_dict()).to_dict()
        fn = self.config_path()
        fn.parent.mkdir(parents=True, exist_ok=True)
        with open(fn, "w", newline="\n") as file:
            json.dump(stored, file, indent=4)
        _MISSING_CONFIGS.discard(fn.absolute())
        logger.debug(f"Saved preprocess config to {fn}")

    # ------------------------------------------------------------------
    # Columns

    def load_columns(self) -> list:
        """The columns of the recordings of the project.

        A column gives every recording a value that some of its levels
        decide, such as the region of its label (``behapy.columns``).

        Returns:
            The ``behapy.columns.Column`` that ``etc/columns.json``
            holds, in its order; an empty list for a project without
            the file.

        Raises:
            ValueError: If the file is not JSON, or not columns
                (``behapy.columns.columns_from_json``); the message
                names the file.
        """
        fn = self.columns_path()
        try:
            with open(fn, "r", encoding="utf-8") as file:
                stored = json.load(file)
        except FileNotFoundError:
            return []
        except json.JSONDecodeError as e:
            raise ValueError(f"{fn} is not the columns of a project: not JSON ({e}).") from None
        try:
            return _columns.columns_from_json(stored)
        except (TypeError, ValueError) as e:
            raise ValueError(f"{fn} is not the columns of a project: {e}") from None

    def save_columns(self, columns) -> None:
        """Write the columns of the recordings of the project.

        Args:
            columns: The ``behapy.columns.Column`` of the project, in the
                order to keep, written as ``etc/columns.json``; none
                writes a file without columns.

        Raises:
            TypeError: If one is not a Column.
            ValueError: If two have the same name; the file is then left
                as it is.
        """
        stored = _columns.columns_to_json(columns)
        _write_atomic(self.columns_path(), lambda file: file.write(_json_bytes(stored)))

    # ------------------------------------------------------------------
    # Raw data

    def recordings(self, **filters) -> list[RecordingId]:
        """The raw recordings of the project, each once, sorted.

        A recording is listed when ``rawdata/sub-<subject>/
        ses-<session>/fp/`` holds its parquet file or the ``.npy`` file
        of one of its channels.

        Args:
            **filters: Any of ``subject``, ``session``, ``task``, ``run``
                and ``label``, each with the value that the recordings
                must have. Another name raises TypeError.
        """
        return _list_stems(
            self.root / "rawdata", _filters(filters), (_PARQUET, _CHANNEL_NPY)
        )

    def _channel_files(self, rec: RecordingId) -> list[tuple[str, Path]]:
        """(channel, path of its ``.npy`` file) of a recording stored per channel.

        The channels are sorted by their names, which is the order of
        the columns of ``load_raw``.
        """
        prefix = f"{rec.stem}_channel-"
        folder = self.session_path(rec) / "fp"
        channels = []
        for fn in folder.glob(f"{glob.escape(prefix)}*.npy"):
            channel = fn.name[len(prefix):-len(".npy")]
            if channel and "_" not in channel:
                channels.append((channel, fn))
        return sorted(channels)

    def load_raw(self, rec: RecordingId) -> Raw:
        """Load the raw channels of one recording.

        A recording stored as one parquet file is read from it; otherwise
        its channels are read from their ``.npy`` files.

        Args:
            rec: The recording.

        Returns:
            A ``behapy.containers.Raw``. Its ``data`` has one column per
            channel, sorted by the names of the channels, and a
            TimedeltaIndex named ``time`` on the clock of the recording,
            which starts at the start time of the recording. ``fs`` is
            the sampling rate in Hz, ``types`` and ``references`` are
            those of the channels, and ``id`` is ``rec``.

            Channels that differ in length are all cut to the shortest,
            and one warning gives the length of each.

        Raises:
            FileNotFoundError: The recording has neither a parquet file
                nor a channel file.
            ValueError: The channels differ in their sampling rate or
                their start time, or the JSON file of a recording stored
                as one parquet file lacks ``fs``, ``types`` or
                ``references``.
        """
        data_fn = self.raw_path(rec)
        if data_fn.exists():
            data = _timedelta_index(pd.read_parquet(data_fn))
            meta_fn = self.raw_path(rec, ext="json")
            with open(meta_fn, "r") as file:
                meta = json.load(file)
            missing = [key for key in ("fs", "types", "references") if key not in meta]
            if missing:
                raise ValueError(
                    f"{meta_fn} does not hold {', '.join(missing)}, which a raw "
                    "recording needs."
                )
            return Raw(
                data=data[sorted(data.columns)],
                fs=meta["fs"],
                types=meta["types"],
                references=meta["references"],
                id=rec,
            )

        channels = self._channel_files(rec)
        if not channels:
            raise FileNotFoundError(
                f"No raw data for recording {rec}: neither {data_fn} nor a "
                f"channel file {self.raw_path(rec, '*')} exists."
            )
        samples = {}
        t0 = None
        fs = None
        channel_types = {}
        references = {}
        for channel, fn in channels:
            with open(self.raw_path(rec, channel, "json")) as file:
                meta = json.load(file)
            samples[channel] = np.load(fn).astype(np.float64)
            if fs is None:
                fs = meta["fs"]
            if t0 is None:
                t0 = meta["start_time"]
            if (fs != meta["fs"]) or (t0 != meta["start_time"]):
                raise ValueError(
                    "Unequal sample frequencies and/or start times "
                    f"for recording {rec}"
                )
            if "type" in meta:
                channel_types[channel] = meta["type"]
            elif channel in ["iso", "isos", "isosbestic"]:
                channel_types[channel] = "isosbestic"
            else:
                channel_types[channel] = "unknown"
            if (
                "reference" in meta
                and meta["reference"] is not None
                and meta["reference"] != ""
            ):
                references[channel] = meta["reference"]
            else:
                references[channel] = None

        lengths = {channel: d.shape[0] for channel, d in samples.items()}
        n = min(lengths.values())
        if any(length != n for length in lengths.values()):
            logger.warning(
                f"The channels of recording {rec} differ in length ("
                + ", ".join(f"{channel}: {length}" for channel, length in lengths.items())
                + f" samples); all are cut to the shortest, {n} samples."
            )
        t = pd.Index(np.arange(n) / fs + t0, name="time")
        time = pd.to_timedelta(t, unit="s")
        time.name = "time"
        data = pd.DataFrame(
            {channel: d[:n] for channel, d in samples.items()}, index=time
        )
        return Raw(
            data=data, fs=fs, types=channel_types, references=references, id=rec
        )

    # ------------------------------------------------------------------
    # Writing raw recordings and events (the importers, behapy.simulate)

    def _check_names(self, rec: RecordingId, channel: str | None = None) -> None:
        problems = [name_problem(getattr(rec, level), level) for level in RecordingId.LEVELS]
        if channel is not None:
            problems.append(name_problem(channel, "channel"))
        problems = [p for p in problems if p]
        if problems:
            raise ValueError(f"Recording {rec} cannot be written: {'; '.join(problems)}.")

    def save_raw_channel(
        self,
        rec: RecordingId,
        channel: str,
        samples,
        fs: float,
        *,
        start_time: float = 0.0,
        channel_type: str = "signal",
        reference: str | None = None,
        source: dict | None = None,
        overwrite: bool = False,
    ) -> Path:
        """Write one channel of a raw recording, as ``load_raw`` reads it.

        The samples go to ``<stem>_channel-<channel>.npy`` with their
        dtype, and a JSON file beside it holds ``fs``, ``start_time``,
        ``type``, ``reference`` (when there is one) and ``source`` (when
        given). Each file is written to a temporary file first, the JSON
        file before the samples, so that a listing never finds a
        channel without its JSON file.

        Args:
            rec: The recording.
            channel: The name of the channel.
            samples: A 1-D array.
            fs: The sampling rate in Hz.
            start_time: The time of the first sample in seconds, on the
                clock of the recording.
            channel_type: ``"signal"``, the type of a reference channel
                (``"isosbestic"``, ``"control"``, ``"ratiometric"``), or
                any other text for a channel that is neither.
            reference: The channel that is the reference of this one.
            source: Where the samples came from (see ``raw_sources``).
            overwrite: Whether to replace the files of the channel.

        Returns:
            The path of the ``.npy`` file.

        Raises:
            ValueError: A name of the recording or the channel cannot be
                read back from file names (``name_problem``), the samples
                are not 1-D, ``fs`` is not a positive finite number, or
                the recording is stored as one parquet file.
            FileExistsError: The channel has a file and ``overwrite`` is
                false.
        """
        self._check_names(rec, channel)
        samples = np.asarray(samples)
        if samples.ndim != 1:
            raise ValueError(
                f"The samples of channel {channel} of {rec} are not one row of "
                f"numbers (shape {samples.shape})."
            )
        fs = float(fs)
        if not (np.isfinite(fs) and fs > 0):
            raise ValueError(f"The sampling rate of channel {channel} of {rec} is {fs}.")
        if self.raw_path(rec).exists():
            raise ValueError(
                f"Recording {rec} is stored as one parquet file ({self.raw_path(rec)}); "
                "a channel file beside it would not be read."
            )
        data_fn = self.raw_path(rec, channel, "npy")
        meta_fn = self.raw_path(rec, channel, "json")
        if not overwrite and (data_fn.exists() or meta_fn.exists()):
            raise FileExistsError(f"Channel {channel} of recording {rec} exists ({data_fn}).")
        meta = {"fs": fs, "start_time": float(start_time), "type": channel_type}
        if reference is not None and reference != "":
            meta["reference"] = reference
        if source is not None:
            meta["source"] = source
        _write_atomic(meta_fn, lambda file: file.write(_json_bytes(meta)))
        _write_atomic(data_fn, lambda file: np.save(file, samples, allow_pickle=False))
        return data_fn

    def save_raw(
        self, rec: RecordingId, raw: Raw, *, sources: dict | None = None,
        overwrite: bool = False,
    ) -> list[Path]:
        """Write the channels of a raw recording, one ``.npy`` and one JSON
        file per channel (``save_raw_channel``).

        Every channel is checked before the first file is written.

        Args:
            rec: The recording.
            raw: Its channels. The start time is the first time of its
                index.
            sources: Channel name to where its samples came from.
            overwrite: Whether to replace files of the channels.

        Returns:
            The paths of the ``.npy`` files, in the order of the columns.

        Raises:
            ValueError, FileExistsError: As ``save_raw_channel``, for
                any channel, before anything is written.
        """
        for channel in raw.data.columns:
            self._check_names(rec, str(channel))
            if not overwrite and self.raw_path(rec, str(channel), "npy").exists():
                raise FileExistsError(
                    f"Channel {channel} of recording {rec} exists "
                    f"({self.raw_path(rec, str(channel), 'npy')})."
                )
        start = 0.0
        if len(raw.data.index):
            first = raw.data.index[0]
            start = first.total_seconds() if isinstance(first, pd.Timedelta) else float(first)
        sources = sources or {}
        return [
            self.save_raw_channel(
                rec, str(channel), raw.data[channel].to_numpy(), raw.fs,
                start_time=start, channel_type=raw.types[channel],
                reference=raw.references.get(channel), source=sources.get(channel),
                overwrite=overwrite,
            )
            for channel in raw.data.columns
        ]

    def raw_sources(self, rec: RecordingId) -> dict:
        """Where the channels of a raw recording came from.

        Returns:
            Channel name to the ``source`` that its JSON file holds (a
            dict written by an importer: the format, the path of the
            source, the store, when it was imported...), or None for a
            channel written without one. Empty for a recording stored as
            one parquet file, or without channels.
        """
        sources = {}
        for channel, _ in self._channel_files(rec):
            try:
                with open(self.raw_path(rec, channel, "json"), "r", encoding="utf-8") as file:
                    sources[channel] = json.load(file).get("source")
            except (OSError, ValueError):
                sources[channel] = None
        return sources

    def raw_fingerprint(self, rec: RecordingId) -> str:
        """A fingerprint of the raw files of a recording, which changes
        when they are written again with other data.

        It is made of the name and the size of each file, all of a JSON
        file, and the first and last 64 KiB of a file of samples, so that
        it costs little for long recordings: a change that keeps the
        size and both ends of every file is not seen. ``""`` when the
        recording has no raw files.
        """
        files = []
        if self.raw_path(rec).exists():
            files = [self.raw_path(rec), self.raw_path(rec, ext="json")]
        else:
            for channel, fn in self._channel_files(rec):
                files += [fn, self.raw_path(rec, channel, "json")]
        if not files:
            return ""
        digest = hashlib.sha256()
        for fn in files:
            try:
                size = fn.stat().st_size
            except OSError:
                digest.update(f"{fn.name}:missing;".encode())
                continue
            digest.update(f"{fn.name}:{size}:".encode())
            with open(fn, "rb") as file:
                if fn.suffix == ".json" or size <= 2 * _FINGERPRINT_BYTES:
                    digest.update(file.read())
                else:
                    digest.update(file.read(_FINGERPRINT_BYTES))
                    file.seek(-_FINGERPRINT_BYTES, 2)
                    digest.update(file.read())
        return digest.hexdigest()

    def save_events(
        self,
        rec: RecordingId,
        events: pd.DataFrame,
        *,
        name: str = "events",
        source: dict | None = None,
        overwrite: bool = False,
    ) -> Path:
        """Write the events file of the run of a recording.

        The file is ``<run stem>_<name>.csv`` with the columns
        ``onset`` (seconds), ``duration``, ``event_id`` and any other
        column of ``events``, sorted by onset. ``load_events`` reads it.
        With ``source``, a JSON file beside it (``<run stem>_<name>
        .json``) holds where the events came from; without, such a file
        is removed when the events file is replaced.

        Args:
            rec: A recording of the run.
            events: The events: ``onset`` as a column or a level of the
                index (a Timedelta or seconds), ``event_id`` as a column
                or a level, and ``duration`` (0 when it is missing).
            name: The name of the events file: ``"events"`` for the
                events that ``load_events`` reads by default.
            source: Where the events came from (``events_source``).
            overwrite: Whether to replace the file.

        Returns:
            The path of the events file.

        Raises:
            ValueError: A name of the run, or ``name``, cannot be read
                back from file names, or the events have no ``onset`` or
                ``event_id``.
            FileExistsError: The file exists and ``overwrite`` is false.
        """
        self._check_names(rec)
        problem = name_problem(name, "name of the events file")
        if problem:
            raise ValueError(f"The events of {rec.run_stem} cannot be written: {problem}.")
        fn = self.events_path(rec, name)
        if fn.exists() and not overwrite:
            raise FileExistsError(f"The events file {fn} exists.")
        table = events.reset_index()
        table = table.drop(columns=[c for c in table.columns if c in ("index", "level_0")])
        missing = [c for c in ("onset", "event_id") if c not in table.columns]
        if missing:
            raise ValueError(
                f"The events of {rec.run_stem} have no {' and no '.join(missing)}."
            )
        onset = table["onset"]
        if pd.api.types.is_timedelta64_dtype(onset):
            onset = onset.dt.total_seconds()
        table["onset"] = onset.astype(float)
        if "duration" not in table.columns:
            table["duration"] = 0.0
        columns = ["onset", "duration", "event_id"]
        table = table[columns + [c for c in table.columns if c not in columns]]
        table = table.sort_values("onset", kind="stable")
        buffer = table.to_csv(index=False, na_rep="n/a", lineterminator="\n")
        _write_atomic(fn, lambda file: file.write(buffer.encode("utf-8")))
        sidecar = fn.with_suffix(".json")
        if source is not None:
            _write_atomic(sidecar, lambda file: file.write(_json_bytes({"source": source})))
        elif sidecar.exists():
            sidecar.unlink()
        return fn

    def events_source(self, rec: RecordingId, name: str = "events") -> dict | None:
        """Where the events file of a run came from: the ``source`` of the
        JSON file beside it, or None without one."""
        sidecar = self.events_path(rec, name).with_suffix(".json")
        try:
            with open(sidecar, "r", encoding="utf-8") as file:
                return json.load(file).get("source")
        except (OSError, ValueError):
            return None

    def events_names(self, rec: RecordingId) -> list[str]:
        """The names of the events files of the run of a recording, sorted:
        ``"events"`` for the file that ``load_events`` reads by default,
        and others such as ``"sync"``."""
        prefix = f"{rec.run_stem}_"
        folder = self.session_path(rec)
        names = []
        for fn in folder.glob(f"{glob.escape(prefix)}*.csv"):
            name = fn.name[len(prefix):-len(".csv")]
            if name and not name_problem(name):
                names.append(name)
        return sorted(names)

    # ------------------------------------------------------------------
    # Events

    def _load_run_events(self, rec: RecordingId, name: str = "events") -> pd.DataFrame:
        fn = self.events_path(rec, name)
        if not fn.exists():
            raise FileNotFoundError(f"Events file {fn} does not exist")
        events = pd.read_csv(fn, index_col=0)
        events.index = pd.to_timedelta(events.index, unit="s")
        if "event_id" not in events.columns:
            raise ValueError(f"Events file {fn} has no column event_id")
        events = events.set_index("event_id", append=True)
        shared = int(events.index.duplicated(keep=False).sum())
        if shared:
            logger.warning(
                f"{shared} events of {fn} share their onset and event_id "
                "with another event. All of them are returned; a join on "
                "the index of the events repeats the rows of such events."
            )
        return events.sort_index()

    def load_events(
        self, rec: RecordingId | None = None, *, name: str = "events", **filters
    ) -> pd.DataFrame:
        """Load the events of one run, or of every raw recording.

        Args:
            rec: A recording. Its events are those of its run; two
                recordings of one run share the events file.
            name: Which events file of the run: ``"events"``, or another
                name that ``events_names`` lists, such as ``"sync"``.
            **filters: Without ``rec``: any of ``subject``, ``session``,
                ``task``, ``run`` and ``label``, as for ``recordings``.

        Returns:
            An events frame, sorted by its index, with the column
            ``duration`` and any other column of the events file. With
            ``rec``, the events of its run, indexed by ``onset`` (a
            Timedelta on the clock of the recording) and ``event_id``,
            the type of the event. Without it, the events of every raw
            recording that the filters select, indexed by the five
            names of the recording, ``onset`` and ``event_id``.

            Two events of one type at one onset are both returned, so
            the index need not be unique. For a file that holds such
            events one warning gives their number.

        Raises:
            FileNotFoundError: A recording has no events file, or, without
                ``rec``, no raw recording is selected.
            ValueError: An events file has no column ``event_id``.
        """
        if rec is not None:
            if filters:
                raise TypeError("Give a recording or filters, not both.")
            return self._load_run_events(rec, name)
        recordings = self.recordings(**filters)
        if not recordings:
            selected = _filters(filters)
            raise FileNotFoundError(
                f"No raw recording under {self.root / 'rawdata'}"
                + (f" matches {selected}." if selected else ".")
            )
        # the recordings of a run share its events file: read it once
        files = {}
        events = {}
        for r in recordings:
            fn = self.events_path(r, name)
            if fn not in files:
                files[fn] = self._load_run_events(r, name)
            events[astuple(r)] = files[fn]
        return concat_by_key(events, RecordingId.LEVELS)

    # ------------------------------------------------------------------
    # The hand-made inputs to preprocessing

    def load_rejections(self, rec: RecordingId) -> IntervalTree | None:
        """Read the rejected intervals of one recording from its rejections file.

        Args:
            rec: The recording.

        Returns:
            None when the recording has no rejections file. Otherwise an
            IntervalTree of the rejected intervals, in seconds on the
            clock of the recording, each with the kind of its step as
            its ``data``: ``"instrument"``, ``"keep"`` or None (the
            column ``step`` of the file; None for an empty cell or a
            file without the column). A file without intervals gives a
            tree without intervals, whether it holds the header only or
            nothing at all. So None says that nobody has saved intervals
            for the recording, and a tree without intervals that nothing
            in it is rejected.

        Raises:
            ValueError: If the column ``step`` holds anything but
                ``instrument``, ``keep`` or nothing.
        """
        fn = self.rejections_path(rec)
        if not fn.exists():
            return None
        try:
            rej = pd.read_csv(fn, dtype={"step": "string"})
        except pd.errors.EmptyDataError:
            # A file without any content.
            return IntervalTree()
        kinds = [None] * len(rej)
        if "step" in rej:
            kinds = [None if pd.isna(k) or not str(k).strip() else str(k).strip() for k in rej["step"]]
            wrong = sorted({k for k in kinds if k is not None and k not in GAP_STEP_KINDS})
            if wrong:
                raise ValueError(
                    f"The column 'step' of {fn} holds {', '.join(map(repr, wrong))}; it holds "
                    f"{' or '.join(map(repr, GAP_STEP_KINDS))} for a rejected interval whose step is "
                    "of that kind, or nothing."
                )
        intervals = [
            (r.start_time, r.end_time, kind) for r, kind in zip(rej.itertuples(), kinds)
        ]
        return IntervalTree.from_tuples(intervals)

    def save_rejections(self, rec: RecordingId, intervals: IntervalTree) -> None:
        """Write the rejected intervals of one recording to its rejections file.

        The file is ``<stem>_rejected-intervals.csv`` in
        ``derivatives/preprocess/sub-<subject>/ses-<session>/``, with the
        columns ``start_time`` and ``end_time`` and one row per interval,
        sorted, so that the same intervals give the same file. When an
        interval carries the kind of its step (its ``data``,
        ``"instrument"`` or ``"keep"``), the file has a third column,
        ``step``, which holds it, empty for the others. An existing file
        is replaced.

        Args:
            rec: The recording.
            intervals: An IntervalTree of the intervals to reject, in
                seconds on the clock of the recording. Overlapping
                intervals are merged, in ``intervals`` itself; the kind
                of merged intervals is ``"instrument"`` if one of them
                is, else ``"keep"`` if one is
                (``behapy.fp.rejection.merge_kinds``). A tree
                without intervals writes a file that holds the header
                only: it records that the recording was looked at and
                that nothing is rejected, and ``preprocess`` processes
                such a recording.

        Raises:
            ValueError: If an interval carries anything but a kind or
                None; nothing is written then.
        """
        fn = self.rejections_path(rec)
        intervals.merge_overlaps(data_reducer=merge_kinds)
        interval_steps(intervals)  # checks the kinds
        rows = sorted(intervals)
        if any(i.data is not None for i in rows):
            df = pd.DataFrame.from_records(
                [(i.begin, i.end, i.data) for i in rows],
                columns=["start_time", "end_time", "step"],
            )
        else:
            df = pd.DataFrame.from_records(
                [(i.begin, i.end) for i in rows], columns=["start_time", "end_time"]
            )
        fn.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(fn, index=False, lineterminator="\n")

    def load_overrides(self, rec: RecordingId) -> dict:
        """Load the settings that belong to one recording.

        The file lies beside the rejected intervals of the recording
        (``overrides_path``) and holds a partial preprocess config in
        the dict form (``behapy.config``), for example
        ``{"joint": {"reference_window": [300, 900]}}``,
        ``{"normalisation": {"isosbestic": "sequential"}}``,
        ``{"downsample_factor": 16}`` or ``{"reject_start_s": 10}``. It
        may hold any key of the config except ``default_derivative``.
        Times are in seconds on the clock of the recording, as the
        rejected intervals are.

        In ``preprocess`` these values replace those of the config of
        the project for this recording
        (``PreprocessConfig.with_overrides``); the other keys, those of
        the same section among them, keep the values of the project.

        Returns:
            The settings that the file holds, checked; an empty dict if
            there is no file.

        Raises:
            ValueError: If the file holds a key that the config does not
                have, ``default_derivative``, an invalid method name or
                a value of the wrong kind. The message names the file.
        """
        fn = self.overrides_path(rec)
        if not fn.exists():
            return {}
        with open(fn, "r") as file:
            try:
                overrides = json.load(file)
            except json.JSONDecodeError as e:
                raise ValueError(f"{fn}: not JSON ({e}).") from None
        return _check_overrides(overrides, str(fn))

    def save_overrides(self, rec: RecordingId, overrides: dict) -> None:
        """Save the settings that belong to one recording.

        Args:
            rec: The recording.
            overrides: A partial preprocess config in the dict form (see
                load_overrides). An empty dict removes the file.

        Raises:
            ValueError: As load_overrides; nothing is written then.
        """
        fn = self.overrides_path(rec)
        overrides = _check_overrides(overrides, "The settings of a recording")
        if not overrides:
            fn.unlink(missing_ok=True)
            return
        fn.parent.mkdir(parents=True, exist_ok=True)
        with open(fn, "w", newline="\n") as file:
            json.dump(overrides, file, indent=4)

    def update_overrides(
        self, rec: RecordingId, changes: dict | None = None, *, remove=()
    ) -> dict:
        """Change some settings of one recording and keep the others.

        The settings file is read (``load_overrides``); the keys of
        ``changes`` replace those of the file, key by key within a
        section, so that the other keys of the section stay; the keys
        named in ``remove`` are taken out, so that the recording gets the
        values of the project for them again; and the result is written
        with ``save_overrides``. A section left without keys is dropped,
        and the file is removed when nothing is left. The dashboard
        writes the seconds rejected at the start and the reference
        window of a recording this way.

        Args:
            rec: The recording.
            changes: A partial config in the dict form, for example
                ``{"joint": {"reference_window": [300, 900]}}``; None for
                none.
            remove: The names of the keys to take out: ``"section.key"``
                for a key of a section (``"joint.reference_window"``), the key
                for a key outside one (``"downsample_factor"``), or the
                name of a section for all of its keys (``"joint"``). One
                name can be given as a string. A key that the file does
                not hold is passed over.

        Returns:
            The settings that the file holds now, as ``load_overrides``
            returns them: ``{}`` when it was removed.

        Raises:
            ValueError: If the settings file does not load, ``changes``
                holds a key or value that the file cannot hold,
                ``remove`` names a key that the config does not have, or
                a key is both changed and removed. Nothing is written
                then.
        """
        if isinstance(remove, str):
            remove = (remove,)
        remove = list(remove)
        known = {f.name for f in _config.CONFIG_FIELDS}
        sections = {f.section for f in _config.CONFIG_FIELDS} - {None}
        unknown = [name for name in remove if name not in known | sections]
        if unknown:
            raise ValueError(
                f"Cannot remove {', '.join(map(repr, unknown))}: not a key of the "
                "settings of a recording (behapy.config.CONFIG_FIELDS lists them) "
                f"or a section ({', '.join(sorted(sections))})."
            )
        changes = _check_overrides(
            {} if changes is None else changes, "The changes to the settings of a recording"
        )
        changed = {
            f"{key}.{item}" if isinstance(value, dict) else key
            for key, value in changes.items()
            for item in (value if isinstance(value, dict) else [None])
        }
        both = [
            name
            for name in remove
            if name in changed or any(c.startswith(f"{name}.") for c in changed)
        ]
        if both:
            raise ValueError(
                f"{', '.join(map(repr, both))} would be both changed and removed."
            )
        settings = self.load_overrides(rec)
        for key, value in changes.items():
            if isinstance(value, dict):
                settings[key] = {**settings.get(key, {}), **value}
            else:
                settings[key] = value
        for name in remove:
            section, _, key = name.partition(".")
            if key:
                settings.get(section, {}).pop(key, None)
            else:
                settings.pop(section, None)
        settings = _check_overrides(settings, f"The settings of {rec}")
        self.save_overrides(rec, settings)
        return settings

    # ------------------------------------------------------------------
    # Derivatives

    def derivatives(self) -> list[str]:
        """The names of the derivatives that hold preprocessed data, sorted.

        A folder of ``derivatives/`` is listed when it holds at least one
        ``sub-*/ses-*/fp/*.parquet``, so folders of other tools are not.
        ``preprocess`` is never listed: it holds the hand-made inputs to
        preprocessing. Nor is an analysis (``analyses``).
        """
        base = self.root / "derivatives"
        if not base.is_dir():
            return []
        return sorted(
            folder.name
            for folder in base.iterdir()
            if folder.is_dir()
            and folder.name != RESERVED_DERIVATIVE
            and not (folder / _ANALYSIS_FILE).exists()
            and any(folder.glob("sub-*/ses-*/fp/*.parquet"))
        )

    @property
    def default_derivative(self) -> str:
        """The derivative that is used where a method is given no name.

        It is the argument ``derivative`` of the Dataset, and without
        that the value of ``default_derivative`` in the preprocess
        config. Raises ValueError, with the derivatives found, when
        neither names one.
        """
        return self._derivative_name(None)

    def _derivative_name(
        self, name: str | None, config: _config.PreprocessConfig | None = None
    ) -> str:
        """The name of the derivative that a call means; ValueError if it has none.

        Args:
            name: The name given to the call, or None.
            config: The preprocess config, if the caller has loaded it.
        """
        source = "The derivative name"
        if name is None:
            name = self._derivative
            source = "The argument 'derivative' of the Dataset"
        if name is None:
            if config is None:
                config = self.load_config()
            name = config.default_derivative
            source = f"'default_derivative' in {self.config_path()}"
        if name is None:
            found = self.derivatives()
            raise ValueError(
                "No derivative is named: give its name, give the Dataset the "
                "argument 'derivative', or set 'default_derivative' in "
                f"{self.config_path()}. Derivatives found in "
                f"{self.root / 'derivatives'}: "
                + (", ".join(found) if found else "none")
                + "."
            )
        if (
            not isinstance(name, str)
            or not name
            or name in (".", "..")
            or "/" in name
            or "\\" in name
        ):
            raise ValueError(
                f"{source} must be the name of a folder of derivatives/, "
                f"not {name!r}."
            )
        if name == RESERVED_DERIVATIVE:
            raise ValueError(
                f"{source} is '{RESERVED_DERIVATIVE}', which is reserved: "
                f"derivatives/{RESERVED_DERIVATIVE} holds the rejected intervals "
                "and the settings per recording, not a derivative. Please "
                "choose a different name."
            )
        return name

    def effective_config(
        self, rec: RecordingId, *, overrides: dict | None = None
    ) -> _config.PreprocessConfig:
        """The config that ``preprocess`` applies to one recording.

        It is the config of the project with the settings of the
        recording in them (``PreprocessConfig.with_overrides``): a key
        that the settings hold has their value, and every other key
        that of the project.

        Args:
            rec: The recording.
            overrides: The settings of the recording, a partial config in
                the dict form (see ``load_overrides``). None reads them
                from its settings file; a dict stands for the file, for
                example settings that are not saved yet, and ``{}`` gives
                the config of the project.

        Returns:
            A new PreprocessConfig.

        Raises:
            ValueError: If the config of the project does not load, the
                settings hold a key or value that the file cannot hold
                (the message names the file when they are read from it),
                or, when the file is read, the recording still has a
                settings file of an earlier version
                (``<stem>_joint-settings.json``), which ``preprocess``
                refuses too and ``behapy convert`` rewrites.
        """
        return self._effective_config(rec, self.load_config(), overrides)

    def _effective_config(
        self, rec: RecordingId, config: _config.PreprocessConfig, overrides
    ) -> _config.PreprocessConfig:
        """``config`` with the settings of the recording in it (effective_config)."""
        if overrides is None:
            old_settings = self._old_settings_path(rec)
            if old_settings.exists():
                raise ValueError(
                    f"{old_settings} is a settings file of an earlier version of "
                    "behapy, and this recording is not processed while it is "
                    "there: its settings would be left out. "
                    f"'behapy convert {self.root} --apply' rewrites it as "
                    f"{self.overrides_path(rec).name}."
                )
            overrides = self.load_overrides(rec)
        else:
            overrides = _check_overrides(overrides, f"The settings given for {rec}")
        # The settings that belong to this recording replace those of the
        # config of the project, which apply to every recording.
        if overrides:
            logger.info(f"Settings of this recording: {overrides}")
            config = config.with_overrides(overrides)
        return config

    def normalise(
        self,
        rec: RecordingId,
        *,
        intervals: IntervalTree | None = None,
        overrides: dict | None = None,
    ) -> Preprocessed:
        """Normalise one recording as ``preprocess`` does, and store nothing.

        The raw recording is downsampled by the factor of its config
        (``effective_config``), the samples in the rejected intervals and
        in the first ``reject_start_s`` seconds are set to NaN
        (``behapy.fp.reject``), and each signal channel is
        normalised (``behapy.fp.normalise``), with the kinds of the steps
        that the intervals carry (``load_rejections``) as its
        ``interval_steps``. ``preprocess`` stores what
        this returns, so with the same files the two are equal to the
        last bit. It is the preview of a front end, which can pass
        intervals and settings that are not saved yet.

        Args:
            rec: The recording.
            intervals: The rejected intervals, in seconds on the clock of
                the recording, each with the kind of its step or None as
                its ``data`` (as ``load_rejections`` gives them). None
                reads the rejections file. A
                recording without one is then normalised with nothing
                rejected, and a warning says that ``preprocess`` does not
                process it.
            overrides: The settings of the recording; None reads its
                settings file. As in ``effective_config``.

        Returns:
            A ``behapy.containers.Preprocessed``, as ``load_preprocessed``
            returns the stored recording.

        Raises:
            FileNotFoundError: The recording has no raw data.
            ValueError: As ``effective_config``, or when a method cannot
                normalise the recording.
        """
        config = self.load_config()
        if intervals is None:
            intervals = self.load_rejections(rec)
            if intervals is None:
                logger.warning(
                    f"Recording {rec} has no rejections file: it is normalised "
                    "with nothing rejected, and preprocess does not process it "
                    "until the file exists."
                )
                intervals = IntervalTree()
        return self._normalise(rec, config, intervals, overrides)

    def _normalise(
        self, rec: RecordingId, config: _config.PreprocessConfig, intervals, overrides
    ) -> Preprocessed:
        """The pipeline of ``normalise`` and ``preprocess``, from the config of the project."""
        config = self._effective_config(rec, config, overrides)
        raw = self.load_raw(rec)
        raw = downsample(raw, config.downsample_factor)
        return normalise(
            reject(raw, intervals, start_s=config.reject_start_s),
            config,
            interval_steps=interval_steps(intervals),
        )

    def preprocess(
        self, rec: RecordingId, name: str | None = None, overwrite: bool = False
    ) -> PreprocessStatus:
        """Normalise one recording and store the result in a derivative.

        The raw recording is downsampled, the samples in its rejected
        intervals and in its first ``reject_start_s`` seconds are set to
        NaN, and each signal channel is normalised with the method that
        the config gives the type of its reference channel. The config
        is that of the project with the settings of the recording in it
        (``effective_config``), for the downsampling factor and the start
        rejection as for the methods and their settings. What is stored
        is what ``normalise`` returns for the recording. It is
        written to ``derivatives/<name>/
        sub-<subject>/ses-<session>/fp/`` as a parquet file, with a
        JSON file beside it that holds what else a
        ``behapy.containers.Preprocessed`` has (see the module
        docstring).

        A derivative that was written before format ``FORMAT_VERSION``
        is never written into: when the folder of the derivative holds a
        file of the old format, nothing is written for any recording,
        also with ``overwrite``, so that a folder never holds both
        formats and no old file is replaced. Such a derivative needs
        another name.

        A recording without a rejections file is not processed: nobody
        has saved rejected intervals for it. A recording whose rejections
        file holds no intervals is processed with nothing rejected (see
        load_rejections and save_rejections).

        Args:
            rec: The recording.
            name: The name of the derivative; None for the default
                derivative. ``"preprocess"`` is reserved.
            overwrite: Whether to replace a stored result. A recording
                without a rejections file is not processed with
                ``overwrite`` either, and a result stored for it stays as
                it is.

        Returns:
            ``PreprocessStatus.WRITTEN`` when the recording was processed
            and stored. With nothing written: ``EXISTS`` when a result is
            already stored and ``overwrite`` is false, and
            ``NO_REJECTIONS_FILE`` when the recording has no rejections
            file. The check for a stored result comes before that one.
            ``OLD_FORMAT`` when the folder of the derivative holds a file
            of the old format; this check comes before both, and a
            warning names the file.

        Raises:
            ValueError: If the config of the project or the settings of
                the recording do not load, or if the recording still has
                a settings file of an earlier version
                (``<stem>_joint-settings.json``), which
                ``behapy convert`` rewrites. Nothing is written then.
                Also if the derivative is the folder of an analysis
                (``save_analysis``).
        """
        config = None
        if name is None and self._derivative is None:
            config = self.load_config()
        name = self._derivative_name(name, config)
        if (self.root / "derivatives" / name / _ANALYSIS_FILE).exists():
            raise ValueError(
                f"derivatives/{name} holds an analysis: preprocess into another derivative."
            )
        old = self._old_format_file(name)
        if old is not None:
            logger.warning(
                f"The derivative {name} holds data of the old format ({old}), "
                f"and nothing is written into it: {_OLD_FORMAT_READER}"
            )
            return PreprocessStatus.OLD_FORMAT
        data_fn = self.preprocessed_path(rec, name)
        meta_fn = self.preprocessed_path(rec, name, "json")
        if not overwrite and (data_fn.exists() or meta_fn.exists()):
            logger.info(
                f"Preprocessed data for subject {rec.subject}, "
                f"session {rec.session}, task {rec.task}, "
                f"run {rec.run} and label {rec.label} already exists in "
                f"derivative {name}, "
                "skipping preprocessing, set overwrite to True to replace."
            )
            return PreprocessStatus.EXISTS

        if config is None:
            config = self.load_config()
        intervals = self.load_rejections(rec)
        # A recording without a rejections file is not processed.
        if intervals is None:
            logger.warning(
                f"Recording for subject {rec.subject}, session {rec.session}, "
                f"task {rec.task}, "
                f"run {rec.run} and label {rec.label} has no rejections file, "
                "skipping. "
                "Save its rejected intervals in the dashboard, or write a file "
                "without intervals with save_rejections and an empty IntervalTree."
            )
            return PreprocessStatus.NO_REJECTIONS_FILE
        logger.info(
            f"Preprocessing subject {rec.subject}, "
            f"session {rec.session}, task {rec.task}, "
            f"run {rec.run}, label {rec.label}..."
        )
        pre = self._normalise(rec, config, intervals, None)
        meta = {
            "format_version": FORMAT_VERSION,
            "behapy_version": __version__,
            "id": {level: getattr(rec, level) for level in RecordingId.LEVELS},
            "fs": pre.fs,
            "n_samples": len(pre.data),
            "duration_s": len(pre.data) / pre.fs,
            "n_valid": {
                signal: int(pre.data[signal, "dff"].notna().sum())
                for signal in pre.signals
            },
            "types": pre.types,
            "references": pre.references,
            "fits": pre.fits,
            "config": pre.config,
            # the rejected intervals it used (preprocessed_is_stale)
            "rejections": _interval_list(intervals),
            # the raw files it read (preprocessed_is_stale)
            "raw": self.raw_fingerprint(rec),
        }
        data_fn.parent.mkdir(parents=True, exist_ok=True)
        self._describe(
            name,
            {
                "GeneratedBy": [
                    {"Name": "behapy", "Version": __version__,
                     "Description": "Dataset.preprocess"}
                ],
                "SourceDatasets": [{"URL": "bids:raw:"}],
                "DatasetLinks": {"raw": "../../rawdata"},
            },
        )
        # The JSON file first: a parquet file without one counts as old.
        with open(meta_fn, "w", newline="\n") as file:
            json.dump(meta, file)
        try:
            pre.data.to_parquet(data_fn, engine="pyarrow")
        except TypeError as e:
            logger.warning(f"Serialization error with pyarrow: {e}")
            pre.data.to_parquet(data_fn, engine="fastparquet")
        self._current_format.setdefault(name, set()).add(meta_fn)
        return PreprocessStatus.WRITTEN

    def _old_format_file(self, name: str) -> Path | None:
        """A file of the old format in the folder of a derivative, or None.

        A JSON file without ``format_version`` is of the old format, and
        so is a parquet file without a JSON file beside it. Each JSON
        file is read once per Dataset; the files that this Dataset wrote
        are not read.

        Raises:
            ValueError: A file has a ``format_version`` that this version
                does not read.
        """
        current = self._current_format.setdefault(name, set())
        base = self.root / "derivatives" / name
        for fn in sorted(base.glob("sub-*/ses-*/fp/*")):
            if fn.name.endswith(".parquet"):
                if not fn.with_name(fn.name[: -len(".parquet")] + ".json").exists():
                    return fn
            elif fn.name.endswith(".json") and fn not in current:
                version = _format_version(fn)
                if version is None:
                    return fn
                _check_format(version, fn)
                current.add(fn)
        return None

    def preprocessed(self, name: str | None = None, **filters) -> list[RecordingId]:
        """The recordings that a derivative holds, each once, sorted.

        Args:
            name: The derivative; None for the default derivative.
            **filters: As for ``recordings``.

        Returns:
            The recordings that have a parquet file in the derivative; an
            empty list for a derivative without any.
        """
        name = self._derivative_name(name)
        return _list_stems(
            self.root / "derivatives" / name, _filters(filters), (_PARQUET,)
        )

    def _load_meta(self, rec: RecordingId, name: str) -> dict:
        """The JSON file of a preprocessed recording of the current format.

        Raises:
            FileNotFoundError: The recording is not in the derivative.
            OldFormatError: The recording is stored in the old format.
            ValueError: A later version wrote the file, or it is stored
                under the name of another recording.
        """
        data_fn = self.preprocessed_path(rec, name)
        meta_fn = self.preprocessed_path(rec, name, "json")
        if not data_fn.exists():
            raise FileNotFoundError(
                f"Cannot load preprocessed data for recording {rec} in "
                f"derivative {name}: file {data_fn} not found."
            )
        version = _format_version(meta_fn) if meta_fn.exists() else None
        if version is None:
            raise OldFormatError(
                f"{data_fn} is a preprocessed recording of the old format: "
                + _OLD_FORMAT_READER
            )
        _check_format(version, meta_fn)
        with open(meta_fn, "r") as file:
            meta = json.load(file)
        stored = RecordingId(**meta["id"])
        if stored != rec:
            raise ValueError(
                f"{meta_fn} holds the recording {stored}, not {rec}."
            )
        return meta

    def load_preprocessed(
        self, rec: RecordingId, name: str | None = None
    ) -> Preprocessed:
        """Load one preprocessed recording of a derivative.

        Args:
            rec: The recording.
            name: The derivative; None for the default derivative.

        Returns:
            The ``behapy.containers.Preprocessed`` that ``preprocess``
            stored: the samples with a TimedeltaIndex named ``time`` and
            the column levels ``(signal, quantity)``, the sampling rate,
            the fit records, the types and references of the channels,
            and the config that was applied.

        Raises:
            FileNotFoundError: The recording is not in the derivative.
            OldFormatError: The recording was written before format
                ``FORMAT_VERSION``. The message names the code that
                reads it.
        """
        name = self._derivative_name(name)
        meta = self._load_meta(rec, name)
        data = pd.read_parquet(self.preprocessed_path(rec, name))
        return Preprocessed(
            data=data,
            fs=meta["fs"],
            fits=meta["fits"],
            types=meta["types"],
            references=meta["references"],
            id=rec,
            config=meta.get("config"),
        )

    def preprocessed_is_stale(self, rec: RecordingId, name: str | None = None) -> list[str]:
        """What changed since a recording was preprocessed into a derivative.

        ``preprocess`` records the config and the rejected intervals it
        used in the JSON file of the recording; they are compared with
        those that ``preprocess`` would use now.

        Args:
            rec: The recording.
            name: The derivative; None for the default derivative.

        Returns:
            Sorted, and empty when the stored result is what
            ``preprocess`` would store now: ``"config"`` when the config
            of the project with the settings of the recording in it
            (``effective_config``) is not the one it was preprocessed
            with, ``"raw"`` when the raw files of the recording are not
            those it read (``raw_fingerprint``: they were imported
            again), and ``"rejections"`` when the rejected intervals of
            the recording are not those it used, or it has no rejections
            file now. A result that an earlier version of behapy stored
            does not record its intervals: for it, a rejections file
            written after it counts as a change. Nor does it record its
            raw files, so for it a change of them is not seen.

        Raises:
            FileNotFoundError, ValueError: As ``load_preprocessed``.
            ValueError: If the config of the project or the settings of
                the recording do not load.
        """
        name = self._derivative_name(name)
        meta = self._load_meta(rec, name)
        changed = []
        config = json.loads(json.dumps(self.effective_config(rec).to_dict()))
        if config != meta.get("config"):
            changed.append("config")
        if "raw" in meta and meta["raw"] != self.raw_fingerprint(rec):
            changed.append("raw")
        intervals = self.load_rejections(rec)
        if intervals is None:
            changed.append("rejections")
        elif "rejections" in meta:
            if _interval_list(intervals) != meta["rejections"]:
                changed.append("rejections")
        else:
            written = self.preprocessed_path(rec, name, "json").stat().st_mtime
            if self.rejections_path(rec).stat().st_mtime > written:
                changed.append("rejections")
        return changed

    def _events_of(self, recordings: list) -> pd.DataFrame:
        """The events of some recordings; no rows for one without an events file."""
        files = {}
        events = {}
        for rec in recordings:
            fn = self.events_path(rec)
            if fn not in files:
                try:
                    files[fn] = self._load_run_events(rec)
                except FileNotFoundError:
                    files[fn] = None
            if files[fn] is None:
                logger.warning(
                    f"No events found for subject {rec.subject}, "
                    f"session {rec.session}, task {rec.task} and "
                    f"run {rec.run}"
                )
            else:
                events[astuple(rec)] = files[fn]
        if events:
            return concat_by_key(events, RecordingId.LEVELS)
        index = pd.MultiIndex.from_arrays(
            [pd.Index([], dtype=object) for _ in RecordingId.LEVELS]
            + [pd.to_timedelta([]), pd.Index([], dtype=object)],
            names=[*RecordingId.LEVELS, "onset", "event_id"],
        )
        return pd.DataFrame({"duration": pd.Series(dtype=float)}, index=index)

    def derivative(self, name: str | None = None, **filters) -> Derivative:
        """Load a derivative: the table of its recordings, and their events.

        The samples are not read here: ``Derivative.dff``,
        ``Derivative.z`` and ``Derivative.load`` read them.

        Args:
            name: The derivative; None for the default derivative.
            **filters: As for ``recordings``.

        Returns:
            A ``behapy.containers.Derivative`` of the recordings that
            the filters select:

            - ``recordings``: one row per recording and signal, with the
              sampling rate, the method and the other columns that
              ``Derivative`` describes, read from the JSON files.
            - ``events``: the events of ``load_events`` for each
              recording, indexed by the five names, ``onset`` and
              ``event_id``. A recording without an events file has no
              rows; a warning is logged for it.

        Raises:
            FileNotFoundError: The derivative holds no recording (that
                the filters select).
            OldFormatError: The derivative holds a file that was written
                before format ``FORMAT_VERSION``. The message names the
                code that reads it.
        """
        name = self._derivative_name(name)
        found = self.preprocessed(name, **filters)
        if not found:
            selected = _filters(filters)
            raise FileNotFoundError(
                f"No preprocessed recording in {self.root / 'derivatives' / name}"
                + (f" matches {selected}." if selected else ".")
            )
        old = self._old_format_file(name)
        if old is not None:
            raise OldFormatError(
                f"The derivative {name} of {self.root} is of the old format "
                f"({old}): " + _OLD_FORMAT_READER
            )
        columns = [
            "fs", "method", "zero_level", "control", "control_type",
            "n_samples", "duration_s", "n_valid", "behapy_version",
        ]
        rows = []
        for rec in found:
            meta = self._load_meta(rec, name)
            for signal, fit in meta["fits"].items():
                rows.append(
                    astuple(rec)
                    + (
                        signal,
                        float(meta["fs"]),
                        fit["method"],
                        fit["zero_level"],
                        fit["channels"]["control"],
                        fit["channels"]["control_type"],
                        meta["n_samples"],
                        meta["duration_s"],
                        meta["n_valid"][signal],
                        meta["behapy_version"],
                    )
                )
        levels = [*RecordingId.LEVELS, "signal"]
        recordings = (
            pd.DataFrame(rows, columns=levels + columns).set_index(levels).sort_index()
        )
        return Derivative(
            dataset=self, name=name, recordings=recordings, events=self._events_of(found)
        )

    def derivative_state(self, name: str | None = None) -> tuple:
        """What ``derivative`` and ``load_rejections`` read for a
        derivative, as it is on disk now, by the size and the time of
        change of each file; it costs a stat of each, not a read.

        It covers every file under ``derivatives/<name>/`` (the samples
        and the JSON files of its recordings, and a recording added or
        taken away), the events file of the run and the rejections file
        of each recording that it holds, and the preprocess config; a
        file that is not there counts as missing. Two equal states say
        that ``derivative(name)`` and the rejections of its recordings
        read at both times hold the same, unless a file was written again
        with the same size within the resolution of the clock of the
        file system.

        Args:
            name: The derivative; None for the default derivative.

        Returns:
            A tuple that compares equal to another state of the same
            files only.
        """
        name = self._derivative_name(name)
        folder = self.root / "derivatives" / name
        tree = []
        todo = [str(folder)]
        while todo:
            top = todo.pop()
            try:
                with os.scandir(top) as entries:
                    entries = list(entries)
            except OSError:
                continue
            for entry in entries:
                try:
                    if entry.is_dir(follow_symlinks=False):
                        todo.append(entry.path)
                    else:
                        st = entry.stat()
                        tree.append((os.path.relpath(entry.path, folder), st.st_size, st.st_mtime_ns))
                except OSError:
                    continue
        paths = [self.config_path()]
        for rec in self.preprocessed(name):
            paths += [self.events_path(rec), self.rejections_path(rec)]
        files = []
        for fn in dict.fromkeys(paths):
            try:
                st = fn.stat()
                files.append((str(fn), st.st_size, st.st_mtime_ns))
            except OSError:
                files.append((str(fn), None, None))
        return str(self.root.resolve()), name, tuple(sorted(tree)), tuple(files)

    # ------------------------------------------------------------------
    # Analyses

    def _describe(self, name: str, fields: dict) -> None:
        """Write ``dataset_description.json`` of a folder of derivatives/
        when it has none; one that is there is kept as it is."""
        fn = self.root / "derivatives" / name / _DESCRIPTION_FILE
        if fn.exists():
            return
        description = {
            "Name": name,
            "BIDSVersion": _BIDS_VERSION,
            "DatasetType": "derivative",
            **fields,
        }
        fn.parent.mkdir(parents=True, exist_ok=True)
        with open(fn, "w", newline="\n") as file:
            json.dump(description, file, indent=4)

    def analyses(self) -> list[str]:
        """The names of the analyses saved in the project, sorted.

        An analysis is a folder of ``derivatives/`` that holds
        ``analysis.json`` (``save_analysis``).
        """
        base = self.root / "derivatives"
        if not base.is_dir():
            return []
        return sorted(
            folder.name
            for folder in base.iterdir()
            if folder.is_dir() and (folder / _ANALYSIS_FILE).is_file()
        )

    def _fingerprint(self, rec: RecordingId, source: str) -> str:
        """The SHA-256 of the stored files of a recording in a derivative
        and of the events file of its run (empty when it has none)."""
        digest = hashlib.sha256()
        for fn in (
            self.preprocessed_path(rec, source),
            self.preprocessed_path(rec, source, "json"),
            self.events_path(rec),
        ):
            data = fn.read_bytes() if fn.is_file() else b""
            digest.update(f"{fn.name}:{len(data)}:".encode())
            digest.update(data)
        return digest.hexdigest()

    def save_analysis(
        self,
        name: str,
        tables: dict,
        *,
        source: str | None = None,
        recipe: dict | None = None,
        script: str | None = None,
        overwrite: bool = False,
    ) -> Path:
        """Save an analysis of a derivative as ``derivatives/<name>/``.

        The folder is a BIDS derivative of its own: its
        ``dataset_description.json`` names the derivative it analysed in
        ``SourceDatasets`` (the BIDS URI ``bids:source:``, with
        ``DatasetLinks`` mapping ``source`` to ``../<source>``).
        ``analysis.json`` holds the name of the source, the recipe, the
        names of the tables, and for each recording of the source the
        config it was preprocessed with and a fingerprint of its files
        (``analysis_is_stale``). Each table is written as
        ``<table>.parquet``, and the script as ``script.py``.

        Args:
            name: The name of the analysis: a folder of ``derivatives/``
                that is not a derivative of preprocessed data.
            tables: The outputs, frames by name; a name is letters,
                digits, ``_`` and ``-``.
            source: The derivative that was analysed; None for the
                default derivative. The analysis is taken to have read
                every recording of it, as the scripts of the workbench
                do.
            recipe: The arguments of the calls that made the tables, in
                a form that JSON holds, or None.
            script: A script that makes the tables again, or None.
            overwrite: Whether to replace an analysis of that name.

        Returns:
            The folder of the analysis.

        Raises:
            ValueError: The name is not one that a folder of derivatives/
                can have, names a derivative of preprocessed data or the
                source itself, or a table is not a DataFrame or has a
                name that is not allowed.
            FileExistsError: An analysis of that name exists and
                ``overwrite`` is False.
            FileNotFoundError: The source holds no recording.
        """
        if name is None:
            raise ValueError("An analysis needs a name.")
        name = self._derivative_name(name)
        source = self._derivative_name(source)
        if name == source:
            raise ValueError(f"An analysis cannot be saved into its source {source!r}.")
        if name in self.derivatives():
            raise ValueError(
                f"derivatives/{name} holds preprocessed data: give the analysis another name."
            )
        for table, frame in tables.items():
            if not isinstance(table, str) or not _TABLE_RE.fullmatch(table):
                raise ValueError(
                    f"The name of a table is letters, digits, '_' and '-', not {table!r}."
                )
            if not isinstance(frame, pd.DataFrame):
                raise ValueError(f"The table {table!r} is not a DataFrame.")
        folder = self.root / "derivatives" / name
        if name in self.analyses() and not overwrite:
            raise FileExistsError(
                f"The analysis {name!r} exists; give overwrite=True to replace it."
            )
        recordings = self.preprocessed(source)
        if not recordings:
            raise FileNotFoundError(
                f"No preprocessed recording in {self.root / 'derivatives' / source}."
            )
        stored = []
        for rec in recordings:
            stored.append(
                {
                    "id": {level: getattr(rec, level) for level in RecordingId.LEVELS},
                    "sha256": self._fingerprint(rec, source),
                    "config": self._load_meta(rec, source).get("config"),
                }
            )
        # what an earlier analysis of the name wrote goes
        if folder.is_dir():
            for fn in folder.glob("*.parquet"):
                fn.unlink()
            for fn in (folder / _SCRIPT_FILE, folder / _ANALYSIS_FILE, folder / _DESCRIPTION_FILE):
                if fn.exists():
                    fn.unlink()
        folder.mkdir(parents=True, exist_ok=True)
        self._describe(
            name,
            {
                "GeneratedBy": [
                    {"Name": "behapy", "Version": __version__,
                     "Description": "Dataset.save_analysis"}
                ],
                "SourceDatasets": [{"URL": "bids:source:"}],
                "DatasetLinks": {"source": f"../{source}"},
            },
        )
        for table, frame in tables.items():
            frame.to_parquet(folder / f"{table}.parquet", engine="pyarrow")
        if script is not None:
            with open(folder / _SCRIPT_FILE, "w", newline="\n") as file:
                file.write(script)
        record = {
            "format_version": _ANALYSIS_FORMAT,
            "behapy_version": __version__,
            "source": source,
            "recipe": recipe,
            "tables": sorted(tables),
            "recordings": stored,
        }
        # analysis.json last: a folder without it is no analysis
        with open(folder / _ANALYSIS_FILE, "w", newline="\n") as file:
            json.dump(record, file, indent=4)
        return folder

    def _analysis_record(self, name: str) -> dict:
        if name not in self.analyses():
            raise FileNotFoundError(
                f"No analysis {name!r} in {self.root / 'derivatives'}; the analyses "
                f"are {self.analyses()}."
            )
        with open(self.root / "derivatives" / name / _ANALYSIS_FILE) as file:
            record = json.load(file)
        if record.get("format_version") != _ANALYSIS_FORMAT:
            raise ValueError(
                f"The analysis {name!r} is of format {record.get('format_version')!r}, "
                f"which this version of behapy does not read."
            )
        return record

    def load_analysis(self, name: str, *, tables: bool = True) -> Analysis:
        """Load an analysis that ``save_analysis`` saved.

        Args:
            name: The name of the analysis.
            tables: Whether to read its tables; without them
                ``Analysis.tables`` is empty and the rest is read.

        Raises:
            FileNotFoundError: The project has no analysis of that name.
            ValueError: Its ``analysis.json`` is of a format that this
                version does not read.
        """
        record = self._analysis_record(name)
        folder = self.root / "derivatives" / name
        script_fn = folder / _SCRIPT_FILE
        script = None
        if script_fn.exists():
            with open(script_fn) as file:
                script = file.read()
        recordings = [RecordingId(**r["id"]) for r in record["recordings"]]
        return Analysis(
            name=name,
            source=record["source"],
            tables={
                table: pd.read_parquet(folder / f"{table}.parquet")
                for table in record["tables"]
            } if tables else {},
            table_names=sorted(record["tables"]),
            recipe=record["recipe"],
            script=script,
            recordings=recordings,
            fingerprints={
                rec: r["sha256"] for rec, r in zip(recordings, record["recordings"])
            },
            configs={rec: r["config"] for rec, r in zip(recordings, record["recordings"])},
            behapy_version=record["behapy_version"],
            saved=datetime.datetime.fromtimestamp((folder / _ANALYSIS_FILE).stat().st_mtime),
        )

    def analysis_is_stale(self, name: str) -> list[RecordingId]:
        """The recordings whose data changed since an analysis was saved.

        Returns:
            Sorted: the recordings of the source whose stored files or
            events file differ from those the analysis read, those it
            read that the source no longer holds, and those the source
            holds now that it did not read. Empty when the analysis is
            up to date.

        Raises:
            FileNotFoundError, ValueError: As ``load_analysis``.
        """
        record = self._analysis_record(name)
        source = record["source"]
        saved = {RecordingId(**r["id"]): r["sha256"] for r in record["recordings"]}
        now = set(self.preprocessed(source))
        changed = {rec for rec in saved if rec not in now}
        changed |= {rec for rec in now if rec not in saved}
        changed |= {
            rec for rec in now & set(saved) if self._fingerprint(rec, source) != saved[rec]
        }
        return sorted(changed)

    # ------------------------------------------------------------------
    # Import profiles and records (behapy.importers)

    @classmethod
    def create(cls, root) -> "Dataset":
        """Make the folders of a new project, ``rawdata/`` and ``etc/``,
        its ``dataset_description.json`` and its preprocess config
        ``etc/preprocess.json``, the default config, so that the project
        keeps its settings when the defaults of behapy change; a folder
        that is a project already is kept as it is.

        Raises:
            FileExistsError: ``root`` is a file.
        """
        root = Path(root)
        if root.exists() and not root.is_dir():
            raise FileExistsError(f"{root} is a file, not a folder.")
        for folder in ("rawdata", "etc"):
            (root / folder).mkdir(parents=True, exist_ok=True)
        description = root / _DESCRIPTION_FILE
        dataset = cls(root)
        if not description.exists():
            data = {"Name": root.resolve().name, "BIDSVersion": _BIDS_VERSION,
                    "DatasetType": "raw"}
            _write_atomic(description, lambda file: file.write(_json_bytes(data)))
            if not dataset.has_config():
                dataset.save_config(_config.PreprocessConfig())
        return dataset

    def import_profile_path(self, name: str) -> Path:
        """Path of an import profile, ``etc/import/<name>.json``.

        Raises:
            ValueError: The name is not letters, digits and ``-``,
                starting with a letter or a digit.
        """
        if not isinstance(name, str) or not PROFILE_RE.fullmatch(name):
            raise ValueError(
                f"The name of an import profile is letters, digits and '-', starting "
                f"with a letter or a digit, not {name!r}."
            )
        return self.root / "etc" / "import" / f"{name}.json"

    def import_profiles(self) -> list[str]:
        """The names of the import profiles of the project, sorted."""
        folder = self.root / "etc" / "import"
        if not folder.is_dir():
            return []
        return sorted(fn.stem for fn in folder.glob("*.json") if PROFILE_RE.fullmatch(fn.stem))

    def load_import_profile(self, name: str) -> dict:
        """The JSON data of an import profile
        (``behapy.importers.Profile.from_dict`` reads it).

        Raises:
            FileNotFoundError: The project has no such profile.
            ValueError: A bad name, or a file that is not a JSON object.
        """
        fn = self.import_profile_path(name)
        if not fn.exists():
            known = ", ".join(self.import_profiles()) or "none"
            raise FileNotFoundError(
                f"The project has no import profile {name!r} ({fn}); its profiles: {known}."
            )
        with open(fn, "r", encoding="utf-8") as file:
            data = json.load(file)
        if not isinstance(data, dict):
            raise ValueError(f"{fn} does not hold a JSON object.")
        return data

    def save_import_profile(self, name: str, data: dict) -> Path:
        """Write an import profile from its JSON data
        (``Profile.to_dict``)."""
        fn = self.import_profile_path(name)
        if not isinstance(data, dict):
            raise TypeError(f"An import profile is a dict, not {type(data).__name__}.")
        encoded = _json_bytes(data)
        return _write_atomic(fn, lambda file: file.write(encoded))

    def save_import_record(self, name: str, table: pd.DataFrame, when=None) -> Path:
        """Write the plan of an import beside its profile, as
        ``etc/import/<name>-<YYYYMMDD-HHMMSS>.csv`` (``-2``, ``-3``, ...
        added when that file exists).

        Args:
            name: The name of the profile.
            table: The rows, in the form of a session map.
            when: The time of the import; now when None.
        """
        folder = self.import_profile_path(name).parent
        stamp = (when or datetime.datetime.now()).strftime("%Y%m%d-%H%M%S")
        fn = folder / f"{name}-{stamp}.csv"
        count = 1
        while fn.exists():
            count += 1
            fn = folder / f"{name}-{stamp}-{count}.csv"
        data = table.to_csv(index=False, lineterminator="\n").encode("utf-8")
        return _write_atomic(fn, lambda file: file.write(data))
