"""What every importer gives: the sources under a folder, what each
holds (``scan``, without its samples) and its samples (``read``).

An importer knows one format of instrument data. The rest of an import
(the profile, the plan, its checks, writing ``rawdata/``) is the same
for every format and lives in ``behapy.importers``.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import ClassVar, Sequence

import numpy as np
import pandas as pd

__all__ = [
    "StoreInfo",
    "SourceInfo",
    "StreamData",
    "SourceData",
    "Importer",
    "IMPORTERS",
    "register",
    "importer",
    "matches",
]

# The kinds of store
STREAM = "stream"
EVENTS = "events"


@dataclass(frozen=True)
class StoreInfo:
    """A named piece of a source.

    Args:
        name: The name of the store, as profiles and plans name it.
        kind: ``"stream"`` (samples at a rate) or ``"events"``.
        fs: The sampling rate of a stream in Hz; None for events.
        channels: The number of channels of a stream.
    """

    name: str
    kind: str
    fs: float | None = None
    channels: int = 1


@dataclass
class SourceInfo:
    """What a source holds, without its samples.

    Args:
        path: The path of the source relative to the source root, with
            ``/`` between its parts.
        stores: Name to ``StoreInfo``.
        start: When the recording started, or None.
        duration: Its length in seconds, or None.
        notes: Fields of the source as text, such as the ``Subject`` of
            the notes of a TDT block, the name of its block and tank.
        fingerprint: Changes when the files of the source change (sizes
            and times of the files, not their content).
        problem: Why the source could not be scanned, or ``""``.
    """

    path: str
    stores: dict = field(default_factory=dict)
    start: datetime | None = None
    duration: float | None = None
    notes: dict = field(default_factory=dict)
    fingerprint: str = ""
    problem: str = ""


@dataclass
class StreamData:
    """The samples of one channel of a stream store."""

    samples: np.ndarray
    fs: float
    start_time: float = 0.0


@dataclass
class SourceData:
    """What ``Importer.read`` returns.

    Args:
        streams: ``(store, store channel)`` to its ``StreamData``; the
            store channel is None for a store read whole (one channel).
        events: ``(store, events name)`` to its events: a frame with the
            columns ``onset`` (seconds), ``duration`` and ``event_id``.
        problems: A key of ``streams`` or ``events`` to why it could not
            be read; the others are read anyway.
    """

    streams: dict = field(default_factory=dict)
    events: dict = field(default_factory=dict)
    problems: dict = field(default_factory=dict)


def matches(path: str, include: Sequence[str]) -> bool:
    """Whether a source path is selected by the include patterns (``glob``
    patterns on the whole path, ``**`` for any number of folders); every
    path is when there are none."""
    if not include:
        return True
    posix = PurePosixPath(path)
    return any(posix.full_match(pattern) for pattern in include)


class Importer:
    """One format of instrument data.

    A subclass sets ``name``, ``title`` and ``decodes`` and implements
    ``find``, ``scan`` and ``read``; ``fingerprint`` and ``copy`` work on
    the files of a source as they are, and can be replaced.
    """

    #: The name of the format in a profile, such as ``"tdt"``
    name: ClassVar[str] = ""
    #: The name of the format in words
    title: ClassVar[str] = ""
    #: The ways its event stores are decoded (``EventStore.decode``)
    decodes: ClassVar[tuple] = ()
    #: Whether its sources hold streams; a format of events only (MedPC)
    #: adds events to the runs of recordings imported from another
    streams: ClassVar[bool] = True

    def find(self, root: Path, include: Sequence[str] = ()) -> list[str]:
        """The sources under a folder, sorted, as paths relative to it."""
        raise NotImplementedError

    def files(self, root: Path, source: str) -> list[Path]:
        """The files of a source (for ``fingerprint`` and ``copy``)."""
        path = Path(root) / source
        if path.is_dir():
            return sorted(p for p in path.rglob("*") if p.is_file())
        return [path] if path.exists() else []

    def fingerprint(self, root: Path, source: str) -> str:
        """The names, sizes and modification times of the files of a
        source: cheap, and it changes when a file is written again."""
        parts = []
        for fn in self.files(root, source):
            stat = fn.stat()
            parts.append(f"{fn.name}:{stat.st_size}:{int(stat.st_mtime)}")
        return ";".join(parts)

    def scan(self, root: Path, source: str) -> SourceInfo:
        """The stores and the metadata of a source, without its samples."""
        raise NotImplementedError

    def read(self, root: Path, source: str, streams: Sequence, events: Sequence) -> SourceData:
        """The samples of some stores of a source.

        Args:
            root: The source root.
            source: The path of the source under it.
            streams: ``(store, store channel)`` pairs; the store channel
                is None for a store of one channel.
            events: The ``EventStore`` roles whose events to decode.
        """
        raise NotImplementedError

    def copy(self, root: Path, source: str, destination: Path) -> None:
        """Copy the files of a source to the same path under another root;
        a file already there with the same size and time is kept."""
        for fn in self.files(root, source):
            target = Path(destination) / fn.relative_to(root)
            if target.exists():
                a, b = fn.stat(), target.stat()
                if a.st_size == b.st_size and int(a.st_mtime) == int(b.st_mtime):
                    continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(fn, target)


#: The formats that ``behapy.importers`` knows, by name
IMPORTERS: dict = {}


def register(cls):
    """Add an importer class to ``IMPORTERS``; returns it (a decorator)."""
    if not cls.name:
        raise ValueError(f"{cls.__name__} has no name.")
    IMPORTERS[cls.name] = cls
    return cls


def importer(name: str) -> Importer:
    """An importer of a format, by its name.

    Raises:
        ValueError: The format is not known.
    """
    try:
        return IMPORTERS[name]()
    except KeyError:
        raise ValueError(
            f"The format {name!r} is not known; the known ones are "
            f"{', '.join(sorted(IMPORTERS))}."
        ) from None


def events_frame(onset, duration, event_id) -> pd.DataFrame:
    """An events frame of the columns ``onset``, ``duration`` and
    ``event_id``, sorted by onset."""
    frame = pd.DataFrame(
        {
            "onset": np.asarray(onset, dtype=float),
            "duration": np.asarray(duration, dtype=float),
            "event_id": np.asarray(event_id, dtype=object),
        }
    )
    return frame.sort_values("onset", kind="stable").reset_index(drop=True)
