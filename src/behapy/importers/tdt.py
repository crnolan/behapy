"""TDT Synapse blocks: a folder with a ``.tsq`` file.

The stores are named as ``tdt.read_block`` names them (``block.streams``
and ``block.epocs``), which is how the session maps of ``behapy
tdt2bids`` name them in ``tdt_id``.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .base import (
    EVENTS,
    STREAM,
    Importer,
    SourceData,
    SourceInfo,
    StoreInfo,
    StreamData,
    events_frame,
    matches,
    register,
)

__all__ = ["TdtImporter", "read_notes"]

logger = logging.getLogger(__name__)

#: The fields at the top of the notes of a Synapse block
_NOTE_FIELDS = ("Experiment", "Subject", "User", "Start", "Stop")
_NOTE_RE = re.compile(r"^\s*(" + "|".join(_NOTE_FIELDS) + r"):\s?(.*?)\s*$")


def read_notes(path: Path) -> dict:
    """The fields at the top of ``Notes.txt`` of a block (``Subject``,
    ``Experiment``, ``User``, ``Start``, ``Stop``); none without the
    file."""
    fn = Path(path) / "Notes.txt"
    if not fn.exists():
        return {}
    fields = {}
    for line in fn.read_text(encoding="utf-8", errors="replace").splitlines():
        match = _NOTE_RE.match(line)
        if match and match.group(1) not in fields:
            fields[match.group(1)] = match.group(2)
    return fields


def _read_block(*args, **kwargs):
    # imported here: the tdt package is slow to import
    from tdt import read_block

    return read_block(*args, **kwargs)


def _has(struct, key) -> bool:
    """Whether a structure of a block has an entry: ``tdt`` gives
    ``StructType``, a ``dict`` that keeps its entries as attributes, so
    ``key in struct`` is always false and only its ``keys()`` tell."""
    return key in struct.keys()


def _headers(path: Path):
    """The headers of a block (``read_block(headers=1)``), which read only
    its ``.tsq`` file."""
    return _read_block(str(path), headers=1)


def _decode(epoc, role) -> pd.DataFrame:
    """The events of an epoc store, decoded as its role says."""
    from .. import tdt as tdt_files

    if len(np.atleast_1d(epoc.onset)) == 0:
        return events_frame([], [], [])
    if role.decode == "bits":
        frame = tdt_files.get_epoch_df(epoc, event_names=role.name_list(),
                                       invert_events=role.invert)
    elif role.decode == "bounded":
        frame = tdt_files.get_bounded_epoch_df(epoc, event_names=dict(role.names) or None)
    else:
        raise ValueError(f"an epoc store is decoded as 'bits' or 'bounded', not {role.decode!r}")
    frame = frame.reset_index()
    return events_frame(frame["onset"], frame["duration"], frame["event_id"])


@register
class TdtImporter(Importer):
    """TDT Synapse blocks: streams (with their channels) and epoc stores."""

    name = "tdt"
    title = "TDT Synapse blocks"
    decodes = ("bits", "bounded")

    def find(self, root, include=()):
        root = Path(root)
        found = set()
        for tsq in root.rglob("*.tsq"):
            path = tsq.parent.relative_to(root).as_posix()
            if path != "." and matches(path, include):
                found.add(path)
        return sorted(found)

    def scan(self, root, source):
        path = Path(root) / source
        header = _headers(path)
        stores = {}
        for key, store in header.stores.items():
            kind = getattr(store, "type_str", "")
            if kind == "streams":
                chan = np.atleast_1d(getattr(store, "chan", [1]))
                channels = int(np.max(chan)) if chan.size else 1
                stores[key] = StoreInfo(key, STREAM, float(store.fs), channels)
            elif kind == "epocs":
                stores[key] = StoreInfo(key, EVENTS)
        start_time = float(np.atleast_1d(header.start_time)[0])
        stop_time = float(np.atleast_1d(getattr(header, "stop_time", np.nan))[0])
        start = None if np.isnan(start_time) else datetime.fromtimestamp(start_time)
        duration = None
        if not np.isnan(start_time) and not np.isnan(stop_time) and stop_time > start_time:
            duration = stop_time - start_time
        notes = {"block": path.name, "tank": path.parent.name}
        notes.update(read_notes(path))
        return SourceInfo(
            source, stores=dict(sorted(stores.items())), start=start, duration=duration,
            notes=notes, fingerprint=self.fingerprint(root, source),
        )

    def read(self, root, source, streams, events):
        path = Path(root) / source
        header = _headers(path)
        data = SourceData()
        wanted = {store for store, _ in streams} | {role.store for role in events}
        missing = {store for store in wanted if not _has(header.stores, store)}
        for store, channel in streams:
            if store in missing:
                data.problems[(store, channel)] = f"the block has no store {store}"
        for role in events:
            if role.store in missing:
                data.problems[(role.store, role.events)] = f"the block has no store {role.store}"
        names = sorted(header.stores[store].name for store in wanted - missing)
        if not names:
            return data
        block = _read_block(str(path), store=names, evtype=["streams", "epocs"])
        for store, channel in streams:
            if store in missing:
                continue
            try:
                data.streams[(store, channel)] = self._stream(block, store, channel)
            except (KeyError, ValueError) as e:
                data.problems[(store, channel)] = str(e).strip("'\"")
        for role in events:
            if role.store in missing:
                continue
            key = (role.store, role.events)
            try:
                if not _has(block.epocs, role.store):
                    raise KeyError(f"the store {role.store} has no events")
                data.events[key] = _decode(block.epocs[role.store], role)
            except (KeyError, ValueError) as e:
                data.problems[key] = str(e).strip("'\"")
        return data

    @staticmethod
    def _stream(block, store, channel) -> StreamData:
        if not _has(block.streams, store):
            raise KeyError(f"the store {store} has no samples")
        stream = block.streams[store]
        samples = np.asarray(stream.data)
        numbers = [int(c) for c in np.atleast_1d(getattr(stream, "channel", [1]))]
        if samples.ndim == 2:
            if channel is None:
                if samples.shape[0] != 1:
                    raise ValueError(f"the store {store} has {samples.shape[0]} channels: "
                                     "choose one")
                samples = samples[0]
            else:
                if channel not in numbers:
                    raise ValueError(f"the store {store} has no channel {channel}")
                samples = samples[numbers.index(channel)]
        elif channel not in (None, *numbers[:1]):
            raise ValueError(f"the store {store} has no channel {channel}")
        return StreamData(samples, float(stream.fs), float(stream.start_time))
