"""MedPC data files: the events of one session of one box, events only.

A file holds arrays named by letters. An ``EventStore`` names the array
of event codes as its ``store`` and the array of their times as
``options["timestamps"]`` (``"Z"`` unless given); its ``names`` map a code
to the name of its events, and ``options["offsets"]`` a code that ends
an event to the name of that event (which then gets a duration). The
events are on the clock of the MedPC box: ``align`` moves them onto the
clock of the recording (``behapy.importers.align``).

Sources are the files under the source root whose name holds
``Subject`` (as MedPC names its files and their backups).
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import numpy as np

from .. import medpc as medpc_files
from .base import (
    EVENTS,
    Importer,
    SourceData,
    SourceInfo,
    StoreInfo,
    events_frame,
    matches,
    register,
)

__all__ = ["MedpcImporter"]

logger = logging.getLogger(__name__)

# The fields of a MedPC file that are not arrays
_FIELDS = ("File", "Start Date", "End Date", "Subject", "Experiment", "Group", "Box",
           "Start Time", "End Time", "MSN")


def _time(variables: dict, date: str, time: str):
    try:
        return datetime.strptime(f"{variables[date]} {variables[time]}", "%m/%d/%y %H:%M:%S")
    except (KeyError, ValueError):
        return None


@register
class MedpcImporter(Importer):
    """MedPC data files: arrays of event codes and their times."""

    name = "medpc"
    title = "MedPC files (events only)"
    decodes = ("medpc",)
    streams = False

    def find(self, root, include=()):
        root = Path(root)
        found = []
        for fn in root.rglob("*Subject*"):
            if fn.is_file():
                path = fn.relative_to(root).as_posix()
                if matches(path, include):
                    found.append(path)
        return sorted(found)

    def scan(self, root, source):
        variables = medpc_files.parse_file(Path(root) / source)
        stores = {
            key: StoreInfo(key, EVENTS) for key, value in variables.items()
            if isinstance(value, list)
        }
        start = _time(variables, "Start Date", "Start Time")
        end = _time(variables, "End Date", "End Time")
        notes = {key: variables[key] for key in _FIELDS if isinstance(variables.get(key), str)}
        notes["file"] = Path(source).name
        return SourceInfo(
            source, stores=dict(sorted(stores.items())), start=start,
            duration=(end - start).total_seconds() if start and end else None,
            notes=notes, fingerprint=self.fingerprint(root, source),
        )

    def read(self, root, source, streams, events):
        data = SourceData()
        for key in streams:
            data.problems[key] = "a MedPC file has no streams"
        variables = medpc_files.parse_file(Path(root) / source)
        for role in events:
            key = (role.store, role.events)
            timestamps = role.options.get("timestamps", "Z")
            missing = [
                a for a in (role.store, timestamps) if not isinstance(variables.get(a), list)
            ]
            if missing:
                data.problems[key] = f"the file has no array {', '.join(missing)}"
                continue
            if role.decode != "medpc":
                data.problems[key] = f"a MedPC array is decoded as 'medpc', not {role.decode!r}"
                continue
            names = {int(k): v for k, v in role.names.items()}
            offsets = {int(k): v for k, v in (role.options.get("offsets") or {}).items()}
            frame = medpc_files.get_events(
                variables[timestamps], variables[role.store],
                names if (names or offsets) else None, offsets or None,
            ).reset_index()
            if len(frame) == 0:
                data.events[key] = events_frame([], [], [])
                continue
            ids = frame["event_id"].map(
                lambda v: str(int(v)) if isinstance(v, (int, float, np.integer, np.floating))
                and float(v).is_integer() else str(v)
            )
            data.events[key] = events_frame(
                frame["onset"].dt.total_seconds(), frame["duration"], ids
            )
        return data
