"""Scanning the sources of a profile, and writing the rows of a plan into
``rawdata/`` through ``Dataset``."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .. import __version__
from ..dataset import Dataset
from .base import EVENTS, STREAM, SourceInfo, importer
from .plan import (
    check_plan,
    make_plan,
    plan_from_map,
    plan_status,
    plan_to_map,
    profile_from_map,
    row_recording,
    select,
)
from .profile import EventStore, Profile

__all__ = [
    "ImportResult",
    "source_root",
    "scan_sources",
    "plan_project",
    "plan_session_map",
    "read_experiment",
    "read_session_map",
    "record_import",
    "relative_root",
    "run_import",
    "source_record",
]

logger = logging.getLogger(__name__)


def source_root(dataset: Dataset, profile: Profile) -> Path:
    """The folder of the sources of a profile: its ``source_root``, which
    is relative to the project unless it is absolute, or
    ``sourcedata`` of the project when it has none."""
    if not profile.source_root:
        return dataset.root / "sourcedata"
    root = Path(profile.source_root)
    return root if root.is_absolute() else dataset.root / root


def scan_sources(root, fmt: str, include=(), paths=None, progress=None) -> list[SourceInfo]:
    """Scan the sources under a folder.

    Args:
        root: The source root.
        fmt: The name of the format.
        include: The include patterns of the profile.
        paths: The sources to scan; None for every one that the importer
            finds under the root and the patterns select.
        progress: Called as ``progress(done, total, source)``.

    Returns:
        A ``SourceInfo`` per source, in order. A source that could not be
        scanned has its ``problem`` (and is logged); the others are
        scanned anyway.
    """
    imp = importer(fmt)
    root = Path(root)
    if paths is None:
        if not root.is_dir():
            raise FileNotFoundError(f"The source root {root} is not a folder.")
        paths = imp.find(root, include)
    infos = []
    for done, path in enumerate(paths, start=1):
        try:
            if not (root / path).exists():
                raise FileNotFoundError(f"there is no source at {root / path}")
            info = imp.scan(root, path)
        except Exception as e:
            reason = f"{type(e).__name__}: {e}" if not isinstance(e, FileNotFoundError) else str(e)
            logger.error("Cannot scan %s: %s", path, reason)
            info = SourceInfo(path, problem=f"cannot be scanned: {reason}")
        infos.append(info)
        if progress is not None:
            progress(done, len(paths), path)
    return infos


def plan_project(dataset: Dataset, profile: Profile, sources) -> tuple:
    """The checked plan of a profile and its status in the project.

    Returns:
        ``(plan, status)``: the plan (``make_plan`` and ``check_plan``)
        and the status of each row (``plan_status``).
    """
    imp = importer(profile.format)
    plan = make_plan(sources, profile)
    plan = check_plan(plan, {s.path: s for s in sources}, imp.decodes)
    return plan, plan_status(plan, dataset, profile.format)


def read_session_map(fn) -> pd.DataFrame:
    """A session map of ``behapy tdt2bids``, every column as text."""
    return pd.read_csv(fn, dtype=str)


def read_experiment(fn) -> dict:
    """An ``experiment.json``: ``event_names`` and ``invert_events``."""
    with open(fn, "r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError(f"{fn} does not hold a JSON object.")
    return data


def relative_root(dataset: Dataset, folder) -> str:
    """The ``source_root`` of a profile for a folder: relative to the
    project (with ``/``) when it is in it, else the absolute path."""
    folder = Path(folder).resolve()
    try:
        return folder.relative_to(dataset.root.resolve()).as_posix()
    except ValueError:
        return str(folder)


def plan_session_map(dataset: Dataset, table: pd.DataFrame, experiment: dict | None,
                     root, progress=None) -> tuple:
    """The plan of a session map of ``behapy tdt2bids``, checked against
    the headers of its blocks.

    Args:
        dataset: The project.
        table: The session map (``plan_from_map`` reads it).
        experiment: The ``experiment.json`` (event names, ``invert_events``).
        root: The folder that the blocks of the map are relative to.
        progress: As ``scan_sources``.

    Returns:
        ``(profile, plan, status, sources)``: a profile made from the map
        (``profile_from_map``), the checked plan of its rows (in their
        order), its status, and the ``SourceInfo`` of each block by path.
    """
    root = Path(root).resolve()
    profile = profile_from_map(table, experiment, source_root=str(root))
    plan = plan_from_map(table)
    infos = scan_sources(root, profile.format, paths=list(dict.fromkeys(plan["source"])),
                         progress=progress)
    sources = {s.path: s for s in infos}
    plan["fingerprint"] = [sources[p].fingerprint for p in plan["source"]]
    plan["fs"] = [
        getattr(sources[p].stores.get(store), "fs", None)
        for p, store in zip(plan["source"], plan["store"])
    ]
    plan = check_plan(plan, sources, importer(profile.format).decodes)
    return profile, plan, plan_status(plan, dataset, profile.format), sources


def source_record(row, profile_name: str | None, fmt: str, acquired=None) -> dict:
    """What a raw channel or an events file records of where it came from."""
    record = {
        "format": fmt,
        "profile": profile_name,
        "path": row["source"],
        "store": row["store"],
    }
    if row["kind"] == STREAM:
        channel = row["store_channel"]
        record["channel"] = None if channel is None or pd.isna(channel) else int(channel)
    else:
        record["decode"] = row["type"]
    record.update({
        "acquired": acquired.isoformat(timespec="seconds") if acquired is not None else None,
        "fingerprint": row["fingerprint"],
        "imported": datetime.now().isoformat(timespec="seconds"),
        "behapy_version": __version__,
    })
    return record


@dataclass
class ImportResult:
    """What an import did.

    Args:
        rows: The rows that it tried, with their ``status`` before it and
            their ``result``: ``"written"``, or ``"failed: "`` and why.
    """

    rows: pd.DataFrame

    @property
    def written(self) -> int:
        return int((self.rows["result"] == "written").sum()) if len(self.rows) else 0

    @property
    def failed(self) -> int:
        return int(self.rows["result"].str.startswith("failed").sum()) if len(self.rows) else 0

    def __str__(self):
        return f"{self.written} written, {self.failed} failed"


def _event_role(profile: Profile, row) -> EventStore:
    role = profile.event(row["store"], row["events"])
    if role is None:
        role = EventStore(row["store"], events=row["events"], decode=row["type"])
    return role


def _write_source(dataset, profile, name, imp, root, source, rows, status, acquired,
                  aligner) -> dict:
    """Read one source and write its rows; the result of each row."""
    results = {}
    streams = sorted(
        {(r["store"], None if pd.isna(r["store_channel"]) else int(r["store_channel"]))
         for _, r in rows[rows["kind"] == STREAM].iterrows()},
        key=lambda pair: (pair[0], pair[1] or 0),
    )
    roles = {}
    for _, r in rows[rows["kind"] == EVENTS].iterrows():
        role = _event_role(profile, r)
        roles[(role.store, role.events)] = role
    try:
        data = imp.read(root, source, streams, list(roles.values()))
    except Exception as e:
        reason = f"failed: {type(e).__name__}: {e}"
        logger.error("Cannot read %s: %s", source, reason)
        return {i: reason for i in rows.index}

    stream_rows = rows[rows["kind"] == STREAM]
    keys = ["subject", "session", "task", "run", "label"]
    for _, group in stream_rows.groupby(keys, sort=False):
        found = {}
        for i, r in group.iterrows():
            key = (r["store"], None if pd.isna(r["store_channel"]) else int(r["store_channel"]))
            if key not in data.streams:
                results[i] = "failed: " + data.problems.get(
                    key, f"the store {r['store']} was not read")
            else:
                found[i] = data.streams[key]
        times = {(float(d.fs), round(float(d.start_time), 9)) for d in found.values()}
        if len(times) > 1:
            reason = ("failed: the channels of the recording differ in sampling rate or start "
                      "time (" + ", ".join(f"{fs:g} Hz from {t:g} s" for fs, t in sorted(times))
                      + ")")
            for i in found:
                results[i] = reason
            continue
        for i, d in found.items():
            r = rows.loc[i]
            try:
                dataset.save_raw_channel(
                    row_recording(r), r["channel"], np.asarray(d.samples), d.fs,
                    start_time=d.start_time, channel_type=r["type"],
                    reference=r["reference"] or None,
                    source=source_record(r, name, profile.format, acquired),
                    overwrite=status[i] != "new",
                )
                results[i] = "written"
            except Exception as e:
                results[i] = f"failed: {type(e).__name__}: {e}"
    for i, r in rows[rows["kind"] == EVENTS].iterrows():
        role = _event_role(profile, r)
        events = data.events.get((role.store, role.events))
        if events is None:
            results[i] = "failed: " + data.problems.get(
                (role.store, role.events), f"the store {r['store']} was not read")
            continue
        record = source_record(r, name, profile.format, acquired)
        try:
            if role.align:
                events, fit = aligner(dataset, row_recording(r), events, role.align)
                record["align"] = fit
            dataset.save_events(
                row_recording(r), events, name=r["events"], source=record,
                overwrite=status[i] != "new",
            )
            results[i] = "written"
        except Exception as e:
            results[i] = f"failed: {type(e).__name__}: {e}"
    for i, result in results.items():
        if result.startswith("failed"):
            logger.error("%s, store %s: %s", source, rows.loc[i, "store"], result[len("failed: "):])
    return results


def run_import(
    dataset: Dataset,
    profile: Profile,
    plan: pd.DataFrame,
    status: pd.Series | None = None,
    *,
    name: str | None = None,
    reimport_changed: bool = False,
    overwrite: bool = False,
    sources=None,
    progress=None,
) -> ImportResult:
    """Write the rows of a plan that ``select`` chooses.

    Each source is read once, for the stores of its chosen rows, and the
    channels and events files are written with a ``source`` record
    (``source_record``). A row that fails does not stop the others; a
    source that cannot be read fails its rows. The channels of one
    recording must have one sampling rate and one start time. With
    ``copy_sources`` in the profile, a source is first copied into
    ``sourcedata/`` of the project and read from there.

    Args:
        dataset: The project.
        profile: The profile of the plan (its format, its source root,
            and the decoding of its event stores).
        plan: A checked plan (``check_plan``).
        status: Its status (``plan_status``); None to find it.
        name: The name of the profile, for the records.
        reimport_changed, overwrite: As ``select``.
        sources: ``SourceInfo`` by path, for the start time of each
            source in the records; None to leave it out.
        progress: Called as ``progress(done, total, source)`` after each
            source.

    Returns:
        An ``ImportResult``.
    """
    from .align import align_events

    if status is None:
        status = plan_status(plan, dataset, profile.format)
    chosen = plan[select(plan, status, reimport_changed=reimport_changed, overwrite=overwrite)]
    imp = importer(profile.format)
    root = source_root(dataset, profile)
    results = {}
    by_source = list(chosen.groupby("source", sort=True))
    for done, (source, rows) in enumerate(by_source, start=1):
        logger.info("Importing %s: %d file(s)", source, len(rows))
        read_root = root
        if profile.copy_sources:
            destination = dataset.root / "sourcedata"
            try:
                if root.resolve() != destination.resolve():
                    imp.copy(root, source, destination)
                    read_root = destination
            except OSError as e:
                reason = f"failed: cannot copy the source into sourcedata: {e}"
                results.update({i: reason for i in rows.index})
                continue
        info = (sources or {}).get(source)
        results.update(_write_source(
            dataset, profile, name, imp, read_root, source, rows, status,
            info.start if info is not None else None, align_events,
        ))
        if progress is not None:
            progress(done, len(by_source), source)
    table = chosen.copy()
    table["status"] = status[chosen.index]
    table["result"] = (
        pd.Series(results, dtype=object).reindex(chosen.index).fillna("failed: not run")
    )
    return ImportResult(table)


def record_import(dataset: Dataset, name: str, result: ImportResult) -> Path | None:
    """Save the rows that an import tried as its record
    (``Dataset.save_import_record``): the session map of the rows, with
    their status before the import and their result. None when it tried
    none."""
    if not len(result.rows):
        return None
    table = plan_to_map(result.rows)
    table["status"] = result.rows["status"].to_numpy()
    table["result"] = result.rows["result"].to_numpy()
    return dataset.save_import_record(name, table)
