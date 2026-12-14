"""From a profile and the scanned sources to the plan of an import: one
row per output, checked, with what ``rawdata/`` holds of it already.

``make_plan`` and ``check_plan`` read no file, so a window can make the
plan again on every change of the profile. ``plan_status`` reads the
records of what is imported (``Dataset.raw_sources``,
``Dataset.events_source``).
"""

from __future__ import annotations

import glob
import os

import pandas as pd

from ..dataset import Dataset, RecordingId, name_problem
from .base import EVENTS, STREAM, SourceInfo
from .names import render, source_fields
from .profile import NAME_FIELDS, ROW_FIELDS, STREAM_TYPES, Edit, EventStore, Profile, StreamStore

__all__ = [
    "PLAN_COLUMNS",
    "STATUSES",
    "source_names",
    "make_plan",
    "check_plan",
    "plan_status",
    "select",
    "row_recording",
    "output_path",
    "plan_from_map",
    "plan_to_map",
    "profile_from_map",
    "MAP_COLUMNS",
]

#: The columns of a plan, in order. ``kind`` is ``"stream"`` or
#: ``"events"``; ``type`` is the type of a channel, or the decoding of an
#: event store; ``events`` names the events file of an event row;
#: ``edited`` lists the columns changed by hand; ``fs`` and
#: ``fingerprint`` come from the scan.
PLAN_COLUMNS = (
    "source", "box", "kind", "store", "store_channel",
    "subject", "session", "task", "run", "label",
    "channel", "type", "reference", "events",
    "skip", "edited", "fs", "fingerprint", "problem",
)
#: The statuses of a row (``plan_status``)
STATUSES = ("new", "imported", "source changed", "exists", "skipped", "problem")
#: The columns of a session map of ``behapy tdt2bids``
MAP_COLUMNS = ("block", "subject", "session", "task", "run", "type", "tdt_id",
               "channel", "reference", "label")


# ----------------------------------------------------------------------
# Names


def _clean(text: str, dots: bool) -> str:
    text = str(text).strip()
    return text.replace("_", ".").replace("-", ".") if dots else text


def _complete(values: dict) -> dict:
    """Short IDs completed by the start of the ID of the first box."""
    order = sorted(values)
    if not order:
        return values
    first = values[order[0]]
    done = {}
    for box in order:
        part = values[box]
        done[box] = first[: len(first) - len(part)] + part if len(part) < len(first) else part
    return done


def source_names(info: SourceInfo, profile: Profile) -> tuple:
    """The names of the recordings of one source, from the templates of
    the profile (``behapy.importers.names``).

    Returns:
        ``(names, problems)``: ``names`` maps each of ``NAME_FIELDS`` to a
        dict from box to name (the box ``""`` holds the name of every box
        when the template is one for all), cleaned as the profile says;
        ``problems`` maps a name to a dict from box to why the template
        gives no name.
    """
    fields = source_fields(info)
    names, problems = {}, {}
    for name in NAME_FIELDS:
        template = profile.names.get(name, "")
        per_box = template if isinstance(template, dict) else {"": template}
        values = {}
        for box, text in per_box.items():
            where = f" for box {box}" if box else ""
            try:
                if not str(text).strip():
                    raise ValueError("its template is empty")
                value = render(text, fields).strip()
                if not value:
                    raise ValueError(f"{text!r} gives nothing")
                values[box] = value
            except ValueError as e:
                problems.setdefault(name, {})[box] = f"no {name}{where}: {e}"
        if name == "subject" and profile.short_ids and isinstance(template, dict):
            values = _complete(values)
        names[name] = {box: _clean(v, profile.dots) for box, v in values.items()}
    return names, problems


def _name_of(names: dict, name: str, box: str):
    values = names.get(name, {})
    if box in values:
        return values[box]
    return values.get("")


# ----------------------------------------------------------------------
# The plan


def _row(info: SourceInfo, role, kind: str, box: str, names: dict) -> dict:
    store = info.stores.get(role.store)
    row = {
        "source": info.path, "box": box, "kind": kind, "store": role.store,
        "store_channel": getattr(role, "store_channel", None),
        "skip": False, "edited": "", "problem": "",
        "fs": store.fs if store is not None else None,
        "fingerprint": info.fingerprint,
    }
    for name in NAME_FIELDS:
        value = _name_of(names, name, box)
        row[name] = "" if value is None else value
    if kind == STREAM:
        row.update(label=role.label, channel=role.channel, type=role.type,
                   reference=role.reference, events="")
    else:
        row.update(label="", channel="", type=role.decode, reference="", events=role.events)
    return row


def _source_boxes(info: SourceInfo, profile: Profile) -> list:
    """The boxes that have a store in a source, or ``[""]`` for none."""
    boxes = sorted({
        role.box for role in profile.streams + profile.events
        if role.box and role.store in info.stores
    })
    return boxes or [""]


def _apply_edits(row: dict, profile: Profile) -> None:
    """The edits of a row, the most particular last: of the source, of its
    box, of the store, of the store in the box."""
    edited = []
    for box, store in ((None, None), (row["box"], None), (None, row["store"]),
                       (row["box"], row["store"])):
        edit = profile.edit(row["source"], box, store)
        if edit is None:
            continue
        if edit.skip:
            row["skip"] = True
        for key, value in edit.values.items():
            # a row field is the field of one store
            if store is None and key in ROW_FIELDS:
                continue
            row[key] = value
            edited.append(key)
    if row["skip"]:
        edited.append("skip")
    row["edited"] = ",".join(sorted(set(edited)))


def make_plan(sources, profile: Profile) -> pd.DataFrame:
    """The rows of an import: one per channel of a recording and one per
    events file of a run, from the scanned sources and the profile.

    A stream store with a box gives one row for its box; one without a
    box gives a row for every box that has a store in the source. The
    edits of the profile are applied, and a source that could not be
    scanned gives one row with its problem.

    Args:
        sources: ``SourceInfo`` of each source.
        profile: The profile.

    Returns:
        A frame of ``PLAN_COLUMNS``, sorted by source, kind (streams
        first), box and store, with ``problem`` filled in for the names
        that could not be found. ``check_plan`` adds the other problems.
    """
    rows = []
    for info in sources:
        if info.problem:
            rows.append({
                "source": info.path, "box": "", "kind": "", "store": "",
                "store_channel": None, **{n: "" for n in NAME_FIELDS},
                "label": "", "channel": "", "type": "", "reference": "", "events": "",
                "skip": False, "edited": "", "fs": None, "fingerprint": info.fingerprint,
                "problem": info.problem,
            })
            continue
        names, problems = source_names(info, profile)
        boxes = _source_boxes(info, profile)
        for kind, roles in ((STREAM, profile.streams), (EVENTS, profile.events)):
            for role in roles:
                if role.store not in info.stores:
                    continue
                for box in ([role.box] if role.box else boxes):
                    row = _row(info, role, kind, box, names)
                    _apply_edits(row, profile)
                    missing = []
                    for n in NAME_FIELDS:
                        if not row[n]:
                            why = problems.get(n, {})
                            missing.append(why.get(box) or why.get("") or (
                                f"no {n} for box {box or 'without a name'}: the {n} has a "
                                "template per box"))
                    row["problem"] = "; ".join(missing)
                    rows.append(row)
    plan = pd.DataFrame(rows, columns=list(PLAN_COLUMNS))
    plan["store_channel"] = plan["store_channel"].astype(object)
    plan["skip"] = plan["skip"].astype(bool)
    order = plan.assign(_kind=plan["kind"].map({STREAM: 0, EVENTS: 1}).fillna(2))
    order = order.sort_values(["source", "_kind", "box", "store"], kind="stable")
    return plan.loc[order.index].reset_index(drop=True)


def row_recording(row) -> RecordingId:
    """The recording of a row (of an event row: a recording of its run,
    with the label ``events``)."""
    label = row["label"] if row["kind"] == STREAM else "events"
    return RecordingId(row["subject"], row["session"], row["task"], row["run"], label or "events")


def output_path(dataset: Dataset, row):
    """The file that a row writes: the ``.npy`` file of a channel, or the
    events file of a run."""
    rec = row_recording(row)
    if row["kind"] == STREAM:
        return dataset.raw_path(rec, row["channel"], "npy")
    return dataset.events_path(rec, row["events"])


# The names that make a recording of a channel
RECORDING_KEYS = ("subject", "session", "task", "run", "label")


def _add(problems: dict, index, text: str) -> None:
    problems.setdefault(index, [])
    if text not in problems[index]:
        problems[index].append(text)


def check_plan(plan: pd.DataFrame, sources=None, decodes=None) -> pd.DataFrame:
    """The plan with every problem found in the column ``problem``.

    The checks: the names of the recording and of the channel or the
    events file can be read back from file names (``name_problem``);
    the type of a channel is one of ``STREAM_TYPES``; every recording
    has a signal; a reference is a channel of the same recording of a
    reference type; no two rows write the same file; the channels of a
    recording have one sampling rate; a store of several channels has
    one chosen; the store is in its source. Rows that are skipped are not checked, and a problem of
    a recording is a problem of each of its rows.

    Args:
        plan: A plan (``make_plan``).
        sources: The ``SourceInfo`` of the sources, by path, for the
            number of channels of each store; None not to check it.
        decodes: The decodings that the format knows, or None.
    """
    plan = plan.copy()
    problems = {i: [p] for i, p in plan["problem"].items() if p}
    # rows as dicts: much faster to walk than iterrows
    records = plan.to_dict("index")
    active = [i for i, r in records.items() if not r["skip"] and r["kind"] != ""]
    checked: dict = {}

    def named(value, what):
        key = (value, what)
        if key not in checked:
            checked[key] = name_problem(value, what)
        return checked[key]

    recordings: dict = {}
    run_files: dict = {}
    for i in active:
        row = records[i]
        info = sources.get(row["source"]) if sources is not None else None
        if info is not None:
            if info.problem:
                _add(problems, i, f"the source {info.problem}")
            elif row["store"] not in info.stores:
                _add(problems, i, f"the source has no store {row['store']}")
        for name in NAME_FIELDS:
            problem = named(row[name], name)
            if problem:
                _add(problems, i, problem)
        if row["kind"] == STREAM:
            recordings.setdefault(tuple(row[k] for k in RECORDING_KEYS), []).append(i)
            problem = named(row["label"], "label") or named(row["channel"], "channel")
            if problem:
                _add(problems, i, problem)
            if row["type"] not in STREAM_TYPES:
                _add(problems, i, f"the type {row['type']!r} is not one of "
                                  f"{', '.join(STREAM_TYPES)}")
            if info is not None:
                store = info.stores.get(row["store"])
                chosen = row["store_channel"]
                chosen = None if chosen is None or pd.isna(chosen) else int(chosen)
                if store is not None and store.channels > 1 and chosen is None:
                    _add(problems, i, f"the store {row['store']} has {store.channels} "
                                      "channels: choose one")
                elif store is not None and chosen is not None and not 1 <= chosen <= store.channels:
                    _add(problems, i, f"the store {row['store']} has no channel {chosen}")
        else:
            run_files.setdefault((row["subject"], row["session"], row["task"], row["run"],
                                  row["events"]), []).append(i)
            problem = named(row["events"], "name of the events file")
            if problem:
                _add(problems, i, problem)
            if decodes is not None and row["type"] not in decodes:
                _add(problems, i, f"an event store is decoded as one of {', '.join(decodes)}, "
                                  f"not {row['type']!r}")
    for rows in recordings.values():
        types = {records[i]["channel"]: records[i]["type"] for i in rows}
        if "signal" not in types.values():
            for i in rows:
                _add(problems, i, "the recording has no signal")
        for i in rows:
            reference = records[i]["reference"]
            if reference:
                if reference not in types:
                    _add(problems, i, f"the reference {reference!r} is not a channel "
                                      "of the recording")
                elif types[reference] == "signal":
                    _add(problems, i, f"the reference {reference!r} is a signal")
        rates = {float(records[i]["fs"]) for i in rows if pd.notna(records[i]["fs"])}
        if len(rates) > 1:
            for i in rows:
                _add(problems, i, "the channels of the recording differ in sampling rate ("
                                  + ", ".join(f"{f:g}" for f in sorted(rates)) + " Hz)")
        channels: dict = {}
        for i in rows:
            channels.setdefault(records[i]["channel"], []).append(i)
        for channel, same in channels.items():
            if len(same) > 1:
                for i in same:
                    _add(problems, i, f"{len(same)} rows write channel {channel!r} "
                                      "of the recording")
    for same in run_files.values():
        if len(same) > 1:
            for i in same:
                _add(problems, i, f"{len(same)} rows write the events file "
                                  f"{records[same[0]]['events']!r} of the run")
    plan["problem"] = [("; ".join(problems[i]) if i in problems else "") for i in plan.index]
    return plan


def _record_matches(record, row, fingerprint) -> str | None:
    """``"imported"`` or ``"source changed"`` when the record names the
    source and the store of the row; None otherwise."""
    if not isinstance(record, dict):
        return None
    same = (
        record.get("path") == row["source"] and record.get("store") == row["store"]
        and (row["kind"] != STREAM or record.get("channel") == (
            None if pd.isna(row["store_channel"]) else int(row["store_channel"])))
    )
    if not same:
        return None
    return "imported" if record.get("fingerprint") == fingerprint else "source changed"


def plan_status(plan: pd.DataFrame, dataset: Dataset, fmt: str | None = None) -> pd.Series:
    """What the project holds of each row of a checked plan.

    ``"problem"`` for a row with a problem, ``"skipped"`` for one left
    out by hand, ``"new"`` when its file does not exist, ``"imported"``
    when the file records this source and store with the same
    fingerprint, ``"source changed"`` when it records them with another
    (the source was written again), and ``"exists"`` for a file without
    a record or from another source.
    """
    status = {}
    sources_of = {}
    # the names of the files in each folder, read once: one listing of a
    # folder instead of a look for each file
    listed: dict = {}

    def exists(fn) -> bool:
        folder = fn.parent
        if folder not in listed:
            try:
                listed[folder] = {os.path.normcase(e.name) for e in os.scandir(folder)}
            except OSError:
                listed[folder] = set()
        return os.path.normcase(fn.name) in listed[folder]

    for i, row in plan.to_dict("index").items():
        if row["problem"]:
            status[i] = "problem"
            continue
        if row["skip"]:
            status[i] = "skipped"
            continue
        fn = output_path(dataset, row)
        if not exists(fn):
            status[i] = "new"
            continue
        rec = row_recording(row)
        if row["kind"] == STREAM:
            if rec not in sources_of:
                sources_of[rec] = dataset.raw_sources(rec)
            record = sources_of[rec].get(row["channel"])
        else:
            record = dataset.events_source(rec, row["events"])
        if isinstance(record, dict) and fmt is not None and record.get("format") != fmt:
            record = None
        status[i] = _record_matches(record, row, row["fingerprint"]) or "exists"
    return pd.Series([status[i] for i in plan.index], index=plan.index, dtype=object)


def select(plan: pd.DataFrame, status: pd.Series, *, reimport_changed: bool = False,
           overwrite: bool = False) -> pd.Series:
    """Which rows an import writes: the new ones; with
    ``reimport_changed`` those whose source changed too; with
    ``overwrite`` every row that is neither skipped nor a problem."""
    take = {"new"}
    if reimport_changed:
        take.add("source changed")
    if overwrite:
        take |= {"source changed", "imported", "exists"}
    return status.isin(take)


# ----------------------------------------------------------------------
# Session maps (behapy tdt2bids)


def plan_from_map(table: pd.DataFrame) -> pd.DataFrame:
    """A plan from a session map of ``behapy tdt2bids``.

    The block of a row is its source, its ``tdt_id`` its store; a row of
    type ``epoc`` is an event store decoded as ``"bits"``, one of type
    ``bounded_epoc`` as ``"bounded"``, and the ``label`` of either names
    its events file; ``stream`` is read as ``signal``. A column
    ``tdt_channel`` chooses a channel of a store of several.
    """
    rows = []
    for _, r in table.iterrows():
        def text(key):
            value = r.get(key, "")
            return "" if pd.isna(value) else str(value)

        kind = EVENTS if text("type") in ("epoc", "bounded_epoc") else STREAM
        store_channel = None
        if "tdt_channel" in table.columns and pd.notna(r["tdt_channel"]) and text("tdt_channel"):
            store_channel = int(float(r["tdt_channel"]))
        row = {
            "source": text("block").replace("\\", "/"), "box": "", "kind": kind,
            "store": text("tdt_id"), "store_channel": store_channel,
            **{n: text(n) for n in NAME_FIELDS},
            "skip": False, "edited": "", "fs": None, "fingerprint": "", "problem": "",
        }
        if kind == STREAM:
            row.update(label=text("label"), channel=text("channel"),
                       type="signal" if text("type") == "stream" else text("type"),
                       reference=text("reference"), events="")
        else:
            row.update(label="", channel="", reference="", events=text("label"),
                       type="bits" if text("type") == "epoc" else "bounded")
        rows.append(row)
    plan = pd.DataFrame(rows, columns=list(PLAN_COLUMNS))
    plan["store_channel"] = plan["store_channel"].astype(object)
    plan["skip"] = plan["skip"].astype(bool)
    return plan


def plan_to_map(plan: pd.DataFrame) -> pd.DataFrame:
    """The rows of a plan as a session map of ``behapy tdt2bids`` (with a
    column ``tdt_channel`` when a row chooses a channel of a store)."""
    rows = []
    for _, row in plan[plan["kind"] != ""].iterrows():
        stream = row["kind"] == STREAM
        rows.append({
            "block": row["source"], **{n: row[n] for n in NAME_FIELDS},
            "type": (row["type"] if stream
                     else "epoc" if row["type"] == "bits" else "bounded_epoc"),
            "tdt_id": row["store"],
            "channel": row["channel"] if stream else "events",
            "reference": row["reference"] if stream else "",
            "label": row["label"] if stream else row["events"],
            "tdt_channel": row["store_channel"],
        })
    table = pd.DataFrame(rows, columns=list(MAP_COLUMNS) + ["tdt_channel"])
    if table["tdt_channel"].isna().all():
        table = table.drop(columns="tdt_channel")
    return table


def _names_of(event_names, label: str) -> dict:
    """The names of an event store from the ``event_names`` of an
    ``experiment.json``: a list names the bits, a dict per events file
    holds a list or a dict."""
    if event_names is None:
        return {}
    if isinstance(event_names, dict):
        event_names = event_names.get(label)
    if isinstance(event_names, list):
        return {str(i): str(name) for i, name in enumerate(event_names)}
    if isinstance(event_names, dict):
        return {str(k): str(v) for k, v in event_names.items()}
    return {}


def profile_from_map(table: pd.DataFrame, experiment: dict | None = None,
                     source_root: str = "", fmt: str = "tdt", keep_names: bool = False,
                     only_map: bool = False) -> Profile:
    """A profile from a session map and an ``experiment.json``.

    Each store gets the role that most of its rows give it (type,
    channel, reference and label of a stream; events file and decoding
    of an epoc), and each event store its names and ``invert_events``
    from the experiment. When the blocks hold several subjects, each
    store gets the box of its subject (``map_boxes``). The name
    templates are the defaults.

    Args:
        keep_names: Whether the names of each block (of each box of it,
            when they differ between its boxes), and the fields of a row
            that differ from the role of its store, are kept as edits,
            so that the plan of the profile gives the rows of the map;
            the templates then name the blocks that the map does not
            have.
        only_map: Whether the profile imports only the blocks of the map
            (its ``include`` lists them).
    """
    plan = plan_from_map(table)
    experiment = experiment or {}
    boxes = map_boxes(plan)
    streams, events = [], []
    for store, rows in plan[plan["kind"] == STREAM].groupby("store", sort=True):
        common = rows.groupby(["type", "channel", "reference", "label"]).size().idxmax()
        channel = rows["store_channel"].dropna()
        streams.append(StreamStore(
            store, type=common[0], channel=common[1], reference=common[2], label=common[3],
            store_channel=int(channel.iloc[0]) if len(channel) else None,
            box=boxes.get(store, ""),
        ))
    for (store, name, decode), _ in plan[plan["kind"] == EVENTS].groupby(
            ["store", "events", "type"], sort=True):
        events.append(EventStore(
            store, events=name, decode=decode,
            names=_names_of(experiment.get("event_names"), name),
            invert=bool(experiment.get("invert_events", False)) and decode == "bits",
            box=boxes.get(store, ""),
        ))
    edits = _map_edits(plan, streams, events, boxes) if keep_names else []
    include = ([glob.escape(b) for b in dict.fromkeys(plan["source"]) if b]
               if only_map else [])
    return Profile(format=fmt, source_root=source_root, include=include, streams=streams,
                   events=events, edits=edits)


def map_boxes(plan: pd.DataFrame) -> dict:
    """The box of each store of a session map whose blocks hold several
    subjects (a rig of several boxes), or ``{}``.

    The stores that share a subject in a block are one box. A store
    under several subjects of one block (a camera of the rig, say)
    belongs to every box and has none. A box is named by the last
    character that the names of its stores share (``_405A``,
    ``_465A`` and ``PrtA`` are box ``A``) when the boxes differ in it,
    and otherwise ``A``, ``B``, … in the order of their stores.
    """
    rows = plan[plan["kind"] != ""]
    shared = {store for (_, store), subjects in rows.groupby(["source", "store"])["subject"]
              if subjects.nunique() > 1}
    parent: dict = {}

    def root(store):
        while parent.setdefault(store, store) != store:
            store = parent[store]
        return store

    for _, stores in rows.groupby(["source", "subject"])["store"]:
        stores = [s for s in dict.fromkeys(stores) if s not in shared]
        for other in stores[1:]:
            parent[root(other)] = root(stores[0])
        for store in stores:
            root(store)
    groups: dict = {}
    for store in sorted(parent):
        groups.setdefault(root(store), []).append(store)
    groups = sorted(groups.values(), key=lambda stores: stores[0])
    if len(groups) < 2:
        return {}
    ends = [{store[-1] for store in stores} for stores in groups]
    if all(len(e) == 1 and next(iter(e)).isalnum() for e in ends) and len(
            {next(iter(e)) for e in ends}) == len(ends):
        names = [next(iter(e)).upper() for e in ends]
    else:
        names = [_box_name(i) for i in range(len(groups))]
    return {store: name for name, stores in zip(names, groups) for store in stores}


def _box_name(i: int) -> str:
    """``A`` to ``Z``, then ``AA``, ``AB``, …"""
    letters = ""
    i += 1
    while i:
        i, rest = divmod(i - 1, 26)
        letters = chr(ord("A") + rest) + letters
    return letters


def _map_edits(plan: pd.DataFrame, streams, events, boxes: dict) -> list:
    """The names of the blocks of a map, and the fields of its rows that
    differ from the roles, as edits: of the block when all its rows have
    one set of names, else of each box whose rows have one, else of each
    store."""
    roles = {(r.store, None): r for r in streams}
    roles.update({(r.store, r.events): r for r in events})
    edits = []
    for source, rows in plan.groupby("source", sort=True):
        rows = rows.assign(_box=rows["store"].map(boxes).fillna(""))
        # a row of a store of every box (a camera of the rig) is of the
        # box of its subject
        of_subject = dict(zip(rows.loc[rows["_box"] != "", "subject"],
                              rows.loc[rows["_box"] != "", "_box"]))
        rows["_box"] = [b or of_subject.get(subject, "")
                        for b, subject in zip(rows["_box"], rows["subject"])]
        names = rows[list(NAME_FIELDS)].drop_duplicates()
        per_store = set(rows.index)
        if len(names) == 1:
            edits.append(Edit(source, values=names.iloc[0].to_dict()))
            per_store = set()
        else:
            for box, in_box in rows[rows["_box"] != ""].groupby("_box", sort=True):
                box_names = in_box[list(NAME_FIELDS)].drop_duplicates()
                if len(box_names) == 1:
                    edits.append(Edit(source, box=box, values=box_names.iloc[0].to_dict()))
                    per_store -= set(in_box.index)
        for i, row in rows.iterrows():
            values = {n: row[n] for n in NAME_FIELDS} if i in per_store else {}
            if row["kind"] == STREAM:
                role = roles[(row["store"], None)]
                for key in ("label", "channel", "type", "reference"):
                    if row[key] != getattr(role, key):
                        values[key] = row[key]
            if values:
                # a store of every box has an edit in each box of the map
                box = row["_box"] if not boxes.get(row["store"]) and row["_box"] else None
                edits.append(Edit(source, box=box, store=row["store"], values=values))
    return edits
