"""From a profile and the scanned sources to the plan of an import: one
row per output, checked, with what ``rawdata/`` holds of it already.

``make_plan`` and ``check_plan`` read no file, so a window can make the
plan again on every change of the profile. ``plan_status`` reads the
records of what is imported (``Dataset.raw_sources``,
``Dataset.events_source``).
"""

from __future__ import annotations

import re

import pandas as pd

from ..dataset import Dataset, RecordingId, name_problem
from .base import EVENTS, STREAM, SourceInfo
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


def _search(pattern: str, text: str, name: str, boxes) -> tuple:
    """(name, {box: name}) from a regular expression, or raises ValueError."""
    try:
        match = re.search(pattern, text)
    except re.error as e:
        raise ValueError(f"the pattern {pattern!r} is not a regular expression: {e}") from None
    if match is None:
        raise ValueError(f"the pattern {pattern!r} does not match {text!r}")
    groups = match.groupdict()
    per_box = {
        box: groups[f"{name}_{box}"] for box in boxes
        if groups.get(f"{name}_{box}") is not None
    }
    if groups.get(name) is not None:
        return groups[name], per_box
    if per_box:
        return None, per_box
    if match.groups():
        first = next((g for g in match.groups() if g is not None), None)
        if first is not None:
            return first, per_box
    return match.group(0), per_box


def _split(text: str, rule, boxes) -> dict:
    parts = [p for p in text.split(rule.split) if p != ""]
    if rule.short_ids and parts:
        first = parts[0]
        parts = [first] + [
            first[: len(first) - len(p)] + p if len(p) < len(first) else p for p in parts[1:]
        ]
    order = rule.boxes or boxes
    return {box: part for box, part in zip(order, parts)}


def source_names(info: SourceInfo, profile: Profile) -> tuple:
    """The names of the recordings of one source.

    Returns:
        ``(names, problems)``: ``names`` maps each of ``NAME_FIELDS`` to a
        dict from box to name (the box ``""`` holds the name of every box
        that has none of its own), cleaned as the profile says;
        ``problems`` maps a name to why it could not be found.
    """
    boxes = profile.boxes()
    names, problems = {}, {}
    rules = profile.names
    # names from the source first, then the names made from them
    order = [f for f in NAME_FIELDS if rules[f].source not in NAME_FIELDS]
    order += [f for f in NAME_FIELDS if rules[f].source in NAME_FIELDS]
    for name in order:
        rule = rules[name]
        try:
            if rule.source in NAME_FIELDS:
                if not names.get(rule.source):
                    raise ValueError(f"it comes from the {rule.source}, which has none")
                values = {}
                for box, text in names[rule.source].items():
                    if rule.pattern:
                        value, _ = _search(rule.pattern, text, name, [])
                    else:
                        value = text
                    values[box] = _clean(value, profile.dots)
                names[name] = values
                continue
            if rule.source == "value":
                text, per_box = rule.value, {}
            elif rule.source == "path":
                text, per_box = _search(rule.pattern or r"([^/]+)$", info.path, name, boxes)
            elif rule.source == "notes":
                if rule.field not in info.notes or info.notes[rule.field] in (None, ""):
                    raise ValueError(f"the source has no field {rule.field!r}")
                text = str(info.notes[rule.field])
                per_box = {}
                if rule.pattern:
                    text, per_box = _search(rule.pattern, text, name, boxes)
            elif rule.source == "start":
                if info.start is None:
                    raise ValueError("the source has no start time")
                text, per_box = info.start.strftime(rule.format or "%Y%m%d"), {}
            else:
                raise ValueError(f"unknown source {rule.source!r}")
            values = {}
            if text is not None:
                if rule.split:
                    values.update(_split(text, rule, boxes))
                else:
                    values[""] = text
            values.update(per_box)
            names[name] = {box: _clean(v, profile.dots) for box, v in values.items()}
        except ValueError as e:
            problems[name] = f"no {name}: {e}"
            names[name] = {}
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
                    missing = [problems[n] for n in NAME_FIELDS if n in problems and not row[n]]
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
    active = plan[~plan["skip"] & (plan["kind"] != "")]
    for i, row in active.iterrows():
        if sources is not None and row["source"] in sources:
            info = sources[row["source"]]
            if info.problem:
                _add(problems, i, f"the source {info.problem}")
            elif row["store"] not in info.stores:
                _add(problems, i, f"the source has no store {row['store']}")
        for name in NAME_FIELDS:
            problem = name_problem(row[name], name)
            if problem:
                _add(problems, i, problem)
        if row["kind"] == STREAM:
            problem = name_problem(row["label"], "label") or name_problem(row["channel"], "channel")
            if problem:
                _add(problems, i, problem)
            if row["type"] not in STREAM_TYPES:
                _add(problems, i, f"the type {row['type']!r} is not one of "
                                  f"{', '.join(STREAM_TYPES)}")
            if sources is not None and row["source"] in sources:
                info = sources[row["source"]].stores.get(row["store"])
                chosen = row["store_channel"]
                chosen = None if chosen is None or pd.isna(chosen) else int(chosen)
                if info is not None and info.channels > 1 and chosen is None:
                    _add(problems, i, f"the store {row['store']} has {info.channels} "
                                      "channels: choose one")
                elif info is not None and chosen is not None and not 1 <= chosen <= info.channels:
                    _add(problems, i, f"the store {row['store']} has no channel {chosen}")
        else:
            problem = name_problem(row["events"], "name of the events file")
            if problem:
                _add(problems, i, problem)
            if decodes is not None and row["type"] not in decodes:
                _add(problems, i, f"an event store is decoded as one of {', '.join(decodes)}, "
                                  f"not {row['type']!r}")
    streams = active[active["kind"] == STREAM]
    keys = ["subject", "session", "task", "run", "label"]
    for _, group in streams.groupby(keys, sort=False):
        types = dict(zip(group["channel"], group["type"]))
        if "signal" not in types.values():
            for i in group.index:
                _add(problems, i, "the recording has no signal")
        for i, row in group.iterrows():
            if row["reference"]:
                if row["reference"] not in types:
                    _add(problems, i, f"the reference {row['reference']!r} is not a channel "
                                      "of the recording")
                elif types[row["reference"]] == "signal":
                    _add(problems, i, f"the reference {row['reference']!r} is a signal")
        rates = {float(f) for f in group["fs"] if pd.notna(f)}
        if len(rates) > 1:
            for i in group.index:
                _add(problems, i, "the channels of the recording differ in sampling rate ("
                                  + ", ".join(f"{f:g}" for f in sorted(rates)) + " Hz)")
        for _, same in group.groupby("channel"):
            if len(same) > 1:
                for i in same.index:
                    _add(problems, i, f"{len(same)} rows write channel {same['channel'].iloc[0]!r} "
                                      "of the recording")
    events = active[active["kind"] == EVENTS]
    for _, same in events.groupby(["subject", "session", "task", "run", "events"], sort=False):
        if len(same) > 1:
            for i in same.index:
                _add(problems, i, f"{len(same)} rows write the events file "
                                  f"{same['events'].iloc[0]!r} of the run")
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
    status = pd.Series("", index=plan.index, dtype=object)
    sources_of = {}
    for i, row in plan.iterrows():
        if row["problem"]:
            status[i] = "problem"
            continue
        if row["skip"]:
            status[i] = "skipped"
            continue
        fn = output_path(dataset, row)
        if not fn.exists():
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
    return status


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
                     source_root: str = "", fmt: str = "tdt", keep_names: bool = False) -> Profile:
    """A profile from a session map and an ``experiment.json``.

    Each store gets the role that most of its rows give it (type,
    channel, reference and label of a stream; events file and decoding
    of an epoc), and each event store its names and ``invert_events``
    from the experiment. The name rules are the defaults.

    Args:
        keep_names: Whether the names of each block, and the fields of a
            row that differ from the role of its store, are kept as
            edits, so that the plan of the profile gives the rows of the
            map; the rules then name the blocks that the map does not
            have.
    """
    plan = plan_from_map(table)
    experiment = experiment or {}
    streams, events = [], []
    for store, rows in plan[plan["kind"] == STREAM].groupby("store", sort=True):
        common = rows.groupby(["type", "channel", "reference", "label"]).size().idxmax()
        channel = rows["store_channel"].dropna()
        streams.append(StreamStore(
            store, type=common[0], channel=common[1], reference=common[2], label=common[3],
            store_channel=int(channel.iloc[0]) if len(channel) else None,
        ))
    for (store, name, decode), _ in plan[plan["kind"] == EVENTS].groupby(
            ["store", "events", "type"], sort=True):
        events.append(EventStore(
            store, events=name, decode=decode,
            names=_names_of(experiment.get("event_names"), name),
            invert=bool(experiment.get("invert_events", False)) and decode == "bits",
        ))
    edits = _map_edits(plan, streams, events) if keep_names else []
    return Profile(format=fmt, source_root=source_root, streams=streams, events=events,
                   edits=edits)


def _map_edits(plan: pd.DataFrame, streams, events) -> list:
    roles = {(r.store, None): r for r in streams}
    roles.update({(r.store, r.events): r for r in events})
    edits = []
    for source, rows in plan.groupby("source", sort=True):
        names = rows[list(NAME_FIELDS)].drop_duplicates()
        shared = len(names) == 1
        if shared:
            edits.append(Edit(source, values=names.iloc[0].to_dict()))
        for _, row in rows.iterrows():
            values = {} if shared else {n: row[n] for n in NAME_FIELDS}
            if row["kind"] == STREAM:
                role = roles[(row["store"], None)]
                for key in ("label", "channel", "type", "reference"):
                    if row[key] != getattr(role, key):
                        values[key] = row[key]
            if values:
                edits.append(Edit(source, store=row["store"], values=values))
    return edits

