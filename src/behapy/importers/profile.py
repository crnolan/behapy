"""The import profile: the rules that turn the sources under a folder
into raw recordings and events files.

A project keeps its profiles in ``etc/import/<name>.json``
(``Dataset.load_import_profile``). A profile names the format and the
source root, says what each store of a source is (``StreamStore``,
``EventStore``), how the subject, session, task and run of a source are
found (``NameRule``), and holds the changes made by hand to the plan
(``Edit``).

Stores carry a **box**: the part of a rig that one subject is in, such
as ``"A"`` for the stores ``A465``, ``A405`` and ``PrtA`` of a rig with
four boxes. The subject of each box can come from one field split into
parts (the Synapse Subject field ``"S01_S02_S03_S04"``), and a store
without a box belongs to every box of its source.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from dataclasses import field as _field

__all__ = [
    "NAME_FIELDS",
    "STREAM_TYPES",
    "RULE_SOURCES",
    "StreamStore",
    "EventStore",
    "NameRule",
    "Edit",
    "Profile",
    "ROW_FIELDS",
]

#: The names of a recording that the name rules give, in order
NAME_FIELDS = ("subject", "session", "task", "run")
#: The types a raw channel can have
STREAM_TYPES = ("signal", "isosbestic", "control", "ratiometric")
#: Where a name comes from (``NameRule.source``), besides another name
RULE_SOURCES = ("value", "path", "notes", "start")
#: What an edit can change in one row of the plan
ROW_FIELDS = ("label", "channel", "type", "reference", "events")


def _unknown(kind: str, data: dict, known) -> None:
    extra = sorted(set(data) - set(known))
    if extra:
        raise ValueError(f"Unknown keys of {kind}: {', '.join(extra)}.")


@dataclass
class StreamStore:
    """A stream store that becomes a raw channel.

    Args:
        store: The name of the store.
        type: The type of the channel: ``"signal"``, ``"isosbestic"``,
            ``"control"`` or ``"ratiometric"``.
        channel: The name of the channel.
        reference: The channel that is its reference, or ``""``.
        label: The recording site, the label of the recording.
        box: The box of the store, or ``""`` for every box.
        store_channel: For a store of several channels, the one to take
            (counted from 1); None for a store of one channel.
    """

    store: str
    type: str = "signal"
    channel: str = ""
    reference: str = ""
    label: str = ""
    box: str = ""
    store_channel: int | None = None

    def to_dict(self) -> dict:
        data = asdict(self)
        return {k: v for k, v in data.items() if k == "store" or v not in ("", None)}

    @classmethod
    def from_dict(cls, data: dict) -> StreamStore:
        _unknown("a stream store", data, [f.name for f in fields(cls)])
        if "store" not in data:
            raise ValueError("A stream store has no 'store'.")
        values = dict(data)
        if values.get("store_channel") is not None:
            values["store_channel"] = int(values["store_channel"])
        return cls(**values)


@dataclass
class EventStore:
    """An event store that becomes an events file of a run.

    Args:
        store: The name of the store.
        events: The name of the events file: ``"events"`` for the
            events that ``Dataset.load_events`` reads by default, or
            another, such as ``"sync"`` for camera frames.
        decode: How its values become events; one of the ``decodes`` of
            the format: for TDT ``"bits"`` (a port word, one event type
            per bit) or ``"bounded"`` (one event type per value, with
            durations from the offsets); for MedPC ``"medpc"``.
        names: A bit (``"0"`` for the lowest) or a value (``"1"``) to the
            name of its events; one without a name keeps its number.
        invert: For ``"bits"``: whether a bit is on when it is 0.
        box: The box of the store, or ``""`` for every box.
        options: What the format needs besides, such as the arrays of a
            MedPC file (``{"timestamps": "Z"}``).
        align: How to move the events onto the clock of the recording
            (MedPC): ``{"to": <events name>, "by": [<event types>]}``.
    """

    store: str
    events: str = "events"
    decode: str = "bits"
    names: dict = _field(default_factory=dict)
    invert: bool = False
    box: str = ""
    options: dict = _field(default_factory=dict)
    align: dict | None = None

    def to_dict(self) -> dict:
        data = asdict(self)
        keep = {"store", "events", "decode"}
        return {k: v for k, v in data.items() if k in keep or v not in ("", None, False, {})}

    @classmethod
    def from_dict(cls, data: dict) -> EventStore:
        _unknown("an event store", data, [f.name for f in fields(cls)])
        if "store" not in data:
            raise ValueError("An event store has no 'store'.")
        values = dict(data)
        values["names"] = {str(k): str(v) for k, v in (values.get("names") or {}).items()}
        return cls(**values)

    def name_list(self, n: int = 16) -> list:
        """The names of the bits of a port word, bit 0 first."""
        return [self.names.get(str(i), str(i)) for i in range(n)]


@dataclass
class NameRule:
    """Where one name of the recordings of a source comes from.

    Args:
        source: ``"value"`` (``value``), ``"path"`` (a regular
            expression on the path of the source), ``"notes"`` (a field
            of the source, such as ``Subject``), ``"start"`` (the start
            of the recording, formatted with ``format``), or another of
            ``NAME_FIELDS``, whose value (after the clean-up of the
            profile) the pattern is applied to.
        value: The name, for ``"value"``.
        pattern: A regular expression, searched for in the text. The
            name is its group named as the name (``session``), else its
            first group, else what it matched. For the subject, groups
            ``subject_A``, ``subject_B``, ... give the subject of each
            box.
        field: The field of the source, for ``"notes"``.
        split: Text that splits the name into one part per box, in the
            order of ``boxes``.
        boxes: The boxes of the parts of a split name.
        short_ids: Whether a part shorter than the first is completed by
            the start of the first (``"046139_40"`` gives ``046139`` and
            ``046140``).
        format: The ``strftime`` format, for ``"start"``.
    """

    source: str = "value"
    value: str = ""
    pattern: str = ""
    field: str = ""
    split: str = ""
    boxes: list = _field(default_factory=list)
    short_ids: bool = False
    format: str = ""

    def to_dict(self) -> dict:
        data = {"from": self.source}
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name != "source" and value not in ("", False, [], None):
                data[f.name] = value
        if self.source == "value":
            data = {k: v for k, v in data.items() if k != "from"}
            data.setdefault("value", "")
        return data

    @classmethod
    def from_dict(cls, data: dict) -> NameRule:
        known = ["from"] + [f.name for f in fields(cls) if f.name != "source"]
        _unknown("a name rule", data, known)
        values = {k: v for k, v in data.items() if k != "from"}
        values["source"] = data.get("from", "value")
        if values["source"] not in RULE_SOURCES + NAME_FIELDS:
            raise ValueError(
                f"A name comes from one of {', '.join(RULE_SOURCES + NAME_FIELDS)}, "
                f"not {values['source']!r}."
            )
        values["boxes"] = [str(b) for b in values.get("boxes", [])]
        return cls(**values)


@dataclass
class Edit:
    """A change made by hand to the plan, kept by the path of the source
    so that it holds when the sources are scanned again.

    Args:
        source: The path of the source.
        box: The box it applies to, or None for every box.
        store: The store it applies to, or None for every store.
        skip: Whether the rows are left out of the import.
        values: New values: a name of ``NAME_FIELDS`` for every row of
            the source and box, or one of ``ROW_FIELDS`` for the rows of
            the store.
    """

    source: str
    box: str | None = None
    store: str | None = None
    skip: bool = False
    values: dict = _field(default_factory=dict)

    def to_dict(self) -> dict:
        data = {"source": self.source}
        if self.box is not None:
            data["box"] = self.box
        if self.store is not None:
            data["store"] = self.store
        if self.skip:
            data["skip"] = True
        data.update(self.values)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> Edit:
        _unknown("an edit", data, ("source", "box", "store", "skip") + NAME_FIELDS + ROW_FIELDS)
        if "source" not in data:
            raise ValueError("An edit has no 'source'.")
        values = {k: str(v) for k, v in data.items() if k in NAME_FIELDS + ROW_FIELDS}
        return cls(
            source=data["source"], box=data.get("box"), store=data.get("store"),
            skip=bool(data.get("skip", False)), values=values,
        )

    def key(self) -> tuple:
        return (self.source, self.box, self.store)


def default_names() -> dict:
    """The name rules of a new profile: the subject from the Subject
    field of the source, the session from the name of the source, the
    task ``task`` and the run ``01``."""
    return {
        "subject": NameRule("notes", field="Subject"),
        "session": NameRule("path", pattern=r"([^/]+)$"),
        "task": NameRule("value", value="task"),
        "run": NameRule("value", value="01"),
    }


@dataclass
class Profile:
    """The rules of one kind of import into a project.

    Args:
        format: The name of the format (``behapy.importers.IMPORTERS``).
        source_root: The folder of the sources: an absolute path (the
            instrument storage), or a path relative to the project;
            ``""`` for ``sourcedata`` in the project.
        include: ``glob`` patterns of the source paths to import
            (``"Rig1-*/*"``); every source when empty.
        copy_sources: Whether a source is copied into ``sourcedata/``
            of the project before it is read.
        streams: The ``StreamStore`` roles.
        events: The ``EventStore`` roles.
        names: ``NameRule`` of each of ``NAME_FIELDS``.
        dots: Whether ``_`` and ``-`` in the names become ``.``
            (``"Mag-02"`` gives ``Mag.02``); a name with ``_`` cannot be
            read back from file names.
        edits: The ``Edit`` changes made by hand.
    """

    format: str = "tdt"
    source_root: str = ""
    include: list = _field(default_factory=list)
    copy_sources: bool = False
    streams: list = _field(default_factory=list)
    events: list = _field(default_factory=list)
    names: dict = _field(default_factory=default_names)
    dots: bool = True
    edits: list = _field(default_factory=list)

    def to_dict(self) -> dict:
        """The profile as JSON data, in the form of its file."""
        return {
            "format": self.format,
            "source_root": self.source_root,
            "include": list(self.include),
            "copy_sources": self.copy_sources,
            "streams": [s.to_dict() for s in self.streams],
            "events": [e.to_dict() for e in self.events],
            "names": {k: self.names[k].to_dict() for k in NAME_FIELDS if k in self.names},
            "dots": self.dots,
            "edits": [e.to_dict() for e in self.edits],
        }

    @classmethod
    def from_dict(cls, data: dict) -> Profile:
        """A profile from its JSON data.

        Raises:
            ValueError: An unknown key, a missing store, or a name rule
                that names an unknown source.
        """
        _unknown("a profile", data, [f.name for f in fields(cls)])
        names = default_names()
        rules = dict(data.get("names") or {})
        # (the plan put ``dots`` among the names)
        dots = rules.pop("dots", data.get("dots", True))
        for key, rule in rules.items():
            if key not in NAME_FIELDS:
                raise ValueError(f"Unknown name {key!r}; the names are {', '.join(NAME_FIELDS)}.")
            names[key] = NameRule.from_dict(rule)
        return cls(
            format=str(data.get("format", "tdt")),
            source_root=str(data.get("source_root", "")),
            include=[str(p) for p in data.get("include", [])],
            copy_sources=bool(data.get("copy_sources", False)),
            streams=[StreamStore.from_dict(s) for s in data.get("streams", [])],
            events=[EventStore.from_dict(e) for e in data.get("events", [])],
            names=names,
            dots=bool(dots),
            edits=[Edit.from_dict(e) for e in data.get("edits", [])],
        )

    def boxes(self) -> list:
        """The boxes that the stores name, sorted."""
        return sorted({s.box for s in self.streams + self.events if s.box})

    def stream(self, store: str, box: str = "", store_channel=None) -> StreamStore | None:
        for role in self.streams:
            if role.store == store and role.box == box and role.store_channel == store_channel:
                return role
        return None

    def event(self, store: str, events: str | None = None) -> EventStore | None:
        """The event role of a store (of one events file, when named)."""
        for role in self.events:
            if role.store == store and (events is None or role.events == events):
                return role
        return None

    def edit(self, source: str, box=None, store=None) -> Edit | None:
        for edit in self.edits:
            if edit.key() == (source, box, store):
                return edit
        return None

    def with_edit(self, source: str, box=None, store=None, *, skip=None, **values) -> Profile:
        """A copy with an edit changed: ``skip`` set when given, and the
        values set (an empty value removes it). An edit left with
        nothing goes."""
        edits = [replace(e, values=dict(e.values)) for e in self.edits]
        current = next((e for e in edits if e.key() == (source, box, store)), None)
        if current is None:
            current = Edit(source, box, store)
            edits.append(current)
        if skip is not None:
            current.skip = bool(skip)
        for key, value in values.items():
            if key not in NAME_FIELDS + ROW_FIELDS:
                raise ValueError(f"An edit cannot change {key!r}.")
            if value in ("", None):
                current.values.pop(key, None)
            else:
                current.values[key] = str(value)
        if not current.skip and not current.values:
            edits.remove(current)
        return replace(self, edits=edits)
