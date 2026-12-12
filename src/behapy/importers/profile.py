"""The import profile: the rules that turn the sources under a folder
into raw recordings and events files.

A project keeps its profiles in ``etc/import/<name>.json``
(``Dataset.load_import_profile``). A profile names the format and the
source root, says what each store of a source is (``StreamStore``,
``EventStore``), gives the subject, session, task and run of a source as
templates on its metadata (``behapy.importers.names``: ``"{path.2}"``,
``"{Subject.1}"``), and holds the changes made by hand to the plan and
to the names (``Edit``).

Stores carry a **box**: the part of a rig that one subject is in, such
as ``"A"`` for the stores ``A465``, ``A405`` and ``PrtA`` of a rig with
four boxes. A name can have a template per box (the subject of box A
from the first part of the Synapse Subject field ``"S01_S02"``, of box
B from the second), and a store without a box belongs to every box of
its source.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from dataclasses import field as _field

__all__ = [
    "NAME_FIELDS",
    "STREAM_TYPES",
    "StreamStore",
    "EventStore",
    "Edit",
    "Profile",
    "ROW_FIELDS",
]

#: The names of a recording that the templates give, in order
NAME_FIELDS = ("subject", "session", "task", "run")
#: The types a raw channel can have
STREAM_TYPES = ("signal", "isosbestic", "control", "ratiometric")
# The keys of the name rules of an earlier draft of the profile
_OLD_RULE_KEYS = {"from", "value", "pattern", "field", "split", "boxes", "short_ids", "format"}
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
    """The name templates of a new profile: the subject from the Subject
    field of the source, the session from the last folder of its path,
    the task ``task`` and the run ``01``."""
    return {"subject": "{Subject}", "session": "{path.-1}", "task": "task", "run": "01"}


def _template(name: str, value):
    """A name template as a profile holds it: text, or text per box."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        if set(value) & _OLD_RULE_KEYS:
            raise ValueError(
                f"The {name} is a rule of an earlier draft of the profile; a name is a "
                'template now, such as "{Subject}" or "{path.2}", or one per box, such as '
                '{"A": "{Subject.1}", "B": "{Subject.2}"}.'
            )
        return {str(box): str(text) for box, text in value.items()}
    raise ValueError(f"The {name} is text, or text per box, not {value!r}.")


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
        names: The template of each of ``NAME_FIELDS``
            (``behapy.importers.names``): text, or a dict from box to
            text for a name that differs between the boxes.
        short_ids: Whether the subject of a box that is shorter than
            that of the first box is completed by the start of the
            first (``046139`` and ``40`` give ``046139`` and ``046140``).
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
    short_ids: bool = False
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
            "names": {k: (dict(v) if isinstance(v, dict) else v)
                      for k, v in self.names.items()},
            "short_ids": self.short_ids,
            "dots": self.dots,
            "edits": [e.to_dict() for e in self.edits],
        }

    @classmethod
    def from_dict(cls, data: dict) -> Profile:
        """A profile from its JSON data.

        Raises:
            ValueError: An unknown key, a missing store, or a name that
                is not text or text per box.
        """
        _unknown("a profile", data, [f.name for f in fields(cls)])
        names = default_names()
        for key, value in dict(data.get("names") or {}).items():
            if key not in NAME_FIELDS:
                raise ValueError(f"Unknown name {key!r}; the names are {', '.join(NAME_FIELDS)}.")
            names[key] = _template(key, value)
        return cls(
            format=str(data.get("format", "tdt")),
            source_root=str(data.get("source_root", "")),
            include=[str(p) for p in data.get("include", [])],
            copy_sources=bool(data.get("copy_sources", False)),
            streams=[StreamStore.from_dict(s) for s in data.get("streams", [])],
            events=[EventStore.from_dict(e) for e in data.get("events", [])],
            names=names,
            short_ids=bool(data.get("short_ids", False)),
            dots=bool(data.get("dots", True)),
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
