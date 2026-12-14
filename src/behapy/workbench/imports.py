"""The import session: the Import tab of the desktop app, without a
window.

An ``ImportSession`` is one project opened for import: an import profile
being edited (with undo), the scan of its sources, and the plan made from
both, with the status of each row. The tables of the steps of the
Import tab are made here: the stores with their roles (``stores``, one
row per role, edited by ``set_store``), the metadata of each source
(``metadata``, with the parts of a value that a name template can take:
``parts_of``), and the names each source gets (``names_table``, changed
by hand with ``set_names``). The long calls run in a ``JobPool``:
``scan_call``, ``import_call`` and ``preview_call`` give the function and
its arguments to submit, and ``set_sources`` and ``finish_import`` take
what the jobs return.

Every file of the project is read and written through
``behapy.dataset.Dataset``; the sources are read by the importers of
``behapy.importers``.
"""

from __future__ import annotations

import logging
from dataclasses import replace

import numpy as np
import pandas as pd

from behapy.dataset import Dataset
from behapy.importers import (
    IMPORTERS,
    NAME_FIELDS,
    ROW_FIELDS,
    STREAM_TYPES,
    EventStore,
    ImportResult,
    Profile,
    StreamStore,
    field_parts,
    importer,
    plan_project,
    profile_from_map,
    read_experiment,
    read_session_map,
    record_import,
    relative_root,
    row_recording,
    run_import,
    scan_sources,
    select,
    source_fields,
    source_names,
    source_root,
)

from .jobs import PROGRESS

__all__ = [
    "ImportSession",
    "formats",
    "names_text",
    "parse_names",
    "read_preview",
    "NAMES_COLUMNS",
    "REPLACED_COLUMNS",
    "ROLES",
    "STORE_COLUMNS",
]

logger = logging.getLogger(__name__)

#: The roles a store can have in the table of the stores: a type of
#: channel, ``"events"``, or ``""`` for none
ROLES = ("",) + STREAM_TYPES + ("events",)
#: The columns of ``ImportSession.stores``: what the scan found of a
#: store, then its role
STORE_COLUMNS = ("store", "kind", "fs", "channels", "sources", "role", "box", "channel",
                 "reference", "label", "store_channel", "events", "decode", "names", "invert")
#: The columns of ``ImportSession.names_table``
NAMES_COLUMNS = ("source", "box") + NAME_FIELDS + ("edited", "problem")
#: The columns of ``ImportSession.replaced``
REPLACED_COLUMNS = ("row", "source", "store", "file", "status", "rejections", "stored")


def formats() -> dict:
    """The formats that can be imported: name to title."""
    return {name: cls.title for name, cls in sorted(IMPORTERS.items())}


def read_preview(root: str, fmt: str, source: str, streams: list) -> dict:
    """The samples of some stream stores of a source, for a look before
    the import (a job: it reads the source).

    Args:
        root: The source root.
        fmt: The name of the format.
        source: The path of the source.
        streams: ``(store, store channel)`` pairs.

    Returns:
        ``(store, store channel)`` to its ``StreamData``, or to the text
        of why it could not be read.
    """
    data = importer(fmt).read(root, source, list(streams), [])
    found = dict(data.streams)
    found.update(data.problems)
    return found


def parse_names(text: str) -> dict:
    """The names of the values of an event store from text:
    ``"0: lp, 1: mag"`` gives ``{"0": "lp", "1": "mag"}``.

    Raises:
        ValueError: A part that is not ``<value>: <name>``.
    """
    names = {}
    for part in str(text).replace("\n", ",").split(","):
        if not part.strip():
            continue
        if ":" not in part:
            raise ValueError(f"{part.strip()!r} is not '<value>: <name>'")
        key, name = part.split(":", 1)
        if key.strip() and name.strip():
            names[key.strip()] = name.strip()
    return names


def names_text(names: dict) -> str:
    """The names of the values of an event store as text."""
    return ", ".join(f"{k}: {v}" for k, v in names.items())


def _text(value) -> str:
    if value is None:
        return ""
    if hasattr(value, "strftime"):
        return value.strftime("%Y-%m-%d %H:%M")
    return str(value)


class ImportSession:
    """One project opened for import.

    Args:
        root: The project folder.
        name: The import profile to open; None for the first of the
            project, or a new profile ``fp`` when it has none.
    """

    def __init__(self, root, name: str | None = None):
        self.dataset = Dataset(root)
        names = self.dataset.import_profiles()
        self.sources: list = []
        self._plan = None
        self._undo: list = []
        self._redo: list = []
        if name is None and names:
            name = names[0]
        if name is not None and name in names:
            self.open_profile(name)
        else:
            self.name = name or "fp"
            self.profile = Profile()
            self.modified = False

    def __repr__(self):
        return f"ImportSession({str(self.dataset.root)!r}, {self.name!r})"

    # ------------------------------------------------------------------
    # Profiles

    def profiles(self) -> list:
        """The names of the import profiles of the project."""
        return self.dataset.import_profiles()

    def open_profile(self, name: str) -> None:
        """Open a profile of the project; the scan is kept when its
        sources are those of the profile open before."""
        profile = Profile.from_dict(self.dataset.load_import_profile(name))
        self._reset(name, profile)

    def new_profile(self, name: str, fmt: str = "tdt", source_root: str = "") -> None:
        """Start a new profile, not saved until ``save_profile``.

        Raises:
            ValueError: A bad name, a name the project has, or an
                unknown format.
        """
        self.dataset.import_profile_path(name)
        if name in self.profiles():
            raise ValueError(f"The project has a profile {name!r}.")
        importer(fmt)
        self._reset(name, Profile(format=fmt, source_root=source_root))
        self.modified = True

    def _reset(self, name, profile) -> None:
        old = getattr(self, "profile", None)
        if old is None or self._source_key(old) != self._source_key(profile):
            self.sources = []
        self.name = name
        self.profile = profile
        self.modified = False
        self._undo.clear()
        self._redo.clear()
        self._plan = None

    def save_profile(self, name: str | None = None) -> str:
        """Write the profile (under another name when given); returns the
        path of its file."""
        if name is not None:
            self.dataset.import_profile_path(name)
            self.name = name
        fn = self.dataset.save_import_profile(self.name, self.profile.to_dict())
        self.modified = False
        return str(fn)

    # ------------------------------------------------------------------
    # Edits, with undo

    @staticmethod
    def _source_key(profile: Profile) -> tuple:
        return (profile.format, profile.source_root, tuple(profile.include))

    def change(self, profile: Profile) -> bool:
        """Make ``profile`` the profile, as one step to undo. A change of
        the format, the source root or the include patterns drops the
        scan. Returns whether anything changed."""
        if profile == self.profile:
            return False
        self._undo.append(self.profile)
        self._redo.clear()
        self._set(profile)
        return True

    def _set(self, profile: Profile) -> None:
        if self._source_key(profile) != self._source_key(self.profile):
            self.sources = []
        self.profile = profile
        self.modified = True
        self._plan = None

    def update(self, **fields) -> bool:
        """Change fields of the profile: ``format``, ``source_root``,
        ``include``, ``copy_sources``, ``dots``."""
        unknown = set(fields) - {"format", "source_root", "include", "copy_sources", "dots"}
        if unknown:
            raise ValueError(f"update cannot change {', '.join(sorted(unknown))}.")
        if "format" in fields:
            importer(fields["format"])
        if "include" in fields:
            fields["include"] = [str(p).strip() for p in fields["include"] if str(p).strip()]
        return self.change(replace(self.profile, **fields))

    def set_streams(self, roles) -> bool:
        """Replace the stream roles."""
        roles = [StreamStore.from_dict(r) if isinstance(r, dict) else r for r in roles]
        return self.change(replace(self.profile, streams=list(roles)))

    def set_events(self, roles) -> bool:
        """Replace the event roles."""
        roles = [EventStore.from_dict(r) if isinstance(r, dict) else r for r in roles]
        return self.change(replace(self.profile, events=list(roles)))

    def set_name(self, name: str, template) -> bool:
        """Set the template of one of ``NAME_FIELDS``: text, or a dict
        from box to text (``behapy.importers.names``)."""
        if name not in NAME_FIELDS:
            raise ValueError(f"The names are {', '.join(NAME_FIELDS)}, not {name!r}.")
        if isinstance(template, dict):
            template = {str(box): str(text) for box, text in template.items()}
        else:
            template = str(template)
        return self.change(replace(self.profile, names={**self.profile.names, name: template}))

    def boxes(self) -> list:
        """The boxes of the profile: those its stores name, or else those
        of a name with a template per box."""
        boxes = self.profile.boxes()
        if not boxes:
            boxes = sorted({box for t in self.profile.names.values() if isinstance(t, dict)
                            for box in t})
        return boxes

    def set_per_box(self, name: str, per_box: bool) -> bool:
        """Give a name a template per box (each box starts with the
        template it had), or one template for every box (that of the
        first box)."""
        template = self.profile.names.get(name, "")
        if per_box and not isinstance(template, dict):
            return self.set_name(name, {box: template for box in self.boxes() or ["A"]})
        if not per_box and isinstance(template, dict):
            return self.set_name(name, next(iter(template.values()), ""))
        return False

    def set_short_ids(self, on: bool) -> bool:
        """Whether short subject IDs of a box are completed by the start
        of the ID of the first box."""
        return self.change(replace(self.profile, short_ids=bool(on)))

    def set_store(self, store: str, in_box: str = "", **values) -> bool:
        """Change the role of a store in the box ``in_box``, as a row of
        ``stores`` holds it: ``role`` (one of ``ROLES``; ``""`` takes the role
        away), ``box``, ``channel``, ``reference``, ``label``,
        ``store_channel``, ``events``, ``decode``, ``names`` (text, as
        ``"0: lp, 1: mag"``, or a dict) and ``invert``. The values not
        given are kept.

        Raises:
            ValueError: An unknown column or role, or names that cannot
                be read.
        """
        unknown = set(values) - set(STORE_COLUMNS[5:])
        if unknown:
            raise ValueError(f"A store has no {', '.join(sorted(unknown))}.")
        current = next((r for r in self.profile.streams + self.profile.events
                        if r.store == store and r.box == in_box), None)
        row = self._role_row(current) if current is not None else {"role": "", "box": in_box}
        row.update(values)
        role = row.get("role", "")
        if role not in ROLES:
            raise ValueError(f"A role is one of {', '.join(r or '(none)' for r in ROLES)}, "
                             f"not {role!r}.")
        names = row.get("names", {})
        if not isinstance(names, dict):
            names = parse_names(names)
        new_box = str(row.get("box") or "").strip()
        if role in STREAM_TYPES:
            channel = row.get("store_channel")
            made = StreamStore(
                store, type=role, box=new_box, channel=str(row.get("channel") or "").strip(),
                reference=str(row.get("reference") or "").strip(),
                label=str(row.get("label") or "").strip(),
                store_channel=int(channel) if channel not in (None, "", 0) else None,
            )
        elif role == "events":
            decodes = importer(self.profile.format).decodes
            made = EventStore(
                store, box=new_box, events=str(row.get("events") or "events").strip(),
                decode=str(row.get("decode") or decodes[0]), names=names,
                invert=bool(row.get("invert", False)),
            )
        else:
            return self.assign_store(store, "", in_box, box=in_box)
        kind = "stream" if role in STREAM_TYPES else "events"
        return self.assign_store(store, kind, in_box, **self._values(made))

    @staticmethod
    def _values(role) -> dict:
        values = {k: v for k, v in vars(role).items() if k != "store"}
        if isinstance(role, EventStore):
            for key in ("align", "options"):
                if not values.get(key):
                    values.pop(key, None)
        return values

    @staticmethod
    def _role_row(role) -> dict:
        if isinstance(role, StreamStore):
            return {"role": role.type, "box": role.box, "channel": role.channel,
                    "reference": role.reference, "label": role.label,
                    "store_channel": role.store_channel}
        return {"role": "events", "box": role.box, "events": role.events,
                "decode": role.decode, "names": dict(role.names), "invert": role.invert}

    def assign_store(self, store: str, role: str, previous_box: str | None = None,
                     **values) -> bool:
        """Give a store of the scan a role: ``"stream"``, ``"events"`` or
        ``""`` (none); the values are those of a ``StreamStore`` or an
        ``EventStore``. A store keeps one role per box: the role of the
        store in ``previous_box`` (by default the box of the values) is
        replaced, and the options and the alignment of an event role
        stay unless they are given."""
        box = values.get("box", "")
        old = box if previous_box is None else previous_box
        kept = {}
        if role == "events":
            # what the table does not show of an event role stays
            before = next((r for r in self.profile.events if r.store == store and r.box == old),
                          None)
            if before is not None:
                kept = {"options": before.options, "align": before.align}
                kept = {k: v for k, v in kept.items() if v and k not in values}
        streams = [r for r in self.profile.streams if not (r.store == store and r.box in (box, old))]
        events = [r for r in self.profile.events if not (r.store == store and r.box in (box, old))]
        if role == "stream":
            streams.append(StreamStore(store, **values))
        elif role == "events":
            events.append(EventStore(store, **kept, **values))
        elif role:
            raise ValueError(f"A store is a 'stream', 'events' or '', not {role!r}.")
        return self.change(replace(self.profile, streams=streams, events=events))

    def edit_rows(self, rows, **values) -> bool:
        """Change rows of the plan by hand, as one step to undo. A name
        (``subject``, ``session``, ``task``, ``run``) is changed for every
        row of the source and box of a row; ``label``, ``channel``,
        ``type``, ``reference`` and ``events`` for the store of a row. An
        empty value takes the edit back."""
        plan, _ = self.plan
        profile = self.profile
        names = {k: v for k, v in values.items() if k in NAME_FIELDS}
        fields = {k: v for k, v in values.items() if k in ROW_FIELDS}
        unknown = set(values) - set(names) - set(fields)
        if unknown:
            raise ValueError(f"A row cannot change {', '.join(sorted(unknown))}.")
        for i in rows:
            row = plan.loc[i]
            if not row["kind"]:
                continue
            box = row["box"] or None
            if names:
                profile = profile.with_edit(row["source"], box, None, **names)
                # a name set for single stores (by a session map) would win
                for edit in self._store_name_edits(row["source"], box, profile):
                    clear = {n: "" for n in names if n in edit.values}
                    if clear:
                        profile = profile.with_edit(row["source"], edit.box, edit.store, **clear)
            if fields:
                profile = profile.with_edit(row["source"], box, row["store"], **fields)
        return self.change(profile)

    def skip_rows(self, rows, skip: bool = True) -> bool:
        """Leave rows of the plan out of the import (or take them back)."""
        plan, _ = self.plan
        profile = self.profile
        for i in rows:
            row = plan.loc[i]
            if row["kind"]:
                profile = profile.with_edit(row["source"], row["box"] or None, row["store"],
                                            skip=skip)
        return self.change(profile)

    def skip_sources(self, sources, skip: bool = True) -> bool:
        """Leave whole sources out of the import (or take them back)."""
        profile = self.profile
        for source in sources:
            profile = profile.with_edit(source, skip=skip)
        return self.change(profile)

    def from_session_map(self, map_fn, experiment_fn=None, source_folder=None) -> bool:
        """Make the profile from a session map of ``behapy tdt2bids`` (and
        its ``experiment.json``): the roles of its stores, with the box of
        each when its blocks hold several subjects, the names of its
        blocks kept as edits, and only its blocks to import (its
        ``include``; ``profile_from_map``). The format becomes ``tdt``.

        Args:
            map_fn: The session map.
            experiment_fn: The ``experiment.json``, or None.
            source_folder: The folder that the blocks of the map are in;
                None keeps the source root of the profile.
        """
        table = read_session_map(map_fn)
        experiment = read_experiment(experiment_fn) if experiment_fn else None
        root = (self.profile.source_root if source_folder is None
                else relative_root(self.dataset, source_folder))
        made = profile_from_map(table, experiment, source_root=root, keep_names=True,
                                only_map=True)
        return self.change(replace(made, copy_sources=self.profile.copy_sources))

    def _source(self, source: str):
        for info in self.sources:
            if info.path == source:
                return info
        raise KeyError(f"No source {source!r} was scanned.")

    def names_of(self, source: str) -> tuple:
        """``(names, problems)`` of one scanned source: each of
        ``NAME_FIELDS`` to its names by box, as the templates give them
        (``behapy.importers.source_names``)."""
        return source_names(self._source(source), self.profile)

    def set_names(self, source: str, box: str = "", **values) -> bool:
        """Change the names of a source by hand, for what the files and
        paths do not hold; an empty value takes the change back. A name
        with a template per box is changed for ``box``, another for
        every box of the source."""
        unknown = set(values) - set(NAME_FIELDS)
        if unknown:
            raise ValueError(f"The names are {', '.join(NAME_FIELDS)}, not "
                             f"{', '.join(sorted(unknown))}.")
        profile = self.profile
        for name, value in values.items():
            value = str(value or "").strip()
            per_box = isinstance(profile.names.get(name), dict) and box
            keys = [box, None] if per_box else [None, box or None]
            profile = profile.with_edit(source, keys[0], None, **{name: value})
            if keys[1] is not None or not value:
                profile = profile.with_edit(source, keys[1], None, **{name: ""})
            # a name set for single stores (by a session map) would win
            for edit in self._store_name_edits(source, box if per_box else None, profile):
                if name in edit.values:
                    profile = profile.with_edit(source, edit.box, edit.store, **{name: ""})
        return self.change(profile)

    def _stores_of_box(self, source: str, box) -> set:
        """The stores whose rows a box of a source has (every store for
        ``None``)."""
        return {r.store for r in self.profile.streams + self.profile.events
                if box is None or not r.box or r.box == box}

    def _store_name_edits(self, source: str, box, profile=None) -> list:
        """The edits of single stores of a source that set names, for a
        box (or every box for ``None``)."""
        profile = profile or self.profile
        stores = self._stores_of_box(source, box)
        return [e for e in profile.edits
                if e.source == source and e.store is not None and e.store in stores
                and (box is None or e.box in (None, box))
                and any(n in e.values for n in NAME_FIELDS)]

    def can_undo(self) -> bool:
        return bool(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo(self) -> bool:
        if not self._undo:
            return False
        self._redo.append(self.profile)
        self._set(self._undo.pop())
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        self._undo.append(self.profile)
        self._set(self._redo.pop())
        return True

    # ------------------------------------------------------------------
    # The scan and the plan

    def source_root(self) -> str:
        """The folder of the sources of the profile."""
        return str(source_root(self.dataset, self.profile))

    def scan_call(self) -> tuple:
        """``(fn, args, kwargs)`` of the scan, to submit to a ``JobPool``;
        its result goes to ``set_sources``."""
        profile = self.profile
        return scan_sources, (self.source_root(), profile.format, list(profile.include)), {
            "progress": PROGRESS
        }

    def set_sources(self, sources) -> None:
        """Take the result of a scan."""
        self.sources = list(sources)
        self._plan = None

    def refresh(self) -> None:
        """Make the plan again, from what the project holds now."""
        self._plan = None

    @property
    def plan(self) -> tuple:
        """``(plan, status)``: the checked plan of the profile and the
        scan, and the status of each row (``behapy.importers``)."""
        if self._plan is None:
            self._plan = plan_project(self.dataset, self.profile, self.sources)
        return self._plan

    def counts(self) -> dict:
        """The number of rows of each status."""
        _, status = self.plan
        return {k: int(v) for k, v in status.value_counts().items()}

    def stores(self) -> pd.DataFrame:
        """The stores that the scan found, with the number of sources that
        have each, and their roles: one row per role (a store can have
        one in each box), and one for a store without a role, whose
        ``role`` is ``""``. A store of the profile that the scan did not
        find has a row too. Columns ``STORE_COLUMNS``; ``names`` as
        text."""
        found = {}
        for info in self.sources:
            for store in info.stores.values():
                entry = found.setdefault(store.name, {
                    "store": store.name, "kind": store.kind, "fs": store.fs,
                    "channels": store.channels, "sources": 0,
                })
                entry["sources"] += 1
                entry["channels"] = max(entry["channels"], store.channels)
        roles = {}
        for role in self.profile.streams + self.profile.events:
            roles.setdefault(role.store, []).append(role)
            found.setdefault(role.store, {"store": role.store, "kind": "", "fs": None,
                                          "channels": 0, "sources": 0})
        empty = {"role": "", "box": "", "channel": "", "reference": "", "label": "",
                 "store_channel": None, "events": "", "decode": "", "names": "",
                 "invert": False}
        rows = []
        for name, entry in sorted(found.items()):
            for role in sorted(roles.get(name, []), key=lambda r: r.box) or [None]:
                row = dict(entry, **empty)
                if role is not None:
                    values = self._role_row(role)
                    if "names" in values:
                        values["names"] = names_text(values["names"])
                    row.update(values)
                rows.append(row)
        frame = pd.DataFrame(rows, columns=list(STORE_COLUMNS))
        frame["store_channel"] = frame["store_channel"].astype(object)
        return frame

    def metadata(self) -> pd.DataFrame:
        """What the scan found in each source that a name can take: one
        row per source, one column per field (``behapy.importers.names``:
        ``path.1``, ``path.2``, ..., the fields of the source, ``start``),
        as text."""
        rows, columns = [], ["source"]
        for info in self.sources:
            if info.problem:
                continue
            fields = source_fields(info)
            fields.pop("path")
            for key in fields:
                if key not in columns:
                    columns.append(key)
            rows.append({"source": info.path, **{k: _text(v) for k, v in fields.items()}})
        return pd.DataFrame(rows, columns=columns).fillna("")

    def parts_of(self, source: str, field: str) -> list:
        """``(reference, text)`` of a field of a source and of its parts,
        to put in a template."""
        fields = source_fields(self._source(source))
        if field == "source":
            field = "path"
        if field not in fields:
            raise KeyError(f"{source} has no {field}.")
        return field_parts(field, fields[field])

    def _source_boxes(self, info) -> list:
        boxes = sorted({r.box for r in self.profile.streams + self.profile.events
                        if r.box and r.store in info.stores})
        if not boxes and not (self.profile.streams or self.profile.events):
            boxes = self.boxes()
        return boxes or [""]

    def names_table(self) -> pd.DataFrame:
        """The names of each source and box, as the templates give them
        and with the changes made by hand (listed in ``edited``), and
        why a name is missing (``problem``). A name set for single
        stores (by a session map) is that of the box's stores, or all of
        them, as ``01, 02``, when they differ."""
        rows = []
        for info in self.sources:
            if info.problem:
                continue
            names, problems = source_names(info, self.profile)
            for box in self._source_boxes(info):
                row = {"source": info.path, "box": box}
                missing = []
                for name in NAME_FIELDS:
                    values = names.get(name, {})
                    row[name] = values.get(box, values.get("", ""))
                edited = []
                for key in (None, box or None):
                    edit = self.profile.edit(info.path, key, None)
                    if edit is not None:
                        for name, value in edit.values.items():
                            if name in NAME_FIELDS:
                                row[name] = value
                                edited.append(name)
                # names set for single stores (by a session map): the
                # names of the box's stores, listed when they differ
                # (an edit of the store in this box after one of the store)
                by_store = sorted(self._store_name_edits(info.path, box or None),
                                  key=lambda e: e.box is not None)
                stores = sorted(self._stores_of_box(info.path, box or None) & set(info.stores))
                for name in NAME_FIELDS:
                    set_for = {e.store: e.values[name] for e in by_store if name in e.values}
                    if set_for:
                        found = {set_for.get(store, row[name]) for store in stores}
                        row[name] = ", ".join(sorted(found))
                        edited.append(name)
                for name in NAME_FIELDS:
                    if not row[name]:
                        why = problems.get(name, {})
                        missing.append(why.get(box) or why.get("") or f"no {name} for box {box}")
                row["edited"] = ",".join(n for n in NAME_FIELDS if n in edited)
                row["problem"] = "; ".join(missing)
                rows.append(row)
        return pd.DataFrame(rows, columns=list(NAMES_COLUMNS))

    def sources_table(self) -> pd.DataFrame:
        """The sources of the scan: path, start, duration, problem and
        their notes."""
        rows = []
        for info in self.sources:
            rows.append({
                "source": info.path,
                "start": pd.Timestamp(info.start) if info.start else pd.NaT,
                "duration": info.duration,
                "skipped": bool(self.profile.edit(info.path) and self.profile.edit(info.path).skip),
                "problem": info.problem,
                **{f"notes.{k}": v for k, v in info.notes.items()},
            })
        return pd.DataFrame(rows)

    def chosen(self, reimport_changed: bool = False, overwrite: bool = False) -> pd.Series:
        """Which rows an import writes."""
        plan, status = self.plan
        return select(plan, status, reimport_changed=reimport_changed, overwrite=overwrite)

    def replaced(self, reimport_changed: bool = False, overwrite: bool = False) -> pd.DataFrame:
        """The files that an import would replace, with what depends on
        them: whether the recording has rejected intervals (made on the
        trace that is replaced) and the derivatives that store a result
        of it (which will be reported stale)."""
        plan, status = self.plan
        chosen = select(plan, status, reimport_changed=reimport_changed, overwrite=overwrite)
        rows = []
        stored = {name: set(self.dataset.preprocessed(name)) for name in self.dataset.derivatives()}
        for i in plan.index[chosen & (status != "new")]:
            row = plan.loc[i]
            rec = row_recording(row)
            if row["kind"] == "stream":
                fn = self.dataset.raw_path(rec, row["channel"])
                rejections = self.dataset.load_rejections(rec) is not None
                derivatives = [name for name, recs in stored.items() if rec in recs]
            else:
                fn = self.dataset.events_path(rec, row["events"])
                rejections = False
                derivatives = []
            rows.append({
                "row": i, "source": row["source"], "store": row["store"],
                "file": fn.relative_to(self.dataset.root).as_posix(), "status": status[i],
                "rejections": rejections, "stored": ", ".join(derivatives),
            })
        return pd.DataFrame(rows, columns=list(REPLACED_COLUMNS))

    # ------------------------------------------------------------------
    # The import

    def import_call(self, reimport_changed: bool = False, overwrite: bool = False) -> tuple:
        """``(fn, args, kwargs)`` of the import, to submit to a
        ``JobPool``; its result goes to ``finish_import``."""
        plan, status = self.plan
        return run_import, (self.dataset, self.profile, plan, status), {
            "name": self.name,
            "reimport_changed": reimport_changed,
            "overwrite": overwrite,
            "sources": {s.path: s for s in self.sources},
            "progress": PROGRESS,
        }

    def finish_import(self, result: ImportResult) -> str | None:
        """Take the result of an import: save its record, and make the
        plan again. Returns the path of the record, or None when the
        import wrote nothing."""
        self._plan = None
        fn = record_import(self.dataset, self.name, result)
        return None if fn is None else str(fn)

    def preview_call(self, row) -> tuple:
        """``(fn, args, kwargs)`` that reads the channels of the recording
        of a stream row (all the stream rows of its source and box), for
        ``read_preview``."""
        plan, _ = self.plan
        row = plan.loc[row]
        if row["kind"] != "stream":
            raise ValueError("Only the channels of a recording can be previewed.")
        rows = self.recording_rows(row.name)
        streams = sorted({
            (r["store"], None if pd.isna(r["store_channel"]) else int(r["store_channel"]))
            for _, r in rows.iterrows()
        }, key=lambda pair: (pair[0], pair[1] or 0))
        return read_preview, (self.source_root(), self.profile.format, row["source"], streams), {}

    def recording_rows(self, row) -> pd.DataFrame:
        """The stream rows of the recording that a row writes."""
        plan, _ = self.plan
        row = plan.loc[row]
        keys = ["source", "subject", "session", "task", "run", "label"]
        same = np.logical_and.reduce([plan[k] == row[k] for k in keys])
        return plan[same & (plan["kind"] == "stream")]
