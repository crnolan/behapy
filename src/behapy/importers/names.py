"""Names from the metadata of a source, written as templates.

Every value a scan finds in a source is a **field**: ``path`` (the path
of the source from the source folder), ``path.1``, ``path.2``, ... (its
folders, the first under the source folder; ``path.-1`` is the last),
the fields the source holds (the Synapse notes ``Subject``,
``Experiment``, ``User``; the header of a MedPC file) and ``start``, the
start of the recording.

A value is split into numbered **parts** at ``_``, ``-``, ``.`` and
spaces: with ``Subject`` ``"046139_40"``, ``Subject.1`` is ``046139``
and ``Subject.2`` is ``40``; ``path.2.1`` is the first part of the
second folder, and ``Subject.-1`` the last part.

A **template** is text with references in braces: ``"{path.2}"``,
``"{Subject.1}"``, ``"Mag"``, ``"{path.1.2}.{path.2.2}"``. ``start``
takes a ``strftime`` format: ``"{start:%Y%m%d}"``.
"""

from __future__ import annotations

import datetime
import re
from pathlib import PurePosixPath

__all__ = ["field_parts", "render", "source_fields", "split_parts", "template_problem"]

# What splits a value into its parts
_SEPARATORS = re.compile(r"[_\-.\s]+")
# A reference: what is in braces, with a format after a colon
_REFERENCE = re.compile(r"\{([^{}:]*)(?::([^{}]*))?\}")
_FOLDER = re.compile(r"path\.(-?\d+)")
# The format of ``start`` without one
START_FORMAT = "%Y%m%d"


def source_fields(info) -> dict:
    """The fields of a scanned source (a ``SourceInfo``), in order: the
    path and its folders, the fields of the source, and ``start``."""
    fields = {"path": info.path}
    for i, part in enumerate(PurePosixPath(info.path).parts, 1):
        fields[f"path.{i}"] = part
    for key, value in info.notes.items():
        if value not in (None, "") and str(key) not in fields:
            fields[str(key)] = value if isinstance(value, datetime.datetime) else str(value)
    if info.start is not None:
        fields["start"] = info.start
    return fields


def split_parts(value: str) -> list:
    """The parts of a value, split at ``_``, ``-``, ``.`` and spaces."""
    return [part for part in _SEPARATORS.split(str(value)) if part]


def _index(items: list, number: str, what: str, noun: str = "part"):
    n = int(number)
    if n == 0 or abs(n) > len(items):
        raise ValueError(f"{what} has {len(items)} {noun}{'s' if len(items) != 1 else ''}, "
                         f"not {number}")
    return items[n - 1] if n > 0 else items[n]


def _resolve(reference: str, fields: dict):
    """The value of a reference: a field, a folder, or a part of one."""
    if reference in fields:
        return fields[reference]
    folder = _FOLDER.fullmatch(reference)
    if folder is not None:
        folders = PurePosixPath(fields.get("path", "")).parts
        return _index(list(folders), folder.group(1), "the path", "folder")
    base, dot, number = reference.rpartition(".")
    if dot and re.fullmatch(r"-?\d+", number):
        value = _resolve(base, fields)
        if isinstance(value, datetime.datetime):
            raise ValueError(f"{base} is a time: give it a format, as {{{base}:%Y%m%d}}")
        return _index(split_parts(value), number, f"{base} ({value})")
    raise ValueError(f"the source has no {reference}")


def render(template: str, fields: dict) -> str:
    """The text of a template for a source.

    Raises:
        ValueError: A reference the source does not have, a part out of
            range, a format on a value that is not a time, or braces
            that do not pair.
    """
    template = str(template)

    def value(match):
        reference, spec = match.group(1).strip(), match.group(2)
        if not reference:
            raise ValueError("{} names nothing")
        found = _resolve(reference, fields)
        if isinstance(found, datetime.datetime):
            return found.strftime(spec or START_FORMAT)
        if spec:
            raise ValueError(f"only a time takes a format, and {reference} is {found!r}")
        return str(found)

    text = _REFERENCE.sub(value, template)
    rest = _REFERENCE.sub("", template)
    if "{" in rest or "}" in rest:
        raise ValueError(f"the braces of {template!r} do not pair")
    return text


def template_problem(template: str, fields: dict) -> str:
    """Why a template gives no name for a source, or ``""``."""
    try:
        return "" if render(template, fields) else "it gives nothing"
    except ValueError as e:
        return str(e)


def field_parts(name: str, value) -> list:
    """``(reference, text)`` of a field and of each of its parts, as a
    window offers them to put in a template. A time gives its date and
    its time of day."""
    if isinstance(value, datetime.datetime):
        return [(f"{name}:%Y%m%d", value.strftime("%Y%m%d")),
                (f"{name}:%Y-%m-%d", value.strftime("%Y-%m-%d")),
                (f"{name}:%H%M", value.strftime("%H%M"))]
    found = [(name, str(value))]
    parts = split_parts(value)
    if len(parts) > 1:
        found += [(f"{name}.{i}", part) for i, part in enumerate(parts, 1)]
    return found
