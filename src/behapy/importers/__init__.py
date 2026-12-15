"""Importing instrument data into ``rawdata/`` of a project.

An import has three parts:

1. A **profile** (``Profile``, kept as ``etc/import/<name>.json``): the
   format, the folder of the sources, what each store of a source becomes
   and the templates of the names of the recordings (``names``).
2. A **plan** (``make_plan``, ``check_plan``, ``plan_status``): one row
   per channel of a recording and per events file of a run, made from the
   profile and a scan of the sources (headers only), checked, with what
   the project holds of each row.
3. The **import** (``run_import``): the rows chosen are read and written
   through ``Dataset``, each file with a record of its source.

A format is an ``Importer`` in ``IMPORTERS``: ``"tdt"`` (Synapse blocks)
and ``"medpc"`` (the events of MedPC files).

Example::

    from behapy.dataset import Dataset
    from behapy.importers import Profile, import_project

    dataset = Dataset("my-project")
    profile = Profile.from_dict(dataset.load_import_profile("fp"))
    result = import_project(dataset, profile, name="fp")
    print(result)
"""

from __future__ import annotations

from .base import (
    IMPORTERS,
    Importer,
    SourceData,
    SourceInfo,
    StoreInfo,
    StreamData,
    importer,
    matches,
    register,
)
from .profile import (
    NAME_FIELDS,
    ROW_FIELDS,
    STREAM_TYPES,
    Edit,
    EventStore,
    Profile,
    StreamStore,
)
from .names import field_parts, render, source_fields, split_parts, template_problem
from .plan import (
    MAP_COLUMNS,
    PLAN_COLUMNS,
    STATUSES,
    check_plan,
    make_plan,
    map_boxes,
    output_path,
    plan_from_map,
    plan_status,
    plan_to_map,
    profile_from_map,
    row_recording,
    select,
    source_names,
)
from .run import (
    ImportResult,
    plan_project,
    plan_session_map,
    read_experiment,
    read_session_map,
    record_import,
    relative_root,
    run_import,
    scan_sources,
    source_record,
    source_root,
)
from .align import align_events, fit_clock
from . import tdt as _tdt  # noqa: F401  (registers "tdt")
from . import medpc as _medpc  # noqa: F401  (registers "medpc")

__all__ = [
    "IMPORTERS",
    "Importer",
    "SourceData",
    "SourceInfo",
    "StoreInfo",
    "StreamData",
    "importer",
    "matches",
    "register",
    "NAME_FIELDS",
    "ROW_FIELDS",
    "STREAM_TYPES",
    "Edit",
    "EventStore",
    "Profile",
    "StreamStore",
    "field_parts",
    "render",
    "source_fields",
    "split_parts",
    "template_problem",
    "MAP_COLUMNS",
    "PLAN_COLUMNS",
    "STATUSES",
    "check_plan",
    "make_plan",
    "map_boxes",
    "output_path",
    "plan_from_map",
    "plan_status",
    "plan_to_map",
    "profile_from_map",
    "row_recording",
    "select",
    "source_names",
    "ImportResult",
    "plan_project",
    "plan_session_map",
    "read_experiment",
    "read_session_map",
    "record_import",
    "relative_root",
    "run_import",
    "scan_sources",
    "source_record",
    "source_root",
    "align_events",
    "fit_clock",
    "import_project",
]


def import_project(dataset, profile: Profile, *, name: str | None = None,
                   reimport_changed: bool = False, overwrite: bool = False,
                   record: bool = True, progress=None) -> ImportResult:
    """Scan the sources of a profile, plan, and import: what
    ``behapy import`` does.

    Args:
        dataset: The project.
        profile: The profile.
        name: Its name, for the records (and the import record).
        reimport_changed, overwrite: As ``select``.
        record: Whether the rows written are saved as the import record
            (``Dataset.save_import_record``; needs ``name``).
        progress: Called as ``progress(done, total, source)``.
    """
    root = source_root(dataset, profile)
    sources = scan_sources(root, profile.format, profile.include, progress=progress)
    plan, status = plan_project(dataset, profile, sources)
    result = run_import(
        dataset, profile, plan, status, name=name, reimport_changed=reimport_changed,
        overwrite=overwrite, sources={s.path: s for s in sources}, progress=progress,
    )
    if record and name:
        record_import(dataset, name, result)
    return result
