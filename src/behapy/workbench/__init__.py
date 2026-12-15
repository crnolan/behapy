"""The workbench: what the desktop app does, without a window.

``behapy.workbench`` is the layer between the public API of behapy and
the desktop app. It imports only public names of behapy, and reads and
writes no file of a project itself: every file goes through
``behapy.dataset.Dataset``. Nothing in it draws, so it runs and is
tested without a display.

- ``ProjectSession`` and ``RecordingEditor`` (``behapy.workbench.session``):
  the table of the recordings of a project, and one recording opened for
  the edits of preprocessing, with undo; ``preprocess_recordings`` for a
  batch; ``column_keys`` and ``column_table`` for the columns of the
  recordings (``behapy.columns``).
- ``JobPool`` (``behapy.workbench.jobs``): worker processes that run the
  long calls, with progress, logs and cancel.
- ``EventsRecipe``, ``ErtRecipe`` and ``TemplateRecipe``
  (``behapy.workbench.recipes``): the calls of event extraction as data,
  run on a derivative, written as a script, or saved with their tables
  as an analysis of the project; ``recipe_to_dict`` and
  ``recipe_from_dict`` give a recipe as JSON holds it, and back.
- ``behapy.workbench.panels``: what a preview of preprocessing draws,
  panel by panel, for the dashboard and the app.
- ``ImportSession`` (``behapy.workbench.imports``): an import profile
  edited with undo, the scan of its sources, and the plan of the import
  with the status of each row, for the Import tab.
"""

from .imports import ImportSession
from .jobs import PROGRESS, Job, JobPool, JobState, LogEntry
from .recipes import (
    CombineTypes,
    ErtRecipe,
    EventEnds,
    EventsRecipe,
    FindEvents,
    KeepEvents,
    LeaveOutEvents,
    Relabel,
    SelectTypes,
    TemplateRecipe,
    pooling_columns,
    recipe_from_dict,
    recipe_to_dict,
)
from .session import (
    BatchResult,
    Marks,
    Mode,
    ProjectSession,
    RecordingEditor,
    column_keys,
    column_table,
    preprocess_recordings,
)

__all__ = [
    "PROGRESS",
    "BatchResult",
    "CombineTypes",
    "ErtRecipe",
    "EventEnds",
    "EventsRecipe",
    "FindEvents",
    "ImportSession",
    "Job",
    "JobPool",
    "JobState",
    "KeepEvents",
    "LeaveOutEvents",
    "LogEntry",
    "Marks",
    "Mode",
    "ProjectSession",
    "RecordingEditor",
    "Relabel",
    "SelectTypes",
    "TemplateRecipe",
    "column_keys",
    "column_table",
    "pooling_columns",
    "preprocess_recordings",
    "recipe_from_dict",
    "recipe_to_dict",
]
