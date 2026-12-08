"""The workbench: what the desktop app does, without a window.

``behapy.workbench`` is the layer between the public API of behapy and
the desktop app. It imports only public names of behapy, and reads and
writes no file of a project itself: every file goes through
``behapy.dataset.Dataset``. Nothing in it draws, so it runs and is
tested without a display.

- ``ProjectSession`` and ``RecordingEditor`` (``behapy.workbench.session``):
  the table of the recordings of a project, and one recording opened for
  the edits of preprocessing, with undo; ``preprocess_recordings`` for a
  batch.
- ``JobPool`` (``behapy.workbench.jobs``): worker processes that run the
  long calls, with progress, logs and cancel.
- ``EventsRecipe``, ``ErtRecipe`` and ``TemplateRecipe``
  (``behapy.workbench.recipes``): the calls of event extraction as data,
  run on a derivative or written as a script.
"""

from .jobs import PROGRESS, Job, JobPool, JobState, LogEntry
from .recipes import (
    ErtRecipe,
    EventsRecipe,
    FindEvents,
    Relabel,
    SelectTypes,
    TemplateRecipe,
)
from .session import (
    BatchResult,
    Marks,
    Mode,
    ProjectSession,
    RecordingEditor,
    preprocess_recordings,
)

__all__ = [
    "PROGRESS",
    "BatchResult",
    "ErtRecipe",
    "EventsRecipe",
    "FindEvents",
    "Job",
    "JobPool",
    "JobState",
    "LogEntry",
    "Marks",
    "Mode",
    "ProjectSession",
    "RecordingEditor",
    "Relabel",
    "SelectTypes",
    "TemplateRecipe",
    "preprocess_recordings",
]
