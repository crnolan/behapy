"""The project session: the preprocessing half of the workbench.

A ``ProjectSession`` is one project folder opened in the workbench: the
table of its recordings with what each has for preprocessing, and the
recording that is open. A ``RecordingEditor`` is one recording opened
for the edits that the dashboard makes: its rejected intervals with the
kind of the step at each (``instrument`` or ``keep``, see
``behapy.fp.steps``), the reference window of its joint fit, its other
settings, and a preview of what ``Dataset.preprocess`` would store.
``preprocess_recordings`` preprocesses a list of recordings, as
``behapy preprocess`` does all of them.

Every file is read and written by ``behapy.dataset.Dataset``, with the
rules of the dashboard (``behapy.visuals``):

- the rejected intervals are saved with ``Dataset.save_rejections`` on
  every change, and kept as the file gives them back;
- a recording without a rejections file gets one with what
  ``fp.find_disconnects`` finds in its trace when it is first opened;
  when that raises, the recording gets no file until intervals are saved
  by hand;
- the settings of a recording are changed with
  ``Dataset.update_overrides``, so that the keys of its file that are not
  changed stay.

Nothing here draws. The editor holds what a window shows, and its
methods are what the gestures on the trace and the buttons call.
"""

from __future__ import annotations

import enum
import logging
from dataclasses import astuple, dataclass, field, replace

import pandas as pd
from intervaltree import IntervalTree

from behapy import fp
from behapy.columns import Column
from behapy.config import PreprocessConfig
from behapy.containers import Preprocessed, Raw
from behapy.dataset import Dataset, PreprocessStatus, RecordingId
from behapy.fp.rejection import add_rejection, mark_rejection, merge_kinds

__all__ = [
    "BatchResult",
    "Marks",
    "Mode",
    "ProjectSession",
    "RecordingEditor",
    "STATUS_COLUMNS",
    "column_keys",
    "column_table",
    "preprocess_recordings",
]

logger = logging.getLogger(__name__)

# The columns of ProjectSession.status, in order
STATUS_COLUMNS = ("rejections", "n_rejected", "settings", "problem", "stored", "methods")


def column_keys(recordings: pd.MultiIndex, by) -> list:
    """The values of some recording levels that the recordings have: the
    keys of the values of a ``Column`` decided by them.

    Args:
        recordings: The recordings, indexed by (at least) the levels of
            ``by``, such as the index of ``ProjectSession.status``.
        by: A level, or a tuple of levels.

    Returns:
        The values, sorted: strings for one level, tuples of strings for
        several, as ``Column.values`` takes them.
    """
    by = (by,) if isinstance(by, str) else tuple(by)
    if not by:
        return []
    frame = recordings.to_frame(index=False)[list(by)].astype(str).drop_duplicates()
    keys = [tuple(row) for row in frame.itertuples(index=False)]
    if len(by) == 1:
        keys = [key[0] for key in keys]
    return sorted(keys)


def column_table(recordings: pd.MultiIndex, columns) -> pd.DataFrame:
    """The value of each column for each recording, as a table.

    Args:
        recordings: The recordings, indexed by their levels.
        columns: The ``Column`` of the project, in order.

    Returns:
        A row per recording on ``recordings``, a column per ``Column``,
        named as it is: its value, or ``""`` where its values have none
        for the recording.
    """
    frame = recordings.to_frame(index=False)
    table = pd.DataFrame(index=recordings)
    for column in columns:
        if not isinstance(column, Column):
            raise TypeError(f"columns must be Column, not {column!r}.")
        if any(level not in frame for level in column.by):
            table[column.name] = ""
            continue
        keys = frame[list(column.by)].astype(str).itertuples(index=False)
        table[column.name] = [
            column.values.get(key[0] if len(column.by) == 1 else tuple(key), "") for key in keys
        ]
    return table


def _dotted(settings: dict) -> list:
    """The keys of a settings dict, a key of a section as ``section.key``."""
    keys = []
    for key, value in settings.items():
        if isinstance(value, dict):
            keys.extend(f"{key}.{inner}" for inner in value)
        else:
            keys.append(key)
    return sorted(keys)


class ProjectSession:
    """One project folder opened in the workbench.

    Args:
        root: The root folder of the project.

    Attributes:
        dataset: The ``Dataset`` of the project. Every file is read and
            written through it.
        editor: The ``RecordingEditor`` of the open recording, or None.
    """

    def __init__(self, root):
        self.dataset = Dataset(root)
        self.editor: RecordingEditor | None = None

    def __repr__(self):
        return f"ProjectSession({str(self.dataset.root)!r})"

    @property
    def recording(self) -> RecordingId | None:
        """The open recording, or None."""
        return None if self.editor is None else self.editor.recording

    def default_derivative(self) -> str | None:
        """The default derivative of the project, or None when it has none.

        None also when the config of the project does not load.
        """
        try:
            return self.dataset.default_derivative
        except ValueError:
            return None

    def status(self, derivative: str | None = None) -> pd.DataFrame:
        """What each raw recording has for preprocessing.

        Args:
            derivative: The derivative whose stored results are shown, or
                None for none.

        Returns:
            One row per raw recording, sorted, indexed by the five names
            of the recording. Columns (``STATUS_COLUMNS``):

            - ``rejections``: whether it has a rejections file;
            - ``n_rejected``: the number of intervals in that file, 0
              without one;
            - ``settings``: the keys of its settings file, a key of a
              section as ``section.key``, sorted; empty without a file;
            - ``problem``: why its config cannot be made (its settings
              file does not load, it still has a settings file of an
              earlier version, or the config of the project does not
              load), or ``""``;
            - ``stored``: whether ``derivative`` holds a result of it;
            - ``methods``: the method of each signal of that result, as
              a dict; empty when it has none.

        Raises:
            ValueError: If the name of the derivative is not one that a
                derivative can have, or the derivative is of the old
                format (``OldFormatError``).
        """
        stored = {}
        if derivative is not None:
            try:
                rows = self.dataset.derivative(derivative).recordings["method"]
            except FileNotFoundError:
                rows = pd.Series(dtype=object)
            for key, method in rows.items():
                stored.setdefault(RecordingId(*key[:-1]), {})[key[-1]] = method
        rows = []
        for rec in self.dataset.recordings():
            intervals = self.dataset.load_rejections(rec)
            settings, problem = [], ""
            try:
                settings = _dotted(self.dataset.load_overrides(rec))
                self.dataset.effective_config(rec)
            except ValueError as e:
                problem = str(e)
            rows.append(
                astuple(rec)
                + (
                    intervals is not None,
                    0 if intervals is None else len(intervals),
                    tuple(settings),
                    problem,
                    rec in stored,
                    stored.get(rec, {}),
                )
            )
        table = pd.DataFrame(rows, columns=[*RecordingId.LEVELS, *STATUS_COLUMNS])
        return table.set_index(list(RecordingId.LEVELS))

    def open(self, rec: RecordingId) -> RecordingEditor:
        """Open a recording for editing; it becomes ``editor``.

        Raises:
            ValueError, FileNotFoundError: As ``RecordingEditor``. The
                recording that was open stays open then.
        """
        self.editor = RecordingEditor(self.dataset, rec)
        return self.editor

    def close(self) -> None:
        """Close the open recording."""
        self.editor = None


class Mode(enum.Enum):
    """What a box selection or a double tap on the trace edits."""

    # a box rejects its stretch; a double tap removes the rejected
    # interval under it
    REJECT = "reject"
    # a box is the reference window of the joint fit
    REFERENCE_WINDOW = "reference window"
    # a box rejects its stretch, marked "instrument"; a double tap marks
    # the rejected interval under it so, or takes the mark off
    INSTRUMENT_STEP = "instrument step"
    # the same, with the mark "keep"
    KEEP_STEP = "keep step"


# The kind of step that each mode marks.
_MODE_KINDS = {Mode.INSTRUMENT_STEP: "instrument", Mode.KEEP_STEP: "keep"}


@dataclass(frozen=True)
class Marks:
    """What the gestures on the trace edit, as the files hold it.

    Attributes:
        rejected: The rejected intervals, ``(start, end)`` in seconds on
            the clock of the recording, sorted and not overlapping.
        marked: The rejected intervals that are marked with the kind of
            their step, ``(start, end, kind)`` with ``kind``
            ``"instrument"`` or ``"keep"``, sorted; the others take the
            kind of the config (``joint.gap_step_kind``).
        reference_window: ``(start, end)`` of the reference window of the
            recording's joint fit, or None for that of the project.
    """

    rejected: tuple = ()
    marked: tuple = ()
    reference_window: tuple | None = None

    def kinds(self) -> dict:
        """``(start, end)`` of each rejected interval to its mark, or None."""
        marked = {(a, b): kind for a, b, kind in self.marked}
        return {iv: marked.get(iv) for iv in self.rejected}


def _by_interval(tree: IntervalTree) -> dict:
    """``(start, end)`` to the mark of each interval of ``tree``, sorted."""
    return {(float(i.begin), float(i.end)): i.data for i in sorted(tree)}


def _merged(intervals) -> dict:
    """Rejected intervals ``(start, end, mark)`` with the overlapping ones
    merged (their marks as ``merge_kinds`` says), as ``_by_interval``."""
    tree = IntervalTree.from_tuples(intervals)
    tree.merge_overlaps(data_reducer=merge_kinds)
    return _by_interval(tree)


def _marks_of(intervals: dict, reference_window=None) -> Marks:
    """Marks from ``(start, end)`` to the mark of each rejected interval."""
    rejected = tuple(sorted(intervals))
    return Marks(
        rejected=rejected,
        marked=tuple((a, b, intervals[a, b]) for a, b in rejected if intervals[a, b] is not None),
        reference_window=reference_window,
    )


class RecordingEditor:
    """One recording opened for the edits of preprocessing.

    Opening it reads the raw recording, its rejections file and its
    settings file. A recording without a rejections file gets one with
    what ``fp.find_disconnects`` finds in ``trace``; when that raises, a
    warning says so, nothing is rejected and no file is written.

    Every edit of the marks (``Marks``: the rejected intervals with
    their marks, and the reference window) is written at once: the
    intervals with ``Dataset.save_rejections``, the window with
    ``Dataset.update_overrides``, which keeps the other keys of the
    settings file; a window set back to that of the project (None) is
    removed from the file. The marks are then read back from the
    files. An edit that changes
    nothing writes nothing. Each edit can be undone and redone; undoing
    writes the marks as they were. Undoing the first edit of a recording
    that had no rejections file leaves a file without intervals.

    Args:
        dataset: The project.
        rec: The recording.

    Attributes:
        dataset: The project.
        recording: The recording.
        raw: The raw recording, as ``Dataset.load_raw`` gives it.
        trace: ``raw`` downsampled by the factor of the recording's
            config (that of the project when the recording's settings
            do not load), as the dashboard draws it. It is made again
            when a change of the settings changes the factor.
        settings_problem: Why the settings file of the recording does
            not load, or ``""``. Edits of the reference window raise
            ValueError while it does not.

    Raises:
        FileNotFoundError, ValueError: If the raw recording does not
            load, or the config of the project does not load.
    """

    def __init__(self, dataset: Dataset, rec: RecordingId):
        self.dataset = dataset
        self.recording = rec
        self.raw: Raw = dataset.load_raw(rec)
        self.settings_problem = ""
        self._settings = self._load_settings()
        self._factor = self._downsample_factor()
        self.trace: Raw = fp.downsample(self.raw, self._factor)
        self._undo: list[Marks] = []
        self._redo: list[Marks] = []
        intervals = dataset.load_rejections(rec)
        if intervals is None:
            found = self._find_disconnects()
            if found is None:
                intervals = IntervalTree()
            else:
                dataset.save_rejections(rec, found)
                intervals = dataset.load_rejections(rec)
        self._intervals = intervals

    def __repr__(self):
        return f"RecordingEditor({self.recording} of {self.dataset!r})"

    # -- reading

    def _load_settings(self) -> dict:
        try:
            settings = self.dataset.load_overrides(self.recording)
        except ValueError as e:
            self.settings_problem = str(e)
            return {}
        self.settings_problem = ""
        return settings

    def _downsample_factor(self) -> int:
        try:
            return self.dataset.effective_config(self.recording).downsample_factor
        except ValueError:
            return self.dataset.load_config().downsample_factor

    def start_interval(self):
        """The start of the recording that ``reject_start_s`` rejects.

        As ``fp.reject`` takes it in ``Dataset.preprocess``, from the
        config the recording gets; when its settings file does not load,
        from the config of the project. An ``Interval`` in seconds, or
        None when nothing is rejected at the start.
        """
        try:
            start_s = self.dataset.effective_config(self.recording).reject_start_s
        except ValueError:
            start_s = self.dataset.load_config().reject_start_s
        return fp.rejection.start_interval(self.raw, start_s)

    def refresh_trace(self) -> bool:
        """Make ``trace`` again if the downsampling factor of the
        recording's config has changed, as after a change of the config
        of the project.

        Returns:
            Whether ``trace`` was made again.
        """
        factor = self._downsample_factor()
        if factor == self._factor:
            return False
        self._factor = factor
        self.trace = fp.downsample(self.raw, factor)
        return True

    @property
    def intervals(self) -> IntervalTree:
        """The rejected intervals, as a new IntervalTree."""
        return IntervalTree(self._intervals)

    @property
    def settings(self) -> dict:
        """What the settings file of the recording holds; ``{}`` without
        a file, or when it does not load (see ``settings_problem``)."""
        return {
            key: dict(value) if isinstance(value, dict) else value
            for key, value in self._settings.items()
        }

    @property
    def marks(self) -> Marks:
        """The rejected intervals with their marks, and the reference window."""
        window = self._settings.get("joint", {}).get("reference_window")
        return _marks_of(
            {(float(i.begin), float(i.end)): i.data for i in self._intervals},
            None if window is None else (float(window[0]), float(window[1])),
        )

    def step_kind(self) -> str:
        """The kind of step that a rejected interval without a mark gets:
        ``joint.gap_step_kind`` of the recording's config, or of the
        project's when the recording's settings do not load."""
        try:
            return self.config().joint.gap_step_kind
        except ValueError:
            return self.dataset.load_config().joint.gap_step_kind

    def config(self) -> PreprocessConfig:
        """The config that ``Dataset.preprocess`` applies to the recording
        (``Dataset.effective_config``).

        Raises:
            ValueError: As ``Dataset.effective_config``.
        """
        return self.dataset.effective_config(self.recording)

    # -- writing

    def _write(self, old: Marks, new: Marks) -> None:
        # the settings first: they are what can be refused, and then
        # nothing is written
        if new.reference_window != old.reference_window:
            if new.reference_window is None:
                self._settings = self.dataset.update_overrides(
                    self.recording, remove=["joint.reference_window"]
                )
            else:
                self._settings = self.dataset.update_overrides(
                    self.recording, {"joint": {"reference_window": list(new.reference_window)}}
                )
            self.settings_problem = ""
        if (new.rejected, new.marked) != (old.rejected, old.marked):
            self.dataset.save_rejections(
                self.recording,
                IntervalTree.from_tuples((a, b, kind) for (a, b), kind in new.kinds().items()),
            )
            # kept as the file gives them back (see visuals.save_intervals)
            self._intervals = self.dataset.load_rejections(self.recording)

    def _change(self, **changes) -> bool:
        old = self.marks
        new = replace(old, **changes)
        if new == old:
            return False
        self._write(old, new)
        self._undo.append(old)
        self._redo.clear()
        return True

    def _change_intervals(self, intervals: dict) -> bool:
        """Make ``intervals``, ``(start, end)`` to the mark, the rejected ones."""
        new = _marks_of(intervals)
        return self._change(rejected=new.rejected, marked=new.marked)

    def _triples(self) -> list:
        return [(a, b, kind) for (a, b), kind in self.marks.kinds().items()]

    def _tree(self) -> IntervalTree:
        return IntervalTree.from_tuples(self._triples())

    # -- the rejected intervals

    def reject(self, start: float, end: float, step: str | None = None) -> bool:
        """Reject the stretch from ``start`` to ``end`` s.

        It merges with the rejected intervals it overlaps. The merged
        interval keeps their marks (``instrument`` over ``keep``), or,
        with ``step``, takes that mark.

        Args:
            start, end: The stretch, in seconds.
            step: ``"instrument"``, ``"keep"`` or None.

        Returns:
            Whether the intervals changed.
        """
        start, end = sorted((float(start), float(end)))
        if start == end:
            return False
        tree = self._tree()
        add_rejection(tree, start, end, step)
        return self._change_intervals(_by_interval(tree))

    def remove_rejection(self, time: float) -> bool:
        """Remove the rejected interval that holds ``time`` s: its
        stretch is kept again.

        Returns:
            Whether an interval was removed.
        """
        tree = IntervalTree(self._intervals)
        tree.remove_overlap(float(time))
        return self._change_intervals({(float(i.begin), float(i.end)): i.data for i in tree})

    def mark(self, time: float, step: str | None) -> bool:
        """Mark the rejected interval that holds ``time`` s with the kind
        of its step: ``"instrument"``, ``"keep"``, or None to take the
        mark off (it then takes the kind of the config).

        Returns:
            Whether the mark changed; False when no interval holds the time.
        """
        tree = self._tree()
        return mark_rejection(tree, time, step) and self._change_intervals(_by_interval(tree))

    def toggle_mark(self, time: float, step: str) -> bool:
        """Mark the rejected interval that holds ``time`` s with ``step``,
        or, if it has that mark, take the mark off.

        Returns:
            Whether the mark changed.
        """
        held = [kind for (a, b), kind in self.marks.kinds().items() if a <= float(time) <= b]
        if not held:
            return False
        return self.mark(time, None if held[0] == step else step)

    def clear_rejections(self) -> bool:
        """Reject nothing: the file is kept, without intervals."""
        return self._change_intervals({})

    def _find_disconnects(self) -> IntervalTree | None:
        try:
            return fp.find_disconnects(self.trace)
        except Exception as e:
            logger.warning(
                f"find_disconnects failed for {self.recording}: {e}. No interval "
                "is found and no rejections file is written; save the rejected "
                "intervals by hand."
            )
            return None

    def find_disconnects(self) -> bool:
        """Replace the rejected intervals with what ``fp.find_disconnects``
        finds in ``trace``. When it raises, a warning says so and the
        intervals stay.

        Returns:
            Whether the intervals changed.
        """
        found = self._find_disconnects()
        if found is None:
            return False
        return self._change_intervals(_merged([(i.begin, i.end, None) for i in found]))

    def add_event_bounds(self) -> bool:
        """Reject the recording before its first event and after its last.

        As the dashboard does: from 1 s before the start of ``trace`` to
        1 s before the first onset, and from 1 s after the last onset to
        1 s after the end. A recording without an events file gets a
        warning, and one without events nothing.

        Returns:
            Whether the intervals changed.
        """
        try:
            events = self.dataset.load_events(self.recording)
        except FileNotFoundError:
            logger.warning(f"{self.recording} has no events file: no event-bound interval is added.")
            return False
        if len(events) == 0:
            return False
        onsets = fp.index_seconds(events.index.get_level_values("onset"))
        times = fp.index_seconds(self.trace.data.index)
        added = [
            (float(begin), float(end), None)
            for begin, end in (
                (times[0] - 1, onsets.min() - 1),
                (onsets.max() + 1, times[-1] + 1),
            )
            if begin < end
        ]
        return self._change_intervals(_merged(self._triples() + added))

    # -- the settings of the joint fit

    def set_reference_window(self, start: float, end: float) -> bool:
        """Make ``start`` to ``end`` s the reference window of the joint fit."""
        start, end = sorted((float(start), float(end)))
        return self._change(reference_window=(start, end))

    def clear_reference_window(self) -> bool:
        """Let the joint fit take the reference window of the project."""
        return self._change(reference_window=None)

    # -- the gestures on the trace

    def box_select(self, start: float, end: float, mode: Mode = Mode.REJECT) -> bool:
        """A box selection from ``start`` to ``end`` s, as ``mode`` says.

        Returns:
            Whether the marks changed.
        """
        mode = Mode(mode)
        if mode is Mode.REJECT:
            return self.reject(start, end)
        if mode is Mode.REFERENCE_WINDOW:
            return self.set_reference_window(start, end)
        return self.reject(start, end, _MODE_KINDS[mode])

    def double_tap(self, time: float, mode: Mode = Mode.REJECT) -> bool:
        """A double tap at ``time`` s: in ``REJECT`` mode it removes the
        rejected interval under it; in ``INSTRUMENT_STEP`` and
        ``KEEP_STEP`` mode it marks that interval with the kind of the
        mode, or takes off a mark of that kind; in ``REFERENCE_WINDOW``
        mode it does nothing.

        Returns:
            Whether the marks changed.
        """
        mode = Mode(mode)
        if mode is Mode.REJECT:
            return self.remove_rejection(time)
        if mode in _MODE_KINDS:
            return self.toggle_mark(time, _MODE_KINDS[mode])
        return False

    # -- undo

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo(self) -> bool:
        """Write the marks as they were before the last edit.

        Returns:
            Whether there was an edit to undo.
        """
        if not self._undo:
            return False
        current = self.marks
        self._write(current, self._undo[-1])
        self._undo.pop()
        self._redo.append(current)
        return True

    def redo(self) -> bool:
        """Write again the marks of the last edit that was undone.

        Returns:
            Whether there was an edit to redo.
        """
        if not self._redo:
            return False
        current = self.marks
        self._write(current, self._redo[-1])
        self._redo.pop()
        self._undo.append(current)
        return True

    # -- the other settings

    def update_settings(self, changes: dict | None = None, *, remove=()) -> dict:
        """Change settings of the recording, as ``Dataset.update_overrides``.

        A change of the reference window can be undone as the gestures
        can. When the downsampling factor changes,
        ``trace`` is made again.

        Returns:
            The settings that the file holds now.

        Raises:
            ValueError: As ``Dataset.update_overrides``; nothing is
                written then.
        """
        before = self.marks
        self._settings = self.dataset.update_overrides(self.recording, changes, remove=remove)
        self.settings_problem = ""
        if self.marks != before:
            self._undo.append(before)
            self._redo.clear()
        self.refresh_trace()
        return self.settings

    # -- the preview

    def preview(self) -> Preprocessed:
        """The recording normalised as ``Dataset.preprocess`` would store it.

        It is ``Dataset.normalise`` with the intervals of the editor, in
        this process; ``JobPool.submit(editor.dataset.normalise,
        editor.recording, intervals=editor.intervals)`` runs the same in
        a worker.

        Raises:
            ValueError: As ``Dataset.normalise``.
        """
        pre = self.dataset.normalise(self.recording, intervals=self.intervals)
        self.refresh_trace()
        return pre


@dataclass
class BatchResult:
    """What ``preprocess_recordings`` did with each recording.

    Attributes:
        derivative: The name of the derivative.
        statuses: The ``PreprocessStatus`` of each recording that was
            processed without an error, by recording.
        errors: The error of each recording that failed, as
            ``"<type>: <message>"``, by recording.
    """

    derivative: str
    statuses: dict = field(default_factory=dict)
    errors: dict = field(default_factory=dict)

    def counts(self) -> dict:
        """The number of recordings ``written``, ``exists`` (already
        stored), ``no_rejections_file`` and ``failed``."""
        counts = {
            status.value: 0
            for status in (
                PreprocessStatus.WRITTEN,
                PreprocessStatus.EXISTS,
                PreprocessStatus.NO_REJECTIONS_FILE,
            )
        }
        for status in self.statuses.values():
            counts[status.value] += 1
        counts["failed"] = len(self.errors)
        return counts

    def __str__(self):
        c = self.counts()
        return (
            f"{c['written']} written, {c['exists']} already stored, "
            f"{c['no_rejections_file']} without a rejections file, "
            f"{c['failed']} failed"
        )


def preprocess_recordings(
    dataset: Dataset,
    recordings=None,
    name: str | None = None,
    overwrite: bool = False,
    *,
    progress=None,
) -> BatchResult:
    """Preprocess recordings into a derivative, as ``behapy preprocess`` does.

    ``Dataset.preprocess`` is called for each recording in turn. An error
    of one recording is logged and kept in the result, and the next
    recording is processed.

    Args:
        dataset: The project.
        recordings: The recordings; None for every raw recording.
        name: The name of the derivative; None for the default
            derivative of the project.
        overwrite: Whether to replace stored results.
        progress: None, or a function called as ``progress(done, total,
            recording)`` after each recording, with its ``RecordingId``.

    Returns:
        The ``BatchResult``.

    Raises:
        ValueError: If the config of the project does not load, no
            derivative is named and the project has no default, or the
            name is not one that a derivative can have; these are checked
            before the first recording. Also when the derivative holds
            data of the old format, at the first recording: nothing is
            written into such a derivative.
        TypeError: If ``progress`` is neither None nor callable.
    """
    if progress is not None and not callable(progress):
        raise TypeError(f"progress must be None or a function, not {progress!r}.")
    dataset.load_config()
    if name is None:
        name = dataset.default_derivative
    # checks the name, once
    dataset.preprocessed(name)
    recordings = dataset.recordings() if recordings is None else list(recordings)
    result = BatchResult(name)
    for done, rec in enumerate(recordings, start=1):
        try:
            status = dataset.preprocess(rec, name, overwrite)
        except Exception as e:
            logger.error(f"Error processing {rec}: {e}")
            result.errors[rec] = f"{type(e).__name__}: {e}"
        else:
            if status is PreprocessStatus.OLD_FORMAT:
                raise ValueError(
                    f"The derivative '{name}' holds data that an earlier version of "
                    "behapy wrote, and nothing was written into it. Give the "
                    "derivative another name."
                )
            result.statuses[rec] = status
        if progress is not None:
            progress(done, len(recordings), rec)
    return result
