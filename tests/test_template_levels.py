"""The levels of a template fit, as the templates tab of the desktop app draws them.

A fit with a template per subject, label and task (the groups of a ``Shrink``), shrunk across the
sessions of each: ``summaries.level_facets``, ``level_means`` and ``level_order`` lay out and
average the templates of a level, and the Level view of ``TemplateView`` draws them as small
multiples, as curves by colour beside their means, or as a heat map.
"""

import os

import numpy as np
import pandas as pd
import pytest

from behapy.dataset import RecordingId
from behapy.workbench import summaries

OFFSETS = [0, 1, 2]
SUBJECTS = {"s1": "RNAc", "s2": "LNAc", "s3": "RNAc"}
TASKS = ("A", "B")
SESSIONS = ("1", "2")
GROUPS = ("subject", "label", "task")


def _value(subject, task):
    # each subject and task its own size: the means over subjects are known
    return {"s1": 1.0, "s2": 2.0, "s3": 6.0}[subject] + (10.0 if task == "B" else 0.0)


def _tables(subjects=SUBJECTS, sessions=SESSIONS):
    """The tables of a fit with groups subject x label x task, two sessions of each task."""
    groups, recordings, templates = [], [], []
    for subject, label in subjects.items():
        for task in TASKS:
            value = _value(subject, task)
            for event_id in ("x", "y"):
                for offset in OFFSETS:
                    groups.append((subject, label, task, event_id, offset, value + offset))
            for session in sessions:
                recording = (subject, f"{task}{session}", task, "1", label)
                recordings.append(recording)
                for event_id in ("x", "y"):
                    for offset in OFFSETS:
                        templates.append((*recording, event_id, offset, value + offset + 0.1 * int(session)))
    levels = list(RecordingId.LEVELS)

    def frame(rows, names):
        index = pd.MultiIndex.from_tuples([row[:-1] for row in rows], names=[*names, "event_id", "offset"])
        return pd.DataFrame({"template": [row[-1] for row in rows]}, index=index)

    return {
        "templates": frame(templates, levels),
        "intercepts": pd.DataFrame(
            {"intercept": 0.0}, index=pd.MultiIndex.from_tuples(recordings, names=levels)
        ),
        "group_templates_0": frame(groups, GROUPS),
    }


def _panels(**kwargs):
    return summaries.template_panels(_tables(**kwargs), "x")


def test_the_panels_name_their_levels():
    groups, recordings = _panels()
    assert (groups.title, groups.names) == ("subject × label × task", GROUPS)
    assert recordings.title == "recording" and recordings.names == tuple(RecordingId.LEVELS)


def test_the_facets_of_a_level():
    groups = _panels()[0]
    cells = summaries.level_facets(groups, "subject", "task")
    keys = list(groups.curves.index)
    assert list(cells) == [(s, t) for s in SUBJECTS for t in TASKS]
    for (subject, task), positions in cells.items():
        assert [(keys[p][0], keys[p][2]) for p in positions] == [(subject, task)]
    # one level: one column; none: one plot of every template
    assert list(summaries.level_facets(groups, columns="task")) == [(None, "A"), (None, "B")]
    assert summaries.level_facets(groups) == {(None, None): list(range(len(keys)))}
    # the curves of the level below behind: each recording belongs to its cell
    recordings = _panels()[1]
    cells = summaries.level_facets(recordings, "label", "task")
    assert sum(len(p) for p in cells.values()) == len(recordings.curves)
    with pytest.raises(KeyError):
        summaries.level_facets(groups, "region")


def test_the_means_over_a_level():
    groups = _panels()[0]
    means = summaries.level_means(groups, "subject")
    assert means.names == ("label", "task")
    assert list(means.mean.index) == [("LNAc", "A"), ("LNAc", "B"), ("RNAc", "A"), ("RNAc", "B")]
    # RNAc is s1 and s3: (1 + 6) / 2, and 10 more in task B; LNAc is s2 alone
    np.testing.assert_allclose(means.mean.loc[("RNAc", "A")].to_numpy(), [3.5, 4.5, 5.5])
    np.testing.assert_allclose(means.mean.loc[("RNAc", "B")].to_numpy(), [13.5, 14.5, 15.5])
    np.testing.assert_allclose(means.sem.loc[("RNAc", "A")].to_numpy(), np.std([1, 6], ddof=1) / np.sqrt(2))
    assert means.sem.loc[("LNAc", "A")].isna().all()
    assert (means.n.loc[("LNAc", "A")] == 1).all() and (means.n.loc[("RNAc", "A")] == 2).all()
    # over the only level left: one mean, named "all"
    one = summaries.level_means(summaries.TemplatePanel("task", groups.curves.droplevel(["subject", "label"])
                                                         .groupby(level=0).mean(), None, ("task",)), "task")
    assert one.names == () and list(one.mean.index) == ["all"]
    np.testing.assert_allclose(one.mean.loc["all"].to_numpy(), [8.0, 9.0, 10.0])
    with pytest.raises(KeyError):
        summaries.level_means(groups, "region")


def test_the_order_of_a_heat_map():
    groups = _panels()[0]
    keys = list(groups.curves.index)
    order, blocks = summaries.level_order(groups, ["task"])
    assert [keys[i] for i in order] == sorted(keys, key=lambda k: (k[2], k[0], k[1]))
    assert blocks == [(0, 3, "A"), (3, 6, "B")]
    order, blocks = summaries.level_order(groups, [])
    assert [keys[i] for i in order] == sorted(keys) and blocks == []


# ----------------------------------------------------------------------------------------------
# The Level view of the templates tab

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def view(request):
    pytest.importorskip("PySide6")
    pytest.importorskip("pyqtgraph")
    pytest.importorskip("pytestqt")
    qtbot = request.getfixturevalue("qtbot")
    from behapy.desktop.views import TemplateView

    view = TemplateView()
    qtbot.addWidget(view)
    view.resize(1200, 700)
    return view


def _levels(level_view):
    return [level_view.level.itemText(i) for i in range(level_view.level.count())]


def test_the_level_view_opens_on_the_groups(view):
    from behapy.desktop.views import LEVEL_MODES

    view.set_tables(_tables())
    lv = view.level_view
    assert _levels(lv) == ["Top of the fit, every checked type", "subject × label × task: 6", "recording: 12"]
    # each group was fitted alone, so the fit opens on them, as small multiples
    assert lv.level.currentIndex() == 1 and lv.mode.currentText() == LEVEL_MODES[0]
    assert (lv.rows_by.currentData(), lv.columns_by.currentData(), lv.colour_by.currentData()) == (
        "subject", "task", "label"
    )
    # a plot per subject and task, the template of the group in it
    assert len(lv.plots) == 6
    assert sorted(lv.curves) == sorted(lv._name(lv.panel(), key) for key in lv.panel().curves.index)
    # the top is the mean of the groups
    assert view.top_plot.getPlotItem().titleLabel.text == "Mean ± SEM of the 6 groups"
    # two colours, one per label
    pens = {lv.curves[name].opts["pen"].color().name() for name in lv.curves}
    assert len(pens) == 2


def test_the_curves_by_colour_and_their_means(view):
    view.set_tables(_tables())
    lv = view.level_view
    lv.mode.setCurrentIndex(1)
    assert lv.average_over.currentData() == "subject"
    means = {name: curve for name, curve in lv.curves.items() if name.startswith("mean ")}
    assert sorted(means) == ["mean LNAc · A", "mean LNAc · B", "mean RNAc · A", "mean RNAc · B"]
    np.testing.assert_allclose(means["mean RNAc · B"].yData, [13.5, 14.5, 15.5])
    # coloured by label, the tasks told apart by their lines
    styles = {name: curve.opts["pen"].style() for name, curve in means.items()}
    assert styles["mean RNAc · A"] == styles["mean LNAc · A"] != styles["mean RNAc · B"]
    colours = {name: curve.opts["pen"].color().name() for name, curve in means.items()}
    assert colours["mean RNAc · A"] == colours["mean RNAc · B"] != colours["mean LNAc · A"]
    assert len(lv.curves) == 6 + 4
    # averaged over nothing: no means
    lv.average_over.setCurrentIndex(0)
    assert not [name for name in lv.curves if name.startswith("mean ")]


def test_the_heat_map_of_a_level(view):
    from behapy.desktop.views import HEAT_MAP_FROM

    view.set_tables(_tables())
    lv = view.level_view
    lv.mode.setCurrentIndex(2)
    assert lv.sort_by.currentData() == "task"
    assert lv.heat_rows[:3] == [
        "subject s1 · label RNAc · task A", "subject s2 · label LNAc · task A",
        "subject s3 · label RNAc · task A",
    ]
    # a click on a row names it
    image = next(item for item in lv.plots[1].items if hasattr(item, "image"))
    event = type("Click", (), {"pos": lambda self: pg_point(0.0, 4.5)})()
    image.mouseClickEvent(event)
    assert lv.picked.text() == "subject s2 · label LNAc · task B"
    # a level of more templates than HEAT_MAP_FROM opens as a heat map
    view.set_tables(_tables(sessions=[str(k) for k in range(1, 6)]))
    lv.level.setCurrentIndex(2)
    assert len(lv.panel().curves) > HEAT_MAP_FROM
    assert lv.mode.currentIndex() == 2 and len(lv.heat_rows) == len(lv.panel().curves)


def pg_point(x, y):
    from PySide6 import QtCore

    return QtCore.QPointF(x, y)


def test_a_click_on_a_curve_names_it(view):
    view.set_tables(_tables())
    lv = view.level_view
    name = "subject s3 · label RNAc · task B"
    curve = lv.curves[name]
    curve.sigClicked.emit(curve, None)
    assert lv.picked.text() == name


def test_the_level_stays_with_another_type(view):
    view.set_tables(_tables())
    lv = view.level_view
    lv.level.setCurrentIndex(2)
    lv.mode.setCurrentIndex(1)
    view.types.setCurrentRow(1)
    assert view.selected_type() == "y"
    assert lv.level.currentText() == "recording: 12" and lv.mode.currentIndex() == 1
    np.testing.assert_allclose(
        lv.panel().curves.to_numpy(), summaries.template_panels(_tables(), "y")[1].curves.to_numpy()
    )


def test_a_fit_with_a_root_opens_on_the_top(view):
    tables = _tables()
    # the root of a Shrink without groups, above the groups
    root = tables["group_templates_0"].groupby(level=["event_id", "offset"]).mean()
    tables["group_templates_1"] = root
    view.set_tables(tables)
    lv = view.level_view
    assert lv.level.currentIndex() == 0 and lv.panel() is None
    assert lv.stack.currentWidget() is view.top_plot
    assert view.top_plot.getPlotItem().titleLabel.text == "All recordings"
    assert not lv.mode.isVisible()


def test_a_fit_per_recording_opens_on_the_top(view):
    tables = _tables()
    del tables["group_templates_0"]
    view.set_tables(tables)
    lv = view.level_view
    assert _levels(lv) == ["Top of the fit, every checked type", "recording: 12"]
    assert lv.level.currentIndex() == 0
    assert view.top_plot.getPlotItem().titleLabel.text == "Mean ± SEM of the 12 recordings"


def test_the_level_view_is_greyed_out_when_stale(view):
    from behapy.desktop.theme import STALE_OPACITY

    view.set_tables(_tables())
    lv = view.level_view
    view.set_stale("The steps changed")
    assert lv.plots and all(plot.opacity() == STALE_OPACITY for plot in lv.plots)
    # drawn again while stale: still grey
    lv.mode.setCurrentIndex(2)
    assert all(plot.opacity() == STALE_OPACITY for plot in lv.plots)
    view.set_stale(None)
    assert all(plot.opacity() == 1.0 for plot in lv.plots)
