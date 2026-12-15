"""Tests of Shrink with groups: the top of the tree, never pooled with each other.

The recordings are those of two brain regions, whose responses differ: each subject has a fibre
in each region, the hemisphere in the label (RDMS, LNAc, ...), so the region is a column decided by
the label (``behapy.columns``). The data are noisy, so that what is pooled shows in the templates.
"""

import numpy as np
import pandas as pd
import pytest

from behapy.columns import Column, add_columns
from behapy.templates import Shrink, build_templates
from behapy.workbench import summaries
from behapy.workbench.recipes import TemplateRecipe, recipe_from_dict, recipe_to_dict, _literal

FS = 10.0
WINDOW = (-1.0, 3.0)
OFFSETS = np.arange(-10, 30)
LEVELS = ["subject", "session", "task", "run", "label"]
LABELS = {"s1": ("RDMS", "LNAc"), "s2": ("LDMS", "RNAc"), "s3": ("RDMS", "RNAc")}
REGION = Column("region", "label", {"RDMS": "DMS", "LDMS": "DMS", "RNAc": "NAc", "LNAc": "NAc"})


def _shape(region, gain):
    t = OFFSETS / FS
    if region == "DMS":
        return gain * np.where(t >= 0, (t / 0.4) * np.exp(1 - t / 0.4), 0.0)
    return gain * np.where(t >= 0, -0.8 * np.sin(np.pi * np.clip(t, 0, 1.5) / 1.5), 0.0)


@pytest.fixture(scope="module")
def recordings():
    """Three subjects, a DMS and an NAc fibre each, two tasks of two sessions; 20 events per
    recording and white noise of SD 1 against responses of about 1."""
    rng = np.random.default_rng(11)
    datas, evs = {}, {}
    n = int(240 * FS)
    for subject, labels in LABELS.items():
        for label in labels:
            region = REGION.values[label]
            for task in ("A", "B"):
                gain = 1.0 + 0.3 * rng.standard_normal() + (0.5 if task == "B" else 0.0)
                for session in ("1", "2"):
                    y = rng.standard_normal(n) + rng.normal()
                    onsets = np.sort(rng.choice(np.arange(20, n - 40, 4), 20, replace=False))
                    shape = _shape(region, gain + 0.1 * rng.standard_normal())
                    for onset in onsets:
                        y[onset + OFFSETS] += shape
                    key = (subject, f"{task}{session}", task, "1", label)
                    time = pd.to_timedelta(np.arange(n) / FS, unit="s")
                    datas[key] = pd.DataFrame({"dff": y}, index=pd.Index(time, name="time"))
                    evs[key] = pd.DataFrame(
                        {"duration": 0.1},
                        index=pd.MultiIndex.from_arrays(
                            [pd.to_timedelta(onsets / FS, unit="s"), ["rew"] * len(onsets)],
                            names=["onset", "event_id"],
                        ),
                    )
    data = pd.concat(datas, names=LEVELS)
    events = pd.concat(evs, names=LEVELS).sort_index()
    return add_columns(data, REGION), add_columns(events, REGION)


def _fit(recordings, pooling, **kwargs):
    data, events = recordings
    return build_templates(data, events, WINDOW, fs=FS, pooling=pooling, **kwargs)


def _part(recordings, level, value):
    data, events = recordings
    return (
        data.xs(value, level=level, drop_level=False),
        events.xs(value, level=level, drop_level=False),
    )


def _close(got, want, atol=1e-10):
    assert list(got.index.names) == list(want.index.names)
    got, want = got.sort_index(), want.sort_index()
    assert got.index.equals(want.index)
    np.testing.assert_allclose(got.to_numpy(), want.to_numpy(), rtol=0, atol=atol)


def test_groups_are_fitted_as_if_alone(recordings):
    # a fit with groups is the fits of each group on its own, the group being the root
    penalties = [20.0, 50.0]
    fit = _fit(recordings, Shrink("subject", penalties, groups="region"))
    assert fit.pooling == Shrink([("subject", "region")], penalties, groups=("region",))
    assert fit.penalties == [[20.0], [50.0]]
    assert [list(t.index.names) for t in fit.group_templates] == [
        ["subject", "region", "event_id", "offset"],
        ["region", "event_id", "offset"],
    ]
    for region in ("DMS", "NAc"):
        alone = _fit(_part(recordings, "region", region), Shrink([("subject", "region")], penalties, groups=()))
        _close(fit.templates.xs(region, level="region", drop_level=False), alone.templates)
        _close(fit.intercepts.xs(region, level="region", drop_level=False), alone.intercepts)
        _close(
            fit.group_templates[0].xs(region, level="region", drop_level=False), alone.group_templates[0]
        )
        _close(fit.group_templates[1].xs(region, level="region"), alone.group_templates[1])


def test_nothing_is_pooled_across_groups(recordings):
    # with the penalties given, the data of one region do not move the templates of the other
    data, events = recordings
    pooling = Shrink("subject", [20.0, 50.0], groups="region")
    fit = _fit(recordings, pooling)
    nac = data.index.get_level_values("region") == "NAc"
    changed = data.copy()
    changed.loc[nac, "dff"] = 3 * changed.loc[nac, "dff"] + 1.0
    again = build_templates(changed, events, WINDOW, fs=FS, pooling=pooling)
    dms = lambda s: s.xs("DMS", level="region")
    np.testing.assert_array_equal(dms(again.templates).to_numpy(), dms(fit.templates).to_numpy())
    assert not np.allclose(
        again.templates.xs("NAc", level="region").to_numpy(),
        fit.templates.xs("NAc", level="region").to_numpy(),
    )
    # without groups, the root pools them
    tied = Shrink([("subject", "region"), ("region",)], [20.0, 50.0, 10.0])
    before = dms(_fit(recordings, tied).templates)
    after = dms(build_templates(changed, events, WINDOW, fs=FS, pooling=tied).templates)
    assert np.abs(after.to_numpy() - before.to_numpy()).max() > 1e-6


def test_groups_with_cv(recordings):
    # the edge above the groups is not searched; the penalties found give the fit again
    progress = []
    pooling = Shrink("subject", "cv", block_s=60.0, folds=4, groups="region")
    fit = _fit(recordings, pooling, progress=lambda done, total, what: progress.append((total, what)))
    assert len(fit.penalties) == 2
    assert fit.cv_error is not None and np.isfinite(fit.cv_error)
    # 2 edges of one type over the 13 values of the grid, 2 rounds, and the start: not the 3
    # edges of the tree up to its root
    assert {total for total, what in progress if what == "penalty search"} == {1 + 2 * 2 * 13}
    again = _fit(recordings, Shrink("subject", fit.penalties, groups="region"))
    _close(again.templates, fit.templates, atol=1e-12)
    assert fit.pooling.penalty == "cv"


def test_unique_per_subject_and_task(recordings):
    # the sessions of a subject, fibre and task shrunk towards their template; nothing above
    pooling = Shrink((), 30.0, groups=("subject", "label", "task"))
    fit = _fit(recordings, pooling)
    assert fit.pooling.levels == [] and fit.pooling.groups == ("subject", "label", "task")
    assert len(fit.group_templates) == 1
    assert list(fit.group_templates[0].index.names) == ["subject", "label", "task", "event_id", "offset"]
    # one subject, fibre and task on its own: its sessions shrunk towards their root
    one = _part(_part(_part(recordings, "subject", "s2"), "task", "B"), "label", "RNAc")
    alone = _fit(one, Shrink((), 30.0))
    _close(
        fit.group_templates[0].xs(("s2", "RNAc", "B"), level=["subject", "label", "task"]),
        alone.group_templates[0],
    )
    _close(fit.templates.xs(("s2", "RNAc", "B"), level=["subject", "label", "task"], drop_level=False),
           alone.templates)
    # the default pooling level, the recording site, is the groups here: left out
    default = _fit(recordings, Shrink(penalty=30.0, groups=("subject", "label", "task")))
    assert default.pooling.levels == []
    _close(default.templates, fit.templates, atol=0)


def test_pooling_levels_within_groups(recordings):
    # "subject" under the groups "region" is the subject within the region
    a = _fit(recordings, Shrink("subject", [20.0, 50.0], groups="region"))
    b = _fit(recordings, Shrink([("subject", "region")], [20.0, 50.0], groups=("region",)))
    _close(a.templates, b.templates, atol=0)
    assert a.pooling == b.pooling
    # the default, the recording site, within the groups
    c = _fit(recordings, Shrink(penalty=[20.0, 50.0], groups="region"))
    assert c.pooling.levels == [("subject", "label", "region")]


@pytest.mark.parametrize(
    "pooling, message",
    [
        (Shrink("region", 1.0, groups="region"), "is the groups themselves"),
        (Shrink(("subject", "label"), 1.0, groups=("label", "subject")), "is the groups themselves"),
        (Shrink([("subject",), ("subject", "region")], 1.0, groups="region"), "are the same level"),
        (Shrink("subject", 1.0, groups="area"), "are not recording index levels"),
        (Shrink("subject", 1.0, groups=[("region",)]), "groups must be"),
        (Shrink("subject", 1.0, groups=3), "groups must be"),
        (Shrink("subject", [1.0, 2.0, 3.0], groups="region"), "which has 2"),
        (Shrink([("label",), ("subject",)], 1.0, groups="task"), "not nested"),
    ],
)
def test_refused(recordings, pooling, message):
    with pytest.raises(ValueError, match=message):
        _fit(recordings, pooling)


def test_nothing_fitted_with_groups(recordings):
    data, events = recordings
    fit = build_templates(data.iloc[:0], events, WINDOW, fs=FS, pooling=Shrink("subject", 1.0, groups="region"))
    assert len(fit.group_templates) == 2
    assert fit.pooling.groups == ("region",)


def test_recipes_keep_groups():
    pooling = Shrink("subject", "cv", 60.0, 4, groups=("region",))
    recipe = TemplateRecipe("sig", (-1.0, 2.0), pooling=pooling)
    back = recipe_from_dict(recipe_to_dict(recipe))
    assert back == recipe and back.pooling.groups == ("region",)
    namespace = {"Shrink": Shrink}
    assert eval(_literal(pooling), namespace) == pooling
    # a recipe saved before groups loads with none
    stored = recipe_to_dict(TemplateRecipe("sig", (-1.0, 2.0), pooling=Shrink()))
    del stored["args"]["pooling"]["args"]["groups"]
    assert recipe_from_dict(stored).pooling == Shrink()


def test_panels_show_the_groups(recordings):
    fit = _fit(recordings, Shrink("subject", [20.0, 50.0], groups="region"))
    tables = {
        "templates": fit.templates.to_frame(),
        "intercepts": fit.intercepts.to_frame(),
        **{f"group_templates_{k}": t.to_frame() for k, t in enumerate(fit.group_templates)},
    }
    panels = summaries.template_panels(tables, "rew")
    assert [p.title for p in panels] == ["region", "subject × region", "recording"]
    assert [list(p.curves.index) for p in panels[:1]] == [["DMS", "NAc"]]
    # each subject in a region belongs to its region
    regions = [panels[0].curves.index[i] for i in panels[1].parents]
    assert regions == [key[1] for key in panels[1].curves.index]
    # on top, the mean of the regions and its error across them
    top = summaries.template_top(tables).loc["rew"]
    assert (top["n"] == 2).all()
    np.testing.assert_allclose(top["mean"].to_numpy(), panels[0].curves.mean().to_numpy(), rtol=1e-12)
