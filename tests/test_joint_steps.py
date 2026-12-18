"""Detected transitions and the steps at rejected intervals (instrument and kept steps) in the
step-aware joint fit.

Synthetic recordings of 1200 s at 16 Hz: double-exponential bleaching in both channels, a power
step that scales the sensor and the control at a known time, sensor-only activity (AR(1), 5 s)
and white noise. The checks are on dF/F and on the steps the fit reports. An instrument step where
nothing is rejected is an interval marked "instrument" of no length.
"""
import logging

import numpy as np
import pytest

from behapy.config import PreprocessConfig
from behapy.fp import joint_fit_arrays
from behapy.fp import steps

FS = 16.0


def recording(seed=0, duration=1200.0, power=None, sensor=0.79, control=0.80, shift=None,
              activity=0.01, noise=2e-3):
    """``t, Fa, Fb``; ``power`` the times of power steps that scale the sensor by ``sensor`` and the
    control by ``control``; ``shift`` ``(time, factor)`` of a tonic change of the sensor alone."""
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, duration, 1 / FS)
    Fa = 40 * (1 + 0.2 * np.exp(-t / 60) + 0.1 * np.exp(-t / 600))
    Fb = 20 * (1 + 0.1 * np.exp(-t / 80) + 0.05 * np.exp(-t / 700))
    for s in power or ():
        Fa = Fa * np.where(t > s, sensor, 1.0)
        Fb = Fb * np.where(t > s, control, 1.0)
    if shift is not None:
        Fa = Fa * np.where(t > shift[0], shift[1], 1.0)
    a = np.zeros(t.size)
    if activity:
        phi = np.exp(-1 / (5 * FS))
        e = rng.normal(0, activity * np.sqrt(1 - phi ** 2), t.size)
        for i in range(1, t.size):
            a[i] = phi * a[i - 1] + e[i]
    Fa = Fa * np.exp(a + rng.normal(0, noise, t.size))
    Fb = Fb * np.exp(rng.normal(0, noise, t.size))
    return t, Fa, Fb


def fit(t, Fa, Fb, fixed_steps=(), **kw):
    """The joint fit with an instrument step at each time of ``fixed_steps``."""
    marks = [(s, s, "instrument") for s in fixed_steps] + list(kw.pop("interval_steps", ()))
    return joint_fit_arrays(t, Fa, Fb, FS, interval_steps=marks, n_starts=kw.pop("n_starts", 2), **kw)


def rejected(t, Fa, Fb, *intervals):
    """Copies of ``Fa`` and ``Fb`` with NaN in each ``(start, end)``."""
    Fa, Fb = Fa.copy(), Fb.copy()
    for a, b in intervals:
        bad = (t >= a) & (t <= b)
        Fa[bad] = np.nan
        Fb[bad] = np.nan
    return Fa, Fb


def level_change(res, t, at, gap=40.0, span=250.0):
    """The change of the level of dF/F across ``at``: median of ``1 + dF/F`` after over before."""
    g = 1 + np.asarray(res.dff, float)
    before = np.nanmedian(g[(t > at - gap - span) & (t < at - gap)])
    after = np.nanmedian(g[(t > at + gap) & (t < at + gap + span)])
    return after / before - 1


def record_steps(res):
    from behapy.fp.joint import _steps_summary
    return _steps_summary(res)


def test_a_power_step_leaves_no_step_in_dff():
    t, Fa, Fb = recording(power=[605.0])
    res = fit(t, Fa, Fb, fixed_steps=(605.0,))
    assert res.transitions == []
    assert abs(level_change(res, t, 605.0)) < 0.005


@pytest.mark.parametrize("late", [5.0, 10.0, 20.0])
def test_a_step_marked_late_leaves_no_step_in_dff(late):
    # a mark after the true step: the 30 s bin that straddles the true step can be detected as
    # a transition beside the instrument step, and goes into the baselines with it
    for seed in range(3):
        t, Fa, Fb = recording(seed=seed, power=[605.0], sensor=0.77, control=0.80)
        res = fit(t, Fa, Fb, fixed_steps=(605.0 + late,))
        assert abs(level_change(res, t, 605.0 + late / 2)) < 0.006, seed


@pytest.mark.parametrize("sensor, control", [(0.79, 0.80), (1.0, 2.3), (1.3, 1.0)])
def test_detection_beside_a_power_step_goes_into_the_baselines(sensor, control):
    # with almost no activity the bin that straddles the step is detected even when the step
    # is marked at the right time; the power step may move either channel or both
    t, Fa, Fb = recording(power=[585.0], sensor=sensor, control=control, activity=0.0)
    res = fit(t, Fa, Fb, fixed_steps=(585.0,))
    assert res.n_detected >= 1
    assert steps._in_baselines(res.diagnostics).all()
    assert record_steps(res)["transitions"] == []
    assert abs(level_change(res, t, 585.0, gap=60.0)) < 0.003
    (inst,) = record_steps(res)["instrument_steps"]
    assert inst["control_step"] == pytest.approx(control - 1, abs=0.02 * control)
    assert inst["step"] == pytest.approx(sensor - 1, abs=0.01 * sensor)


def test_a_tonic_shift_beside_a_power_step_goes_with_it():
    # +5% of the sensor alone 30 s before a power step: the data cannot tell it from the
    # sensor's part of the power step, and the instrument step wins
    for seed in range(3):
        t, Fa, Fb = recording(seed=seed, power=[600.0], sensor=0.79, control=0.80, shift=(570.0, 1.05))
        res = fit(t, Fa, Fb, fixed_steps=(600.0,))
        (tr,) = res.transitions
        assert tr[0] < 570.0 < tr[1]
        assert record_steps(res)["transitions"] == []
        assert abs(level_change(res, t, 585.0, gap=55.0)) < 0.006
        (inst,) = record_steps(res)["instrument_steps"]
        assert inst["step"] == pytest.approx(1.05 * 0.79 - 1, abs=0.01)
        assert inst["control_step"] == pytest.approx(-0.2, abs=0.01)


@pytest.mark.parametrize("shift_at, power_at", [(740.0, 800.0), (690.0, 600.0)])
def test_a_tonic_shift_a_minute_or_more_from_a_power_step_stays_in_dff(shift_at, power_at):
    # the 120 s window stretches the detected transition towards the power step; it is cut back
    # to its strongest change, which a 10 s bin separates from the power step. With few bins
    # between the two, how the fit splits the jump between them is uncertain by a percent or two.
    for seed in range(3):
        t, Fa, Fb = recording(seed=seed, power=[power_at], sensor=0.79, control=0.80, shift=(shift_at, 1.05))
        res = fit(t, Fa, Fb, fixed_steps=(power_at,))
        assert steps._in_baselines(res.diagnostics).tolist().count(False) == 1
        (tr,) = record_steps(res)["transitions"]
        assert tr["start"] < shift_at < tr["end"]
        assert tr["step"] == pytest.approx(0.05, abs=0.03)
        first, last = min(shift_at, power_at), max(shift_at, power_at)
        assert level_change(res, t, (first + last) / 2, gap=(last - first) / 2 + 30.0, span=200.0) == pytest.approx(
            0.05, abs=0.03)
        assert abs(level_change(res, t, power_at, gap=20.0, span=20.0)) < 0.02


def test_a_tonic_shift_away_from_a_power_step_stays_in_dff():
    t, Fa, Fb = recording(power=[400.0], shift=(800.0, 1.05))
    res = fit(t, Fa, Fb, fixed_steps=(400.0,))
    (tr,) = res.transitions
    assert tr[0] < 800.0 < tr[1]
    assert record_steps(res)["transitions"][0]["step"] == pytest.approx(0.05, abs=0.006)
    assert level_change(res, t, 800.0, gap=60.0, span=180.0) == pytest.approx(0.05, abs=0.006)
    assert abs(level_change(res, t, 400.0)) < 0.005


def test_control_power_steps_of_the_simulator():
    # stepped_control_power: the control LED is stepped twice and the sensor is not
    simulate = pytest.importorskip("behapy.simulate")
    from behapy.simulate import presets

    fs = 1017.2526245117188 / 64
    rng = np.random.default_rng(1002)
    spec = presets.stepped_control_power(simulate.default_profile(), rng, fs=fs)
    sim = simulate.simulate_recording(spec, seed=2)
    raw = sim.raw
    sig = raw.signals[0]
    t = raw.data.index.total_seconds().to_numpy(float)
    Fa, Fb = raw.data[sig].to_numpy(float).copy(), raw.data[raw.references[sig]].to_numpy(float).copy()
    for a, b in simulate.rejected_intervals(sim):
        Fa[(t >= a) & (t <= b)] = np.nan
        Fb[(t >= a) & (t <= b)] = np.nan
    fixed = tuple(float(s) for s in spec.meta["step_times"])
    res = joint_fit_arrays(t, Fa, Fb, fs, interval_steps=[(s, s, "instrument") for s in fixed], n_starts=4)
    truth = 1 + sim.truth["dff"].to_numpy(float)
    for s in fixed:
        before, after = (t > s - 260) & (t < s - 60), (t > s + 60) & (t < s + 260)
        true = np.nanmedian(truth[after]) / np.nanmedian(truth[before]) - 1
        assert level_change(res, t, s, gap=60.0, span=200.0) == pytest.approx(true, abs=0.005), s


def test_two_close_power_steps_go_into_the_baselines_together():
    t, Fa, Fb = recording(power=[600.0], sensor=0.79, control=0.80)
    Fa = Fa * np.where(t > 620.0, 1.2, 1.0)
    Fb = Fb * np.where(t > 620.0, 1.25, 1.0)
    res = fit(t, Fa, Fb, fixed_steps=(600.0, 620.0))
    assert res.diagnostics["transitions_with_fixed"] == [(600.0, 620.0)]
    assert steps._in_baselines(res.diagnostics).tolist() == [True]
    assert record_steps(res)["transitions"] == []
    assert abs(level_change(res, t, 610.0, gap=50.0)) < 0.005
    first, second = record_steps(res)["instrument_steps"]
    assert first["control_step"] == pytest.approx(-0.2, abs=0.01)
    assert second["control_step"] == pytest.approx(0.25, abs=0.01)
    # across both, Pa takes the whole sensor step
    assert (1 + first["step"]) * (1 + second["step"]) == pytest.approx(0.79 * 1.2, rel=0.01)


def test_a_time_given_twice_is_one_step():
    t, Fa, Fb = recording(power=[600.0])
    once = fit(t, Fa, Fb, fixed_steps=(600.0,))
    twice = fit(t, Fa, Fb, fixed_steps=(600.0, 600.0))
    np.testing.assert_allclose(twice.dff, once.dff, rtol=0, atol=1e-9, equal_nan=True)
    np.testing.assert_allclose(twice.Pa, once.Pa, rtol=1e-9)
    hb = twice.diagnostics["hb"]
    assert hb[1] == 0.0 and hb[0] == pytest.approx(once.diagnostics["hb"][0], abs=1e-9)
    assert [s["control_step"] for s in record_steps(twice)["instrument_steps"]] == pytest.approx(
        [record_steps(once)["instrument_steps"][0]["control_step"]] * 2
    )


def test_steps_no_bin_separates_share_one_control_step():
    tb = np.arange(5.0, 100.0, 10.0)
    H = steps.step_matrix(tb, [42.0, 43.0, 60.0, 42.0])
    rows, first = steps.distinct_steps(H)
    assert rows == [0, 2]
    assert first.tolist() == [True, False, True, False]


def test_too_few_changes_raise_a_clear_error():
    t, Fa, Fb = recording(duration=100.0)
    fit(t, Fa, Fb)   # 3 bins, 2 changes: the fit runs
    for fixed in ((50.0,), (25.0, 65.0)):
        with pytest.raises(ValueError, match="at least 2 changes between adjacent 30 s bins"):
            fit(t, Fa, Fb, fixed_steps=fixed)


def test_the_config_has_no_fixed_steps():
    with pytest.raises(ValueError, match=r"'joint.fixed_steps' is no longer a setting.*behapy convert"):
        PreprocessConfig.from_dict({"joint": {"fixed_steps": [300.0]}})
    assert PreprocessConfig().joint.gap_step_kind == "instrument"
    assert PreprocessConfig.from_dict({"joint": {"gap_step_kind": "keep"}}).joint.gap_step_kind == "keep"
    with pytest.raises(ValueError, match=r"'joint.gap_step_kind' must be one of 'instrument', 'keep'"):
        PreprocessConfig.from_dict({"joint": {"gap_step_kind": "tonic"}})


# ---------------------------------------------------------------------------
# steps at rejected intervals

@pytest.mark.parametrize("sensor, control", [(0.79, 0.80), (1.0, 1.2), (1.08, 1.0)])
def test_a_rejected_interval_is_an_instrument_step_by_default(sensor, control):
    # a 20 s rejection across a change of the light: nothing is left in dF/F, whichever channel moved
    t, Fa, Fb = recording(power=[600.0], sensor=sensor, control=control)
    Fa, Fb = rejected(t, Fa, Fb, (590.0, 610.0))
    res = fit(t, Fa, Fb)
    assert res.gap_steps == []
    assert res.instrument_steps == [pytest.approx(600.0, abs=0.1)]
    assert abs(level_change(res, t, 600.0)) < 0.005
    (inst,) = record_steps(res)["instrument_steps"]
    assert (inst["start"], inst["end"]) == (pytest.approx(590.0, abs=0.1), pytest.approx(610.0, abs=0.1))
    assert inst["marked"] is False
    assert inst["relative_step"] == pytest.approx(sensor / control - 1, abs=0.01)


def test_keep_leaves_the_relative_step_in_dff():
    # the sensor alone rises 8% across a rejection: a response that "keep" leaves in dF/F, in the
    # whole project or for the one interval
    t, Fa, Fb = recording(shift=(600.0, 1.08))
    Fa, Fb = rejected(t, Fa, Fb, (590.0, 610.0))
    for res in (fit(t, Fa, Fb, gap_step_kind="keep"), fit(t, Fa, Fb, interval_steps=[(590.0, 610.0, "keep")])):
        assert res.instrument_steps == []
        assert res.gap_steps == [pytest.approx(600.0, abs=0.1)]
        assert level_change(res, t, 600.0) == pytest.approx(0.08, abs=0.006)
        (kept,) = record_steps(res)["gap_steps"]
        assert kept["relative_step"] == pytest.approx(0.08, abs=0.01)
        assert res.large_steps == []
    assert record_steps(fit(t, Fa, Fb, interval_steps=[(590.0, 610.0, "keep")]))["gap_steps"][0]["marked"]
    # an interval marked "instrument" in a project that keeps the steps
    res = fit(t, Fa, Fb, gap_step_kind="keep", interval_steps=[(595.0, 605.0, "instrument")])
    assert res.instrument_steps == [pytest.approx(600.0, abs=0.1)] and res.gap_steps == []
    assert abs(level_change(res, t, 600.0)) < 0.005


def test_a_large_instrument_step_is_flagged(caplog):
    t, Fa, Fb = recording(shift=(600.0, 1.08))
    Fa, Fb = rejected(t, Fa, Fb, (590.0, 610.0))
    with caplog.at_level(logging.WARNING, logger="behapy.fp.joint"):
        res = fit(t, Fa, Fb)
    ((s, v),) = res.large_steps
    assert s == pytest.approx(600.0, abs=0.1) and v == pytest.approx(0.08, abs=0.01)
    assert record_steps(res)["large_steps"] == [s]
    assert "mark that rejected interval 'keep'" in caplog.text
    # the interval between the last sample before it and the first after it
    assert "from 589.9 to 610.1 s" in caplog.text
    # a small one is not
    t, Fa, Fb = recording(shift=(600.0, 1.02))
    Fa, Fb = rejected(t, Fa, Fb, (590.0, 610.0))
    assert fit(t, Fa, Fb).large_steps == []


def test_a_short_rejection_marked_instrument_gets_a_step():
    # 3 s rejected at a power step: shorter than gap_step_s, so only the mark gives it a step
    t, Fa, Fb = recording(power=[600.0], sensor=0.79, control=0.70)
    Fa, Fb = rejected(t, Fa, Fb, (599.0, 602.0))
    plain = fit(t, Fa, Fb)
    assert plain.instrument_steps == [] and plain.gap_steps == []
    assert abs(level_change(plain, t, 600.0)) > 0.1
    marked = fit(t, Fa, Fb, interval_steps=[(599.0, 602.0, "instrument")])
    assert marked.instrument_steps == [pytest.approx(600.5, abs=0.1)]
    assert abs(level_change(marked, t, 600.0)) < 0.005
    # "keep" gives a short rejection no step, and none gets one without gap_step_s
    assert fit(t, Fa, Fb, interval_steps=[(599.0, 602.0, "keep")]).gap_steps == []
    assert fit(t, Fa, Fb, gap_step_s=None, interval_steps=[(599.0, 602.0, "instrument")]).instrument_steps == [
        pytest.approx(600.5, abs=0.1)]


def test_marks_of_merged_rejections():
    # two rejections with 10 s of data between them are one gap: marked "instrument" if one of
    # them is, else "keep" if one is and no unmarked one counts as "instrument"; its step is in the
    # rejection that gave the kind, not in the data between them
    t, Fa, Fb = recording()
    Fa, Fb = rejected(t, Fa, Fb, (580.0, 590.0), (600.0, 610.0))
    both = [(580.0, 590.0, "keep"), (600.0, 610.0, "instrument")]
    res = fit(t, Fa, Fb, gap_step_kind="keep", interval_steps=both)
    assert res.instrument_steps == [pytest.approx(605.0, abs=0.1)] and res.gap_steps == []
    (inst,) = record_steps(res)["instrument_steps"]
    assert (inst["start"], inst["end"]) == (pytest.approx(600.0, abs=0.1), pytest.approx(610.0, abs=0.1))
    res = fit(t, Fa, Fb, gap_step_kind="keep", interval_steps=[(600.0, 610.0, "keep")])
    assert res.gap_steps == [pytest.approx(605.0, abs=0.1)] and res.instrument_steps == []
    # the unmarked 10 s rejection counts as the default kind, "instrument"
    res = fit(t, Fa, Fb, interval_steps=[(600.0, 610.0, "keep")])
    assert res.instrument_steps == [pytest.approx(585.0, abs=0.1)] and res.gap_steps == []
    # not marked: in the longest rejection
    t, Fa, Fb = recording()
    Fa, Fb = rejected(t, Fa, Fb, (570.0, 590.0), (600.0, 610.0))
    assert fit(t, Fa, Fb).instrument_steps == [pytest.approx(580.0, abs=0.1)]
    # a mark of no length in the data between them puts the step there
    res = fit(t, Fa, Fb, interval_steps=[(595.0, 595.0, "instrument")])
    assert res.instrument_steps == [pytest.approx(595.0)]


def test_an_unmarked_part_of_merged_rejections_takes_the_kind_of_the_config():
    # beside a rejection marked "keep", an unmarked one that would have a step of its own (at least
    # gap_step_s) counts as gap_step_kind: an instrument step in it by default, a kept step in the
    # marked one with "keep"; a shorter one leaves the kept step
    t, Fa, Fb = recording()
    keep = [(580.0, 590.0, "keep")]
    Fa1, Fb1 = rejected(t, Fa, Fb, (580.0, 590.0), (600.0, 612.0))
    res = fit(t, Fa1, Fb1, interval_steps=keep)
    assert res.instrument_steps == [pytest.approx(606.0, abs=0.1)] and res.gap_steps == []
    (inst,) = record_steps(res)["instrument_steps"]
    assert (inst["start"], inst["end"]) == (pytest.approx(600.0, abs=0.1), pytest.approx(612.0, abs=0.1))
    assert inst["marked"] is False
    res = fit(t, Fa1, Fb1, gap_step_kind="keep", interval_steps=keep)
    assert res.gap_steps == [pytest.approx(585.0, abs=0.1)] and res.instrument_steps == []
    assert record_steps(res)["gap_steps"][0]["marked"] is True
    Fa2, Fb2 = rejected(t, Fa, Fb, (580.0, 590.0), (600.0, 605.0))
    res = fit(t, Fa2, Fb2, interval_steps=keep)
    assert res.gap_steps == [pytest.approx(585.0, abs=0.1)] and res.instrument_steps == []


def test_the_data_between_merged_rejections_keeps_its_baseline():
    # a power step in the second of two rejections with 15 s of data between them, the first marked
    # "keep" and the second "instrument": the step at the midpoint of the merged gap (592.5 s) gave
    # the data from there to 605 s the baseline after the power step, 13% off
    t, Fa, Fb = recording(power=[607.0], sensor=0.79, control=0.70)
    Fa, Fb = rejected(t, Fa, Fb, (575.0, 590.0), (605.0, 610.0))
    res = fit(t, Fa, Fb, interval_steps=[(575.0, 590.0, "keep"), (605.0, 610.0, "instrument")])
    assert res.instrument_steps == [pytest.approx(607.5, abs=0.1)] and res.gap_steps == []
    g = 1 + np.asarray(res.dff, float)
    before = np.nanmedian(g[(t > 420.0) & (t < 570.0)])
    between = np.nanmedian(g[(t > 594.0) & (t < 604.0)])
    after = np.nanmedian(g[(t > 615.0) & (t < 765.0)])
    assert abs(between / before - 1) < 0.01
    assert abs(after / before - 1) < 0.01


def test_marks_that_cannot_give_a_step(caplog):
    t, Fa, Fb = recording()
    # rejected in the first 15 s: too little data before it
    Fa, Fb = rejected(t, Fa, Fb, (5.0, 15.0))
    with caplog.at_level(logging.WARNING, logger="behapy.fp.steps"):
        res = fit(t, Fa, Fb, interval_steps=[(5.0, 15.0, "instrument"), (2000.0, 2001.0, "instrument")])
    assert res.instrument_steps == []
    assert "marked 'instrument', has less than 20 s of data on one side" in caplog.text
    assert "lies outside the valid samples" in caplog.text


@pytest.mark.parametrize("marks, match", [
    ([(1.0, 2.0)], "is \\(start, end, kind\\)"),
    ([(2.0, 1.0, "keep")], "start <= end"),
    ([(1.0, float("nan"), "keep")], "start <= end"),
    ([(1.0, 2.0, "tonic")], "must be one of 'instrument', 'keep'"),
])
def test_marks_are_checked(marks, match):
    t, Fa, Fb = recording(duration=300.0)
    with pytest.raises(ValueError, match=match):
        fit(t, Fa, Fb, interval_steps=marks)
    with pytest.raises(ValueError, match="gap_step_kind must be one of"):
        fit(t, Fa, Fb, gap_step_kind="tonic")
