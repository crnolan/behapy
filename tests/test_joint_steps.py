"""Detected transitions and fixed steps (instrument and gap steps) in the step-aware joint fit.

Synthetic recordings of 1200 s at 16 Hz: double-exponential bleaching in both channels, a power
step that scales the sensor and the control at a known time, sensor-only activity (AR(1), 5 s)
and white noise. The checks are on dF/F and on the steps the fit reports.
"""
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
    return joint_fit_arrays(t, Fa, Fb, FS, fixed_steps=fixed_steps, n_starts=kw.pop("n_starts", 2), **kw)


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
    res = joint_fit_arrays(t, Fa, Fb, fs, fixed_steps=fixed, n_starts=4)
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


def test_the_config_refuses_a_time_given_twice():
    with pytest.raises(ValueError, match=r"'joint.fixed_steps' holds 300 more than once"):
        PreprocessConfig.from_dict({"joint": {"fixed_steps": [300.0, 100.0, 300]}})
    assert PreprocessConfig.from_dict({"joint": {"fixed_steps": []}}).joint.fixed_steps == ()
