"""Tests of behapy.templates.break_basis: B-splines with knots dense just after each break.

The knot vectors, column sums and condition numbers of the fixture come from a reference
implementation of the same rule.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from behapy import templates
from behapy.templates import break_basis, bspline_basis, build_templates
from behapy.templates.solvers import _break_knots

FIXTURE = Path(__file__).parent / "fixtures" / "break_basis_knots.json"
CASES = json.loads(FIXTURE.read_text(encoding="utf-8"))["cases"]

# A two-minute event at 15.9 Hz: a window from -64 to 2097 samples, and breaks at the onset
# and at the offset.
LONG = np.arange(-64, 2098)
BREAKS = (0.0, 1907.3486328125)


def _case_id(case):
    return f"{case['n_basis']}-m{case['multiplicity']}-b{len(case['breaks'])}-f{case['first']}-r{case['ratio']}"


@pytest.mark.parametrize("case", CASES, ids=_case_id)
def test_the_knots_and_the_basis_of_the_reference(case):
    args = (case["n_basis"], case["breaks"])
    kwargs = {k: case[k] for k in ("first", "ratio", "degree", "multiplicity")}
    knots = _break_knots(case["lo"], case["hi"], *args, **kwargs)
    np.testing.assert_allclose(knots, case["knots"], rtol=0, atol=1e-9)
    offsets = np.arange(case["lo"], case["hi"] + 1)
    B = break_basis(offsets, *args, **kwargs)
    assert B.shape == (case["hi"] - case["lo"] + 1, case["n_basis"])
    np.testing.assert_allclose(B.sum(axis=0), case["column_sums"], rtol=1e-9)
    np.testing.assert_allclose(B.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    s = np.linalg.svd(B, compute_uv=False)
    np.testing.assert_allclose(s[0] / s[-1], case["condition"], rtol=1e-6)


def test_too_few_functions_for_the_breaks():
    # two breaks of multiplicity 3 need at least 10 cubic functions
    with pytest.raises(ValueError, match="at least 10"):
        break_basis(LONG, 8, BREAKS)
    assert break_basis(LONG, 10, BREAKS).shape == (LONG.size, 10)


def test_a_break_given_twice_counts_once():
    once = break_basis(LONG, 32, BREAKS)
    np.testing.assert_array_equal(break_basis(LONG, 32, (BREAKS[1], 0.0, BREAKS[1], 0.0)), once)
    assert np.linalg.matrix_rank(once) == 32


def test_a_burst_at_the_onset():
    # zero before the onset, u * exp(1 - u) after it, with a peak of 1 at 5 samples
    u = LONG / 5
    burst = np.where(LONG >= 0, u * np.exp(1 - np.clip(u, 0, None)), 0.0)

    def error(B):
        coefficients = np.linalg.lstsq(B, burst, rcond=None)[0]
        return np.abs(B @ coefficients - burst).max()

    assert error(break_basis(LONG, 32, BREAKS)) < 0.01
    assert error(bspline_basis(LONG, 32)) > 0.5


def test_build_templates_takes_it_in_a_basis_dict():
    fs = 10.0
    windows = {"cue": (-2.0, 60.0), "reward": (0.0, 2.0)}
    offsets = {name: np.arange(*np.round(np.array(w) * fs).astype(int)) for name, w in windows.items()}
    duration = 400.0  # samples: a cue of 40 s
    cue = offsets["cue"]
    rise = np.where(cue >= 0, 1 - np.exp(-np.clip(cue, 0, None) / 20), 0.0)
    fall = np.where(cue >= duration, np.exp(-np.clip(cue - duration, 0, None) / 20), 1.0)
    u = np.clip(cue, 0, None) / 3
    truth = {
        "cue": np.where(cue >= 0, 2 * u * np.exp(1 - u), 0.0) + 0.5 * rise * fall,
        "reward": np.sin(np.pi * offsets["reward"] / 20),
    }
    rng = np.random.default_rng(0)
    datas, evs = {}, {}
    for subject in ("s1", "s2"):
        n = int(1800 * fs)
        y = np.zeros(n)
        onsets, ids = [], []
        for start in np.arange(10.0, 1700.0, 90.0):
            onsets.append(start)
            ids.append("cue")
            for t in np.sort(rng.uniform(start + 1, start + 40, 4)):
                onsets.append(round(t * fs) / fs)
                ids.append("reward")
        for on, eid in zip(onsets, ids):
            idx = int(round(on * fs)) + offsets[eid]
            y[idx] += truth[eid]
        t = pd.to_timedelta(np.arange(n) / fs, unit="s")
        datas[(subject, "1")] = pd.DataFrame({"dff": y}, index=pd.Index(t, name="time"))
        evs[(subject, "1")] = pd.DataFrame(
            {"duration": 0.1},
            index=pd.MultiIndex.from_arrays(
                [pd.to_timedelta(onsets, unit="s"), ids], names=["onset", "event_id"]
            ),
        )
    data = pd.concat(datas, names=["subject", "session"])
    events = pd.concat(evs, names=["subject", "session"]).sort_index()
    basis = {
        "cue": break_basis(cue, 24, (0.0, duration)),
        "reward": np.eye(offsets["reward"].size),
    }
    fit = build_templates(data, events, windows, fs=fs, pooling="all", basis=basis)
    for name in windows:
        got = fit.templates.xs(name, level="event_id")
        # a value at every offset of the window of the type
        np.testing.assert_allclose(got.index.get_level_values(-1), offsets[name] / fs)
        assert np.isfinite(got.to_numpy()).all()
    got = fit.templates.xs("cue", level="event_id").to_numpy()
    B = basis["cue"]
    np.testing.assert_allclose(B @ np.linalg.lstsq(B, got, rcond=None)[0], got, atol=1e-10)
    assert np.abs(got - truth["cue"]).max() < 0.05
    got = fit.templates.xs("reward", level="event_id").to_numpy()
    assert np.abs(got - truth["reward"]).max() < 0.01


def test_it_is_exported_beside_the_other_bases():
    assert "break_basis" in templates.__all__
    assert templates.break_basis is templates.solvers.break_basis
