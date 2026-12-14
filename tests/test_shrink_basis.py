"""Tests of build_templates with Shrink and a basis.

Each basis is replaced by the Q of its QR inside the fit, so that the penalty weighs the
difference of the templates over their samples: the identity gives the fit without a basis,
and any basis of the same span gives the same templates.
"""
import numpy as np
import pandas as pd
import pytest

from behapy.templates import Shrink, break_basis, bspline_basis, build_templates

FS = 10.0
# a long event of 10 s with its window, and a short one
WINDOWS = {"cue": (-2.0, 18.0), "reward": (0.0, 2.0)}
DURATION = 100.0  # samples
OFFSETS = {name: np.arange(*np.round(np.array(w) * FS).astype(int)) for name, w in WINDOWS.items()}
LEVELS = ["subject", "session"]
PENALTIES = (10.0, 100.0)


def _truth(gain, plateau):
    cue = OFFSETS["cue"]
    u = np.clip(cue, 0, None) / 3
    rise = 1 - np.exp(-np.clip(cue, 0, None) / 10)
    fall = np.where(cue >= DURATION, np.exp(-np.clip(cue - DURATION, 0, None) / 10), 1.0)
    return {
        "cue": gain * np.where(cue >= 0, 2 * u * np.exp(1 - u) + plateau * rise * fall, 0.0),
        "reward": gain * np.sin(np.pi * OFFSETS["reward"] / 20),
    }


@pytest.fixture(scope="module")
def recordings():
    """Three subjects with three sessions each: about 30 cues and 60 rewards per session,
    responses that differ between subjects and sessions, and white noise."""
    rng = np.random.default_rng(3)
    datas, evs = {}, {}
    n = int(900 * FS)
    for s, subject in enumerate(("s1", "s2", "s3")):
        for session in ("1", "2", "3"):
            truth = _truth(gain=1.0 + 0.3 * s + 0.1 * rng.standard_normal(), plateau=0.5 + 0.2 * rng.standard_normal())
            y = 0.5 * rng.standard_normal(n) + rng.normal()
            onsets, ids = [], []
            for start in np.arange(5.0, 880.0, 30.0) + rng.uniform(0, 5):
                onsets.append(round(start * FS) / FS)
                ids.append("cue")
                for t in np.sort(rng.choice(np.arange(round((start + 1) * FS), round((start + 12) * FS)), 2, replace=False)):
                    onsets.append(t / FS)
                    ids.append("reward")
            for on, eid in zip(onsets, ids):
                idx = int(round(on * FS)) + OFFSETS[eid]
                keep = (idx >= 0) & (idx < n)
                y[idx[keep]] += truth[eid][keep]
            t = pd.to_timedelta(np.arange(n) / FS, unit="s")
            datas[(subject, session)] = pd.DataFrame({"dff": y}, index=pd.Index(t, name="time"))
            evs[(subject, session)] = pd.DataFrame(
                {"duration": 0.1},
                index=pd.MultiIndex.from_arrays([pd.to_timedelta(onsets, unit="s"), ids], names=["onset", "event_id"]),
            )
    data = pd.concat(datas, names=LEVELS)
    events = pd.concat(evs, names=LEVELS).sort_index()
    return data, events


def _shrink(recordings, basis, penalty=PENALTIES, **kwargs):
    data, events = recordings
    pooling = Shrink(levels=[("subject",)], penalty=penalty, block_s=150.0, folds=3)
    return build_templates(data, events, WINDOWS, fs=FS, pooling=pooling, basis=basis, **kwargs)


def _close(got, want, rtol):
    """Every template of two fits, and the intercepts, to ``rtol`` of the largest value."""
    pairs = [(got.templates, want.templates), (got.intercepts, want.intercepts)]
    pairs += list(zip(got.group_templates, want.group_templates))
    for g, w in pairs:
        assert g.index.equals(w.index)
        scale = np.abs(w.to_numpy()).max()
        np.testing.assert_allclose(g.to_numpy(), w.to_numpy(), rtol=rtol, atol=rtol * scale)


B = break_basis(OFFSETS["cue"], 12, (0.0, DURATION))
REWARD = bspline_basis(OFFSETS["reward"], 8)
_rng = np.random.default_rng(7)
MIXED = np.eye(12) + 0.3 * _rng.standard_normal((12, 12))
# a diagonal R whose entries span three decades
SCALED = np.diag(_rng.permutation(np.logspace(-1.5, 1.5, 12)))
MIXED_REWARD = np.eye(8) + 0.3 * _rng.standard_normal((8, 8))


def test_the_identity_is_the_fit_without_a_basis(recordings):
    want = _shrink(recordings, None)
    got = _shrink(recordings, {name: np.eye(o.size) for name, o in OFFSETS.items()})
    _close(got, want, 1e-8)


@pytest.mark.parametrize("R", [MIXED, SCALED], ids=["mixed", "scaled"])
def test_any_basis_of_the_span_gives_the_same_templates(recordings, R):
    want = _shrink(recordings, {"cue": B})
    _close(_shrink(recordings, {"cue": B @ R}), want, 1e-6)
    want = _shrink(recordings, {"cue": B, "reward": REWARD})
    _close(_shrink(recordings, {"cue": B @ R, "reward": REWARD @ MIXED_REWARD}), want, 1e-6)
    # the fit differs from that without a basis
    free = _shrink(recordings, None)
    assert np.abs(want.templates.to_numpy() - free.templates.to_numpy()).max() > 1e-3


def test_the_ends(recordings):
    data, events = recordings
    basis = {"cue": B, "reward": None}
    own = build_templates(data, events, WINDOWS, fs=FS, pooling="recording", basis=basis)
    _close_series(_shrink(recordings, basis, penalty=0.0).templates, own.templates)
    pooled = build_templates(data, events, WINDOWS, fs=FS, pooling="all", basis=basis)
    tied = _shrink(recordings, basis, penalty=np.inf)
    _close_series(tied.group_templates[-1], pooled.templates)
    # every recording has the template of all recordings
    for key in own.intercepts.index:
        _close_series(tied.templates.loc[key], pooled.templates)


def _close_series(got, want, rtol=1e-6):
    assert got.index.equals(want.index)
    np.testing.assert_allclose(got.to_numpy(), want.to_numpy(), rtol=rtol, atol=rtol * np.abs(want.to_numpy()).max())


def test_cross_validation_chooses_the_same_penalties(recordings):
    want = _shrink(recordings, {"cue": B}, penalty="cv")
    got = _shrink(recordings, {"cue": B @ MIXED}, penalty="cv")
    assert got.penalties == want.penalties
    assert got.cv_error == pytest.approx(want.cv_error, rel=1e-6)
    _close(got, want, 1e-6)


def test_a_basis_without_full_column_rank(recordings):
    repeated = np.c_[B, B[:, :1]]
    with pytest.raises(ValueError, match="'cue'.*full column rank"):
        _shrink(recordings, {"cue": repeated})
    with pytest.raises(ValueError, match="'cue'.*full column rank"):
        _shrink(recordings, {"cue": np.eye(OFFSETS["cue"].size, 300)})
    with pytest.raises(ValueError, match="'reward'.*not finite"):
        _shrink(recordings, {"cue": B, "reward": np.full((20, 4), np.nan)})
    # the shape is checked as without Shrink
    with pytest.raises(ValueError, match="for 20 offsets"):
        _shrink(recordings, {"cue": B, "reward": B})
    with pytest.raises(NotImplementedError):
        _shrink(recordings, {"cue": B}, intercept=False)


def test_a_value_at_every_offset(recordings):
    fit = _shrink(recordings, {"cue": B, "reward": REWARD})
    for series in (fit.templates, *fit.group_templates):
        frame = series.index.to_frame(index=False)
        names = [name for name in frame.columns if name != "offset"]
        groups = frame.groupby(names)["offset"]
        assert set(frame["event_id"]) == set(OFFSETS)
        for key, offsets in groups:
            name = key[names.index("event_id")]
            np.testing.assert_allclose(np.sort(offsets.to_numpy()), OFFSETS[name] / FS)
        assert np.isfinite(series.to_numpy()).all()
    # the templates are in the span of their basis
    for key in fit.intercepts.index:
        cue = fit.templates.loc[key + ("cue",)].to_numpy()
        np.testing.assert_allclose(B @ np.linalg.lstsq(B, cue, rcond=None)[0], cue, atol=1e-10)


def test_one_basis_for_every_type_with_one_window(recordings):
    data, events = recordings
    window = (-2.0, 18.0)
    offsets = np.arange(-20, 180)
    pooling = Shrink(levels=[("subject",)], penalty=PENALTIES, block_s=150.0)
    basis = bspline_basis(offsets, 16)
    one = build_templates(data, events, window, fs=FS, pooling=pooling, basis=basis)
    both = build_templates(data, events, window, fs=FS, pooling=pooling, basis={"cue": basis, "reward": basis})
    _close(one, both, 1e-10)
    assert one.templates.groupby("event_id").size().to_dict() == {"cue": 9 * 200, "reward": 9 * 200}
