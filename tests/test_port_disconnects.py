"""Port test of ``fp.find_disconnects`` as the loss-of-light rule (candidate A).

The fixtures hold synthetic recordings as the dashboard sees them and the intervals that the
reference implementation of the rule (``candidate_a``, not part of this repository) finds in them.
Recorded cases (``recorded_*.npz``) are not committed; any that are in the folder are run as well.
Each case is run with a TimedeltaIndex and with an index of seconds, with the default padding and
with ``pad=0``.

Environment:
    DD_FIXTURES  folder of the fixtures (default: tests/fixtures/disconnects)
    DD_API       "behapy" (default) or "reference" (the reference implementation; its folder must be on sys.path)
"""
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

FIXTURES = Path(os.environ.get("DD_FIXTURES", Path(__file__).parent / "fixtures" / "disconnects"))
API = os.environ.get("DD_API", "behapy")
TOL_S = 1e-6          # interval ends are sample times; the index round trip through ns costs < 1e-9 s
CASES = sorted(Path(p).stem for p in glob.glob(str(FIXTURES / "*.npz")))


def load(case, index):
    z = np.load(FIXTURES / f"{case}.npz")
    x = z["data"].astype(np.float64)
    fs, t0 = float(z["fs"]), float(z["t0"])
    t = t0 + np.arange(len(x)) / fs
    time = pd.to_timedelta(t, unit="s") if index == "timedelta" else pd.Index(t)
    time.name = "time"
    frame = pd.DataFrame(x, index=time, columns=[str(c) for c in z["channels"]])
    frame.attrs["fs"] = fs
    return frame, z


def seconds(index):
    if isinstance(index, pd.TimedeltaIndex):
        return index.asi8 / 1e9
    return index.to_numpy(float)


def find(frame, pad=None):
    """Sorted (begin, end) pairs in seconds."""
    if API == "reference":
        import candidates as C
        kw = {} if pad is None else {"pad": pad}
        fs = frame.attrs["fs"]
        ivs = C.candidate_a(frame.to_numpy(float), fs, seconds(frame.index), **kw)
        # the rule of the port for a run of one sample without padding (IntervalTree holds no null interval)
        return sorted((s_, e_ if e_ > s_ else s_ + 0.5 / fs) for s_, e_ in ivs)
    from behapy import fp
    from intervaltree import IntervalTree
    tree = fp.find_disconnects(frame, fs=frame.attrs["fs"]) if pad is None else fp.find_disconnects(frame, pad=pad, fs=frame.attrs["fs"])
    assert isinstance(tree, IntervalTree)
    return sorted((iv.begin, iv.end) for iv in tree)


def assert_same(got, want, case):
    want = [tuple(r) for r in np.asarray(want).reshape(-1, 2)]
    assert len(got) == len(want), f"{case}: {len(got)} intervals, expected {len(want)}: {got[:5]} vs {want[:5]}"
    if want:
        d = np.max(np.abs(np.asarray(got, float) - np.asarray(want, float)))
        assert d <= TOL_S, f"{case}: interval ends differ by up to {d:.3g} s"


def test_fixtures_present():
    listed = set(pd.read_csv(FIXTURES / "manifest.csv")["case"])
    synthetic = {case for case in listed if not case.startswith("recorded_")}
    assert len(synthetic) == 21, f"expected 21 synthetic cases in {FIXTURES / 'manifest.csv'}, found {len(synthetic)}"
    missing = sorted(synthetic - set(CASES))
    assert not missing, f"synthetic fixtures missing in {FIXTURES}: {missing}"


@pytest.mark.parametrize("index", ["timedelta", "seconds"])
@pytest.mark.parametrize("case", CASES)
def test_intervals_default_padding(case, index):
    frame, z = load(case, index)
    assert_same(find(frame), z["intervals"], case)


@pytest.mark.parametrize("case", CASES)
def test_intervals_without_padding(case):
    frame, z = load(case, "timedelta")
    assert_same(find(frame, pad=0.0), z["intervals_pad0"], case)


@pytest.mark.parametrize("case", CASES)
def test_every_dark_sample_is_rejected(case):
    """What the dashboard saves, preprocess rejects: every dark sample is inside an interval."""
    frame, z = load(case, "timedelta")
    t = seconds(frame.index)
    covered = np.zeros(len(t), bool)
    for a, b in find(frame):
        covered |= (t >= a - TOL_S) & (t <= b + TOL_S)
    assert covered[z["dark"]].all()


@pytest.mark.skipif(API != "behapy", reason="behapy only")
def test_reject_removes_the_dark_samples():
    from behapy import fp
    frame, z = load("fibre_dark_zero", "timedelta")
    rejected = fp.reject(frame, fp.find_disconnects(frame, fs=frame.attrs["fs"]), trim=False)
    t = seconds(frame.index)
    (a, b), = np.asarray(z["intervals"]).reshape(-1, 2)
    inside = (t >= a - TOL_S) & (t <= b + TOL_S)
    # the rejected rows are exactly the samples of the interval, which hold all the dark samples
    assert np.array_equal(rejected.isna().all(axis=1).to_numpy(), inside)
    assert inside[z["dark"]].all()
