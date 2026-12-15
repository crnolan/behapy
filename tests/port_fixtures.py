"""Loader for the port fixtures (numpy only).

The generator of the fixtures (not part of this repository) imports this module too, so the
inputs a test rebuilds are the inputs the reference was run on.

``load_joint(directory, name)`` returns the inputs (``t``, ``Fa``, ``Fb`` as float64 with NaN for
rejected samples, ``fs``), the call's arguments (``fixed_steps``, ``reference_window``,
``inverted_sensor``, ``min_step``, ``n_starts``, ``seed``), the starting points (``x0``, ``bounds``, ``x0_numpy``), the expected arrays
and ``meta`` (transitions, steps, reference, control ranges, tolerances).

A derived fixture (``joint_<base>__<transform>.npz``) stores no inputs: they are rebuilt from the
base recording by ``TRANSFORMS[transform]``. Arrays whose name ends in ``_sub`` hold every
``SUB``-th sample of the full-length array (``full[::SUB]``).
"""
import json
from pathlib import Path

import numpy as np

SUB = 64


def time_axis(t0: float, fs: float, n: int) -> np.ndarray:
    return t0 + np.arange(n) / fs


def _step(t, Fa, Fb, at, sensor=0.8, control=0.7):
    return (Fa * np.where(t > at, sensor, 1.0)).astype(np.float32), (Fb * np.where(t > at, control, 1.0)).astype(np.float32)


def _gaps(t, Fa, Fb):
    bad = (t >= 90) & (t <= 110)
    for c in (700, 1300, 1900, 2500, 3100):
        bad |= (t >= c) & (t < c + 3)
    shared = np.where(t > 110, 0.9, 1.0)
    return np.where(bad, np.nan, Fa * shared).astype(np.float32), np.where(bad, np.nan, Fb * shared).astype(np.float32)


def _sensor_step(t, Fa, Fb, at, factor):
    return (Fa * np.where(t > t[0] + at, factor, 1.0)).astype(np.float32), Fb


def _leading_nan(t, Fa, Fb, seconds=300.0):
    lead = t < t[0] + seconds
    return np.where(lead, np.nan, Fa).astype(np.float32), np.where(lead, np.nan, Fb).astype(np.float32)


# name -> function(t, Fa32, Fb32, arg) -> (t, Fa32, Fb32). ``arg`` is the value stored in the fixture
# (a time in seconds, a duration, or [seconds after the first sample, factor]), or None.
TRANSFORMS = {
    "plain": lambda t, Fa, Fb, arg: (t, Fa, Fb),
    "instrument_step": lambda t, Fa, Fb, arg: (t, *_step(t, Fa, Fb, arg)),       # sensor x0.8, control x0.7 after ``arg`` s
    "gaps": lambda t, Fa, Fb, arg: (t, *_gaps(t, Fa, Fb)),                        # 90-110 s rejected, both x0.9 after; five 3 s rejections
    "leading_nan": lambda t, Fa, Fb, arg: (t, *_leading_nan(t, Fa, Fb, arg)),     # first ``arg`` s rejected
    "first_seconds": lambda t, Fa, Fb, arg: tuple(v[t < t[0] + arg] for v in (t, Fa, Fb)),   # first ``arg`` s only
    "sensor_step": lambda t, Fa, Fb, arg: (t, *_sensor_step(t, Fa, Fb, arg[0], arg[1])),    # sensor x arg[1] from arg[0] s after the start
}


def base_inputs(directory, base: str):
    with np.load(Path(directory) / f"joint_{base}.npz") as z:
        Fa, Fb, t0, fs = z["Fa"], z["Fb"], float(z["t0"]), float(z["fs"])
    return time_axis(t0, fs, Fa.size), Fa, Fb, fs


def inputs(directory, base: str, transform: str = "plain", arg=None):
    """(t, Fa, Fb, fs) as float64 for a base recording and a transform."""
    t, Fa, Fb, fs = base_inputs(directory, base)
    t, Fa, Fb = TRANSFORMS[transform](t, Fa, Fb, arg)
    return t, Fa.astype(np.float64), Fb.astype(np.float64), fs


def load_joint(directory, name: str) -> dict:
    with np.load(Path(directory) / f"joint_{name}.npz") as z:
        out = {k: z[k] for k in z.files if k not in ("meta", "Fa", "Fb", "t0", "fs")}
        meta = json.loads(str(z["meta"]))
    t, Fa, Fb, fs = inputs(directory, meta["base"], meta["transform"], meta["transform_arg"])
    out.update(t=t, Fa=Fa, Fb=Fb, fs=fs, meta=meta, **meta["arguments"])
    return out


def joint_names(directory) -> list:
    return sorted(p.stem[len("joint_"):] for p in Path(directory).glob("joint_*.npz"))


def load_templates(directory) -> dict:
    """Arrays and ``meta`` of templates_poster.npz, plus ``recordings``: a list of
    (key, t, y, onsets, event_ids) per recording, y as float64."""
    with np.load(Path(directory) / "templates_poster.npz") as z:
        out = {k: z[k] for k in z.files if k != "meta"}
        meta = json.loads(str(z["meta"]))
    t0, fs = float(out["t0"]), float(out["fs"])
    recs, start = [], 0
    for r, n in enumerate(out["lengths"]):
        y = out["data"][start:start + n].astype(np.float64)
        sel = out["event_recording"] == r
        recs.append((tuple(meta["keys"][r]), time_axis(t0, fs, int(n)), y, out["onsets"][sel], out["event_id"][sel]))
        start += int(n)
    out.update(meta=meta, recordings=recs, fs=fs)
    return out
