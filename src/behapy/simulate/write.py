"""Writing simulated recordings into a project folder that behapy reads.

Kept apart from the model so that the rest of ``behapy.simulate`` does no
file I/O. The raw recording, its events and its rejected intervals go
where ``behapy.dataset.Dataset`` looks for them::

    <root>/rawdata/sub-<subject>/ses-<session>/
        fp/<stem>_channel-<channel>.npy|.json     the channels (float32)
        <run stem>_events.csv                     the events
    <root>/derivatives/preprocess/sub-<subject>/ses-<session>/
        <stem>_rejected-intervals.csv             the rejected intervals
    <root>/derivatives/simulation-truth/sub-<subject>/ses-<session>/
        <stem>_truth.npz                          the ground truth
        <stem>_truth.json                         fs, specification, seed,
                                                  responses
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from intervaltree import IntervalTree

from ..dataset import Dataset, RecordingId
from ..fp.io import index_seconds
from .model import Simulation, spec_to_dict

# The derivative folder of the ground truth. It holds no fp/*.parquet, so
# Dataset.derivatives does not list it.
TRUTH_FOLDER = "simulation-truth"


def _truth_path(root: Path, rec: RecordingId, ext: str) -> Path:
    return Path(root) / "derivatives" / TRUTH_FOLDER / rec.session_folder / f"{rec.stem}_truth.{ext}"


def rejected_intervals(sim: Simulation, pad: float = 1.0) -> list[Tuple[float, float]]:
    """The intervals that a perfect rejection would mark, padded by ``pad`` seconds.

    The time before the light comes on (and after it goes off), and each
    dropout with its edges.
    """
    spec = sim.spec
    end = spec.duration
    out = []
    if spec.light_on > 0:
        out.append((0.0, min(end, spec.light_on + pad)))
    if spec.light_off is not None and spec.light_off < end:
        out.append((max(0.0, spec.light_off - pad), end))
    for d in spec.shared.dropouts:
        out.append((max(0.0, d.onset - d.edge - pad), min(end, d.onset + d.duration + d.edge + pad)))
    return out


def write_recording(
    sim: Simulation,
    root,
    rec: RecordingId,
    events: Optional[pd.DataFrame] = None,
    rejected: Optional[Sequence[Tuple[float, float]]] = (),
    truth: bool = True,
) -> list[Path]:
    """Write one simulated recording into a project folder; returns the files written.

    Args:
        sim: What ``simulate_recording`` returned.
        root: The project folder (created if it does not exist).
        rec: The recording: subject, session, task, run and label.
        events: The events that drove the simulation, or None. Its
            ``onset``, ``duration`` and ``event_id`` are written to the
            events file of the run (shared by the recordings of a run).
        rejected: ``(start, end)`` intervals in seconds for the rejections
            file. The default, no interval, writes a file that rejects
            nothing, so that ``behapy preprocess`` processes the
            recording; ``rejected_intervals(sim)`` gives the light-off
            periods and dropouts; None writes no rejections file.
        truth: Write the ground truth (an error if ``sim`` has none).

    Raises:
        ValueError: If ``truth`` is true and ``sim`` has no ground truth.
    """
    if truth and sim.truth is None:
        raise ValueError("The simulation keeps no ground truth (simulate_recording(..., truth=False)); "
                         "write it with truth=False.")
    dataset = Dataset(root)
    raw = sim.raw
    t0 = float(index_seconds(raw.data.index[:1])[0]) if len(raw.data) else 0.0
    written = []
    for ch in raw.data.columns:
        f_npy, f_json = dataset.raw_path(rec, ch, "npy"), dataset.raw_path(rec, ch, "json")
        f_npy.parent.mkdir(parents=True, exist_ok=True)
        np.save(f_npy, raw.data[ch].to_numpy(dtype=np.float32))
        meta = {"fs": float(raw.fs), "start_time": t0, "type": raw.types[ch]}
        if raw.references.get(ch) is not None:
            meta["reference"] = raw.references[ch]
        f_json.write_text(json.dumps(meta, indent=4), encoding="utf-8", newline="\n")
        written += [f_npy, f_json]
    if events is not None:
        fn = dataset.events_path(rec)
        fn.parent.mkdir(parents=True, exist_ok=True)
        events.loc[:, ["onset", "duration", "event_id"]].to_csv(fn, index=False, lineterminator="\n")
        written.append(fn)
    if rejected is not None:
        dataset.save_rejections(rec, IntervalTree.from_tuples(
            (float(a), float(b)) for a, b in rejected if b > a))
        written.append(dataset.rejections_path(rec))
    if truth:
        fn = _truth_path(root, rec, "npz")
        fn.parent.mkdir(parents=True, exist_ok=True)
        arrays = {c: (sim.truth[c].to_numpy(dtype=bool) if c == "light" else sim.truth[c].to_numpy(dtype=np.float32))
                  for c in sim.truth.columns}
        np.savez_compressed(fn, **arrays)
        meta = {"fs": float(raw.fs), "start_time": t0, "seed_entropy": sim.seed_entropy,
                "spec": spec_to_dict(sim.spec),
                "responses": sim.responses.to_dict(orient="list")}
        fj = _truth_path(root, rec, "json")
        fj.write_text(json.dumps(meta, indent=1, default=float), encoding="utf-8", newline="\n")
        written += [fn, fj]
    return written


def load_truth(root, rec: RecordingId) -> Tuple[pd.DataFrame, dict]:
    """Read the ground truth that ``write_recording`` wrote.

    Returns:
        The truth, indexed by a TimedeltaIndex named ``time`` as the raw
        recording is (float32 values, ``light`` bool), and a dict with
        ``fs``, ``start_time``, ``seed_entropy``, ``spec`` (as
        ``spec_to_dict`` gives it)
        and ``responses`` (a DataFrame).
    """
    meta = json.loads(_truth_path(root, rec, "json").read_text(encoding="utf-8"))
    meta["responses"] = pd.DataFrame(meta["responses"])
    with np.load(_truth_path(root, rec, "npz")) as z:
        columns = {k: z[k] for k in z.files}
    n = len(next(iter(columns.values()))) if columns else 0
    # The index Dataset.load_raw gives the raw recording.
    index = pd.to_timedelta(pd.Index(np.arange(n) / meta["fs"] + meta["start_time"], name="time"), unit="s")
    index.name = "time"
    truth = pd.DataFrame(columns, index=index)
    return truth, meta
