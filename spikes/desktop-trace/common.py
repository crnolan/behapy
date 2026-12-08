"""Shared parts of the desktop trace trial (phase D0 of the desktop UI plan).

Throwaway code: the synthetic recording, the rejected intervals, the
scripted pan and zoom sequence, frame timing and memory. Both windows
(trace_pyqtgraph.py and trace_vispy.py) use it, so that they draw the
same data and are measured the same way. Nothing here imports behapy.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psutil

FS = 1017.2526  # Hz, the TDT rate of most behapy recordings
COLOURS = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#ff7f0e"]
INTERVAL_RGBA = (0.85, 0.2, 0.2, 0.22)
BAND_RGBA = (0.2, 0.4, 0.9, 0.25)


# ----------------------------------------------------------------------
# Data


def make_channels(n: int, fs: float, n_channels: int = 3, seed: int = 0) -> list[np.ndarray]:
    """Synthetic raw channels, float64, ``n`` samples each.

    Bleaching, a slow drift, white noise, sparse transients and two
    stretches where the signal drops out (as a disconnect does), so that
    the zoomed-out trace has structure and something to reject.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64) / fs
    duration = n / fs
    kernel_t = np.arange(int(2 * fs)) / fs
    kernel = (1 - np.exp(-kernel_t / 0.05)) * np.exp(-kernel_t / 0.4)
    kernel /= kernel.max()
    channels = []
    for k in range(n_channels):
        base = 100.0 + 40.0 * k
        y = rng.standard_normal(n)
        y *= 0.012 * base
        y += base
        y += 0.3 * base * np.exp(-t / (duration * (0.2 + 0.1 * k)))
        y += 0.08 * base * np.exp(-t / 90.0)
        y += 0.02 * base * np.sin(2 * np.pi * t / (700.0 + 250.0 * k))
        n_events = int(duration / 15)
        for i in rng.integers(0, n - len(kernel), n_events):
            y[i : i + len(kernel)] += 0.06 * base * rng.uniform(0.5, 1.5) * kernel
        for frac in (0.37, 0.81):
            i = int(frac * n)
            m = min(int(rng.uniform(2, 8) * fs), n - i)
            y[i : i + m] = 0.05 * base + rng.standard_normal(m) * 0.002 * base
        channels.append(y)
    return channels


def y_limits(y: np.ndarray) -> tuple[float, float]:
    """A y range for a channel: the 0.5th to 99.95th percentile, padded 5 %."""
    step = max(1, len(y) // 200_000)
    lo, hi = np.percentile(y[::step], [0.5, 99.95])
    pad = 0.05 * (hi - lo)
    return float(lo - pad), float(hi + pad)


# ----------------------------------------------------------------------
# Rejected intervals, with the dashboard's rules (merge overlaps; a double
# tap removes the interval under it)


class Intervals:
    def __init__(self) -> None:
        self.items: list[tuple[float, float]] = []

    def add(self, start: float, end: float) -> None:
        start, end = sorted((float(start), float(end)))
        if not start < end:
            return
        merged = []
        for a, b in self.items:
            if b < start or a > end:
                merged.append((a, b))
            else:
                start, end = min(a, start), max(b, end)
        merged.append((start, end))
        self.items = sorted(merged)

    def remove_at(self, x: float) -> bool:
        kept = [(a, b) for a, b in self.items if not (a <= x <= b)]
        removed = len(kept) != len(self.items)
        self.items = kept
        return removed

    def clear(self) -> None:
        self.items = []

    def __len__(self) -> int:
        return len(self.items)


def random_intervals(k: int, duration: float, seed: int = 1) -> Intervals:
    rng = np.random.default_rng(seed)
    out = Intervals()
    for start in np.sort(rng.uniform(0, duration * 0.98, k)):
        out.add(start, start + rng.uniform(1.0, 30.0))
    return out


# ----------------------------------------------------------------------
# The scripted sequence


@dataclass
class Sequence:
    name: str
    label: str
    ranges: list[tuple[float, float]]
    screenshot: bool = False


def bench_sequences(duration: float, steps: int = 60) -> list[Sequence]:
    """The view ranges (x0, x1) in seconds that --bench steps through."""
    d = duration
    seqs = []
    w = 0.8 * d
    seqs.append(Sequence(
        "overview_pan", "pan, 80 % of the recording in view",
        [(x0, x0 + w) for x0 in np.linspace(0.0, 0.2 * d, steps)], True))
    c = 0.6 * d
    widths = np.geomspace(d, 1.0, steps)
    zoom = [(c - v / 2, c + v / 2) for v in widths]
    seqs.append(Sequence("zoom", "zoom from the whole recording to 1 s and back", zoom + zoom[::-1]))
    w = 600.0
    seqs.append(Sequence(
        "minutes_pan", "pan, 10 min in view",
        [(x0, x0 + w) for x0 in 0.3 * d + 10.0 * np.arange(steps)], True))
    w = 10.0
    seqs.append(Sequence(
        "seconds_pan", "pan, 10 s in view",
        [(x0, x0 + w) for x0 in 0.9 * d + 0.5 * np.arange(steps)], True))
    w = 0.05
    seqs.append(Sequence(
        "deep_pan", "pan, 50 ms in view near the end",
        [(x0, x0 + w) for x0 in d - 10.0 + 0.002 * np.arange(steps)], True))
    return seqs


def summarise(ms: list[float]) -> dict:
    a = np.asarray(ms, dtype=float)
    if a.size == 0:
        return {"n": 0}
    med = float(np.median(a))
    return {
        "n": int(a.size),
        "median_ms": round(med, 2),
        "p95_ms": round(float(np.percentile(a, 95)), 2),
        "max_ms": round(float(a.max()), 2),
        "fps_at_median": round(1000.0 / med, 1) if med > 0 else None,
    }


# ----------------------------------------------------------------------
# Memory and environment


def memory() -> dict:
    """Memory of this process in MiB: working set, private bytes, peak working set."""
    mi = psutil.Process().memory_info()
    out = {"rss_mb": round(mi.rss / 2**20, 1)}
    if hasattr(mi, "private"):
        out["private_mb"] = round(mi.private / 2**20, 1)
    if hasattr(mi, "peak_wset"):
        out["peak_rss_mb"] = round(mi.peak_wset / 2**20, 1)
    return out


def gpu_memory_used_mb() -> float | None:
    """Memory used on the first NVIDIA GPU, all processes (Windows gives no per-process figure)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        return float(out.stdout.strip().splitlines()[0])
    except Exception:
        return None


def environment(extra: dict | None = None) -> dict:
    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "numpy": np.__version__,
    }
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        env["gpu"] = out.stdout.strip()
    except Exception:
        env["gpu"] = None
    env.update(extra or {})
    return env


# ----------------------------------------------------------------------
# Frame meter for the status bar


class FrameMeter:
    """Frame cost (from a view change to the end of the paint) and frame rate."""

    def __init__(self, window: int = 60) -> None:
        self.costs: deque[float] = deque(maxlen=window)
        self.stamps: deque[float] = deque(maxlen=window)
        self._pending: float | None = None

    def changed(self) -> None:
        if self._pending is None:
            self._pending = time.perf_counter()

    def painted(self) -> None:
        now = time.perf_counter()
        self.stamps.append(now)
        if self._pending is not None:
            self.costs.append((now - self._pending) * 1000.0)
            self._pending = None

    def text(self) -> str:
        now = time.perf_counter()
        recent = [s for s in self.stamps if now - s < 1.0]
        cost = f"{np.median(self.costs):.1f} ms" if self.costs else "-"
        mem = memory()
        return (
            f"frame {cost} (median of last {len(self.costs)})   "
            f"{len(recent)} frames in the last second   "
            f"memory {mem['rss_mb']:.0f} MiB (peak {mem.get('peak_rss_mb', 0):.0f})"
        )


# ----------------------------------------------------------------------
# Command line and report


def parse_args(description: str) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--samples", type=float, default=10e6, help="samples per channel (default 10 million)")
    p.add_argument("--channels", type=int, default=3)
    p.add_argument("--fs", type=float, default=FS, help="sampling rate in Hz")
    p.add_argument("--intervals", type=int, default=20, help="rejected intervals drawn at the start")
    p.add_argument("--overlay", action="store_true",
                   help="all channels in one plot, as the dashboard draws them")
    p.add_argument("--bench", action="store_true",
                   help="step through the scripted pan and zoom sequence, print frame times, quit")
    p.add_argument("--out", help="with --bench: write the result here as JSON")
    p.add_argument("--screenshots", help="with --bench: save a screenshot after some sequences here")
    p.add_argument("--size", default="1600x900", help="window size, WIDTHxHEIGHT")
    return p


def window_size(args) -> tuple[int, int]:
    w, h = args.size.lower().split("x")
    return int(w), int(h)


def print_report(result: dict) -> None:
    print(f"\n{result['toolkit']}  ({result['variant']})")
    print(f"  load to first frame: {result['first_frame_s']:.2f} s")
    m = result["memory"]
    print(f"  memory MiB: data only {m['data_only']['rss_mb']}, after first frame "
          f"{m['first_frame']['rss_mb']}, after bench {m['after_bench']['rss_mb']}, "
          f"most during bench {m.get('max_rss_during_bench_mb')}")
    if result.get("gpu_mb_delta") is not None:
        print(f"  GPU memory used (all processes) grew by {result['gpu_mb_delta']:.0f} MiB")
    print(f"  {'sequence':<14} {'median':>8} {'p95':>8} {'max':>8} {'fps':>7}")
    for name, s in result["sequences"].items():
        print(f"  {name:<14} {s['median_ms']:>8} {s['p95_ms']:>8} {s['max_ms']:>8} {s['fps_at_median']:>7}")
    for name, s in result.get("edits", {}).items():
        print(f"  {name:<14} {s['median_ms']:>8} {s['p95_ms']:>8} {s['max_ms']:>8}")


def run_bench(win, args, result: dict, tag: str) -> None:
    """The scripted sequence, the same for both windows.

    ``win`` gives: duration, intervals, set_intervals(Intervals),
    timed_step(x0, x1) and frame() (both return ms, a frame being
    everything pending processed and one paint finished, GPU work
    included), on_box_select(x0, x1), on_double_tap(x), clear_intervals(),
    grab() and paint_stats().
    """
    from PySide6 import QtWidgets

    app = QtWidgets.QApplication.instance()
    shots = Path(args.screenshots) if args.screenshots else None
    if shots:
        shots.mkdir(parents=True, exist_ok=True)
    for _ in range(5):
        win.frame()
    # the peak working set Windows keeps is that of the whole process, data
    # making included, so sample the working set after every frame instead
    rss_max = 0.0
    step = win.timed_step

    def timed_step(x0, x1):
        nonlocal rss_max
        ms = step(x0, x1)
        rss_max = max(rss_max, psutil.Process().memory_info().rss / 2**20)
        return ms

    win.timed_step = timed_step
    result["sequences"] = {}
    for seq in bench_sequences(win.duration):
        win.timed_step(*seq.ranges[0])  # warm up at the start of the sequence
        times = [win.timed_step(x0, x1) for x0, x1 in seq.ranges]
        result["sequences"][seq.name] = {"label": seq.label, **summarise(times)}
        if shots and seq.screenshot:
            win.grab().save(str(shots / f"{tag}-{seq.name}.png"))
    # edits: add 20 intervals in a 10 min view, then remove them by double click
    x0 = 0.3 * win.duration
    win.timed_step(x0, x0 + 600.0)
    win.clear_intervals()
    for _ in range(3):
        win.frame()
    add, remove = [], []
    starts = x0 + 10.0 + 28.0 * np.arange(20)
    for s in starts:
        t0 = time.perf_counter()
        win.on_box_select(s, s + 12.0)
        win.frame()
        add.append((time.perf_counter() - t0) * 1000.0)
    if shots:
        win.grab().save(str(shots / f"{tag}-intervals.png"))
    for s in starts:
        t0 = time.perf_counter()
        win.on_double_tap(s + 6.0)
        win.frame()
        remove.append((time.perf_counter() - t0) * 1000.0)
    # 200 intervals at once, then an overview pan with them drawn
    t0 = time.perf_counter()
    win.set_intervals(random_intervals(200, win.duration))
    win.frame()
    redraw200 = (time.perf_counter() - t0) * 1000.0
    pan200 = [win.timed_step(5.0 * i, 0.8 * win.duration + 5.0 * i) for i in range(60)]
    result["edits"] = {
        "add_interval": {"label": "Shift + drag adds one interval (20 times)", **summarise(add)},
        "remove_interval": {"label": "double click removes one (20 times)", **summarise(remove)},
        "pan_200_intervals": {"label": "overview pan with 200 intervals drawn", **summarise(pan200)},
    }
    result["set_200_intervals_ms"] = round(redraw200, 1)
    result["paint"] = win.paint_stats()
    result["memory"]["after_bench"] = memory()
    result["memory"]["max_rss_during_bench_mb"] = round(rss_max, 1)
    gpu = gpu_memory_used_mb()
    if gpu is not None and result.get("gpu_mb_before") is not None:
        result["gpu_mb_delta"] = gpu - result["gpu_mb_before"]
    print_report(result)
    write_result(result, args.out)
    app.quit()


def write_result(result: dict, path: str | None) -> None:
    if path:
        result["args"].pop("screenshots", None)  # a local path, not part of the result
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(result, indent=2), newline="\n")
