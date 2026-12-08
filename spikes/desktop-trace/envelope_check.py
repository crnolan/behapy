"""How far the drawn trace is from drawing every sample, column by column.

For a sweep of zoom levels, compare how high and how low each way of
drawing reaches in each pixel column with the line through every sample,
in pixels of a plot 270 px high. Needs no window.

    python envelope_check.py [--samples 1e7]
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6 import QtWidgets

import common as C
from trace_pyqtgraph import PyramidCurve

HEIGHT = 270  # px, one of the three plots in the trial window
PIXELS = 1525


def stock_peak(y, fs, x0, x1, pixels):
    """pyqtgraph 0.14's peak downsampling after clip to view, as PlotDataItem does it."""
    n = len(y)
    i0 = max(0, int(np.floor(x0 * fs)) - 1)
    i1 = min(n, int(np.ceil(x1 * fs)) + 2)
    ds = int(max(1, int((i1 - i0) / (pixels * 5.0))))
    i0 = i0 // ds * ds if ds > 1 else i0
    seg = y[i0:i1]
    m = len(seg) // ds
    if ds == 1:
        return np.arange(i0, i1) / fs, seg
    blocks = seg[: m * ds].reshape(m, ds)
    x = np.repeat((i0 + ds * np.arange(m)) / fs, 2)
    yy = np.empty(2 * m)
    yy[0::2], yy[1::2] = blocks.max(axis=1), blocks.min(axis=1)
    return x, yy


def column_extent(edges, xs, ys):
    """The lowest and highest point a line through (xs, ys) reaches in each column."""
    at_edges = np.interp(edges, xs, ys)
    lo_edge = np.minimum(at_edges[:-1], at_edges[1:])
    hi_edge = np.maximum(at_edges[:-1], at_edges[1:])
    v = np.searchsorted(xs, edges)
    inside = v[1:] > v[:-1]
    start = np.minimum(v[:-1], len(xs) - 1)
    top = np.where(inside, np.maximum(np.maximum.reduceat(ys, start), hi_edge), hi_edge)
    bottom = np.where(inside, np.minimum(np.minimum.reduceat(ys, start), lo_edge), lo_edge)
    return bottom, top


def column_error(y, fs, x0, x1, xs, ys, yrange):
    """Per pixel column, how far the drawn line's extent is from the extent of the
    line through every sample (what drawing all of them shows), in px, allowing
    a shift of one column."""
    edges = np.linspace(x0, x1, PIXELS + 1)
    i0 = max(0, int(np.floor(x0 * fs)) - 1)
    i1 = min(len(y), int(np.ceil(x1 * fs)) + 2)
    tb, tt = column_extent(edges, np.arange(i0, i1) / fs, y[i0:i1])
    db, dt = column_extent(edges, np.asarray(xs), np.asarray(ys))
    # a shift of up to one column is not counted: ink missing from a column is
    # what the true line covers there but the drawing covers in none of the
    # column and its two neighbours, and spurious ink the other way round
    def spread(bottom, top):
        b = np.lib.stride_tricks.sliding_window_view(np.pad(bottom, 1, mode="edge"), 3).min(axis=1)
        t = np.lib.stride_tricks.sliding_window_view(np.pad(top, 1, mode="edge"), 3).max(axis=1)
        return b, t
    db3, dt3 = spread(db, dt)
    tb3, tt3 = spread(tb, tt)
    missing = np.maximum(tt - dt3, 0) + np.maximum(db3 - tb, 0)
    spurious = np.maximum(dt - tt3, 0) + np.maximum(tb3 - db, 0)
    return np.maximum(missing, spurious) / yrange * HEIGHT


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--samples", type=float, default=1e7)
    args = p.parse_args()
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    fs = C.FS
    y = C.make_channels(int(args.samples), fs, 1)[0]
    lo, hi = C.y_limits(y)
    yrange = hi - lo
    d = len(y) / fs
    pen = None
    blocks = PyramidCurve(y, fs, pen, rebin=False)
    bins = PyramidCurve(y, fs, pen, rebin=True)
    ways = {
        "stock peak": lambda a, b: stock_peak(y, fs, a, b, PIXELS),
        "pyramid, block by block": lambda a, b: blocks.envelope(a, b, PIXELS),
        "pyramid, bins of a pixel": lambda a, b: bins.envelope(a, b, PIXELS),
    }
    per_pixel = np.geomspace(3, 0.9 * len(y) / PIXELS, 300)  # samples per pixel
    rows = {k: [] for k in ways}
    for spp in per_pixel:
        width = spp * PIXELS / fs
        c = 0.55 * d
        a, b = c - width / 2, c + width / 2
        for name, way in ways.items():
            xs, ys = way(a, b)
            err = column_error(y, fs, a, b, xs, ys, yrange)
            rows[name].append((spp, np.percentile(err, 99), np.mean(err > 1.0)))
    print(f"{len(per_pixel)} zoom levels from {per_pixel[0]:.0f} to {per_pixel[-1]:.0f} samples per pixel, "
          f"{PIXELS} px wide, error in px of a {HEIGHT} px plot\n")
    print("| drawing | zoom levels with >5 % of columns off by more than 1 px | worst zoom: columns off by >1 px | median over zooms: 99th percentile error (px) |")
    print("|---|---|---|---|")
    for name, r in rows.items():
        r = np.array(r)
        bad = np.mean(r[:, 2] > 0.05)
        worst = r[np.argmax(r[:, 2])]
        print(f"| {name} | {100 * bad:.0f} % | {100 * worst[2]:.0f} % (at {worst[0]:.0f} samples per pixel) | {np.median(r[:, 1]):.1f} |")


if __name__ == "__main__":
    main()
