# Desktop trace trial (phase D0)

Throwaway code for phase D0 of the desktop UI plan: is pyqtgraph or VisPy
the better way to draw the raw trace of a long recording in a Qt
(PySide6) window? Nothing here imports behapy or is imported by it, and
none of it is meant to be kept as it is.

Both windows show the same synthetic recording, three channels of 10
million samples at 1017.25 Hz (about 2 h 44 min), each channel in its own
plot with the time axes linked, and have the same gestures:

- drag pans and the wheel zooms, on the time axis only;
- Shift + drag selects a time range, which becomes a rejected interval
  drawn across all plots (overlaps are merged, as in the
  dashboard);
- a double click on an interval removes it;
- the status bar shows the frame cost (from a view change to the end of
  its paint), the frames in the last second, and the memory of the process.

## Running

The environment is a conda env with Python 3.14 and PySide6, pyqtgraph,
VisPy, numpy and psutil from PyPI:

```
conda create -n behapy-desktop -c conda-forge --override-channels python=3.14 pip
<env>/python -m pip install PySide6 pyqtgraph vispy numpy psutil
```

From this folder:

```
python trace_pyqtgraph.py --pyramid   # pyqtgraph with a min/max pyramid (recommended)
python trace_pyqtgraph.py             # stock pyqtgraph: peak downsampling and clip to view
python trace_vispy.py                 # VisPy on the GPU, with a min/max pyramid
python trace_vispy.py --naive         # VisPy's own Line visual with float32 times
```

Other options: `--overlay` (all channels in one plot, as the
dashboard draws them), `--intervals N` (rejected intervals at the start,
default 20), `--samples`, `--channels`, `--fs`, `--size`,
`--region-items` (pyqtgraph: one `LinearRegionItem` per interval),
`--no-rebin` (pyqtgraph: the pyramid drawn block by block, the first
version, which aliases; see below) and
`--no-lod` (VisPy: draw every sample in view).

`--bench` steps through a scripted sequence of views, prints the frame
times and memory, and quits; `--out` writes them as JSON and
`--screenshots` saves a screenshot after some sequences.
`summarise_results.py` prints `results/*.json` as tables. In `--bench`,
VisPy runs without vsync, so that a frame's cost is measured rather than
the wait for the screen.

## Files

- `common.py`: the synthetic data, the intervals, the scripted sequence,
  frame timing and memory, shared by both windows.
- `trace_pyqtgraph.py`, `trace_vispy.py`: the two windows.
- `summarise_results.py`: the tables below, from `results/`.
- `envelope_check.py`: measures the aliasing of each way of drawing
  against drawing every sample, without a window.
- `results/`: the JSON of the runs reported below, and the three
  windows 50 ms wide near the end of the recording
  (`deep-zoom-*.png`).

## Results (8 December 2026, one Windows workstation)

Windows 11, Python 3.14.10, PySide6 6.12.1, pyqtgraph 0.14.0, VisPy 0.17.0,
NVIDIA RTX A5000 (driver 596.72, OpenGL 4.6), a 120 Hz screen at scale
1.0, window 1600 x 900 (plots 1525 px wide), 20 rejected intervals.

A frame is one view change processed and painted, the GPU's work included
(VisPy waits for `glFinish`). Median, with the 95th percentile in
brackets, in ms; 16.7 ms is 60 frames a second. The sequences: pan with
80 % of the recording in view (8 million samples per channel), zoom from
all of it to 1 s and back, pan with 10 min in view, with 10 s in view, and
with 50 ms in view near the end; then 20 intervals added by a selection
and removed by a double click, and the overview pan again with 200
intervals drawn.

| run | overview pan | zoom | 10 min pan | 10 s pan | 50 ms pan | add interval | remove interval | 200 intervals |
|---|---|---|---|---|---|---|---|---|
| pyqtgraph, stock | 48.7 (52) | 20.9 (44) | 25.7 (26) | 12.2 (13) | 8.6 (9) | 13.3 (16) | 12.1 (16) | 52.2 (54) |
| pyqtgraph, pyramid in bins of a pixel | 13.7 (15) | 11.5 (15) | 12.9 (14) | 10.4 (11) | 8.1 (9) | 5.1 (7) | 4.8 (6) | 16.9 (17) |
| pyqtgraph, pyramid block by block (first version) | 14.0 (15) | 10.3 (14) | 10.8 (12) | 9.6 (11) | 8.5 (10) | 4.8 (8) | 4.4 (7) | 17.7 (18) |
| pyqtgraph, stock, `LinearRegionItem` per interval | 58.3 (61) | 27.2 (52) | 31.9 (33) | 18.1 (19) | 14.8 (16) | 49.0 (78) | 46.0 (75) | 120.2 (123) |
| VisPy, pyramid | 18.6 (22) | 20.0 (24) | 21.8 (25) | 19.9 (27) | 16.6 (19) | 20.2 (22) | 20.7 (23) | 20.1 (24) |
| VisPy, every sample (`--no-lod`) | 65.1 (69) | 20.4 (53) | 21.5 (26) | 19.9 (25) | 17.6 (20) | 22.4 (28) | 22.1 (29) | 65.9 (70) |
| VisPy, own Line visual (`--naive`) | 55.6 (61) | 21.1 (47) | 21.5 (31) | 20.4 (32) | 28.5 (34) | 26.9 (30) | 28.7 (31) | 48.2 (53) |
| one plot (`--overlay`): pyqtgraph, stock | 46.9 (48) | 19.0 (43) | 24.4 (25) | 8.7 (9) | 5.4 (9) | 13.7 (17) | 12.8 (17) | 49.4 (50) |
| one plot: pyqtgraph, pyramid in bins of a pixel | 11.6 (12) | 8.9 (12) | 10.1 (11) | 7.6 (11) | 5.2 (6) | 4.8 (6) | 4.5 (6) | 14.6 (16) |
| one plot: pyqtgraph, pyramid block by block | 11.4 (12) | 7.2 (11) | 8.3 (9) | 6.5 (7) | 5.1 (6) | 4.4 (6) | 3.9 (6) | 14.2 (15) |
| one plot: VisPy, pyramid | 11.6 (13) | 11.1 (13) | 12.4 (14) | 12.0 (13) | 10.2 (11) | 8.2 (8) | 8.4 (10) | 11.7 (12) |

Memory of the process (working set, MiB). The three channels are 240 MiB
of float64 before any plot exists ("data only"). "Window only" is the same
window with 10,000 samples, so it is the cost of the toolkit itself.

| run | data only | added by the plot | most during the bench | first frame after (s) |
|---|---|---|---|---|
| pyqtgraph, stock | 322 | 115 | 443 | 0.75 |
| pyqtgraph, pyramid | 322 | 102 | 429 | 0.68 |
| VisPy, pyramid | 314 | 358 | 688 | 3.02 |
| VisPy, every sample | 314 | 295 | 611 | 2.72 |
| VisPy, own Line visual | 314 | 601 | 922 | 3.15 |
| window only: pyqtgraph | 93 | 38 | 135 | 0.32 |
| window only: VisPy | 86 | 140 | 232 | 2.49 |

VisPy also uses GPU memory: the samples, their indices and the pyramid
come to about 230 MiB; `nvidia-smi` showed the GPU's use (all processes,
as Windows gives no figure per process) rise by 100 to 250 MiB.

Not covered here: D0 in the plan also lists the linked preview panels, a
worker process running a joint fit with progress, and a look at Datoviz
0.4. And these numbers come from one fast machine: on a laptop both
toolkits are slower, pyqtgraph's cost being mostly CPU and growing with
the width of the plots.

The mouse gestures were checked in both windows with Qt mouse events:
drag pans, the wheel zooms, Shift + drag adds an interval without moving
the view, and a double click removes it.

## Findings

1. **Stock pyqtgraph is not smooth zoomed out.** Its peak downsampling
   works out the minima and maxima of every sample in view on each frame:
   49 ms (20 frames a second) with 80 % of the recording in view, 26 ms
   with 10 minutes. Zoomed in it is fast (9 to 12 ms).
2. **A min/max pyramid fixes it, in about 60 lines.** Computed once (8, 64,
   512, ... samples per block, about 70 MiB for the three channels), and
   drawn in bins of a pixel (next section): every view then takes 8 to
   13 ms, inside the 60 Hz frame and close to 120 Hz, and memory is lower
   than stock (stock pyqtgraph needs a float64 time array).
3. **Intervals need one item per plot, not one item each.** A
   `LinearRegionItem` per interval costs pyqtgraph two `InfiniteLine`s whose
   bounds are worked out on every frame: with 200 intervals a frame takes
   120 ms. One item per plot that draws all intervals as rectangles
   (about 30 lines) adds little: with the pyramid, the overview pan with
   200 intervals takes 18 ms. The dashboard has no dragging of
   interval edges, so nothing is lost.
4. **The GPU does not remove the need for decimation.** Drawing every
   sample in view, VisPy takes 65 ms a frame on an RTX A5000 with 8
   million samples per channel in view (filling the pixels of 24 million
   line segments). With the same pyramid on the GPU it takes 19 ms.
5. **VisPy has a floor of about 15 to 20 ms a frame in this window**,
   whatever the data (15 to 20 ms with 10,000 samples, where pyqtgraph
   takes 7 to 9 ms): its scene graph, its text for the tick labels and its
   command queue are Python, run on every frame (a profile of 40 frames:
   most of the time in `Visual.draw`, the text visuals and the GLIR
   parser). With three plots, pyqtgraph with the pyramid is faster in
   every sequence. With one plot VisPy's floor is about 10 ms, and the two
   are level (VisPy ahead only in the pan with 200 intervals, 12 ms
   against 14 ms).
6. **VisPy needs more of its own code**, as the plan expected, and more
   than expected:
   - float32 cannot place 10 million samples: VisPy's own `Line` with
     float32 times draws them unevenly spaced, with steps, at deep zoom
     (`results/deep-zoom-vispy-naive.png` against
     `results/deep-zoom-vispy.png`). The trial draws each sample from its
     index minus an origin index that follows the view, in a shader of
     its own, and moves the origin after the view changes (VisPy refuses
     a camera change inside its own change event);
   - drawing only the samples in view needs VisPy's internal GLIR draw
     command, since `Program.draw` draws all of a buffer;
   - the time axis repeats its labels at deep zoom (`9820.52 9820.52 ...`)
     and crowds them; pyqtgraph labels the same view correctly;
   - a colour given by name to an axis makes VisPy try to import
     matplotlib on every frame (about 2 ms); colours are given as tuples;
   - box selection, the interval rectangles and the double click are
     written by hand (pyqtgraph: a ViewBox subclass of 30 lines).
7. **VisPy costs more memory and start-up time:** the OpenGL context and
   driver add 140 MiB to the process before any data; with the data the
   process grows by about 220 MiB more, close to the 230 MiB of GPU
   buffers, so the driver seems to keep a copy of them; and the first
   frame comes after 2.5 to 3 s (pyqtgraph 0.6 s).
8. pyqtgraph 0.14.0 raises (`'TimedLayout' object has no attribute
   'autoRangeEnabled'`) when `clipToView=True` is given to a
   `PlotDataItem` before it is added to a plot; setting it on the
   `PlotItem` works.

## Pyramid aliasing

The first version of the pyramid drew the finest level with at most two
blocks per pixel, block by block. Just after the view zooms out past a
level, that level's blocks are up to 4 pixels wide (the levels are 8
times apart), and the line from one block's minimum to the next block's
maximum turns the filled band of the trace into a comb
(`results/aliasing-blocks.png`, at 1025 samples per pixel). Chris saw it
in the trial window.

The fix draws one (max, min) pair per bin, each bin a whole number of
blocks of the coarsest level whose blocks are no wider than a pixel, so
that a bin is between half a pixel and a pixel wide
(`results/aliasing-fixed.png`). The bins are aligned to the data, not to
the screen, so they do not shimmer as the view pans. It costs about 1 ms
a frame more (table above), and `envelope_check.py` measures it: for 300
zoom levels from 3 to 5,900 samples per pixel, how much of each pixel
column's ink differs from drawing every sample, allowing a shift of one
column.

| drawing | zoom levels where more than 5 % of columns are off by more than 1 px | worst zoom level |
|---|---|---|
| stock pyqtgraph (peak downsampling) | 0 % | none |
| pyramid, block by block (first version) | 18 % | 36 % of columns off, at 1025 samples per pixel |
| pyramid in bins of a pixel | 0 % | none |

The VisPy window still draws its pyramid block by block; it would need
the same fix.

## Recommendation (accepted by Chris, 8 December 2026)

pyqtgraph (option B of the plan), with the raw-trace view drawing from a
min/max pyramid in bins of a pixel, and all intervals of a plot in one
item. On this machine
it is smooth at every zoom with three channels of 10 million samples,
adds under a third of the memory VisPy adds, starts in under a second,
and needs about 90 lines beyond stock pyqtgraph (`trace_pyqtgraph.py` is
400 lines with both pyramid versions, `trace_vispy.py` 512 for the same
window). VisPy (option G) is
slower here in every sequence with three plots, because its per-frame
Python cost is higher than pyqtgraph's whole frame once pyqtgraph has the
pyramid; and it needs the same pyramid anyway. Keep the `TraceView`
interface of the plan, so that a GPU view can still be tried later, but
there is no reason to start with one.
