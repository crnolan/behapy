"""Desktop trace trial with VisPy (phase D0 of the desktop UI plan).

The same window as trace_pyqtgraph.py, drawn with VisPy's OpenGL scene
canvas inside Qt (PySide6). All samples are uploaded to the GPU once;
pan and zoom change a transform and the range of samples drawn. Drag
to pan, wheel to zoom (time axis only), Shift + drag to select a time
range (it becomes a rejected interval, overlaps merged), double click
on an interval to remove it.

GPU arithmetic is float32, which cannot place 10 million samples to the
sample (float32 has 24 bits). So each sample is drawn from its index
minus an "origin" index near the view, both whole numbers that float32
holds exactly, and the origin follows the view as it moves. --naive
draws plain float32 times instead, to show why.

    python trace_vispy.py
    python trace_vispy.py --naive
    python trace_vispy.py --bench --out results/vispy.json
"""

from __future__ import annotations

import sys
import time

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

import vispy

vispy.use(app="pyside6", gl="gl2")

from vispy import gloo, scene  # noqa: E402
from vispy.gloo import gl  # noqa: E402
from vispy.gloo.context import get_current_canvas  # noqa: E402
from vispy.scene.visuals import create_visual_node  # noqa: E402
from vispy.util import keys  # noqa: E402
from vispy.visuals import Visual  # noqa: E402

import common as C  # noqa: E402

# a colour given by name makes VisPy look for a colormap of that name, which
# tries to import matplotlib on every frame; a tuple does not
BLACK = (0.0, 0.0, 0.0, 1.0)

VERT = """
attribute float a_index;
attribute float a_y;
uniform float u_origin;
uniform float u_dt;
void main() {
    // both whole numbers below 2**24, so the difference is exact
    float x = (a_index - u_origin) * u_dt;
    gl_Position = $transform(vec4(x, a_y, 0.0, 1.0));
}
"""

FRAG = """
uniform vec4 u_color;
void main() {
    gl_FragColor = u_color;
}
"""


class TraceVisual(Visual):
    """One channel as a line strip; x from the sample index, relative to an origin.

    With ``lod``, a min/max pyramid of the channel is uploaded too, and a
    zoomed-out view draws the level with at most two blocks per pixel
    instead of every sample (drawing 8 million samples per channel costs
    the GPU tens of ms a frame even on a workstation card).
    """

    FACTOR = 8

    def __init__(self, index_vbo, y: np.ndarray, fs: float, color, lod: bool = True) -> None:
        super().__init__(vcode=VERT, fcode=FRAG)
        self._draw_mode = "line_strip"
        self.n = len(y)
        self.first, self.count = 0, self.n
        # level 0 is the samples; level k has one (max, min) pair per block
        self.levels = [(1, index_vbo, gloo.VertexBuffer(y.astype(np.float32)), self.n)]
        if lod:
            block = self.FACTOR
            m = self.n // block * block
            lo = y[:m].reshape(-1, block).min(axis=1)
            hi = y[:m].reshape(-1, block).max(axis=1)
            while True:
                # x of a pair is the block's first sample: a whole number, exact in float32
                idx = np.repeat(np.arange(len(lo), dtype=np.float64) * block, 2).astype(np.float32)
                yy = np.empty(2 * len(lo), dtype=np.float32)
                yy[0::2], yy[1::2] = hi, lo
                self.levels.append((block, gloo.VertexBuffer(idx), gloo.VertexBuffer(yy), len(yy)))
                if len(lo) <= 4096:
                    break
                m = len(lo) // self.FACTOR * self.FACTOR
                lo = lo[:m].reshape(-1, self.FACTOR).min(axis=1)
                hi = hi[:m].reshape(-1, self.FACTOR).max(axis=1)
                block *= self.FACTOR
        self.level = -1
        self._use_level(0)
        self.shared_program["u_dt"] = 1.0 / fs
        self.shared_program["u_origin"] = 0.0
        self.shared_program["u_color"] = color
        # the traces are opaque: no blending, which halves the fill cost
        self.set_gl_state("opaque", depth_test=False)

    def _use_level(self, k: int) -> None:
        if k != self.level:
            _, index_vbo, y_vbo, _ = self.levels[k]
            self.shared_program["a_index"] = index_vbo
            self.shared_program["a_y"] = y_vbo
            self.level = k

    def set_origin(self, origin: int) -> None:
        self.shared_program["u_origin"] = float(origin)

    def set_view(self, i0: int, i1: int, pixels: int) -> None:
        """Draw samples i0 to i1, from the finest level with at most two blocks per pixel."""
        count = i1 - i0
        k = 0
        if count > 2 * pixels:
            for k, (block, *_rest) in enumerate(self.levels):
                if count / block <= 2 * pixels:
                    break
        self._use_level(k)
        block, _, _, points = self.levels[k]
        if k == 0:
            self.first, self.count = i0, max(0, count)
        else:
            b0 = i0 // block
            b1 = min(points // 2, -(-i1 // block))
            self.first, self.count = 2 * b0, max(0, 2 * (b1 - b0))

    def _prepare_transforms(self, view):
        view.view_program.vert["transform"] = view.get_transform()

    def _prepare_draw(self, view):
        return True

    def _compute_bounds(self, axis, view):
        return None

    def draw(self):
        # as Visual.draw, but draws only samples first to first + count
        if not self.visible or self.count < 2:
            return
        if self._prepare_draw(view=self) is False:
            return
        self._configure_gl_state()
        prog = self._program
        prog.build_if_needed()
        prog.update_variables()
        prog._buffer = None
        canvas = get_current_canvas()
        canvas.context.glir.associate(prog.glir)
        canvas.context.glir.command("DRAW", prog._id, "line_strip", (self.first, self.count), 1)
        canvas.context.flush_commands()


Trace = create_visual_node(TraceVisual)


class XCamera(scene.PanZoomCamera):
    """Drag pans and the wheel zooms, on the time axis only; Shift + drag is left to the window."""

    def viewbox_mouse_event(self, event):
        if event.handled or not self.interactive:
            return
        if event.type == "mouse_wheel":
            center = self._scene_transform.imap(event.pos)
            factor = (1 + self.zoom_factor) ** (-event.delta[1] * 30)
            self.zoom((factor, 1.0), center)
            event.handled = True
        elif event.type == "mouse_move":
            if event.press_event is None:
                return
            if 1 in event.buttons and not event.mouse_event.modifiers:
                p1 = np.array(event.last_event.pos)[:2]
                p2 = np.array(event.pos)[:2]
                d = self._transform.imap(p1) - self._transform.imap(p2)
                self.pan((d[0], 0.0))
                event.handled = True
        elif event.type == "mouse_press":
            event.handled = event.button == 1 and not event.mouse_event.modifiers
        else:
            event.handled = False


def rect_mesh_data(spans: list[tuple[float, float]], y0: float, y1: float):
    """Vertices and faces of one rectangle per span, for a Mesh."""
    k = len(spans)
    v = np.zeros((4 * k, 3), dtype=np.float32)
    s = np.asarray(spans, dtype=np.float64).reshape(k, 2)
    v[0::4, 0], v[0::4, 1] = s[:, 0], y0
    v[1::4, 0], v[1::4, 1] = s[:, 1], y0
    v[2::4, 0], v[2::4, 1] = s[:, 1], y1
    v[3::4, 0], v[3::4, 1] = s[:, 0], y1
    base = 4 * np.arange(k, dtype=np.uint32)[:, None]
    f = np.concatenate([base + [0, 1, 2], base + [0, 2, 3]])
    return v, f


class TraceWindow(QtWidgets.QMainWindow):
    def __init__(self, args, channels: list[np.ndarray]) -> None:
        super().__init__()
        self.args = args
        self.naive = args.naive
        self.fs = args.fs
        self.n = len(channels[0])
        self.duration = self.n / self.fs
        self.intervals = C.random_intervals(args.intervals, self.duration)
        self.meter = C.FrameMeter()
        self.origin = 0  # sample index that x = 0 stands for
        self._recentring = False
        self._selection: float | None = None
        self.draws = 0
        self.draw_ms: list[float] = []
        variant = variant_name(args)
        self.setWindowTitle(
            f"VisPy {vispy.__version__}: {len(channels)} x {self.n / 1e6:.0f} M samples ({variant})"
        )

        self.canvas = scene.SceneCanvas(keys=None, bgcolor="white", show=False, vsync=not args.bench)
        self.setCentralWidget(self.canvas.native)
        toolbar = self.addToolBar("View")
        toolbar.addAction("Show all", self.show_all)
        toolbar.addAction("Clear intervals", self.clear_intervals)
        toolbar.addSeparator()
        toolbar.addWidget(QtWidgets.QLabel(
            "  Drag: pan    Wheel: zoom    Shift + drag: reject a range    Double click: remove it"
        ))

        grid = self.canvas.central_widget.add_grid(spacing=4)
        groups = [list(range(len(channels)))] if args.overlay else [[k] for k in range(len(channels))]
        index_vbo = None if self.naive else gloo.VertexBuffer(np.arange(self.n, dtype=np.float32))
        t32 = (np.arange(self.n) / self.fs).astype(np.float32) if self.naive else None
        self.views, self.traces, self.meshes, self.bands, self.ylims = [], [], [], [], []
        for row, group in enumerate(groups):
            yaxis = scene.AxisWidget(
                orientation="left", axis_label=", ".join(f"ch{k}" for k in group),
                axis_font_size=9, axis_label_margin=40, tick_label_margin=5,
                text_color="black", axis_color=BLACK, tick_color=BLACK,
            )
            yaxis.width_max = 70
            grid.add_widget(yaxis, row=row, col=0)
            view = grid.add_view(row=row, col=1, border_color="#bbbbbb")
            view.camera = XCamera()
            lims = [C.y_limits(channels[k]) for k in group]
            y0, y1 = min(a for a, _ in lims), max(b for _, b in lims)
            self.ylims.append((y0, y1))
            view.camera.rect = (0.0, y0, self.duration, y1 - y0)
            mesh = scene.visuals.Mesh(color=C.INTERVAL_RGBA, parent=view.scene)
            mesh.set_gl_state("translucent", depth_test=False)
            mesh.order = -10
            band = scene.visuals.Mesh(color=C.BAND_RGBA, parent=view.scene)
            band.set_gl_state("translucent", depth_test=False)
            band.order = -5
            band.visible = False
            for k in group:
                colour = QtGui.QColor(C.COLOURS[k % len(C.COLOURS)]).getRgbF()
                if self.naive:
                    pos = np.column_stack([t32, channels[k].astype(np.float32)])
                    line = scene.visuals.Line(pos=pos, color=colour, method="gl", antialias=False,
                                              parent=view.scene)
                    self.traces.append(line)
                else:
                    self.traces.append(Trace(index_vbo, channels[k], self.fs, colour,
                                             lod=not args.no_lod, parent=view.scene))
            yaxis.link_view(view)
            self.views.append(view)
            self.meshes.append(mesh)
            self.bands.append(band)
        self.xaxis = scene.AxisWidget(
            orientation="bottom", axis_label="Time (s)", axis_font_size=9, axis_label_margin=30,
            tick_label_margin=12, text_color="black", axis_color=BLACK, tick_color=BLACK,
        )
        self.xaxis.height_max = 50
        grid.add_widget(self.xaxis, row=len(groups), col=1)
        for view in self.views[1:]:
            self.views[0].camera.link(view.camera, axis="x")
        self.views[0].scene.transform.changed.connect(self._view_changed)

        self.canvas.events.draw.connect(self._draw_started, position="first")
        self.canvas.events.draw.connect(self._draw_ended, position="last")
        self.canvas.events.resize.connect(lambda event: self._view_changed())
        self.canvas.events.mouse_press.connect(self._on_press)
        self.canvas.events.mouse_move.connect(self._on_move)
        self.canvas.events.mouse_release.connect(self._on_release)
        self.canvas.events.mouse_double_click.connect(self._on_double_click)

        self.redraw_intervals()
        self._view_changed()

        self.status_timer = QtCore.QTimer(self)
        self.status_timer.timeout.connect(self._show_status)
        self.status_timer.start(250)

    # -- view

    @property
    def origin_t(self) -> float:
        return self.origin / self.fs

    def _view_changed(self, event=None):
        self.meter.changed()
        rect = self.views[0].camera.rect
        x0, x1 = rect.left, rect.right
        if not self.naive:
            # far from the origin float32 loses the sample: move the origin
            # once this event is done (VisPy refuses a camera change inside it)
            if abs((x0 + x1) / 2) > max(x1 - x0, 1.0) and not self._recentring:
                self._recentring = True
                QtCore.QTimer.singleShot(0, self._recentre)
            i0 = max(0, int(np.floor(x0 * self.fs)) + self.origin - 1)
            i1 = min(self.n, int(np.ceil(x1 * self.fs)) + self.origin + 2)
            pixels = max(1, int(self.views[0].size[0]))
            for trace in self.traces:
                trace.set_view(i0, i1, pixels)
        self.xaxis.axis.domain = (x0 + self.origin_t, x1 + self.origin_t)

    def _move_origin(self, origin: int) -> None:
        """Move the origin; the camera keeps showing the same times."""
        dt = (origin - self.origin) / self.fs
        self.origin = origin
        for trace in self.traces:
            trace.set_origin(origin)
        self.redraw_intervals()
        cam = self.views[0].camera
        r = cam.rect
        cam.rect = (r.left - dt, r.bottom, r.width, r.height)

    def _recentre(self) -> None:
        self._recentring = False
        rect = self.views[0].camera.rect
        centre = (rect.left + rect.right) / 2
        self._move_origin(self.origin + int(round(centre * self.fs)))

    def set_xrange(self, x0: float, x1: float) -> None:
        if not self.naive and abs((x0 + x1) / 2 - self.origin_t) > max(x1 - x0, 1.0):
            self.origin = int(round((x0 + x1) / 2 * self.fs))
            for trace in self.traces:
                trace.set_origin(self.origin)
            self.redraw_intervals()
        cam = self.views[0].camera
        r = cam.rect
        cam.rect = (x0 - self.origin_t, r.bottom, x1 - x0, r.height)

    def show_all(self):
        self.set_xrange(0.0, self.duration)

    def _show_status(self):
        self.statusBar().showMessage(f"{self.meter.text()}   intervals {len(self.intervals)}")

    def _draw_started(self, event):
        self._draw_t0 = time.perf_counter()

    def _draw_ended(self, event):
        self.draw_ms.append((time.perf_counter() - self._draw_t0) * 1000.0)
        self.draws += 1
        self.meter.painted()

    # -- intervals

    def _set_rects(self, meshes, spans):
        for mesh, (y0, y1) in zip(meshes, self.ylims):
            if not spans:
                mesh.visible = False
                continue
            pad = 10 * (y1 - y0)
            rel = [(a - self.origin_t, b - self.origin_t) for a, b in spans]
            v, f = rect_mesh_data(rel, y0 - pad, y1 + pad)
            mesh.set_data(vertices=v, faces=f)
            mesh.visible = True

    def redraw_intervals(self):
        self._set_rects(self.meshes, self.intervals.items)
        self.canvas.update()

    def on_box_select(self, x0: float, x1: float) -> None:
        self.intervals.add(x0, x1)
        self.redraw_intervals()

    def on_double_tap(self, x: float) -> None:
        if self.intervals.remove_at(x):
            self.redraw_intervals()

    def clear_intervals(self):
        self.intervals.clear()
        self.redraw_intervals()

    def set_intervals(self, intervals: C.Intervals) -> None:
        self.intervals = intervals
        self.redraw_intervals()

    def _time_at(self, pos) -> float:
        tr = self.canvas.scene.node_transform(self.views[0].scene)
        return float(tr.map(pos)[0]) + self.origin_t

    def _on_press(self, event):
        if event.button == 1 and keys.SHIFT in event.modifiers:
            self._selection = self._time_at(event.pos)

    def _on_move(self, event):
        if self._selection is not None:
            x = self._time_at(event.pos)
            self._set_rects(self.bands, [tuple(sorted((self._selection, x)))])
            self.canvas.update()

    def _on_release(self, event):
        if self._selection is not None:
            x = self._time_at(event.pos)
            start, self._selection = self._selection, None
            for band in self.bands:
                band.visible = False
            self.on_box_select(start, x)

    def _on_double_click(self, event):
        if event.button == 1:
            self.on_double_tap(self._time_at(event.pos))

    # -- measurement

    def frame(self) -> float:
        """Process what is pending, draw once and wait for the GPU; the time taken in ms."""
        app = QtWidgets.QApplication.instance()
        before = self.draws
        t0 = time.perf_counter()
        app.processEvents()
        if self.draws == before:
            self.canvas.native.repaint()
        self.canvas.native.makeCurrent()
        gl.glFinish()
        return (time.perf_counter() - t0) * 1000.0

    def timed_step(self, x0: float, x1: float) -> float:
        t0 = time.perf_counter()
        self.set_xrange(x0, x1)
        self.frame()
        return (time.perf_counter() - t0) * 1000.0

    def paint_stats(self) -> dict:
        return {"draw_event_cpu": C.summarise(self.draw_ms)}


def variant_name(args) -> str:
    if args.naive:
        return "naive: Line visuals, float32 times"
    if args.no_lod:
        return "index minus origin, visible range, every sample"
    return "index minus origin, visible range, min/max pyramid"


def main() -> None:
    parser = C.parse_args(__doc__.splitlines()[0])
    parser.add_argument("--naive", action="store_true",
                        help="plain Line visuals with float32 times (shows the precision problem)")
    parser.add_argument("--no-lod", action="store_true",
                        help="draw every sample in view, without the min/max pyramid")
    args = parser.parse_args()
    if args.bench:
        # measure the cost of a frame, not the wait for the display's refresh
        fmt = QtGui.QSurfaceFormat.defaultFormat()
        fmt.setSwapInterval(0)
        QtGui.QSurfaceFormat.setDefaultFormat(fmt)
    vapp = vispy.app.use_app("pyside6")
    vapp.create()
    app = QtWidgets.QApplication.instance()
    gpu_before = C.gpu_memory_used_mb()
    channels = C.make_channels(int(args.samples), args.fs, args.channels)
    variant = variant_name(args)
    result = {
        "toolkit": f"VisPy {vispy.__version__}",
        "variant": variant,
        "args": vars(args),
        "memory": {"data_only": C.memory()},
        "gpu_mb_before": gpu_before,
    }
    t0 = time.perf_counter()
    win = TraceWindow(args, channels)
    win.resize(*C.window_size(args))
    win.show()
    while win.draws == 0:
        app.processEvents()
    win.canvas.native.makeCurrent()
    gl.glFinish()
    result["first_frame_s"] = round(time.perf_counter() - t0, 3)
    result["memory"]["first_frame"] = C.memory()
    gpu_first = C.gpu_memory_used_mb()
    if gpu_first is not None and gpu_before is not None:
        result["gpu_mb_first_frame_delta"] = gpu_first - gpu_before
    win.canvas.native.makeCurrent()
    result["environment"] = C.environment({
        "PySide6": QtCore.qVersion(),
        "vispy": vispy.__version__,
        "gl_renderer": gl.glGetParameter(gl.GL_RENDERER),
        "gl_version": gl.glGetParameter(gl.GL_VERSION),
        "device_pixel_ratio": win.devicePixelRatioF(),
        "refresh_hz": win.screen().refreshRate(),
        "plot_width_px": int(win.views[0].size[0]),
    })
    if args.bench:
        tag = "vispy-naive" if args.naive else "vispy-no-lod" if args.no_lod else "vispy"
        QtCore.QTimer.singleShot(200, lambda: C.run_bench(win, args, result, tag))
    else:
        print(f"first frame after {result['first_frame_s']:.2f} s; memory {result['memory']}")
    app.exec()


if __name__ == "__main__":
    main()
