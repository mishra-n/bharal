"""The three plots: chi2 against redshift, the 2D spectrum, the 1D spectrum with the model."""
import numpy as np
from scipy.signal import savgol_filter

from . import lines
from .qt import Qt, QtCore, QtGui, QtWidgets, Signal, pg
from .theme import C, color, font, scaled

LEFT = 58                                                        # width of the left axes, the same for all: wavelengths line up


class Marks(pg.UIGraphicsItem):
    """Vertical marks with names, drawn in screen pixels. A name that would run into another is moved down a row or left out.

    marks: (x, name, colour name, dashed); full: lines over the whole height, else short ticks at both edges"""

    def __init__(self, full=True, rows=3):
        super().__init__()
        self.full, self.rows, self.marks = full, rows, []

    def set(self, marks):
        self.marks = marks
        self.update()

    def paint(self, p, *args):
        if not self.marks:
            return
        t, view = p.transform(), self.getViewBox().viewRect()    # not deviceTransform(): it crashes with PySide6 6.12
        a, b = t.map(view.topLeft()), t.map(view.bottomRight())
        x0, x1, top, bottom = min(a.x(), b.x()), max(a.x(), b.x()), min(a.y(), b.y()), max(a.y(), b.y())
        p.resetTransform()
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, False)
        p.setFont(font(11, "Medium"))
        m, taken = p.fontMetrics(), [[] for _ in range(self.rows)]
        for x, name, tint, dashed in self.marks:
            px = t.map(QtCore.QPointF(x, view.center().y())).x()
            if not x0 <= px <= x1:
                continue
            pen = QtGui.QPen(color(tint, 150 if self.full else 230), 1)
            if dashed:
                pen.setDashPattern([3, 3])
            if self.full and name:                               # names in their own rows at the top, lines only below them
                w = m.horizontalAdvance(name)
                left = min(max(px - w / 2, x0 + 2), x1 - w - 2)
                for r in range(self.rows):
                    if all(left > e + 5 or left + w < s - 5 for s, e in taken[r]):
                        taken[r].append((left, left + w))
                        p.setPen(color(tint))
                        p.drawText(QtCore.QPointF(left, top + 13 + 14 * r), name)
                        break
            if self.full:
                pen.setWidthF(2 if tint == "accent" else 1)
                p.setPen(pen)
                p.drawLine(QtCore.QPointF(px, top + 5 + 14 * self.rows), QtCore.QPointF(px, bottom))
            else:
                pen.setWidth(2)
                p.setPen(pen)
                p.drawLine(QtCore.QPointF(px, top), QtCore.QPointF(px, top + 7))
                p.drawLine(QtCore.QPointF(px, bottom - 7), QtCore.QPointF(px, bottom))


class MaskRug(pg.UIGraphicsItem):
    """Masked wavelengths: a thin line along the bottom edge"""

    def __init__(self):
        super().__init__()
        self.runs = []

    def set(self, wave, mask):
        bad = np.concatenate([[False], np.asarray(mask) <= 0, [False]])
        edge = np.flatnonzero(bad[1:] != bad[:-1])
        self.runs = [(wave[a], wave[b - 1]) for a, b in zip(edge[::2], edge[1::2])]
        self.update()

    def paint(self, p, *args):
        if not self.runs:
            return
        t, view = p.transform(), self.getViewBox().viewRect()
        bottom = max(t.map(view.topLeft()).y(), t.map(view.bottomRight()).y())
        p.resetTransform()
        p.setPen(QtGui.QPen(color("bad", 170), 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap))
        for a, b in self.runs:
            xa, xb = t.map(QtCore.QPointF(a, 0)).x(), t.map(QtCore.QPointF(b, 0)).x()
            p.drawLine(QtCore.QPointF(xa, bottom - 2), QtCore.QPointF(max(xb, xa + 1), bottom - 2))


class Plots(pg.GraphicsLayoutWidget):
    moved = Signal(str, float, float)                            # over 'spec', '2d' or 'chi2', and the position there
    pressed = Signal(str, float, float)
    menu = Signal(object)

    def __init__(self):
        super().__init__()
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.ci.layout.setContentsMargins(6, 6, 14, 4)
        self.ci.layout.setVerticalSpacing(4)
        self.chi2, self.two, self.one = self.addPlot(0, 0), self.addPlot(1, 0), self.addPlot(2, 0)
        for r, (stretch, low) in enumerate(((13, 90), (13, 80), (46, 200))):
            self.ci.layout.setRowStretchFactor(r, stretch)
            self.ci.layout.setRowMinimumHeight(r, low)
        for q in (self.chi2, self.two, self.one):
            q.setMenuEnabled(False)
            q.hideButtons()
            q.getAxis("left").setWidth(LEFT)
            for side in ("top", "right"):
                q.showAxis(side)
                q.getAxis(side).setStyle(showValues=False, tickLength=0)
            q.getAxis("right").setWidth(1)
            q.getAxis("top").setHeight(1)
            for side in ("left", "bottom"):
                q.getAxis(side).setStyle(tickLength=5, tickFont=font(11), maxTickLevel=0)
                q.getAxis(side).enableAutoSIPrefix(False)
        self.two.setXLink(self.one)
        self.two.getAxis("bottom").setStyle(showValues=False)
        self.two.getAxis("bottom").setHeight(1)
        self.two.setMouseEnabled(x=True, y=False)

        self.scan_curve = self.chi2.plot([], [])
        self.z_marks = Marks(rows=1)
        self.chi2.addItem(self.z_marks, ignoreBounds=True)
        self.note = pg.TextItem("", anchor=(0.5, 0.5))
        self.chi2.addItem(self.note, ignoreBounds=True)

        self.image = pg.ImageItem()
        self.two.addItem(self.image)
        self.edges = [self.two.plot([], []) for _ in range(2)]
        self.line_ticks = Marks(full=False)
        self.two.addItem(self.line_ticks, ignoreBounds=True)

        self.all_flux, self.err, self.raw, self.flux, self.model = (self.one.plot([], [], connect="finite") for _ in range(5))
        self.line_marks, self.rug = Marks(), MaskRug()
        for item in (self.line_marks, self.rug):
            self.one.addItem(item, ignoreBounds=True)
        self.line_marks.setZValue(-5)
        self.band = [pg.InfiniteLine(0), pg.InfiniteLine(0)]      # the two ends of a range being masked
        for item in self.band:
            item.setVisible(False)
            self.one.addItem(item, ignoreBounds=True)

        self.lines = lines.load()
        self.show_lines, self.show_trace, self.show_raw = True, True, False
        self.contrast = 1.0
        self.unit, self.power = 1.0, 0
        self.s, self.smoothing = None, 1
        self.scene().sigMouseMoved.connect(self._moved)
        self.scene().sigMouseClicked.connect(self._clicked)
        self.restyle()

    # ---------------------------------------------------------------- look
    def restyle(self):
        self.setBackground(color("panel"))
        for q in (self.chi2, self.two, self.one):
            for side in ("left", "right", "top", "bottom"):
                q.getAxis(side).setPen(pg.mkPen(color("border"), width=1))
                q.getAxis(side).setTextPen(pg.mkPen(color("muted")))
        self._labels()
        self.scan_curve.setPen(pg.mkPen(color("flux"), width=1))
        self.note.setColor(color("faint"))
        self.note.setFont(font(12))
        self.note.fill = pg.mkBrush(color("panel"))
        self.all_flux.setPen(pg.mkPen(color("flux_masked"), width=1))
        self.err.setPen(pg.mkPen(color("error"), width=1))
        self.raw.setPen(pg.mkPen(color("raw"), width=1))
        self.flux.setPen(pg.mkPen(color("flux"), width=1))
        self.model.setPen(pg.mkPen(color("accent"), width=1.6))
        for item in self.band:
            item.setPen(pg.mkPen(color("bad"), width=1.5))
        for item in self.edges:
            item.setPen(pg.mkPen(color("accent", 200), width=1, style=Qt.PenStyle.DashLine))
        a, b = color("panel"), color("text")
        self.image.setLookupTable(np.array([[a.red() + (b.red() - a.red()) * f, a.green() + (b.green() - a.green()) * f, a.blue() + (b.blue() - a.blue()) * f]
                                            for f in np.linspace(0, 1, 256)]).astype(np.uint8))
        for item in (self.z_marks, self.line_marks, self.line_ticks, self.rug):
            item.update()

    def _labels(self):
        style = {"color": C["muted"], "font-size": "%dpx" % scaled(11)}
        self.one.getAxis("left").setLabel("flux (10<sup>%s</sup>)" % str(self.power).replace("-", "−") if self.power else "flux", **style)
        self.one.getAxis("bottom").setLabel("observed wavelength (Å)", **style)
        self.two.getAxis("left").setLabel("slit row", **style)
        self.chi2.getAxis("left").setLabel("χ² / dof", **style)
        self.chi2.getAxis("bottom").setLabel("redshift", **style)

    # ---------------------------------------------------------------- data
    def set_object(self, s):
        """A new object: spectra, extraction, full view"""
        self.s = s
        if s is None:
            for c in (self.all_flux, self.err, self.raw, self.flux, self.model, self.scan_curve, *self.edges):
                c.setData([], [])
            self.image.clear()
            self.set_marks([], None)
            return
        good = self._good()
        f = s.spec["flux"][good] if good.any() else s.spec["flux"]
        top = np.nanpercentile(np.abs(f), 99) if len(f) else 1.0
        self.power = int(np.floor(np.log10(top))) if top > 0 and not 0.01 <= top < 1e4 else 0
        self.unit = 10.0 ** self.power
        self._labels()
        self.draw_flux()
        if s.image is None:
            self.image.clear()
        else:
            w, (ny, nx) = s.wave2d, s.image.shape
            step = (w[-1] - w[0]) / max(nx - 1, 1)
            empty = ~np.isfinite(s.image) | (s.image == 0)       # chip gaps and slit edges: background, not mid-grey
            self.image.setImage(np.where(empty, -1e30, s.image).astype(np.float32), autoLevels=False)
            self.image.setRect(QtCore.QRectF(w[0] - step / 2, -0.5, step * nx, ny))
            self.set_contrast(self.contrast)
            self.two.setYRange(-0.5, ny - 0.5, padding=0)
        self.draw_trace()
        self.full_view()

    def _good(self):
        return (self.s.spec["mask"] > 0) & (self.s.spec["error"] > 0)

    def _smooth(self, y):
        n = self.smoothing
        if n <= 1:
            return y
        ok = np.isfinite(y)
        if ok.sum() <= n:
            return y
        out = np.full(len(y), np.nan)
        out[ok] = savgol_filter(y[ok], n, 2)
        return out

    def draw_flux(self):
        s = self.s
        if s is None:
            return
        w, good = s.spec["wave"], self._good()
        flux = self._smooth(s.spec["flux"]) / self.unit
        self.all_flux.setData(w, np.where(s.spec["error"] > 0, flux, np.nan))
        self.flux.setData(w, np.where(good, flux, np.nan))
        err = self._smooth(s.spec["error"]) / np.sqrt(self.smoothing) / self.unit
        self.err.setData(w, np.where(good, err, np.nan))
        if self.show_raw and "raw" in s.spec.dtype.names and good.any():
            with np.errstate(all="ignore"):
                k = np.nanmedian(np.abs(s.spec["flux"][good])) / np.nanmedian(np.abs(s.spec["raw"][good]))
            self.raw.setData(w, np.where(good, self._smooth(s.spec["raw"]) * k / self.unit, np.nan))
        else:
            self.raw.setData([], [])
        self.rug.set(w, s.spec["mask"])

    def set_model(self, model):
        if model is None or self.s is None:
            self.model.setData([], [])
        else:
            self.model.setData(self.s.spec["wave"], self._smooth(model) / self.unit)

    def draw_trace(self):
        s = self.s
        for item, sign in zip(self.edges, (-1, 1)):
            if s is None or s.trace is None or s.image is None or not self.show_trace:
                item.setData([], [])
            else:
                centre, width = s.trace
                item.setData(s.wave2d, centre + sign * width / 2)

    def set_contrast(self, c):
        self.contrast = c
        if self.s is None or self.s.image is None:
            return
        v = self.s.image[np.isfinite(self.s.image) & (self.s.image != 0)]
        if len(v):
            mid = np.median(v)
            sigma = 1.4826 * np.median(np.abs(v - mid)) or np.std(v) or 1.0
            high = max(5 * sigma, np.percentile(v, 99) - mid)
            self.image.setLevels((mid - 1.5 * sigma / c, mid + high / c))

    # ---------------------------------------------------------------- redshift
    def set_marks(self, candidates, z):
        """Lines at redshift z in both spectra; candidates: (z, text on the chi2 plot)"""
        marks = []
        if self.s is not None and self.show_lines:
            w = self.s.spec["wave"]
            marks = [(x, name, kind, kind != "emission") for x, name, kind in lines.observed(self.lines, z, w[0], w[-1])]
        self.line_marks.set(marks)
        self.line_ticks.set([m for m in marks if m[2] != "sky"])
        here = [(z, next((t for x, t in candidates if abs(x - z) < 1e-6), ""), "accent", False)] if z is not None else []
        self.z_marks.set(here + [(x, t, "muted", True) for x, t in candidates if z is None or abs(x - z) >= 1e-6])

    def set_scan(self, scan, candidates, z):
        """chi2 against redshift; without a fit, the candidates on an empty redshift axis"""
        ok = None if scan is None else np.isfinite(scan["chi2_pdf"])
        have = ok is not None and ok.sum() > 1
        self.chi2.getAxis("left").setStyle(showValues=have)
        if have:
            x, y = scan["z"][ok], scan["chi2_pdf"][ok]
            self.scan_curve.setData(x, y)
            lo, hi = float(y.min()), float(np.percentile(y, 99.5))
            pad = max(hi - lo, 1e-6)
            self.chi2.setYRange(lo - 0.08 * pad, hi + 0.25 * pad, padding=0)
            lim = [x[0], x[-1]] + [z]
            self.note.setText("")
        else:
            self.scan_curve.setData([], [])
            self.chi2.setYRange(0, 1, padding=0)
            lim = [0.0, 1.0] + [q for q, _ in candidates] + [z]
            self.note.setText("no χ² curve yet: press r to fit all redshifts")
        a, b = min(lim), max(lim)
        self.chi2.setXRange(a - 0.02 * (b - a), b + 0.02 * (b - a), padding=0)
        self.note.setPos((a + b) / 2, 0.4)

    # ---------------------------------------------------------------- view
    def full_view(self, which="spec"):
        if self.s is None:
            return
        if which == "chi2":
            self.chi2.autoRange()
            return
        s, good = self.s, self._good()
        f = self._smooth(s.spec["flux"])[good if good.any() else slice(None)] / self.unit
        a, b = np.nanpercentile(f, [0.5, 99.5]) if len(f) else (0, 1)
        a = min(a, 0.0)
        span = max(b - a, 1e-6)
        self.one.setYRange(a - 0.06 * span, b + 0.45 * span, padding=0)      # room for the line names
        self.one.setXRange(s.spec["wave"][0], s.spec["wave"][-1], padding=0)

    def _view(self, over):
        return (self.chi2 if over == "chi2" else self.one).getViewBox()

    def zoom(self, over, x, y, fx, fy):
        """As the old GUI: the view is scaled and centred on the mouse"""
        vb = self._view(over)
        (x0, x1), (y0, y1) = vb.viewRange()
        if fx != 1:
            vb.setXRange(x - (x1 - x0) * fx / 2, x + (x1 - x0) * fx / 2, padding=0)
        if fy != 1:
            vb.setYRange(y - (y1 - y0) * fy / 2, y + (y1 - y0) * fy / 2, padding=0)

    def pan(self, over, part):
        vb = self._view(over)
        x0, x1 = vb.viewRange()[0]
        vb.setXRange(x0 + part * (x1 - x0), x1 + part * (x1 - x0), padding=0)

    def limit(self, side, x, y):
        vb = self.one.getViewBox()
        (x0, x1), (y0, y1) = vb.viewRange()
        if side in "lr":
            vb.setXRange(*((x, x1) if side == "l" else (x0, x)), padding=0)
        else:
            vb.setYRange(*((y0, y) if side == "t" else (y, y1)), padding=0)

    def show_band(self, first=None, second=None):
        for item, x in zip(self.band, (first, second)):
            item.setVisible(x is not None)
            if x is not None:
                item.setPos(x)

    # ---------------------------------------------------------------- mouse
    def _where(self, pos):
        for name, q in (("spec", self.one), ("2d", self.two), ("chi2", self.chi2)):
            if q.sceneBoundingRect().contains(pos):
                v = q.getViewBox().mapSceneToView(pos)
                return name, v.x(), v.y()
        return None

    def _moved(self, pos):
        at = self._where(pos)
        if at:
            self.moved.emit(*at)

    def _clicked(self, e):
        at = self._where(e.scenePos())
        if at is None:
            return
        if e.button() == Qt.MouseButton.RightButton:
            if at[0] != "chi2":
                self.menu.emit(e.screenPos())
        elif e.button() == Qt.MouseButton.LeftButton:
            self.pressed.emit(*at)
