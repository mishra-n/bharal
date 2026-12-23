"""Widgets that paint themselves: buttons that show their key, the candidate list, the flag chips."""
import html

import numpy as np

from . import keys
from .qt import Qt, QtCore, QtGui, QtWidgets, Signal
from .theme import C, color, flag_color, font

CLASS_NAMES = {"galaxy": "galaxy", "star": "star", "quasar": "quasar", "hizgal": "high-z galaxy"}


def tooltip(a):
    caps = " ".join("<b>%s</b>" % html.escape(k) for k in dict.fromkeys(([a.cap] if a.cap else []) + [k for k in a.keys if len(k) == 1 or not a.cap]))
    return "<p style='white-space:pre'>%s&nbsp;&nbsp;&nbsp;%s</p>" % (html.escape(a.tip), caps)


def draw_cap(p, rect_right, cy, text, on_accent=False, size=11):
    """A small key cap whose right edge is at rect_right; returns its left edge"""
    p.setFont(font(size, "DemiBold"))
    m = p.fontMetrics()
    w, h = max(m.horizontalAdvance(text) + 9, 18), 17
    r = QtCore.QRectF(rect_right - w, cy - h / 2, w, h)
    if on_accent:
        p.setPen(Qt.PenStyle.NoPen)
        c = color("on_accent", 55)
        p.setBrush(c)
    else:
        p.setPen(QtGui.QPen(color("cap_edge"), 1))
        p.setBrush(color("cap"))
    p.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), 4, 4)
    p.setPen(color("on_accent") if on_accent else color("muted"))
    p.drawText(r, Qt.AlignmentFlag.AlignCenter, text)
    return r.left()


class KeyButton(QtWidgets.QAbstractButton):
    """A button with its label on the left and its key on a cap on the right.

    kind: normal, primary (filled), soft (tinted when checked), flat (no edge until the mouse is over it). When checkable, the checked one is
    drawn in `tint` (a colour name of the theme)."""

    def __init__(self, action, kind="normal", checkable=False, tint="accent", label=None, parent=None):
        super().__init__(parent)
        a = keys.BY_ID[action] if isinstance(action, str) else action
        self.action, self.kind, self.tint = a, kind, tint
        self.setText(label if label is not None else a.label)
        self.setToolTip(tooltip(a))
        self.setCheckable(checkable)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.Maximum)
        self._lit = False

    def nextCheckState(self):
        pass                                                     # the window sets the state, not the click

    def flash(self):
        self._lit = True
        self.update()
        QtCore.QTimer.singleShot(140, self._unlit)

    def _unlit(self):
        self._lit = False
        self.update()

    def sizeHint(self):
        w = QtGui.QFontMetrics(font(13, "Medium")).horizontalAdvance(self.text())
        cap = max(QtGui.QFontMetrics(font(11, "DemiBold")).horizontalAdvance(self.action.keycap) + 9, 18) if self.action.keys else 0
        return QtCore.QSize(int(w + cap + (28 if w and cap else 18)), 32)

    def minimumSizeHint(self):                                   # lower on a short screen, never cut in width
        return QtCore.QSize(self.sizeHint().width(), 26)

    def enterEvent(self, e):
        self.update()

    def leaveEvent(self, e):
        self.update()

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        if not self.isEnabled():
            p.setOpacity(0.45)
        r = QtCore.QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        over, filled = self.underMouse() and self.isEnabled(), (self.isChecked() and self.kind != "soft") or self.kind == "primary"
        soft = self.isChecked() and self.kind == "soft"
        if filled:
            bg = color(self.tint if self.isChecked() else "accent")
            if over:
                bg = bg.lighter(108)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(bg)
        else:
            p.setPen(Qt.PenStyle.NoPen if self.kind == "flat" and not over else QtGui.QPen(color("border"), 1))
            p.setBrush(color("hover") if over else Qt.BrushStyle.NoBrush if self.kind == "flat" else color("raised"))
        if soft:
            p.setPen(QtGui.QPen(color(self.tint), 1.2))
            p.setBrush(color("accent_soft"))
        if self.isDown() or self._lit:
            if not filled:
                p.setBrush(color("accent_soft"))
            p.setPen(QtGui.QPen(color("accent"), 1.5))
        p.drawRoundedRect(r, 7, 7)
        right = r.right() - 7
        if self.action.keys:
            right = draw_cap(p, right, r.center().y(), self.action.keycap, on_accent=filled) - 4
        p.setFont(font(13, "Medium"))
        p.setPen(color("on_accent") if filled else color("text"))
        area = QtCore.QRectF(r.left() + 10, r.top(), right - r.left() - 10, r.height())
        p.drawText(area, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                   p.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, int(area.width()) + 1))


def percent(p):
    if not np.isfinite(p):
        return ""
    p = min(max(p, 0.0), 1.0)
    return "<0.1%" if 0 < p < 0.001 else "%.1f%%" % (100 * p) if p < 0.0995 else ">99.9%" if 0.9995 < p < 1 else "%.0f%%" % (100 * p) if p < 0.995 else "%.1f%%" % (100 * p)


def own_words(c):
    """After the class of a person's redshift: the candidate it amounts to, if there is one"""
    return " · yours, same as %d" % c["near"] if c.get("near") else " · yours"


class CandidateList(QtWidgets.QWidget):
    """The candidates of one object, most probable first, with 'none of these' last.

    rows: dict(k, z, cls, prob, own). `shown` is the row drawn on the plots, `used` the one the objects table holds."""
    picked = Signal(int)
    taken = Signal(int)
    ROWS, ROW, LOW = 7, 33, 25                                   # rows, their height, their height on a short screen

    def __init__(self, parent=None):
        super().__init__(parent)
        self.rows, self.none, self.shown, self.used, self._over = [], np.nan, -1, -1, -1
        self.setMouseTracking(True)
        self.setToolTip("Click to look at a candidate, double-click to use it")
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Maximum)

    def sizeHint(self):
        return QtCore.QSize(280, self.ROWS * self.ROW)

    def minimumSizeHint(self):
        return QtCore.QSize(200, self.ROWS * self.LOW)

    def row_height(self):
        return self.height() / self.ROWS

    def set(self, rows, none, shown, used):
        self.rows, self.none, self.shown, self.used = rows, none, shown, used
        self.update()

    def _at(self, e):
        j = int(e.position().y() // self.row_height())
        return j if 0 <= j < len(self.rows) else -1

    def mouseMoveEvent(self, e):
        j = self._at(e)
        self.setCursor(Qt.CursorShape.PointingHandCursor if j >= 0 else Qt.CursorShape.ArrowCursor)
        if j != self._over:
            self._over = j
            self.update()

    def leaveEvent(self, e):
        self._over = -1
        self.update()

    def mousePressEvent(self, e):
        if self._at(e) >= 0 and e.button() == Qt.MouseButton.LeftButton:
            self.picked.emit(self._at(e))

    def mouseDoubleClickEvent(self, e):
        if self._at(e) >= 0:
            self.taken.emit(self._at(e))

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.row_height()
        left, vcenter, right = Qt.AlignmentFlag.AlignLeft, Qt.AlignmentFlag.AlignVCenter, Qt.AlignmentFlag.AlignRight
        if not self.rows:
            p.setPen(color("muted"))
            p.setFont(font(12))
            p.drawText(QtCore.QRectF(2, 4, w - 4, 60), left | Qt.TextFlag.TextWordWrap, "No automatic candidates. Press R for the whole mask, or r to fit this object.")
            return
        pw = 54
        bar0, bar1 = w - pw - 66, w - pw - 6
        for j, c in enumerate(self.rows):
            r = QtCore.QRectF(0.5, j * h + 1.5, w - 1, h - 3)
            shown = j == self.shown
            if shown or j == self._over:
                p.setPen(QtGui.QPen(color("accent"), 1) if shown else Qt.PenStyle.NoPen)
                p.setBrush(color("accent_soft") if shown else color("hover"))
                p.drawRoundedRect(r, 7, 7)
            y = r.center().y()
            p.setFont(font(12, "Medium", True))
            p.setPen(color("muted"))
            p.drawText(QtCore.QRectF(8, r.top(), 18, r.height()), vcenter | left, "·" if c["own"] else str(c["k"] + 1))
            p.setFont(font(14, "DemiBold" if shown else "Medium", True))
            p.setPen(color("text"))
            p.drawText(QtCore.QRectF(26, r.top(), 72, r.height()), vcenter | left, "%.4f" % c["z"])
            p.setFont(font(12))
            p.setPen(color("muted"))
            name = CLASS_NAMES.get(c["cls"], c["cls"] or "?")
            area = QtCore.QRectF(92, r.top(), (w - 98 if c["own"] else bar0 - 98), r.height())
            p.drawText(area, vcenter | left, p.fontMetrics().elidedText(name + (own_words(c) if c["own"] else ""), Qt.TextElideMode.ElideRight, int(area.width())))
            if j == self.used and not c["own"]:                  # tick: this one is in the objects table
                p.setPen(QtGui.QPen(color("accent"), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                p.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(bar0 - 17, y), QtCore.QPointF(bar0 - 13, y + 4), QtCore.QPointF(bar0 - 6, y - 5)]))
            if not c["own"]:
                self._bar(p, bar0, bar1, y, c["prob"], color("accent"))
                p.setPen(color("text"))
                p.setFont(font(12, "Medium", True))
                p.drawText(QtCore.QRectF(w - pw - 4, r.top(), pw - 4, r.height()), vcenter | right, percent(c["prob"]))
        if np.isfinite(self.none):
            r = QtCore.QRectF(0.5, len(self.rows) * h + 1.5, w - 1, h - 3)
            p.setPen(color("muted"))
            p.setFont(font(12))
            p.drawText(QtCore.QRectF(26, r.top(), bar0 - 30, r.height()), vcenter | left, "none of these")
            self._bar(p, bar0, bar1, r.center().y(), self.none, color("muted"))
            p.setFont(font(12, "Medium", True))
            p.setPen(color("muted"))
            p.drawText(QtCore.QRectF(w - pw - 4, r.top(), pw - 4, r.height()), vcenter | right, percent(self.none))

    @staticmethod
    def _bar(p, x0, x1, y, value, c):
        if not np.isfinite(value):
            return
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color("cap_edge"))
        p.drawRoundedRect(QtCore.QRectF(x0, y - 2, x1 - x0, 4), 2, 2)
        if value > 0.004:
            p.setBrush(c)
            p.drawRoundedRect(QtCore.QRectF(x0, y - 2, max((x1 - x0) * min(value, 1), 4), 4), 2, 2)


class FlagDelegate(QtWidgets.QStyledItemDelegate):
    """Quality in the list: a filled dot with its number for a person's, an open ring for the automatic one"""

    def paint(self, p, option, index):
        opt = QtWidgets.QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        opt.text = ""
        opt.widget.style().drawControl(QtWidgets.QStyle.ControlElement.CE_ItemViewItem, opt, p, opt.widget)
        value = index.data(Qt.ItemDataRole.UserRole + 1)
        if value is None:
            return
        q, human = value
        p.save()
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        c, r = flag_color(q), QtCore.QRectF(0, 0, 18, 18)
        r.moveCenter(QtCore.QRectF(option.rect).center())
        p.setPen(Qt.PenStyle.NoPen if human else QtGui.QPen(c, 1.3))
        p.setBrush(c if human else Qt.BrushStyle.NoBrush)
        p.drawEllipse(r)
        p.setFont(font(11, "DemiBold"))
        p.setPen(color("panel") if human else c)
        p.drawText(r, Qt.AlignmentFlag.AlignCenter, "×" if q < 0 else str(q))
        p.restore()


class HintRow(QtWidgets.QWidget):
    """Under the plots: the keys that work where the mouse is, each on a cap with a word"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.items = []
        self.setFixedHeight(24)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)

    def set(self, title, items):
        """items: (keys to show on caps, word)"""
        if (title, items) != self.items:
            self.items = (title, items)
            self.setToolTip("\n".join("%s   %s" % (" ".join(k), w) for k, w in items))
            self.update()

    def paintEvent(self, e):
        if not self.items:
            return
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        x, cy = 4.0, self.height() / 2
        title, items = self.items
        if title:
            p.setFont(font(12, "DemiBold"))
            p.setPen(color("accent"))
            p.drawText(QtCore.QPointF(x, cy + 4), title)
            x += p.fontMetrics().horizontalAdvance(title) + 12
        for caps, word in items:
            p.setFont(font(11, "DemiBold"))
            widths = [max(p.fontMetrics().horizontalAdvance(k) + 9, 18) for k in caps]
            p.setFont(font(12))
            ww = p.fontMetrics().horizontalAdvance(word)
            if x + sum(widths) + 2 * len(widths) + ww + 6 > self.width():
                break
            for k, w in zip(caps, widths):
                draw_cap(p, x + w, cy, k)
                x += w + 2
            p.setFont(font(12))
            p.setPen(color("muted"))
            p.drawText(QtCore.QPointF(x + 3, cy + 4), word)
            x += ww + 13


class KeyPage(QtWidgets.QDialog):
    """All keys, in columns"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Keys")
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(34)
        columns = [QtWidgets.QVBoxLayout() for _ in range(3)]
        heights = [0, 0, 0]
        for title, actions in keys.groups():
            j = heights.index(min(heights))
            head = QtWidgets.QLabel(title)
            head.setProperty("role", "section")
            columns[j].addWidget(head)
            for a in actions:
                b = KeyLine(a)
                columns[j].addWidget(b)
            columns[j].addSpacing(14)
            heights[j] += len(actions) + 2
        for c in columns:
            c.setSpacing(1)
            c.addStretch(1)
            layout.addLayout(c)

    def keyPressEvent(self, e):
        self.close()


class KeyLine(QtWidgets.QWidget):
    def __init__(self, a):
        super().__init__()
        self.a = a
        self.setFixedHeight(22)
        self.setMinimumWidth(352)
        self.setToolTip(html.escape(a.tip))

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        draw_cap(p, 46, self.height() / 2, self.a.keycap)
        p.setFont(font(13))
        p.setPen(color("text"))
        p.drawText(QtCore.QRectF(56, 0, self.width() - 56, self.height()), Qt.AlignmentFlag.AlignVCenter,
                   p.fontMetrics().elidedText(self.a.label if self.a.where != "hint" else self.a.tip.split(" (")[0], Qt.TextElideMode.ElideRight, self.width() - 56))
