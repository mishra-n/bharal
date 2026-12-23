"""The window: puts the session (what is reviewed) and the widgets together."""
import os
import shutil
import time

import numpy as np

from . import APP_NAME, engine, keys, theme
from .objectlist import FILTERS, ObjectFilter, ObjectModel
from .plots import Plots
from .qt import Qt, QtCore, QtGui, QtWidgets
from .session import Session
from .widgets import CLASS_NAMES, CandidateList, FlagDelegate, HintRow, KeyButton, KeyPage

QUALITY = {"q2": 2, "q1": 1, "q0": 0, "qbad": -1}
TINT = {"q2": "good", "q1": "single", "q0": "none", "qbad": "bad"}
WORD = {2: "secure", 1: "single line", 0: "no redshift", -1: "bad data"}
SPECIAL = {"Key_Space": "Space", "Key_Up": "Up", "Key_Down": "Down", "Key_Left": "Left", "Key_Right": "Right", "Key_Return": "Return", "Key_Enter": "Return"}
HINTS = {                                                        # the keys that work at the mouse, most useful first
    "spec": ("", [(["m"], "mask"), (["u"], "unmask"), (["1", "–", "0"], "line here"), (["x", "X"], "zoom λ"), (["y", "Y"], "flux"), (["[", "]"], "pan"),
                  (["↑", "↓"], "candidates"), (["z"], "refit"), (["e", "E", "t", "T"], "set limits")]),
    "chi2": ("", [(["z"], "take this redshift"), (["x", "X"], "zoom z"), (["y", "Y"], "zoom χ²"), (["[", "]"], "pan"), (["↑", "↓"], "candidates")]),
}
HINTS["2d"] = HINTS["spec"]


def label(words, role):
    w = QtWidgets.QLabel(words)
    w.setProperty("role", role)
    return w


class Window(QtWidgets.QMainWindow):
    def __init__(self, dark=None, version="carpy"):
        super().__init__()
        theme.load_fonts(QtWidgets.QApplication.instance())
        self.setWindowTitle(APP_NAME)
        self.version = version
        self.dark = theme.system_is_dark() if dark is None else dark
        self.follow_system = dark is None
        self.session = None
        self.over, self.mouse = "spec", (np.nan, np.nan)
        self.pending = None                                      # (0 or 1, first edge or None) while a range is being masked
        self.process, self.job = None, None
        self.buttons = {}
        self._build()
        self._menus()
        self.setAcceptDrops(True)
        try:
            QtGui.QGuiApplication.styleHints().colorSchemeChanged.connect(self._system_theme)
        except AttributeError:
            pass
        self.set_dark(self.dark)
        self._enable()

    # ================================================================ building
    def button(self, action, **kw):
        b = KeyButton(action, **kw)
        b.clicked.connect(lambda *_: self.do(b.action.id, from_button=True))
        self.buttons.setdefault(b.action.id, []).append(b)
        return b

    def _build(self):
        centre = QtWidgets.QWidget()
        self.setCentralWidget(centre)
        outer = QtWidgets.QVBoxLayout(centre)
        outer.setContentsMargins(12, 10, 12, 4)
        outer.setSpacing(8)

        # top bar
        top = QtWidgets.QHBoxLayout()
        top.setSpacing(8)
        self.name = label("", "title")
        self.about = label("", "muted")
        top.addWidget(self.name)
        top.addWidget(self.about)
        top.addStretch(1)
        self.progress_text = label("", "muted")
        self.progress = QtWidgets.QProgressBar()
        self.progress.setFixedWidth(130)
        self.progress.setTextVisible(False)
        self.cancel = QtWidgets.QToolButton()
        self.cancel.setText("Cancel")
        self.cancel.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.cancel.clicked.connect(self.cancel_job)
        for w in (self.progress_text, self.progress, self.cancel):
            w.hide()
            top.addWidget(w)
        self.left_text = label("", "muted")
        top.addWidget(self.left_text)
        top.addWidget(self.button("auto"))
        top.addWidget(self.button("help", kind="flat"))
        outer.addLayout(top)

        split = QtWidgets.QSplitter()
        split.setHandleWidth(8)
        split.setChildrenCollapsible(False)
        outer.addWidget(split, 1)
        self.split = split
        self.welcome = QtWidgets.QWidget()                       # instead of empty plots, until a mask is open
        v = QtWidgets.QVBoxLayout(self.welcome)
        v.addStretch(2)
        self.logo = QtWidgets.QLabel()
        self.logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v.addWidget(self.logo)
        v.addSpacing(10)
        for w in (label("Open a mask to start", "big"), label("Choose MASKNAME or MASKNAME_spec1D, or drop the folder here.\n"
                                                              "From a terminal:  bharal -m MASKNAME", "muted")):
            w.setAlignment(Qt.AlignmentFlag.AlignCenter)
            v.addWidget(w)
        v.addSpacing(12)
        b = KeyButton(keys.Action("open", (), "Open mask…", "Open a mask: its folder, or its _spec1D folder"), kind="primary")
        b.clicked.connect(lambda: self.ask_open())
        v.addWidget(b, 0, Qt.AlignmentFlag.AlignHCenter)
        v.addStretch(3)
        outer.addWidget(self.welcome, 1)

        # left: the objects
        self.left = self._panel()
        v = QtWidgets.QVBoxLayout(self.left)
        v.setContentsMargins(8, 8, 4, 6)
        v.setSpacing(6)
        row = QtWidgets.QHBoxLayout()
        self.filter = QtWidgets.QComboBox()
        self.filter.addItems(FILTERS)
        self.filter.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.filter.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.filter.currentIndexChanged.connect(self._filter)
        self.search = QtWidgets.QLineEdit()
        self.search.setPlaceholderText("Find")
        self.search.setToolTip("Row, part of an ID, or part of a comment. Enter goes to the first one listed.")
        self.search.setFixedWidth(82)
        self.search.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.search.textChanged.connect(self._filter)
        self.search.returnPressed.connect(self._found)
        row.addWidget(self.filter, 1)
        row.addWidget(self.search)
        v.addLayout(row)
        self.table = QtWidgets.QTableView()
        self.table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setShowGrid(False)
        self.table.setSortingEnabled(True)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(26)
        self.table.horizontalHeader().setHighlightSections(False)
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.table.setItemDelegateForColumn(5, FlagDelegate(self.table))
        self.table.setItemDelegateForColumn(6, FlagDelegate(self.table))
        self.table.clicked.connect(lambda index: self.go(self.proxy.mapToSource(index).row()))
        v.addWidget(self.table, 1)
        split.addWidget(self.left)

        # centre: the plots
        middle = self._panel()
        v = QtWidgets.QVBoxLayout(middle)
        v.setContentsMargins(8, 8, 8, 4)
        v.setSpacing(4)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(self.button("prev"))
        row.addWidget(self.button("next"))
        row.addStretch(1)
        row.addWidget(label("2D contrast", "muted"))
        self.contrast = QtWidgets.QSlider(Qt.Orientation.Horizontal)
        self.contrast.setRange(-20, 20)
        self.contrast.setMinimumWidth(30)
        self.contrast.setMaximumWidth(90)
        self.contrast.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.contrast.setToolTip("Contrast of the 2D spectrum")
        self.contrast.valueChanged.connect(lambda x: self.plots.set_contrast(10 ** (x / 20)))
        row.addWidget(self.contrast)
        row.addSpacing(8)
        row.addWidget(label("Smooth", "muted"))
        row.addWidget(self.button("smooth_down", label=""))
        self.smooth_text = label("off", "muted")
        self.smooth_text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.smooth_text.setFixedWidth(26)
        row.addWidget(self.smooth_text)
        row.addWidget(self.button("smooth_up", label=""))
        row.addSpacing(8)
        row.addWidget(self.button("reset"))
        v.addLayout(row)
        self.plots = Plots()
        self.plots.moved.connect(self._moved)
        self.plots.pressed.connect(self._pressed)
        self.plots.menu.connect(self._line_menu)
        v.addWidget(self.plots, 1)
        row = QtWidgets.QHBoxLayout()
        self.hints = HintRow()
        self.position = label("", "muted")
        self.position.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(self.hints, 1)
        row.addWidget(self.position)
        v.addLayout(row)
        split.addWidget(middle)

        # right: candidates and grading
        self.right = self._panel()
        v = QtWidgets.QVBoxLayout(self.right)
        v.setContentsMargins(12, 8, 12, 10)
        v.setSpacing(6)
        row = QtWidgets.QHBoxLayout()
        self.big_z = label("", "big")
        self.big_class = label("", "muted")
        self.big_state = label("", "muted")
        self.big_state.setAlignment(Qt.AlignmentFlag.AlignRight)
        row.addWidget(self.big_z)
        row.addWidget(self.big_class, 0, Qt.AlignmentFlag.AlignBottom)
        row.addStretch(1)
        row.addWidget(self.big_state, 0, Qt.AlignmentFlag.AlignBottom)
        v.addLayout(row)
        self.candidates = CandidateList()
        self.candidates.picked.connect(self._pick)
        self.candidates.taken.connect(self._take)
        v.addWidget(self.candidates)
        self.confirm = self.button("confirm", kind="primary")
        v.addWidget(self.confirm)
        v.addSpacing(4)
        self._group(v, "QUALITY", [[self.button(q, checkable=True, tint=TINT[q]) for q in ("q2", "q1")],
                                   [self.button(q, checkable=True, tint=TINT[q]) for q in ("q0", "qbad")]])
        self._group(v, "CLASS", [[self.button(c, checkable=True, kind="soft") for c in ("galaxy", "star")], [self.button(c, checkable=True, kind="soft") for c in ("quasar", "hizgal")]])
        self.line_button = QtWidgets.QPushButton()
        self._group(v, "FIT BY HAND", [[self.button("fit"), self.button("fit_local")], [self.button("mask", checkable=True, kind="soft"), self.button("unmask", checkable=True, kind="soft")],
                                       [self.button("automask"), self._lines_button()]])
        v.addSpacing(2)
        self.extflag = QtWidgets.QCheckBox("Bad extraction")
        self.extflag.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.extflag.setToolTip("The extraction is wrong, or there are two objects")
        self.extflag.clicked.connect(self._extflag)
        v.addWidget(self.extflag)
        self.comment = QtWidgets.QLineEdit()
        self.comment.setPlaceholderText("Comment")
        self.comment.setMaxLength(100)
        self.comment.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.comment.editingFinished.connect(self._comment)
        self.comment.returnPressed.connect(lambda: self.setFocus())
        v.addWidget(self.comment)
        v.addStretch(1)
        split.addWidget(self.right)

        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setStretchFactor(2, 0)
        self.left.setMinimumWidth(310)
        self.right.setMinimumWidth(312)
        split.setSizes([392, 900, 324])
        self.left.installEventFilter(self)
        self.statusBar().setSizeGripEnabled(False)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._hint()

    def _panel(self):
        w = QtWidgets.QWidget()
        w.setObjectName("panel")
        w.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        return w

    def _group(self, layout, title, rows):
        layout.addWidget(label(title, "section"))
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(6)
        for r, row in enumerate(rows):
            for c, w in enumerate(row):
                grid.addWidget(w, r, c)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        layout.addLayout(grid)
        layout.addSpacing(2)

    def _lines_button(self):
        a = keys.Action("line_menu", ("1",), "From a line", "Put the mouse on a line and press its key: 1 is Hα, 2 [O III] 5008 ... "
                        "This button lists all of them; after choosing one here, click on the line", cap="1–0")
        self.line_button = KeyButton(a)
        self.line_button.clicked.connect(lambda: self._line_menu(self.line_button.mapToGlobal(QtCore.QPoint(0, self.line_button.height())), wait=True))
        return self.line_button

    def _menus(self):
        bar = self.menuBar()

        def entry(menu, words, run, shortcut=None, check=None):
            act = QtGui.QAction(words, self)
            if shortcut:
                act.setShortcut(shortcut)
            if check is not None:
                act.setCheckable(True)
                act.setChecked(check)
                act.toggled.connect(run)
            else:
                act.triggered.connect(lambda *_: run())
            menu.addAction(act)
            return act

        def do(menu, *ids):
            for i in ids:
                a = keys.BY_ID[i]
                act = entry(menu, "%s\t%s" % (a.label, a.keycap), lambda i=i: self.do(i))
                act.setToolTip(a.tip)

        m = bar.addMenu("File")
        entry(m, "Open mask…", self.ask_open, QtGui.QKeySequence.StandardKey.Open)
        do(m, "save")
        m.addSeparator()
        entry(m, "Quit", self.close, QtGui.QKeySequence.StandardKey.Quit)
        m = bar.addMenu("Edit")
        entry(m, "Undo", self.undo, QtGui.QKeySequence.StandardKey.Undo)
        m = bar.addMenu("Object")
        do(m, "next", "prev", "next10", "prev10", "least")
        m.addSeparator()
        do(m, "q2", "q1", "q0", "qbad")
        m.addSeparator()
        do(m, "galaxy", "star", "quasar", "hizgal")
        m = bar.addMenu("Redshift")
        do(m, "auto")
        entry(m, "Run the engine again", lambda: self.run_engine())
        m.addSeparator()
        do(m, "confirm", "cand_down", "cand_up", "cand_next", "cand_prev")
        m.addSeparator()
        do(m, "fit", "fit_local", "fit_all")
        m.addSeparator()
        do(m, *keys.DZ)
        m = bar.addMenu("Mask pixels")
        do(m, "mask", "unmask", "automask", "automask2")
        m = bar.addMenu("View")
        do(m, "reset", "smooth_up", "smooth_down", "pan_ll", "pan_rr")
        m.addSeparator()
        entry(m, "Line names", lambda on: self._show("show_lines", on), check=True)
        entry(m, "Extraction in 2D", lambda on: self._show("show_trace", on), check=True)
        entry(m, "Raw counts", lambda on: self._show("show_raw", on), check=False)
        entry(m, "Keys under the plots", lambda on: self.hints.setVisible(on), check=True)
        m.addSeparator()
        entry(m, "Object list", self.left.setVisible, check=True)
        entry(m, "Candidates and grading", self.right.setVisible, check=True)
        entry(m, "Light / dark", self._toggle_theme, "Ctrl+D")
        m = bar.addMenu("Help")
        do(m, "help")

    # ================================================================ look
    def set_dark(self, dark):
        self.dark = dark
        theme.apply(QtWidgets.QApplication.instance(), dark)
        logo = QtGui.QPixmap(theme.picture("logo_" + theme.C["name"]))
        logo.setDevicePixelRatio(logo.width() / 128)
        self.logo.setPixmap(logo)
        self.plots.restyle()
        for w in self.findChildren(QtWidgets.QWidget):
            w.update()

    def _toggle_theme(self):
        self.follow_system = False
        self.set_dark(not self.dark)

    def _system_theme(self, *_):
        if self.follow_system and theme.system_is_dark() != self.dark:
            self.set_dark(theme.system_is_dark())

    def _show(self, name, on):
        setattr(self.plots, name, on)
        self.plots.draw_flux()
        self.plots.draw_trace()
        self._draw_marks()

    def say(self, words, seconds=8):
        self.statusBar().showMessage(words, int(seconds * 1000))

    # ================================================================ opening
    def ask_open(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Open a mask: its folder, or its _spec1D folder")
        if path:
            self.open_mask(path)

    def open_mask(self, path):
        if self.job:
            self.say("Something is still running for this mask: cancel it first")
            return False
        try:
            session = Session(path, self.version)
        except Exception as error:
            self.say("Could not open %s: %s" % (path, error), 30)
            return False
        self.leave()
        self.session = session
        m = session.mask
        self.plots.smoothing = 1
        self.model = ObjectModel(session)
        self.proxy = ObjectFilter(session)
        self.proxy.setSourceModel(self.model)
        self.filter.setCurrentIndex(0)
        self.search.clear()
        self.table.setModel(self.proxy)
        self.table.sortByColumn(0, Qt.SortOrder.AscendingOrder)
        for k, w in enumerate((42, 78, 40, 58, 40, 36, 32, 42)):
            self.table.setColumnWidth(k, w)
        self._fit_columns()
        self.name.setText(m.name)
        self.setWindowTitle("%s – %s" % (m.name, APP_NAME))
        self._enable()
        words = "Opened %s: %d objects" % (m.name, len(m))
        if m.made:
            words = "Made %s_spec1D: %d objects" % (m.name, len(m)) + (", %d without a spectrum" % len(m.missing) if m.missing else "")
        words += "; automatic redshifts for %d" % len(m.auto) if m.auto else "; no automatic redshifts yet (R)"
        if m.auto.dropped:
            words += "; %d automatic rows do not match this mask and are ignored" % len(m.auto.dropped)
        words += "." + self._compared()
        first = next((i for i in range(len(m)) if m.has_spectrum(i)), None)
        if first is None:
            self.say("No spectra in %s" % m.folder, 30)
            return False
        self.go(first)
        self.say(words, 15)
        return True

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.open_mask(e.mimeData().urls()[0].toLocalFile())

    # ================================================================ moving
    def leave(self):
        """Before showing something else: keep the comment, drop a half-made mask range"""
        if self.session is not None and self.session.i is not None:
            self._comment()
        self._end_range()

    def go(self, i):
        if self.session is None or i is None:
            return
        self.leave()
        s = self.session
        old = s.i
        s.open(i)
        self.plots.set_object(s.s)
        self.refresh()
        if old is not None and self.proxy.which:
            self.proxy.refresh()
        index = self.proxy.mapFromSource(self.model.index(i, 0))
        if index.isValid():
            self.table.selectRow(index.row())
            self.table.scrollTo(index, QtWidgets.QAbstractItemView.ScrollHint.EnsureVisible)
        else:
            self.table.clearSelection()

    def step(self, n):
        """n objects on in the list as it is sorted and filtered; goes round at the ends, as before; skips rows without files"""
        s, count = self.session, self.proxy.rowCount()
        if not count:
            return
        here = self.proxy.mapFromSource(self.model.index(s.i, 0))
        r = here.row() if here.isValid() else -1
        r += n
        r = 0 if r >= count else count - 1 if r < 0 else r
        for _ in range(count):
            i = self.proxy.mapToSource(self.proxy.index(r, 0)).row()
            if s.mask.has_spectrum(i):
                break
            r = (r + (1 if n > 0 else -1)) % count
        if i == s.i and count == 1 and self.proxy.which:
            self.say("Nothing else in this list")
        self.go(i)

    def _filter(self, *_):
        if self.session is not None:
            self.proxy.which, self.proxy.words = self.filter.currentIndex(), self.search.text().strip().lower()
            self.proxy.refresh()

    def _found(self):
        if self.session is not None and self.proxy.rowCount():
            self.go(self.proxy.mapToSource(self.proxy.index(0, 0)).row())
        self.setFocus()

    # ================================================================ drawing
    def refresh(self):
        """Everything that depends on the redshift, the class or the grade of this object"""
        s, m = self.session, self.session.mask
        i = s.i
        self.about.setText("%d of %d    ID %s%s" % (m.get(i, "row"), len(m), m.get(i, "id"), "    alignment box" if m.alignbox(i) else ""))
        left = s.left()
        self.left_text.setText("%d left to review" % left if left else "all reviewed")
        rows, none, shown, held = s.rows()
        self.candidates.set(rows, none, shown, held)
        blank = shown < 0 and not s.has_z(i)
        self.big_z.setText("–" if blank else "%.5f" % s.z)
        self.big_class.setText("" if blank else CLASS_NAMES.get(s.cls, s.cls))
        self.big_state.setText("" if blank else "preview, not saved" if s.previewing else {"auto": "automatic", "auto-alt": "other candidate", "human": "yours"}
                               .get(m.get(i, "z_source"), "") + self._agreement(i))
        e = m.auto.entry(i)
        can = s.can_confirm()
        self.confirm.setEnabled(can)
        self.confirm.setText("Confirm %d and next" % e["quality_auto"] if can else "Confirm and next")
        q = int(m.get(i, "quality")) if m.reviewed(i) else None
        for name, value in QUALITY.items():
            for b in self.buttons[name]:
                b.setChecked(q == value)
        for name in ("galaxy", "star", "quasar", "hizgal"):
            for b in self.buttons[name]:
                b.setChecked(not blank and s.cls == name or blank and m.get(i, "class") == name)
        self.extflag.setChecked(bool(m.get(i, "extflag")))
        words = m.get(i, "comment")
        self.comment.setText("" if words == "none" else words)
        self.comment.setCursorPosition(0)
        self.plots.set_model(s.model)
        self.plots.set_scan(s.s.scan if s.s else None, [(r["z"], "") for r in rows], s.z)
        self._draw_marks()
        self.model.changed(i)

    def _agreement(self, i):
        d = self.session.differs(i)
        return "" if d is None else ", differs" if d else ", agrees" if self.session.mask.get(i, "quality") > 0 else ""

    def _compared(self):
        both, differ = self.session.compared()
        return " %d of %d reviewed objects differ from the automatic result%s." % (differ, both, ": see “%s” above the list" % FILTERS[5] if differ else "") if both else ""

    def _draw_marks(self):
        if self.session is None or self.session.i is None:
            return
        rows = self.session.rows()[0]
        self.plots.set_marks([(r["z"], "yours" if r["own"] else str(r["k"] + 1)) for r in rows], self.session.z)
        self._place()

    def _enable(self):
        on = self.session is not None
        for group in self.buttons.values():
            for b in group:
                b.setEnabled(on or b.action.id == "help")
        for w in (self.filter, self.search, self.contrast, self.extflag, self.comment, self.line_button):
            w.setEnabled(on)
        self.split.setVisible(on)
        self.welcome.setVisible(not on)
        self.name.setVisible(on)

    # ================================================================ keys and buttons
    def keyPressEvent(self, e):
        M = Qt.KeyboardModifier
        if e.modifiers() & (M.ControlModifier | M.MetaModifier | M.AltModifier):
            return super().keyPressEvent(e)
        code = e.key()
        name = next((v for k, v in SPECIAL.items() if code == getattr(Qt.Key, k)), None)
        if code == Qt.Key.Key_Escape:
            self._end_range()
            return
        a = keys.find(name or e.text(), "chi2" if self.over == "chi2" else "spec") if (name or e.text()) else None
        if a is None:
            return super().keyPressEvent(e)
        for b in self.buttons.get(a.id, []):
            b.flash()
        self.do(a.id)

    def do(self, name, from_button=False):
        """Run one action of keys.py"""
        s = self.session
        if name == "help":
            KeyPage(self).exec()
            return
        if s is None or s.i is None:
            self.say("Open a mask first (File, Open mask…)")
            return
        if s.mask.changed_on_disk() and name not in ("next", "prev", "next10", "prev10", "cand_up", "cand_down", "reset") and not self._reread():
            return
        x, y = self.mouse
        over = "chi2" if self.over == "chi2" else "spec"
        if s.s is None and name not in ("next", "prev", "next10", "prev10", "least", "auto", "save"):
            self.say("This object has no spectrum file")
            return
        if name in ("next", "prev", "next10", "prev10"):
            self.step({"next": 1, "prev": -1, "next10": 10, "prev10": -10}[name])
        elif name == "least":
            j = s.least_confident()
            self.say("No other unreviewed object with an automatic confidence") if j is None else self.go(j)
        elif name == "auto":
            self.auto()
        elif name == "confirm":
            self._confirm()
        elif name in ("cand_up", "cand_down"):
            s.look_step(1 if name == "cand_down" else -1)
            self.refresh()
        elif name in ("cand_next", "cand_prev"):
            if s.use_step(1 if name == "cand_next" else -1):
                self.refresh()
            else:
                self.say("No automatic candidates for this object")
        elif name in QUALITY:
            s.set_quality(QUALITY[name])
            self.refresh()
            self.say("Row %d: z = %.5f, quality %d (%s), saved" % (s.mask.get(s.i, "row"), s.z, QUALITY[name], WORD[QUALITY[name]]))
        elif name in ("galaxy", "star", "quasar", "hizgal"):
            s.set_class(name)
            self.refresh()
        elif name in ("fit", "fit_local"):
            self._fit(name == "fit_local")
        elif name == "fit_all":
            self.fit_whole_mask()
        elif name == "z_here":
            s.set_z(x)
            self.refresh()
        elif name == "z_refit":
            s.set_z(s.z)
            self.refresh()
        elif name in keys.DZ:
            s.set_z(s.z + keys.DZ[name])
            self.refresh()
        elif name in keys.LINE_WAVE:
            if np.isfinite(x):
                s.set_z(x / keys.LINE_WAVE[name] - 1.0)
                self.refresh()
                self.say("%s at %.1f Å: z = %.5f. Press l to fit close to it" % (keys.BY_ID[name].label, x, s.z))
        elif name in ("mask", "unmask"):
            self._range(1 if name == "unmask" else 0, None if from_button else x)
        elif name == "automask":
            s.automask()
            self._masked()
        elif name == "automask2":
            self._masked() if s.automask2d() else self.say("This object has no 2D spectrum")
        elif name == "reset":
            self.plots.full_view(over)
        elif name in ("smooth_up", "smooth_down"):
            n = self.plots.smoothing + (2 if name == "smooth_up" else -2)
            self.plots.smoothing = 5 if n == 3 and name == "smooth_up" else max(n, 1) if n >= 5 else 1
            self.smooth_text.setText("off" if self.plots.smoothing == 1 else str(self.plots.smoothing))
            self.plots.draw_flux()
            self.plots.set_model(s.model)
        elif name.startswith("zoom_"):
            f = 1.5 if name.endswith("out") else 1 / 1.5
            if self.over == "2d":
                y = np.mean(self.plots.one.getViewBox().viewRange()[1])
            self.plots.zoom(over, x, y, *((f, 1) if name[5] == "x" else (1, f)))
        elif name.startswith("pan_"):
            self.plots.pan(over, {"pan_l": -1 / 3, "pan_r": 1 / 3, "pan_ll": -1, "pan_rr": 1}[name])
        elif name.startswith("lim_"):
            if self.over == "spec" or name in ("lim_l", "lim_r"):
                self.plots.limit(name[-1], x, y)
        elif name == "save":
            self._comment()
            s.save()
            self.say("Saved")

    def _confirm(self):
        s = self.session
        q = s.confirm()
        if q is not None:
            self.model.changed(s.i)
            self.say("Row %d: automatic redshift confirmed, quality %d (%s), saved" % (s.mask.get(s.i, "row"), q, WORD[q]))
            self.step(1)
        elif s.mask.reviewed(s.i) or s.mask.alignbox(s.i):
            self.step(1)                                         # already judged, or not a science object: just go on
        else:
            self.say("This is not the automatic first choice: give it a quality with A, S, D or F" if s.mask.auto.entry(s.i) else
                     "No automatic redshift to confirm: give it a quality with A, S, D or F")

    def _pick(self, j):
        self.session.look(j)
        self.refresh()

    def _take(self, j):
        self.session.look(j)
        self.session.use()
        self.refresh()
        self.say("z = %.5f is now on this object. Give it a quality with A, S, D or F" % self.session.z)

    def _fit(self, local):
        s = self.session
        t = time.time()
        z = s.fit(local)
        if z is None:
            self.say("Not enough unmasked pixels to fit")
            return
        self.refresh()
        self.say("Best %s redshift%s: z = %.5f (%.1f s)" % (CLASS_NAMES.get(s.cls, s.cls), " near here" if local else "", z, time.time() - t))

    def undo(self):
        if self.session is None:
            return
        i = self.session.undo()
        if i is None:
            self.say("Nothing to undo")
        else:
            self.go(i)
            self.say("Undone")

    def _comment(self):
        s = self.session
        if s is not None and s.i is not None and self.comment.isEnabled():
            old = s.mask.get(s.i, "comment")
            words = self.comment.text().strip()
            if words != ("" if old == "none" else old):
                s.set_comment(words or "none")
                self.model.changed(s.i)

    def _extflag(self, on):
        self.session.set_extflag(on)

    def _reread(self):
        """Another program changed the objects file: saving would undo its changes, so ask"""
        B = QtWidgets.QMessageBox.StandardButton
        a = QtWidgets.QMessageBox.question(self, APP_NAME, "%s was changed by another program since it was read here.\n\nRead it again? "
                                           "(No keeps what is shown here and overwrites that file.)" % os.path.basename(self.session.mask.objects_file), B.Yes | B.No | B.Cancel)
        if a == B.Yes:
            i = self.session.i
            if self.open_mask(self.session.mask.folder):
                self.go(i)
            return False
        if a == B.No:
            self.session.mask._stamp = self.session.mask._mtime()
            return True
        return False

    # ================================================================ mouse
    def _moved(self, over, x, y):
        if over != self.over:
            self.over = over
            self._hint()
        self.mouse = (x, y)
        self._place()
        if self.pending and self.pending[1] is not None and over != "chi2":
            self.plots.show_band(self.pending[1], x)

    def _place(self):
        x, y = self.mouse
        s = self.session
        if s is None or s.s is None or not np.isfinite(x):
            return
        if self.over == "chi2":
            self.position.setText("z %.4f   χ² %.3f" % (x, y))
        else:
            self.position.setText("%.1f Å   rest %.1f Å%s" % (x, x / (1 + s.z), "   flux %.2f" % y if self.over == "spec" else "   row %.0f" % y))

    def _hint(self):
        if self.pending:
            what = "unmask" if self.pending[0] else "mask"
            self.hints.set("Click or press %s at the %s end of the range to %s" % ("u" if self.pending[0] else "m", "first" if self.pending[1] is None else "other", what),
                           [(["Esc"], "stop")])
        else:
            self.hints.set(*HINTS[self.over])

    def _pressed(self, over, x, y):
        self.setFocus()
        if over == "chi2":
            return
        if self.pending and self.pending[0] in (0, 1):
            self._range(self.pending[0], x)
        elif getattr(self, "waiting_line", None):
            name, self.waiting_line = self.waiting_line, None
            self.mouse, self.over = (x, y), over
            self.do(name)

    def _range(self, value, x):
        """Mask (0) or unmask (1): first call sets one end, the second the other and does it"""
        if x is None or not self.pending or self.pending[0] != value:
            self.pending = (value, None)
        if x is not None:
            if self.pending[1] is None:
                self.pending = (value, x)
                self.plots.show_band(x)
            else:
                a = self.pending[1]
                self._end_range()
                self.session.mask_range(a, x, value)
                self._masked("%s %.0f to %.0f Å" % ("Unmasked" if value else "Masked", min(a, x), max(a, x)))
                return
        for name, v in (("mask", 0), ("unmask", 1)):
            for b in self.buttons[name]:
                b.setChecked(self.pending[0] == v)
        self._hint()

    def _end_range(self):
        self.pending = None
        self.waiting_line = None
        self.plots.show_band()
        for name in ("mask", "unmask"):
            for b in self.buttons[name]:
                b.setChecked(False)
        self._hint()

    def _masked(self, words="Masked"):
        self.plots.draw_flux()
        used = int(self.session.s.spec["mask"].sum())
        self.say("%s; %d of %d pixels in use. Press r to fit all redshifts with this mask" % (words, used, len(self.session.s.spec)))

    def _line_menu(self, where, wait=False):
        """All lines, with their keys. From a right click the wavelength is that of the click, else the next click gives it"""
        if self.session is None or self.session.s is None:
            return
        menu = QtWidgets.QMenu(self)
        for a in keys.LINES:
            act = menu.addAction(a.label + ("\t" + a.cap if a.cap else ""))
            act.triggered.connect(lambda *_, n=a.id: self._wait_line(n) if wait else self.do(n))
        menu.exec(where.toPoint() if hasattr(where, "toPoint") else where)

    def _wait_line(self, name):
        self.waiting_line = name
        self.hints.set("Click on %s in the spectrum" % keys.BY_ID[name].label, [(["Esc"], "stop")])

    # ================================================================ long jobs
    def _start_job(self, words, total=0):
        self.job = dict(start=time.time(), words=words, stop=False)
        self.progress.setRange(0, total)
        self.progress.setValue(0)
        self.progress_text.setText(words)
        for w in (self.progress_text, self.progress, self.cancel):
            w.show()

    def _end_job(self):
        self.job = None
        for w in (self.progress_text, self.progress, self.cancel):
            w.hide()

    def cancel_job(self):
        if self.job:
            self.job["stop"] = True
        if self.process is not None:
            self.process.kill()

    def auto(self):
        """R: use the engine's result for this mask, running the engine first if there is none"""
        if self.session.mask.auto:
            changed = self.session.apply_auto()
            self.plots.set_object(self.session.s)
            self.refresh()
            self.model.changed()
            self.say(("Automatic redshifts put on %d unreviewed objects. No quality was set: confirm them with Space." % len(changed) if len(changed)
                      else "Nothing left to fill in: reviewed objects keep their redshift.") + self._compared(), 20)
        else:
            self.run_engine()

    def run_engine(self):
        if self.session is None or self.job:
            self.say("Something is already running" if self.job else "Open a mask first")
            return
        lack = engine.missing()
        if lack:
            self.say(lack + ". Reviewing and fitting by hand work without it", 30)
            return
        m = self.session.mask
        out = engine.work_folder(m)
        program, args, extra = engine.command(m, out)
        p = QtCore.QProcess(self)
        env = QtCore.QProcessEnvironment.systemEnvironment()
        for k, v in extra.items():
            env.insert(k, v)
        p.setProcessEnvironment(env)
        p.setProcessChannelMode(QtCore.QProcess.ProcessChannelMode.MergedChannels)
        self.engine_output = ""
        p.readyReadStandardOutput.connect(lambda: self._engine_says(p))
        p.finished.connect(lambda *_: self._engine_done(p, m, out))
        p.errorOccurred.connect(lambda error: self._engine_done(p, m, out) if error == QtCore.QProcess.ProcessError.FailedToStart else None)
        self.process = p
        self._start_job("Finding redshifts")
        self.clock = QtCore.QTimer(self)
        self.clock.timeout.connect(self._tick)
        self.clock.start(1000)
        p.start(program, args)
        self.say("The engine is running. You can keep reviewing")

    def _tick(self):
        if self.job:
            t = int(time.time() - self.job["start"])
            done = engine.progress(self.engine_output)
            if done and done[1]:
                self.progress.setRange(0, done[1])
                self.progress.setValue(done[0])
            count = "  %d of %d" % done if done else ""
            self.progress_text.setText("%s%s  %d:%02d" % (self.job["words"], count, t // 60, t % 60))

    def _engine_says(self, p):
        self.engine_output += bytes(p.readAllStandardOutput()).decode(errors="replace")
        if self.process is p:
            self._tick()

    def _engine_done(self, p, m, out):
        if self.process is not p:
            return
        self.process = None
        self.clock.stop()
        stopped = self.job["stop"]
        seconds = time.time() - self.job["start"]
        self._end_job()
        clean = p.exitStatus() == QtCore.QProcess.ExitStatus.NormalExit and p.exitCode() == 0 and p.error() != QtCore.QProcess.ProcessError.FailedToStart
        if stopped or not clean:
            shutil.rmtree(out, ignore_errors=True)
            if stopped:
                self.say("Cancelled; nothing was changed")
            else:
                last = next((t for t in reversed(self.engine_output.splitlines()) if t.strip() and not t.startswith("PROGRESS")), p.errorString())
                self.say("The engine stopped with an error, nothing was changed: %s" % last.strip()[:200], 60)
                print(self.engine_output)
            return
        m.auto.close()
        if not engine.install(m, out):
            self.say("The engine finished but wrote no table", 30)
            return
        m.load_auto()
        if self.session is not None and self.session.mask is m:
            self.auto()
            self.say("Automatic redshifts for %d objects in %.0f s. No quality was set: confirm them with Space." % (len(m.auto), seconds) + self._compared(), 20)

    def fit_whole_mask(self):
        """The old '/': automask and PCA fit for every object without a fit, a review or a redshift of a person's"""
        s = self.session
        todo = [i for i in range(len(s.mask)) if s.needs_fit(i)]
        if self.job or not todo:
            self.say("Something is already running" if self.job else "Every object has a fit, a review or a redshift already")
            return
        B = QtWidgets.QMessageBox.StandardButton
        if QtWidgets.QMessageBox.question(self, APP_NAME, "Automask and PCA fit %d objects that have no fit and no review?\n\n"
                                          "Their redshift becomes the PCA one, also where it is the automatic one now." % len(todo)) != B.Yes:
            return
        here = s.i
        self._start_job("Fitting", len(todo))

        def one():
            if self.session is not s:
                return self._end_job()
            if not todo or self.job["stop"]:
                n = self.progress.value()
                self._end_job()
                self.go(here)
                self.model.changed()
                self.say("PCA fits done for %d objects" % n)
                return
            i = todo.pop(0)
            s.open(i)
            s.cls = s.mask.get(i, "class")
            s.automask()
            s.fit()
            self.progress.setValue(self.progress.value() + 1)
            self.model.changed(i)
            QtCore.QTimer.singleShot(0, one)
        self.setEnabled(True)
        one()

    def eventFilter(self, thing, e):
        if thing is self.left and e.type() == QtCore.QEvent.Type.Resize:
            self._fit_columns()
        return False

    def _fit_columns(self):
        """A narrow list drops the ID column, which is also above the plots, rather than cutting off the last ones"""
        self.table.setColumnHidden(1, self.left.width() < 388)

    def closeEvent(self, e):
        self.leave()
        if self.process is not None:
            self.job["stop"] = True
            self.process.kill()
            self.process.waitForFinished(2000)
        e.accept()
