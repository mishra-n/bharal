"""New GUI saves -> old GUI (Sean's original, and the patched fork) opens it, works on it and saves -> new GUI opens that.

    python tests/old_gui_opens.py            (needs the old GUI's Python: OLD_GUI_PYTHON, default the redshifting_pip environment)
"""
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT = os.path.dirname(ROOT)
PY = os.environ.get("OLD_GUI_PYTHON", os.path.expanduser("~/anaconda3/envs/redshifting_pip/bin/python"))

OLD = r'''
import os, runpy, sys
home, folder = sys.argv[1:3]
os.environ.update(QT_QPA_PLATFORM="offscreen", REDSHIFTING=home)
os.chdir(folder); sys.path.insert(0, home)
sys.argv = ["gui", "-m", "0028ie5"]
import pyqtgraph
from PyQt5 import QtWidgets
QtWidgets.QApplication.exec_ = lambda *a: 0
g = runpy.run_path(os.path.join(home, "cubs_redshifting.py"), run_name="__main__")["redshiftgui"]
g.plot_spec1D_current, g.plot_redshift_current = True, False
class K:
    def __init__(s, t): s.t = t
    def text(s): return s.t
    def key(s): return ord(s.t.upper())
t = lambda v: v.decode().strip() if isinstance(v, bytes) else str(v).strip()
def row(i): o = g.objects[i]; return "%d %s %s %.6f %d %s %s" % (o["row"], t(o["id"]), t(o["class"]), o["redshift"], o["quality"], t(o["comment"]), bool(o["extflag"]))
print("ROW", row(0)); print("ROW", row(1)); print("ROW", row(2))
g.keypress_spec1D(K("n"))
print("MODEL", bool(abs(g.spec["model"]).max() > 0), "SCAN", g.redshifted, len(g.redshifts) if g.redshifted else 0, "MASKED", int((g.spec["mask"] == 0).sum()))
g.keypress_spec1D(K("n")); g.keypress_spec1D(K("n"))
g.keypress_spec1D(K("h")); g.keypress_spec1D(K("s"))
g.comment_text.setText("from the old one"); g.updateComment(None)
g.keypress_spec1D(K("n"))
print("COLUMNS", ",".join(g.objects.colnames))
'''


def new_side(folder):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    sys.path[:0] = [ROOT]
    from bharal.qt import QtWidgets
    from bharal.window import Window
    global app
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = Window(dark=False)
    assert w.open_mask(os.path.join(folder, "0028ie5"))
    return w


for name in ("redshifting-master", "redshifting-fork"):
    tmp = tempfile.mkdtemp()
    T = os.path.join(ROOT, "test_masks")
    os.symlink(T + "/0028ie5", tmp + "/0028ie5")
    shutil.copytree(T + "/0028ie5_spec1D", tmp + "/0028ie5_spec1D")
    for f in ("0028ie5_zauto.csv", "0028ie5_zauto_models.fits"):
        shutil.copy(os.path.join(T, "results", f), tmp + "/0028ie5_spec1D")
    w = new_side(tmp)
    w.do("auto")
    w.do("confirm")                                              # row 1
    w.do("automask"), w.do("fit"), w.do("q1")                    # row 2: by hand
    w.comment.setText("two objects")
    w.session.set_extflag(True)
    w.do("next")
    m = w.session.mask
    mine = ["%d %s %s %.6f %d %s %s" % tuple(m.get(i, k) if k != "extflag" else bool(m.get(i, k)) for k in
                                             ("row", "id", "class", "redshift", "quality", "comment", "extflag")) for i in range(3)]
    masked = int((m.load(1).spec["mask"] == 0).sum())
    out = subprocess.run([PY, "-c", OLD, os.path.join(PROJECT, name), tmp], capture_output=True, text=True, timeout=100,
                         env={k: v for k, v in os.environ.items() if k != "PYQTGRAPH_QT_LIB"})
    lines = out.stdout.splitlines()
    rows = [s[4:] for s in lines if s.startswith("ROW")]
    assert rows == mine, (rows, mine, out.stderr[-1500:])
    model = next(s for s in lines if s.startswith("MODEL"))
    assert model == "MODEL True SCAN 1 3080 MASKED %d" % masked, model
    w = new_side(tmp)
    m = w.session.mask
    assert (m.get(3, "class"), m.get(3, "quality"), m.get(3, "comment")) == ("star", 1, "from the old one")
    assert m.reviewed(3) and m.reviewed(0) and not m.reviewed(4)
    assert m.get(0, "quality") == 2 and m.get(1, "comment") == "two objects"
    print("ok  %-20s opens, shows and saves the new GUI's files; the new GUI reads them back; columns %s"
          % (name, next(s for s in lines if s.startswith("COLUMNS"))[8:]))
    shutil.rmtree(tmp)
