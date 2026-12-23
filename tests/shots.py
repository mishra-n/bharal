"""Pictures of the real window, drawn offscreen on a copy of the test mask:  python tests/shots.py OUTFOLDER"""
import os
import shutil
import sys
import tempfile
import time

os.environ["QT_QPA_PLATFORM"] = "offscreen"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bharal.qt import QtCore, QtGui, QtWidgets, Qt          # noqa: E402
from bharal.window import Window                           # noqa: E402

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
app = QtWidgets.QApplication([])
app.setStyle("Fusion")
tmp = tempfile.mkdtemp()
T = os.path.join(ROOT, "test_masks")
os.symlink(T + "/0028ie5", tmp + "/0028ie5")
shutil.copytree(T + "/0028ie5_spec1D", tmp + "/0028ie5_spec1D")
for f in os.listdir(T + "/results"):
    shutil.copy(T + "/results/" + f, tmp + "/0028ie5_spec1D")


def key(w, k):
    code = {"Space": Qt.Key.Key_Space, "Down": Qt.Key.Key_Down, "Up": Qt.Key.Key_Up}.get(k, 0)
    w.keyPressEvent(QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, code, Qt.KeyboardModifier.NoModifier, "" if code else k))


def shot(w, name):
    for dark, end in ((False, ""), (True, "_dark")):
        w.set_dark(dark)
        app.processEvents()
        w.grab().save(os.path.join(out, name + end + ".png"))
    w.set_dark(False)


w = Window(dark=False)
w.resize(1500, 950)
w.show()
assert w.open_mask(tmp + "/0028ie5"), w.statusBar().currentMessage()
shot(w, "1_opened")
t = []
for _ in range(30):
    a = time.perf_counter()
    key(w, "n")
    app.processEvents()
    t.append(time.perf_counter() - a)
print("next object: median %.0f ms, slowest %.0f ms" % (1000 * sorted(t)[15], 1000 * max(t)))
w.go(4)
for _ in range(6):
    key(w, "Space")
shot(w, "2_confirming")
w.go(3)
w.go(19)
key(w, "Down")
shot(w, "3_looking_at_candidate")
key(w, "M")
key(w, "r")
shot(w, "4_fit_by_hand")
w.resize(1280, 760)
shot(w, "5_laptop_size")

# a mask somebody has already redshifted with the old GUI
folder = tmp + "/0028ie5_spec1D/"
w.close()
shutil.copy(T + "/0028ie5_reviewed_objects.fits", folder + "0028ie5_objects.fits")
for f in os.listdir(T + "/reviewed_fits"):
    shutil.copy(T + "/reviewed_fits/" + f, folder)
w = Window(dark=False)
w.resize(1500, 950)
w.show()
assert w.open_mask(tmp + "/0028ie5")
i = next(i for i in range(len(w.session.mask)) if "z" in (w.session.differs(i) or []))
w.go(i)
w.filter.setCurrentIndex(5)
shot(w, "6_already_redshifted")
key(w, "Down")
shot(w, "7_the_automatic_one")
for i in range(len(w.session.mask)):
    if w.session.differs(i):
        print(w.model.index(i, 0).data(), w.session.differs(i), w.model.index(i, 7).data(Qt.ItemDataRole.ToolTipRole).replace("\n", " | "), "| conf", w.model.index(i, 4).data())
shutil.rmtree(tmp)
