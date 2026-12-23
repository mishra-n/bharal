"""The real engine, started by the window on a copy of the test mask, against the stored result:  python tests/run_engine.py"""
import os
import shutil
import sys
import tempfile
import time

os.environ["QT_QPA_PLATFORM"] = "offscreen"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np                                      # noqa: E402
import pandas as pd                                     # noqa: E402
from bharal.qt import QtCore, QtWidgets                      # noqa: E402
from bharal.window import Window                            # noqa: E402

app = QtWidgets.QApplication([])
tmp = tempfile.mkdtemp()
T = os.path.join(ROOT, "test_masks")
os.symlink(T + "/0028ie5", tmp + "/0028ie5")
shutil.copytree(T + "/0028ie5_spec1D", tmp + "/0028ie5_spec1D")
w = Window(dark=False)
w.open_mask(tmp + "/0028ie5")
assert not w.session.mask.auto
t = time.time()
w.auto()
slow, bar = 0, []
while w.process is not None and time.time() - t < 600:
    a = time.time()
    app.processEvents(QtCore.QEventLoop.ProcessEventsFlag.AllEvents, 50)
    slow = max(slow, time.time() - a)
    if w.process is not None and w.progress.maximum() and (not bar or bar[-1][1] != w.progress.value()):
        bar.append((round(time.time() - t), w.progress.value(), w.progress.maximum()))
print("%.0f s; window never blocked for more than %.2f s" % (time.time() - t, slow))
print("bar (second, done, all):", bar)
print(w.statusBar().currentMessage())
if w.session.mask.auto:
    a = pd.read_csv(tmp + "/0028ie5_spec1D/0028ie5_zauto.csv", comment="#").set_index("row")
    b = pd.read_csv(T + "/results/0028ie5_zauto.csv", comment="#").set_index("row").loc[a.index]
    dv = 3e5 * (a.z_auto - b.z_auto).abs() / (1 + b.z_auto)
    print("rows %d; same class %d; first choice within 100 km/s %d; same flag %d; largest change of p_correct %.4f, of prob_none %.4f"
          % (len(a), (a.class_auto == b.class_auto).sum(), (dv < 100).sum(), (a.quality_auto == b.quality_auto).sum(),
             (a.p_correct - b.p_correct).abs().max(), (a.prob_none - b.prob_none).abs().max()))
    odd = (dv >= 100) | (a.quality_auto != b.quality_auto) | (a.class_auto != b.class_auto)
    print(pd.concat([a[odd][["z_auto", "class_auto", "p_correct", "quality_auto"]], b[odd][["z_auto", "class_auto", "p_correct", "quality_auto"]]], axis=1).to_string())
shutil.rmtree(tmp)
