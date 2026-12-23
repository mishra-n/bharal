"""The one place that chooses the Qt binding: PySide6 or PyQt6, whichever is installed."""
import os

if "PYQTGRAPH_QT_LIB" not in os.environ:
    for name in ("PySide6", "PyQt6"):
        try:
            __import__(name + ".QtWidgets")
            os.environ["PYQTGRAPH_QT_LIB"] = name
            break
        except ImportError:
            continue
import pyqtgraph as pg                                   # noqa: E402
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets        # noqa: E402

Qt = QtCore.Qt
Signal = getattr(QtCore, "Signal", None) or QtCore.pyqtSignal
pg.setConfigOptions(imageAxisOrder="row-major", antialias=False)
