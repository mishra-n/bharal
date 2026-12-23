"""Runs without any mask: the window opens, with its font and pictures."""
import os

import pytest

pytest.importorskip("pyqtgraph")
from bharal import APP_NAME, theme                                   # noqa: E402
from bharal.lines import observed                                    # noqa: E402, F401
from bharal.qt import QtGui, QtWidgets                               # noqa: E402
from bharal.window import Window                                     # noqa: E402


def test_opens_empty(tmp_path):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    for dark in (False, True):
        w = Window(dark=dark)
        w.show()
        app.processEvents()
        assert w.windowTitle() == APP_NAME == "bharal"
        assert w.welcome.isVisible() and not w.split.isVisible() and not w.logo.pixmap().isNull()
        assert not w.open_mask(str(tmp_path / "nothere")) and "nothere" in w.statusBar().currentMessage()
        w.close()
    assert app.font().family() == "NewComputerModern"
    for name in ("icon", "logo_light", "logo_dark", "arrow_dark", "check_dark"):
        assert os.path.isfile(theme.picture(name)) and not QtGui.QPixmap(theme.picture(name)).isNull()
