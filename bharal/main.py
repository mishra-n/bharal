"""Command line:  bharal -m MASKNAME   from the folder that holds MASKNAME/ and/or MASKNAME_spec1D/, as with the old GUI."""
import argparse
import signal
import sys


def main(argv=None):
    p = argparse.ArgumentParser(prog="bharal", description="Review and correct the redshifts of a slit mask.")
    p.add_argument("mask", nargs="?", help="mask name or folder (same as -m)")
    p.add_argument("-m", dest="name", metavar="MASKNAME", help="mask to open; without it the window opens empty")
    p.add_argument("-v", dest="version", default="carpy", choices=["carpy", "cosmos"], help="format of the reduced mask")
    p.add_argument("-xsize", type=int, default=1500, help="window width")
    p.add_argument("-ysize", type=int, default=950, help="window height")
    p.add_argument("--theme", choices=["light", "dark"], help="default: as the system")
    a = p.parse_args(argv)

    from . import APP_NAME, theme
    from .qt import QtGui, QtWidgets
    from .window import Window
    app = QtWidgets.QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setApplicationName(APP_NAME)
    app.setWindowIcon(QtGui.QIcon(theme.picture("icon")))
    signal.signal(signal.SIGINT, signal.SIG_DFL)                 # Ctrl-C in the terminal ends the program
    w = Window(dark=None if a.theme is None else a.theme == "dark", version=a.version)
    room = app.primaryScreen().availableGeometry()
    w.resize(min(a.xsize, room.width()), min(a.ysize, room.height() - 30))               # 30 for the title bar
    w.show()
    path = a.name or a.mask
    if path and not w.open_mask(path):
        print(w.statusBar().currentMessage(), file=sys.stderr)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
