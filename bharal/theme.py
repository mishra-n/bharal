"""Colours, sizes and the style sheet, light and dark. Widgets that paint themselves read C at paint time."""
import os
import re

from .qt import QtGui, QtWidgets

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

LIGHT = dict(
    name="light", window="#F6F7F9", panel="#FFFFFF", raised="#FFFFFF", hover="#F0F2F6", border="#DFE3EA", text="#1B1F27", muted="#6C7480",
    faint="#A9B0BB", accent="#2563EB", accent_soft="#E8EFFE", on_accent="#FFFFFF", cap="#EEF0F4", cap_edge="#D3D8E0",
    flux="#262B34", flux_masked="#C6CBD4", error="#9FB4B8", raw="#B9A58A",
    emission="#0B8F7E", absorption="#B4476F", quasar="#7A5BD0", sky="#A9B0BB",
    good="#1F9D55", single="#C98A0A", none="#7B8494", bad="#D14343")
DARK = dict(
    name="dark", window="#000000", panel="#000000", raised="#0E1014", hover="#1C2028", border="#2A2F39", text="#F0F2F6", muted="#AEB6C4",
    faint="#5D6675", accent="#6EA8FE", accent_soft="#22314D", on_accent="#0E1420", cap="#1E222A", cap_edge="#3D4452",
    flux="#D5DAE3", flux_masked="#4A515E", error="#4F6E74", raw="#7C6C54",
    emission="#3CC7B2", absorption="#EC83A8", quasar="#A992F0", sky="#5D6675",
    good="#45C07B", single="#E5B143", none="#8E97A7", bad="#EE7070")
C = dict(LIGHT)
FONTS = ("NewCM10-Book.otf", "NewCM10-Bold.otf")                 # New Computer Modern, LaTeX's font; () for the system's font
SCALE = 1.12                                                     # its letters are smaller than a system font's at the same size
_family = None                                                   # not loaded yet; "" if it cannot be


def picture(name):
    return os.path.join(DATA, name + ".png")


def color(name, alpha=255):
    c = QtGui.QColor(C.get(name, name))
    c.setAlpha(alpha)
    return c


def flag_color(q):
    return color({2: "good", 1: "single", 0: "none"}.get(int(q), "bad"))


def system_is_dark():
    try:
        return QtGui.QGuiApplication.styleHints().colorScheme().name == "Dark"
    except AttributeError:                                       # Qt older than 6.5
        p = QtWidgets.QApplication.palette()
        return p.window().color().lightness() < 128


def scaled(size):
    return round(size * SCALE) if _family else size


def load_fonts(app):
    """Before any widget is made: sizes are measured with this font"""
    global _family
    if _family is None:
        numbers = [QtGui.QFontDatabase.addApplicationFont(os.path.join(DATA, name)) for name in FONTS]
        _family = QtGui.QFontDatabase.applicationFontFamilies(numbers[0])[0] if numbers and min(numbers) >= 0 else ""
    if _family and app.font().family() != _family:
        app.setFont(QtGui.QFont(_family))


def font(size=13, weight=None, tabular=False):
    f = QtGui.QFont(QtWidgets.QApplication.font())
    f.setPixelSize(scaled(size))
    if weight:
        f.setWeight(getattr(QtGui.QFont.Weight, weight))
    if tabular:
        try:
            f.setFeature(QtGui.QFont.Tag("tnum"), 1)             # digits of equal width, Qt 6.7 and later
        except (AttributeError, TypeError):
            pass
    return f


def apply(app, dark):
    C.clear()
    C.update(DARK if dark else LIGHT)
    load_fonts(app)
    p = QtGui.QPalette()
    R = QtGui.QPalette.ColorRole
    for role, name in ((R.Window, "window"), (R.Base, "panel"), (R.AlternateBase, "panel"), (R.Button, "raised"), (R.Text, "text"),
                       (R.WindowText, "text"), (R.ButtonText, "text"), (R.Highlight, "accent"), (R.HighlightedText, "on_accent"),
                       (R.ToolTipBase, "raised"), (R.ToolTipText, "text"), (R.PlaceholderText, "faint"), (R.Link, "accent")):
        p.setColor(role, color(name))
    app.setPalette(p)
    images = {k: os.path.join(DATA, "%s_%s.png" % (k, C["name"])).replace(os.sep, "/") for k in ("arrow", "check")}
    app.setStyleSheet(re.sub(r"font-size: (\d+)px", lambda m: "font-size: %dpx" % scaled(int(m.group(1))), SHEET % dict(C, family='font-family: "%s"; ' % _family if _family else "", **images)))


SHEET = """
* { %(family)sfont-size: 13px; }
QMainWindow, QDialog { background: %(window)s; }
QWidget#panel { background: %(panel)s; border: 1px solid %(border)s; border-radius: 10px; }
QLabel { color: %(text)s; background: transparent; }
QLabel[role="muted"] { color: %(muted)s; font-size: 12px; }
QLabel[role="section"] { color: %(muted)s; font-size: 11px; font-weight: 600; }
QLabel[role="big"] { font-size: 26px; font-weight: 600; }
QLabel[role="title"] { font-size: 15px; font-weight: 600; }
QLineEdit { background: %(raised)s; border: 1px solid %(border)s; border-radius: 6px; padding: 5px 8px; color: %(text)s;
            selection-background-color: %(accent)s; }
QLineEdit:focus { border-color: %(accent)s; }
QComboBox { background: %(raised)s; border: 1px solid %(border)s; border-radius: 6px; padding: 4px 8px; color: %(text)s; }
QComboBox:hover { background: %(hover)s; }
QComboBox::drop-down { border: 0; width: 20px; }
QComboBox::down-arrow { image: url("%(arrow)s"); width: 10px; height: 10px; }
QComboBox QAbstractItemView { background: %(raised)s; border: 1px solid %(border)s; selection-background-color: %(accent_soft)s;
                              selection-color: %(text)s; outline: 0; }
QCheckBox { color: %(text)s; spacing: 6px; background: transparent; }
QCheckBox::indicator { width: 14px; height: 14px; border: 1px solid %(cap_edge)s; border-radius: 4px; background: %(raised)s; }
QCheckBox::indicator:hover { border-color: %(accent)s; }
QCheckBox::indicator:checked { background: %(accent)s; border-color: %(accent)s; image: url("%(check)s"); }
QToolButton { background: %(raised)s; border: 1px solid %(border)s; border-radius: 6px; padding: 4px 10px; color: %(text)s; }
QToolButton:hover { background: %(hover)s; }
QTableView { background: %(panel)s; border: 0; gridline-color: transparent; selection-background-color: %(accent_soft)s;
             selection-color: %(text)s; outline: 0; }
QHeaderView::section { background: %(panel)s; color: %(muted)s; border: 0; border-bottom: 1px solid %(border)s; padding: 5px 4px;
                       font-size: 11px; font-weight: 600; }
QScrollBar:vertical { background: transparent; width: 9px; margin: 0; }
QScrollBar::handle:vertical { background: %(cap_edge)s; border-radius: 4px; min-height: 28px; }
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page { background: transparent; height: 0; }
QSplitter::handle { background: transparent; }
QStatusBar { background: %(window)s; color: %(muted)s; }
QStatusBar::item { border: 0; }
QMenuBar { background: %(window)s; color: %(text)s; }
QMenuBar::item:selected { background: %(hover)s; }
QMenu { background: %(raised)s; border: 1px solid %(border)s; padding: 5px; }
QMenu::item { padding: 5px 22px 5px 12px; border-radius: 5px; color: %(text)s; }
QMenu::item:selected { background: %(accent_soft)s; }
QMenu::item:disabled { color: %(faint)s; }
QMenu::separator { height: 1px; background: %(border)s; margin: 5px 6px; }
QToolTip { background: %(raised)s; color: %(text)s; border: 1px solid %(border)s; padding: 5px 7px; }
QProgressBar { background: %(cap)s; border: 0; border-radius: 3px; height: 6px; text-align: center; }
QProgressBar::chunk { background: %(accent)s; border-radius: 3px; }
QSlider::groove:horizontal { height: 4px; background: %(cap_edge)s; border-radius: 2px; }
QSlider::handle:horizontal { background: %(accent)s; width: 12px; height: 12px; margin: -4px 0; border-radius: 6px; }
"""
