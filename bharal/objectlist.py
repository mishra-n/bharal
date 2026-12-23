"""The list of objects: sortable, filtered, one line each."""
import numpy as np

from .qt import Qt, QtCore
from .session import SAME_KMS, velocity
from .theme import color, flag_color, font

COLUMNS = ("Row", "ID", "Class", "z", "Conf.", "Auto", "You", "Differ")
TIPS = ("Row in the mask", "Object ID", "Class: yours, or the automatic one (grey) while you have not used it",
        "Redshift: yours, or the automatic one (grey) while you have not used it", "Automatic confidence that the first candidate is right",
        "Automatic quality flag", "Your quality flag",
        "What your review and the automatic result differ in: z (more than %.0f km/s), class or quality flag" % SAME_KMS)
FILTERS = ("All objects", "To review", "To review: automatic 2", "To review: automatic 1 and 0", "Reviewed", "Yours and automatic differ")
SHORT = {"galaxy": "gal", "star": "star", "quasar": "qso", "hizgal": "hi-z"}
Role = Qt.ItemDataRole


class ObjectModel(QtCore.QAbstractTableModel):
    def __init__(self, session):
        super().__init__()
        self.session = session

    def rowCount(self, parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(self.session.mask)

    def columnCount(self, parent=QtCore.QModelIndex()):
        return len(COLUMNS)

    def headerData(self, k, side, role=Role.DisplayRole):
        if side == Qt.Orientation.Horizontal:
            if role == Role.DisplayRole:
                return COLUMNS[k]
            if role == Role.ToolTipRole:
                return TIPS[k] + ". Click to sort."
            if role == Role.TextAlignmentRole:
                return self.align(k)
        return None

    @staticmethod
    def align(k):
        A = Qt.AlignmentFlag
        return A.AlignVCenter | (A.AlignRight if k in (0, 3, 4) else A.AlignHCenter if k in (5, 6) else A.AlignLeft)

    def values(self, i):
        """z and class as listed (the table's, else the first candidate), and whether they are only the automatic ones"""
        s, m = self.session, self.session.mask
        e = m.auto.entry(i)
        if s.has_z(i) or e is None:
            return float(m.get(i, "redshift")), m.get(i, "class"), not s.has_z(i)
        return e["choices"][0][0], e["choices"][0][1] or m.get(i, "class"), True

    def data(self, index, role=Role.DisplayRole):
        i, k = index.row(), index.column()
        m = self.session.mask
        e = m.auto.entry(i)
        if role in (Role.DisplayRole, Role.UserRole, Role.ForegroundRole):
            z, cls, only_auto = self.values(i)
            if k == 7:
                d = self.session.differs(i)
                if role == Role.ForegroundRole:
                    return flag_color(1)
                return (d[0] if d else "") if role == Role.DisplayRole else -1 if d is None else sum({"z": 4, "class": 2, "flag": 1}[x] for x in d)
            if role == Role.ForegroundRole:
                return color("muted") if (k in (2, 3) and only_auto) or k in (0, 1, 4) or m.alignbox(i) else color("text")
            show = role == Role.DisplayRole
            if k == 0:
                return int(m.get(i, "row"))
            if k == 1:
                return m.get(i, "id")
            if k == 2:
                return ("box" if m.alignbox(i) else SHORT.get(cls, cls)) if show else cls
            if k == 3:
                return ("" if only_auto and e is None else "%.4f" % z) if show else z
            if k == 4:
                p = np.nan if e is None else e["p_correct"]
                return ("" if not np.isfinite(p) else "%.2f" % (np.floor(p * 100) / 100)) if show else float(p) if np.isfinite(p) else -1.0
            if k == 5:
                return None if show else -2 if e is None else e["quality_auto"]
            return None if show else int(m.get(i, "quality")) if m.reviewed(i) else -2
        if role == Role.UserRole + 1:                            # for the flag delegate: (quality, is a person's)
            if k == 5 and e is not None and e["quality_auto"] >= 0 and not m.alignbox(i):
                return e["quality_auto"], False
            if k == 6 and m.reviewed(i):
                return int(m.get(i, "quality")), True
            return None
        if role == Role.TextAlignmentRole:
            return self.align(k)
        if role == Role.FontRole:
            return font(12, None, True)
        if role == Role.ToolTipRole:
            if k == 7 and self.session.differs(i):
                (za, ca), z = e["choices"][0][:2], float(m.get(i, "redshift"))
                return "Yours: %.4f, %s, flag %d\nAutomatic: %.4f, %s, flag %d\n%+.0f km/s" % (
                    z, m.get(i, "class"), m.get(i, "quality"), za, ca, e["quality_auto"], velocity(z, za))
            if m.get(i, "comment") not in ("", "none"):
                return m.get(i, "comment")
        return None

    def changed(self, i=None):
        a, b = (0, self.rowCount() - 1) if i is None else (i, i)
        self.dataChanged.emit(self.index(a, 0), self.index(b, len(COLUMNS) - 1))


class ObjectFilter(QtCore.QSortFilterProxyModel):
    """The rows shown. The object on the plots stays listed until you leave it, also when it no longer passes the filter"""

    def __init__(self, session):
        super().__init__()
        self.session, self.which, self.words = session, 0, ""
        self.setSortRole(Role.UserRole)
        self.setDynamicSortFilter(False)

    def filterAcceptsRow(self, i, parent):
        s, m = self.session, self.session.mask
        if self.words and self.words not in m.get(i, "id").lower() and self.words != str(m.get(i, "row")) \
                and self.words not in m.get(i, "comment").lower():
            return False
        if i == s.i or self.which == 0:
            return True
        done, e = m.reviewed(i), m.auto.entry(i)
        if self.which in (1, 2, 3):
            if done or m.alignbox(i):
                return False
            q = -1 if e is None else e["quality_auto"]
            return self.which == 1 or (q == 2) == (self.which == 2)
        if self.which == 4:
            return done
        return bool(s.differs(i))

    def refresh(self):
        self.invalidate()
