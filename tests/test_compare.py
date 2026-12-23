"""A mask that was already redshifted with the old GUI: both answers are shown, and the person's is never touched."""
import os

import numpy as np
import pytest
from astropy.table import Table

pytest.importorskip("pyqtgraph")
from test_window import app, press                                   # noqa: E402, F401
from bharal.objectlist import FILTERS                                    # noqa: E402
from bharal.qt import Qt                                                 # noqa: E402
from bharal.window import Window                                         # noqa: E402


@pytest.fixture
def w(app, reviewed_copy):                                           # noqa: F811
    win = Window(dark=False)
    win.resize(1500, 950)
    win.show()
    assert win.open_mask(os.path.join(reviewed_copy, "0028ie5"))
    app.processEvents()
    yield win
    win.close()


def by_hand(w):
    """Rows that differ, worked out here from the two files with the rule of cubs_comparecatalogs.py"""
    t = Table.read(w.session.mask.objects_file)
    a = Table.read(os.path.join(w.session.mask.folder, "0028ie5_zauto.csv"), format="ascii.csv", comment="#")
    a = {int(r["row"]): r for r in a}
    out = []
    for i, r in enumerate(t):
        b = a[int(r["row"])]
        dv = 299792.458 * (r["redshift"] - b["z_auto"]) / (1 + r["redshift"])
        if not r["alignbox"] and max(r["quality"], b["quality_auto"]) >= 1 and (
                r["quality"] != b["quality_auto"] or str(r["class"]) != str(b["class_auto"]) or abs(dv) > 200):
            out.append(i)
    return out


def listed(w):
    return [w.proxy.mapToSource(w.proxy.index(r, 0)).row() for r in range(w.proxy.rowCount())]


def test_the_list_of_differences(w):
    want = by_hand(w)
    assert 5 < len(want) < 30
    assert "%d of 136 reviewed objects differ" % len(want) in w.statusBar().currentMessage()
    w.go(want[0])                                                    # the object on the plots is always listed
    w.filter.setCurrentIndex(FILTERS.index("Yours and automatic differ"))
    assert listed(w) == want
    for i in range(143):
        text = w.model.index(i, 7).data(Qt.ItemDataRole.DisplayRole)
        assert bool(text) == (i in want)
        if text:
            assert "Yours: " in w.model.index(i, 7).data(Qt.ItemDataRole.ToolTipRole)
    w.table.sortByColumn(7, Qt.SortOrder.DescendingOrder)
    assert w.model.index(listed(w)[0], 7).data(Qt.ItemDataRole.DisplayRole) == "z"


def test_both_redshifts_on_the_plots(w):
    i = next(i for i in by_hand(w) if "z" in w.session.differs(i))
    w.go(i)
    yours = w.session.z
    assert yours == float(w.session.mask.get(i, "redshift")) and w.big_state.text() == "yours, differs"
    before = open(w.session.mask.objects_file, "rb").read()
    press(w, "Down")                                                 # yours is last in the list, so this is candidate 1
    assert w.session.z == w.session.mask.auto.entry(i)["choices"][0][0] != yours and w.session.model is not None
    press(w, "Up")
    assert w.session.z == yours and w.session.model is not None
    assert open(w.session.mask.objects_file, "rb").read() == before


def test_yours_names_the_same_candidate(w):
    w.go(0)                                                          # 0.0241 by hand, 0.0242 automatic
    own = w.session.rows()[0][-1]
    assert own["own"] and own["near"] == 1 and w.big_state.text() == "yours, agrees"


def test_auto_keeps_every_review(w):
    before = Table.read(w.session.mask.objects_file)
    press(w, "R")
    after = Table.read(w.session.mask.objects_file)
    for name in ("row", "id", "class", "redshift", "quality", "extflag", "alignbox"):
        assert (np.array(before[name]) == np.array(after[name])).all(), name
    assert "reviewed objects keep their redshift" in w.statusBar().currentMessage()


def test_taking_the_automatic_one(w):
    i = next(i for i in by_hand(w) if "z" in w.session.differs(i))
    w.go(i)
    press(w, "Down")
    q = w.session.mask.auto.entry(i)["quality_auto"]
    press(w, {2: "a", 1: "s", 0: "d"}[q])
    assert w.session.differs(i) == []
    w.undo()
    assert "z" in w.session.differs(i)
