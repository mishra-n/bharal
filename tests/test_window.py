"""The real window, offscreen, driven by key presses and clicks on a copy of the test mask."""
import os
import stat

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

pytest.importorskip("pyqtgraph")
from bharal import keys                                                  # noqa: E402
from bharal.qt import Qt, QtCore, QtGui, QtWidgets                       # noqa: E402
from bharal.window import HINTS, Window                                  # noqa: E402


@pytest.fixture(scope="session")
def app():
    a = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    a.setStyle("Fusion")
    return a


@pytest.fixture
def w(app, mask_copy):
    win = Window(dark=False)
    win.resize(1500, 950)
    win.show()
    assert win.open_mask(os.path.join(mask_copy, "0028ie5"))
    app.processEvents()
    yield win
    win.close()


CODES = {"Space": "Key_Space", "Up": "Key_Up", "Down": "Key_Down", "Left": "Key_Left", "Right": "Key_Right", "Return": "Key_Return"}


def press(w, k):
    code = getattr(Qt.Key, CODES[k]) if k in CODES else 0
    w.keyPressEvent(QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, code, Qt.KeyboardModifier.NoModifier, "" if code else k))


def disk(w):
    return Table.read(w.session.mask.objects_file)


def test_looking_changes_nothing(w):
    before = open(w.session.mask.objects_file, "rb").read()
    for k in ("Down", "Down", "Up", "n", "n", "b"):
        press(w, k)
    w.candidates.picked.emit(2)
    assert w.session.previewing and w.candidates.shown == 2
    assert open(w.session.mask.objects_file, "rb").read() == before


def test_quality_takes_what_is_shown(w):
    w.go(3)
    press(w, "Down")
    z = w.session.z
    assert z != w.session.mask.auto.entry(3)["choices"][0][0]
    press(w, "a")
    t = disk(w)
    assert t["quality"][3] == 2 and t["redshift"][3] == z and t["z_source"][3].strip() in (b"auto-alt", "auto-alt")
    assert w.session.i == 3                                          # as before, a quality key does not move on
    model = fits.getdata(w.session.mask.spec_file(3))["model"]
    assert np.abs(model).max() > 0


def test_space_confirms_and_moves_on(w):
    e = w.session.mask.auto.entry(0)
    press(w, "Space")
    t = disk(w)
    assert w.session.i == 1
    assert t["quality"][0] == e["quality_auto"] and t["redshift"][0] == e["choices"][0][0]
    assert (t["quality"][1:] == -1).all()
    press(w, "Down")                                                 # another candidate on the plots: nothing to confirm
    press(w, "Space")
    assert w.session.i == 1 and disk(w)["quality"][1] == -1


def test_auto_never_writes_a_quality(w):
    w.go(5)
    press(w, "d")
    press(w, "R")
    t = disk(w)
    assert (np.delete(np.array(t["quality"]), 5) == -1).all() and t["quality"][5] == 0
    boxes = np.array(t["alignbox"])
    assert (np.abs(np.array(t["redshift"])[~boxes]) > 0).mean() > 0.95


def test_bad_flag_is_remembered(w):
    w.go(7)
    press(w, "f")
    press(w, "R")
    t = disk(w)
    assert t["quality"][7] == -1 and t["reviewed"][7]


def test_space_skips_the_reviewed(w):
    press(w, "a")
    q = disk(w)["quality"][0]
    press(w, "Space")
    press(w, "b")
    press(w, "Space")
    assert w.session.i == 1 and disk(w)["quality"][0] == q


def test_mask_by_keys_then_fit(w):
    w.go(1)
    w.plots.moved.emit("spec", 6000.0, 1.0)
    press(w, "m")
    w.plots.moved.emit("spec", 6200.0, 1.0)
    press(w, "m")
    s = w.session.s.spec
    r = (s["wave"] > 6000) & (s["wave"] < 6200)
    assert (s["mask"][r] == 0).all() and w.pending is None
    w.plots.moved.emit("spec", 6100.0, 1.0)
    press(w, "u")
    w.plots.moved.emit("spec", 6000.0, 1.0)
    press(w, "u")
    assert (s["mask"][r & (s["wave"] < 6100)] == 1).all() and (s["mask"][r & (s["wave"] > 6101)] == 0).all()
    press(w, "M")
    press(w, "r")
    assert os.path.isfile(w.session.mask.scan_file(1))
    z = w.session.z
    assert disk(w)["redshift"][1] == z
    press(w, "l")
    assert abs(w.session.z - z) < 0.011


def test_mask_by_button_and_clicks(w):
    w.go(1)
    w.buttons["mask"][0].click()
    assert w.pending == (0, None) and w.buttons["mask"][0].isChecked()
    w.plots.pressed.emit("spec", 7000.0, 0.0)
    w.plots.pressed.emit("spec", 7100.0, 0.0)
    s = w.session.s.spec
    assert (s["mask"][(s["wave"] > 7000) & (s["wave"] < 7100)] == 0).all()
    assert not w.buttons["mask"][0].isChecked()


@pytest.mark.parametrize("a", [a for a in keys.LINES if a.keys], ids=lambda a: a.label)
def test_line_keys(w, a):
    w.plots.moved.emit("spec", 7000.0, 1.0)
    press(w, a.keys[0])
    assert w.session.z == pytest.approx(7000.0 / keys.LINE_WAVE[a.id] - 1)


def test_z_from_the_chi2_plot(w):
    w.plots.moved.emit("chi2", 0.4321, 1.0)
    press(w, "z")
    assert w.session.z == pytest.approx(0.4321) and w.session.model is not None


def test_steps_class_smoothing_view(w):
    press(w, "a")
    z = w.session.z
    for k, dz in ((";", -1e-4), ("'", 1e-4), (":", -1e-3), ('"', 1e-3), (",", -0.01), (".", 0.01), ("<", -0.1), (">", 0.1), ("Right", 1), ("Left", -1)):
        press(w, k)
        z += dz
        assert w.session.z == pytest.approx(z)
    for k, c in (("h", "star"), ("j", "quasar"), ("k", "hizgal"), ("G", "galaxy")):
        press(w, k)
        assert w.session.mask.get(0, "class") == c
    seen = []
    for k in "+++---":
        press(w, k)
        seen.append(w.plots.smoothing)
    assert seen == [5, 7, 9, 7, 5, 1]
    w.plots.moved.emit("spec", 7000.0, 2.0)
    full = w.plots.one.getViewBox().viewRange()
    for k in "xXyY[]{}eEtT":
        press(w, k)
    assert w.plots.one.getViewBox().viewRange() != full
    press(w, "w")
    np.testing.assert_allclose(w.plots.one.getViewBox().viewRange(), full)
    np.testing.assert_allclose(w.plots.two.getViewBox().viewRange()[0], full[0], rtol=1e-3)


def test_o_i_undo(w):
    e = w.session.mask.auto.entry(0)
    press(w, "R")
    press(w, "o")
    assert disk(w)["redshift"][0] == e["choices"][1][0]
    press(w, "i")
    assert disk(w)["redshift"][0] == e["choices"][0][0]
    w.undo()
    assert disk(w)["redshift"][0] == e["choices"][1][0]


def test_comment_is_kept_when_moving_on(w):
    w.comment.setText("two objects")
    press(w, "n")
    assert disk(w)["comment"][0] in (b"two objects", "two objects")
    press(w, "b")
    assert w.comment.text() == "two objects"


def test_filter_and_sort(w):
    w.filter.setCurrentIndex(3)
    assert 0 < w.proxy.rowCount() < 143
    press(w, "n")
    assert w.session.mask.auto.entry(w.session.i)["quality_auto"] in (0, 1)
    here = w.session.i
    press(w, "d")
    assert w.session.i == here                                       # still shown until you leave it
    press(w, "n")
    listed = [w.proxy.mapToSource(w.proxy.index(r, 0)).row() for r in range(w.proxy.rowCount())]
    assert here not in listed and w.session.i in listed
    w.filter.setCurrentIndex(0)
    w.table.sortByColumn(4, Qt.SortOrder.AscendingOrder)
    p = [w.proxy.index(r, 4).data(Qt.ItemDataRole.UserRole) for r in range(143)]
    assert p == sorted(p)


def test_q_goes_to_the_least_confident(w):
    m = w.session.mask
    p = [m.auto.entry(i)["p_correct"] if not m.alignbox(i) else 9 for i in range(1, 143)]
    press(w, "Q")
    assert w.session.i == 1 + int(np.argmin(p))


def test_list_tells_if_another_program_wrote_the_file(w, monkeypatch):
    m = w.session.mask
    t = Table.read(m.objects_file)
    t["quality"][9] = 1
    t.write(m.objects_file, overwrite=True)
    os.utime(m.objects_file, ns=(1, 1))
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a: QtWidgets.QMessageBox.StandardButton.Yes)
    press(w, "a")                                                    # reads the file again instead of overwriting it
    assert disk(w)["quality"][9] == 1 and w.session.mask.get(9, "quality") == 1


# -------------------------------------------------------------------- the engine as a process, with a stand-in for it
def fake_engine(tmp_path, monkeypatch, body):
    f = tmp_path / "engine.sh"
    f.write_text("#!/bin/sh\n" + body)
    f.chmod(f.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("ZAUTO_CMD", str(f))


def wait(app, w, seconds=20):
    t = QtCore.QElapsedTimer()
    t.start()
    while w.process is not None and t.elapsed() < 1000 * seconds:
        app.processEvents(QtCore.QEventLoop.ProcessEventsFlag.AllEvents, 50)
    assert w.process is None


def test_engine_run_cancel_and_failure(app, w, tmp_path, monkeypatch):
    table = os.path.join(w.session.mask.folder, "0028ie5_zauto.csv")
    before = open(table).read()
    fake_engine(tmp_path, monkeypatch, "echo something broke; exit 3\n")
    w.run_engine()
    wait(app, w)
    assert "something broke" in w.statusBar().currentMessage() and open(table).read() == before
    fake_engine(tmp_path, monkeypatch, "exec sleep 30\n")
    w.run_engine()
    press(w, "a")                                                    # reviewing goes on meanwhile
    w.cancel_job()
    wait(app, w)
    assert "Cancelled" in w.statusBar().currentMessage() and open(table).read() == before
    keep = tmp_path / "keep.csv"
    keep.write_text(before)
    os.remove(table)
    w.session.mask.load_auto()
    assert not w.session.mask.auto
    fake_engine(tmp_path, monkeypatch, 'cp "%s" "$3/0028ie5_zauto.csv"\n' % keep)
    press(w, "R")
    wait(app, w)
    assert len(w.session.mask.auto) == 143 and open(table).read() == before
    assert disk(w)["quality"][0] == 2 and (np.array(disk(w)["quality"])[1:] == -1).all()
    assert not os.path.exists(os.path.join(w.session.mask.folder, ".zauto_run"))


def test_engine_progress_is_shown(app, w, tmp_path, monkeypatch):
    fake_engine(tmp_path, monkeypatch, "echo loading; sleep 0.3; echo PROGRESS 0/143; sleep 0.3; printf 'PROGRESS 4'; sleep 0.3; echo 8/143; sleep 0.3; echo bad; echo PROGRESS 64/143; exit 3\n")
    w.run_engine()
    seen = [(w.progress.maximum(), w.progress.value())]
    while w.process is not None:
        app.processEvents(QtCore.QEventLoop.ProcessEventsFlag.AllEvents, 20)
        if w.process is not None and seen[-1] != (w.progress.maximum(), w.progress.value()):
            seen.append((w.progress.maximum(), w.progress.value()))
            text = w.progress_text.text()
    assert seen[0][0] == 0 and [v for v in seen if v[0]][:2] == [(143, 0), (143, 48)], seen      # busy, then real; no half-read line
    assert "of 143" in text and w.statusBar().currentMessage().endswith("bad")
    w._start_job("Finding redshifts")
    assert w.progress.maximum() == 0                                 # the next run starts as busy again
    w._end_job()


def test_fit_whole_mask_leaves_reviewed_alone(app, w, monkeypatch):
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a: QtWidgets.QMessageBox.StandardButton.Yes)
    press(w, "a")
    z = w.session.z
    press(w, "/")
    while w.job and w.progress.value() < 3:
        app.processEvents()
    w.cancel_job()
    while w.job:
        app.processEvents()
    t = disk(w)
    assert t["redshift"][0] == z and os.path.isfile(w.session.mask.scan_file(1)) and not os.path.isfile(w.session.mask.scan_file(60))


def test_fits_a_small_laptop(app, w):
    w.resize(1500, 950)
    app.processEvents()
    assert not w.table.isColumnHidden(1)
    w.resize(1280, 800)
    app.processEvents()
    assert w.width() == 1280 and w.height() == 800
    cut = w.table.columnViewportPosition(7) + w.table.columnWidth(7)
    assert w.table.isColumnHidden(1) and cut <= w.table.viewport().width() + 2      # the last column is not cut off
    w.resize(1500, 950)
    app.processEvents()
    assert not w.table.isColumnHidden(1)


def test_font_and_true_black(app, w):
    from bharal import theme
    from bharal.qt import QtGui
    assert app.font().family() == theme.font().family() == theme._family == "NewComputerModern"
    assert QtGui.QFontInfo(w.name.font()).family() == "NewComputerModern"
    for a in {a.label for a in keys.ACTIONS + keys.LINES} | {"χ² / dof", "observed wavelength (Å)", "−", "↑↓"}:
        missing = [c for c in a if not QtGui.QFontMetrics(theme.font()).inFont(c)]
        assert not missing, (a, missing)
    w.set_dark(True)
    assert theme.C["window"] == theme.C["panel"] == "#000000"
    image = w.grab().toImage()
    assert image.pixelColor(3, image.height() // 2).name() == "#000000"
    w.set_dark(False)


# -------------------------------------------------------------------- keys
def test_every_key_is_shown_somewhere(w):
    """Each key is on a button, in a menu, in the hint row or in the menu of lines; and in the key list"""
    menus = " ".join(a.text() for m in w.menuBar().actions() for a in m.menu().actions())
    hints = {k for _, items in HINTS.values() for caps, _ in items for k in caps}
    listed = {a.id for _, group in keys.groups() for a in group}
    for a in keys.ACTIONS + keys.LINES:
        if not a.keys:
            continue
        assert a.id in listed or a.where == "line", a
        if a.where == "button":
            assert a.id in w.buttons and all(k in w.buttons[a.id][0].toolTip() or a.cap for k in a.keys), a
        elif a.where == "menu":
            assert "%s\t%s" % (a.label, a.keycap) in menus, a
        elif a.where == "hint":
            assert a.keycap in hints, a


def test_every_action_runs(w, monkeypatch):
    """No key of the table leads nowhere"""
    monkeypatch.setattr("bharal.window.KeyPage.exec", lambda self: 0, raising=False)
    monkeypatch.setattr(w, "fit_whole_mask", lambda: None)
    w.plots.moved.emit("spec", 7000.0, 1.0)
    for a in keys.ACTIONS + keys.LINES:
        w.do(a.id)
        w._end_range()
