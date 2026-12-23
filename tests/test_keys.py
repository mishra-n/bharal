"""Every key of the old GUI still exists here, in the window it worked in, with the same meaning."""
import ast
import os

import pytest

from conftest import PROJECT
from bharal import keys

FORK = os.path.join(PROJECT, "redshifting-fork")
if not os.path.isfile(os.path.join(FORK, "tests", "test_keymap.py")):
    pytest.skip("old GUI not here", allow_module_level=True)

CODES = {16777220: "Return", 16777221: "Return", 96: "`", 126: "~", 16777234: "Left", 16777236: "Right"}
# what each old key called -> the action it must be here
SAME = {
    "advance(1)": "next", "advance(10)": "next10", "advance(-1)": "prev", "advance(-10)": "prev10",
    "setQuality(2)": "q2", "setQuality(1)": "q1", "setQuality(0)": "q0", "setQuality(-1)": "qbad",
    "setClass('galaxy')": "galaxy", "setClass('star')": "star", "setClass('quasar')": "quasar", "setClass('hizgal')": "hizgal",
    "changeMask(0)": "mask", "changeMask(1)": "unmask", "autoMask()": "automask", "changeMask_Nishant()": "automask2",
    "redshiftObject()": "fit", "redshiftObjectLocal()": "fit_local", "redshiftAll()": "fit_all", "save()": "save",
    "applyAuto()": "auto", "stepAuto(1)": "cand_next", "stepAuto(-1)": "cand_prev", "goToLeastConfident()": "least",
}


def old_keys():
    """[(plot, key, first self.<call> made)] from the old handlers"""
    tree = ast.parse(open(os.path.join(FORK, "cubs_redshifting.py")).read())
    out = []
    for f in ast.walk(tree):
        if not (isinstance(f, ast.FunctionDef) and f.name.startswith("keypress")):
            continue
        for node in ast.walk(f):
            if not isinstance(node, ast.If):
                continue
            pressed = []
            for c in ast.walk(node.test):
                if isinstance(c, ast.Compare) and isinstance(c.left, ast.Call) and getattr(c.left.func, "attr", "") in ("text", "key"):
                    v = c.comparators[0]
                    pressed += [e.value for e in v.elts] if isinstance(v, ast.List) else [v.value]
            call = next((ast.unparse(c)[5:] for b in node.body for c in ast.walk(b)
                         if isinstance(c, ast.Call) and ast.unparse(c).startswith("self.") and ast.unparse(c).count("self.") == 1
                         and not ast.unparse(c).startswith("self.keypress")), "")
            for k in pressed:
                for over in {"keypress_redshift": ["chi2"], "keypress_spec1D": ["spec"]}.get(f.name, ["chi2", "spec"]):
                    out.append((over, CODES.get(k, k), call))
    return out


OLD = old_keys()


def test_found_the_old_keys():
    assert len({(o, k) for o, k, _ in OLD}) >= 77 + 43 + 8 - 3       # both return keys and the like fall together


@pytest.mark.parametrize("over,key,call", OLD)
def test_old_key_still_works(over, key, call):
    a = keys.find(key, over)
    assert a is not None, "%r over %s is gone" % (key, over)
    if call in SAME:
        assert a.id == SAME[call]
    if call.startswith("incrementRedshift("):
        assert keys.DZ[a.id] == pytest.approx(float(ast.literal_eval(call[len("incrementRedshift("):-1])))


def test_old_line_keys_have_the_old_wavelengths():
    tree = ast.parse(open(os.path.join(FORK, "cubs_redshifting.py")).read())
    waves = {f.name + "()": next(n.value.value for n in ast.walk(f) if isinstance(n, ast.Assign) and n.targets[0].id == "wave0")
             for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name.startswith("setRedshift") and f.name not in ("setRedshifts",)}
    n = 0
    for over, key, call in OLD:
        if call in waves:
            assert keys.LINE_WAVE[keys.find(key, "spec").id] == waves[call], key
            n += 1
    assert n == 16


def test_no_key_means_two_things():
    for over in ("spec", "chi2"):
        for a in keys.ACTIONS + keys.LINES:
            for k in a.keys:
                if a.scope in ("any", "plot", over):
                    assert keys.find(k, over) is a, k
