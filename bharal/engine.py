"""Finding and calling the automatic redshift engine, a separate program with its own needs (torch, lightgbm). No Qt here.

Looked for in this order:
  ZAUTO_CMD    a full command, as for the patched old GUI:   <ZAUTO_CMD> MASK_spec1D --out DIR
  ZAUTO_HOME   the engine folder (the one with zauto/, data/, eigenspectra/ inside)
  a folder zauto_bundle/ or engine_bundle/zauto_bundle/ beside or above this program, or in the current folder
It is run with ZAUTO_PYTHON if set, else with the Python that runs this program.
Which method, models and cuts are used is the engine's business: nothing about them is written here.
"""
import importlib.util
import os
import re
import shlex
import shutil
import sys

SCRIPT = os.path.join("zauto", "scripts", "zauto_run.py")
PROGRESS = re.compile(r"^PROGRESS (\d+)/(\d+)\r?\n", re.M)
RESULTS = ("_zauto.csv", "_zauto_models.fits", "_zauto_features.parquet")


def home():
    """The engine folder, or None"""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    places = [os.environ.get("ZAUTO_HOME", "")]
    for top in (here, os.path.dirname(here), os.getcwd()):
        places += [os.path.join(top, "zauto_bundle"), os.path.join(top, "engine_bundle", "zauto_bundle")]
    return next((os.path.abspath(p) for p in places if p and os.path.isfile(os.path.join(p, SCRIPT))), None)


def python():
    return os.environ.get("ZAUTO_PYTHON") or sys.executable


def missing():
    """What keeps the engine from running here, in words; '' if nothing is known to"""
    if os.environ.get("ZAUTO_CMD", "").strip():
        return ""
    if home() is None:
        return "The redshift engine is not on this computer: set ZAUTO_HOME to its folder"
    if python() == sys.executable:
        lack = [n for n in ("torch", "lightgbm", "sklearn", "pandas", "pyarrow", "yaml", "h5py") if importlib.util.find_spec(n) is None]
        if lack:
            return "The redshift engine needs %s: pip install \".[engine]\"" % ", ".join(lack)
    return ""


def progress(output):
    """(spectra done, all) from the last "PROGRESS done/all" line of what the engine has printed so far, or None"""
    lines = PROGRESS.findall(output)
    return (int(lines[-1][0]), int(lines[-1][1])) if lines else None


def command(mask, out):
    """(program, arguments, extra environment) that writes the results of a mask into the folder out; None if there is no engine"""
    source, frames = mask.folder, mask.frames
    custom = os.environ.get("ZAUTO_CMD", "").strip()
    if custom:
        part = shlex.split(custom)
        return part[0], part[1:] + [source, "--out", out], {}
    folder = home()
    if folder is None:
        return None
    script = os.path.join(folder, SCRIPT)
    args = [script, source, "--out", out, "--threads", str(max(1, (os.cpu_count() or 4) - 2))]
    with open(script, encoding="utf-8") as f:
        if "--progress" in f.read():                             # engines from before 2026-12-23 do not have it
            args.append("--progress")
    if os.path.isdir(frames):
        args += ["--frames", frames]
    return python(), args, {"ZAUTO_HOME": folder, "PYTHONUNBUFFERED": "1"}


def work_folder(mask):
    """An empty folder for one run, inside MASK_spec1D so that the finished files can simply be moved"""
    path = os.path.join(mask.folder, ".zauto_run")
    shutil.rmtree(path, ignore_errors=True)
    os.mkdir(path)
    return path


def install(mask, out):
    """Move the results of a finished run in place. False, and nothing changed, if the run left no table"""
    table = os.path.join(out, mask.name + RESULTS[0])
    done = os.path.isfile(table)
    if done:
        for end in reversed(RESULTS):                            # the table last: it is what says there is a result
            new, old = os.path.join(out, mask.name + end), os.path.join(mask.folder, mask.name + end)
            if os.path.isfile(new):
                os.replace(new, old)
            elif os.path.isfile(old):
                os.remove(old)                                   # of the earlier run: it would not match the new table
    shutil.rmtree(out, ignore_errors=True)
    return done
