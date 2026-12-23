#!/usr/bin/env python
"""Run the automatic redshifter on one slit mask and write its sidecar table.

    python scripts/zauto_run.py SOURCE --setup IMACS_200l [--out DIR] [--method NAME] [--quiet]

SOURCE is a <mask>_spec1D zip or folder in the GUI's format, or a whole-reduction archive that holds a
<mask>_spec1D folder (add --reduction for a reduced mask with no GUI files at all).  Nothing in SOURCE
is changed.  Output: <mask>_zauto.csv, one row per spectrum: z_auto, z_err, class_auto with class
probabilities, p_correct, quality_auto (2/1/0), four alternative redshifts.  The GUI in the fork reads
this file when it sits beside <mask>_objects.fits.

The method and its models default to the frozen recipe named in configs/frozen.yaml.
--quiet prints nothing about the results (for the blind-test masks).
"""
import argparse

import numpy as np
import os
import sys
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
if sys.platform == "darwin" and __name__ == "__main__" and "ZAUTO_LIBOMP" not in os.environ:
    # pip's torch and scikit-learn each bring their own OpenMP library; two in one process hang or crash on macOS.  Restart once
    # with torch's copy first on the search path, so that only one is loaded (no effect in a conda environment, which has one).
    import importlib.util
    sp_ = importlib.util.find_spec("torch")
    lib_ = os.path.join(os.path.dirname(sp_.origin), "lib") if sp_ and sp_.origin else ""
    if os.path.exists(os.path.join(lib_, "libomp.dylib")):
        env_ = dict(os.environ, ZAUTO_LIBOMP="1", DYLD_LIBRARY_PATH=lib_ + (":" + os.environ["DYLD_LIBRARY_PATH"] if os.environ.get("DYLD_LIBRARY_PATH") else ""))
        os.execve(sys.executable, [sys.executable] + sys.argv, env_)
from zauto.engine import SlitEngine  # noqa: E402


def mask_name(source):
    name = os.path.basename(source.rstrip("/"))
    for ext in (".zip", ".tar.gz", ".tar", "_spec1D"):
        name = name[: -len(ext)] if name.endswith(ext) else name
    return name


def write_sidecar(res, path, eng, setup):
    with open(path, "w") as fh:
        fh.write(f"# zauto slit engine; method {eng.method}; setup {setup}; confidence {'learned' if eng.learned else 'new-instrument' if eng.newinst is not None else 'usual'}; quality 2 needs p_correct >= {eng.cut_for(setup):.4f} "
                 f"({'set by the user' if eng.cut_override is not None else 'this setup' if eng.per_setup_cut else 'all setups'}; the single cut over all setups is {eng.meta['cut_A']:.4f}), "
                 f"1 needs >= {eng.meta['ranking']['cut_single']}\n")
        res.to_csv(fh, index=False, float_format="%.8g")


def write_models(mm, path, eng, setup):
    """Best-fit model spectra of every listed solution: table OBJECTS (row, id, z_k, class_k) and the images
    MODEL [n, K, npix], WEIGHT [n, npix] (the pixel weights of the fit) and WAVE [n, npix], on each object's own
    wavelength grid and in its own flux units.  Read by the GUI (zauto_sidecar.read_models)."""
    from astropy.io import fits
    from astropy.table import Table
    K = mm["z"].shape[1]
    t = Table()
    t["row"] = np.asarray(mm["row"], dtype=np.int32)
    t["id"] = np.asarray([str(v) for v in mm["id"]])
    for k in range(K):
        t[f"z_{k + 1}"] = mm["z"][:, k]
        t[f"class_{k + 1}"] = np.asarray([str(v) for v in mm["cls"][:, k]])
    hdr = fits.Header()
    hdr["METHOD"], hdr["SETUP"] = str(eng.method), str(setup)
    hdr["COMMENT"] = "MODEL[i, k] = template fit of solution k+1 of object i at its redshift and class"
    hdul = fits.HDUList([fits.PrimaryHDU(header=hdr), fits.BinTableHDU(t, name="OBJECTS"), fits.ImageHDU(mm["model"].astype(np.float32), name="MODEL"),
                         fits.ImageHDU(mm["weight"].astype(np.float32), name="WEIGHT"), fits.ImageHDU(mm["wave"].astype(np.float64), name="WAVE")])
    hdul.writeto(path, overwrite=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", nargs="+")
    ap.add_argument("--setup", default="auto", help="LDSS3, IMACS_150l, IMACS_200l, or auto (from the pixel size and wavelength range of the spectra)")
    ap.add_argument("--instrument", default=None, help="an instrument profile (a name in configs/instruments/ or a YAML path) for a setup the engine was not trained on; "
                    "its trained_as entry names the setup whose learned parts stand in.  Overrides --setup.")
    ap.add_argument("--confidence", default="auto", choices=["auto", "usual", "new-instrument"], help="which confidence model: auto = the new-instrument one "
                    "with --instrument, the usual one for the setups the engine was trained on")
    ap.add_argument("--learned", default=None, help="folder written by scripts/zauto_learn.py from masks of this instrument that a person reviewed")
    ap.add_argument("--keep-features", action="store_true", help="save <mask>_zauto_features.parquet, which zauto_learn.py needs (always on with --instrument)")
    ap.add_argument("--progress", action="store_true", help="print 'PROGRESS done/total' lines (spectra) while running, for the GUI's progress bar")
    ap.add_argument("--no-models", action="store_true", help="do not write <mask>_zauto_models.fits (the best-fit model spectrum of every listed solution, for the GUI)")
    ap.add_argument("--out", default=".")
    ap.add_argument("--config", default=None)
    ap.add_argument("--method", default=None)
    ap.add_argument("--model-tag", default=None)
    ap.add_argument("--reduction", action="store_true", help="SOURCE is a reduced mask with no GUI files")
    ap.add_argument("--quiet", action="store_true", help="say nothing about the results")
    ap.add_argument("--frames", default=None, help="archive with the 2D frames, if SOURCE is a spec1D zip without them (one SOURCE only)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--cut", type=float, default=None, help="your own p_correct cut for a 2 (e.g. 0.95 for about 99 %% agreement on unseen masks; the trained cut is about 0.88-0.90)")
    ap.add_argument("--single-cut", action="store_true", help="flag with the one cut set over all setups, not the setup's own")
    a = ap.parse_args()
    fz = os.path.join(HERE, "..", "configs", "frozen.yaml")
    frozen = yaml.safe_load(open(fz)) if os.path.exists(fz) else {}
    method, tag = a.method or frozen.get("method"), a.model_tag or frozen.get("model_tag", "_final")
    assert method, "no --method given and no frozen recipe in configs/frozen.yaml"
    eng = SlitEngine(method, a.config, model_tag=tag, threads=a.threads, per_setup_cut=not a.single_cut, cut=a.cut,
                     new_instrument=a.confidence == "new-instrument" or (a.confidence == "auto" and a.instrument is not None), learned=a.learned)
    setup = eng.add_instrument(a.instrument) if a.instrument else a.setup
    if a.progress:
        eng.progress = lambda k, n: print(f"PROGRESS {k}/{n}", flush=True)
    eng.keep_features = a.keep_features or a.instrument is not None
    os.makedirs(a.out, exist_ok=True)
    for src in a.source:
        t0 = time.time()
        res = eng.run_mask(src, setup, reduction=a.reduction, frames=a.frames, models=not a.no_models, batch=32 if a.progress else 96)
        name = mask_name(src)
        path = os.path.join(a.out, f"{name}_zauto.csv")
        write_sidecar(res, path, eng, eng.last_setup)
        if eng.last_features is not None:
            eng.last_features.to_parquet(os.path.join(a.out, f"{name}_zauto_features.parquet"), index=False)
        if eng.last_models is not None:
            write_models(eng.last_models, os.path.join(a.out, f"{name}_zauto_models.fits"), eng, eng.last_setup)
        if a.quiet:
            print(f"{name}: {len(res)} spectra ({eng.last_setup}, {int(res.alignbox.sum())} alignment boxes not flagged) in {time.time() - t0:.0f} s; wrote {path}", flush=True)
        else:
            q = res.quality_auto.value_counts().to_dict()
            print(f"{name}: {len(res)} spectra in {time.time() - t0:.0f} s; automatic 2 / 1 / 0 = {q.get(2, 0)} / {q.get(1, 0)} / {q.get(0, 0)}; wrote {path}", flush=True)
    print("ZAUTO_RUN_DONE")


if __name__ == "__main__":
    main()
