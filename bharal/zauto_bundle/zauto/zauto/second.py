"""A second extraction of each spectrum from its 2D frames, used as extra evidence beside the pipeline's 1D
spectrum: sky residuals removed with the off-object rows, noise from max(error frame, off-object scatter),
profile-weighted, and centred on the measured peak of the light when that is clearly detected away from
the nominal position (zauto.extract "recentred").  No labels are read.  The training table
(scripts/p3_08_second_spectrum.py) and the engine both call these functions."""
from __future__ import annotations

import warnings

import numpy as np

from .extract import calibration, extract_all
from .frames import load_frames
from .resample import rebin_to_lattice


def second_spectrum(o, trace, gm, rawerr, err1, grid):
    """o: one object of frames.load_frames.  rawerr, err1: the 1D file's error in counts and in flux units
    (their ratio is the calibration).  Returns (flux, ivar, usable, info) on the lattice, flux in units of
    the spectrum's median error like the main dataset, or None."""
    if o is None or not np.isfinite(o["extpos"]) or rawerr is None or len(rawerr) != o["sum"].shape[1]:
        return None
    cal = calibration(rawerr, err1)
    if cal is None:
        return None
    ex, info = extract_all(o, trace, gm["lo"], gm["hi"])
    fl, err = ex["recentred"][0] * cal, ex["recentred"][1] * cal
    bad = ~np.isfinite(fl) | ~np.isfinite(err) | ~(err > 0)
    # only where the pipeline's own 1D spectrum is valid: beyond that the calibration is extrapolated (for many
    # IMACS 150l masks the red end then blows up by orders of magnitude)
    e1 = np.asarray(err1, dtype=float)
    bad |= ~(np.isfinite(e1) & (e1 > 0))
    if (~bad).sum() < 100:
        return None
    sc = float(np.median(err[~bad]))
    sc = sc if np.isfinite(sc) and sc > 0 else 1.0
    f, iv, bd = rebin_to_lattice(o["wave"], np.where(bad, 0.0, fl / sc), np.where(bad, 1.0, err / sc), bad, grid)
    return f.astype(np.float32), iv.astype(np.float32), (~bd).astype(np.uint8), info


def mask_second(archive: str, items, gm, grid):
    """items: list of (id, rawerr, err1) in output order.  Returns flux, ivar [n, npix] float32 (zeros where
    there is no second extraction), has [n] bool, recentred [n] bool."""
    n = len(items)
    flux, ivar = np.zeros((n, grid.npix), np.float32), np.zeros((n, grid.npix), np.float32)
    has, rec = np.zeros(n, bool), np.zeros(n, bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        F = load_frames(archive, sorted({str(i) for i, _r, _e in items}))
        for k, (oid, rawerr, err1) in enumerate(items):
            r = second_spectrum(F["objects"].get(str(oid)), F["trace"], gm, rawerr, err1, grid)
            if r is not None:
                flux[k], ivar[k] = r[0], r[1] * (r[2] > 0)
                has[k], rec[k] = True, bool(r[3]["recentred"])
    return flux, ivar, has, rec


def slit_noise(o, trace, gm, grid):
    """Per lattice pixel, from the 2D frame of one object: (noise ratio, common residual).  noise ratio = scatter of the
    off-object rows over the error frame's value (1 where the error frame is right, large on sky-line residuals);
    common residual = the off-object rows' median in units of the quoted error (sky left in or over-subtracted).
    None if the frame cannot say."""
    if o is None or not np.isfinite(o["extpos"]):
        return None
    _ex, info = extract_all(o, trace, gm["lo"], gm["hi"])
    nr, cr = info.get("noise_ratio"), info.get("common_resid")
    if nr is None:
        return None
    bad = ~np.isfinite(nr)
    a_, _iv, bd = rebin_to_lattice(o["wave"], np.where(bad, 1.0, nr), np.ones(len(nr)), bad, grid)
    c_, _iv, _bd = rebin_to_lattice(o["wave"], np.where(bad | ~np.isfinite(cr), 0.0, cr), np.ones(len(nr)), bad, grid)
    return np.where(bd, 1.0, a_).astype(np.float32), np.where(bd, 0.0, c_).astype(np.float32)


def mask_slit_noise(archive: str, ids, gm, grid):
    """noise ratio and common residual [n, npix] for the objects of one mask (1 and 0 where unknown), has [n]."""
    n = len(ids)
    nr, cr, has = np.ones((n, grid.npix), np.float32), np.zeros((n, grid.npix), np.float32), np.zeros(n, bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        F = load_frames(archive, sorted({str(i) for i in ids}))
        for k, oid in enumerate(ids):
            r = slit_noise(F["objects"].get(str(oid)), F["trace"], gm, grid)
            if r is not None:
                nr[k], cr[k], has[k] = r[0], r[1], True
    return nr, cr, has
