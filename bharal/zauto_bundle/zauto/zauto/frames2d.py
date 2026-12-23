"""2D input for the 2D-input redshift network: the 15 slit rows around the extraction centre, flux-calibrated
with the 1D file's own factor, on the setup's lattice, in units of the central rows' median error.
Used by scripts/p4_04_build_2d.py for the training table and (later) by the engine at run time."""
from __future__ import annotations

import warnings

import numpy as np

from .extract import calibration
from .frames import load_frames, rectify
from .resample import rebin_to_lattice

R = 7                      # rows on each side of the extraction centre (15 in all)


def object_2d(o, trace, rawerr, err1, grid, limit_to_1d: bool = True):
    """(flux, sig) [15, npix] float16 for one object of frames.load_frames, or None.  sig = 0 where there is no data.
    limit_to_1d: only pixels where the pipeline's 1D spectrum is valid (beyond them the calibration is extrapolated)."""
    if o is None or not np.isfinite(o["extpos"]) or rawerr is None:
        return None
    S, E = o["sum"], o["sig"]
    cal = calibration(rawerr, err1)
    if cal is None or len(cal) != S.shape[1]:
        return None
    tr = trace if trace is not None and len(trace) == S.shape[1] else np.zeros(S.shape[1])
    bad = ~np.isfinite(S) | ~np.isfinite(E) | ~(E > 0)
    if limit_to_1d:
        e1 = np.asarray(err1, dtype=float)
        bad |= ~(np.isfinite(e1) & (e1 > 0))[None, :]
    Rm, _ = rectify(np.where(bad, np.nan, S), o["extpos"] + tr, half=R)
    Vm, _ = rectify(np.where(bad, np.nan, E ** 2), o["extpos"] + tr, half=R)
    fl, er = Rm * cal[None, :], np.sqrt(Vm) * cal[None, :]
    cen = er[R - 2: R + 3]
    good = np.isfinite(cen) & (cen > 0)
    sc = np.nanmedian(cen[good]) if good.any() else np.nan
    if not np.isfinite(sc) or sc <= 0:
        return None
    Fo, So = np.zeros((2 * R + 1, grid.npix), np.float16), np.zeros((2 * R + 1, grid.npix), np.float16)
    for r in range(2 * R + 1):
        b = ~np.isfinite(fl[r]) | ~np.isfinite(er[r]) | ~(er[r] > 0)
        if b.all():
            continue
        f, iv, bd = rebin_to_lattice(o["wave"], np.where(b, 0.0, fl[r] / sc), np.where(b, 1.0, er[r] / sc), b, grid)
        ok = ~bd & (iv > 0)
        Fo[r] = np.clip(np.where(ok, f, 0.0), -6e4, 6e4)
        So[r] = np.clip(np.where(ok, 1.0 / np.sqrt(np.where(iv > 0, iv, 1.0)), 0.0), 0, 6e4)
    return Fo, So


def mask_2d(archive: str, items, grid, limit_to_1d: bool = True):
    """items: list of (id, rawerr, err1).  Returns flux, sig [n, 15, npix] float16 and has [n]."""
    n = len(items)
    flux, sig = np.zeros((n, 2 * R + 1, grid.npix), np.float16), np.zeros((n, 2 * R + 1, grid.npix), np.float16)
    has = np.zeros(n, bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        F = load_frames(archive, sorted({str(i) for i, _r, _e in items}))
        for k, (oid, rawerr, err1) in enumerate(items):
            r = object_2d(F["objects"].get(str(oid)), F["trace"], rawerr, err1, grid, limit_to_1d)
            if r is not None:
                flux[k], sig[k], has[k] = r[0], r[1], True
    return flux, sig, has
