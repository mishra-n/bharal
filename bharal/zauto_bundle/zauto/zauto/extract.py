"""Re-extraction of a 1D spectrum from the 2D slit frames.

  box        the pipeline's extraction again: sum of the aperture rows
  box_sky    same rows, after removing each column's off-object median (sky residuals run along the
             whole slit) and taking the noise as max(error frame, scatter of the off-object rows)
  optimal    box_sky plus profile-weighted (signal-optimized) extraction at the nominal position
  recentred  optimal, centred on the measured peak of the light when that is clearly detected

Results are in counts; `calibration()` gives the factor that puts them on the existing flux scale.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter

from .frames import rectify

VARIANTS = ["box", "box_sky", "optimal", "recentred"]
SIG_Y = 1.7            # rows, width of a point source along the slit


def extract_all(o, trace, gui_lo: float, gui_hi: float):
    """The four extractions of one object, in counts.  Returns {variant: (flux, err)} and diagnostics."""
    S, E, wave = o["sum"], o["sig"], o["wave"]
    ny, nx = S.shape
    tr = trace if trace is not None and len(trace) == nx else np.zeros(nx)
    aper = o["aper"] if np.isfinite(o["aper"]) and o["aper"] > 0 else 10.0
    bad = ~np.isfinite(S) | ~np.isfinite(E) | ~(E > 0)
    R, d = rectify(np.where(bad, np.nan, S), o["extpos"] + tr)
    RV, _ = rectify(np.where(bad, np.nan, E ** 2), o["extpos"] + tr)
    cols = (wave >= gui_lo) & (wave <= gui_hi)
    P = np.nanmedian(R[:, cols], axis=1)
    nval = np.isfinite(R[:, cols]).sum(axis=1)
    valid = nval > 0.5 * cols.sum()
    idx = np.flatnonzero(valid)
    if len(idx) >= 8:
        valid[idx[:2]] = False; valid[idx[-2:]] = False
    far = valid & (np.abs(d) > aper / 2 + 3)
    bg = np.nanmedian(P[far]) if far.sum() >= 4 else 0.0
    Q = np.where(valid, P - bg, np.nan)
    Qs = np.array([np.nanmean(Q[max(0, k - 1): k + 2]) if valid[k] else np.nan for k in range(len(Q))])
    j = int(np.nanargmax(np.where(np.isfinite(Qs), Qs, -np.inf))) if np.isfinite(Qs).any() else int(np.argmin(np.abs(d)))
    quiet = valid & (np.abs(d) > aper / 2 + 2) & (np.abs(d - d[j]) > aper / 2 + 2)
    semp = 1.4826 * np.nanmedian(np.abs(Qs[quiet] - np.nanmedian(Qs[quiet]))) if quiet.sum() >= 5 else np.nan
    base = np.nanmedian(Qs[quiet]) if quiet.sum() >= 5 else 0.0
    i0 = int(np.argmin(np.abs(d)))
    snr_c = (Qs[i0] - base) / semp if np.isfinite(semp) and semp > 0 and np.isfinite(Qs[i0]) else 0.0
    snr_p = (Qs[j] - base) / semp if np.isfinite(semp) and semp > 0 else 0.0
    d_peak = float(d[j])

    def boxcar(Rm, Vm, centre):
        rows = np.abs(d - centre) <= aper / 2
        f = np.nansum(Rm[rows], axis=0)
        v = np.nansum(Vm[rows], axis=0)
        ok = np.isfinite(Rm[rows]).sum(axis=0) >= 0.5 * rows.sum()
        return np.where(ok, f, 0.0), np.where(ok, np.sqrt(v), 0.0)

    ratio = {}

    def resub(centre):
        off = valid & (np.abs(d) > aper / 2 + 2) & (np.abs(d - centre) > aper / 2 + 2)
        if off.sum() < 6:
            return R, RV
        Xo = R[off]
        med = np.nan_to_num(np.nanmedian(Xo, axis=0))
        emp = 1.4826 * np.nanmedian(np.abs(Xo - med[None, :]), axis=0)
        emp = median_filter(np.nan_to_num(emp, nan=np.nanmedian(emp)), size=5, mode="nearest")
        if "noise" not in ratio:            # per column: real scatter of the off-object rows over the error frame's value
            with np.errstate(all="ignore"):
                quoted = np.sqrt(np.nanmedian(RV[off], axis=0))
                ratio["noise"] = np.where(np.isfinite(quoted) & (quoted > 0), emp / quoted, np.nan)
                ratio["common"] = np.where(np.isfinite(quoted) & (quoted > 0), med / quoted, np.nan)   # sky residual shared by the rows
        return R - med[None, :], np.fmax(RV, emp[None, :] ** 2)

    def optimal(Rm, Vm, centre, use_profile):
        rows = np.flatnonzero(np.abs(d - centre) <= aper / 2 + 1)
        if use_profile:
            p = np.clip(np.nan_to_num(Qs[rows] - base), 0, None)
        else:
            p = np.exp(-0.5 * ((d[rows] - centre) / SIG_Y) ** 2)
        if p.sum() <= 0:
            p = np.exp(-0.5 * ((d[rows] - centre) / SIG_Y) ** 2)
        p = p / p.sum()
        Rr, Vr = Rm[rows], Vm[rows]
        w = np.where(np.isfinite(Rr) & np.isfinite(Vr) & (Vr > 0), 1.0 / np.where(Vr > 0, Vr, 1.0), 0.0)
        den = (p[:, None] ** 2 * w).sum(axis=0)
        num = (p[:, None] * np.nan_to_num(Rr) * w).sum(axis=0)
        cover = (p[:, None] * (w > 0)).sum(axis=0)
        ok = (den > 0) & (cover >= 0.5)
        return np.where(ok, num / np.where(den > 0, den, 1.0), 0.0), np.where(ok, 1.0 / np.sqrt(np.where(den > 0, den, 1.0)), 0.0)

    out = {"box": boxcar(R, RV, 0.0)}
    R0, V0 = resub(0.0)
    out["box_sky"] = boxcar(R0, V0, 0.0)
    out["optimal"] = optimal(R0, V0, 0.0, snr_c >= 8)
    if snr_p >= 8 and abs(d_peak) > 1:
        R1, V1 = resub(d_peak)
        out["recentred"] = optimal(R1, V1, d_peak, True)
    else:
        out["recentred"] = out["optimal"]
    return out, dict(d_peak=d_peak, snr_centre=float(snr_c), snr_peak=float(snr_p), recentred=bool(snr_p >= 8 and abs(d_peak) > 1),
                     noise_ratio=ratio.get("noise"), common_resid=ratio.get("common"))


def calibration(raw_err, flux_err):
    """Per-pixel factor counts -> flux from the existing 1D file (error / rawerr, smoothed); None if unusable."""
    raw_err, flux_err = np.asarray(raw_err, float), np.asarray(flux_err, float)
    good = np.isfinite(flux_err) & np.isfinite(raw_err) & (flux_err > 0) & (raw_err > 0)
    if good.sum() < 100:
        return None
    x = np.arange(len(raw_err))
    return np.interp(x, x[good], median_filter((flux_err / np.where(raw_err > 0, raw_err, 1.0))[good], size=15, mode="nearest"))
