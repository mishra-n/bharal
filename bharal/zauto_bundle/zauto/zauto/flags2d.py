"""Per-spectrum measurements from the 2D slit frames (no labels): where the light falls along the slit
relative to the extraction, how much of it the aperture catches, and whether a second object is on the slit.
Used by scripts/p3_06_slit_flags.py for the training table and by the engine at run time."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .frames import load_frames, rectify

COLUMNS = ["f2d_has", "f2d_offset", "f2d_capture", "f2d_peak_snr", "f2d_centre_snr", "f2d_second", "f2d_second_off", "f2d_rows"]


def profile(R, RV, d, cols, aper):
    P = np.nanmedian(R[:, cols], axis=1)
    nval = np.isfinite(R[:, cols]).sum(axis=1)
    sP = 1.2533 * np.sqrt(np.nanmedian(RV[:, cols], axis=1)) / np.sqrt(np.maximum(nval, 1))
    valid = nval > 0.5 * cols.sum()
    idx = np.flatnonzero(valid)
    out = dict(d_peak=np.nan, peak_snr=np.nan, centre_snr=np.nan, capture=np.nan, d_second=np.nan, second_snr=np.nan, slit_rows=int(valid.sum()))
    if len(idx) < 8:
        return out, valid
    valid[idx[:2]] = False; valid[idx[-2:]] = False
    far = valid & (np.abs(d) > aper / 2 + 3)
    bg = np.nanmedian(P[far]) if far.sum() >= 4 else 0.0
    Q = np.where(valid, P - bg, np.nan)
    Qs = np.array([np.nanmean(Q[max(0, k - 1): k + 2]) if valid[k] else -np.inf for k in range(len(Q))])
    j = int(np.argmax(Qs))
    w = np.arange(max(0, j - 3), min(len(Q), j + 4))
    pw = np.clip(np.nan_to_num(Q[w]), 0, None)
    out["d_peak"] = float((d[w] * pw).sum() / pw.sum()) if pw.sum() > 0 else float(d[j])
    # noise of the profile from its own scatter away from the object and the aperture (the propagated
    # error is far too small: residual structure along the slit dominates)
    quiet = valid & (np.abs(d) > aper / 2 + 2) & (np.abs(d - d[j]) > aper / 2 + 2)
    if quiet.sum() >= 5:
        semp = 1.4826 * np.nanmedian(np.abs(Qs[quiet] - np.nanmedian(Qs[quiet])))
        base = np.nanmedian(Qs[quiet])
    else:
        semp, base = np.nan, 0.0
    semp = semp if np.isfinite(semp) and semp > 0 else np.nan
    out["peak_snr"] = float((Qs[j] - base) / semp) if np.isfinite(semp) else np.nan
    i0 = int(np.argmin(np.abs(d)))
    out["centre_snr"] = float((Qs[i0] - base) / semp) if np.isfinite(semp) and np.isfinite(Qs[i0]) else np.nan
    pos = np.clip(np.nan_to_num(Q), 0, None)
    a_c = pos[np.abs(d) <= aper / 2].sum()
    a_p = pos[np.abs(d - out["d_peak"]) <= aper / 2].sum()
    out["capture"] = float(a_c / a_p) if a_p > 0 else np.nan
    best = (np.nan, -np.inf)
    for k in range(1, len(Q) - 1):
        if valid[k] and abs(d[k] - out["d_peak"]) >= 5 and Qs[k] >= Qs[k - 1] and Qs[k] >= Qs[k + 1] and np.isfinite(semp):
            lo, hi = sorted((k, j))
            dip = np.nanmin(np.where(np.isfinite(Qs[lo: hi + 1]), Qs[lo: hi + 1], np.inf))
            s3 = (Qs[k] - base) / semp
            # a second object: clearly above the noise, at least 15% of the main peak, with a real dip in between
            if s3 >= 8 and (Qs[k] - base) >= 0.15 * (Qs[j] - base) and (Qs[k] - dip) >= 0.5 * (Qs[k] - base) and s3 > best[1]:
                best = (float(d[k]), float(s3))
    if np.isfinite(best[0]):
        out["d_second"], out["second_snr"] = best
    return out, valid


def object_flags(o, trace, gm) -> dict | None:
    """o: one object of frames.load_frames; trace: the mask's trace or None; gm: dict(lo, hi) = wavelength range used."""
    if o is None or not np.isfinite(o["extpos"]):
        return None
    S, E, K, wave = o["sum"], o["sig"], o["sky"], o["wave"]
    nx = S.shape[1]
    tr = trace if trace is not None and len(trace) == nx else np.zeros(nx)
    aper = o["aper"] if np.isfinite(o["aper"]) and o["aper"] > 0 else 10.0
    bad = ~np.isfinite(S) | ~np.isfinite(E) | ~(E > 0)
    R, d = rectify(np.where(bad, np.nan, S), o["extpos"] + tr)
    RV, _ = rectify(np.where(bad, np.nan, E ** 2), o["extpos"] + tr)
    cols = (wave >= gm["lo"]) & (wave <= gm["hi"])
    if K is not None and K.shape == S.shape:
        skyc = np.nanmedian(K, axis=0)
        if np.isfinite(skyc[cols]).any():
            cols &= skyc <= np.nanpercentile(skyc[cols], 70)
    pr, _valid = profile(R, RV, d, cols, aper)
    seen = np.isfinite(pr["peak_snr"]) and pr["peak_snr"] >= 5
    return dict(f2d_has=1, f2d_offset=abs(pr["d_peak"]) if seen else np.nan, f2d_capture=pr["capture"] if seen else np.nan,
                f2d_peak_snr=pr["peak_snr"], f2d_centre_snr=pr["centre_snr"], f2d_second=int(np.isfinite(pr["d_second"])),
                f2d_second_off=abs(pr["d_second"] - pr["d_peak"]) if np.isfinite(pr["d_second"]) else np.nan, f2d_rows=pr["slit_rows"])


def mask_flags(archive: str, ids, gm) -> pd.DataFrame:
    """One row per id (in the order given); rows without frames have f2d_has = NaN like spectra absent from the training table."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        F = load_frames(archive, sorted({str(i) for i in ids}))
        rows = []
        for oid in ids:
            r = object_flags(F["objects"].get(str(oid)), F["trace"], gm)
            rows.append(r if r is not None else {c: np.nan for c in COLUMNS})
    return pd.DataFrame(rows, columns=COLUMNS)
