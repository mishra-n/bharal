"""Evidence for a redshift candidate that does not depend on the template fit.

Everything works on the 1e-4 dex log-lambda lattice, where a line of fixed velocity width has a fixed
width in pixels and a redshift is a shift of the whole line pattern.
"""
from __future__ import annotations

import warnings

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import convolve1d

DLOG = 1.0e-4

# (name, rest vacuum wavelength in Angstrom, kind): e = emission, a = absorption, b = either
LINES = [("OII", 3728.48, "e"), ("NeIII", 3869.86, "e"), ("CaK", 3934.78, "a"), ("CaH", 3969.59, "a"),
         ("Hd", 4102.89, "b"), ("Gband", 4305.61, "a"), ("Hg", 4341.68, "b"), ("Hb", 4862.68, "b"),
         ("OIII4960", 4960.30, "e"), ("OIII5008", 5008.24, "e"), ("Mgb", 5176.7, "a"), ("NaD", 5894.6, "a"),
         ("Ha", 6564.61, "b"), ("NII6585", 6585.27, "e"), ("SII6718", 6718.29, "e"), ("SII6733", 6732.67, "e"),
         ("MgII", 2799.12, "b"), ("CIII", 1908.73, "e"), ("CIV", 1549.48, "e"), ("Lya", 1215.67, "e"),
         ("CaT1", 8500.36, "a"), ("CaT2", 8544.44, "a"), ("CaT3", 8664.52, "a")]
LINE_NAMES = [l[0] for l in LINES]
LINE_LOGLAM = np.log10(np.array([l[1] for l in LINES]))
LINE_KIND = np.array([l[2] for l in LINES])
# broad emission lines (quasars): measured with a wide matched filter
BROAD = [("MgII", 2799.12), ("CIII", 1908.73), ("CIV", 1549.48), ("Lya", 1215.67), ("Hb", 4862.68), ("Ha", 6564.61)]
BROAD_NAMES = [l[0] for l in BROAD]
BROAD_LOGLAM = np.log10(np.array([l[1] for l in BROAD]))
BROAD_SIGMA_PIX = 14.0          # about 970 km/s sigma, 2,300 km/s FWHM
KEY_LINES = ["OII", "CaK", "CaH", "Hb", "OIII5008", "Ha"]          # lines whose mask status is kept as a feature
FINDER_LINES = ["Ha", "OIII5008", "Hb", "OII"]                     # identities tried for an unidentified emission peak


def sliding_median(a: np.ndarray, size: int, step: int = 10) -> np.ndarray:
    """Running NaN-median along axis 1, evaluated every `step` pixels and interpolated in between."""
    half = size // 2
    pad = np.pad(a, ((0, 0), (half, half)), mode="reflect")
    win = sliding_window_view(pad, size, axis=1)[:, ::step]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med = np.nanmedian(win, axis=2)
    x = np.arange(0, a.shape[1], step)
    xi = np.arange(a.shape[1])
    out = np.zeros(a.shape, dtype=float)
    for b in range(a.shape[0]):
        ok = np.isfinite(med[b])
        if ok.any():
            out[b] = np.interp(xi, x[ok], med[b][ok])
    return out


def line_snr_spectrum(flux, ivar, sigma_pix: float = 2.5, cont_size: int = 151, scale_size: int = 301):
    """Matched-filter signal-to-noise of an unresolved line centred on each lattice pixel.

    The continuum is a running median; the result is divided by the local scatter of the S/N itself
    (running MAD), so regions where sky residuals exceed the error array are down-weighted.
    Returns (snr [B, npix], local scale [B, npix]).  Positive = emission, negative = absorption.
    """
    flux = np.asarray(flux, dtype=np.float64)
    ivar = np.asarray(ivar, dtype=np.float64)
    ok = ivar > 0
    cont = sliding_median(np.where(ok, flux, np.nan), cont_size)
    r = np.where(ok, flux - cont, 0.0)
    half = int(np.ceil(4 * sigma_pix))
    k = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma_pix) ** 2)
    num = convolve1d(r * ivar, k, axis=1, mode="constant")
    den = convolve1d(ivar, k * k, axis=1, mode="constant")
    wgood = convolve1d(ok.astype(float), k, axis=1, mode="constant") / k.sum()
    snr = np.where((den > 0) & (wgood >= 0.5), num / np.sqrt(np.where(den > 0, den, 1.0)), np.nan)
    med = sliding_median(snr, scale_size)
    mad = sliding_median(np.abs(snr - med), scale_size)
    scale = np.clip(1.4826 * mad, 0.5, None)
    return (snr - med) / scale, scale


def broad_features(snr_row, loglam0: float, log1pz, half: int = 6):
    """Broad-line S/N (largest value within +-half pixels) of every line in BROAD for each candidate."""
    npix = len(snr_row)
    p = np.rint((BROAD_LOGLAM[None, :] + np.asarray(log1pz)[:, None] - loglam0) / DLOG).astype(int)
    inside = (p >= half) & (p < npix - half)
    pc = np.clip(p, half, npix - half - 1)
    win = snr_row[pc[:, :, None] + np.arange(-half, half + 1)[None, None, :]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hi = np.nanmax(win, axis=2)
    return np.where(inside, hi, np.nan)


def line_features(snr_row, keep_row, loglam0: float, log1pz, half: int = 2):
    """S/N of every line in LINES for each candidate redshift of one spectrum.

    Returns (snr [n, n_lines], keep [n, n_lines]).  snr is the extreme value within +-half pixels,
    signed by the line's kind; NaN where the line is off the spectrum or on unusable pixels.
    keep = the pixel is inside the automatic mask.
    """
    npix = len(snr_row)
    p = np.rint((LINE_LOGLAM[None, :] + np.asarray(log1pz)[:, None] - loglam0) / DLOG).astype(int)
    inside = (p >= half) & (p < npix - half)
    pc = np.clip(p, half, npix - half - 1)
    win = snr_row[pc[:, :, None] + np.arange(-half, half + 1)[None, None, :]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hi, lo = np.nanmax(win, axis=2), np.nanmin(win, axis=2)
    v = np.where(LINE_KIND[None, :] == "e", hi, np.where(LINE_KIND[None, :] == "a", lo, np.where(np.abs(hi) >= np.abs(lo), hi, lo)))
    v = np.where(inside, v, np.nan)
    return v, (keep_row[pc] > 0) & inside


def break_snr(flux_row, ivar_row, loglam0: float, log1pz):
    """Significance of the 4000 A break (mean flux 4000-4100 minus 3850-3950, rest) per candidate."""
    npix = len(flux_row)
    w = np.asarray(ivar_row, dtype=np.float64)
    cw = np.concatenate([[0.0], np.cumsum(w)])
    cfw = np.concatenate([[0.0], np.cumsum(w * flux_row)])
    cn = np.concatenate([[0.0], np.cumsum(w > 0)])
    log1pz = np.asarray(log1pz)

    def band(l1, l2):
        p1 = np.rint((np.log10(l1) + log1pz - loglam0) / DLOG).astype(int)
        p2 = np.rint((np.log10(l2) + log1pz - loglam0) / DLOG).astype(int)
        ok = (p1 >= 0) & (p2 <= npix)
        a, b = np.clip(p1, 0, npix), np.clip(p2, 0, npix)
        ws, fs, ns = cw[b] - cw[a], cfw[b] - cfw[a], cn[b] - cn[a]
        good = ok & (ns >= 0.5 * (p2 - p1)) & (ws > 0)
        ws = np.where(good, ws, 1.0)
        return np.where(good, fs / ws, np.nan), np.where(good, 1.0 / ws, np.nan)

    mb, vb = band(3850.0, 3950.0)
    mr, vr = band(4000.0, 4100.0)
    return (mr - mb) / np.sqrt(vb + vr)


def top_minima(chi2_row, k: int = 5, sep: int = 15):
    """Lattice indices and values of the k deepest local minima of a chi2 curve, at least `sep` pixels apart."""
    ok = np.isfinite(chi2_row)
    if ok.sum() < 3:
        return np.full(k, -1), np.full(k, np.nan)
    x = np.where(ok, chi2_row, np.inf)
    lm = np.zeros(len(x), bool)
    lm[1:-1] = (x[1:-1] <= x[:-2]) & (x[1:-1] <= x[2:])
    first, last = np.argmax(ok), len(x) - 1 - np.argmax(ok[::-1])
    lm[first], lm[last] = x[first] <= x[first + 1], x[last] <= x[last - 1]
    lm &= ok          # only points inside the class's redshift range can be minima (a run of non-finite
    #                   values used to count as "minima", which put out-of-range candidates in the list)
    idx = np.flatnonzero(lm)
    idx = idx[np.argsort(x[idx], kind="stable")]
    out = []
    for i in idx:
        if all(abs(i - j) > sep for j in out):
            out.append(i)
            if len(out) == k:
                break
    out = np.array(out + [-1] * (k - len(out)))
    return out, np.where(out >= 0, x[np.clip(out, 0, None)], np.nan)


def emission_peaks(snr_row, thresh: float = 5.0, n: int = 4, sep: int = 10):
    """Pixels of the n strongest emission peaks above `thresh`, at least `sep` pixels apart."""
    s = np.where(np.isfinite(snr_row), snr_row, -np.inf)
    cand = np.flatnonzero((s >= thresh) & (s >= np.roll(s, 1)) & (s >= np.roll(s, -1)))
    cand = cand[np.argsort(-s[cand], kind="stable")]
    out = []
    for i in cand:
        if all(abs(i - j) > sep for j in out):
            out.append(int(i))
            if len(out) == n:
                break
    return out


# ---------------------------------------------------------------- line shape (what a reviewer sees in a single line)
OII_SEP_PIX = float(np.log10(3729.875 / 3727.092) / DLOG)      # the [O II] doublet is 3.24 lattice pixels apart
SHAPE_NAMES = ["sh_narrow", "sh_broad", "sh_top_oii", "sh_oii_dbl"]


def _raw_filter(r, ivar, ok, kernel):
    num = convolve1d(r * ivar, kernel, axis=1, mode="constant")
    den = convolve1d(ivar, kernel * kernel, axis=1, mode="constant")
    wgood = convolve1d(ok.astype(float), kernel, axis=1, mode="constant") / kernel.sum()
    return np.where((den > 0) & (wgood >= 0.5), num / np.sqrt(np.where(den > 0, den, 1.0)), np.nan)


def shape_spectra(flux, ivar, sigma_pix: float = 2.5, cont_size: int = 151) -> dict:
    """Matched-filter S/N at every pixel for four line shapes: the standard single line, a narrower one, a broader
    one, and the [O II] doublet (two lines 3.24 pixels apart, 1 : 1.35).  Not divided by the local scatter:
    only ratios and differences between the four at one pixel are used."""
    flux = np.asarray(flux, dtype=np.float64)
    ivar = np.asarray(ivar, dtype=np.float64)
    ok = ivar > 0
    r = np.where(ok, flux - sliding_median(np.where(ok, flux, np.nan), cont_size), 0.0)
    x = np.arange(-14, 15, dtype=float)
    g = lambda s_, c=0.0: np.exp(-0.5 * ((x - c) / s_) ** 2)
    return {"std": _raw_filter(r, ivar, ok, g(sigma_pix)), "narrow": _raw_filter(r, ivar, ok, g(0.72 * sigma_pix)),
            "broad": _raw_filter(r, ivar, ok, g(1.4 * sigma_pix)),
            "oii": _raw_filter(r, ivar, ok, g(sigma_pix, -0.5 * OII_SEP_PIX) + 1.35 * g(sigma_pix, 0.5 * OII_SEP_PIX))}


def shape_features(shape_row: dict, snr_lines, loglam0: float, log1pz, half: int = 2):
    """Per candidate [n, 4]: for its strongest emission line (S/N >= 4 in snr_lines [n, n_lines]) the S/N with a
    narrower and a broader filter relative to the standard one (a doublet or a blend is broader than a single
    line), whether that line is [O II] under this redshift, and at the [O II] position the doublet filter's S/N
    minus the single-line filter's (positive for a real doublet)."""
    n = len(log1pz)
    out = np.full((n, len(SHAPE_NAMES)), np.nan, dtype=np.float32)
    npix = len(shape_row["std"])
    em = np.isin(LINE_KIND, ["e", "b"])
    s = np.where(em[None, :] & np.isfinite(snr_lines), snr_lines, -np.inf)
    top = np.argmax(s, axis=1)
    has = s[np.arange(n), top] >= 4.0
    p = np.rint((LINE_LOGLAM[None, :] + np.asarray(log1pz)[:, None] - loglam0) / DLOG).astype(int)
    i_oii = LINE_NAMES.index("OII")

    def peak(name, pix):
        pc = np.clip(pix, half, npix - half - 1)
        w = shape_row[name][pc[:, None] + np.arange(-half, half + 1)[None, :]]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            v = np.nanmax(w, axis=1)
        return np.where((pix >= half) & (pix < npix - half), v, np.nan)

    pt = p[np.arange(n), top]
    std = peak("std", pt)
    good = has & np.isfinite(std) & (std > 0)
    out[:, 0] = np.where(good, peak("narrow", pt) / np.where(good, std, 1.0), np.nan)
    out[:, 1] = np.where(good, peak("broad", pt) / np.where(good, std, 1.0), np.nan)
    out[:, 2] = np.where(has, (top == i_oii).astype(float), np.nan)
    po = p[:, i_oii]
    so = peak("std", po)
    out[:, 3] = np.where(np.isfinite(so) & (so >= 3.0), peak("oii", po) - so, np.nan)
    return out
