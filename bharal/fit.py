"""PCA redshift fits: the old GUI's fits (redshift.py), done for many redshifts at once in numpy. No Qt here.

At each redshift the spectrum is fitted by weighted least squares with the class's eigenspectra plus a quadratic in
pixel number.  Grids, weights, coverage rules and the degrees of freedom are those of redshift.py, so chi2_pdf and
the best redshift are the same (tests/test_fit.py compares the two).
"""
import os

import numpy as np

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# file, number of eigenspectra; pixels counted for the degrees of freedom and the number taken off, in a scan and in a
# single fit ('mask': unmasked pixels, 'all': every pixel, both only where the templates reach), as in redshift.py
CLASSES = {
    "galaxy": dict(file="eigen_galaxy.npy", n=4, scan=("mask", 7), one=("mask", 7)),
    "star": dict(file="eigen_star.npy", n=11, scan=("all", 11), one=("all", 13)),
    "quasar": dict(file="eigen_qso.npy", n=4, scan=("mask", 4), one=("all", 7)),
    "hizgal": dict(file="eigen_latis.npy", n=5, scan=("mask", 8), one=("mask", 8)),
}
_templates = {}


def templates(cls):
    if cls not in _templates:
        c = CLASSES[cls]
        a = np.load(os.path.join(DATA, c["file"]))
        order = np.argsort(a["wave"], kind="stable")
        _templates[cls] = (np.asarray(a["wave"], float)[order],
                           np.array([np.asarray(a["flux%d" % (i + 1)], float)[order] for i in range(c["n"])]))
    return _templates[cls]


def _weights(spec):
    flux, error = np.asarray(spec["flux"], float), np.asarray(spec["error"], float)
    good = np.isfinite(flux) & np.isfinite(error) & (error > 0)
    ivar = np.zeros(len(flux))
    ivar[good] = 1.0 / error[good] ** 2
    ivar *= np.asarray(spec["mask"], float) > 0
    return np.where(np.isfinite(flux), flux, 0.0), ivar


def _eigen(cls, rest):
    """Eigenspectra at rest wavelengths of any shape: [n, ...], and where the templates reach"""
    w, comps = templates(cls)
    pos = np.interp(rest, w, np.arange(len(w), dtype=float))
    i = np.minimum(pos.astype(np.int64), len(w) - 2)
    f = pos - i
    return comps[:, i] * (1.0 - f) + comps[:, i + 1] * f, (rest >= w[0]) & (rest <= w[-1])


def _solve(A, W, y):
    """Weighted least squares for a stack of problems. A [m, d, p], W [m, p], y [p]; returns coef [m, d], chi2 [m]"""
    AW = A * W[:, None, :]
    N = AW @ A.transpose(0, 2, 1)
    b = AW @ y
    s = np.sqrt(np.einsum("mii->mi", N))
    s = np.where(s > 0, s, 1.0)
    N = N / (s[:, :, None] * s[:, None, :])
    try:
        coef = np.linalg.solve(N, (b / s)[..., None])[..., 0] / s
        if not np.isfinite(coef).all():
            raise np.linalg.LinAlgError
    except np.linalg.LinAlgError:
        coef = (np.linalg.pinv(N, rcond=1e-13, hermitian=True) @ (b / s)[..., None])[..., 0] / s
    res = y - (coef[:, None, :] @ A)[:, 0, :]
    return coef, (W * res * res).sum(axis=1)


def _count(wave_sorted, w, z):
    """Pixels the templates reach at each redshift"""
    lo = np.searchsorted(wave_sorted, w[0] * (1.0 + z), side="left")
    hi = np.searchsorted(wave_sorted, w[-1] * (1.0 + z), side="right")
    return hi - lo


def scan(spec, cls, zs, chunk=128):
    """chi2 at every redshift in zs, as a table with the columns redshift.py writes"""
    zs = np.atleast_1d(np.asarray(zs, float))
    c = CLASSES[cls]
    n = c["n"]
    names = ["index", "z", "chi2", "chi2_pdf"] + ["eigen%d" % (i + 1) for i in range(n)] + ["fluxcal0", "fluxcal1", "fluxcal2"]
    out = np.zeros(len(zs), dtype=[(k, int if k == "index" else float) for k in names])
    out["index"], out["z"], out["chi2"], out["chi2_pdf"] = np.arange(len(zs)), zs, np.nan, np.inf

    flux, ivar = _weights(spec)
    wave = np.asarray(spec["wave"], float)
    use = ivar > 0
    if use.sum() < n + 3:
        return out
    npix = len(wave)
    unit = 1.0 / np.sqrt(np.median(ivar[use]))                      # work in units of the typical error
    y, iv, wv, x = flux[use] / unit, ivar[use] * unit ** 2, wave[use], np.arange(npix)[use] / npix
    P = np.array([np.ones(len(x)), x, x * x])
    kind, off = c["scan"]
    counted = np.sort(wave if kind == "all" else wave[np.asarray(spec["mask"], float) > 0])
    w = templates(cls)[0]
    for a in range(0, len(zs), chunk):
        z = zs[a:a + chunk]
        E, cov = _eigen(cls, wv[None, :] / (1.0 + z[:, None]))
        A = np.empty((len(z), n + 3, len(wv)))
        A[:, :n] = E.transpose(1, 0, 2)
        A[:, n:] = P
        coef, chi2 = _solve(A, iv * cov, y)
        dof = _count(counted, w, z) - float(off)
        ok = (dof > 0) & (cov.sum(axis=1) >= n + 3)
        s = slice(a, a + len(z))
        out["chi2"][s] = np.where(ok, chi2, np.nan)
        out["chi2_pdf"][s] = np.where(ok, chi2 / np.where(ok, dof, 1.0), np.inf)
        for i in range(n):
            out["eigen%d" % (i + 1)][s] = coef[:, i] * unit
        for i in range(3):
            out["fluxcal%d" % i][s] = coef[:, n + i] * unit / npix ** i
    return out


def fit_at(spec, cls, z):
    """Best fit at one redshift: (model, chi2_pdf). The model is NaN where the templates do not reach; None if no fit is possible"""
    if cls not in CLASSES or not np.isfinite(z) or z <= -0.9:
        return None, np.nan
    c = CLASSES[cls]
    n = c["n"]
    flux, ivar = _weights(spec)
    wave = np.asarray(spec["wave"], float)
    npix = len(wave)
    E, cov = _eigen(cls, wave / (1.0 + z))
    W = ivar * cov
    if (W > 0).sum() < n + 3:
        return None, np.nan
    unit = 1.0 / np.sqrt(np.median(W[W > 0]))
    x = np.arange(npix) / npix
    A = np.concatenate([E, [np.ones(npix), x, x * x]])
    coef, chi2 = _solve(A[None], (W * unit ** 2)[None], flux / unit)
    kind, off = c["one"]
    dof = float(((np.asarray(spec["mask"], float) > 0) & cov).sum() if kind == "mask" else cov.sum()) - off
    return np.where(cov, coef[0] @ A * unit, np.nan), chi2[0] / dof if dof > 0 else np.nan


def best(table):
    """Redshift with the lowest chi2_pdf (None if nothing could be fitted)"""
    c = np.asarray(table["chi2_pdf"], float)
    return float(table["z"][int(np.argmin(c))]) if len(c) and np.isfinite(c).any() and np.isfinite(c.min()) else None


def merge(old, new):
    """Two scans of the same class in one table, sorted, one entry per redshift; only the new one if the classes differ"""
    if old is None or old.dtype.names != new.dtype.names:
        return new
    both = np.concatenate([np.asarray(old, dtype=new.dtype), new])
    return both[np.unique(both["z"], return_index=True)[1]]


def fit_all(spec, cls):
    """The old 'r': scan the whole range of the class. Returns (table, best redshift)"""
    if cls == "galaxy":
        t = scan(spec, cls, np.arange(-0.01, 1.5, 0.0005))
        z = best(t)
        if z is not None:
            t = merge(t, scan(spec, cls, np.arange(z - 0.003, z + 0.003, 0.0001)))
    elif cls == "star":
        t = scan(spec, cls, np.arange(-0.01, 0.01, 0.0001))
    elif cls == "quasar":
        t = scan(spec, cls, np.arange(-0.01, 4.0, 0.001))
    else:
        t = scan(spec, cls, np.arange(2.5, 5.0, 0.0005))
    return t, best(t)


def fit_local(spec, cls, z):
    """The old 'l': scan close to z. Returns (table, best redshift)"""
    half, step = {"star": (0.001, 0.0001), "quasar": (0.01, 0.001)}.get(cls, (0.01, 0.0001))
    t = scan(spec, cls, np.arange(z - half, z + half, step))
    return t, best(t)
