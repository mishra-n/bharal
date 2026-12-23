"""Rest-frame template sets (SDSS eigenspectra + LATIS) resampled onto the 1e-4 dex lattice.

Each TemplateSet holds `comps` [ncomp, nrest] on a rest-frame log-lambda grid starting at
`loglam_rest0` (a multiple of the lattice step), so that a redshift on the posterior lattice is an
integer pixel shift (see grid.template_shift).  Components are scaled to unit RMS over their
coverage; `scale` stores the factors so coefficients can be mapped back to the original units.
"""
from __future__ import annotations
from dataclasses import dataclass
import os

import numpy as np

from .constants import DLOGLAM

CLASS_TEMPLATES = ("galaxy", "qso", "star", "latis")
DEFAULT_DIR = "eigenspectra"
# redshift range (on the lattice) over which each template class is evaluated
CLASS_ZRANGE = {"galaxy": (-0.011, 3.0), "qso": (-0.011, 6.7), "star": (-0.005, 0.005), "latis": (1.8, 6.7)}
# number of components used by the original GUI scans
CLASS_NCOMP = {"galaxy": 4, "qso": 4, "star": 11, "latis": 5}


@dataclass
class TemplateSet:
    name: str
    loglam_rest0: float
    comps: np.ndarray          # [ncomp, nrest] float64, unit-RMS scaled
    scale: np.ndarray          # [ncomp] original-unit RMS (comps_original = comps * scale)
    covered: np.ndarray        # [nrest] bool
    wave_native: np.ndarray    # original template wavelength grid (for scan_direct / refine)
    comps_native: np.ndarray   # [ncomp, n_native] original units
    zmin: float
    zmax: float
    npoly: int = 3

    @property
    def ncomp(self) -> int:
        return self.comps.shape[0]

    @property
    def nrest(self) -> int:
        return self.comps.shape[1]

    @property
    def loglam_rest(self) -> np.ndarray:
        return self.loglam_rest0 + DLOGLAM * np.arange(self.nrest)

    @property
    def wave_rest(self) -> np.ndarray:
        return 10.0 ** self.loglam_rest

    def interp_native(self, wave_rest: np.ndarray, fill=-999.0) -> np.ndarray:
        """Original-unit components interpolated at rest wavelengths (mirrors redshift.py:
        linear interpolation, `fill` outside coverage)."""
        out = np.empty((self.ncomp, len(wave_rest)))
        for i in range(self.ncomp):
            out[i] = np.interp(wave_rest, self.wave_native, self.comps_native[i], left=fill, right=fill)
        return out


def _load_npy(name: str, tdir: str) -> np.ndarray:
    return np.load(os.path.join(tdir, name + ".npy"))


def _from_logspaced(arr, name, ncomp, zr) -> TemplateSet:
    loglam = arr["loglam"]
    d = np.diff(loglam)
    assert np.allclose(d, DLOGLAM, atol=1e-9), f"{name}: template grid is not {DLOGLAM} dex"
    l0 = float(loglam[0])
    if abs(l0 / DLOGLAM - round(l0 / DLOGLAM)) > 1e-6:
        raise ValueError(f"{name}: loglam0={l0} not a multiple of the lattice step")
    l0 = round(l0 / DLOGLAM) * DLOGLAM
    comps = np.stack([arr[f"flux{i+1}"].astype(np.float64) for i in range(ncomp)])
    scale = np.sqrt((comps ** 2).mean(axis=1))
    return TemplateSet(name=name, loglam_rest0=l0, comps=comps / scale[:, None], scale=scale,
                       covered=np.ones(comps.shape[1], bool), wave_native=10.0 ** loglam, comps_native=comps,
                       zmin=zr[0], zmax=zr[1])


def _from_linear(arr, name, ncomp, zr) -> TemplateSet:
    wave = arr["wave"].astype(np.float64)
    comps_native = np.stack([arr[f"flux{i+1}"].astype(np.float64) for i in range(ncomp)])
    l0 = np.ceil(np.log10(wave[0]) / DLOGLAM) * DLOGLAM
    l1 = np.floor(np.log10(wave[-1]) / DLOGLAM) * DLOGLAM
    n = int(round((l1 - l0) / DLOGLAM)) + 1
    wrest = 10.0 ** (l0 + DLOGLAM * np.arange(n))
    comps = np.stack([np.interp(wrest, wave, c) for c in comps_native])
    scale = np.sqrt((comps ** 2).mean(axis=1))
    return TemplateSet(name=name, loglam_rest0=float(l0), comps=comps / scale[:, None], scale=scale,
                       covered=np.ones(n, bool), wave_native=wave, comps_native=comps_native,
                       zmin=zr[0], zmax=zr[1])


def load_templates(tdir: str = DEFAULT_DIR, names=CLASS_TEMPLATES, zrange: dict | None = None) -> dict:
    """zrange: optional {class: (zmin, zmax)} replacing CLASS_ZRANGE (instrument dependent)."""
    zr = dict(CLASS_ZRANGE)
    if zrange:
        zr.update({k: tuple(v) for k, v in zrange.items()})
    out = {}
    for name in names:
        arr = _load_npy("eigen_" + name, tdir)
        ncomp = CLASS_NCOMP[name]
        if "loglam" in arr.dtype.names:
            out[name] = _from_logspaced(arr, name, ncomp, zr[name])
        else:
            out[name] = _from_linear(arr, name, ncomp, zr[name])
    return out


# ---------------------------------------------------------------- DESI Redrock templates
def _set_from_arrays(name, wave, comps_native, zr) -> TemplateSet:
    """A TemplateSet from components on any rest wavelength grid, averaged onto the 1e-4 dex lattice."""
    wave = np.asarray(wave, dtype=np.float64)
    comps_native = np.asarray(comps_native, dtype=np.float64)
    l0 = np.ceil(np.log10(wave[0]) / DLOGLAM + 1) * DLOGLAM
    l1 = np.floor(np.log10(wave[-1]) / DLOGLAM - 1) * DLOGLAM
    n = int(round((l1 - l0) / DLOGLAM)) + 1
    edges = 10.0 ** (l0 + DLOGLAM * (np.arange(n + 1) - 0.5))
    mid = 0.5 * (wave[1:] + wave[:-1])
    e_nat = np.concatenate([[wave[0] - (mid[0] - wave[0])], mid, [wave[-1] + (wave[-1] - mid[-1])]])
    comps = np.empty((comps_native.shape[0], n))
    for i, c in enumerate(comps_native):
        cum = np.concatenate([[0.0], np.cumsum(c * np.diff(e_nat))])
        comps[i] = np.diff(np.interp(edges, e_nat, cum)) / np.diff(edges)          # mean flux density in each lattice pixel
    scale = np.sqrt((comps ** 2).mean(axis=1))
    scale = np.where(scale > 0, scale, 1.0)
    return TemplateSet(name=name, loglam_rest0=float(round(l0 / DLOGLAM) * DLOGLAM), comps=comps / scale[:, None], scale=scale,
                       covered=np.ones(n, bool), wave_native=wave, comps_native=comps_native, zmin=zr[0], zmax=zr[1])


def load_redrock(tdir: str, zrange: dict | None = None, galaxy_ncomp=(10,)) -> dict:
    """DESI Redrock basis templates (github.com/desihub/redrock-templates, BSD-3) as TemplateSets.

    Names: rr_gal<n> (first n of the 10 galaxy components), rr_qso_loz, rr_qso_hiz, rr_star_<type>.
    Redshift ranges default to the engine's class ranges; the two quasar sets split at their own limits.
    """
    from astropy.io import fits
    zr = {"galaxy": (-0.011, 1.75), "qso_loz": (0.05, 1.6), "qso_hiz": (1.4, 4.5), "star": (-0.005, 0.005)}
    if zrange:
        zr.update({k: tuple(v) for k, v in zrange.items()})

    def read(fname):
        with fits.open(os.path.join(tdir, fname), memmap=False) as h:
            hd, d = h[0].header, np.asarray(h[0].data, dtype=np.float64)
        x = hd["CRVAL1"] + hd["CDELT1"] * np.arange(d.shape[1])
        return (10.0 ** x if hd.get("LOGLAM") else x), d

    out = {}
    w, d = read("rrtemplate-GALAXY-None-v2.6.fits")
    for n in galaxy_ncomp:
        out[f"rr_gal{n}"] = _set_from_arrays(f"rr_gal{n}", w, d[:n], zr["galaxy"])
    w, d = read("rrtemplate-QSO-LOZ-v1.1.fits")
    out["rr_qso_loz"] = _set_from_arrays("rr_qso_loz", w, d, zr["qso_loz"])
    w, d = read("rrtemplate-QSO-HIZ-v1.2.fits")
    out["rr_qso_hiz"] = _set_from_arrays("rr_qso_hiz", w, d, zr["qso_hiz"])
    for t in ("A", "B", "CV", "F", "G", "K", "M", "WD"):
        w, d = read(f"rrtemplate-STAR-{t}-v0.1.fits")
        out[f"rr_star_{t}"] = _set_from_arrays(f"rr_star_{t}", w, d, zr["star"])
    return out


def load_archetype_coef(tdir: str) -> np.ndarray:
    """Coefficient vectors [20000, 10] of the synthetic galaxies behind the Redrock galaxy basis (original template units)."""
    from astropy.io import fits
    with fits.open(os.path.join(tdir, "rrtemplate-GALAXY-None-v2.6.fits"), memmap=False) as h:
        return np.asarray(h["ARCHETYPE_COEFF"].data, dtype=np.float64)
