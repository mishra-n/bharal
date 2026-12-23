"""Instrument profiles: everything about a spectrograph setup that the engine needs, in one small file
(configs/instruments/<name>.yaml), so that no code has to name an instrument.

A profile holds the observed-frame lattice (first wavelength, length; the step is a whole fraction of 1e-4
dex), the wavelength range to use and the telluric band to skip, the native pixel size and starting
wavelength (used to recognise the setup from a file), and `trained_as`: the setup whose learned parts
(soft-weight network input, ranker's setup label) stand in for this one until models are trained without
any setup label.  The three profiles written from configs/slit.yaml reproduce today's settings exactly.

    prof = load("IMACS_200l")            # by name, or a path to a yaml file
    cfg = apply(cfg, prof)               # adds the profile to an engine config (grids, usable range, alias)
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PROFILE_DIR = os.path.join(HERE, "..", "configs", "instruments")


@dataclass
class Instrument:
    name: str
    loglam0: float                 # log10(Angstrom) of the first lattice pixel
    npix: int                      # number of lattice pixels
    usable_lo: float               # wavelength range used in the fits (Angstrom)
    usable_hi: float
    pixel_A: float                 # native pixel size (Angstrom)
    wave_start: float              # native first wavelength (Angstrom)
    trained_as: str = ""           # trained setup that stands in for the learned parts ("" = this one)
    telluric: list = field(default_factory=lambda: [7588.0, 7684.0])
    dloglam: float = 1.0e-4        # lattice step; the SDSS eigenspectra fix it at 1e-4 dex (69 km/s)
    fwhm_kms: float | None = None  # spectral resolution if known (not used by the frozen models)
    reader: str = "gui_spec1d"     # zauto.slit_io reader: gui_spec1d (GUI files) or carpy_reduction
    vacuum: bool = True
    note: str = ""

    @property
    def wave(self) -> np.ndarray:
        return 10.0 ** (self.loglam0 + self.dloglam * np.arange(self.npix))

    @property
    def pixel_kms(self) -> float:
        """Native pixel as a velocity at the middle of the usable range."""
        return 299792.458 * self.pixel_A / (0.5 * (self.usable_lo + self.usable_hi))


def load(name_or_path: str) -> Instrument:
    path = name_or_path if os.path.exists(name_or_path) else os.path.join(PROFILE_DIR, name_or_path + ".yaml")
    d = yaml.safe_load(open(path))
    return Instrument(**d)


def save(prof: Instrument, path: str | None = None) -> str:
    path = path or os.path.join(PROFILE_DIR, prof.name + ".yaml")
    yaml.safe_dump(asdict(prof), open(path, "w"), sort_keys=False)
    return path


def available() -> list:
    return sorted(f[:-5] for f in os.listdir(PROFILE_DIR) if f.endswith(".yaml"))


def apply(cfg: dict, prof: Instrument) -> dict:
    """The engine config with this profile added (nothing existing is changed)."""
    assert abs(prof.dloglam - 1e-4) < 1e-12, "the frozen models use a 1e-4 dex lattice; other steps need the templates and networks rebuilt"
    cfg = dict(cfg)
    cfg["grids"] = dict(cfg.get("grids", {}))
    cfg["grids"][prof.name] = {"loglam0": prof.loglam0, "npix": prof.npix}
    cfg["gui_automask"] = dict(cfg.get("gui_automask", {}))
    cfg["gui_automask"][prof.name] = {"lo": prof.usable_lo, "hi": prof.usable_hi}
    cfg["gui_automask"].setdefault("a_band", list(prof.telluric))
    cfg["native"] = dict(cfg.get("native", {}))
    cfg["native"][prof.name] = [prof.pixel_A, prof.wave_start]
    if prof.trained_as and prof.trained_as != prof.name:
        cfg["setup_alias"] = dict(cfg.get("setup_alias") or {})
        cfg["setup_alias"][prof.name] = prof.trained_as
    return cfg


def for_range(name: str, wave_lo: float, wave_hi: float, pixel_A: float, usable=None, trained_as: str = "", **kw) -> Instrument:
    """A profile for spectra covering wave_lo..wave_hi (Angstrom): the lattice starts on a multiple of the step."""
    l0 = np.ceil(np.log10(wave_lo) / 1e-4) * 1e-4
    n = int(np.floor((np.log10(wave_hi) - l0) / 1e-4)) + 1
    lo, hi = usable or (wave_lo, wave_hi)
    return Instrument(name=name, loglam0=float(round(l0, 4)), npix=n, usable_lo=float(lo), usable_hi=float(hi), pixel_A=float(pixel_A),
                      wave_start=float(wave_lo), trained_as=trained_as, **kw)
