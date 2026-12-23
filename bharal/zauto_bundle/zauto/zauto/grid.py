"""Wavelength lattice, redshift lattice and the integer-shift bookkeeping between them."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from .constants import C_KMS, LN10, DLOGLAM, LOGLAM0, NPIX, ZLAT_LOG1PZ0, ZLAT_N


@dataclass(frozen=True)
class LogLambdaGrid:
    loglam0: float = LOGLAM0
    dloglam: float = DLOGLAM
    npix: int = NPIX

    @property
    def loglam(self) -> np.ndarray:
        return self.loglam0 + self.dloglam * np.arange(self.npix)

    @property
    def wave(self) -> np.ndarray:
        return 10.0 ** self.loglam

    @property
    def edges_loglam(self) -> np.ndarray:
        return self.loglam0 + self.dloglam * (np.arange(self.npix + 1) - 0.5)

    @property
    def edges_wave(self) -> np.ndarray:
        return 10.0 ** self.edges_loglam

    @property
    def dv_pixel(self) -> float:
        """velocity width of one pixel in km/s"""
        return C_KMS * LN10 * self.dloglam

    def pixel_of_wave(self, wave) -> np.ndarray:
        return (np.log10(np.asarray(wave, dtype=float)) - self.loglam0) / self.dloglam

    def loglam0_int(self) -> int:
        return int(round(self.loglam0 / self.dloglam))


@dataclass(frozen=True)
class ZLattice:
    """Posterior grid: log10(1+z) = log1pz0 + d*m,  m = 0..n-1"""
    log1pz0: float = ZLAT_LOG1PZ0
    d: float = DLOGLAM
    n: int = ZLAT_N

    @property
    def log1pz(self) -> np.ndarray:
        return self.log1pz0 + self.d * np.arange(self.n)

    @property
    def z(self) -> np.ndarray:
        return 10.0 ** self.log1pz - 1.0

    def index_of(self, z) -> np.ndarray:
        """fractional lattice index of redshift z"""
        return (np.log10(1.0 + np.asarray(z, dtype=float)) - self.log1pz0) / self.d

    def nearest(self, z) -> np.ndarray:
        return np.rint(self.index_of(z)).astype(int)

    def z_at(self, m) -> np.ndarray:
        return 10.0 ** (self.log1pz0 + self.d * np.asarray(m, dtype=float)) - 1.0

    def log1pz0_int(self) -> int:
        return int(round(self.log1pz0 / self.d))


def dv_kms(z_a, z_b) -> np.ndarray:
    """velocity difference (km/s) between two redshifts, relative to (1+z_b)"""
    z_a = np.asarray(z_a, dtype=float)
    z_b = np.asarray(z_b, dtype=float)
    return C_KMS * (z_a - z_b) / (1.0 + z_b)


def shift_redshift(z, k, dloglam=DLOGLAM):
    """redshift obtained by rolling a spectrum on the log grid by k pixels (k>0: to the red)"""
    return (1.0 + np.asarray(z, dtype=float)) * 10.0 ** (k * dloglam) - 1.0


def template_shift(zlat: ZLattice, grid: LogLambdaGrid, loglam_rest0: float) -> int:
    """For a template whose first rest-frame lattice pixel is at loglam_rest0 (a multiple of the
    lattice step), the observed pixel p at lattice redshift index m maps to rest pixel
    q = p - (m + offset) with offset = (log1pz0 - loglam0 + loglam_rest0)/d.  Returns offset."""
    off = (zlat.log1pz0 - grid.loglam0 + loglam_rest0) / grid.dloglam
    off_int = int(round(off))
    if abs(off - off_int) > 1e-6:
        raise ValueError(f"template rest grid not aligned with lattice: offset={off}")
    return off_int
