"""Flux-conserving rebinning of linear-wavelength MUSE spectra onto the log-lambda lattice.

For a new bin j with edges [E_j, E_{j+1}] (width O_j) overlapping native pixels i (width D_i,
overlap o_ij):
    flux_j = sum_i o_ij f_i / O_j                        (average flux density)
    var_j  = sum_i o_ij D_i sigma_i^2 / O_j^2            (variance of that average, treating the
                                                          sub-pixel pieces of one native pixel as
                                                          fully correlated -> information conserved)
    bad_j  = any contributing native pixel is bad, or the bin is not fully inside the native range
Cumulative integrals of piecewise-constant integrands make this O(n log n) with np.interp.
"""
from __future__ import annotations
import numpy as np

from .grid import LogLambdaGrid


def pixel_edges(wave: np.ndarray) -> np.ndarray:
    wave = np.asarray(wave, dtype=np.float64)
    mid = 0.5 * (wave[1:] + wave[:-1])
    first = wave[0] - (mid[0] - wave[0])
    last = wave[-1] + (wave[-1] - mid[-1])
    return np.concatenate([[first], mid, [last]])


def _cum(edges_native: np.ndarray, integrand: np.ndarray) -> np.ndarray:
    """cumulative integral at the native edges of a piecewise-constant integrand"""
    d = np.diff(edges_native)
    return np.concatenate([[0.0], np.cumsum(integrand * d)])


def rebin_to_lattice(wave, flux, error, bad, grid: LogLambdaGrid):
    """Returns (flux_l, ivar_l, bad_l) on the lattice.  `bad` marks unusable native pixels."""
    wave = np.asarray(wave, dtype=np.float64)
    flux = np.asarray(flux, dtype=np.float64)
    error = np.asarray(error, dtype=np.float64)
    bad = np.asarray(bad, dtype=bool)
    e_nat = pixel_edges(wave)
    d_nat = np.diff(e_nat)
    f = np.where(bad, 0.0, flux)
    var_d = np.where(bad, 0.0, error ** 2) * d_nat          # sigma_i^2 * D_i  (piecewise constant)
    F = _cum(e_nat, f)
    G = _cum(e_nat, var_d)
    B = _cum(e_nat, bad.astype(np.float64))
    E = grid.edges_wave
    O = np.diff(E)
    Fe = np.interp(E, e_nat, F)
    Ge = np.interp(E, e_nat, G)
    Be = np.interp(E, e_nat, B)
    flux_l = np.diff(Fe) / O
    var_l = np.diff(Ge) / O ** 2
    bad_l = (np.diff(Be) > 1e-6 * O) | (E[:-1] < e_nat[0]) | (E[1:] > e_nat[-1]) | ~(var_l > 0)
    ivar_l = np.where(bad_l, 0.0, 1.0 / np.where(var_l > 0, var_l, 1.0))
    flux_l = np.where(bad_l, 0.0, flux_l)
    return flux_l, ivar_l, bad_l


def rebin_flux(wave, flux, grid: LogLambdaGrid) -> np.ndarray:
    """Flux-only rebin (for the archived model column); non-finite inputs are treated as zero."""
    flux = np.asarray(flux, dtype=np.float64)
    good = np.isfinite(flux)
    fl, _, _ = rebin_to_lattice(wave, np.where(good, flux, 0.0), np.ones_like(flux), ~good, grid)
    return fl
