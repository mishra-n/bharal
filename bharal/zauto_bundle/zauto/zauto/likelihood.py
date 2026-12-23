"""Template chi-square likelihoods.

* `TemplateLikelihood.scan`   : batched, vectorized chi2(z) on the posterior lattice for every
                                 template class (torch, float64, CPU).  A redshift is an integer
                                 shift of the template on the 1e-4 dex lattice; all sums of the
                                 form sum_p W[p] a[p] b[p+k] are matmuls of template windows.
* `TemplateLikelihood.scan_direct` : slow per-z reference on the NATIVE grid that mirrors
                                 `redshifting/redshift.py` (interpolated templates, quadratic in
                                 pixel index, coverage mask) -- used for reproduction tests.
* `refine` / `fit_at_z`        : native-grid fine fits around a candidate redshift.
"""
from __future__ import annotations
from dataclasses import dataclass, field

import numpy as np
import torch

from .constants import C_KMS
from .grid import LogLambdaGrid, ZLattice, template_shift
from .templates import TemplateSet, load_templates

# dof convention of the original GUI (chi2_pdf = chi2 / (sum(mask) - DOF_SUB))
DOF_SUB = {"galaxy": 7, "qso": 4, "star": 11, "latis": 8}


def legendre_basis(n: int, npoly: int) -> np.ndarray:
    x = np.linspace(-1.0, 1.0, n)
    P = [np.ones(n), x, 0.5 * (3 * x ** 2 - 1), 0.5 * (5 * x ** 3 - 3 * x)]
    return np.stack(P[:npoly])


@dataclass
class ScanResult:
    zlat: ZLattice
    chi2: dict                     # name -> [B, n_m] float32, NaN outside the class range
    chi2min: dict                  # name -> [B]
    argmin: dict                   # name -> [B] lattice index
    coef_best: dict                # name -> [B, ncomp+npoly] (unit-RMS template units)
    dof: np.ndarray                # [B] number of pixels with W > 0
    m_range: dict = field(default_factory=dict)   # name -> (m_lo, m_hi)

    def z_best(self, name):
        return self.zlat.z_at(self.argmin[name])


class TemplateLikelihood:
    def __init__(self, templates: dict | None = None, grid: LogLambdaGrid | None = None,
                 zlat: ZLattice | None = None, npoly: int = 3, dtype=torch.float64, ridge: float = 1e-12,
                 chunk_shifts: int = 3000):
        self.T = templates or load_templates()
        self.grid = grid or LogLambdaGrid()
        self.zlat = zlat or ZLattice()
        self.npoly = npoly
        self.dtype = dtype
        self.ridge = ridge
        self.chunk_shifts = chunk_shifts
        self.P = torch.tensor(legendre_basis(self.grid.npix, npoly), dtype=dtype)   # [npoly, npix]
        self._prep = {}
        for name, t in self.T.items():
            self._prep[name] = self._prepare(t)

    # ------------------------------------------------------------------ preparation
    def _prepare(self, t: TemplateSet) -> dict:
        off = template_shift(self.zlat, self.grid, t.loglam_rest0)
        m_lo = int(np.ceil(self.zlat.index_of(t.zmin)))
        m_hi = int(np.floor(self.zlat.index_of(t.zmax)))
        m_lo, m_hi = max(m_lo, 0), min(m_hi, self.zlat.n - 1)
        npix = self.grid.npix
        # window start (in template coords) for lattice index m:  q0 = -(m + off)
        q0_min, q0_max = -(m_hi + off), -(m_lo + off)
        L = max(0, -q0_min)
        R = max(0, q0_max + npix - t.nrest)
        comps = np.zeros((t.ncomp, L + t.nrest + R))
        comps[:, L: L + t.nrest] = t.comps
        Tp = torch.tensor(comps, dtype=self.dtype)
        windows = Tp.unfold(1, npix, 1)          # [ncomp, n_windows, npix] view
        s_lo, s_hi = q0_min + L, q0_max + L      # window rows for m_hi .. m_lo (s increases as m decreases)
        return dict(off=off, m_lo=m_lo, m_hi=m_hi, L=L, R=R, Tp=Tp, windows=windows, s_lo=s_lo, s_hi=s_hi)

    def m_range(self, name):
        p = self._prep[name]
        return p["m_lo"], p["m_hi"]

    # ------------------------------------------------------------------ lattice scan
    @torch.no_grad()
    def scan(self, flux, ivar, mask, classes=None, want_coef=True) -> ScanResult:
        """flux, ivar, mask: [B, npix] arrays on the lattice.  Returns chi2 on the posterior lattice."""
        classes = classes or list(self.T)
        y = torch.as_tensor(np.asarray(flux), dtype=self.dtype)
        W = torch.as_tensor(np.asarray(ivar) * np.asarray(mask), dtype=self.dtype)
        B, npix = y.shape
        dof = (W > 0).sum(dim=1).numpy()
        P = self.P
        Wy = W * y
        yy = (Wy * y).sum(dim=1)                                        # [B]
        WP = W[:, None, :] * P[None, :, :]                              # [B, npoly, npix]
        Q = torch.einsum("bkp,lp->bkl", WP, P)                          # [B, npoly, npoly]
        c = torch.einsum("bkp,bp->bk", WP, y)                           # [B, npoly]
        out_chi2, out_min, out_arg, out_coef, mr = {}, {}, {}, {}, {}
        for name in classes:
            p = self._prep[name]
            t = self.T[name]
            nc, d = t.ncomp, t.ncomp + self.npoly
            n_s = p["s_hi"] - p["s_lo"] + 1
            chi2_s = torch.empty((B, n_s), dtype=self.dtype)
            coef_s = torch.empty((B, n_s, d), dtype=self.dtype) if want_coef else None
            for c0 in range(0, n_s, self.chunk_shifts):
                c1 = min(n_s, c0 + self.chunk_shifts)
                win = p["windows"][:, p["s_lo"] + c0: p["s_lo"] + c1, :]          # [nc, ns, npix]
                ns = c1 - c0
                N = torch.empty((B, ns, d, d), dtype=self.dtype)
                b = torch.empty((B, ns, d), dtype=self.dtype)
                # template-template
                for i in range(nc):
                    for j in range(i, nc):
                        g = (win[i] * win[j]) @ W.T                                  # [ns, B]
                        N[:, :, i, j] = g.T
                        N[:, :, j, i] = g.T
                    cross = torch.einsum("sp,bkp->bsk", win[i], WP)               # [B, ns, npoly]
                    N[:, :, i, nc:] = cross
                    N[:, :, nc:, i] = cross
                    b[:, :, i] = (win[i] @ Wy.T).T
                N[:, :, nc:, nc:] = Q[:, None, :, :]
                b[:, :, nc:] = c[:, None, :]
                # tiny relative ridge: keeps systems with (nearly) empty template columns solvable
                # (templates outside their coverage are zero) without biasing normal fits
                dmax = torch.diagonal(N, dim1=-2, dim2=-1).amax(dim=-1, keepdim=True)          # [B, ns, 1]
                N = N + torch.diag_embed((self.ridge * dmax + 1e-300).expand(-1, -1, d))
                coef = torch.linalg.solve(N, b.unsqueeze(-1)).squeeze(-1)          # [B, ns, d]
                chi2_s[:, c0:c1] = (yy[:, None] - (coef * b).sum(dim=-1)).clamp(min=0.0)
                if want_coef:
                    coef_s[:, c0:c1] = coef
            # s -> m: m = m_hi - (s - s_lo)  => flip
            chi2_m = torch.flip(chi2_s, dims=[1])
            full = np.full((B, self.zlat.n), np.nan, dtype=np.float32)
            full[:, p["m_lo"]: p["m_hi"] + 1] = chi2_m.numpy().astype(np.float32)
            j = torch.argmin(chi2_m, dim=1)
            out_chi2[name] = full
            out_min[name] = chi2_m[torch.arange(B), j].numpy()
            out_arg[name] = (j.numpy() + p["m_lo"]).astype(np.int64)
            if want_coef:
                out_coef[name] = torch.flip(coef_s, dims=[1])[torch.arange(B), j].numpy()
            mr[name] = (p["m_lo"], p["m_hi"])
        return ScanResult(self.zlat, out_chi2, out_min, out_arg, out_coef, dof, mr)

    @torch.no_grad()
    def fit_at_shift(self, flux, ivar, mask, name: str, m) -> dict:
        """Least-squares fit of class `name` at lattice index m (scalar or [B]) for a batch on the lattice.
        Returns coef [B, ncomp+npoly] (unit-RMS template units + Legendre), chi2 [B], model [B, npix]."""
        y = torch.as_tensor(np.asarray(flux), dtype=self.dtype)
        W = torch.as_tensor(np.asarray(ivar) * np.asarray(mask), dtype=self.dtype)
        B, npix = y.shape
        m = np.broadcast_to(np.asarray(m, dtype=int), (B,))
        p = self._prep[name]; t = self.T[name]
        s = -(m + p["off"]) + p["L"]
        rows = torch.as_tensor(s)[:, None] + torch.arange(npix)[None, :]                   # [B, npix]
        Tw = p["Tp"][:, rows]                                                              # [nc, B, npix]
        A = torch.cat([Tw.permute(1, 0, 2), self.P[None].expand(B, -1, -1)], dim=1)       # [B, d, npix]
        Aw = A * W[:, None, :]
        N = Aw @ A.transpose(1, 2)
        b = (Aw @ y[:, :, None]).squeeze(-1)
        dmax = torch.diagonal(N, dim1=-2, dim2=-1).amax(dim=-1, keepdim=True)
        N = N + torch.diag_embed((self.ridge * dmax + 1e-300).expand(-1, A.shape[1]))
        coef = torch.linalg.solve(N, b.unsqueeze(-1)).squeeze(-1)
        model = (coef[:, None, :] @ A).squeeze(1)
        chi2 = (W * (y - model) ** 2).sum(dim=1)
        return dict(coef=coef.numpy(), chi2=chi2.numpy(), model=model.numpy(),
                    template_part=(coef[:, None, : t.ncomp] @ A[:, : t.ncomp]).squeeze(1).numpy(),
                    poly_part=(coef[:, None, t.ncomp:] @ A[:, t.ncomp:]).squeeze(1).numpy())

    def lattice_model(self, name: str, m: int, coef: np.ndarray) -> np.ndarray:
        """model spectrum on the observed lattice for class `name`, lattice index m, coefficients"""
        p = self._prep[name]
        t = self.T[name]
        s = -(m + p["off"]) + p["L"]
        win = p["Tp"][:, s: s + self.grid.npix].numpy()
        model = coef[: t.ncomp] @ win + coef[t.ncomp:] @ self.P.numpy()
        return model

    # ------------------------------------------------------------------ native-grid reference
    def scan_direct(self, wave, flux, error, mask, name: str, zs, poly="index") -> dict:
        """Per-z reference on the native grid.  poly='index' mirrors redshift.py exactly
        (1, i, i^2 in pixel index; coverage mask; original template units)."""
        t = self.T[name]
        wave = np.asarray(wave, float); flux = np.asarray(flux, float); error = np.asarray(error, float)
        mask = np.asarray(mask, float)
        good = np.isfinite(flux) & np.isfinite(error) & (error > 0) & (mask > 0)
        ivar = np.where(good, 1.0 / np.where(error > 0, error, 1.0) ** 2, 0.0)
        n = len(wave)
        if poly == "index":
            idx = np.arange(n, dtype=float)
            Pn = np.stack([np.ones(n), idx, idx ** 2])[: self.npoly]
        else:
            Pn = legendre_basis(n, self.npoly)
        zs = np.atleast_1d(np.asarray(zs, float))
        chi2 = np.empty(len(zs)); dofs = np.empty(len(zs)); coefs = np.empty((len(zs), t.ncomp + self.npoly))
        for k, z in enumerate(zs):
            eig = t.interp_native(wave / (1.0 + z))
            cov = eig[0] != -999.0
            w = ivar * cov
            A = np.concatenate([np.where(cov, eig, 0.0), Pn], axis=0)          # [d, n]
            Aw = A * w
            N = Aw @ A.T
            b = Aw @ flux
            try:
                coef = np.linalg.solve(N, b)
            except np.linalg.LinAlgError:
                coef = np.linalg.lstsq(N, b, rcond=None)[0]
            model = coef @ A
            chi2[k] = np.sum(w * (flux - model) ** 2)
            dofs[k] = (cov & good).sum() - DOF_SUB.get(name, A.shape[0])
            coefs[k] = coef
        return dict(z=zs, chi2=chi2, chi2_pdf=chi2 / np.maximum(dofs, 1), coef=coefs, dof=dofs)

    def fit_at_z(self, wave, flux, error, mask, name: str, z: float) -> dict:
        r = self.scan_direct(wave, flux, error, mask, name, [z], poly="legendre")
        t = self.T[name]
        eig = t.interp_native(np.asarray(wave, float) / (1.0 + z))
        cov = eig[0] != -999.0
        A = np.concatenate([np.where(cov, eig, 0.0), legendre_basis(len(wave), self.npoly)], axis=0)
        model = r["coef"][0] @ A
        return dict(z=z, chi2=float(r["chi2"][0]), dof=float(r["dof"][0]), coef=r["coef"][0], model=model, covered=cov)

    def refine(self, wave, flux, error, mask, name: str, z0: float, window_kms: float = 1500.0,
               step_kms: float = 5.0, coarse_step_kms: float = 75.0) -> dict:
        """Coarse-to-fine chi2 curve around z0 on the native grid; parabolic minimum and the
        Delta chi2 = 1 sigma.  Coarse pass over +-window_kms, fine pass (step_kms) around its minimum."""
        vc = np.arange(-window_kms, window_kms + 0.5 * coarse_step_kms, coarse_step_kms)
        zc = z0 + (1.0 + z0) * vc / C_KMS
        rc = self.scan_direct(wave, flux, error, mask, name, zc, poly="legendre")
        jc = int(np.argmin(rc["chi2"]))
        at_edge_coarse = jc == 0 or jc == len(zc) - 1
        vf = vc[jc] + np.arange(-coarse_step_kms * 1.2, coarse_step_kms * 1.2 + 0.5 * step_kms, step_kms)
        zs = z0 + (1.0 + z0) * vf / C_KMS
        r = self.scan_direct(wave, flux, error, mask, name, zs, poly="legendre")
        c = r["chi2"]
        j = int(np.argmin(c))
        if 0 < j < len(c) - 1:
            y0, y1, y2 = c[j - 1], c[j], c[j + 1]
            denom = (y0 - 2 * y1 + y2)
            dx = 0.5 * (y0 - y2) / denom if denom > 0 else 0.0
            dz = zs[1] - zs[0]
            z_best = zs[j] + dx * dz
            chi2_min = y1 - 0.25 * (y0 - y2) * dx if denom > 0 else y1
            sigma = dz / np.sqrt(denom) if denom > 0 else np.nan     # Delta chi2 = 1
        else:
            z_best, chi2_min, sigma = zs[j], c[j], np.nan
        return dict(z=float(z_best), sigma_z=float(sigma), chi2_min=float(chi2_min), zs=zs, chi2=c,
                    coef=r["coef"][j], at_edge=bool(at_edge_coarse or j == 0 or j == len(c) - 1))
