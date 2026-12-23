"""Redshift candidates and their evidence for a batch of spectra on one lattice.

Used by the training scripts and by the engine, so both see exactly the same features.
"""
from __future__ import annotations

import warnings

import numpy as np

from .evidence import (BROAD_NAMES, BROAD_SIGMA_PIX, FINDER_LINES, KEY_LINES, LINE_LOGLAM, LINE_NAMES, SHAPE_NAMES, break_snr, broad_features,
                       emission_peaks, line_features, line_snr_spectrum, shape_features, shape_spectra, top_minima)

warnings.filterwarnings("ignore", category=RuntimeWarning)
CLASSES = ["galaxy", "qso", "star", "latis"]
MASKS = ["learned", "strict", "gui"]
LF = 9               # source code of the line finder
MERGE = 4            # candidates of one class within this many lattice pixels are one candidate
LOOK = 3             # chi2 of a candidate under a mask = lowest value within this many pixels
LN10 = float(np.log(10.0))
TRIM_BLOCK = 25         # lattice pixels per block for the trimmed fit (same as the mask blocks)

RR_STARS = ["A", "B", "CV", "F", "G", "K", "M", "WD"]


def columns(mask_names=MASKS, opts=None):
    opts = opts or {}
    extra = (["xr_gal", "xr_galpref", "xr_qso", "xr_star", "xr_startype"] if opts.get("redrock") else []) \
        + (["xr_arch"] if opts.get("redrock") and opts.get("archetype") else []) \
        + (["trim_chi", "trim_d"] if opts.get("trimmed") else []) \
        + (["s2_has", "s2_recentred", "s2_dchi", "s2_rank"] + [f"snr2_{ln}" for ln in LINE_NAMES] if opts.get("second") else []) \
        + (list(SHAPE_NAMES) if opts.get("shape") else [])
    return (["i", "cls", "m", "z", "from_lf", "n_top1", "n_topk"]
            + [f"{q}_{mn}" for mn in mask_names for q in ("dchi_g", "dchi_c", "gain", "rank")]
            + [f"{q}_{mn}" for mn in mask_names for q in ("redchi", "dof")]
            + [f"snr_{ln}" for ln in LINE_NAMES] + [f"keep_{ln}" for ln in KEY_LINES]
            + ["break_snr", "spec_snr", "scale_med", "keep_frac", "n_cand", "cov_blue", "cov_red"]
            + [f"bsnr_{ln}" for ln in BROAD_NAMES] + [f"xchi_{c}" for c in CLASSES] + extra + ["z_ref", "z_err"])


COLUMNS = columns()
INT_COLUMNS = ("i", "cls", "m", "from_lf", "n_top1", "n_topk", "n_cand")
NOT_FEATURES = ("i", "m", "z_ref", "z_err")


def poly_chi2(P, f, W):
    """chi2 of the best featureless (polynomial-only) fit."""
    Q = np.einsum("kp,bp,lp->bkl", P, W, P)
    c = np.einsum("kp,bp->bk", P, W * f)
    d = np.einsum("bkk->bk", Q).max(axis=1)
    Q = Q + (1e-12 * d + 1e-300)[:, None, None] * np.eye(P.shape[0])[None]
    sol = np.linalg.solve(Q, c[:, :, None])[:, :, 0]
    return (W * f * f).sum(axis=1) - (sol * c).sum(axis=1)


def build(like, f, iv, masks: dict, ev: dict, ids, extra: dict | None = None, opts: dict | None = None, second=None, arch=None) -> np.ndarray:
    """Candidates of a batch.  f, iv: [B, npix] float64; masks: {name: [B, npix]}, the FIRST one is the
    reference mask (line-finder snapping, mask status of lines, sub-pixel redshift); a mask called
    "gui" is the denominator of keep_frac if present.  ids: [B] integers written to column "i".
    Returns a float32 array with columns columns(list(masks))."""
    MASKS = list(masks)
    REF = MASKS[0]
    opts = opts or {}
    COLUMNS = columns(MASKS, opts)
    full = masks.get("gui", masks[REF])
    grid, zlat = like.grid, like.zlat
    P = like.P.numpy()
    g_lo, g_hi = like.m_range("galaxy")
    finder_loglam = [LINE_LOGLAM[LINE_NAMES.index(n)] for n in FINDER_LINES]
    key_idx = [LINE_NAMES.index(n) for n in KEY_LINES]
    B = f.shape[0]
    snr, scale = line_snr_spectrum(f, iv, sigma_pix=ev["line_sigma_pix"])
    snr_b, _ = line_snr_spectrum(f, iv, sigma_pix=BROAD_SIGMA_PIX, cont_size=601, scale_size=901)
    chi2, dof, cpoly = {}, {}, {}
    for mn in MASKS:
        r = like.scan(f, iv, masks[mn], classes=CLASSES, want_coef=False)
        chi2[mn], dof[mn] = r.chi2, r.dof
        cpoly[mn] = poly_chi2(P, f, iv * masks[mn])
    rr = None
    if opts.get("redrock"):                 # DESI Redrock sets, reference mask only: evidence and extra galaxy candidates
        rr = like.scan(f, iv, masks[REF], classes=[n for n in like.T if n.startswith("rr_")], want_coef=False).chi2
    shp = shape_spectra(f, iv, sigma_pix=ev["line_sigma_pix"]) if opts.get("shape") else None
    s2 = None
    if opts.get("second"):                  # a second extraction of each spectrum (zauto.second): evidence and extra candidates
        if second is None:
            s2 = dict(has=np.zeros(B, bool), rec=np.zeros(B, bool))
        else:
            f2, iv2, has2, rec2 = second
            m2 = masks[REF] * (iv2 > 0)
            r2 = like.scan(f2, iv2, m2, classes=CLASSES, want_coef=False)
            s2 = dict(has=np.asarray(has2, bool), rec=np.asarray(rec2, bool), snr=line_snr_spectrum(f2, iv2, sigma_pix=ev["line_sigma_pix"])[0],
                      chi=r2.chi2, dof=r2.dof, mask=m2)
    pending = []                            # (row offset in `out`, spectrum j, classes, lattice indices) for the trimmed fit
    pend_arch = []                          # the same for the archetype check
    out = []
    for j in range(B):
        # ---- candidates: (class, lattice index, source, rank within source)
        c_cls, c_m, c_src, c_rank = [], [], [], []
        for mi, mn in enumerate(MASKS):
            for ci, cn in enumerate(CLASSES):
                ii, _ = top_minima(chi2[mn][cn][j], k=ev["top_k"])
                for rk, i in enumerate(ii):
                    if i >= 0:
                        c_cls.append(ci); c_m.append(int(i)); c_src.append(mi); c_rank.append(rk)
        ref = chi2[REF]["galaxy"][j]
        for rk, p in enumerate(emission_peaks(snr[j], thresh=ev["finder_snr"], n=ev["finder_peaks"])):
            for ll in finder_loglam:
                m = int(round((grid.loglam0 + 1e-4 * p - ll - zlat.log1pz0) / 1e-4))
                if m < g_lo + 5 or m > g_hi - 5:
                    continue
                w = ref[m - 5: m + 6]
                if np.isfinite(w).any():
                    m = m - 5 + int(np.nanargmin(w))
                c_cls.append(0); c_m.append(m); c_src.append(LF); c_rank.append(rk)
        if rr is not None:
            for rk, m in enumerate(top_minima(rr["rr_gal10"][j], k=3)[0]):
                if m < g_lo + 5 or m > g_hi - 5:
                    continue
                w = ref[m - 5: m + 6]
                if np.isfinite(w).any():
                    m = m - 5 + int(np.nanargmin(w))
                c_cls.append(0); c_m.append(int(m)); c_src.append(LF); c_rank.append(rk)
        if s2 is not None and s2["has"][j]:          # the second extraction proposes galaxy redshifts too
            prop = [int(m) for m in top_minima(s2["chi"]["galaxy"][j], k=3)[0] if m >= 0]
            for p2 in emission_peaks(s2["snr"][j], thresh=ev["finder_snr"], n=2):
                prop += [int(round((grid.loglam0 + 1e-4 * p2 - ll - zlat.log1pz0) / 1e-4)) for ll in finder_loglam]
            for rk, m in enumerate(prop):
                if m < g_lo + 5 or m > g_hi - 5:
                    continue
                w = ref[m - 5: m + 6]
                if np.isfinite(w).any():
                    m = m - 5 + int(np.nanargmin(w))
                c_cls.append(0); c_m.append(int(m)); c_src.append(LF); c_rank.append(rk)
        # proposals from outside the template fit (extra[id] = lattice indices): snapped to the nearest
        # chi2 minimum of the reference mask, galaxy class inside its range, quasar class beyond it
        for rk, m in enumerate((extra or {}).get(int(ids[j]), [])):
            ci = 0 if m <= g_hi - 8 else 1
            lo_c, hi_c = like.m_range(CLASSES[ci])
            if m < lo_c + 8 or m > hi_c - 8:
                continue
            w = chi2[REF][CLASSES[ci]][j][m - 7: m + 8]
            if np.isfinite(w).any():
                m = m - 7 + int(np.nanargmin(w))
            c_cls.append(ci); c_m.append(int(m)); c_src.append(LF); c_rank.append(rk)
        c_cls, c_m, c_src, c_rank = map(np.asarray, (c_cls, c_m, c_src, c_rank))
        chi_ref = np.array([chi2[REF][CLASSES[c]][j][m] for c, m in zip(c_cls, c_m)], dtype=np.float64)
        chi_ref = np.where(np.isfinite(chi_ref), chi_ref, np.inf)
        order = np.lexsort((c_m, c_cls))
        reps, start = [], 0
        for q in range(1, len(order) + 1):
            if q == len(order) or c_cls[order[q]] != c_cls[order[q - 1]] or c_m[order[q]] - c_m[order[q - 1]] > MERGE:
                g = order[start:q]
                best = g[int(np.argmin(chi_ref[g]))]
                tmpl = c_src[g] != LF
                reps.append((c_cls[best], c_m[best], int((~tmpl).any()),
                             len(set(c_src[g][tmpl & (c_rank[g] == 0)])), len(set(c_src[g][tmpl]))))
                start = q
        reps = np.array(reps)
        k_cls, k_m = reps[:, 0], reps[:, 1]
        nc = len(reps)
        # ---- chi2 evidence per mask
        feat = np.full((nc, len(COLUMNS)), np.nan, dtype=np.float32)
        feat[:, 0], feat[:, 1], feat[:, 2] = ids[j], k_cls, k_m
        feat[:, 3] = zlat.z_at(k_m)
        feat[:, 4:7] = reps[:, 2:5]
        col = 7
        win = np.clip(k_m[:, None] + np.arange(-LOOK, LOOK + 1)[None, :], 0, zlat.n - 1)
        spec = []
        for mn in MASKS:
            v = np.full(nc, np.nan)
            for ci, cn in enumerate(CLASSES):
                s = k_cls == ci
                if s.any():
                    v[s] = np.nanmin(chi2[mn][cn][j][win[s]], axis=1)
            best = np.nanmin(v) if np.isfinite(v).any() else np.nan
            d = max(float(dof[mn][j]), 1.0)
            red = max(best / d, 1e-3) if np.isfinite(best) else 1.0
            bc = np.array([np.nanmin(v[k_cls == c]) for c in k_cls])
            feat[:, col] = (v - best) / red
            feat[:, col + 1] = (v - bc) / red
            feat[:, col + 2] = (cpoly[mn][j] - v) / red
            feat[:, col + 3] = np.argsort(np.argsort(np.where(np.isfinite(v), v, np.inf)))
            col += 4
            spec += [red, d]
        feat[:, col: col + len(spec)] = np.array(spec)[None, :]
        col += len(spec)
        # ---- line evidence
        l1pz = zlat.log1pz0 + 1e-4 * k_m
        ls, lk = line_features(snr[j], masks[REF][j], grid.loglam0, l1pz)
        feat[:, col: col + len(LINE_NAMES)] = ls
        col += len(LINE_NAMES)
        feat[:, col: col + len(KEY_LINES)] = lk[:, key_idx]
        col += len(KEY_LINES)
        feat[:, col] = break_snr(f[j], iv[j], grid.loglam0, l1pz)
        good = iv[j] > 0
        feat[:, col + 1] = np.median(f[j][good] * np.sqrt(iv[j][good])) if good.any() else 0.0
        feat[:, col + 2] = np.median(scale[j][good]) if good.any() else 1.0
        feat[:, col + 3] = masks[REF][j].sum() / max(1, full[j].sum())
        feat[:, col + 4] = nc
        gi = np.flatnonzero(good)                      # wavelength coverage of this spectrum (Angstrom)
        feat[:, col + 5] = 10 ** (grid.loglam0 + 1e-4 * gi[0]) if len(gi) else np.nan
        feat[:, col + 6] = 10 ** (grid.loglam0 + 1e-4 * gi[-1]) if len(gi) else np.nan
        col += 7
        feat[:, col: col + len(BROAD_NAMES)] = broad_features(snr_b[j], grid.loglam0, l1pz)
        col += len(BROAD_NAMES)
        # how every class fits at this same redshift, relative to the candidate's own class (reference mask)
        own = np.full(nc, np.nan)
        allc = np.full((nc, len(CLASSES)), np.nan)
        for ci, cn in enumerate(CLASSES):
            allc[:, ci] = np.nanmin(chi2[REF][cn][j][win], axis=1)
        own = allc[np.arange(nc), k_cls]
        feat[:, col: col + len(CLASSES)] = (allc - own[:, None]) / spec[0]
        col += len(CLASSES)
        if rr is not None:
            gal = np.nanmin(rr["rr_gal10"][j][win], axis=1)
            qso = np.fmin(np.nanmin(rr["rr_qso_loz"][j][win], axis=1), np.nanmin(rr["rr_qso_hiz"][j][win], axis=1))
            st = np.stack([np.nanmin(rr[f"rr_star_{t}"][j][win], axis=1) for t in RR_STARS], axis=1)
            stmin = np.nanmin(st, axis=1)
            feat[:, col] = (gal - own) / spec[0]
            feat[:, col + 1] = (gal - np.nanmin(rr["rr_gal10"][j])) / spec[0]
            feat[:, col + 2] = (qso - own) / spec[0]
            feat[:, col + 3] = (stmin - own) / spec[0]
            feat[:, col + 4] = np.where(np.isfinite(stmin), np.argmin(np.where(np.isfinite(st), st, np.inf), axis=1), -1)
            col += 5
        if rr is not None and opts.get("archetype"):
            pend_arch.append((len(out), j, k_m.copy(), col))
            col += 1
        if opts.get("trimmed"):
            pending.append((len(out), j, k_cls.copy(), k_m.copy()))
            col += 2
        if s2 is not None:
            feat[:, col], feat[:, col + 1] = float(s2["has"][j]), float(s2["rec"][j])
            if s2["has"][j]:
                v2 = np.full(nc, np.nan)
                for ci, cn in enumerate(CLASSES):
                    sc_ = k_cls == ci
                    if sc_.any():
                        v2[sc_] = np.nanmin(s2["chi"][cn][j][win[sc_]], axis=1)
                d2 = max(float(s2["dof"][j]), 1.0)
                allmin = np.nanmin([np.nanmin(s2["chi"][cn][j]) if np.isfinite(s2["chi"][cn][j]).any() else np.nan for cn in CLASSES])
                red2 = max(allmin / d2, 1e-3) if np.isfinite(allmin) else 1.0
                feat[:, col + 2] = (v2 - allmin) / red2
                feat[:, col + 3] = np.argsort(np.argsort(np.where(np.isfinite(v2), v2, np.inf)))
                feat[:, col + 4: col + 4 + len(LINE_NAMES)] = line_features(s2["snr"][j], s2["mask"][j], grid.loglam0, l1pz)[0]
            col += 4 + len(LINE_NAMES)
        if shp is not None:                         # shape of the strongest line, and the [O II] doublet test
            feat[:, col: col + len(SHAPE_NAMES)] = shape_features({k_: v_[j] for k_, v_ in shp.items()}, ls, grid.loglam0, l1pz)
            col += len(SHAPE_NAMES)
        # ---- sub-pixel redshift and its error from the chi2 curve under the learned mask
        red_l = spec[0]
        zr, ze = np.full(nc, np.nan), np.full(nc, np.nan)
        for q in range(nc):
            cur = chi2[REF][CLASSES[k_cls[q]]][j]
            w = cur[win[q]]
            if not np.isfinite(w).any():
                continue
            m0 = int(win[q][int(np.nanargmin(w))])
            zr[q] = zlat.z_at(m0)
            if 0 < m0 < zlat.n - 1 and np.isfinite(cur[m0 - 1]) and np.isfinite(cur[m0 + 1]):
                y0, y1, y2 = float(cur[m0 - 1]), float(cur[m0]), float(cur[m0 + 1])
                den = y0 - 2 * y1 + y2
                if den > 0:
                    dx = float(np.clip(0.5 * (y0 - y2) / den, -1, 1))
                    zr[q] = zlat.z_at(m0 + dx)
                    ze[q] = (1 + zr[q]) * LN10 * 1e-4 * np.sqrt(2.0 * red_l / den)
        feat[:, col], feat[:, col + 1] = zr, ze
        out.append(feat)
    if pending:                             # trimmed chi2: every candidate refit while ignoring its own worst blocks
        frac, ct = float(opts["trimmed"]), COLUMNS.index("trim_chi")
        nb = f.shape[1] // TRIM_BLOCK
        cut = nb * TRIM_BLOCK
        ndrop = max(1, int(round(frac * nb)))
        fullb = (full[:, :cut] > 0)
        npx_all = fullb.reshape(B, nb, TRIM_BLOCK).sum(axis=2)
        jj = np.concatenate([np.full(len(c), j) for _, j, c, _m in pending])
        cc = np.concatenate([c for _, _j, c, _m in pending])
        mm = np.concatenate([m for _, _j, _c, m in pending])
        val = np.full(len(jj), np.nan)
        for ci, cn in enumerate(CLASSES):
            idx = np.flatnonzero(cc == ci)
            for b0 in range(0, len(idx), 256):
                q = idx[b0: b0 + 256]
                fq, ivq = f[jj[q]], iv[jj[q]]
                base = (full[jj[q]] > 0).astype(np.float64)
                mk = base.copy()
                npx = npx_all[jj[q]]
                for _ in range(3):
                    model = like.fit_at_shift(fq, ivq, mk, cn, mm[q])["model"]
                    chi = (ivq * base * (fq - model) ** 2)[:, :cut].reshape(len(q), nb, TRIM_BLOCK).sum(axis=2)
                    per = np.where(npx > 0, chi / np.maximum(npx, 1), -np.inf)
                    keepb = np.ones((len(q), nb), bool)
                    np.put_along_axis(keepb, np.argsort(-per, axis=1)[:, :ndrop], False, axis=1)
                    mk = base.copy()
                    mk[:, :cut] *= np.repeat(keepb, TRIM_BLOCK, axis=1)
                kept = keepb & (npx > 0)
                val[q] = (chi * kept).sum(axis=1) / np.maximum((npx * kept).sum(axis=1), 1)
        pos = 0
        for oi, j, c, _m in pending:
            v = val[pos: pos + len(c)]; pos += len(c)
            out[oi][:, ct] = v
            out[oi][:, ct + 1] = v - np.nanmin(v) if np.isfinite(v).any() else np.nan
    if pend_arch and arch is not None:      # archetype check: is the Redrock fit at this redshift a physically plausible galaxy?
        # Redrock's galaxy file stores the coefficient vectors of the 20,000 synthetic galaxies its basis was
        # built from.  xr_arch = 1 - cosine between the fitted coefficients and the nearest of them: near 0 for a
        # plausible mix, large when the fit needs a combination no real galaxy has (a typical false minimum).
        a_lo, a_hi = like.m_range("rr_gal10")
        sc = like.T["rr_gal10"].scale
        A = np.asarray(arch, dtype=np.float64)
        A = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-30)
        jj = np.concatenate([np.full(len(m_), j) for _o, j, m_, _c in pend_arch])
        mm = np.concatenate([m_ for _o, _j, m_, _c in pend_arch])
        val = np.full(len(jj), np.nan)
        okm = np.flatnonzero((mm >= a_lo) & (mm <= a_hi))
        for b0 in range(0, len(okm), 256):
            q = okm[b0: b0 + 256]
            co = like.fit_at_shift(f[jj[q]], iv[jj[q]], masks[REF][jj[q]], "rr_gal10", mm[q])["coef"][:, : len(sc)] / sc[None, :]
            co = co / np.maximum(np.linalg.norm(co, axis=1, keepdims=True), 1e-30)
            val[q] = 1.0 - (co @ A.T).max(axis=1)
        pos = 0
        for oi, _j, m_, c_ in pend_arch:
            out[oi][:, c_] = val[pos: pos + len(m_)]; pos += len(m_)
    return np.concatenate(out)
