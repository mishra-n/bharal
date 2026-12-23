"""Automatic mask for slit spectra: which 25-pixel blocks of the lattice a reviewer would keep.

Trained on reviewers' masks (scripts/p1_03_automask.py). A new spectrum is scored by the average of the
fold models, which is also how spectra from fields outside the training folds were scored.
"""
from __future__ import annotations

import glob
import os

import lightgbm as lgb
import numpy as np
from scipy.ndimage import uniform_filter1d

BLOCK = 25            # lattice pixels per block (about 1,700 km/s)
RULE_RATIO = 3.0
SETUP_ID = {"LDSS3": 0, "IMACS_150l": 1, "IMACS_200l": 2, "IMACS_muggs": 2}


def block_features(flux, ivar, gui, wl):
    """Per-block features for a batch [N, npix] -> arrays [N, nblock, nfeat], plus block bookkeeping."""
    N, npix = flux.shape
    nb = npix // BLOCK
    cut = nb * BLOCK
    ok = (ivar[:, :cut] > 0) & (gui[:, :cut] > 0)
    f = np.where(ok, flux[:, :cut], np.nan).reshape(N, nb, BLOCK)
    s = np.where(ok, 1.0 / np.sqrt(np.where(ivar[:, :cut] > 0, ivar[:, :cut], 1.0)), np.nan).reshape(N, nb, BLOCK)
    with np.errstate(all="ignore"):
        fmed = np.nanmedian(f, axis=2)
        smed = np.nanmedian(s, axis=2)
        nok = ok.reshape(N, nb, BLOCK).sum(axis=2)
        best = np.nanpercentile(smed, 10, axis=1, keepdims=True)
        err_ratio = smed / best
        spec_med = np.nanmedian(fmed, axis=1, keepdims=True)
        spec_sig = np.nanmedian(smed, axis=1, keepdims=True)
        snr = fmed / smed
        rel_flux = (fmed - spec_med) / spec_sig
        z = (f - fmed[:, :, None]) / s
        out_pos = np.nanmean(z > 5, axis=2)
        out_neg = np.nanmean(z < -5, axis=2)
        scatter = np.nanstd(z, axis=2)
        neg = np.nanmean(f < -2 * s, axis=2)
    wlb = wl[:cut].reshape(nb, BLOCK).mean(axis=1)
    has = nok > 0
    first = np.argmax(has, axis=1)[:, None]
    last = (nb - 1 - np.argmax(has[:, ::-1], axis=1))[:, None]
    j = np.arange(nb)[None, :]
    feats = [np.broadcast_to(wlb[None, :], (N, nb)), err_ratio, snr, rel_flux, out_pos, out_neg, scatter, neg,
             (j - first).astype(float), (last - j).astype(float), nok / BLOCK,
             np.broadcast_to(np.nanmedian(snr, axis=1, keepdims=True), (N, nb))]
    names = ["wave", "err_ratio", "snr", "rel_flux", "out_pos", "out_neg", "scatter", "neg_frac", "from_blue", "from_red",
             "frac_usable", "spec_snr"]
    # context: the same quantities smoothed over five blocks
    for k in (1, 2, 3):
        a = np.nan_to_num(feats[k], nan=0.0, posinf=0.0, neginf=0.0)
        feats.append(uniform_filter1d(a, size=5, axis=1, mode="nearest"))
        names.append(names[k] + "_sm5")
    X = np.stack([np.nan_to_num(np.asarray(a, dtype=np.float32), nan=-99.0, posinf=1e6, neginf=-1e6) for a in feats], axis=2)
    return X, names, has, nb, err_ratio


def load_models(model_dir: str):
    files = sorted(glob.glob(os.path.join(model_dir, "automask_fold*.txt")))
    if not files:
        raise FileNotFoundError(f"no automask models in {model_dir}")
    return [lgb.Booster(model_file=f) for f in files]


def predict_keep(models, flux, ivar, gui, wl, setup: str) -> np.ndarray:
    """Probability [N, nblock] that each block is kept, averaged over the fold models."""
    X, _names, _has, nb, _er = block_features(flux, ivar, gui, wl)
    Xa = np.concatenate([X, np.full(X.shape[:2] + (1,), SETUP_ID[setup], np.float32)], axis=2).reshape(-1, X.shape[2] + 1)
    return np.mean([m.predict(Xa) for m in models], axis=0).reshape(X.shape[0], nb).astype(np.float32)


def masks_from_keep(p_keep, gui, thresholds: dict) -> dict:
    """Pixel masks from block probabilities: {name: [N, npix] uint8}, always inside the GUI cut."""
    out = {}
    for name, thr in thresholds.items():
        m = np.zeros_like(gui)
        m[:, : p_keep.shape[1] * BLOCK] = np.repeat(p_keep > thr, BLOCK, axis=1)
        out[name] = m & gui
    return out


def make_masks(spec: dict, gui, usable, wave, probs: dict) -> dict:
    """Pixel masks from a method's recipe (configs/methods/*.yaml), in the recipe's order.

    kinds: gui (the GUI wavelength cut), none (every usable pixel), window (gui cut inside lo..hi),
    keep (blocks whose probability in probs[source] exceeds thr, inside the GUI cut)."""
    out = {}
    for name, r in spec.items():
        if r["kind"] == "gui":
            out[name] = gui
        elif r["kind"] == "none":
            out[name] = usable
        elif r["kind"] == "window":
            out[name] = gui & ((wave >= r["lo"]) & (wave <= r["hi"]))[None, :].astype(gui.dtype)
        elif r["kind"] == "soft":          # block weights between 0 and 1 (probs[source]), inside the GUI cut
            w = np.zeros(gui.shape, np.float32)
            pk = probs[r["source"]]
            w[:, : pk.shape[1] * BLOCK] = np.repeat(pk, BLOCK, axis=1)
            out[name] = w * (gui > 0)
        elif r["kind"] == "pixel":         # per-pixel weights stored as they are (probs[source] is [N, npix]), inside the GUI cut
            out[name] = probs[r["source"]].astype(np.float32) * (gui > 0)
        elif r["kind"] == "keep":
            out[name] = masks_from_keep(probs[r["source"]], gui, {name: r["thr"]})[name]
        else:
            raise ValueError(f"unknown mask kind {r['kind']!r}")
    return out
