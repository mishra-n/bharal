"""The slit engine: spectra of a mask in; redshift, class, p_correct and a 2/1/0 flag out.

No human input and no language model.  It follows a frozen method recipe (configs/methods/<name>.yaml):
lattice -> learned weights / masks -> redshift network -> candidates and evidence -> ranker -> calibrated
probability -> flag.  Models come from scripts p1_03 / p3_05 / p4_02 (masks), p4_03 / p4_06 (networks)
and p1_05 (ranker, confidence, cut).  The same functions build the features here and in training.
"""
from __future__ import annotations

import glob
import json
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import yaml

from .automask import block_features, load_models, make_masks, predict_keep
from .candidates import INT_COLUMNS, build, columns
from .flags2d import mask_flags
from .second import mask_second
from .grid import LogLambdaGrid, ZLattice
from .likelihood import TemplateLikelihood
from .frames2d import mask_2d
from .nets import embed_2d, predict_2d_net, predict_redshift_net, predict_soft_weights, top_redshifts
from .nnbins import mask_classes, nn_features_arrays
from . import rank as rank_mod
from .rank import CLS_NAME, add_features, flags, summarize
from .resample import rebin_to_lattice
from .slit_io import iter_reduction, iter_spectra, read_alignbox
from .templates import load_archetype_coef, load_redrock, load_templates

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(HERE, "..", "configs", "slit.yaml")
N_LIST = 5
NET_FILES = {"nn": ("znet_fold*.pt", "v1"), "nn2": ("znn2_fold*_seed0.pt", "v2"), "nn3": ("znn3_fold*_seed0.pt", "v2"), "nn3r": ("znn3r_fold*_seed0.pt", "v2r"), "nn4": ("znn4_fold*_seed0.pt", "v2r"), "nn3rl": ("znn3rl_fold*_seed0.pt", "v2r"),
             "nn2db": ("znn2db_fold*.pt", "2d"), "nn2dc": ("znn2dc_fold*.pt", "2d"),         # 2d = the 2D-input network (needs the frames)
             "nn2dq": ("znn2dq_fold*.pt", "2dc")}                                            # 2dc = 2D-input with a class output (p4_13)
KINDS_2D = ("2d", "2dc")
KINDS_CLASS = ("v2", "v2r", "2dc")
ENSEMBLES = {"nne": ["nn", "nn3"], "nne2": ["nn", "nn3r"], "nne3": ["nn", "nn3", "nn3r"]}      # averages with no training of their own
SIDECAR = (["row", "id", "z_auto", "z_err", "class_auto", "p_correct", "quality_auto", "pc_galaxy", "pc_quasar", "pc_star", "pc_hizgal"]
           + [f"{q}_{k}" for k in range(2, N_LIST + 1) for q in ("z", "class", "weight")] + ["weight_1", "n_em", "n_abs", "keep_frac", "spec_snr"]
           + [f"prob_{k}" for k in range(1, N_LIST + 1)] + ["prob_none"])


class SlitEngine:
    def __init__(self, method: str, config: str | None = None, model_tag: str = "_final", threads: int = 8, per_setup_cut: bool = True, cut: float | None = None,
                 new_instrument: bool = False, learned: str | None = None):
        self.cfg = yaml.safe_load(open(config or DEFAULT_CONFIG))
        cdir = os.path.dirname(os.path.abspath(config or DEFAULT_CONFIG))
        home = os.environ.get("ZAUTO_HOME")            # a self-contained bundle (scripts/make_bundle.sh): models and templates under one folder
        if home:
            self.cfg["data_dir"] = os.path.join(home, "data")
            self.cfg["templates_dir"] = os.path.join(home, "eigenspectra")
            self.cfg["redrock_dir"] = os.path.join(home, "templates_redrock")
        self.method = method
        self.per_setup_cut = per_setup_cut
        self.cut_override = cut                        # a p_correct cut for a 2 chosen by the user (replaces the trained ones)
        self.recipe = yaml.safe_load(open(os.path.join(cdir, "methods", method + ".yaml")))
        D = self.cfg["data_dir"]
        self.shared = os.path.join(D, "models")                       # masks and networks
        self.model_dir = os.path.join(D, f"models_{method}{model_tag}")  # ranker, confidence, cut
        self.meta = json.load(open(os.path.join(self.model_dir, "slit_model.json")))
        self.ranker = lgb.Booster(model_file=os.path.join(self.model_dir, "slit_ranker.txt"))
        self.calibrator = lgb.Booster(model_file=os.path.join(self.model_dir, "slit_calibrator.txt"))
        # confidence for an instrument nothing was trained on (scripts/p8_01_new_instrument_conf.py): fitted on spectra of
        # setups that were themselves new to every learned part, so p_correct is not biased low there
        self.newinst = None
        if new_instrument:
            f_ = os.path.join(self.shared, f"newinst_conf_{method}.txt")
            self.newinst = (lgb.Booster(model_file=f_), json.load(open(f_ + ".json")))
        self.learned = learned
        self.progress = None                           # callable(done, total), called while the spectra are fitted
        self.keep_features, self.last_features = False, None      # True: keep every candidate with its evidence (zauto.learn needs it)
        if learned:                                    # a folder written by zauto.learn.save: ranker, confidence and cut learned from reviewed masks
            J = json.load(open(os.path.join(learned, "learned.json")))
            assert J["method"] == method, f"{learned} was learned on top of method {J['method']}, not {method}"
            self.ranker = lgb.Booster(model_file=os.path.join(learned, "ranker.txt"))
            self.newinst = (lgb.Booster(model_file=os.path.join(learned, "conf.txt")), J)
        f_ = os.path.join(self.model_dir, "alt_prob.json")
        self.alt_prob = json.load(open(f_)) if os.path.exists(f_) else None
        self.opts = self.recipe.get("evidence_extra") or {}
        self.templates = load_templates(self.cfg["templates_dir"], zrange=self.cfg["class_zrange"])
        if self.opts.get("redrock"):
            self.templates.update(load_redrock(self.cfg.get("redrock_dir", "templates_redrock"), galaxy_ncomp=(10,)))
        self.arch = load_archetype_coef(self.cfg.get("redrock_dir", "templates_redrock")) if self.opts.get("redrock") and self.opts.get("archetype") else None
        self.zlat = ZLattice()
        rank_mod.ALIAS.update(self.cfg.get("setup_alias") or {})
        self._like, self._boost = {}, {}
        torch.set_num_threads(threads)

    def cut_for(self, setup) -> float:
        """p_correct needed for a 2: the setup's own cut (99 % agreement with reviewers on that setup's held-out
        spectra) or, with per_setup_cut False or for a setup without one, the single cut over all setups."""
        if self.cut_override is not None:
            return float(self.cut_override)
        if self.newinst is not None:
            return float(self.newinst[1]["cut"])
        base = (self.cfg.get("setup_alias") or {}).get(setup, setup)
        base = {"IMACS_muggs": "IMACS_200l"}.get(base, base)
        if self.per_setup_cut and base in (self.meta.get("cut_setup") or {}):
            return float(self.meta["cut_setup"][base])
        return float(self.meta["cut_A"])

    def base(self, setup) -> str:
        """The trained setup that stands in for `setup` in the learned parts (itself for a trained one)."""
        return (self.cfg.get("setup_alias") or {}).get(setup, setup)

    def add_instrument(self, profile) -> str:
        """Register an instrument profile (zauto.instrument.Instrument or a path / name); returns its setup name."""
        from . import instrument as ins
        prof = profile if isinstance(profile, ins.Instrument) else ins.load(profile)
        self.cfg = ins.apply(self.cfg, prof)
        rank_mod.ALIAS.update(self.cfg.get("setup_alias") or {})
        self._like.pop(prof.name, None)
        return prof.name

    def grid(self, setup):
        g = self.cfg["grids"][setup]
        return LogLambdaGrid(loglam0=g["loglam0"], npix=g["npix"])

    def like(self, setup):
        if setup not in self._like:
            self._like[setup] = TemplateLikelihood(templates=self.templates, grid=self.grid(setup), zlat=self.zlat)
        return self._like[setup]

    def to_lattice(self, spectra, setup):
        """spectra: iterable of dicts with wave, flux, error.  Returns flux, ivar (float32), usable, GUI-cut mask."""
        grid = self.grid(setup)
        wl = grid.wave
        gm = self.cfg["gui_automask"][setup]
        a_lo, a_hi = self.cfg["gui_automask"]["a_band"]
        in_gui = (wl >= gm["lo"]) & (wl <= gm["hi"]) & ~((wl > a_lo) & (wl < a_hi))
        F, IV, US = [], [], []
        for a in spectra:
            fl, err = np.asarray(a["flux"], float), np.asarray(a["error"], float)
            bad = ~np.isfinite(fl) | ~np.isfinite(err) | ~(err > 0)
            sc = float(np.median(err[~bad])) if (~bad).any() else 1.0
            sc = sc if np.isfinite(sc) and sc > 0 else 1.0
            f, iv, bd = rebin_to_lattice(a["wave"], np.where(bad, 0.0, fl / sc), np.where(bad, 1.0, err / sc), bad, grid)
            F.append(f.astype(np.float32)); IV.append(iv.astype(np.float32)); US.append(~bd)
        US = np.stack(US)
        return np.stack(F), np.stack(IV), US.astype(np.uint8), (in_gui[None, :] & US).astype(np.uint8)

    def _probs(self, flux, ivar, gui, wave, setup):
        """Block probabilities / weights for every source the recipe's masks need."""
        need = {r["source"] for r in self.recipe["masks"].values() if r["kind"] in ("keep", "soft")}
        out = {}
        X = has = None
        for src in need:
            if src.startswith("p_soft"):
                if X is None:
                    X, _n, has, _nb, _e = block_features(flux, ivar, gui, wave)
                out[src] = predict_soft_weights(os.path.join(self.shared, f"softmask_{src[2:]}.pt"), X, has, self.base(setup))
            elif src == "p_keep":
                out[src] = predict_keep(load_models(self.shared), flux, ivar, gui, wave, self.base(setup))
            elif src == "p_success":
                if "success" not in self._boost:
                    self._boost["success"] = [lgb.Booster(model_file=f) for f in sorted(glob.glob(os.path.join(self.shared, "successmask_fold*.txt")))]
                out[src] = predict_keep(self._boost["success"], flux, ivar, gui, wave, self.base(setup))
            else:
                raise ValueError(f"no model for mask source {src!r}")
        return out

    def run_lattice(self, flux, ivar, usable, gui, setup, batch: int = 96, flags2d: pd.DataFrame | None = None, second=None, twod=None) -> pd.DataFrame:
        """One row per spectrum (index = position in the input arrays)."""
        ev, r = self.cfg["evidence"], self.meta["ranking"]
        like = self.like(setup)
        n = flux.shape[0]
        masks = make_masks(self.recipe["masks"], gui, usable, like.grid.wave, self._probs(flux, ivar, gui, like.grid.wave, setup))
        self._ref_weights = np.asarray(next(iter(masks.values())), dtype=np.float32)      # the reference weighting (first in the recipe)
        nets, extra = {}, None
        if self.recipe.get("nn"):
            names = [self.recipe["nn"].get("name", "nn")] + list(self.recipe.get("nn_extra", []))
            for k, name in enumerate(names):
                base = name[:-2] if name.endswith("s2") and name[:-2] in NET_FILES else name
                if name in ENSEMBLES:                   # filled in after its members
                    nets[name] = None
                    continue
                if base not in NET_FILES:               # e.g. the 2D-input network: needs frames; left empty here
                    nets[name] = None
                    continue
                pat, kind = NET_FILES[base]
                if kind in KINDS_2D:                    # the 2D-input network: 15 slit rows per spectrum (zauto.frames2d)
                    if twod is None or not np.any(twod[2]):
                        nets[name] = None
                        continue
                    Fc, Sc, Uc = embed_2d(twod[0], twod[1], usable, like.grid.loglam0)
                    if kind == "2dc":
                        nets[name] = predict_2d_net(self.shared, pat, Fc, Sc, Uc, twod[2], with_class=True)
                    else:
                        nets[name] = (predict_2d_net(self.shared, pat, Fc, Sc, Uc, twod[2]), None)
                    continue
                if base != name:                        # "<net>s2": the network applied to the second extraction
                    if second is None or not np.any(second[2]):
                        nets[name] = None
                        continue
                    f2, iv2, has2 = second[0], second[1], np.asarray(second[2], bool)
                    p2, c2 = predict_redshift_net(self.shared, pat, f2, iv2, (iv2 > 0).astype(np.uint8), like.grid.loglam0, kind=kind)
                    p2[~has2] = 0.0
                    if c2 is not None:
                        c2[~has2] = 0.0
                    nets[name] = (p2, c2)
                    continue
                nets[name] = predict_redshift_net(self.shared, pat, flux, ivar, usable, like.grid.loglam0, kind=kind)
            for name in names:                              # an ensemble (scripts/p4_11_ensemble.py): the average of its members' outputs
                if name in ENSEMBLES:
                    mem = []
                    for m_ in ENSEMBLES[name]:
                        if m_ in nets and nets[m_] is not None:
                            mem.append(nets[m_])
                        else:
                            pat, kind = NET_FILES[m_]
                            mem.append(predict_redshift_net(self.shared, pat, flux, ivar, usable, like.grid.loglam0, kind=kind))
                    # the stored member outputs are float16; average those, as the ensemble script does
                    post_e = np.mean([q[0].astype(np.float16).astype(np.float32) for q in mem], axis=0)
                    cls_e = next((q[1].astype(np.float16).astype(np.float32) for q in mem if q[1] is not None), None)
                    nets[name] = (post_e, cls_e)
            raw = dict(nets)                                    # before rounding: proposals come from the unrounded outputs
            zt, pt = top_redshifts(nets[names[0]][0], k=self.recipe["nn"].get("proposals", 5))
            # the training pipeline stores network outputs as float16; round the same way so both paths agree
            nets = {k_: None if v is None else tuple(None if q is None else q.astype(np.float16).astype(np.float32) for q in v) for k_, v in nets.items()}
            extra = {}
            for i in range(n):
                ok = np.isfinite(zt[i]) & (pt[i] >= self.recipe["nn"].get("min_p", 0.01))
                extra[i] = [int(v) for v in np.rint(self.zlat.index_of(zt[i][ok]))]
            if self.recipe.get("nn_extra_proposals"):           # the other networks propose too
                for name in names[1:]:
                    if raw.get(name) is None:
                        continue
                    zx, px = top_redshifts(raw[name][0], k=int(self.recipe["nn_extra_proposals"]))
                    for i in range(n):
                        ok = np.isfinite(zx[i]) & (px[i] >= self.recipe["nn"].get("min_p", 0.01))
                        extra[i] += [int(v) for v in np.rint(self.zlat.index_of(zx[i][ok]))]
        cols = columns(list(masks), self.opts)
        out = []
        for b0 in range(0, n, batch):
            sl = slice(b0, min(n, b0 + batch))
            if self.progress:
                self.progress(b0, n)
            out.append(build(like, flux[sl].astype(np.float64), ivar[sl].astype(np.float64), {k: v[sl] for k, v in masks.items()}, ev,
                             np.arange(sl.start, sl.stop), extra=extra, opts=self.opts, arch=self.arch,
                             second=None if second is None else (second[0][sl].astype(np.float64), second[1][sl].astype(np.float64), second[2][sl], second[3][sl])))
        if self.progress:
            self.progress(n, n)
        C = pd.DataFrame(np.concatenate(out), columns=cols)
        for c in INT_COLUMNS:
            C[c] = C[c].astype(np.int32)
        C["setup"] = setup
        C["sid"] = C["i"]
        xcols = add_features(C, r)
        if self.recipe.get("nn"):
            for k, name in enumerate(names):
                prefix = "nn" if k == 0 else "x" + name
                if nets[name] is None:                  # not available for this mask: the same empty columns as in training
                    post0 = np.zeros((n, nets[names[0]][0].shape[1]), np.float32)
                    base = name[:-2] if name.endswith("s2") and name[:-2] in NET_FILES else name
                    with_class = base in NET_FILES and NET_FILES[base][1] in KINDS_CLASS
                    xcols += nn_features_arrays(C, prefix, post0, np.zeros((n, 5), np.float32) if with_class else None, has=np.zeros(n, bool))
                else:
                    xcols += nn_features_arrays(C, prefix, nets[name][0], nets[name][1])
            for net_, classes_ in (self.recipe.get("nn_not_for") or {}).items():       # as in scripts/p1_05_rank.py
                mask_classes(C, "nn" if net_ == names[0] else "x" + net_, classes_)
        if self.recipe.get("flags2d"):
            fcols = [c for c in self.meta["xcols"] if c.startswith("f2d_")]
            if flags2d is not None:
                C = C.merge(flags2d[["i"] + fcols], on="i", how="left")
            else:
                for c in fcols:
                    C[c] = np.nan
            xcols += fcols
        if self.recipe.get("photometry"):
            for c in [c for c in self.meta["xcols"] if c.startswith("phot_")]:
                C[c] = np.nan
                xcols.append(c)
        missing = [c for c in self.meta["xcols"] if c not in C.columns]
        assert not missing, f"features the trained model expects but the engine did not build: {missing}"
        xcols = list(self.meta["xcols"])
        C = C.sort_values(["sid", "m", "cls"]).reset_index(drop=True)
        if self.keep_features:
            keep = ["sid", "z", "cls"] + [c for c in list(rank_mod.ALWAYS) + xcols if c in C.columns and c not in ("sid", "z", "cls")]
            self.last_features = C[list(dict.fromkeys(keep))].copy()
        S = summarize(C, self.ranker.predict(C[xcols]), xcols, r["match_kms"], extra=("z_ref", "z_err"), n_list=N_LIST)
        if self.newinst is not None:
            p = self.newinst[0].predict(S[self.newinst[1]["ccols"]])
        else:
            p = self.calibrator.predict(S[self.meta["ccols"]])
        q, _ = flags(S, p, self.cut_for(setup), r["cut_single"], False, r)
        res = pd.DataFrame({"index": S.sid.to_numpy(), "z_auto": S.z_ref.fillna(S.z).to_numpy(), "z_err": S.z_err.to_numpy(),
                            "class_auto": S.cls.map(CLS_NAME).to_numpy(), "p_correct": p, "quality_auto": q,
                            "pc_galaxy": S.pc_galaxy.to_numpy(), "pc_quasar": S.pc_quasar.to_numpy(), "pc_star": S.pc_star.to_numpy(), "pc_hizgal": S.pc_hizgal.to_numpy(),
                            "n_em": S.n_em.to_numpy(), "n_abs": S.n_abs.to_numpy(), "keep_frac": S.keep_frac.to_numpy(), "spec_snr": S.spec_snr.to_numpy()})
        for k in range(2, N_LIST + 1):
            res[f"z_{k}"] = S[f"z_{k}"].to_numpy()
            res[f"class_{k}"] = S[f"cls_{k}"].map(CLS_NAME).to_numpy()
            res[f"weight_{k}"] = S[f"w_{k}"].to_numpy()
        res["weight_1"] = S["w_1"].to_numpy()
        # probability of each listed redshift (scripts/p6_07_alternative_prob.py): p_correct for the first; for the others the
        # fitted chance, never more in all than what the first leaves; prob_none = none of the listed ones, or no redshift
        L_ = lambda v: np.log(np.clip(v, 1e-4, 1 - 1e-4) / (1 - np.clip(v, 1e-4, 1 - 1e-4)))
        alt = np.zeros((len(S), N_LIST - 1))
        if self.alt_prob:
            c_ = self.alt_prob
            wk = S[[f"w_{k}" for k in range(2, N_LIST + 1)]].to_numpy(dtype=float)
            alt = np.where(np.isfinite(wk), 1 / (1 + np.exp(-(c_["intercept"] + c_["coef"][0] * L_(p)[:, None] + c_["coef"][1] * L_(np.nan_to_num(wk))))), 0.0)
            alt *= np.minimum(1.0, (1 - p) / np.maximum(alt.sum(1), 1e-9))[:, None]
        res["prob_1"] = p
        for k in range(2, N_LIST + 1):
            res[f"prob_{k}"] = alt[:, k - 2]
        res["prob_none"] = np.clip(1 - p - alt.sum(1), 0.0, 1.0)
        return res

    def detect_setup(self, spectra) -> str:
        """The configured setup whose native pixel size and starting wavelength match these spectra
        (median over the mask).  Raises if nothing is close: a new instrument needs its own profile."""
        dw = float(np.median([np.median(np.diff(a["wave"])) for a in spectra[:50]]))
        w0 = float(np.median([a["wave"][0] for a in spectra[:50]]))
        known = self.cfg.get("native", {"LDSS3": [1.890, 3850.0], "IMACS_150l": [2.630, 4900.0], "IMACS_200l": [2.037, 4400.0]})
        best = min(known, key=lambda k: abs(known[k][0] - dw) / known[k][0] + abs(known[k][1] - w0) / 5000.0)
        if abs(known[best][0] - dw) / known[best][0] > 0.05:
            raise ValueError(f"spectra with {dw:.3f} A per pixel from {w0:.0f} A match no configured setup")
        return best

    def best_fit_models(self, spectra, res, setup, flux, ivar, k_max: int = N_LIST) -> dict:
        """Best-fit model spectrum of every listed solution, for display.

        Every solution, whatever proposed it (a template minimum, the line finder, a network, the second
        extraction), is a redshift and a class; its model is the template fit of that class at that redshift under
        the reference weighting, as used for its chi2 evidence.  Returned on each object's OWN wavelength grid and
        in its own flux units: dict(row, id, z [n, K], cls [n, K] (text), model [n, K, npix], weight [n, npix],
        wave [n, npix]); NaN where an object has fewer solutions or fewer pixels."""
        like = self.like(setup)
        lw = like.grid.wave
        tname = {"galaxy": "galaxy", "quasar": "qso", "star": "star", "hizgal": "latis"}
        n = len(res)
        ix = res["index"].to_numpy(dtype=int)
        npx = max(len(np.asarray(spectra[i]["wave"])) for i in ix)
        Z = np.full((n, k_max), np.nan)
        CL = np.full((n, k_max), "", dtype=object)
        M = np.full((n, k_max, npx), np.nan, np.float32)
        Wt = np.full((n, npx), np.nan, np.float32)
        Wv = np.full((n, npx), np.nan)
        scale = np.ones(n)
        for j, i in enumerate(ix):                       # the flux scale to_lattice divided by
            a = spectra[i]
            fl, err = np.asarray(a["flux"], float), np.asarray(a["error"], float)
            bad = ~np.isfinite(fl) | ~np.isfinite(err) | ~(err > 0)
            sc = float(np.median(err[~bad])) if (~bad).any() else 1.0
            scale[j] = sc if np.isfinite(sc) and sc > 0 else 1.0
            w = np.asarray(a["wave"], float)
            Wv[j, : len(w)] = w
            Wt[j, : len(w)] = np.interp(w, lw, self._ref_weights[i], left=np.nan, right=np.nan)
        for k in range(1, k_max + 1):
            zc, cc = ("z_auto", "class_auto") if k == 1 else (f"z_{k}", f"class_{k}")
            if zc not in res.columns:
                continue
            zk = res[zc].to_numpy(dtype=float)
            ck = res[cc].to_numpy(dtype=object)
            Z[:, k - 1] = zk
            for cname, tn in tname.items():
                sel = np.flatnonzero(np.isfinite(zk) & (ck == cname))
                if not len(sel):
                    continue
                CL[sel, k - 1] = cname
                lo, hi = like.m_range(tn)
                m = np.clip(np.rint(self.zlat.index_of(zk[sel])).astype(int), lo, hi)
                fit = like.fit_at_shift(flux[ix[sel]], ivar[ix[sel]], self._ref_weights[ix[sel]], tn, m)["model"]
                for q, j in enumerate(sel):
                    w = Wv[j][np.isfinite(Wv[j])]
                    M[j, k - 1, : len(w)] = np.interp(w, lw, fit[q], left=np.nan, right=np.nan) * scale[j]
        return dict(row=res["index"].map(lambda v: v).to_numpy(), z=Z, cls=CL, model=M, weight=Wt, wave=Wv)

    def run_mask(self, source: str, setup: str, batch: int = 96, reduction: bool = False, frames: str | None = None, models: bool = False) -> pd.DataFrame:
        """source: a <mask>_spec1D zip or folder in the GUI's format, or (reduction=True) a reduced mask's archive or folder.
        Returns the sidecar table.  models: also keep the best-fit model of every listed solution in self.last_models."""
        rows, ids, spectra, boxes = [], [], [], {}
        if reduction:                                   # a reduced mask nobody has opened in the GUI yet
            for row, oid, a, hole in iter_reduction(source):
                rows.append(row); ids.append(oid); spectra.append(a)
                if hole:
                    boxes[int(row)] = True
        else:
            for row, oid, a in iter_spectra(source):
                if "wave" in a:
                    rows.append(row); ids.append(oid); spectra.append(a)
        if setup == "auto":
            setup = self.detect_setup(spectra)
        self.last_setup = setup
        flux, ivar, usable, gui = self.to_lattice(spectra, setup)
        f2 = None
        if self.recipe.get("flags2d"):                  # measurements from the 2D frames, when the archive has them
            arc = frames or (source if not os.path.isdir(source) else None)
            if arc is not None:
                try:
                    f2 = mask_flags(arc, [str(i) for i in ids], self.cfg["gui_automask"][setup])
                    f2.insert(0, "i", np.arange(len(ids)))
                except Exception as e:                  # no frames: the features stay empty, as in training
                    print(f"   no 2D measurements for {os.path.basename(source)}: {type(e).__name__}", flush=True)
        sec = None
        if self.opts.get("second"):                     # the second extraction from the 2D frames, when the archive has them
            arc = frames or (source if not os.path.isdir(source) else None)
            if arc is not None:
                try:
                    sec = mask_second(arc, [(str(i), a.get("rawerr"), a.get("error")) for i, a in zip(ids, spectra)], self.cfg["gui_automask"][setup], self.grid(setup))
                except Exception as e:
                    print(f"   no second extraction for {os.path.basename(source)}: {type(e).__name__}", flush=True)
        twod = None
        names_ = [self.recipe["nn"].get("name", "nn")] + list(self.recipe.get("nn_extra", [])) if self.recipe.get("nn") else []
        if any(n_ in NET_FILES and NET_FILES[n_][1] in KINDS_2D for n_ in names_):
            arc = frames or (source if not os.path.isdir(source) else None)
            if arc is not None:
                try:
                    twod = mask_2d(arc, [(str(i), a.get("rawerr"), a.get("error")) for i, a in zip(ids, spectra)], self.grid(setup))
                except Exception as e:
                    print(f"   no 2D network input for {os.path.basename(source)}: {type(e).__name__}", flush=True)
        res = self.run_lattice(flux, ivar, usable, gui, setup, batch=batch, flags2d=f2, second=sec, twod=twod)
        res.insert(0, "row", np.asarray(rows)[res["index"].to_numpy()])
        res.insert(1, "id", np.asarray(ids, dtype=object)[res["index"].to_numpy()])
        if self.keep_features and self.last_features is not None:
            k_ = self.last_features["sid"].to_numpy()
            self.last_features = self.last_features.assign(row=np.asarray(rows)[k_], id=np.asarray([str(v) for v in ids], dtype=object)[k_])
        self.last_models = None
        if models:
            try:
                mm = self.best_fit_models(spectra, res, setup, flux, ivar)
                o = np.argsort(res["row"].to_numpy(), kind="stable")          # same order as the sidecar
                self.last_models = dict(row=res["row"].to_numpy()[o], id=res["id"].to_numpy()[o], **{q: mm[q][o] for q in ("z", "cls", "model", "weight", "wave")})
            except Exception as e:
                print(f"   no best-fit models for {os.path.basename(source)}: {type(e).__name__}: {e}", flush=True)
        # alignment boxes (bright stars through wide holes) are not science spectra: the models never saw one,
        # so they get no flag.  Known from the mask's objects table, or from the reduction's mask list.
        box = dict(boxes or {})
        if not box and not reduction:
            box = read_alignbox(source)
        res["alignbox"] = res["row"].map(lambda r: int(bool(box.get(int(r), False))))
        res.loc[res.alignbox == 1, "quality_auto"] = 0
        return res.drop(columns="index").sort_values("row").reset_index(drop=True)[SIDECAR + ["alignbox"]]
