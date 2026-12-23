"""Learn a new instrument from masks a person reviewed: redshift choice AND confidence.

The finished ranker and the new-instrument confidence model each get extra trees trained on the reviewed spectra alone, so
no old training data are needed.  Every reviewed spectrum is first scored by a ranker that did not learn from its part
(whole masks when there are three or more, else random thirds): the confidence model learns, and the cut for a 2 is set, on
those honest scores.  The cut pools the reviewed spectra with the stored never-seen-instrument spectra, which count as
`prior_weight` spectra, so a few reviewed objects cannot loosen it by luck.

C  candidates with features (SlitEngine.last_features): sid, z, cls, the ranker's features, bookkeeping columns
L  one row per spectrum: sid, mask, quality (2 / 1 / 0; negative = not reviewed), redshift, class
"""
from __future__ import annotations

import json
import os

import lightgbm as lgb
import numpy as np
import pandas as pd

from .rank import C_KMS, CLS_NAME, summarize

RANK_KW = dict(objective="lambdarank", num_leaves=7, min_child_samples=30, learning_rate=0.03, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
CONF_KW = dict(objective="cross_entropy", num_leaves=5, min_child_samples=20, learning_rate=0.03, colsample_bytree=0.5, verbose=-1)


def right(z, cls_name, L, match):
    q, zl = L.quality.to_numpy(), L.redshift.to_numpy(float)
    star = (np.asarray(cls_name) == "star") & (L["class"].astype(str).str.lower() == "star").to_numpy()
    return (q >= 1) & ((np.abs(z - zl) / (1 + zl) * C_KMS <= match) | star)


def pooled_cut(p, good, p0, g0, target, prior_weight, min_w=30.0):
    pp, gg = np.r_[p, p0], np.r_[good.astype(float), g0]
    w = np.r_[np.ones(len(p)), np.full(len(p0), prior_weight / max(len(p0), 1))]
    o = np.argsort(-pp); cw = np.cumsum(w[o])
    ok = np.flatnonzero((np.cumsum(gg[o] * w[o]) / np.maximum(cw, 1e-9) >= target) & (cw >= min_w))
    return float(pp[o][ok[-1]]) if len(ok) else 1.01


def learn(C, L, ranker, conf, xcols, ccols, prior, match=500.0, soft=0.83, target=0.99, prior_weight=1000.0, trees=300, conf_trees=80, threads=8, seed=0):
    """ranker, conf: lightgbm Boosters; prior: (p, good) of never-seen spectra.  Returns dict(ranker, conf, cut, report)."""
    L = L[L.quality >= 0].drop_duplicates("sid").reset_index(drop=True)
    C = C[C.sid.isin(L.sid)].sort_values("sid", kind="stable").reset_index(drop=True)
    L = L[L.sid.isin(C.sid.unique())].reset_index(drop=True)
    lab = L.set_index("sid").reindex(C.sid).reset_index()
    ok = right(C.z.to_numpy(float), C.cls.map(CLS_NAME).to_numpy(), lab, match)
    same_class = (C.cls.map(CLS_NAME).to_numpy() == lab["class"].astype(str).str.lower().to_numpy())
    C["rel"] = ok.astype(int) + (ok & same_class).astype(int)
    masks = L["mask"].astype(str).to_numpy(); names = np.unique(masks); rng = np.random.default_rng(seed)
    part = pd.Series(np.searchsorted(names, masks) % min(len(names), 5) if len(names) >= 3 else rng.integers(0, 3, len(L)), index=L.sid)
    cp = part.reindex(C.sid).to_numpy()
    can = C.sid.isin(C.sid[C.rel > 0].unique()) & (lab.quality.to_numpy() == 2)            # the ranker learns from secure redshifts it can reach

    def more_rank(m):
        d = C[m]
        return lgb.LGBMRanker(n_estimators=trees, n_jobs=threads, **RANK_KW).fit(d[xcols], d.rel, group=d.groupby("sid", sort=False).size().to_numpy(), init_model=ranker).booster_
    score = np.asarray(ranker.predict(C[xcols]), float)
    for q in np.unique(cp):
        m = can.to_numpy() & (cp != q)
        if C.sid[m].nunique() >= 15:
            score[cp == q] = more_rank(m).predict(C.loc[cp == q, xcols])
    S = summarize(C, score, xcols, match)
    Ls = L.set_index("sid").reindex(S.sid).reset_index(); good = right(S.z.to_numpy(float), S.cls.map(CLS_NAME).to_numpy(), Ls, match); qual = Ls.quality.to_numpy()
    y = np.where(qual == 2, good, np.where(qual == 1, soft * good, 0.0)).astype(float); sp = part.reindex(S.sid).to_numpy()

    def more_conf(m):
        return lgb.LGBMRegressor(n_estimators=conf_trees, n_jobs=threads, **CONF_KW).fit(S.loc[m, ccols], y[m], init_model=conf).booster_
    p = np.asarray(conf.predict(S[ccols]), float)
    if conf_trees:
        for q in np.unique(sp):
            if (sp != q).sum() >= 40:
                p[sp == q] = more_conf(sp != q).predict(S.loc[sp == q, ccols])
    cut = pooled_cut(p, good, np.asarray(prior[0], float), np.asarray(prior[1], float), target, prior_weight)
    first0 = summarize(C, np.asarray(ranker.predict(C[xcols]), float), xcols, match)
    L0 = L.set_index("sid").reindex(first0.sid).reset_index(); g0 = right(first0.z.to_numpy(float), first0.cls.map(CLS_NAME).to_numpy(), L0, match); sec = qual == 2
    rep = dict(n_reviewed=int(len(S)), n_secure=int(sec.sum()), masks=sorted(names.tolist()), first_right_before=float(g0[L0.quality.to_numpy() == 2].mean()),
               first_right_after=float(good[sec].mean()), agree_above_cut=float(good[p >= cut].mean()) if (p >= cut).any() else None, recovered=float((good & (p >= cut))[sec].mean()))
    enough = C.sid[can.to_numpy()].nunique() >= 15
    return dict(ranker=more_rank(can.to_numpy()) if enough else ranker, conf=more_conf(np.ones(len(S), bool)) if conf_trees and len(S) >= 40 else conf, cut=cut, report=rep)


def save(out, folder, ccols, method, instrument=""):
    os.makedirs(folder, exist_ok=True)
    out["ranker"].save_model(os.path.join(folder, "ranker.txt")); out["conf"].save_model(os.path.join(folder, "conf.txt"))
    json.dump(dict(cut=out["cut"], ccols=list(ccols), method=method, instrument=instrument, report=out["report"]), open(os.path.join(folder, "learned.json"), "w"), indent=1)
