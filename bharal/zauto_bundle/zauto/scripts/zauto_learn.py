#!/usr/bin/env python
"""Teach the engine a new instrument from masks a person has reviewed.

1  zauto_run.py MASK1 --instrument my_setup.yaml --out MASK1_spec1D        automatic redshifts (also saves the evidence)
2  review MASK1 in the GUI (it writes MASK1_objects.fits)
3  zauto_learn.py MASK1 --out learned_my_setup                             learns redshift choice, confidence and cut
4  zauto_run.py MASK2 --instrument my_setup.yaml --learned learned_my_setup --out MASK2_spec1D
Repeat 2-4 with more masks: zauto_learn.py MASK1 MASK2 ... always starts again from all reviewed masks.

MASK = path to MASK_spec1D (or the same without _spec1D).  That folder must hold MASK_zauto_features.parquet (from step 1) and
the reviewed MASK_objects.fits.  On DEEP2, never trained on, one reviewed mask took the first choice from 85 to 96 % right and
the share of secure spectra flagged 2 from 37 to 88 % on the other masks, 99.5 % of the 2s at the survey's redshift
(scripts/p8_05_learn_deep2.py).  No old training data are needed.
"""
import argparse
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from astropy.table import Table

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from zauto import learn  # noqa: E402


def text(v):
    return v.decode().strip() if isinstance(v, bytes) else str(v).strip()


def read_mask(arg, off):
    a = arg.rstrip("/"); a = a[:-7] if a.endswith("_spec1D") else a
    name, d = os.path.basename(a), a + "_spec1D"
    C = pd.read_parquet(os.path.join(d, name + "_zauto_features.parquet"))
    T = Table.read(os.path.join(d, name + "_objects.fits"))
    box = np.asarray(T["alignbox"]).astype(float) > 0 if "alignbox" in T.colnames else np.zeros(len(T), bool)
    L = pd.DataFrame(dict(row=np.asarray(T["row"], int), id=[text(v) for v in T["id"]], quality=np.where(box, -1, np.asarray(T["quality"], int)),
                          redshift=np.asarray(T["redshift"], float), **{"class": [text(v) for v in T["class"]]}))
    C["id"] = C["id"].map(text)
    key = C[["sid", "row", "id"]].drop_duplicates("sid")
    L = key.merge(L, on=["row", "id"]).assign(mask=name); L["sid"] += off; C["sid"] += off
    return C.drop(columns=["row", "id"]), L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("masks", nargs="+"); ap.add_argument("--out", required=True, help="folder for the learned models (give it to zauto_run.py --learned)")
    ap.add_argument("--method", default=None); ap.add_argument("--model-tag", default=None); ap.add_argument("--target", type=float, default=0.99)
    ap.add_argument("--ignore-none", action="store_true", help="leave out spectra the reviewer found nothing in, instead of counting a 2 there as wrong")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    fz = os.path.join(HERE, "..", "configs", "frozen.yaml"); fz = yaml.safe_load(open(fz)) if os.path.exists(fz) else {}
    method, tag = a.method or fz.get("method"), a.model_tag or fz.get("model_tag", "_final")
    home = os.environ.get("ZAUTO_HOME")
    D = os.path.join(home, "data") if home else yaml.safe_load(open(os.path.join(HERE, "..", "configs", "slit.yaml")))["data_dir"]
    md, nf = os.path.join(D, f"models_{method}{tag}"), os.path.join(D, "models", f"newinst_conf_{method}.txt")
    meta, J = json.load(open(os.path.join(md, "slit_model.json"))), json.load(open(nf + ".json"))
    Cs, Ls, off = [], [], 0
    for m in a.masks:
        C, L = read_mask(m, off); off = int(C.sid.max()) + 1; Cs.append(C); Ls.append(L)
    C, L = pd.concat(Cs, ignore_index=True), pd.concat(Ls, ignore_index=True)
    if a.ignore_none:
        L = L[L.quality != 0]
    n = int((L.quality >= 0).sum()); ns = int((L.quality == 2).sum())
    assert ns >= 30, f"only {ns} secure redshifts among {n} reviewed spectra: review at least one mask first"
    out = learn.learn(C, L, lgb.Booster(model_file=os.path.join(md, "slit_ranker.txt")), lgb.Booster(model_file=nf), meta["xcols"], J["ccols"],
                      (J["prior_p"], J["prior_good"]), match=meta["ranking"]["match_kms"], soft=meta["ranking"]["q1_soft_label"], target=a.target, threads=a.threads)
    learn.save(out, a.out, J["ccols"], method)
    r = out["report"]
    print(f"learned from {r['n_reviewed']} reviewed spectra on {len(r['masks'])} mask(s), {r['n_secure']} secure")
    print(f"first choice right on them: {r['first_right_before']:.1%} before, {r['first_right_after']:.1%} after (each spectrum scored by models that did not learn from it)")
    print(f"cut for a 2: {out['cut']:.3f}; of the reviewed spectra above it {r['agree_above_cut']:.1%} agree with the reviewer; {r['recovered']:.1%} of the secure ones are above it")
    print(f"wrote {a.out}; use it with zauto_run.py MASK --learned {a.out}")


if __name__ == "__main__":
    main()
