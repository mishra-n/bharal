"""Redshift bins of the no-mask networks (scripts/p4_03_nn.py, p4_05_nn2d.py, p4_06_nn_v2.py) and their
use as evidence for the ranker."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

B0, DB, NB = -0.005, 1e-3, 745          # bins in log10(1+z); the last column of a posterior is "no redshift"
NET_CLASSES = ["galaxy", "quasar", "star", "hizgal", "nothing"]


def nn_features(C: pd.DataFrame, data_dir: str, name: str = "nn", prefix: str | None = None, scope: str = "oof") -> list:
    """Evidence from network `name` for every candidate.  Adds <prefix>_p (probability within one bin of the
    candidate), _ratio (relative to the network's best bin triple), _noz, _has and, if the network has a
    class output, _pc_<class> and _pc_own (probability of the candidate's own class).  Returns the names."""
    prefix = prefix or name
    scopes = ["oof", "vault"] if scope == "all" else [scope]
    scopes = [sc for sc in scopes if os.path.exists(os.path.join(data_dir, f"{name}_{sc}_rows.parquet"))]
    need = set(C["setup"].unique())            # pseudo-setups (scripts/p6_03_pseudo_setup.py) keep their own files
    scopes += [f"sim-{s_}" for s_ in sorted(need) if os.path.exists(os.path.join(data_dir, f"{name}_sim-{s_}_rows.parquet"))]
    rows = pd.concat([pd.read_parquet(os.path.join(data_dir, f"{name}_{sc}_rows.parquet")) for sc in scopes], ignore_index=True)
    rows["setup"] = rows["setup"].astype(object)
    rows["_r"] = np.arange(len(rows))
    post = np.concatenate([np.load(os.path.join(data_dir, f"{name}_{sc}_post.npy")) for sc in scopes]).astype(np.float32)
    # a file may list spectra it never predicted (all-zero rows; e.g. vault spectra in a held-out file made from a
    # complete table): drop those, so a spectrum is matched to its one real output and never to two rows
    rows = rows[post.sum(axis=1) > 0].drop_duplicates(["setup", "i"], keep="last")
    r = C[["setup", "i"]].merge(rows[["setup", "i", "_r"]], on=["setup", "i"], how="left")["_r"].to_numpy()
    assert len(r) == len(C), "network output rows are not unique per spectrum"
    has = np.isfinite(r)
    ri = np.where(has, r, 0).astype(int)
    has &= post[ri].sum(axis=1) > 0                                   # rows the network never predicted are all zero
    cps = [os.path.join(data_dir, f"{name}_{sc}_cls.npy") for sc in scopes]
    if os.path.exists(cps[0]):                 # a scope without class output (none so far) would get zeros
        sizes = [len(pd.read_parquet(os.path.join(data_dir, f"{name}_{sc}_rows.parquet"))) for sc in scopes]
        pcls_all = np.concatenate([np.load(c) if os.path.exists(c) else np.zeros((n_, len(NET_CLASSES)), np.float16) for c, n_ in zip(cps, sizes)]).astype(np.float32)
    else:
        pcls_all = None
    return _fill(C, prefix, post, pcls_all, ri, has)


def _fill(C, prefix, post, pcls, ri, has) -> list:
    b = np.clip(np.rint((np.log10(1 + np.clip(C.z.to_numpy(dtype=float), -0.011, None)) - B0) / DB).astype(int), 1, NB - 2)
    p = post[ri, b - 1] + post[ri, b] + post[ri, b + 1]
    P = post[:, :NB]
    tri = P.copy(); tri[:, 1:] += P[:, :-1]; tri[:, :-1] += P[:, 1:]
    best = tri.max(axis=1)[ri]
    C[f"{prefix}_p"] = np.where(has, p, np.nan)
    C[f"{prefix}_ratio"] = np.where(has, p / np.maximum(best, 1e-6), np.nan)
    C[f"{prefix}_noz"] = np.where(has, post[ri, NB], np.nan)
    C[f"{prefix}_has"] = has.astype(int)
    names = [f"{prefix}_p", f"{prefix}_ratio", f"{prefix}_noz", f"{prefix}_has"]
    if pcls is not None:
        pc = pcls[ri]
        for k, cn in enumerate(NET_CLASSES):
            C[f"{prefix}_pc_{cn}"] = np.where(has, pc[:, k], np.nan)
            names.append(f"{prefix}_pc_{cn}")
        own = np.clip(C.cls.to_numpy(dtype=int), 0, 3)          # engine class ids 0-3 = network class ids 0-3
        C[f"{prefix}_pc_own"] = np.where(has, pc[np.arange(len(C)), own], np.nan)
        names.append(f"{prefix}_pc_own")
    return names


def nn_features_arrays(C: pd.DataFrame, prefix: str, post, pcls=None, has=None) -> list:
    """Same evidence from in-memory network outputs; row k of `post` belongs to the spectrum with C.i == k."""
    ri = C["i"].to_numpy(dtype=int)
    ok = np.ones(len(C), bool) if has is None else np.asarray(has, bool)[ri]
    ok &= np.asarray(post)[ri].sum(axis=1) > 0                        # rows the network never predicted are all zero (as in the files)
    return _fill(C, prefix, np.asarray(post, np.float32), None if pcls is None else np.asarray(pcls, np.float32), ri, ok)


def mask_classes(C: pd.DataFrame, prefix: str, classes) -> None:
    """Blank network `prefix`'s evidence for candidates of these classes (recipe key nn_not_for): a network that
    was not trained to recognise a class says nothing useful about candidates of that class."""
    names = {0: "galaxy", 1: "quasar", 2: "star", 3: "hizgal"}
    m = C.cls.map(names).isin(list(classes)).to_numpy()
    for c in [c for c in C.columns if c.startswith(prefix + "_")]:
        if c.endswith("_has"):
            C.loc[m, c] = 0
        else:
            C[c] = C[c].astype(float)
            C.loc[m, c] = np.nan
