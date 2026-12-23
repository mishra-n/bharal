"""Ranking helpers shared by the training script and the engine."""
from __future__ import annotations

import numpy as np

from .candidates import NOT_FEATURES
from .evidence import LINE_KIND, LINE_NAMES

C_KMS = 299792.458
SETUP_ID = {"LDSS3": 0, "IMACS_150l": 1, "IMACS_200l": 2, "IMACS_muggs": 2}
CLS_NAME = {0: "galaxy", 1: "quasar", 2: "star", 3: "hizgal"}
# native dispersion of each setup (A per pixel 1.890 / 2.630 / 2.037) as a velocity at 7000 A
ALIAS = {}          # pseudo-setup -> the real setup it was made from (configs/slit_sim.yaml: setup_alias)
PIX_KMS = {"LDSS3": 80.9, "IMACS_150l": 112.6, "IMACS_200l": 87.2, "IMACS_muggs": 87.2}


def line_sums(C, snr, match_kms: float = 500.0, prefix: str = "ls"):
    """Combined line evidence per candidate (prefix ls_), from the per-line matched-filter S/N already there.

    A spectrum a reviewer calls secure often has one clear line and several weak ones that no single
    S/N threshold counts.  s = S/N in the expected sense (emission positive, absorption negative, either
    for lines that can be both).  ls_top / ls_second: the two strongest features; ls_rest: all the
    others added in quadrature (evidence beyond the strongest line); ls_em / ls_abs: emission and
    absorption sets; ls_contra: absorption where only emission can be (evidence against);
    ls_o3: is [O III] 4960 one third of 5008.  *_lead: the value minus the best value among this
    spectrum's candidates at a DIFFERENT redshift (how far ahead of the best competitor).
    """
    kind = LINE_KIND[None, :]
    s = np.where(kind == "e", snr, np.where(kind == "a", -snr, np.abs(snr)))
    sp = np.clip(np.nan_to_num(s, nan=0.0), 0.0, None)
    srt = np.sort(sp, axis=1)
    C[prefix + "_top"], C[prefix + "_second"] = srt[:, -1], srt[:, -2]
    C[prefix + "_rest"] = np.sqrt((srt[:, :-1] ** 2).sum(1))
    C[prefix + "_all"] = np.sqrt((sp ** 2).sum(1))
    C[prefix + "_em"] = np.sqrt((np.where(np.isin(kind, ["e", "b"]), np.clip(np.nan_to_num(snr, nan=0.0), 0, None), 0.0) ** 2).sum(1))
    C[prefix + "_abs"] = np.sqrt((np.where(np.isin(kind, ["a", "b"]), np.clip(-np.nan_to_num(snr, nan=0.0), 0, None), 0.0) ** 2).sum(1))
    C[prefix + "_contra"] = np.sqrt((np.where(kind == "e", np.clip(-np.nan_to_num(snr, nan=0.0), 0, None), 0.0) ** 2).sum(1))
    i5, i4 = LINE_NAMES.index("OIII5008"), LINE_NAMES.index("OIII4960")
    C[prefix + "_o3"] = np.where(np.isfinite(snr[:, i5]) & np.isfinite(snr[:, i4]) & (snr[:, i5] >= 3), snr[:, i4] - snr[:, i5] / 2.98, np.nan)
    C[prefix + "_rest_n"] = C[prefix + "_rest"] / np.sqrt(np.maximum(np.isfinite(snr).sum(1) - 1, 1))
    sid, z = C["sid"].to_numpy(), C["z"].to_numpy(dtype=float)
    order = np.argsort(sid, kind="stable")
    starts = np.flatnonzero(np.r_[True, sid[order][1:] != sid[order][:-1]])
    ends = np.r_[starts[1:], len(order)]
    for name in (prefix + "_rest", prefix + "_all", prefix + "_top"):
        v = C[name].to_numpy()
        lead = np.full(len(C), np.nan)
        for a_, b_ in zip(starts, ends):
            ii = order[a_:b_]
            zz, vv = z[ii], v[ii]
            other = np.abs(zz[:, None] - zz[None, :]) / (1 + zz[None, :]) * C_KMS > match_kms
            best = np.where(other, vv[None, :], -np.inf).max(axis=1)
            lead[ii] = np.where(np.isfinite(best), vv - best, vv)
        C[name + "_lead"] = lead


def add_features(C, r):
    snr = C[[f"snr_{n}" for n in LINE_NAMES]].to_numpy()
    em = np.isin(LINE_KIND, ["e", "b"])[None, :] & (snr >= r["feature_snr_em"])
    ab = np.isin(LINE_KIND, ["a", "b"])[None, :] & (snr <= -r["feature_snr_abs"])
    C["n_em"], C["n_abs"], C["n_cov"] = em.sum(1), ab.sum(1), np.isfinite(snr).sum(1)
    C["n_feat"] = C.n_em + C.n_abs + (C.break_snr.to_numpy() >= r["feature_break"])
    line_sums(C, snr)
    if "snr2_OII" in C.columns:               # the second extraction: same sums, and its own feature counts
        snr2 = C[[f"snr2_{n}" for n in LINE_NAMES]].to_numpy()
        line_sums(C, snr2, prefix="ls2")
        C["n_em2"] = (np.isin(LINE_KIND, ["e", "b"])[None, :] & (snr2 >= r["feature_snr_em"])).sum(1)
        C["n_abs2"] = (np.isin(LINE_KIND, ["a", "b"])[None, :] & (snr2 <= -r["feature_snr_abs"])).sum(1)
    # second key, rebuilt (version B2): independent pieces of evidence for this redshift.  The strongest line,
    # a second line, everything else together, the 4000 A break, and (added in p1_05 when a network is in
    # the recipe) the network agreeing.  Thresholds in configs/slit.yaml, ranking.key2.
    k2 = r.get("key2", {"top": 4.0, "second": 2.5, "rest": 3.5})
    C["n_key"] = ((C.ls_top >= k2["top"]).astype(int) + (C.ls_second >= k2["second"]).astype(int)
                  + ((C.ls_rest >= k2["rest"]) & (C.ls_second < k2["second"])).astype(int) + (C.break_snr.to_numpy() >= r["feature_break"]).astype(int))
    C["setup_id"] = C.setup.map(lambda s_: SETUP_ID.get(ALIAS.get(s_, s_), -1)).astype(int)
    C["desc_pix"] = C.setup.map(lambda s_: PIX_KMS.get(ALIAS.get(s_, s_), np.nan)).astype(float)   # native pixel size, km/s at 7000 A
    skip = {"setup", "sid", "ok", "rel"} | set(NOT_FEATURES)
    return [c for c in C.columns if c not in skip]



ALWAYS = ["z", "cls", "n_feat", "n_key", "nn_ratio", "n_em", "n_abs", "keep_frac", "spec_snr"]


def summarize(C, score, xcols, match, extra=(), n_list=0):
    """One row per spectrum: the top-ranked candidate, how far ahead it is, and the next best redshift."""
    sid, z = C.sid.to_numpy(), C.z.to_numpy(dtype=float)
    order = np.lexsort((-score, sid))
    sid_o, z_o, s_o = sid[order], z[order], score[order]
    starts = np.flatnonzero(np.r_[True, sid_o[1:] != sid_o[:-1]])
    ends = np.r_[starts[1:], len(sid_o)]
    cls = C.cls.to_numpy()[order]
    top, rec, lists, pcs = [], [], [], []
    for a, b in zip(starts, ends):
        zz, ss = z_o[a:b], s_o[a:b]
        w = np.exp(ss - ss[0]); w /= w.sum()
        same = np.abs(zz - zz[0]) / (1 + zz[0]) * C_KMS <= match
        oth = np.flatnonzero(~same)
        if len(oth):
            za = zz[oth[0]]
            rec.append((ss[0], ss[0] - ss[oth[0]], w[same].sum(), za, w[np.abs(zz - za) / (1 + za) * C_KMS <= match].sum()))
        else:
            rec.append((ss[0], 20.0, 1.0, np.nan, 0.0))
        top.append(order[a])
        pcs.append([float(w[cls[a:b] == k].sum()) for k in range(4)])          # share of the ranking weight held by each class
        if n_list:
            heads, row = [], []
            for q in range(b - a):
                if all(abs(zz[q] - zz[h]) / (1 + zz[h]) * C_KMS > match for h in heads):
                    heads.append(q)
                    row += [zz[q], w[np.abs(zz - zz[q]) / (1 + zz[q]) * C_KMS <= match].sum(), cls[a + q]]
                    if len(heads) == n_list:
                        break
            lists.append(row + [np.nan] * (3 * n_list - len(row)))
    carry = [c for c in list(extra) + ALWAYS if c not in xcols and c in C.columns]      # bookkeeping columns survive a feature audit
    S = C.iloc[top][["sid"] + xcols + list(dict.fromkeys(carry))].reset_index(drop=True)
    S[["s1", "margin", "mass", "z_alt", "mass_alt"]] = np.array(rec)
    S[["pc_galaxy", "pc_quasar", "pc_star", "pc_hizgal"]] = np.array(pcs)
    if n_list:
        S[[f"{q}_{k + 1}" for k in range(n_list) for q in ("z", "w", "cls")]] = np.array(lists)
    return S



def flags(S, p, cut2, cut1, two_key, r):
    star_qso = S.cls.isin([1, 2]).to_numpy()
    nf = S.n_feat.to_numpy()
    if two_key and "n_key" in S.columns and r.get("key_version", 1) == 2:      # rebuilt key: line sums, break, network agreement
        nf = S.n_key.to_numpy() + ((S.nn_ratio.to_numpy() >= 0.5).astype(int) if "nn_ratio" in S.columns else 0)
    k2 = (nf >= r["min_features_secure"]) | star_qso if two_key else np.ones(len(S), bool)
    k1 = (nf >= 1) | star_qso if two_key else np.ones(len(S), bool)
    return np.where((p >= cut2) & k2, 2, np.where((p >= cut1) & k1, 1, 0)), k2
