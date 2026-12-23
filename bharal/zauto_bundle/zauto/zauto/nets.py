"""Network definitions and inference helpers used by the engine (same layer names as the training
scripts p4_02_softmask.py, p4_03_nn.py and p4_06_nn_v2.py, so their saved weights load directly)."""
from __future__ import annotations

import glob
import os

import numpy as np
import torch
import torch.nn as nn

from .automask import BLOCK
from .nnbins import B0, DB, NB

L0, NPIX = 3.5855, 4559                  # common lattice of the redshift networks
SID = {"LDSS3": 0, "IMACS_150l": 1, "IMACS_200l": 2, "IMACS_muggs": 2}


class ZNet(nn.Module):
    def __init__(self, cin=3, nout=NB + 1, p=0.1):
        super().__init__()
        layers, c = [], cin
        for k, co, s in ((9, 32, 2), (9, 64, 2), (7, 128, 2), (7, 128, 2), (5, 256, 2), (5, 256, 2)):
            layers += [nn.Conv1d(c, co, k, stride=s, padding=k // 2, bias=False), nn.BatchNorm1d(co), nn.GELU(), nn.Dropout(p)]
            c = co
        self.features = nn.Sequential(*layers)
        with torch.no_grad():
            n = self.features(torch.zeros(1, cin, NPIX)).shape[-1]
        self.head = nn.Sequential(nn.Conv1d(c, 32, 1), nn.GELU(), nn.Flatten(), nn.Linear(32 * n, 512), nn.GELU(), nn.Dropout(p), nn.Linear(512, nout))

    def forward(self, x):
        return self.head(self.features(x))


class ZNet2(nn.Module):
    """Redshift bins plus object class (galaxy, quasar, star, high-z galaxy, nothing)."""
    def __init__(self, cin=3, p=0.1):
        super().__init__()
        base = ZNet(cin=cin, p=p)
        self.features = base.features
        self.trunk = base.head[:-1]
        self.head_z = nn.Linear(512, NB + 1)
        self.head_c = nn.Linear(512, 5)

    def forward(self, x):
        h = self.trunk(self.features(x))
        return self.head_z(h), self.head_c(h)


class BlockNet(nn.Module):
    """Soft weights per 25-pixel block from the block summaries of a spectrum."""
    def __init__(self, nf, h=48):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(nf, h, 5, padding=2), nn.GELU(), nn.Conv1d(h, h, 5, padding=2), nn.GELU(),
                                 nn.Conv1d(h, h, 5, padding=2), nn.GELU(), nn.Conv1d(h, 1, 1))

    def forward(self, x):
        return torch.sigmoid(self.net(x).squeeze(1))


def embed_common(flux, ivar, usable, loglam0):
    """Per-setup lattice arrays -> flux, sigma, has-data on the networks' common lattice."""
    off = int(round((loglam0 - L0) / 1e-4))
    n = min(flux.shape[1], NPIX - off)
    F_, S_, O_ = (np.zeros((flux.shape[0], NPIX), np.float32) for _ in range(3))
    good = (usable[:, :n] > 0) & (ivar[:, :n] > 0)
    F_[:, off: off + n] = np.where(good, flux[:, :n], 0.0)
    S_[:, off: off + n] = np.where(good, 1.0 / np.sqrt(np.where(ivar[:, :n] > 0, ivar[:, :n], 1.0)), 0.0)
    O_[:, off: off + n] = good
    return F_, S_, O_


def net_inputs(F_, S_, O_, dev, robust=False):
    f, s, o = (torch.as_tensor(a, device=dev) for a in (F_, S_, O_))
    oq = o
    if robust:                                    # as scripts/p4_06_nn_v2.py --robust
        med = torch.nan_to_num(torch.nanmedian(s.masked_fill(o == 0, float("nan")), dim=1).values, nan=1.0).clamp(min=1e-6)[:, None]
        oq = o * (s <= 5 * med)
    cnt = oq.sum(1, keepdim=True).clamp(min=1)
    mu = (f * oq).sum(1, keepdim=True) / cnt
    sd = torch.sqrt((((f - mu) * oq) ** 2).sum(1, keepdim=True) / cnt).clamp(min=1e-6)
    xf = (f - mu) / sd
    if robust:
        xf = xf.clamp(-30.0, 30.0)
    return torch.stack([xf * o, torch.clamp(s / sd, max=10.0) * o + 10.0 * (1 - o), o], dim=1)


def predict_redshift_net(model_dir, pattern, flux, ivar, usable, loglam0, kind="v2", device=None, batch=256, only=None):
    """Average of the fold models.  Returns (posterior [N, NB+1], class probabilities [N, 5] or None)."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    files = sorted(glob.glob(os.path.join(model_dir, pattern)))
    if only is not None:                      # one fold's model (consistency checks only)
        files = [f for f in files if f"fold{only}" in os.path.basename(f)]
    assert files, f"no network weights match {pattern} in {model_dir}"
    F_, S_, O_ = embed_common(flux, ivar, usable, loglam0)
    post = np.zeros((len(F_), NB + 1), np.float32)
    v2 = kind in ("v2", "v2r")
    pcls = np.zeros((len(F_), 5), np.float32) if v2 else None
    for fp in files:
        net = (ZNet2() if v2 else ZNet()).to(dev)
        net.load_state_dict(torch.load(fp, map_location=dev))
        net.eval()
        with torch.no_grad():
            for b0 in range(0, len(F_), batch):
                sl = slice(b0, b0 + batch)
                out = net(net_inputs(F_[sl], S_[sl], O_[sl], dev, robust=(kind == "v2r")))
                if v2:
                    post[sl] += torch.softmax(out[0], dim=1).cpu().numpy() / len(files)
                    pcls[sl] += torch.softmax(out[1], dim=1).cpu().numpy() / len(files)
                else:
                    post[sl] += torch.softmax(out, dim=1).cpu().numpy() / len(files)
    return post, pcls


def top_redshifts(post, k=5):
    """The k best separated redshift bins of each posterior, with a sub-bin centroid: (z [N, k], p [N, k])."""
    P = post[:, :NB]
    order = np.argsort(-P, axis=1)[:, :40]
    z, p = np.full((len(P), k), np.nan), np.zeros((len(P), k))
    for i in range(len(P)):
        picks = []
        for b in order[i]:
            if all(abs(b - c) > 2 for c in picks):
                picks.append(int(b))
                if len(picks) == k:
                    break
        for r, b in enumerate(picks):
            lo, hi = max(0, b - 1), min(NB, b + 2)
            w = P[i, lo:hi]
            z[i, r] = 10 ** (B0 + DB * float((np.arange(lo, hi) * w).sum() / max(w.sum(), 1e-9))) - 1
            p[i, r] = float(w.sum())
    return z, p


def predict_soft_weights(pt_path, X, has, setup, only=None):
    """Block weights [N, nb] (largest = 1 per spectrum) as the average of the fold models in a softmask_*.pt file."""
    ck = torch.load(pt_path, map_location="cpu", weights_only=False)
    med, iqr = np.asarray(ck["med"]), np.asarray(ck["iqr"])
    miss = X <= -98
    x = np.clip((np.where(miss, med, X) - med) / iqr, -6, 6)
    one = np.zeros(x.shape[:2] + (3,), np.float32)
    if not ck.get("no_setup"):                      # a model trained without instrument names keeps these inputs at zero
        one[:, :, SID[setup]] = 1.0
    x = np.concatenate([x, miss.any(axis=2, keepdims=True).astype(np.float32), one], axis=2)
    xt = torch.tensor(x.transpose(0, 2, 1), dtype=torch.float32)
    hb = torch.tensor(has)
    out = []
    with torch.no_grad():
        for key, state in ck["state"].items():
            if only is not None and int(key) != int(only):
                continue
            net = BlockNet(int(ck["nf"])); net.load_state_dict(state); net.eval()
            w = net(xt)
            out.append((w / (w * hb).amax(dim=1, keepdim=True).clamp(min=1e-3)).numpy())
    return np.mean(out, axis=0).astype(np.float32)


# ---------------------------------------------------------------- the 2D-input network (scripts/p4_05_nn2d.py, robust version)
def net2d_inputs(F2, S2, U, dev):
    """Inputs of the 2D-input network for evaluation, as p4_05_nn2d.make_batch(train=False, U=...) builds them.
    F2, S2: [n, 15, NPIX] flux and error rows on the common lattice; U: [n, NPIX] pixels the 1D spectrum uses."""
    f = torch.as_tensor(np.asarray(F2, dtype=np.float32), device=dev)
    s = torch.as_tensor(np.asarray(S2, dtype=np.float32), device=dev)
    s = s * torch.as_tensor(np.asarray(U, dtype=np.float32), device=dev)[:, None, :]
    f = torch.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0) * (s > 0)
    o = (s > 0).float()
    nr = f.shape[1]
    c = slice(nr // 2 - 2, nr // 2 + 3)
    oc = o[:, c]
    sc = s[:, c].masked_fill(oc == 0, float("nan")).flatten(1)
    med = torch.nan_to_num(torch.nanmedian(sc, dim=1).values, nan=1.0).clamp(min=1e-6)[:, None, None]
    oc = oc * (s[:, c] <= 5 * med)
    cnt = oc.sum((1, 2), keepdim=True).clamp(min=1)
    mu = (f[:, c] * oc).sum((1, 2), keepdim=True) / cnt
    sd = torch.sqrt((((f[:, c] - mu) * oc) ** 2).sum((1, 2), keepdim=True) / cnt).clamp(min=1e-6)
    xf = ((f - mu) / sd).clamp(-30.0, 30.0)
    return torch.cat([xf * o, torch.clamp(s / sd, max=10.0) * o + 10.0 * (1 - o), o[:, nr // 2: nr // 2 + 1]], dim=1)


def embed_2d(F2, S2, usable, loglam0):
    """Per-setup 2D rows [n, 15, npix] and the 1D usable mask [n, npix] -> the common lattice."""
    off = int(round((loglam0 - L0) / 1e-4))
    n = min(F2.shape[2], NPIX - off)
    Fo = np.zeros((F2.shape[0], F2.shape[1], NPIX), np.float16)
    So = np.zeros((F2.shape[0], F2.shape[1], NPIX), np.float16)
    Uo = np.zeros((F2.shape[0], NPIX), np.uint8)
    Fo[:, :, off: off + n], So[:, :, off: off + n] = F2[:, :, :n], S2[:, :, :n]
    Uo[:, off: off + n] = usable[:, :n]
    return Fo, So, Uo


def predict_2d_net(model_dir, pattern, F2c, S2c, Uc, has, device=None, batch=64, only=None, with_class=False):
    """Average of the fold models of a 2D-input network on arrays already on the common lattice.
    Returns the posterior [n, NB+1]; rows without 2D input (has False) are zero.
    with_class (a network of scripts/p4_13_nn2d_v2.py): returns (posterior, class probabilities [n, 5])."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    files = sorted(glob.glob(os.path.join(model_dir, pattern)))
    if only is not None:
        files = [f for f in files if f"fold{only}" in os.path.basename(f)]
    assert files, f"no network weights match {pattern} in {model_dir}"
    post = np.zeros((len(F2c), NB + 1), np.float32)
    pcls = np.zeros((len(F2c), 5), np.float32)
    rows = np.flatnonzero(np.asarray(has, bool))
    for fp in files:
        net = (ZNet2 if with_class else ZNet)(cin=2 * F2c.shape[1] + 1).to(dev)
        net.load_state_dict(torch.load(fp, map_location=dev))
        net.eval()
        with torch.no_grad():
            for b0 in range(0, len(rows), batch):
                ii = rows[b0: b0 + batch]
                out = net(net2d_inputs(F2c[ii], S2c[ii], Uc[ii], dev))
                if with_class:
                    post[ii] += torch.softmax(out[0], dim=1).cpu().numpy() / len(files)
                    pcls[ii] += torch.softmax(out[1], dim=1).cpu().numpy() / len(files)
                else:
                    post[ii] += torch.softmax(out, dim=1).cpu().numpy() / len(files)
    return (post, pcls) if with_class else post
