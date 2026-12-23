"""Read the reduced 2D slit frames of a mask straight from its archive (zip, tar or tar.gz).

Each object has  <id>sum.fits (sky-subtracted 2D spectrum, rows = position along the slit),
<id>sumsig.fits (its error), <id>sumsky.fits (the sky that was removed) and <id>_1dspec.fits, whose
header gives the extraction (EXTRPOS = row offset, APER = full width in rows). The mask has one
<mask>_trace.fits; the extraction is centred on row  EXTRPOS + trace[x]  at wavelength pixel x
(the convention the GUI draws). Wavelengths are linear (CRVAL1, CDELT1). Nothing is unpacked to disk.
"""
from __future__ import annotations

import io
import os
import tarfile
import zipfile

import numpy as np
from astropy.io import fits

KINDS = {"sum": "sum.fits", "sig": "sumsig.fits", "sky": "sumsky.fits", "spec": "_1dspec.fits"}


def _skip(name: str) -> bool:
    return "__MACOSX" in name or os.path.basename(name).startswith("._")


def load_frames(archive: str, ids) -> dict:
    """Frames of the requested object ids from one archive (zip, tar) or a reduced mask's folder.

    Returns {"trace": array or None, "objects": {id: dict(sum, sig, sky, wave, extpos, aper)}}; an id
    whose files are missing is left out.
    """
    want = {}
    for oid in ids:
        for kind, suffix in KINDS.items():
            want[f"{oid}{suffix}"] = (oid, kind)
    raw, trace = {}, None

    def take(base, read):
        nonlocal trace
        if base in want:
            raw[want[base]] = read()
        elif base.endswith("_trace.fits"):
            with fits.open(io.BytesIO(read()), memmap=False) as h:
                trace = np.asarray(h[0].data, dtype=float)

    if os.path.isdir(archive):                                   # a reduced mask's own folder, as the GUI opens it
        for name in sorted(os.listdir(archive)):
            if not _skip(name) and (name in want or name.endswith("_trace.fits")):
                take(name, lambda n=name: open(os.path.join(archive, n), "rb").read())
    elif archive.lower().endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                if not _skip(name):
                    take(os.path.basename(name), lambda n=name: z.read(n))
    else:
        with tarfile.open(archive, "r:*") as t:
            for m in t:
                if m.isfile() and not _skip(m.name):
                    take(os.path.basename(m.name), lambda mm=m: t.extractfile(mm).read())
    out = {}
    for oid in ids:
        if not all((oid, k) in raw for k in ("sum", "sig", "spec")):
            continue
        with fits.open(io.BytesIO(raw[(oid, "sum")]), memmap=False) as h:
            img, hd = np.asarray(h[0].data, dtype=float), h[0].header
            w0, dw = float(hd["CRVAL1"]), float(hd.get("CDELT1", hd.get("CD1_1")))
        with fits.open(io.BytesIO(raw[(oid, "sig")]), memmap=False) as h:
            sig = np.asarray(h[0].data, dtype=float)
        sky = None
        if (oid, "sky") in raw:
            with fits.open(io.BytesIO(raw[(oid, "sky")]), memmap=False) as h:
                sky = np.asarray(h[0].data, dtype=float)
        with fits.open(io.BytesIO(raw[(oid, "spec")]), memmap=False) as h:
            h1 = h[0].header
            extpos, aper = float(h1.get("EXTRPOS", np.nan)), float(h1.get("APER", np.nan))
        out[oid] = dict(sum=img, sig=sig, sky=sky, wave=w0 + dw * np.arange(img.shape[1]), extpos=extpos, aper=aper)
    return {"trace": trace, "objects": out}


def rectify(img, centre, half: int | None = None):
    """Resample so that row index = offset from the extraction centre.  img: [ny, nx]; centre: [nx] rows.
    Returns (rect [2*half+1, nx], offsets); NaN where the offset falls off the slit."""
    ny, nx = img.shape
    half = ny if half is None else half
    d = np.arange(-half, half + 1)
    y = centre[None, :] + d[:, None]
    y0 = np.floor(y).astype(int)
    fr = y - y0
    ok = (y0 >= 0) & (y0 + 1 <= ny - 1)
    a = np.clip(y0, 0, ny - 1)
    b = np.clip(y0 + 1, 0, ny - 1)
    cols = np.arange(nx)[None, :]
    out = img[a, cols] * (1 - fr) + img[b, cols] * fr
    return np.where(ok, out, np.nan), d
