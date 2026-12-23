"""Read the GUI-format 1D slit spectra of one mask.

A mask's spectra live in ``<mask>_spec1D/`` as ``<mask>_<row>_<id>.fits`` (BinTable with wave, flux,
error, mask, model, ...), either inside a zip or as a loose folder.  ``mask`` is the human-edited
mask column: 1 = pixel used in the fit.
"""
from __future__ import annotations

import io
import os
import re
import zipfile

import numpy as np
from astropy.io import fits

SKIP = ("_redshift.fits", "_objects", "__MACOSX", "/._")
COLS = ("wave", "flux", "error", "mask", "model", "raw", "rawerr")


def _parse(names):
    """(row, id, name) for the spectrum files among ``names``; the mask prefix comes from the catalog file."""
    base = {os.path.basename(n): n for n in names if n.lower().endswith(".fits") and "__MACOSX" not in n and not os.path.basename(n).startswith("._")}
    prefixes = sorted({b.split("_objects")[0] for b in base if "_objects" in b}, key=len, reverse=True)
    out = []
    for b, full in base.items():
        if "_redshift.fits" in b or "_objects" in b:
            continue
        pre = next((p for p in prefixes if b.startswith(p + "_")), None)
        rest = b[len(pre) + 1: -5] if pre else None
        if rest is None:
            m = re.match(r"^.+?_(\d+)_(.+)\.fits$", b)
            if not m:
                continue
            row, oid = int(m.group(1)), m.group(2)
        else:
            m = re.match(r"^(\d+)_(.+)$", rest)
            if not m:
                continue
            row, oid = int(m.group(1)), m.group(2)
        out.append((row, oid, full))
    return out


def _arrays(raw: bytes) -> dict:
    with fits.open(io.BytesIO(raw), memmap=False) as h:
        d = h[1].data
        return {c: np.asarray(d[c], dtype=np.float64) for c in COLS if c in d.columns.names}


def iter_spectra(source: str):
    """Yield (row, id, arrays) for every spectrum of a mask. ``source`` is a zip file or a folder."""
    if os.path.isdir(source):
        names = [os.path.join(source, f) for f in os.listdir(source)]
        for row, oid, full in _parse(names):
            with open(full, "rb") as fh:
                yield row, oid, _arrays(fh.read())
    else:
        with zipfile.ZipFile(source) as z:
            names = [n for n in z.namelist() if "__MACOSX" not in n and not os.path.basename(n).startswith("._")]
            inside = [n for n in names if os.path.basename(os.path.dirname(n)).endswith("_spec1D")]
            for row, oid, full in _parse(inside or names):      # a whole-reduction archive: only its <mask>_spec1D folder
                yield row, oid, _arrays(z.read(full))


def _members(archive: str):
    """(basename, reader) for every file of a zip / tar / tar.gz archive or a folder; nothing is unpacked to disk."""
    import tarfile
    if os.path.isdir(archive):
        for root, _d, files in os.walk(archive):
            for f in files:
                if not f.startswith("._"):
                    yield f, (lambda q=os.path.join(root, f): open(q, "rb").read())
    elif archive.lower().endswith(".zip"):
        z = zipfile.ZipFile(archive)
        for n in z.namelist():
            if "__MACOSX" not in n and not os.path.basename(n).startswith("._") and not n.endswith("/"):
                yield os.path.basename(n), (lambda q=n: z.read(q))
    else:
        t = tarfile.open(archive, "r:*")
        for m in t:
            if m.isfile() and "__MACOSX" not in m.name and not os.path.basename(m.name).startswith("._"):
                yield os.path.basename(m.name), (lambda q=m: t.extractfile(q).read())


def iter_reduction(archive: str):
    """Yield (row, id, arrays, alignbox) for every object of a reduced mask that has NO GUI files yet.

    Builds the same 1D arrays the GUI builds the first time it opens a mask (createSpec1Dfiles): rows 4
    and 5 of <id>_1dspec.fits (flux, error), rows 0 and 1 as raw / rawerr, wavelengths from the header,
    row number = position in <mask>_maskinfo.fits (1-based).  alignbox = the slit is an alignment hole.
    """
    from astropy.table import Table
    want, info = {}, None
    for base, read in _members(archive):
        if base.endswith("_maskinfo.fits"):
            info = Table.read(io.BytesIO(read()))
        elif base.endswith("_1dspec.fits"):
            want[base] = read()
    if info is None:
        raise FileNotFoundError(f"no *_maskinfo.fits in {archive}")
    for k, t in enumerate(info):
        oid = str(t["object"]).strip()
        raw = want.get(os.path.basename(str(t["spec1d"]).strip()))
        hole = str(t["smf_type"]).strip() == "HOLE" if "smf_type" in info.colnames else False
        if raw is None:
            continue
        with fits.open(io.BytesIO(raw), memmap=False) as h:
            d, hd = np.asarray(h[0].data, dtype=np.float64), h[0].header
        wave = (np.arange(hd["NAXIS1"]) + 1 - hd["CRPIX1"]) * hd["CD1_1"] + hd["CRVAL1"]
        if hd.get("DC-FLAG"):
            wave = np.power(10.0, wave)
        flux, err = d[4].copy(), d[5].copy()
        err[~np.isfinite(flux)] = 0.0
        flux[~np.isfinite(flux)] = 0.0
        flux[~np.isfinite(err)] = 0.0
        err[~np.isfinite(err)] = 0.0
        yield k + 1, oid, dict(wave=wave, flux=flux, error=err, raw=d[0], rawerr=d[1], extpos=float(hd.get("EXTRPOS", np.nan)), aper=float(hd.get("APER", np.nan))), hole


def iter_muse_spectra(source: str):
    """Yield (row, id, arrays) for the 1D spectra extracted from a MUSE cube and reviewed in the MUSE GUI:
    files  <row>_<id>_<name>_spec1D.fits  in a folder or zip (the _spec2D and _redshift files are skipped)."""
    pat = re.compile(r"^(\d+)_(\d+)_.+_spec1D\.fits$")
    for base, read in _members(source):
        m = pat.match(base)
        if m:
            yield int(m.group(1)), m.group(2), _arrays(read())


READERS = {"gui_spec1d": iter_spectra, "muse_spec1d": iter_muse_spectra}


def read_alignbox(source: str) -> dict:
    """{row: True} for the alignment-box objects of a mask, from <mask>_objects.fits beside the GUI spectra (in a
    folder, a spec1D zip or a whole-reduction archive).  Empty if there is no such table.  Alignment boxes hold
    bright stars through wide holes: they are not science spectra and the engine never flags them."""
    from astropy.table import Table
    best = None
    try:
        for base, read in _members(source):
            if base.endswith("_objects.fits") and (best is None or len(base) < len(best[0])):
                best = (base, read())
    except Exception:
        return {}
    if best is None:
        return {}
    try:
        t = Table.read(io.BytesIO(best[1]))
        if "alignbox" not in t.colnames or "row" not in t.colnames:
            return {}
        return {int(r): True for r, a in zip(t["row"], t["alignbox"]) if bool(a)}
    except Exception:
        return {}
