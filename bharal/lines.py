"""Spectral lines drawn on the plots: the old GUI's list (data/redshiftLines.dat) with readable names. No Qt here."""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = {"Ha": "Hα", "Hb": "Hβ", "Hg": "Hγ", "Hd": "Hδ", "Lya": "Lyα", "OII": "[O II]", "OIII": "[O III]", "NeIII": "[Ne III]", "NeIV": "[Ne IV]",
         "NeV": "[Ne V]", "SII": "[S II]", "NII": "[N II]", "OI": "[O I]", "NI": "[N I]", "HeI": "He I", "HeII": "He II", "CaIIK": "Ca K", "CaIIH": "Ca H",
         "G-band": "G", "MgI": "Mg I", "NaI": "Na I", "CaII": "Ca II", "MgII": "Mg II", "FeII": "Fe II", "CIII]": "C III]", "CIV": "C IV",
         "SiIV": "Si IV", "SiII": "Si II", "CII": "C II", "OIII]": "O III]", "AlII": "Al II", "NV": "N V", "OVI": "O VI", "HI": "H I",
         "SiIII": "Si III", "SiII*": "Si II*", "CII*": "C II*", "SiIV+OIV": "Si IV+O IV"}
# drawn first when labels compete for space
FIRST = [6564.61, 5008.24, 3729.87, 4862.68, 3934.78, 3969.59, 1215.67, 1549.48, 2799.11, 1908.734, 4960.30, 4341.68, 5176.7, 5895.6, 4305.61,
         6585.27, 6718.29, 8544.44, 8664.52, 8500.36, 4102.89, 2796.35, 2600.17, 2382.76, 3869.86]


def load(path=None):
    """List of dict(wave, label, kind) with kind emission, absorption, quasar or sky, most important first"""
    out = []
    for text in open(path or os.path.join(HERE, "data", "redshiftLines.dat"), encoding="utf-8").read().splitlines()[1:]:
        part = text.split()
        if len(part) < 3:
            continue
        wave, name, kind = float(part[0]), part[1], part[2]
        kind = "absorption" if kind == "qsoals" else kind
        label = NAMES.get(name, name)
        if wave < 3000 and name in ("OI", "NI", "NII"):      # permitted ultraviolet lines, no brackets
            label = label.strip("[]")
        out.append(dict(wave=wave, label=label, kind=kind))
    rank = {w: i for i, w in enumerate(FIRST)}
    out.sort(key=lambda d: rank.get(d["wave"], 100 + (d["kind"] == "sky") * 100))
    return out


def observed(lines, z, w0, w1):
    """Lines that fall between w0 and w1 at redshift z, as (wavelength, label, kind); sky lines stay where they are"""
    out = []
    for d in lines:
        w = d["wave"] if d["kind"] == "sky" else d["wave"] * (1.0 + z)
        if np.isfinite(w) and w0 < w < w1:
            out.append((w, d["label"], d["kind"]))
    return out
