"""The engine's result for a mask: candidates with their probabilities, and the best-fit models. No Qt here.

Reading and matching to the objects table is zauto_sidecar.py (the module of the patched old GUI, unchanged). This adds:
  probabilities   prob_1..prob_K and prob_none, calibrated by the engine, summing to 1.  A result made before the engine
                  wrote them only has p_correct for the first choice; the others then have no number.
                  weight_k is a ranking share, not a probability, and is never shown.
  models          read one object at a time, when it is looked at
"""
import csv
import os

import numpy as np
from astropy.io import fits

from . import zauto_sidecar as sidecar


class AutoResult:
    def __init__(self, table_file, models_file, objects):
        self.file, self.models_file = table_file, models_file
        self.objects = objects
        self.entries, self.dropped = sidecar.match_table(sidecar.read_sidecar(table_file), objects)
        self.info = ""
        self._probabilities()
        self._hdus, self._index = None, {}

    def __bool__(self):
        return bool(self.entries)

    def __len__(self):
        return len(self.entries)

    def _probabilities(self):
        for e in self.entries.values():
            e["probs"], e["prob_none"] = [e["p_correct"]] + [np.nan] * (len(e["choices"]) - 1), np.nan
        if not self.entries:
            return
        with open(self.file, newline="", encoding="utf-8-sig") as f:
            lines = [s for s in f if s.strip()]
        self.info = " ".join(s.lstrip("# ").strip() for s in lines if s.lstrip().startswith("#"))
        for rec in csv.DictReader([s for s in lines if not s.lstrip().startswith("#")], skipinitialspace=True):
            e = self.entries.get(sidecar._int(rec.get("row")))
            if e is None or not np.isfinite(sidecar._float(rec.get("prob_1"))):
                continue
            probs = [0.0] * len(e["choices"])
            k = 1
            while "prob_%d" % k in rec:
                z = sidecar._float(rec.get("z_auto" if k == 1 else "z_%d" % k))
                cls = sidecar.gui_class(rec.get("class_auto" if k == 1 else "class_%d" % k))
                j = sidecar.which_choice(e, z, cls) if np.isfinite(z) else -1
                if j >= 0:                                     # a repeat of an earlier choice adds to it
                    probs[j] += max(sidecar._float(rec["prob_%d" % k]), 0.0)
                k += 1
            e["probs"], e["prob_none"] = probs, sidecar._float(rec.get("prob_none"))

    def entry(self, i):
        return sidecar.entry_for(self.entries, self.objects, i)

    def model(self, i, z, cls, npix):
        """The engine's best-fit model of object i for the candidate at redshift z with class cls, or None"""
        if self._hdus is None:
            self._hdus = ()
            if os.path.isfile(self.models_file):
                try:
                    self._hdus = fits.open(self.models_file, memmap=True)
                    self._table = self._hdus["OBJECTS"].data
                    self._index = {int(r): j for j, r in enumerate(self._table["row"])}
                except Exception:
                    self._hdus = ()
        j = self._index.get(int(self.objects["row"][i])) if self._hdus else None
        if j is None or not sidecar._same_id(sidecar._text(self.objects["id"][i]), sidecar._text(self._table["id"][j])):
            return None
        cube = self._hdus["MODEL"]
        # the csv rounds redshifts to 6 digits, the model file does not: take the nearest solution of this class
        found = []
        for k in range(cube.shape[1]):
            dz = abs(float(self._table["z_%d" % (k + 1)][j]) - z)
            if dz < 1e-5 * (1 + abs(z)) and sidecar.gui_class(self._table["class_%d" % (k + 1)][j]) in (cls, None):
                found.append((dz, k))
        if not found:
            return None
        m = np.array(cube.section[j, min(found)[1], :], dtype=float)
        return m[:npix] if len(m) >= npix and np.isfinite(m[:npix]).any() and np.nanmax(np.abs(m[:npix])) > 0 else None

    def close(self):
        if self._hdus:
            self._hdus.close()
        self._hdus, self._index = None, {}
