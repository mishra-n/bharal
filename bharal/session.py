"""What the window does, without the window: the object being reviewed, the candidate being looked at, and every change.

Two things are kept apart:
  shown   the redshift, class and model drawn on the plots (z, cls, model)
  table   what the objects table holds
Looking at a candidate changes only what is shown.  use(), a quality, a class, a new redshift or a fit puts what is shown
in the table and saves at once.  No quality is ever set except by set_quality() and confirm(), which only a person calls.
"""
import numpy as np

from . import fit
from . import zauto_sidecar as sidecar
from .mask import Mask

A_BAND = (7588, 7684)
C_KMS = 299792.458
SAME_KMS = 200.0          # a review and the automatic result agree within this, as in the old cubs_comparecatalogs.py


def velocity(z, z_auto):
    """km/s from the automatic redshift to z"""
    return C_KMS * (z - z_auto) / (1 + z)


class Session:
    def __init__(self, path, version="carpy"):
        self.mask = Mask(path, version)
        self.i = None
        self.s = None
        self.z, self.cls, self.model = 0.0, "galaxy", None
        self.undo_list = []
        self.passed = set()                                      # objects 'least confident' was already pressed on

    # ---------------------------------------------------------------- the object
    def open(self, i):
        self.i = i
        self.s = self.mask.load(i) if self.mask.has_spectrum(i) else None
        m = self.mask
        self.z, self.cls = float(m.get(i, "redshift")), m.get(i, "class")
        self.model = None
        if self.s is None:
            return
        stored = self.s.spec["model"]
        if not sidecar.empty_model(stored):
            self.model = np.where(stored != 0, stored, np.nan)
        e = m.auto.entry(i)
        if e is not None:
            k = sidecar.which_choice(e, self.z, self.cls)
            if not m.reviewed(i) and not sidecar.hand_work(m.objects, i) and k < 0:
                self._show(e["choices"][0][0], e["choices"][0][1])  # nobody has touched it: look at the first candidate
            elif k >= 0 and self.model is None:
                self.model = self._model(self.z, self.cls)
        if self.model is None and self.has_z(i):
            self.model = self._model(self.z, self.cls)

    def has_z(self, i):
        """The table holds a redshift for this object (0 is the starting value, unless a person or the engine put it there)"""
        m = self.mask
        return abs(float(m.get(i, "redshift"))) > 1e-9 or m.reviewed(i) or m.get(i, "z_source") != "human"

    def _model(self, z, cls):
        """Best-fit model at a redshift: the engine's own for its candidates, else a fit here with the pixel mask"""
        m = self.mask.auto.model(self.i, z, cls, len(self.s.spec))
        return m if m is not None else fit.fit_at(self.s.spec, cls, z)[0]

    def _show(self, z, cls):
        self.z, self.cls = float(z), cls or self.cls
        self.model = self._model(self.z, self.cls)

    # ---------------------------------------------------------------- candidates
    def rows(self):
        """Candidates for the list, then the table's own redshift if it is none of them.
        Returns (rows, probability of none, index shown, index the table holds)"""
        m, i = self.mask, self.i
        e = m.auto.entry(i)
        tz, tc = float(m.get(i, "redshift")), m.get(i, "class")
        rows = [] if e is None else [dict(k=k, z=z, cls=c, prob=e["probs"][k], own=False) for k, (z, c, _) in enumerate(e["choices"])]
        held = -1
        if self.has_z(i):
            held = -1 if e is None else sidecar.which_choice(e, tz, tc)
            if held < 0:
                rows.append(dict(k=len(rows), z=tz, cls=tc, prob=np.nan, own=True,
                                 near=next((r["k"] + 1 for r in rows if r["cls"] in (None, tc) and abs(velocity(tz, r["z"])) <= SAME_KMS), None)))
                held = len(rows) - 1
        shown = next((j for j, r in enumerate(rows) if abs(r["z"] - self.z) < sidecar.ZTOL and (r["cls"] in (None, self.cls))), -1)
        return rows, np.nan if e is None else e["prob_none"], shown, held

    @property
    def previewing(self):
        """True while the plots show something the table does not hold"""
        m = self.mask
        return not (self.has_z(self.i) and abs(float(m.get(self.i, "redshift")) - self.z) < sidecar.ZTOL and m.get(self.i, "class") == self.cls)

    def look(self, j):
        rows, _, _, held = self.rows()
        if 0 <= j < len(rows):
            r = rows[j]
            if r["own"] and not sidecar.empty_model(self.s.spec["model"]):
                self.z, self.cls = r["z"], r["cls"]
                self.model = np.where(self.s.spec["model"] != 0, self.s.spec["model"], np.nan)
            else:
                self._show(r["z"], r["cls"])

    def look_step(self, step):
        rows, _, shown, _ = self.rows()
        if rows:
            self.look((shown + step) % len(rows) if shown >= 0 else 0 if step > 0 else len(rows) - 1)

    def use_step(self, step):
        """The old o / i: put the next or previous automatic solution on the object"""
        e = self.mask.auto.entry(self.i)
        if e is None:
            return False
        k = sidecar.step_choice(e, self.z, self.cls, step)
        self._remember()
        self._show(*e["choices"][k][:2])
        self._store()
        return True

    # ---------------------------------------------------------------- changes
    def _remember(self):
        m = self.mask
        self.undo_list.append((self.i, {n: m.objects[n][self.i] for n in m.objects.colnames}, self.s.spec["mask"].copy(), self.s.spec["model"].copy()))
        del self.undo_list[:-200]

    def undo(self):
        """Take back the last change; returns the object it was on, or None"""
        if not self.undo_list:
            return None
        i, values, pixels, model = self.undo_list.pop()
        if i != self.i:
            self.open(i)
        for name, v in values.items():
            self.mask.objects[name][i] = v
        self.s.spec["mask"], self.s.spec["model"] = pixels, model
        self.mask.save_objects()
        self.mask.save_spectrum(i, self.s)
        self.open(i)
        return i

    def _store(self, **more):
        """Put what is shown in the table, with where it came from, and save"""
        m, i = self.mask, self.i
        source = m.source_of(i, self.z, self.cls)
        values = dict(redshift=self.z, z_source=source, **{"class": self.cls})
        e = m.auto.entry(i)
        if e is not None:
            values.update(quality_auto=e["quality_auto"], p_correct=e["p_correct"])
        values.update(more)
        m.set(i, **values)
        self.s.spec["model"] = 0.0 if self.model is None else np.where(np.isfinite(self.model), self.model, 0.0)
        self.save()

    def save(self):
        self.mask.save_objects()
        if self.s is not None:
            self.mask.save_spectrum(self.i, self.s)

    def use(self):
        self._remember()
        self._store()

    def set_quality(self, q):
        """A person's quality for the redshift shown"""
        self._remember()
        self._store(quality=q, reviewed=True)

    def can_confirm(self):
        """The automatic first choice and flag can be accepted as they are: it is on the plots, and nobody has judged the object"""
        e = self.mask.auto.entry(self.i)
        return (e is not None and self.s is not None and not self.mask.reviewed(self.i) and not self.mask.alignbox(self.i)
                and e["quality_auto"] in (0, 1, 2) and sidecar.which_choice(e, self.z, self.cls) == 0)

    def confirm(self):
        """A person accepts the first choice with the automatic flag; returns the flag, or None if there is nothing to accept"""
        if not self.can_confirm():
            return None
        q = self.mask.auto.entry(self.i)["quality_auto"]
        self.set_quality(q)
        return q

    def set_class(self, cls):
        self._remember()
        self.cls = cls
        self._store()

    def set_z(self, z, refit=True):
        self._remember()
        self.z = float(z)
        if refit:
            self.model = fit.fit_at(self.s.spec, self.cls, self.z)[0]
        self._store()

    def set_comment(self, words):
        if words != self.mask.get(self.i, "comment"):
            self._remember()
            self.mask.set(self.i, comment=words)
            self.mask.save_objects()

    def set_extflag(self, bad):
        if bool(self.mask.get(self.i, "extflag")) != bool(bad):
            self._remember()
            self.mask.set(self.i, extflag=bool(bad))
            self.mask.save_objects()

    # ---------------------------------------------------------------- fits
    def fit(self, local=False):
        """PCA fit with the class shown and the pixel mask, over all redshifts or close to the one shown. None if too few pixels"""
        spec = self.s.spec
        if spec["mask"].sum() <= 5:
            return None
        table, z = fit.fit_local(spec, self.cls, self.z) if local else fit.fit_all(spec, self.cls)
        if z is None:
            return None
        self._remember()
        self.s.scan = fit.merge(self.s.scan, table) if local else table
        self.z = z
        self.model = fit.fit_at(spec, self.cls, z)[0]
        self._store()
        return z

    # ---------------------------------------------------------------- pixel mask
    def mask_range(self, a, b, value):
        self._remember()
        w = self.s.spec["wave"]
        self.s.spec["mask"][(w > min(a, b)) & (w < max(a, b))] = value
        self.mask.save_spectrum(self.i, self.s)

    def automask(self):
        """The old M: both ends of the spectrum, the A band, pixels without an error"""
        self._remember()
        w = self.s.spec["wave"]
        low, high = (5000, 9800) if w[0] < 4000 else (5200, 9275)    # LDSS3, IMACS
        self.s.spec["mask"][(w < low) | (w > high) | ((w > A_BAND[0]) & (w < A_BAND[1])) | (self.s.spec["error"] == 0)] = 0
        self.mask.save_spectrum(self.i, self.s)

    def automask2d(self):
        """The old c: pixels that look bad in the 2D spectrum (replaces the mask)"""
        s = self.s
        if s.image is None or s.image.shape[1] != len(s.spec):
            return False
        self._remember()
        flux2d = s.image.T
        with np.errstate(all="ignore"):
            bad = (np.abs(s.spec["flux"] / s.spec["error"]) < 25) & ((np.abs(np.gradient(flux2d, axis=0)) > 100).mean(axis=1) > 0.001)
        bad |= s.spec["flux"] < 1e-20
        bad |= (flux2d < 1e-15).sum(axis=1) > 26
        s.spec["mask"] = np.where(bad, 0.0, 1.0)
        self.mask.save_spectrum(self.i, s)
        return True

    # ---------------------------------------------------------------- the whole mask
    def apply_auto(self):
        changed = self.mask.apply_auto()
        self.mask.save_objects()
        self.undo_list.clear()
        if self.i is not None:
            self.open(self.i)
        return changed

    def least_confident(self):
        """Next unreviewed object with the lowest automatic confidence; starts over when the list runs out"""
        m = self.mask
        judged = {j for j in range(len(m)) if m.reviewed(j) or not m.has_spectrum(j)}
        self.passed.add(self.i)
        for _ in range(2):
            j = sidecar.least_confident(m.objects, m.auto.entries, self.passed | judged)
            if j is not None:
                return j
            self.passed = {self.i}
        return None

    def needs_fit(self, i):
        """For 'fit whole mask': no chi2 scan yet and nobody has reviewed it or put a redshift on it"""
        import os
        m = self.mask
        return m.has_spectrum(i) and not os.path.isfile(m.scan_file(i)) and not m.reviewed(i) and not sidecar.hand_work(m.objects, i)

    def differs(self, i):
        """What a person's review and the automatic result disagree on: a list out of "z", "class", "flag", empty if they agree;
        None if there are not both. Same rule as the old cubs_comparecatalogs.py: quality, class, or more than 200 km/s, and
        nothing to compare where neither gives a redshift"""
        m = self.mask
        e = m.auto.entry(i)
        if e is None or m.alignbox(i) or not m.reviewed(i):
            return None
        q, z = int(m.get(i, "quality")), float(m.get(i, "redshift"))
        if q < 1 and e["quality_auto"] < 1:
            return []
        za, ca = e["choices"][0][:2]
        return [name for name, yes in (("z", abs(velocity(z, za)) > SAME_KMS), ("class", ca not in (None, m.get(i, "class"))),
                                       ("flag", q != e["quality_auto"])) if yes]

    def compared(self):
        """(objects with both a review and an automatic result, how many of them differ)"""
        both = [d for d in map(self.differs, range(len(self.mask))) if d is not None]
        return len(both), sum(bool(d) for d in both)

    def left(self):
        m = self.mask
        return sum(not m.reviewed(i) and not m.alignbox(i) for i in range(len(m)))
