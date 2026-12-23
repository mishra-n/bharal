"""The files of one mask: open, make the _spec1D folder, read objects and spectra, save. No Qt here.

Same files, names and columns as the old GUI (cubs_redshifting.py), so either program opens what the other saved:
  MASK/<id>sum.fits, MASK/MASK_trace.fits         2D spectra and the extraction trace (read only)
  MASK_spec1D/MASK_objects.fits                   one row per object: redshift, class, quality, comment ...
  MASK_spec1D/MASK_<row>_<id>.fits                1D spectrum with its pixel mask and model
  MASK_spec1D/MASK_<row>_<id>_redshift.fits       chi2 against redshift, once a fit was run
  MASK_spec1D/MASK_zauto.csv, _zauto_models.fits  automatic redshifts and their best-fit models (written by the engine)
"""
import os
import shutil

import numpy as np
from astropy.io import fits
from astropy.table import Column, Table

from . import auto
from . import zauto_sidecar as sidecar

SPEC_COLUMNS = ("wave", "flux", "error", "mask", "model", "flat", "arc", "raw", "rawerr")
LEGACY_COLUMNS = ("row", "id", "class", "redshift", "quality", "comment", "extpos", "extaper", "extflag", "alignbox")


def text(value):
    if value is None or value is np.ma.masked:
        return ""
    return (value.decode(errors="replace") if isinstance(value, bytes) else str(value)).strip()


def resolve(path):
    """(folder, mask name) from a mask name, a MASK folder, a MASK_spec1D folder or a file inside one"""
    path = os.path.abspath(os.path.expanduser(path))
    if os.path.isfile(path):
        path = os.path.dirname(path)
    base, name = os.path.split(path.rstrip(os.sep))
    return base, name[:-len("_spec1D")] if name.endswith("_spec1D") else name


def _wavelengths(header, n):
    step = header["CD1_1"] if "CD1_1" in header else header["CDELT1"]
    wave = (np.arange(n) + 1 - header.get("CRPIX1", 1.0)) * step + header["CRVAL1"]
    return np.power(10, wave) if header.get("DC-FLAG", 0) else wave


def format_spectrum(wave, flux, error=0.0, mask=1, model=0.0, flat=0.0, arc=0.0, raw=0.0, rawerr=0.0):
    """The old formatspectrum, step by step (its fourth line zeroes the flux where the error is bad)"""
    spec = np.zeros(len(flux), dtype=[(k, float) for k in SPEC_COLUMNS])
    for k, v in zip(SPEC_COLUMNS, (wave, flux, error, mask, model, flat, arc, raw, rawerr)):
        spec[k] = v
    spec["error"][~np.isfinite(spec["flux"])] = 0.0
    spec["flux"][~np.isfinite(spec["flux"])] = 0.0
    spec["flux"][~np.isfinite(spec["error"])] = 0.0
    spec["error"][~np.isfinite(spec["error"])] = 0.0
    spec["mask"][spec["error"] == 0.0] = 0.0
    return spec


def make_spec1d(base, mask, version="carpy"):
    """Make MASK_spec1D from the reduced mask, with the content the old createSpec1Dfiles gives. Returns the missing files."""
    final = os.path.join(base, mask + "_spec1D")
    work = final + "_making"
    if os.path.isdir(work):
        shutil.rmtree(work)
    missing = []
    if version == "carpy":
        info = Table.read(os.path.join(base, mask, mask + "_maskinfo.fits"))
        n = len(info)
    else:
        name = os.path.join(base, mask + "_1spec.fits")
        cube, head = fits.getdata(name), fits.getheader(name)
        n = cube.shape[1]
    os.mkdir(work)
    try:
        objects = Table([Column(np.arange(n, dtype="int") + 1, name="row"), Column(np.zeros(n, "S20"), name="id"),
                         Column(np.full(n, b"galaxy", "S6"), name="class"), Column(np.zeros(n), name="redshift"),
                         Column(np.full(n, -1, "int"), name="quality"), Column(np.full(n, b"none", "S100"), name="comment"),
                         Column(np.zeros(n), name="extpos"), Column(np.zeros(n), name="extaper"), Column(np.zeros(n, bool), name="extflag")])
        if version == "carpy":
            objects["alignbox"] = np.zeros(n, bool)
        for i in range(n):
            if version == "carpy":
                ident = text(info["object"][i])
                objects["id"][i] = ident
                source = os.path.join(base, text(info["spec1d"][i]))
                if not os.path.isfile(source):
                    missing.append(source)
                    continue
                data, h = fits.getdata(source), fits.getheader(source)
                wave = (np.arange(h["NAXIS1"]) + 1 - h["CRPIX1"]) * h["CD1_1"] + h["CRVAL1"]
                if h["DC-FLAG"]:
                    wave = np.power(10, wave)
                spec = format_spectrum(wave, data[4], data[5], raw=data[0], rawerr=data[1])
                if text(info["smf_type"][i]) == "HOLE":
                    objects["class"][i] = "star"
                    objects["alignbox"][i] = True
                objects["extpos"][i], objects["extaper"][i] = h["EXTRPOS"], h["APER"]
            else:
                ident = head["APNUM%d" % (i + 1)].split(" ")[1]
                objects["id"][i] = ident
                wave = head["CRVAL1"] + np.arange(head["NAXIS1"]) * head["CDELT1"]
                spec = format_spectrum(wave, cube[4, i], cube[5, i], 1.0, 0.0, cube[2, i], cube[3, i])
            fits.writeto(os.path.join(work, "%s_%d_%s.fits" % (mask, i + 1, ident)), spec)
        objects.write(os.path.join(work, mask + "_objects.fits"))
        os.rename(work, final)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return missing


class Spectrum:
    """One object's spectra as shown: the 1D table, the 2D image with its wavelengths, the extraction and the chi2 scan"""

    def __init__(self, spec, image, wave2d, trace, scan):
        self.spec, self.image, self.wave2d, self.trace, self.scan = spec, image, wave2d, trace, scan


class Mask:
    def __init__(self, path, version="carpy"):
        self.base, self.name = resolve(path)
        self.version = version
        self.folder = os.path.join(self.base, self.name + "_spec1D")
        self.frames = os.path.join(self.base, self.name)
        self.missing = []
        self.made = False
        if not os.path.isdir(self.folder):
            if version == "carpy" and not os.path.isfile(os.path.join(self.frames, self.name + "_maskinfo.fits")):
                raise FileNotFoundError("No %s_spec1D folder in %s, and no %s/%s_maskinfo.fits to make it from"
                                        % (self.name, self.base, self.name, self.name))
            self.missing = make_spec1d(self.base, self.name, version)
            self.made = True
        self.objects_file = os.path.join(self.folder, self.name + "_objects.fits")
        self._read_objects()
        self._backed_up = False
        self.trace = None
        trace = os.path.join(self.frames, self.name + "_trace.fits")
        if os.path.isfile(trace):
            self.trace = np.array(fits.getdata(trace), dtype=float).ravel()
        self._cosmos2d = None
        self.load_auto()

    # ---------------------------------------------------------------- objects table
    def _read_objects(self):
        t = Table.read(self.objects_file)
        for name in t.colnames:                                 # empty text comes back masked: make it plain again
            if getattr(t[name], "mask", None) is not None and t[name].dtype.kind in "SU":
                t[name] = t[name].filled(b"" if t[name].dtype.kind == "S" else "")
        blank = np.array([text(c) == "" for c in t["comment"]])
        t["comment"][blank] = b"none" if t["comment"].dtype.kind == "S" else "none"      # the old GUI's default; it cannot open a blank one
        self.objects = t
        self._stamp = self._mtime()
        sidecar.ensure_columns(t)
        if "reviewed" not in t.colnames:
            t["reviewed"] = np.zeros(len(t), dtype=bool)

    def _mtime(self):
        try:
            return os.stat(self.objects_file).st_mtime_ns
        except OSError:
            return None

    def changed_on_disk(self):
        """True if another program wrote the objects file since we last read or wrote it"""
        return self._mtime() != self._stamp

    def __len__(self):
        return len(self.objects)

    def get(self, i, name):
        v = self.objects[name][i]
        return text(v) if self.objects[name].dtype.kind in "SU" else v

    def set(self, i, **values):
        for name, v in values.items():
            col = self.objects[name]
            if col.dtype.kind == "S":
                v = str(v).encode("ascii", "replace")[:col.dtype.itemsize]
            col[i] = v

    def alignbox(self, i):
        return sidecar.alignment_box(self.objects, i)

    def reviewed(self, i):
        """A person has judged this object: any quality set here (also 'bad'), or 0, 1, 2 set in the old GUI"""
        return bool(self.objects["reviewed"][i]) or int(self.objects["quality"][i]) >= 0

    def save_objects(self):
        if not self._backed_up:
            # the old GUI's backup, plus one that is never overwritten: the table as it was before this program first wrote it
            stem = self.objects_file[:-len(".fits")]
            shutil.copy2(self.objects_file, stem + "_bkp.fits")
            if not os.path.exists(stem + "_first_bkp.fits"):
                shutil.copy2(self.objects_file, stem + "_first_bkp.fits")
            self._backed_up = True
        self._replace(self.objects_file, lambda f: self.objects.write(f, format="fits", overwrite=True))
        self._stamp = self._mtime()

    @staticmethod
    def _replace(path, write):
        """Write beside the file, then swap it in, so an interrupted save never leaves half a file"""
        temp = path + ".saving"
        write(temp)
        os.replace(temp, path)

    # ---------------------------------------------------------------- spectra
    def spec_file(self, i):
        return os.path.join(self.folder, "%s_%d_%s.fits" % (self.name, self.objects["row"][i], self.get(i, "id")))

    def scan_file(self, i):
        return self.spec_file(i)[:-len(".fits")] + "_redshift.fits"

    def has_spectrum(self, i):
        return os.path.isfile(self.spec_file(i))

    def load(self, i):
        raw = fits.getdata(self.spec_file(i))
        spec = np.zeros(len(raw), dtype=[(k, float) for k in raw.dtype.names])
        for k in raw.dtype.names:
            spec[k] = raw[k]
        image, wave2d = self._image(i)
        scan = None
        if os.path.isfile(self.scan_file(i)):
            d = fits.getdata(self.scan_file(i))
            scan = np.array(d, dtype=[(k, int if k == "index" else float) for k in d.dtype.names])
        return Spectrum(spec, image, wave2d, self.extraction(i, None if image is None else image.shape[1]), scan)

    def _image(self, i):
        """2D spectrum [slit row, wavelength] and its wavelengths; (None, None) if there is no frame"""
        if self.version == "cosmos":
            name = os.path.join(self.base, self.name + "_big.fits")
            if self._cosmos2d is None:
                self._cosmos2d = (fits.getdata(name), fits.getheader(name)) if os.path.isfile(name) else ()
            if not self._cosmos2d:
                return None, None
            data, h = self._cosmos2d
            part = h["APNUM%d" % (i + 1)].split(" ")
            image = np.array(data[int(float(part[2])):int(float(part[3]))], dtype=float)
        else:
            name = os.path.join(self.frames, self.get(i, "id") + "sum.fits")
            if not os.path.isfile(name):
                return None, None
            with fits.open(name, memmap=False) as f:
                image, h = np.array(f[0].data, dtype=float), f[0].header
        return image, _wavelengths(h, image.shape[1])

    def extraction(self, i, n):
        """(centre row at each wavelength pixel, full width in rows), or None"""
        if n is None or self.version != "carpy":
            return None
        trace = self.trace if self.trace is not None and len(self.trace) == n else np.zeros(n)
        return float(self.objects["extpos"][i]) + trace, float(self.objects["extaper"][i])

    def save_spectrum(self, i, s):
        if not self.has_spectrum(i):
            return
        spec = s.spec.copy()
        spec["model"][~np.isfinite(spec["model"])] = 0.0
        self._replace(self.spec_file(i), lambda f: fits.writeto(f, spec, overwrite=True))
        if s.scan is not None:
            self._replace(self.scan_file(i), lambda f: Table(s.scan).write(f, format="fits", overwrite=True))

    # ---------------------------------------------------------------- automatic redshifts
    def load_auto(self):
        self.auto = auto.AutoResult(os.path.join(self.folder, self.name + "_zauto.csv"),
                                    os.path.join(self.folder, self.name + "_zauto_models.fits"), self.objects)
        return self.auto

    def source_of(self, i, z, cls):
        """z_source for a redshift and class: the first automatic choice, another one, or a person's own"""
        entry = self.auto.entry(i)
        k = -1 if entry is None else sidecar.which_choice(entry, z, cls)
        return "human" if k < 0 else "auto" if k == 0 else "auto-alt"

    def apply_auto(self):
        """Automatic redshift and class for every object nobody has reviewed or changed; the quality is not touched"""
        keep = [i for i in range(len(self)) if self.objects["reviewed"][i] and int(self.objects["quality"][i]) < 0]
        saved = [self.objects[i].as_void().copy() for i in keep]
        changed = [i for i in sidecar.apply_auto(self.objects, self.auto.entries) if i not in keep]
        for i, row in zip(keep, saved):                         # judged 'bad data' here: leave alone
            for name in self.objects.colnames:
                self.objects[name][i] = row[name]
        return changed
