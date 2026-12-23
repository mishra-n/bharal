"""The fast PCA fit gives the old redshift.py's answers, on real spectra and all four classes."""
import glob
import os

import numpy as np
import pytest
from astropy.io import fits

from conftest import PROJECT, TEST, load_old
from bharal import fit

OLD = os.path.join(PROJECT, "redshifting-master")
if not os.path.isfile(os.path.join(OLD, "redshift.py")):
    pytest.skip("old redshift.py not here", allow_module_level=True)
os.environ["REDSHIFTING"] = OLD
old = load_old("old_redshift", os.path.join(OLD, "redshift.py"))
FIND = {"galaxy": old.findz_galaxy, "star": old.findz_star, "quasar": old.findz_qso, "hizgal": old.findz_latis}
FIT = {"galaxy": old.fitatz_galaxy, "star": old.fitatz_star, "quasar": old.fitatz_qso, "hizgal": old.fitatz_latis}
GRID = {"galaxy": (-0.01, 1.5, 0.01), "star": (-0.01, 0.01, 0.0005), "quasar": (-0.01, 4.0, 0.03), "hizgal": (2.5, 5.0, 0.03)}


def spectra():
    out = []
    for row in (1, 5, 40, 77, 120):
        for f in glob.glob(os.path.join(TEST, "0028ie5_spec1D", "0028ie5_%d_*.fits" % row)):
            d = fits.getdata(f)
            s = np.zeros(len(d), dtype=[(k, float) for k in d.dtype.names])
            for k in d.dtype.names:
                s[k] = d[k]
            s["mask"][(s["wave"] < 5200) | (s["wave"] > 9275) | ((s["wave"] > 7588) & (s["wave"] < 7684)) | (s["error"] == 0)] = 0
            out.append(s)
    return out


SPECTRA = spectra()


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("cls", list(FIND))
def test_scan_equals_old(cls):
    lo, hi, dz = GRID[cls]
    assert SPECTRA
    for s in SPECTRA:
        a = FIND[cls](s.copy(), zmin=lo, zmax=hi, dz=dz)
        b = fit.scan(s, cls, np.arange(lo, hi, dz))
        assert list(a.dtype.names) == list(b.dtype.names)
        np.testing.assert_allclose(b["z"], a["z"])
        np.testing.assert_allclose(b["chi2_pdf"], a["chi2_pdf"], rtol=2e-4)
        assert np.argmin(a["chi2_pdf"]) == np.argmin(b["chi2_pdf"])


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("cls", list(FIT))
def test_single_fit_equals_old(cls):
    z = {"galaxy": 0.33, "star": 0.0002, "quasar": 1.4, "hizgal": 3.0}[cls]
    for s in SPECTRA:
        _, model, chi2 = FIT[cls](s.copy(), z)
        m, c = fit.fit_at(s, cls, z)
        assert c == pytest.approx(chi2, rel=2e-4)
        ok = np.isfinite(m) & (np.asarray(model) != 0)          # the old star and LATIS fits blank some pixels
        assert ok.any()
        np.testing.assert_allclose(m[ok], np.asarray(model)[ok], atol=2e-3 * np.abs(m[ok]).max())


def test_nothing_to_fit_is_not_an_error():
    s = SPECTRA[0].copy()
    s["mask"] = 0
    t, z = fit.fit_all(s, "galaxy")
    assert z is None and fit.fit_at(s, "galaxy", 0.1)[0] is None


def test_merge_keeps_one_row_per_redshift():
    s = SPECTRA[0]
    t, z = fit.fit_all(s, "galaxy")
    u, _ = fit.fit_local(s, "galaxy", z)
    m = fit.merge(t, u)
    assert (np.diff(m["z"]) > 0).all() and len(m) <= len(t) + len(u)
    assert fit.merge(t, fit.scan(s, "star", [0.0])).dtype.names[-4] == "eigen11"
