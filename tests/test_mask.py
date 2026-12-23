"""Files stay readable by the old GUI: columns, order, the _spec1D folder, backups."""
import os

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from conftest import PROJECT
from bharal.mask import LEGACY_COLUMNS, Mask, resolve


def test_resolve():
    assert resolve("/a/b/m1") == resolve("/a/b/m1_spec1D") == resolve("/a/b/m1_spec1D/") == ("/a/b", "m1")


def test_save_keeps_columns_and_backs_up(mask_copy):
    before = Table.read(os.path.join(mask_copy, "0028ie5_spec1D", "0028ie5_objects.fits"))
    m = Mask(os.path.join(mask_copy, "0028ie5"))
    m.set(3, redshift=0.1234, quality=2, comment="two lines", reviewed=True)
    m.save_objects()
    after = Table.read(m.objects_file)
    assert after.colnames == list(LEGACY_COLUMNS) + ["quality_auto", "p_correct", "z_source", "reviewed"]
    for name in LEGACY_COLUMNS:
        assert after[name].dtype == before[name].dtype
        same = np.array([str(a) == str(b) or (name == "comment" and str(b) in ("none", "b'none'")) for a, b in zip(before[name], after[name])])
        assert same[np.arange(len(m)) != 3].all()
    assert after["comment"][3] in (b"two lines", "two lines")
    first = m.objects_file.replace("_objects.fits", "_objects_first_bkp.fits")
    assert Table.read(first).colnames == before.colnames
    m2 = Mask(os.path.join(mask_copy, "0028ie5"))
    m2.save_objects()
    assert Table.read(first).colnames == before.colnames          # never overwritten
    assert m2.reviewed(3) and not m2.reviewed(4)


def test_spectrum_round_trip(mask_copy):
    m = Mask(os.path.join(mask_copy, "0028ie5"))
    old = fits.getdata(m.spec_file(0)).copy()
    s = m.load(0)
    assert s.image.shape[1] == len(s.spec) == len(s.wave2d)
    assert abs(s.wave2d - s.spec["wave"]).max() < 0.01
    m.save_spectrum(0, s)
    new = fits.getdata(m.spec_file(0))
    assert new.dtype.names == old.dtype.names
    for k in new.dtype.names:
        np.testing.assert_array_equal(new[k], old[k])


def test_auto_result(mask_copy):
    m = Mask(os.path.join(mask_copy, "0028ie5"))
    assert len(m.auto) == 143
    for i in range(len(m)):
        e = m.auto.entry(i)
        assert abs(sum(e["probs"]) + e["prob_none"] - 1) < 1e-4
        for z, cls, _ in e["choices"]:
            assert m.auto.model(i, z, cls, 2749) is not None, (i, z, cls)
    m.set(5, quality=2, redshift=0.5)
    m.set(6, quality=-1, reviewed=True)                             # 'bad data', judged here
    changed = m.apply_auto()
    assert 5 not in changed and 6 not in changed and m.get(6, "redshift") == 0
    assert (m.objects["quality"][changed] == -1).all()              # never a human quality
    assert m.source_of(0, *m.auto.entry(0)["choices"][0][:2]) == "auto"
    assert m.source_of(0, *m.auto.entry(0)["choices"][1][:2]) == "auto-alt"
    assert m.source_of(0, 0.7, "galaxy") == "human"


def test_make_spec1d_equals_old(tmp_path, monkeypatch):
    """The old createSpec1Dfiles, run from its source, against ours"""
    old = os.path.join(PROJECT, "redshifting-fork", "cubs_redshifting.py")
    if not os.path.isfile(old):
        pytest.skip("old GUI not here")
    source = open(old).read()
    code = source[source.index("def formatspectrum"):source.index("class ldss3_redshiftgui")]
    rng = np.random.default_rng(1)
    for side in ("old", "new"):
        os.makedirs(tmp_path / side / "mm")
    rows = []
    for k, (ident, kind) in enumerate([("1001", "SLIT"), ("1002", "HOLE"), ("1003", "SLIT")]):
        rows.append(("mm/%s_1dspec.fits" % ident, ident, kind))
        data = rng.normal(size=(6, 300)).astype("f4")
        data[5] = abs(data[5])
        data[4, 5], data[5, 9], data[5, 20] = np.nan, np.nan, 0.0
        h = fits.Header(dict(CRVAL1=5000.0, CRPIX1=1.0, CD1_1=2.0, EXTRPOS=20.5 + k, APER=8.0))
        h["DC-FLAG"] = 0
        if ident != "1003":                                         # one file is missing
            for side in ("old", "new"):
                fits.writeto(tmp_path / side / rows[-1][0], data, h)
    info = Table(rows=rows, names=("spec1d", "object", "smf_type"))
    for side in ("old", "new"):
        info.write(tmp_path / side / "mm" / "mm_maskinfo.fits")
    monkeypatch.chdir(tmp_path / "old")
    space = dict(np=np, os=os, fits=fits, Table=Table)
    exec("from astropy.table import Column\n" + code, space)
    space["createSpec1Dfiles"]("mm")
    m = Mask(str(tmp_path / "new" / "mm"))
    assert len(m.missing) == 1
    a, b = tmp_path / "old" / "mm_spec1D", tmp_path / "new" / "mm_spec1D"
    assert sorted(os.listdir(a)) == sorted(os.listdir(b))
    ta, tb = Table.read(a / "mm_objects.fits"), Table.read(b / "mm_objects.fits")
    assert ta.colnames == tb.colnames
    for c in ta.colnames:
        assert ta[c].dtype == tb[c].dtype, c
        assert [str(x) for x in ta[c]] == [str(x) for x in tb[c]], c
    for f in ("mm_1_1001.fits", "mm_2_1002.fits"):
        x, y = fits.getdata(a / f), fits.getdata(b / f)
        assert x.dtype == y.dtype
        for c in x.dtype.names:
            np.testing.assert_array_equal(x[c], y[c])


def test_blank_comments_become_none(mask_copy):
    """The old GUI cannot open a blank comment"""
    path = os.path.join(mask_copy, "0028ie5_spec1D", "0028ie5_objects.fits")
    t = Table.read(path)
    t["comment"] = np.array([b""] * len(t), dtype="S50")
    t["comment"][3] = b"two objects"
    t.write(path, overwrite=True)
    m = Mask(os.path.join(mask_copy, "0028ie5"))
    assert [m.get(i, "comment") for i in (0, 3)] == ["none", "two objects"]
    m.save_objects()
    t = Table.read(path)
    assert not np.ma.is_masked(t["comment"][0]) and t["comment"][0] in (b"none", "none")
