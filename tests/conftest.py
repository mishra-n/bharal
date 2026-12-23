import os
import shutil
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
TEST = os.path.join(ROOT, "test_masks")
PROJECT = os.path.dirname(ROOT)


@pytest.fixture
def mask_copy(tmp_path):
    """A throw-away copy of the test mask with the engine's result beside it; the 2D frames are linked, not copied"""
    if not os.path.isdir(os.path.join(TEST, "0028ie5_spec1D")):
        pytest.skip("test mask not here")
    os.symlink(os.path.join(TEST, "0028ie5"), tmp_path / "0028ie5")
    shutil.copytree(os.path.join(TEST, "0028ie5_spec1D"), tmp_path / "0028ie5_spec1D")
    for name in ("0028ie5_zauto.csv", "0028ie5_zauto_models.fits"):
        shutil.copy(os.path.join(TEST, "results", name), tmp_path / "0028ie5_spec1D")
    return str(tmp_path)


@pytest.fixture
def reviewed_copy(mask_copy):
    """The same copy as somebody leaves it after a review with the old GUI: their objects file and chi2 scans"""
    folder = os.path.join(mask_copy, "0028ie5_spec1D")
    shutil.copy(os.path.join(TEST, "0028ie5_reviewed_objects.fits"), os.path.join(folder, "0028ie5_objects.fits"))
    for name in os.listdir(os.path.join(TEST, "reviewed_fits")):
        shutil.copy(os.path.join(TEST, "reviewed_fits", name), folder)
    return mask_copy


def load_old(name, path):
    """Import a module of the old GUI's folder under another name"""
    import importlib.util
    if not os.path.isfile(path):
        pytest.skip("old GUI not here")
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m
