"""Physical constants and fixed conventions (see configs/grid.yaml for the lattice)."""
import numpy as np

C_KMS = 299792.458
LN10 = float(np.log(10.0))

# canonical observed-frame lattice (log10 Angstrom); integers in units of 1e-4 dex avoid FP drift
DLOGLAM = 1.0e-4
LOGLAM0 = 3.6769
NPIX = 2940
LOGLAM0_INT = 36769          # LOGLAM0 / DLOGLAM

# posterior redshift lattice: log10(1+z) = ZLAT_LOG1PZ0 + m * DLOGLAM
ZLAT_LOG1PZ0 = -0.0045
ZLAT_LOG1PZ0_INT = -45
ZLAT_N = 8911

# sky residual (vacuum) masked at train and predict time
SKY_LINE_VAC = 5578.5
SKY_HALFWIDTH = 7.0

CLASS_NAMES = ("galaxy", "hizgal", "star", "quasar", "none")
CLASS_ID = {name: i for i, name in enumerate(CLASS_NAMES)}
CLASS_ALIASES = {"highzgal": "hizgal", "hizgal": "hizgal", "galaxy": "galaxy",
                 "star": "star", "quasar": "quasar", "qso": "quasar", "none": "none"}

QUALITY_SECURE = 2
QUALITY_SINGLE = 1
QUALITY_NONE = 0
QUALITY_BAD = -1

# rest-frame vacuum wavelengths (Angstrom) of the lines used by the line-finder head
LINE_FINDER = (
    ("Lya", 1215.67), ("CIV", 1549.06), ("CIII", 1908.73), ("MgII", 2798.75),
    ("OII", 3728.48), ("CaK", 3934.78), ("Hb", 4862.68), ("OIII", 5008.24),
    ("Ha", 6564.61), ("NaD", 5895.92),
)
