"""Every key of the program, in one table.

Buttons, hovers, menus, the hint row, the key list (?) and the key handler all read this table, so what is
shown is always what works.  No Qt here.

keys    what the user presses: a character as typed, or one of the names Space, Up, Down, Left, Right, Return
cap     what is drawn on the key cap
scope   any    works everywhere
        plot   acts at the mouse position, in the spectrum or the chi2 plot
        spec   acts at the mouse position in the 1D or 2D spectrum
        chi2   acts at the mouse position in the chi2 plot
where   button, hint (row under the plots), menu, line (menu of lines): where its control lives
legacy  True for a key the old GUI already had, with the same meaning
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Action:
    id: str
    keys: tuple
    label: str
    tip: str
    scope: str = "any"
    where: str = "button"
    legacy: bool = True
    cap: str = ""

    @property
    def keycap(self):
        return self.cap or self.keys[0]


def _a(id, keys, label, tip, **kw):
    return Action(id, tuple(keys) if not isinstance(keys, str) else (keys,), label, tip, **kw)


ACTIONS = [
    # moving between objects
    _a("next", "n", "Next", "Next object in the list (saves this one)"),
    _a("prev", "b", "Previous", "Previous object in the list (saves this one)"),
    _a("next10", "N", "Forward 10", "Ten objects forward", where="menu"),
    _a("prev10", "B", "Back 10", "Ten objects back", where="menu"),
    _a("least", "Q", "Least confident", "Go to the unreviewed object with the lowest automatic confidence; again for the next lowest",
       where="menu"),
    # automatic redshifts
    _a("auto", "R", "Auto redshift", "Automatic redshifts for the whole mask: runs the engine if there is no result yet, "
       "then gives every unreviewed object its automatic redshift and class (never a quality)"),
    _a("confirm", "Space", "Confirm and next", "Accept the automatic first choice with its automatic flag, then go to the next object",
       legacy=False, cap="Space"),
    _a("cand_down", "Down", "Next candidate", "Look at the next candidate (nothing is changed)", legacy=False, cap="↓", where="hint"),
    _a("cand_up", "Up", "Previous candidate", "Look at the previous candidate (nothing is changed)", legacy=False, cap="↑", where="hint"),
    _a("cand_next", "o", "Use next candidate", "Put the next candidate on this object", where="menu"),
    _a("cand_prev", "i", "Use previous candidate", "Put the previous candidate on this object", where="menu"),
    # quality
    _a("q2", ("a", "A"), "Secure", "Quality 2: secure redshift", cap="A"),
    _a("q1", ("s", "S"), "Single line", "Quality 1: single-line redshift", cap="S"),
    _a("q0", ("d", "D"), "No redshift", "Quality 0: no redshift", cap="D"),
    _a("qbad", ("f", "F"), "Bad data", "Quality -1: something is wrong with this spectrum", cap="F"),
    # class
    _a("galaxy", ("g", "G"), "Galaxy", "Class galaxy", cap="G"),
    _a("star", ("h", "H"), "Star", "Class star", cap="H"),
    _a("quasar", ("j", "J"), "Quasar", "Class quasar", cap="J"),
    _a("hizgal", ("k", "K"), "High-z galaxy", "Class high-redshift galaxy (LATIS templates)", cap="K"),
    # fits
    _a("fit", "r", "Fit all z", "PCA fit over all redshifts with the current class and mask"),
    _a("fit_local", "l", "Fit near z", "PCA fit close to the redshift shown"),
    _a("fit_all", "/", "Fit whole mask", "Automask and PCA fit of every object without a fit or a review, each with its own class", where="menu"),
    _a("z_here", "z", "Set z here", "χ² plot: take the redshift under the mouse", scope="chi2", where="hint"),
    _a("z_refit", "z", "Refit here", "Spectrum: refit the model at this redshift", scope="spec", where="hint"),
    # masking
    _a("mask", "m", "Mask", "Mask a wavelength range: press at one end, then at the other", scope="spec"),
    _a("unmask", ("u", "U"), "Unmask", "Unmask a wavelength range: press at one end, then at the other", scope="spec"),
    _a("automask", "M", "Automask", "Mask both ends of the spectrum and the A band"),
    _a("automask2", "c", "Automask from 2D", "Mask pixels that look bad in the 2D spectrum", where="menu"),
    # view
    _a("zoom_x_in", "x", "zoom in λ", "Zoom in along x at the mouse", scope="plot", where="hint"),
    _a("zoom_x_out", "X", "out", "Zoom out along x at the mouse", scope="plot", where="hint"),
    _a("zoom_y_in", "y", "zoom in flux", "Zoom in along y at the mouse", scope="plot", where="hint"),
    _a("zoom_y_out", "Y", "out", "Zoom out along y at the mouse", scope="plot", where="hint"),
    _a("pan_l", "[", "pan", "Pan left by a third of the view", scope="plot", where="hint"),
    _a("pan_r", "]", "pan", "Pan right by a third of the view", scope="plot", where="hint"),
    _a("pan_ll", "{", "Pan left a full view", "Pan left by a full view", scope="plot", where="menu"),
    _a("pan_rr", "}", "Pan right a full view", "Pan right by a full view", scope="plot", where="menu"),
    _a("lim_l", "e", "left edge", "Left edge of the plot at the mouse", scope="spec", where="hint"),
    _a("lim_r", "E", "right", "Right edge of the plot at the mouse", scope="spec", where="hint"),
    _a("lim_t", "t", "top", "Top of the plot at the mouse", scope="spec", where="hint"),
    _a("lim_b", "T", "bottom", "Bottom of the plot at the mouse", scope="spec", where="hint"),
    _a("reset", ("w", "W"), "Full view", "Show the full spectrum", cap="W"),
    _a("smooth_up", ("=", "+"), "Smoother", "Smooth the 1D spectrum more", cap="+"),
    _a("smooth_down", ("-", "_"), "Less smooth", "Smooth the 1D spectrum less", cap="−"),
    # small steps in redshift
    _a("dz_m4", ";", "z − 0.0001", "Redshift down by 0.0001", where="menu"),
    _a("dz_p4", "'", "z + 0.0001", "Redshift up by 0.0001", where="menu"),
    _a("dz_m3", ":", "z − 0.001", "Redshift down by 0.001", where="menu"),
    _a("dz_p3", '"', "z + 0.001", "Redshift up by 0.001", where="menu"),
    _a("dz_m2", ",", "z − 0.01", "Redshift down by 0.01", where="menu"),
    _a("dz_p2", ".", "z + 0.01", "Redshift up by 0.01", where="menu"),
    _a("dz_m1", "<", "z − 0.1", "Redshift down by 0.1", where="menu"),
    _a("dz_p1", ">", "z + 0.1", "Redshift up by 0.1", where="menu"),
    _a("dz_m0", "Left", "z − 1", "Redshift down by 1", where="menu", cap="←"),
    _a("dz_p0", "Right", "z + 1", "Redshift up by 1", where="menu", cap="→"),
    # files and help
    _a("save", ("Return", "`", "~"), "Save", "Save now (every change is saved anyway)", where="menu", cap="⏎"),
    _a("help", "?", "Keys", "List of all keys", legacy=False),
]

DZ = {"dz_m4": -1e-4, "dz_p4": 1e-4, "dz_m3": -1e-3, "dz_p3": 1e-3, "dz_m2": -1e-2, "dz_p2": 1e-2,
      "dz_m1": -0.1, "dz_p1": 0.1, "dz_m0": -1.0, "dz_p0": 1.0}

# "the line under the mouse is ...": key (or None), label, vacuum wavelength the old GUI used
LINE_KEYS = [
    ("1", "Hα", 6564.61), ("2", "[O III] 5008", 5008.240), ("3", "[O III] 4960", 4960.295), ("4", "Hβ", 4862.68),
    ("5", "Hγ", 4341.68), ("6", "Hδ", 4102.89), ("7", "[O II] 3728", 3728.60), ("8", "C III] 1908", 1908.734),
    ("9", "C IV 1549", 1549.48), ("0", "Lyα", 1215.24), ("!", "Na I 5896", 5895.6), ("@", "Mg I 5177", 5176.7),
    ("#", "G band", 4305.61), ("$", "Ca II H", 3969.588), ("%", "Ca II K", 3934.777), ("^", "Mg II 2799", 2799.117),
    (None, "O VI 1034", 1033.82), (None, "N V 1241", 1240.81), (None, "O III] 1666", 1665.85), (None, "[O III] 4364", 4364.436),
    (None, "[O I] 6302", 6302.046), (None, "[O I] 6365", 6365.536), (None, "[N II] 6550", 6549.86), (None, "[N II] 6585", 6585.27),
    (None, "[S II] 6718", 6718.29), (None, "[S II] 6733", 6732.67), (None, "Ca II 8500", 8500.36), (None, "Ca II 8544", 8544.44),
    (None, "Ca II 8665", 8664.52),
]
LINES = [Action("line_%d" % i, (k,) if k else (), label, "The feature under the mouse is %s" % label, scope="spec", where="line", cap=k or "")
         for i, (k, label, w) in enumerate(LINE_KEYS)]
LINE_WAVE = {"line_%d" % i: w for i, (k, label, w) in enumerate(LINE_KEYS)}

BY_ID = {a.id: a for a in ACTIONS + LINES}


def find(key, over):
    """Action for a key pressed while the mouse is (or was last) over 'spec' or 'chi2'; None if the key is not used."""
    for a in ACTIONS + LINES:
        if key in a.keys and (a.scope in ("any", "plot") or a.scope == over):
            return a
    return None


def groups():
    """The key list for the help page: [(title, [actions])]"""
    pick = lambda *ids: [BY_ID[i] for i in ids]
    return [
        ("Objects", pick("next", "prev", "next10", "prev10", "least", "save")),
        ("Automatic redshifts", pick("auto", "confirm", "cand_down", "cand_up", "cand_next", "cand_prev")),
        ("Quality", pick("q2", "q1", "q0", "qbad")),
        ("Class", pick("galaxy", "star", "quasar", "hizgal")),
        ("Fits", pick("fit", "fit_local", "fit_all", "z_here", "z_refit")),
        ("Masking", pick("mask", "unmask", "automask", "automask2")),
        ("View, at the mouse", pick("zoom_x_in", "zoom_x_out", "zoom_y_in", "zoom_y_out", "pan_l", "pan_r", "pan_ll", "pan_rr", "lim_l", "lim_r",
                                    "lim_t", "lim_b", "reset", "smooth_up", "smooth_down")),
        ("Redshift steps", pick(*DZ)),
        ("The line under the mouse is", [a for a in LINES if a.keys]),
        ("This program", pick("help")),
    ]
