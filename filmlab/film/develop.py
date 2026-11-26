"""Film develop paths: C-41 density domain, E-6 linear positive."""

from __future__ import annotations

import numpy as np

from ..core.color import Grade, srgb_encode, tone
from . import analysis


def develop_negative(
    rgb: np.ndarray, pedestal: np.ndarray, base: np.ndarray, grade: Grade
) -> np.ndarray:
    """C-41: mask removal + inversion in log10 density, auto dmax per frame.

    Dmax is measured on the frame's *interior*: the holder masks the film
    edges into near-Dmax black, and those slivers would otherwise pin the
    normalisation, squeezing the whole picture into the bottom of the
    range — the washed-out, low-contrast look seen on real rolls.
    """
    D = analysis.density(rgb, pedestal, base)
    h, w = D.shape[:2]
    mh, mw = max(int(h * 0.06), 1), max(int(w * 0.06), 1)
    core = D[mh : h - mh, mw : w - mw]
    if core.size < 1000:
        core = D
    dmax = float(np.percentile(core.mean(axis=2), 99.5))
    x = D * np.asarray(grade.wb) / max(dmax, 1e-3) * grade.exposure
    return srgb_encode(tone(x, grade))


def develop_positive(rgb: np.ndarray, black: np.ndarray, grade: Grade) -> np.ndarray:
    """E-6: linear scale from per-channel film black to per-frame white."""
    lin = np.clip(rgb - black, 1.0, None)
    white = float(np.percentile(lin.mean(axis=2), 99.5))
    x = lin / max(white, 1.0) * grade.exposure * np.asarray(grade.wb)
    return srgb_encode(tone(x, grade))
