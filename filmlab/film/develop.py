"""Film develop paths: C-41 density domain, E-6 linear positive."""

from __future__ import annotations

import numpy as np

from ..core.color import Grade, srgb_encode, tone
from . import analysis


def develop_negative(
    rgb: np.ndarray, pedestal: np.ndarray, base: np.ndarray, grade: Grade
) -> np.ndarray:
    """C-41: mask removal + inversion in log10 density, auto dmax per frame."""
    D = analysis.density(rgb, pedestal, base)
    dmax = float(np.percentile(D.mean(axis=2), 99.5))
    x = D * np.asarray(grade.wb) / max(dmax, 1e-3) * grade.exposure
    return srgb_encode(tone(x, grade))


def develop_positive(rgb: np.ndarray, black: np.ndarray, grade: Grade) -> np.ndarray:
    """E-6: linear scale from per-channel film black to per-frame white."""
    lin = np.clip(rgb - black, 1.0, None)
    white = float(np.percentile(lin.mean(axis=2), 99.5))
    x = lin / max(white, 1.0) * grade.exposure * np.asarray(grade.wb)
    return srgb_encode(tone(x, grade))
