"""Grading-free frame export.

raw    - the unmodified scan values, cropped (16-bit TIFF, no colour
         math): feed darktable's negadoctor or archive as digital negative.
linear - colour-normalised (mask removed / black subtracted) but gamma-free:
         a flat positive for Capture One / Lightroom to grade.
"""

from __future__ import annotations

import numpy as np

from . import analysis


def linear_develop(rgb: np.ndarray, film_type: str, profile) -> np.ndarray:
    """Colour-normalised linear [0,1] image without tone curve or gamma."""
    if film_type == "c41":
        D = analysis.density(
            rgb, np.asarray(profile.pedestal, np.float32), np.asarray(profile.base, np.float32)
        )
        dmax = float(np.percentile(D.mean(axis=2), 99.5))
        return np.clip(D * np.asarray(profile.wb, np.float32) / max(dmax, 1e-3), 0.0, 1.0)
    lin = np.clip(rgb - np.asarray(profile.black, np.float32), 1.0, None)
    white = float(np.percentile(lin.mean(axis=2), 99.5))
    return np.clip(lin / max(white, 1.0), 0.0, 1.0)
