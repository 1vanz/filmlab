"""Develop-path tests: exposure normalisation robustness."""

import numpy as np

from filmlab.core.color import Grade
from filmlab.film.develop import develop_negative


def _synthetic(ped, base, dfield):
    """Raw scanner values that produce the requested optical density."""
    return (ped + (base - ped) / (10.0**dfield)).astype(np.float32)


def test_dense_border_does_not_flatten_the_picture():
    """Holder-masked edges sit near Dmax; they must not set the scale.

    On real rolls a ~2% sliver of near-Dmax black at the frame edges
    pinned dmax, compressing the whole picture into the bottom of the
    range — the washed-out look. dmax is measured on the interior.
    """
    ped = np.array([3000.0, 3000.0, 3000.0], np.float32)
    base = np.array([50000.0, 40000.0, 32000.0], np.float32)
    h, w = 200, 300
    d = np.zeros((h, w, 3), np.float32)
    d[20:-20, 20:-20] = np.linspace(0.0, 0.5, h - 40)[:, None, None]
    d[:10] = 3.0  # dense holder mask
    d[-10:] = 3.0
    d[:, :10] = 3.0
    d[:, -10:] = 3.0
    y = develop_negative(_synthetic(ped, base, d), ped, base, Grade())
    lum = y[20:-20, 20:-20].mean(axis=2)
    assert np.percentile(lum, 95) > 0.6


def test_clear_film_is_black_and_dense_film_is_white():
    """Polarity: D=0 (clear film / gaps) -> black; dense film -> white."""
    ped = np.array([3000.0, 3000.0, 3000.0], np.float32)
    base = np.array([50000.0, 40000.0, 32000.0], np.float32)
    d = np.zeros((120, 160, 3), np.float32)
    d[:60] = 0.0  # clear, unexposed film
    d[60:] = 0.8  # dense film (bright scene content)
    y = develop_negative(_synthetic(ped, base, d), ped, base, Grade())
    clear, dense = y[:50].mean(), y[-50:].mean()
    assert clear < 0.2 and dense > 0.8
