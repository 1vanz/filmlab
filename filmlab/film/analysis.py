"""Profile estimation: pedestal, film base, negative detection, white balance.

All estimators run on downsampled float32 RGB so a whole roll analyses
in seconds without full-resolution I/O.
"""

from __future__ import annotations

import numpy as np

EPS = 1.0
SAT = 0.95 * 65535.0
SAT16 = 0.98 * 65535.0


def estimate_pedestal(small: np.ndarray) -> np.ndarray:
    """Scanner black floor per channel (low percentile; refined by gaps
    when the scan is a strip — see :func:`gap_black`)."""
    flat = small.reshape(-1, 3)
    return np.percentile(flat, 0.1, axis=0)


def gap_black(small: np.ndarray, gaps: list[tuple[int, int]]) -> np.ndarray | None:
    """Effective film black per channel from unexposed gap rows.

    For E-6 the reversal black carries a strong colour cast and must be
    subtracted per channel. Returns None when no usable gaps exist.
    """
    if not gaps:
        return None
    _, w, _ = small.shape
    c0, c1 = int(w * 0.10), int(w * 0.90)
    parts = [small[a:b, c0:c1].reshape(-1, 3) for a, b in gaps if b - a >= 8]
    if not parts:
        return None
    return np.median(np.concatenate(parts), axis=0)


def estimate_base(small: np.ndarray, negative: bool) -> np.ndarray:
    """Film base (Dmin) reference: brightest unsaturated pixels.

    For C-41 negatives the clear base is red-led, so the red channel
    picks it out; for positives any channel's bright tail works.
    """
    flat = small.reshape(-1, 3)
    valid = flat[flat.max(axis=1) < SAT]
    if len(valid) < 100:
        valid = flat
    if negative:
        thr = np.percentile(valid[:, 0], 99.5)
        sel = valid[valid[:, 0] >= thr]
    else:
        thr = np.percentile(valid.max(axis=1), 99.5)
        sel = valid[valid.max(axis=1) >= thr]
    base = np.median(sel, axis=0)
    return np.clip(base, 1.0, None)


def estimate_base_orange(small: np.ndarray) -> np.ndarray:
    """Film base for a colour negative: brightest pixels carrying the
    orange-mask signature (R/B > 1.35).

    A neutral light-leak band is often brighter than the real base and
    would otherwise win the brightest-pixel race in :func:`estimate_base`,
    shifting the whole density scale so that clear film reads as dense.
    """
    flat = small.reshape(-1, 3)
    valid = flat[flat.max(axis=1) < SAT]
    if len(valid) < 100:
        valid = flat
    rb = valid[:, 0] / np.maximum(valid[:, 2], 1.0)
    orange = valid[rb > 1.35]
    pool = orange if len(orange) >= 100 else valid
    thr = np.percentile(pool[:, 0], 99.5)
    sel = pool[pool[:, 0] >= thr]
    return np.clip(np.median(sel, axis=0), 1.0, None)


def detect_type(small: np.ndarray) -> str:
    """Classify a strip as a negative ('c41' path) or a positive ('e6').

    Strongest signal first: a negative's clear film (gaps, blank ends)
    is the brightest thing on the scan and has no texture, while a
    positive's bright tail is textured scene content. BUT unexposed
    reversal film and light-struck ends are also bright and uniform —
    so the clear-film test only counts inside the strip (fog tails sit
    at the very ends; negative gaps sit between frames). Otherwise fall
    back to the orange-mask ratio of the bright tail.

    Limitations: a strongly warm-toned positive, or a negative whose
    clear film appears only at the ends, can confuse this — pass --type.
    """
    _, w, _ = small.shape
    # central window only: the holder masks the film edges dark, which
    # would make even clear-film gap rows look "textured" full-width
    core = small[:, int(w * 0.08) : int(w * 0.92)]
    lum = core.mean(axis=2)
    row_mean = lum.mean(axis=1)
    row_spread = lum.std(axis=1)
    h = len(row_mean)
    bright = row_mean >= np.percentile(row_mean, 99)
    floor = np.percentile(row_spread, 90)
    interior = slice(int(h * 0.15), int(h * 0.85))
    interior_bright = bright[interior] & (row_spread[interior] < 0.25 * max(floor, 1.0))
    if interior_bright.any():
        return "c41"
    base = estimate_base(small, negative=True)
    if base[0] / max(base[2], 1.0) > 1.35:
        return "c41"
    return "e6"


def density(raw: np.ndarray, ped: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Log10 density relative to the film base; mask removal + inversion.

    Both the film base and the pixel values sit on the scanner pedestal,
    so it is subtracted from each before the ratio (gaps -> D = 0).
    """
    lin = np.clip(raw - ped, EPS, None)
    ref = np.clip(base - ped, EPS, None)
    return np.clip(np.log10(ref / lin), 0.0, None)


def auto_wb(D: np.ndarray, damp: float = 0.75) -> np.ndarray:
    """Grey-world gains from unclipped midtones.

    Highlights are useless for colour: on a negative the brightest areas
    sit at D = 0 and the clip erases the per-channel differences (that is
    why a highlight-based estimate left real Portra scans cyan). Midtones
    keep all three channels live. Gains are damped (``damp`` < 1) so a
    genuinely tinted scene — sunset, dusk — is corrected only partway.
    """
    lum = D.mean(axis=2)
    pos = lum > 1e-4
    if int(pos.sum()) < 500:
        return np.ones(3)
    lo, hi = np.percentile(lum[pos], [40, 90])
    sel = pos & (lum >= lo) & (lum <= hi)
    if int(sel.sum()) < 200:
        return np.ones(3)
    m = D[sel].mean(axis=0)
    gains = np.clip(m.mean() / np.maximum(m, 1e-6), 0.5, 2.0)
    return np.clip(gains**damp, 0.5, 2.0)


def wb_from_neutral(D: np.ndarray) -> np.ndarray:
    """White balance from a user-picked neutral patch (median densities)."""
    m = np.median(D.reshape(-1, 3), axis=0)
    return np.clip(m.mean() / m, 0.5, 2.0)
