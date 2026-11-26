"""Frame splitting for long strip scans.

Signals per row (central window only, sprockets/edge print excluded):
  brightness  - high percentile; frames contain bright content
  texture     - row-wise spread; dark night frames still have structure
               while unexposed gaps are uniform film black

Saturated, texture-free rows are leader/tail fog: they are excluded
before normalisation (so they cannot compress the brightness scale)
and trimmed from frame edges. Detection runs are then regularised
against the film format prior by grid-anchor voting on frame pitch.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .analysis import SAT16
from .formats import FilmFormat


@dataclass
class Frame:
    start: int  # first row (full-resolution coordinates)
    end: int  # one past last row
    source: str = "detected"  # detected | texture | prior | manual
    confidence: float = 1.0


@dataclass
class SplitResult:
    frames: list[Frame] = field(default_factory=list)
    gaps: list[tuple[int, int]] = field(default_factory=list)  # ds coordinates
    pitch_px: float | None = None
    px_per_mm: float | None = None
    notes: list[str] = field(default_factory=list)


def _row_signals(small: np.ndarray, sprocket: bool) -> tuple[np.ndarray, np.ndarray]:
    """Smoothed per-row brightness and texture over the central window."""
    h, w, _ = small.shape
    c0, c1 = (int(w * 0.15), int(w * 0.85)) if sprocket else (int(w * 0.08), int(w * 0.92))
    core = small[:, c0:c1].mean(axis=2)
    bright = np.percentile(core, 85, axis=1)
    texture = core.std(axis=1)
    k = max(3, h // 300)
    kernel = np.ones(k) / k
    return (np.convolve(bright, kernel, mode="same"), np.convolve(texture, kernel, mode="same"))


def _runs(mask: np.ndarray, h: int) -> list[list[int]]:
    out, i = [], 0
    while i < h:
        if mask[i]:
            j = i
            while j < h and mask[j]:
                j += 1
            out.append([i, j])
            i = j
        else:
            i += 1
    return out


def _trim_fog(bounds: list[int], fog: np.ndarray) -> list[int]:
    """Shave saturated-uniform rows from a run's edges."""
    start, end = bounds
    while start < end - 4 and fog[start]:
        start += 1
    while end > start + 4 and fog[end - 1]:
        end -= 1
    return [start, end]


def column_bounds(rows: np.ndarray, pad_frac: float = 0.012) -> tuple[int, int]:
    """Content column range [c0, c1) within downsampled frame rows.

    Film borders (E-6 black frame edge, C-41 uniform base) are texture-free
    across the frame height; the exposed area is not. The longest content
    run wins, so stray edge printing outside the gate is ignored.
    """
    w = rows.shape[1]
    tex = rows.mean(axis=2).std(axis=0)  # per-column spread over rows
    k = max(3, w // 300)
    tex = np.convolve(tex, np.ones(k) / k, mode="same")
    hi = float(np.percentile(tex, 95))
    if hi <= 1e-6:
        return 0, w
    runs = _runs(tex > hi * 0.06, w)
    if not runs:
        return 0, w
    best = max(runs, key=lambda r: r[1] - r[0])
    pad = max(1, int(w * pad_frac))
    return max(0, best[0] - pad), min(w, best[1] + pad)


def strip_column_bounds(small: np.ndarray, frames: list[list[int]]) -> tuple[int, int]:
    """Median content column range across a strip's frames (consistent framing)."""
    bounds = [column_bounds(small[a:b]) for a, b in frames if b - a >= 8]
    if not bounds:
        _, w, _ = small.shape
        return 0, w
    c0 = int(np.median([b[0] for b in bounds]))
    c1 = int(np.median([b[1] for b in bounds]))
    return c0, c1


def split_strip(small: np.ndarray, step: int, fmt: FilmFormat | None) -> SplitResult:
    """Detect frames on a downsampled strip; frame coords are full-res."""
    res = SplitResult()
    h, w, _ = small.shape
    sprocket = fmt.sprocket if fmt else False
    bright, texture = _row_signals(small, sprocket)

    # fog rows: brighter than any *textured* content and texture-free
    # (leader / tail light strike). Textured rows set the ceiling, so
    # bright in-frame content (snow, sky) is never flagged; unexposed
    # ends that only look bright and uniform are.
    t_floor, t_hi = np.percentile(texture, 10), np.percentile(texture, 90)
    tex_lo = t_floor + 0.08 * max(t_hi - t_floor, 1.0)
    textured = texture >= tex_lo
    fog_thr = float(np.percentile(bright[textured], 98)) if textured.any() else SAT16
    fog = (bright > fog_thr) & (texture < tex_lo)
    if fog.any():
        res.notes.append(f"fog rows {int(fog.sum())} (ds) excluded")

    valid = ~fog
    if valid.any():
        b_floor, b_hi = np.percentile(bright[valid], 5), np.percentile(bright[valid], 95)
    else:
        b_floor, b_hi = np.percentile(bright, 5), np.percentile(bright, 95)
    bright_n = np.clip((bright - b_floor) / max(b_hi - b_floor, 1.0), 0, 1)
    tex_n = np.clip((texture - t_floor) / max(t_hi - t_floor, 1.0), 0, 1)
    score = 0.55 * bright_n + 0.45 * tex_n
    score[fog] = 0.0

    px_per_mm = (w * step) / fmt.film_width if fmt else None
    pitch0 = px_per_mm * fmt.pitch if fmt else None

    min_len = max(h // 50, int(0.35 * pitch0 / step)) if pitch0 else h // 50
    speck = max(4, h // 200)
    runs = [r for r in _runs(score > 0.22, h) if r[1] - r[0] >= speck]

    # bridge runs across dark frame interiors: a real inter-frame gap is
    # near the brightness floor AND texture-free; interior breaks are not
    def _gap_like(a: int, b: int) -> bool:
        if b <= a:
            return True
        mb = float(np.median(bright[a:b]))
        mt = float(np.median(texture[a:b]))
        return mb < b_floor * 1.8 and mt < tex_lo * 3.0

    bridge = max(h // 100, int(0.45 * pitch0 / step)) if pitch0 else h // 100
    merged: list[list[int]] = []
    for r in runs:
        if merged and r[0] - merged[-1][1] < bridge and not _gap_like(merged[-1][1], r[0]):
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    runs = [_trim_fog(r, fog) for r in merged]
    runs = [r for r in runs if r[1] - r[0] >= min_len]

    frames: list[list[int]] = runs

    if fmt and pitch0 and len(frames) >= 1:
        pitch_d = pitch0 / step
        frame_d = px_per_mm * fmt.frame_along / step
        centers = sorted((r[0] + r[1]) / 2 for r in frames)

        # measured pitch from center pairs that agree with the prior
        diffs = [b - a for a, b in zip(centers, centers[1:])]
        near = [d for d in diffs if abs(d / pitch_d - 1) < 0.25]
        if len(near) >= max(1, len(diffs) // 2) and near:
            pitch_d = float(np.median(near))
            res.px_per_mm = pitch_d * step / fmt.pitch
            res.notes.append(f"pitch measured {pitch_d * step:.0f}px")
        else:
            res.px_per_mm = px_per_mm
            res.notes.append(f"pitch from prior {pitch0:.0f}px")
        res.pitch_px = pitch_d * step

        # grid-anchor voting: choose the phase that explains most centers
        best_anchor, best_hits = centers[0], -1
        for anchor in centers:
            hits = sum(
                1
                for c in centers
                if abs(((c - anchor + pitch_d / 2) % pitch_d) - pitch_d / 2) < 0.25 * pitch_d
            )
            if hits > best_hits:
                best_anchor, best_hits = anchor, hits
        k_lo = int(np.floor((centers[0] - best_anchor) / pitch_d))
        k_hi = int(np.ceil((centers[-1] - best_anchor) / pitch_d))
        slots = [best_anchor + k * pitch_d for k in range(k_lo, k_hi + 1)]

        final: list[Frame] = []
        for i, slot in enumerate(slots):
            near_c = [c for c in centers if abs(c - slot) < 0.3 * pitch_d]
            if near_c:
                c, src, conf = near_c[0], "detected", 1.0
            else:
                # Probe only the frame's centre band: thin/night frames
                # score below the run threshold but well above blank film
                # or masked fog across their middle; a full-slot mean would
                # dilute them with neighbouring frame edges.
                lo, hi = max(int(slot - 0.25 * pitch_d), 0), min(int(slot + 0.25 * pitch_d), h)
                if hi > lo and (score[lo:hi].mean() > 0.10 or tex_n[lo:hi].mean() > 0.12):
                    c, src, conf = slot, "texture", 0.7
                    res.notes.append(f"frame {i + 1}: recovered by centre-band probe")
                else:
                    continue
            start = max(int(c - frame_d / 2), 0)
            end = min(int(c + frame_d / 2), h)
            if final and start < final[-1].end + 2:
                start = final[-1].end + 2
            if end - start >= frame_d * 0.5:
                final.append(Frame(start, end, src, conf))
        if final:
            frames = [[f.start, f.end] for f in final]

    if not frames:
        frames = [[0, h]]
        res.notes.append("no frames detected; using whole scan as one frame")

    # black gaps: inter-frame regions (plus dark, uniform lead/tail)
    gap_min = max(h // 100, 6)
    bounds = [x for r in frames for x in r]
    gaps = [
        (bounds[i + 1], bounds[i + 2])
        for i in range(0, len(bounds) - 2, 2)
        if bounds[i + 2] - bounds[i + 1] >= gap_min
    ]
    for edge in ((0, frames[0][0]), (frames[-1][1], h)):
        lo, hi = edge
        if hi - lo >= gap_min and np.mean(bright[lo:hi]) < b_floor + 0.15 * max(b_hi - b_floor, 1):
            gaps.append((lo, hi))
    res.gaps = gaps
    res.frames = [Frame(a * step, b * step, "detected") for a, b in frames]
    return res
