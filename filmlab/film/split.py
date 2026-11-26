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


def _flag_blank_frames(
    frames: list[Frame], small: np.ndarray, texture: np.ndarray, res: SplitResult
) -> list[Frame]:
    """Flag (never remove) frames that look like unexposed / fogged film.

    Blank film has almost no horizontal structure: its column profile is
    flat (CV ~0.04 on real scans) while even a smooth night photo varies
    noticeably. The two populations are close, so automatic removal is
    unsafe — the frame is kept and reported, and the operator decides
    from the contact sheet (or by deleting the frame from roll.toml).
    """
    if len(frames) < 2:
        return frames
    _, w, _ = small.shape
    c0, c1 = int(w * 0.08), int(w * 0.92)
    tex_med = [float(np.median(texture[f.start : f.end])) for f in frames]
    norm = float(np.median(tex_med))
    for i, (f, t) in enumerate(zip(frames, tex_med), 1):
        seg = small[f.start : f.end, c0:c1].mean(axis=2)
        col = seg.mean(axis=0) if seg.size else np.zeros(1)
        cv = float(col.std() / max(abs(col.mean()), 1e-6))
        if cv < 0.05 and (norm <= 0 or t < 0.5 * norm):
            res.notes.append(
                f"frame {i}: looks blank/fogged (column CV {cv:.3f}, "
                f"texture {t:.3f} vs strip {norm:.3f}) — check the contact sheet"
            )
    return frames


def _anchor_bounds_to_gaps(
    frames: list[Frame], bright: np.ndarray, pitch_d: float, frame_d: float, h: int
) -> list[Frame]:
    """Place each interior frame edge on the measured inter-frame gap.

    Prior-centred bounds drift by a few percent of the pitch, which on
    density-space negatives shows up as a black band where the bound
    reaches into the clear film. The gap centre is the brightness minimum
    between two frame centres; the edge then sits half a gap away from it.
    """
    if len(frames) < 2:
        return frames
    gap_half = max((pitch_d - frame_d) / 2.0, 0.0)
    k = max(3, int(pitch_d) // 20)
    sm = np.convolve(bright.astype(np.float64), np.ones(k) / k, mode="same")
    out = [Frame(f.start, f.end, f.source, f.confidence) for f in frames]
    for i in range(len(out) - 1):
        a, b = out[i], out[i + 1]
        ca, cb = (a.start + a.end) / 2.0, (b.start + b.end) / 2.0
        mid = (ca + cb) / 2.0
        lo = int(max(mid - 0.3 * pitch_d, ca + 0.5 * frame_d))
        hi = int(min(mid + 0.3 * pitch_d, cb - 0.5 * frame_d))
        if hi - lo < 3:
            continue
        gc = lo + int(np.argmin(sm[lo:hi]))
        a.end = int(round(gc - gap_half))
        b.start = int(round(gc + gap_half))
    for f in out:
        f.start = max(f.start, 0)
        f.end = min(f.end, h)
        if f.end - f.start < frame_d * 0.5:
            f.start, f.end = int(f.end - frame_d), f.end  # keep a sane length
            f.start = max(f.start, 0)
    return [f for f in out if f.end - f.start >= frame_d * 0.5]


def _trim_gap_edges(
    start: int, end: int, bright: np.ndarray, texture: np.ndarray
) -> tuple[int, int]:
    """Pull frame bounds off unexposed film that crept in at the edges.

    Density-space negatives render clear film as black, so a bound that
    reaches into the inter-frame gap shows up as a black band. Only rows
    near the film base *and* texture-free are removed, at most 12% per
    side, so bright low-contrast content (sky, snow) stays put.
    """
    if end - start < 16:
        return start, end
    seg_b = bright[start:end]
    seg_t = texture[start:end]
    b_hi = float(np.percentile(seg_b, 95))
    t_hi = float(np.percentile(seg_t, 75))
    if b_hi <= 0 or t_hi <= 0:
        return start, end
    b_bar, t_bar = 0.08 * b_hi, 0.12 * t_hi
    limit = max(int(0.12 * (end - start)), 1)
    lo, hi = start, end
    for _ in range(limit):
        if lo < hi and seg_b[lo - start] < b_bar and seg_t[lo - start] < t_bar:
            lo += 1
        else:
            break
    for _ in range(limit):
        if hi > lo and seg_b[hi - 1 - start] < b_bar and seg_t[hi - 1 - start] < t_bar:
            hi -= 1
        else:
            break
    return lo, hi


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
    tex_lo = t_floor + 0.08 * max(t_hi - t_floor, 1e-6)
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
    # Scale-agnostic normalisation: the input may be uint16-scale raw data
    # or density values around 0..1.5, so the divisor guard must be a tiny
    # epsilon, never 1.0 (which silently un-normalises density input).
    b_range = max(b_hi - b_floor, 1e-6)
    t_range = max(t_hi - t_floor, 1e-6)
    bright_n = np.clip((bright - b_floor) / b_range, 0, 1)
    tex_n = np.clip((texture - t_floor) / t_range, 0, 1)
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
        return (mb < b_floor + 0.12 * b_range) and (mt < tex_lo * 3.0)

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
                if hi > lo:
                    band_tex = float(tex_n[lo:hi].mean())
                    band_score = float(score[lo:hi].mean())
                    # A real frame — however dark or thin — carries some
                    # structure; blank or fogged film is bright but flat,
                    # so brightness alone must never recover a slot.
                    ok = band_tex > 0.10 or (band_score > 0.22 and band_tex > 0.04)
                else:
                    ok = False
                if ok:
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
            final = _anchor_bounds_to_gaps(final, bright, pitch_d, frame_d, h)
            # trim after anchoring: gap rows re-enter bounds when the real
            # gap is wider than the format prior
            for f in final:
                f.start, f.end = _trim_gap_edges(f.start, f.end, bright, texture)
            # A frame cut off by the strip's end cannot be delivered whole
            # (usually the leader's frame-number imprint, or a partial last
            # exposure). Interior short frames are left to the blank check.
            kept = []
            for i, f in enumerate(final, 1):
                at_edge = f.start <= 0.15 * frame_d or f.end >= h - 0.15 * frame_d
                if at_edge and (f.end - f.start) < 0.75 * frame_d:
                    res.notes.append(
                        f"frame {i}: dropped — truncated by the strip end "
                        f"({f.end - f.start}/{int(frame_d)} rows)"
                    )
                    continue
                kept.append(f)
            final = _flag_blank_frames(kept, small, texture, res)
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
