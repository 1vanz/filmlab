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
        if cv < 0.03 and (norm <= 0 or t < 0.2 * norm):
            res.notes.append(
                f"frame {i}: looks blank/fogged (column CV {cv:.3f}, "
                f"texture {t:.3f} vs strip {norm:.3f}) — check the contact sheet"
            )
    return frames


def _gap_rows(
    bright: np.ndarray,
    texture: np.ndarray,
    b_floor: float,
    b_range: float,
    tex_lo: float,
    gap_bright: bool,
) -> np.ndarray:
    """Rows that look like unexposed film: texture-free *and* at the
    brightness end the film base occupies.

    Clear film reads dark on a negative split in density space (and on a
    positive scan) but bright on a raw negative scan, so the polarity has
    to be explicit — anchoring to the wrong end drags frame edges into
    the inter-frame gap (black bands) or into the image itself. The
    margin is narrow on purpose: only near-base rows qualify, so thin but
    smooth image content (hazy sky) is not mistaken for unexposed film.
    """
    margin = 0.08 * max(b_range, 1e-6)
    if gap_bright:
        extreme = bright > b_floor + b_range - margin
    else:
        extreme = bright < b_floor + margin
    return extreme & (texture < max(tex_lo, 1e-6))


def _anchor_bounds_to_gaps(
    frames: list[Frame],
    slots: list[float],
    gap_rows: np.ndarray,
    pitch_d: float,
    frame_d: float,
    h: int,
) -> list[Frame]:
    """Place each interior frame edge on the measured inter-frame gap.

    Prior-centred bounds drift by a few percent of the pitch, which shows
    up as a band of clear film along the frame edge. Adjacent slots sit
    exactly one pitch apart, so the real gap straddles their midpoint:
    the longest unexposed-film run within ±0.3 pitch of it is the gap, and
    the frame edges snap to its two ends. Using slot midpoints (rather
    than detected frame centres) keeps this working when a frame was cut
    short or clamped at the strip end.
    """
    if len(frames) < 2 or len(slots) != len(frames):
        return frames
    out = [Frame(f.start, f.end, f.source, f.confidence) for f in frames]
    min_run = max(int(0.02 * pitch_d), 2)
    for i in range(len(out) - 1):
        a, b = out[i], out[i + 1]
        mid = (slots[i] + slots[i + 1]) / 2.0
        lo = int(max(mid - 0.3 * pitch_d, a.start + 0.35 * frame_d, 0))
        hi = int(min(mid + 0.3 * pitch_d, b.end - 0.35 * frame_d, h))
        if hi - lo < min_run:
            continue
        runs = [r for r in _runs(gap_rows[lo:hi], hi - lo) if r[1] - r[0] >= min_run]
        if not runs:
            continue
        g0, g1 = min(runs, key=lambda r: abs((lo + (r[0] + r[1]) / 2) - mid))
        edge_a, edge_b = lo + g0, lo + g1
        # edges may move in *either* direction: detected runs are often
        # short (thin/hazy areas score low), and the gap run is the truth
        if edge_a > a.start + 0.3 * frame_d:
            a.end = edge_a
        if edge_b < b.end - 0.3 * frame_d:
            b.start = edge_b
    for f in out:
        f.start = max(f.start, 0)
        f.end = min(f.end, h)
    return out


def _trim_gap_edges(start: int, end: int, gap_rows: np.ndarray) -> tuple[int, int]:
    """Pull frame bounds off unexposed film that crept in at the edges.

    Only rows already classified as unexposed film are removed, at most
    12% per side, so low-contrast image content (hazy sky, snow) stays.
    """
    if end - start < 16:
        return start, end
    limit = max(int(0.12 * (end - start)), 1)
    lo, hi = start, end
    for _ in range(limit):
        if lo < hi and gap_rows[lo]:
            lo += 1
        else:
            break
    for _ in range(limit):
        if hi > lo and gap_rows[hi - 1]:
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


def split_strip(
    small: np.ndarray, step: int, fmt: FilmFormat | None, gap_bright: bool = False
) -> SplitResult:
    """Detect frames on a downsampled strip; frame coords are full-res.

    ``gap_bright`` says which brightness end unexposed film occupies in
    the array being passed: False for density space (the CLI converts
    C-41 scans before splitting, so clear film reads dark) and for
    positive scans; True only for raw negative scans.
    """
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
    unexposed = _gap_rows(bright, texture, b_floor, b_range, tex_lo, gap_bright)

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

        # Pitch from the unexposed gaps themselves: gap centres are set by
        # the film advance, not by how bright or clipped a frame is, so a
        # dark or trimmed frame cannot distort the estimate the way frame
        # centres do. Edge gaps (leader/tail) are excluded.
        min_gap = max(int(0.03 * pitch_d), 2)
        gap_c = [
            (r[0] + r[1]) / 2.0
            for r in _runs(unexposed, h)
            if r[1] - r[0] >= min_gap and r[0] > 0.02 * h and r[1] < 0.98 * h
        ]
        diffs = [b - a for a, b in zip(gap_c, gap_c[1:])]
        near = [d for d in diffs if abs(d / pitch_d - 1) < 0.25]
        if near:
            pitch_d = float(np.median(near))
            res.px_per_mm = pitch_d * step / fmt.pitch
            res.notes.append(f"pitch measured {pitch_d * step:.0f}px from {len(near)} gap pair(s)")
        else:
            res.px_per_mm = px_per_mm
            res.notes.append(f"pitch from prior {pitch0:.0f}px")
        res.pitch_px = pitch_d * step
        frame_d = res.px_per_mm * fmt.frame_along / step
        centers = sorted((r[0] + r[1]) / 2 for r in frames)

        # Slot grid: phase with the most support among detected frame
        # centres. The pitch itself comes from the gaps above, so a
        # lopsided frame cannot bend the spacing; only the phase votes.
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
        frame_slots: list[float] = []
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
                frame_slots.append(slot)
        if final:
            final = _anchor_bounds_to_gaps(final, frame_slots, unexposed, pitch_d, frame_d, h)
            # trim after anchoring: gap rows re-enter bounds when the real
            # gap is wider than the format prior
            for f in final:
                f.start, f.end = _trim_gap_edges(f.start, f.end, unexposed)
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


def _is_dark_band(vec: np.ndarray) -> bool:
    """A line inside the unexposed film edge: dark and mostly uniform.

    On a developed negative the clear film edge inverts to near-black
    (median ~0.03) with almost nothing bright in it.
    """
    return float(np.median(vec)) < 0.12 and float((vec < 0.25).mean()) > 0.70


def _band_inset(lines: list[np.ndarray], cap: int, search: int) -> int:
    """How many lines to cut from this edge.

    The scan border is a white holder margin, a one- or two-line
    transition, then the dark film edge. Rather than walking until the
    first non-blank line (which stops on that mid-grey transition), find
    the dark band within ``search`` lines of the edge, then cut straight
    through it. If no band is found the picture runs to the edge and
    nothing is cut.
    """
    start = None
    for i in range(min(search, cap)):
        if _is_dark_band(lines[i]):
            start = i
            break
    if start is None:
        return 0
    n = start
    while n < cap and _is_dark_band(lines[n]):
        n += 1
    return n


def border_insets(
    img: np.ndarray, max_frac: float = 0.10, search_frac: float = 0.06
) -> tuple[int, int, int, int]:
    """Insets (top, bottom, left, right) that remove the scan border.

    ``img`` is a developed float RGB frame in [0, 1].
    """
    lum = img.mean(axis=2)
    h, w = lum.shape
    cy0, cy1 = int(h * 0.3), int(h * 0.7)
    cx0, cx1 = int(w * 0.3), int(w * 0.7)
    cap_y, cap_x = max(int(h * max_frac), 1), max(int(w * max_frac), 1)
    srch_y, srch_x = max(int(h * search_frac), 1), max(int(w * search_frac), 1)

    rows = [lum[i, cx0:cx1] for i in range(h)]
    cols_l = [lum[cy0:cy1, i] for i in range(w)]
    cols_r = [lum[cy0:cy1, w - 1 - i] for i in range(w)]
    return (
        _band_inset(rows, cap_y, srch_y),
        _band_inset(rows[::-1], cap_y, srch_y),
        _band_inset(cols_l, cap_x, srch_x),
        _band_inset(cols_r, cap_x, srch_x),
    )


def border_column_insets(
    renders: list[np.ndarray], max_frac: float = 0.10, search_frac: float = 0.06
) -> tuple[int, int]:
    """(left, right) insets from the median column profile across frames.

    The film gate sits at a fixed position, so every frame of a strip
    shows the same border columns; aggregating over frames keeps one
    frame's odd edge (a bright sliver, a dark subject) from deciding the
    crop on its own.
    """
    if not renders:
        return 0, 0
    med, dark = [], []
    for img in renders:
        lum = img.mean(axis=2)
        h, w = lum.shape
        band = lum[int(h * 0.3) : int(h * 0.7)]
        med.append(np.median(band, axis=0))
        dark.append((band < 0.25).mean(axis=0))
    med = np.median(np.stack(med), axis=0)
    dark = np.median(np.stack(dark), axis=0)
    w = len(med)
    cap = max(int(w * max_frac), 1)
    srch = max(int(w * search_frac), 1)

    def is_dark(i: int) -> bool:
        return bool(med[i] < 0.12 and dark[i] > 0.70)

    def inset(order: range) -> int:
        idx = list(order)
        start = next((n for n, i in enumerate(idx[:srch]) if is_dark(i)), None)
        if start is None:
            return 0
        n = start
        while n < cap and is_dark(idx[n]):
            n += 1
        return n

    return inset(range(w)), inset(range(w - 1, -1, -1))


def fit_aspect(box: tuple[int, int, int, int], ratio: float) -> tuple[int, int, int, int]:
    """Centre-crop (never extend) a (top, bottom, left, right) box to ratio.

    ``ratio`` is width/height (film gate across/along), so every frame of
    a roll comes out the same shape after border trimming.
    """
    top, bottom, left, right = box
    h, w = bottom - top, right - left
    if h <= 0 or w <= 0 or ratio <= 0:
        return box
    if w / h > ratio:
        target_w = int(round(h * ratio))
        dx = (w - target_w) // 2
        return top, bottom, left + dx, right - (w - target_w - dx)
    target_h = int(round(w / ratio))
    dy = (h - target_h) // 2
    return top + dy, bottom - (h - target_h - dy), left, right
