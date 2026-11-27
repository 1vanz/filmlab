"""Frame splitting tests on synthetic strips.

The synthetic strip mimics the real-world hard case: four frames of
which one is a dark night exposure, uniform black gaps, uniform film
margins on both sides, and a saturated light-struck tail.
"""

import numpy as np

from filmlab.film import split as S
from filmlab.film.formats import FORMATS

PX_PER_MM = 4.0


def synth_strip(n_frames=4, dark_frame=2):
    """Synthetic 645 strip: black gaps, one dark frame, fog tail."""
    fmt = FORMATS["645"]
    w = int(fmt.film_width * PX_PER_MM)
    pitch = int(fmt.pitch * PX_PER_MM)  # 188
    frame = int(fmt.frame_along * PX_PER_MM)  # 166
    leader = pitch // 2
    total = leader + n_frames * pitch + pitch
    rng = np.random.default_rng(7)
    strip = 3000.0 + rng.random((total, w, 3)).astype(np.float32) * 100
    centers = []
    for i in range(n_frames):
        r0 = leader + i * pitch + (pitch - frame) // 2
        r1 = r0 + frame
        level = 9000.0 if i == dark_frame else 22000.0
        strip[r0:r1] = level + rng.random((r1 - r0, w, 3)).astype(np.float32) * 8000
        centers.append((r0 + r1) / 2)
    # uniform film margins inside frames (content only in the gate)
    c0, c1 = int(w * 0.08), int(w * 0.92)
    strip[:, :c0] = 3000.0
    strip[:, c1:] = 3000.0
    # saturated, texture-free fog tail (clear of the last frame)
    fog_start = leader + n_frames * pitch + 40
    strip[fog_start:] = 65535.0 + rng.random((total - fog_start, w, 3)) * 5
    return strip, centers, c0, c1, fog_start


def test_four_frames_incl_dark_and_fog_rejected():
    strip, centers, _, _, fog_start = synth_strip()
    res = S.split_strip(strip, step=1, fmt=FORMATS["645"])
    assert len(res.frames) == 4
    got = [(f.start + f.end) / 2 for f in res.frames]
    assert np.allclose(got, centers, atol=12)
    assert res.frames[-1].end <= fog_start  # fog tail never in a frame


def test_fog_is_reported():
    strip, *_ = synth_strip()
    res = S.split_strip(strip, step=1, fmt=FORMATS["645"])
    assert any("fog" in n for n in res.notes)


def test_measured_pitch_reported():
    strip, *_ = synth_strip()
    res = S.split_strip(strip, step=1, fmt=FORMATS["645"])
    assert res.pitch_px is not None
    assert abs(res.pitch_px - 188) <= 4  # 47mm prior * 4px/mm


def test_column_bounds_trim_to_gate():
    strip, _, c0, c1, _ = synth_strip()
    frame_rows = strip[94 + 11 : 94 + 11 + 166]  # first frame crop
    lo, hi = S.column_bounds(frame_rows)
    assert abs(lo - c0) <= 6
    assert abs(hi - c1) <= 6


def test_strip_column_bounds_consistent():
    strip, *_ = synth_strip()
    res = S.split_strip(strip, step=1, fmt=FORMATS["645"])
    rows = [[f.start, f.end] for f in res.frames]
    lo, hi = S.strip_column_bounds(strip, rows)
    assert (hi - lo) > 0.8 * strip.shape[1]


def test_uniform_image_becomes_single_frame():
    img = np.full((500, 200, 3), 20000.0, np.float32)
    res = S.split_strip(img, step=1, fmt=None)
    assert len(res.frames) == 1
    assert res.frames[0].start == 0 and res.frames[0].end == 500


def test_step_scaling_returns_fullres_coords():
    strip, centers, *_ = synth_strip()
    # downsample BOTH axes by 2, matching ScanFile.downsampled's contract
    res = S.split_strip(strip[::2, ::2], step=2, fmt=FORMATS["645"])
    got = [(f.start + f.end) / 2 for f in res.frames]
    assert len(got) == 4
    assert np.allclose(got, centers, atol=24)


def synth_density_strip(n_frames=4, thin=2):
    """Density-space strip (c41 path): frames bright, clear film near 0,
    plus a dense fogged leader like a real light-struck roll."""
    fmt = FORMATS["645"]
    w = 240
    pitch = int(fmt.pitch * 4)  # 188
    frame = int(fmt.frame_along * 4)  # 166
    leader = pitch
    total = leader + n_frames * pitch + pitch
    rng = np.random.default_rng(11)
    D = rng.random((total, w, 3)).astype(np.float32) * 0.02  # clear film noise
    centers = []
    for i in range(n_frames):
        r0 = leader + i * pitch + (pitch - frame) // 2
        level = 0.25 if i == thin else 0.55
        # real frames have horizontal structure (a flat noise field would
        # be indistinguishable from blank film by design)
        ramp = np.linspace(0.55, 1.0, w, dtype=np.float32)[None, :, None]
        D[r0 : r0 + frame] += level * (ramp + rng.random((frame, w, 3)).astype(np.float32) * 0.3)
        centers.append((r0 + r0 + frame) / 2)
    # Light-struck leader: far denser than any picture content (real fog
    # sits at the top of the density scale) and smooth per row, not noisy.
    fog_n = leader - 30
    ramp = np.linspace(2.8, 3.2, fog_n, dtype=np.float32)[:, None, None]
    D[:fog_n] += ramp + rng.random((fog_n, 1, 3)).astype(np.float32) * 0.01
    return D, centers


def test_density_space_strip_splits_all_frames():
    """Regression: density input (0..1.5 range) must normalise correctly.

    The old max(range, 1.0) divisor guard un-normalised density input, so
    thin frames (D~0.25) scored below threshold while the fogged leader
    passed — exactly the real-roll failure mode.
    """
    strip, centers = synth_density_strip()
    res = S.split_strip(strip, step=1, fmt=FORMATS["645"])
    assert len(res.frames) == 4, [f.source for f in res.frames]
    got = [(f.start + f.end) / 2 for f in res.frames]
    assert np.allclose(got, centers, atol=12)


def test_density_space_fog_leader_is_not_the_only_frame():
    strip, _ = synth_density_strip()
    res = S.split_strip(strip, step=1, fmt=FORMATS["645"])
    # thin frames must be detected by their own merit, not lost to the fog
    assert any(f.start > 150 for f in res.frames)


def synth_density_strip_gaps():
    """Density-polarity strip with known gap positions and an uneven frame.

    Frame 2 carries its content only in the upper half, so a run-based
    frame centre sits well above the true slot centre — the case where
    anchoring to detected centres used to place edges inside the gap.
    """
    fmt = FORMATS["645"]
    w = int(fmt.film_width * PX_PER_MM)
    pitch, frame = 188, 166
    leader = 94
    gaps = []
    total = leader + 4 * pitch + 30
    rng = np.random.default_rng(11)
    D = np.zeros((total, w, 3), np.float32)  # 0 == unexposed film
    for i in range(4):
        r0 = leader + i * pitch
        r1 = r0 + frame
        D[r0:r1] = rng.random((r1 - r0, w, 3)).astype(np.float32) * 0.8 + 0.4
        gaps.append((r0, r1))
    # frame 2: a thin, grainy bottom half — scores below the run
    # threshold (so its detected run ends early) yet still textured, so it
    # is *not* unexposed film and must survive the gap trim
    r0, r1 = gaps[1]
    mid = r0 + (r1 - r0) // 2
    D[mid:r1] = 0.02 + rng.random((r1 - mid, w, 3)).astype(np.float32) * 0.12
    c0, c1 = int(w * 0.08), int(w * 0.92)
    D[:, :c0] = 0.0
    D[:, c1:] = 0.0
    return D, gaps


def test_frame_edges_snap_to_measured_gaps():
    """Regression: edges must sit on the gap runs, not drift into them.

    A black band along the frame edge is the visible symptom of the old
    gap_half/argmin anchoring, which was written for the wrong polarity.
    """
    D, gaps = synth_density_strip_gaps()
    res = S.split_strip(D, step=1, fmt=FORMATS["645"])
    assert len(res.frames) == 4
    for f, (r0, r1) in zip(res.frames, gaps):
        assert abs(f.start - r0) <= 4, (f.start, r0)
        assert abs(f.end - r1) <= 4, (f.end, r1)


def test_pitch_comes_from_gap_spacing():
    """Gap centres are set by film advance, so pitch must be measured there."""
    D, gaps = synth_density_strip_gaps()
    res = S.split_strip(D, step=1, fmt=FORMATS["645"])
    assert res.pitch_px is not None
    assert abs(res.pitch_px - 188) <= 6


def test_border_insets_removes_white_margin_and_black_edge():
    """Scanner white margin + film black edge must both go."""
    img = np.full((200, 280, 3), 0.99, np.float32)  # white holder margin
    img[6:194, 12:268] = 0.0  # black film edge
    img[14:186, 20:260] = 0.45  # picture
    img[14:40, 20:260] = 0.72  # brighter sky band
    top, bottom, left, right = S.border_insets(img)
    assert abs(top - 14) <= 2 and abs(bottom - 14) <= 2
    assert abs(left - 20) <= 2 and abs(right - 20) <= 2


def test_border_insets_leaves_a_full_bleed_picture_alone():
    rng = np.random.default_rng(5)
    img = rng.random((120, 160, 3)).astype(np.float32) * 0.6 + 0.2
    assert S.border_insets(img) == (0, 0, 0, 0)


def test_border_insets_is_capped():
    img = np.zeros((100, 100, 3), np.float32)  # entirely film edge
    top, bottom, left, right = S.border_insets(img, max_frac=0.10)
    assert top == bottom == left == right == 10


def test_border_insets_leaves_a_white_frame_alone():
    """A white image is a white picture, not a holder margin."""
    img = np.full((100, 100, 3), 1.0, np.float32)
    assert S.border_insets(img) == (0, 0, 0, 0)


def test_fit_aspect_crops_wider_side_and_centres():
    top, bottom, left, right = S.fit_aspect((0, 100, 0, 140), 56 / 41.5)
    assert abs(right - left - round(100 * 56 / 41.5)) <= 1
    assert (left, 140 - right) == (2, 3)


def test_fit_aspect_crops_height_when_too_tall():
    top, bottom, left, right = S.fit_aspect((0, 200, 0, 100), 56 / 41.5)
    assert abs(bottom - top - round(100 * 41.5 / 56)) <= 1
    assert top > 0 and bottom < 200


def test_fit_aspect_keeps_matching_box():
    assert S.fit_aspect((0, 135, 0, 182), 182 / 135) == (0, 135, 0, 182)
