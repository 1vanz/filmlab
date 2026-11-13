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
