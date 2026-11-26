"""Film analysis maths tests (density domain, base/pedestal estimation)."""

import numpy as np

from filmlab.film import analysis


def test_density_zero_at_film_base():
    ped = np.array([3000.0, 3000.0, 3000.0])
    base = np.array([50000.0, 40000.0, 32000.0])
    raw = np.array([[base]], dtype=np.float32)
    assert np.allclose(analysis.density(raw, ped, base), 0.0)


def test_density_grows_for_darker_pixels_and_inverts():
    ped = np.array([3000.0, 3000.0, 3000.0])
    base = np.array([50000.0, 40000.0, 32000.0])
    raw = np.array([[[10000.0, 10000.0, 10000.0]]], dtype=np.float32)
    d = analysis.density(raw, ped, base)[0, 0]
    assert np.all(d > 0.5)  # dense (bright subject) -> high D


def test_density_subtracts_pedestal_from_both_terms():
    # base must sit on the pedestal too: gaps read `base`, not `base - ped`
    ped = np.array([3000.0, 3000.0, 3000.0])
    base = np.array([50000.0, 50000.0, 50000.0])
    raw = np.array([[[26000.0, 26000.0, 26000.0]]], dtype=np.float32)  # half of (base-ped)
    d = analysis.density(raw, ped, base)[0, 0]
    assert np.allclose(d, np.log10(47000.0 / 23000.0), atol=1e-4)


def test_estimate_base_red_led_for_negative():
    # clear C-41 base is orange: bright tail should follow the red channel
    img = np.full((50, 50, 3), 5000.0, np.float32)
    img[:10] = [52000.0, 41000.0, 33000.0]  # unsaturated orange base
    base = analysis.estimate_base(img, negative=True)
    assert base[0] > base[1] > base[2]
    assert abs(base[0] - 52000.0) < 100


def test_estimate_base_ignores_saturated_light_leaks():
    img = np.full((50, 50, 3), 5000.0, np.float32)
    img[:10] = [52000.0, 41000.0, 33000.0]  # true base
    img[25:30] = 65535.0  # light leak: clipped
    base = analysis.estimate_base(img, negative=True)
    assert abs(base[0] - 52000.0) < 100  # leak did not move the estimate


def test_detect_type_orange_base_negative():
    img = np.full((60, 40, 3), 8000.0, np.float32)
    img[:8] = [52000.0, 41000.0, 33000.0]  # orange clear base (C-41 gaps)
    assert analysis.detect_type(img) == "c41"


def test_detect_type_neutral_clear_gaps_are_negative():
    img = np.full((60, 40, 3), 12000.0, np.float32)
    rng = np.random.default_rng(1)
    img[15:25] += rng.random((10, 40, 3)).astype(np.float32) * 6000  # frame A
    img[35:48] += rng.random((13, 40, 3)).astype(np.float32) * 6000  # frame B
    img[25:33] = 50000.0  # bright uniform clear film BETWEEN frames (interior)
    assert analysis.detect_type(img) == "c41"


def test_detect_type_neutral_textured_content_is_positive():
    img = np.full((60, 40, 3), 3000.0, np.float32)
    rng = np.random.default_rng(2)
    # neutral bright scene content with luminance texture (realistic slide)
    shade = 0.5 + rng.random((20, 40, 1)).astype(np.float32) * 0.5
    img[20:40] = shade * np.array([52000.0, 51000.0, 50000.0], np.float32)
    img[:8] = 2500.0  # dark reversal gaps (E-6)
    img[52:] = 50000.0  # bright uniform fog tail at the END only
    assert analysis.detect_type(img) == "e6"


def test_gap_black_median_of_gap_rows():
    img = np.full((40, 100, 3), 9000.0, np.float32)
    img[5:15] = [1000.0, 1100.0, 1300.0]  # dark gap rows
    out = analysis.gap_black(img, [(5, 15)])
    assert np.allclose(out, [1000.0, 1100.0, 1300.0])
    assert analysis.gap_black(img, []) is None


def test_auto_wb_ignores_clipped_highlights():
    """Highlights clip at D=0 and lose colour; midtones must drive WB."""
    D = np.zeros((100, 100, 3), np.float32)
    D[:60] = 0.0  # clipped highlight region (no colour info)
    D[60:] = [0.20, 0.26, 0.34]  # midtones: blue-heavy -> needs warming
    wb = analysis.auto_wb(D)
    assert wb[0] > 1.1 and wb[2] < 0.9  # boosts red, cuts blue
    assert 0.95 < wb[1] < 1.05  # green stays ~1


def test_auto_wb_is_damped_not_full_neutralisation():
    D = np.full((80, 80, 3), [0.2, 0.2, 0.4], np.float32)
    wb = analysis.auto_wb(D)
    # a full correction would be ~1.33 / 0.67; damping keeps it milder
    assert 1.05 < wb[0] < 1.30 and 0.72 < wb[2] < 0.95
