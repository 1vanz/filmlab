"""Colour encoding and tone shaping tests."""

import numpy as np
import pytest

from filmlab.core.color import Grade, srgb_encode, to_u8, to_u16, tone


def test_srgb_known_values():
    x = np.array([0.0, 0.0031308, 0.5, 1.0])
    out = srgb_encode(x)
    assert out[0] == 0.0
    assert np.isclose(out[1], 0.04045, atol=1e-4)
    assert np.isclose(out[2], 0.735357, atol=1e-4)
    assert out[3] == pytest.approx(1.0, abs=1e-9)


def test_srgb_monotonic():
    x = np.linspace(0, 1, 1001)
    out = srgb_encode(x)
    assert np.all(np.diff(out) >= 0)


def test_tone_black_point():
    g = Grade(black_point=0.2)
    img = np.linspace(0, 1, 11)[None, :, None].repeat(3, axis=2)
    out = tone(img, g)
    assert np.isclose(out[0, 0, 0], 0.0)  # 0.0 -> clipped to 0
    assert np.isclose(out[0, 2, 0], 0.0)  # 0.2 -> maps to 0
    assert np.isclose(out[0, -1, 0], 1.0)  # 1.0 -> 1.0


def test_tone_defaults_are_identity():
    img = np.random.default_rng(1).random((4, 4, 3)).astype(np.float32)
    assert np.allclose(tone(img, Grade()), img, atol=1e-6)


def test_tone_saturation_zero_greys():
    g = Grade(saturation=0.0)
    img = np.array([[[0.2, 0.6, 0.9]]], dtype=np.float32)
    out = tone(img, g)
    assert np.allclose(out[0, 0], out[0, 0].mean(), atol=1e-6)


def test_quantisers_clip_and_range():
    x = np.array([[[-0.5, 0.5, 1.5]]], dtype=np.float32)
    assert to_u8(x).tolist() == [[[0, 128, 255]]]
    u16 = to_u16(x)
    assert u16.min() == 0 and u16.max() == 65535
