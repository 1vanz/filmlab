"""Shared colour science: grade parameters, tone shaping, display encoding."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def srgb_encode(x: np.ndarray) -> np.ndarray:
    """Piecewise sRGB transfer function (not a plain 2.2 power)."""
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


@dataclass
class Grade:
    exposure: float = 1.0
    black_point: float = 0.0
    contrast: float = 1.0
    saturation: float = 1.0
    wb: tuple[float, float, float] = (1.0, 1.0, 1.0)
    lut: str = ""  # optional .cube applied after sRGB encoding
    _lut_obj: object = field(default=None, repr=False, compare=False)


def tone(x: np.ndarray, grade: Grade) -> np.ndarray:
    """Black point -> contrast around 0.5 -> saturation, display-linear."""
    x = np.clip(x, 0.0, None)
    if grade.black_point > 0:
        x = (x - grade.black_point) / (1.0 - grade.black_point)
    x = np.clip(x, 0.0, 1.0)
    x = np.clip((x - 0.5) * grade.contrast + 0.5, 0.0, 1.0)
    if abs(grade.saturation - 1.0) > 1e-6:
        lum = x.mean(axis=2, keepdims=True)
        x = lum + grade.saturation * (x - lum)
    return x


def to_u8(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def to_u16(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)
