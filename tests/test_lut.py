""".cube LUT engine tests."""

import numpy as np
import pytest

from filmlab.core.lut import CubeLUT, find_lut, list_luts


def write_cube(path, size, fn):
    lines = [f"LUT_3D_SIZE {size}", ""]
    grid = np.linspace(0.0, 1.0, size)
    for b in grid:  # .cube varies red fastest, blue slowest
        for g in grid:
            for r in grid:
                out = fn(r, g, b)
                lines.append(f"{out[0]:.6f} {out[1]:.6f} {out[2]:.6f}")
    path.write_text("\n".join(lines) + "\n")


def test_identity_lut(tmp_path):
    p = tmp_path / "identity.cube"
    write_cube(p, 17, lambda r, g, b: (r, g, b))
    lut = CubeLUT(p)
    nodes = np.array([[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [1.0, 1.0, 1.0]]], dtype=np.float32)
    assert np.allclose(lut.apply(nodes), nodes, atol=1e-5)


def test_channel_gain_lut(tmp_path):
    p = tmp_path / "gain.cube"
    write_cube(p, 17, lambda r, g, b: (min(r * 1.15, 1.0), g * 0.95, b * 0.9))
    lut = CubeLUT(p)
    mid = np.array([[[0.5, 0.5, 0.5]]], dtype=np.float32)  # exact grid node
    out = lut.apply(mid)
    assert np.allclose(out, [[[0.575, 0.475, 0.45]]], atol=1e-4)


def test_apply_clips_input_range(tmp_path):
    p = tmp_path / "identity.cube"
    write_cube(p, 17, lambda r, g, b: (r, g, b))
    lut = CubeLUT(p)
    out = lut.apply(np.full((1, 1, 3), 7.0, dtype=np.float32))
    assert np.allclose(out, 1.0)


def test_malformed_cube_raises(tmp_path):
    p = tmp_path / "bad.cube"
    p.write_text("LUT_3D_SIZE 4\n0 0 0\n0.5 0.5 0.5\n")  # too few entries
    with pytest.raises(ValueError, match="malformed"):
        CubeLUT(p)


def test_builtin_luts_resolve():
    names = {p.stem for p in list_luts()}
    assert {"warm_film", "cool_clear", "faded_print", "mono_classic"} <= names
    assert find_lut("warm_film") is not None and find_lut("warm_film").exists()


def test_absolute_path_lut(tmp_path):
    p = tmp_path / "x.cube"
    write_cube(p, 17, lambda r, g, b: (r, g, b))
    assert find_lut(str(p)) == p
