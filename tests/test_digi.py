"""Digital-image grading tests (no files needed except tmp images)."""

import numpy as np
from PIL import Image

from filmlab.digi.lutapp import apply_grade, process_file, read_image


def test_apply_grade_identity():
    img = np.random.default_rng(3).random((8, 8, 3)).astype(np.float32)
    assert np.allclose(apply_grade(img), img, atol=1e-6)


def test_apply_grade_contrast_stretches_midtones():
    img = np.full((1, 1, 3), 0.4, dtype=np.float32)
    out = apply_grade(img, contrast=1.25)
    assert out[0, 0, 0] < 0.4  # below pivot darkens


def test_process_file_without_lut(tmp_path):
    src = tmp_path / "img.png"
    Image.fromarray(np.zeros((16, 16, 3), np.uint8), "RGB").save(src)
    out_dir = tmp_path / "graded"
    dest = process_file(src, out_dir, black_point=0.0, contrast=1.1)
    assert dest.name == "img_graded.jpg"
    assert dest.exists()
    back = read_image(dest)
    assert back.shape == (16, 16, 3)


def test_process_file_unknown_lut_raises(tmp_path):
    src = tmp_path / "img.png"
    Image.fromarray(np.zeros((4, 4, 3), np.uint8), "RGB").save(src)
    try:
        process_file(src, tmp_path, lut_name="no_such_lut")
        raised = False
    except FileNotFoundError:
        raised = True
    assert raised
