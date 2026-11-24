"""Apply LUT looks to ordinary digital images (JPG / TIFF / PNG / RAW).

Digital photos are already display-referred sRGB, so the pipeline is:
read -> optional strength-blended .cube look -> write. RAW files
(Nikon NEF, Sony ARW, Canon CR2/CR3, Fuji RAF, ...) decode via
rawpy/LibRaw with camera white balance into the same float RGB;
requires the optional dependency:  pip install "filmlab[raw]"
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from ..core import imgio
from ..core.color import Grade, to_u8, to_u16, tone
from ..core.lut import CubeLUT, find_lut

READ_EXTS = {".jpg", ".jpeg", ".tif", ".tiff", ".png"}
RAW_EXTS = {".nef", ".arw", ".cr2", ".cr3", ".dng", ".raf", ".rw2", ".orf"}


def read_image(path: Path) -> np.ndarray:
    """Read an image as float32 RGB in [0, 1] (RAW files via rawpy)."""
    if path.suffix.lower() in RAW_EXTS:
        try:
            import rawpy
        except ImportError as exc:
            raise SystemExit(
                "RAW support needs the optional dependency: "
                "pip install 'filmlab[raw]' (or pip install rawpy)"
            ) from exc
        with rawpy.imread(str(path)) as raw:
            rgb = raw.postprocess(use_camera_wb=True, no_auto_bright=True, output_bps=16)
        return rgb.astype(np.float32) / 65535.0
    img = Image.open(path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return np.asarray(img, dtype=np.float32) / 255.0


def apply_grade(
    img: np.ndarray, black_point: float = 0.0, contrast: float = 1.0, saturation: float = 1.0
) -> np.ndarray:
    """Light display-domain grading (lab scans often ship flat)."""
    return tone(img, Grade(black_point=black_point, contrast=contrast, saturation=saturation))


def apply_look(img: np.ndarray, lut: CubeLUT, strength: float = 1.0) -> np.ndarray:
    out = lut.apply(img)
    if strength < 1.0:
        out = img * (1.0 - strength) + out * strength
    return out


def process_file(
    src: Path,
    out_dir: Path,
    lut_name: str = "",
    strength: float = 1.0,
    fmt: str = "jpeg",
    quality: int = 92,
    black_point: float = 0.0,
    contrast: float = 1.0,
    saturation: float = 1.0,
) -> Path:
    lut_path = find_lut(lut_name) if lut_name else None
    if lut_name and lut_path is None:
        raise FileNotFoundError(f"LUT not found: {lut_name}")
    img = read_image(src)
    out = apply_grade(img, black_point, contrast, saturation)
    if lut_path is not None:
        out = apply_look(out, CubeLUT(lut_path), strength)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{lut_path.stem}" if lut_path is not None else "_graded"
    dest = out_dir / f"{src.stem}{suffix}.{'tif' if fmt == 'tiff' else 'jpg'}"
    icc = imgio.srgb_icc()
    if fmt == "tiff":
        imgio.save_tiff(dest, to_u16(out), 0.0, icc)
    else:
        imgio.save_jpeg(dest, to_u8(out), quality, icc)
    return dest


def collect_images(targets: list[str]) -> list[Path]:
    files: list[Path] = []
    for t in targets:
        p = Path(t)
        if p.is_dir():
            files += sorted(
                f
                for f in p.iterdir()
                if f.suffix.lower() in (READ_EXTS | RAW_EXTS) and not f.name.startswith(".")
            )
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(t)
    return files
