"""Output writers: 16-bit TIFF, JPEG, contact sheet, sRGB ICC lookup."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image, ImageDraw, ImageFont

_SRGB_CANDIDATES = [
    "/System/Library/ColorSync/Profiles/sRGB Profile.icc",  # macOS
    "/usr/share/color/icc/sRGB.icc",
    "/usr/share/color/icc/colord/sRGB.icc",
    "/usr/share/color/icc/ghostscript/srgb.icc",
    "C:/Windows/System32/spool/drivers/color/sRGB Color Space Profile.icm",
]
_icc_cache: bytes | None = None
_icc_done = False


def srgb_icc() -> bytes | None:
    """sRGB profile bytes from the OS, or None (sRGB assumed by most apps)."""
    global _icc_cache, _icc_done
    if not _icc_done:
        env = os.environ.get("FILMDEV_sRGB_ICC")
        for cand in ([env] if env else []) + _SRGB_CANDIDATES:
            try:
                with open(cand, "rb") as fh:
                    _icc_cache = fh.read()
                break
            except OSError:
                continue
        _icc_done = True
    return _icc_cache


def save_tiff(path: Path, rgb_u16: np.ndarray, dpi: float, icc: bytes | None) -> None:
    kwargs: dict = {}
    if icc:
        kwargs["iccprofile"] = icc
    if dpi and dpi > 0:
        kwargs["resolution"] = (dpi, dpi)
        kwargs["resolutionunit"] = "INCH"
    tifffile.imwrite(
        str(path),
        rgb_u16,
        photometric="rgb",
        compression="zlib",
        **kwargs,
    )


def save_jpeg(path: Path, rgb_u8: np.ndarray, quality: int, icc: bytes | None) -> None:
    img = Image.fromarray(rgb_u8, "RGB")
    kw = {"quality": quality}
    if icc:
        kw["icc_profile"] = icc
    img.save(path, **kw)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in ("Menlo", "Consolas", "DejaVuSansMono"):
        try:
            return ImageFont.truetype(f"{name}.ttf", size)
        except OSError:
            continue
    return ImageFont.load_default()


def contact_sheet(
    thumbs: list[tuple[str, Image.Image]], cols: int = 4, thumb_w: int = 560, pad: int = 14
) -> Image.Image:
    """Labelled grid of frame thumbnails."""
    if not thumbs:
        raise ValueError("no thumbnails")
    font = _load_font(22)
    label_h = 34
    cell_h = max(int(t.height * thumb_w / t.width) for _, t in thumbs) + label_h
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new(
        "RGB", (cols * (thumb_w + pad) + pad, rows * (cell_h + pad) + pad), (24, 24, 26)
    )
    dr = ImageDraw.Draw(sheet)
    for i, (label, img) in enumerate(thumbs):
        r, c = divmod(i, cols)
        x = pad + c * (thumb_w + pad)
        y = pad + r * (cell_h + pad)
        t = img.resize((thumb_w, max(1, int(img.height * thumb_w / img.width))), Image.LANCZOS)
        sheet.paste(t, (x, y))
        dr.text((x + 2, y + t.height + 4), label, fill=(220, 220, 220), font=font)
    return sheet
