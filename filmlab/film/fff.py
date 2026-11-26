"""Decoder for Hasselblad/Imacon 3F (.fff) files and compatible TIFF strips.

.fff files are big-endian TIFF containers holding uncompressed,
single-strip 16-bit interleaved RGB (the Flextight trilinear CCD needs
no demosaicing). tifffile parses the container; pixel access is a
zero-copy ``np.memmap`` so full-resolution frames are only paged in
row-range by row-range.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile

_SCAN_SUFFIXES = {".fff", ".tif", ".tiff"}


_PREFERENCE = {".fff": 3, ".3fr": 2, ".tif": 1, ".tiff": 1}


def scan_files(directory: str | Path) -> list[Path]:
    """Input scan files in a roll directory, sorted, one per scan stem.

    An X5 export often leaves ``X.fff`` beside a converted ``X.tif`` of
    the same scan — both are the same big-endian TIFF payload, so the
    raw original wins and the duplicate is skipped.
    """
    d = Path(directory)
    by_stem: dict[str, Path] = {}
    for p in sorted(d.iterdir()):
        if p.suffix.lower() not in _SCAN_SUFFIXES or p.name.startswith("."):
            continue
        prev = by_stem.get(p.stem)
        if prev is None or _PREFERENCE.get(p.suffix.lower(), 0) > _PREFERENCE.get(
            prev.suffix.lower(), 0
        ):
            by_stem[p.stem] = p
    return [by_stem[stem] for stem in sorted(by_stem)]


class ScanFile:
    """Lazy reader for one 3F/TIFF scan."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._tf = tifffile.TiffFile(self.path)
        page = self._tf.pages[0]
        bps = page.bitspersample
        bps = (bps,) * page.samplesperpixel if isinstance(bps, int) else tuple(bps or ())
        if page.samplesperpixel != 3 or bps != (16,) * 3:
            raise ValueError(f"{self.path.name}: expected 16-bit RGB")
        if page.compression is not None and page.compression != 1:
            raise ValueError(f"{self.path.name}: compressed data not supported")
        self.height, self.width = page.imagelength, page.imagewidth

        offsets = page.tags.get("StripOffsets")
        counts = page.tags.get("StripByteCounts")
        self._offsets = list(offsets.value) if offsets else []
        self._counts = list(counts.value) if counts else []
        self._page = page
        self._mmap: np.memmap | None = None
        if len(self._offsets) == 1:
            self._mmap = np.memmap(
                self.path,
                dtype=">u2",
                mode="r",
                offset=self._offsets[0],
                shape=(self.height, self.width, 3),
            )

    def rows(self, r0: int, r1: int) -> np.ndarray:
        """Rows [r0, r1) as native-endian uint16 (copy)."""
        r0, r1 = max(0, r0), min(self.height, r1)
        if self._mmap is not None:
            return np.ascontiguousarray(self._mmap[r0:r1]).astype(np.uint16)
        return np.ascontiguousarray(self._page.asarray()[r0:r1])  # multi-strip fallback

    def downsampled(self, max_long: int = 1400) -> tuple[np.ndarray, int]:
        """Stride-sampled float32 copy and the stride used."""
        step = max(1, max(self.height, self.width) // max_long)
        small = self.rows(0, self.height)[::step, ::step]
        return small.astype(np.float32), step

    def thumbnail(self) -> np.ndarray | None:
        """Embedded 8-bit thumbnail page, if present (fast contact sheets)."""
        if len(self._tf.pages) > 1:
            try:
                return np.asarray(self._tf.pages[1].asarray())
            except Exception:
                return None
        return None

    def close(self) -> None:
        self._tf.close()

    def __enter__(self) -> "ScanFile":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
