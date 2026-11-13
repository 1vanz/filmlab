"""3D LUT (.cube) loading, interpolation, and preset lookup.

Search order for a bare name: ./luts, ~/.filmlab/luts, then the small
set of built-in looks shipped with the package. Absolute paths win
outright. Drop free CLUT packs (e.g. the RawTherapee film simulations)
into ~/.filmlab/luts and they become presets.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

BUILTIN_DIR = Path(__file__).resolve().parent.parent / "luts"


class CubeLUT:
    """Minimal .cube 3D LUT reader with trilinear interpolation."""

    def __init__(self, path: str | Path):
        size = 0
        values: list[list[float]] = []
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("LUT_3D_SIZE"):
                    size = int(line.split()[1])
                    continue
                if line[0].isalpha():
                    continue  # TITLE / DOMAIN_* / LUT_1D_SIZE etc.
                parts = line.split()
                if len(parts) == 3:
                    values.append([float(v) for v in parts])
        if size < 2 or len(values) != size**3:
            raise ValueError(f"{path}: malformed 3D LUT ({len(values)} entries, size {size})")
        # .cube lines vary red fastest -> reshape as (b, g, r), reorder to [r, g, b]
        arr = np.asarray(values, dtype=np.float32).reshape(size, size, size, 3)
        self.table = np.ascontiguousarray(arr.transpose(2, 1, 0, 3))
        self.size = size

    def apply(self, img: np.ndarray) -> np.ndarray:
        """Apply to float RGB in [0, 1] (display-referred, after sRGB)."""
        n = self.size
        c = np.clip(img, 0.0, 1.0) * (n - 1)
        i0 = np.floor(c).astype(np.int32)
        i1 = np.minimum(i0 + 1, n - 1)
        fr, fg, fb = (c - i0)[..., 0], (c - i0)[..., 1], (c - i0)[..., 2]
        t = self.table
        out = np.zeros(img.shape, dtype=np.float32)
        for dr in (0, 1):
            for dg in (0, 1):
                for db in (0, 1):
                    w = (fr if dr else 1 - fr) * (fg if dg else 1 - fg) * (fb if db else 1 - fb)
                    out += (
                        w[..., None]
                        * t[
                            i1[..., 0] if dr else i0[..., 0],
                            i1[..., 1] if dg else i0[..., 1],
                            i1[..., 2] if db else i0[..., 2],
                        ]
                    )
        return out


def search_dirs() -> list[Path]:
    dirs = [Path.cwd() / "luts", Path.home() / ".filmlab" / "luts", BUILTIN_DIR]
    return [d for d in dirs if d.is_dir()]


def find_lut(name: str) -> Path | None:
    """Resolve a LUT name or path to an existing .cube file."""
    p = Path(name).expanduser()
    if p.is_absolute() or p.exists():
        return p if p.exists() else None
    if not name.endswith(".cube"):
        name += ".cube"
    for d in search_dirs():
        cand = d / name
        if cand.exists():
            return cand
    return None


def list_luts() -> list[Path]:
    seen: dict[str, Path] = {}
    for d in search_dirs():
        for f in sorted(d.glob("*.cube")):
            seen.setdefault(f.stem, f)  # earlier dirs shadow later ones
    return sorted(seen.values())


def load_lut(grade) -> CubeLUT | None:
    """Grade.lut lazy resolver (core.color.Grade)."""
    if not grade.lut:
        return None
    if grade._lut_obj is None:
        p = find_lut(grade.lut)
        if p is None:
            raise FileNotFoundError(
                f"LUT not found: {grade.lut!r} (searched: {[str(d) for d in search_dirs()]})"
            )
        grade._lut_obj = CubeLUT(p)
    return grade._lut_obj
