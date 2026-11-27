"""film subcommands: split / analyze / preview / develop / convert.

Composable stages sharing roll.toml state:

  split    geometry only: decode + auto frame detection (+ column trim)
  analyze  split + colour profile estimation (base / black / white balance)
  preview  fast low-res render of the current roll.toml
  develop  full-resolution export (mask removal + grade, per film type)
  convert  grading-free export: raw scan crops or linear developed TIFFs

`develop`/`convert` estimate a missing colour profile lazily, so
`split` alone is enough for e.g. slide film that only needs cutting.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from ..core import imgio as export
from ..core.color import Grade, to_u8, to_u16
from ..core.lut import load_lut
from . import analysis, convert, develop, rollfile
from . import split as splitmod
from .fff import ScanFile, scan_files
from .formats import FORMATS, get_format
from .rollfile import Film, Roll, Strip, StripProfile

STRIP_ASPECT = 1.6


# ---------------------------------------------------------------- render


def _render(rgb: np.ndarray, film_type: str, profile: StripProfile, grade: Grade) -> np.ndarray:
    """Develop one frame to display-referred [0,1] RGB.

    White balance is the strip's measured gains (from ``analyze``)
    composed with the operator tweak in ``[grade] wb`` (1,1,1 by
    default): the profile neutralises the film's channel imbalance, the
    grade value multiplies on top of it.
    """
    wb = np.asarray(profile.wb, np.float32) * np.asarray(grade.wb, np.float32)
    effective = replace(grade, wb=tuple(float(v) for v in wb))
    if film_type == "c41":
        x = develop.develop_negative(
            rgb,
            np.asarray(profile.pedestal, np.float32),
            np.asarray(profile.base, np.float32),
            effective,
        )
    else:
        x = develop.develop_positive(rgb, np.asarray(profile.black, np.float32), effective)
    lut = load_lut(effective)
    if lut is not None:
        x = lut.apply(x)
    return x


def _neutral_thumb(crop: np.ndarray, invert: bool = False) -> Image.Image:
    """Film-type-agnostic thumbnail (robust percentile stretch)."""
    lum = crop.mean(axis=2, keepdims=True)
    lo, hi = np.percentile(lum, 0.5), np.percentile(lum, 99.5)
    x = np.clip((lum - lo) / max(hi - lo, 1.0), 0, 1)
    if invert:
        x = 1.0 - x
    x = np.repeat(x ** (1 / 2.2), 3, axis=2)
    return Image.fromarray(to_u8(x), "RGB")


# --------------------------------------------------------------- geometry


def _geometry(sf: ScanFile, small: np.ndarray, step: int, fmt):
    """Frame rows + sources + black gaps (ds coords) + dpi for one scan file."""
    h, w = sf.height, sf.width
    if max(h, w) / min(h, w) >= STRIP_ASPECT:
        if fmt is None:
            sys.exit(
                f"{sf.path.name}: strip scan needs --format ({', '.join(FORMATS)} or custom:...)"
            )
        sr = splitmod.split_strip(small, step, fmt)
        rows = [[f.start // step, f.end // step] for f in sr.frames]
        sources = [f.source for f in sr.frames]
        return rows, sources, sr.gaps, (sr.px_per_mm or 0.0) * 25.4, sr.notes
    rows = [[0, small.shape[0]]]
    sources = ["detected"]
    gaps: list[tuple[int, int]] = []
    dpi = w / fmt.film_width * 25.4 if fmt is not None else 0.0
    return rows, sources, gaps, dpi, []


def _gaps_from_frames(
    frames: list[list[int]], height: int, step: int, include_edges: bool = False
) -> list[tuple[int, int]]:
    """Unexposed row ranges (ds coords): between frames, plus the strip's
    lead/tail regions when the film shows its clear film there (negatives)."""
    h = height // step
    gap_min = max(h // 100, 6)
    ds = [[fr[0] // step, fr[1] // step] for fr in frames]
    out = []
    prev = 0
    for a, b in ds:
        if a - prev >= gap_min:
            out.append((prev, a))
        prev = b
    if include_edges and h - prev >= gap_min:
        out.append((prev, h))
    return out


def _base_from_gaps(
    small: np.ndarray, gaps: list[tuple[int, int]], ped: np.ndarray
) -> np.ndarray | None:
    """Film base from visible clear-film regions.

    Each gap range votes with its median colour; ranges too dark to be
    clear film (tape, ~pedestal) are dropped. Light-leak bands read
    *bright but neutral*, so for colour negatives the orange-mask
    signature (R/B > 1.35) filters them out; B&W negatives have many
    consistent gaps and the median absorbs any odd one.
    """
    _, w, _ = small.shape
    c0, c1 = int(w * 0.10), int(w * 0.90)
    thr = 3.0 * float(np.mean(ped))
    cands = []
    for a, b in gaps or []:
        if b - a < 8:
            continue
        med = np.median(small[a:b, c0:c1].reshape(-1, 3), axis=0)
        if float(np.mean(med)) > thr:
            cands.append(med)
    if not cands:
        return None
    if len(cands) > 1:
        orange = [c for c in cands if c[0] / max(c[2], 1.0) > 1.35]
        if orange:
            cands = orange
    return np.median(np.stack(cands), axis=0)


# ----------------------------------------------------------------- colour


def _profile_from(
    small: np.ndarray,
    film_type: str,
    frames: list[list[int]],
    height: int,
    step: int,
    gaps: list[tuple[int, int]] | None = None,
) -> StripProfile:
    prof = StripProfile()
    if gaps is None:
        gaps = _gaps_from_frames(frames, height, step, include_edges=(film_type == "c41"))
    if film_type == "c41":
        # The film base is most reliable where it is *visible*: clear
        # inter-frame gaps and strip ends (bright, well above the scanner
        # black — dark gaps are tape and must not be used). The orange
        # filter rejects light-leak bands, which read bright but neutral.
        # Brightest-unsaturated estimation is the last-resort fallback.
        ped = analysis.estimate_pedestal(small)
        base = _base_from_gaps(small, gaps, ped)
        if base is None:
            base = analysis.estimate_base_orange(small)
        wb = analysis.auto_wb(analysis.density(small, ped, base))
        prof.pedestal = [round(float(v), 1) for v in ped]
        prof.base = [round(float(v), 1) for v in base]
        prof.black = [round(float(v), 1) for v in ped]
        prof.wb = [round(float(v), 4) for v in wb]
    else:  # e6
        black = analysis.gap_black(small, gaps)
        if black is None:
            black = analysis.estimate_pedestal(small)
        prof.black = [round(float(v), 1) for v in black]
    return prof


def _needs_profile(film_type: str, profile: StripProfile) -> bool:
    if film_type == "c41":
        return not any(profile.base)
    return not any(profile.black)


def _detect_type(small: np.ndarray) -> str:
    return analysis.detect_type(small)


# ---------------------------------------------------------------- commands


def _parse_ratio(text: str) -> float:
    """ "4:3", "1.333" or "" -> width/height (0 = use the gate ratio)."""
    text = (text or "").strip()
    if not text:
        return 0.0
    if ":" in text:
        a, _, b = text.partition(":")
        return float(a) / float(b)
    return float(text)


def _split_roll(args: argparse.Namespace) -> tuple[Roll, list[tuple[str, Image.Image]], str]:
    """Shared split stage for `split` and `analyze`."""
    roll_dir = Path(args.dir)
    files = scan_files(roll_dir)
    if not files:
        sys.exit(f"no .fff/.tif scans found in {roll_dir}")
    fmt = get_format(args.format)
    roll = Roll(film=Film(format=args.format or "", stock=args.stock, camera=args.camera))
    roll.film.ratio = _parse_ratio(getattr(args, "ratio", ""))
    # Re-analysing a roll must not throw away the grade the operator tuned:
    # only geometry and colour profiles are re-derived here.
    cfg = Path(args.out) if getattr(args, "out", "") else roll_dir / "roll.toml"
    if cfg.exists():
        try:
            prev = rollfile.load(cfg)
        except Exception:
            prev = None
        if prev is not None:
            roll.grade = prev.grade
            roll.export = prev.export
            roll.film.stock = roll.film.stock or prev.film.stock
            roll.film.camera = roll.film.camera or prev.film.camera
            roll.film.format = roll.film.format or prev.film.format
            roll.film.ratio = roll.film.ratio or prev.film.ratio
    film_type = args.type
    thumbs: list[tuple[str, Image.Image]] = []
    print(f"roll: {roll_dir.name}  ({len(files)} scan file(s))")
    for f in files:
        print(f"  {f.name}")
        with ScanFile(f) as sf:
            small, step = sf.downsampled()
            if film_type == "auto":
                film_type = _detect_type(small)
            if film_type == "c41":
                # Negatives split in density space: frames turn bright, the
                # clear base (gaps, blank ends) and light leaks turn dark,
                # so the positive-polarity splitter applies unchanged. The
                # base must carry the orange mask here, otherwise a neutral
                # leak band sets the scale and gaps no longer read as empty.
                ped = analysis.estimate_pedestal(small)
                base = analysis.estimate_base_orange(small)
                split_input = analysis.density(small, ped, base)
                # Opaque strip ends (tape) read near-black and would turn
                # dense -> bright in density space; flatten texture-free
                # near-pedestal rows to the base so they become gaps.
                _, wds, _ = small.shape
                core = small[:, int(wds * 0.08) : int(wds * 0.92)].mean(axis=2)
                spread = core.std(axis=1)
                tape = (core.mean(axis=1) < 1.5 * float(ped.max())) & (
                    spread < 0.05 * max(float(np.percentile(spread, 90)), 1.0)
                )
                if tape.any():
                    # density 0 == film base == gap, so the splitter
                    # treats these rows as background
                    split_input[tape] = 0.0
            else:
                split_input = small
            rows, sources, gaps, dpi, notes = _geometry(sf, split_input, step, fmt)
            for note in notes:
                print(f"    {note}")
            c0, c1 = splitmod.strip_column_bounds(small, rows)
            frames = [[a * step, b * step, c0 * step, c1 * step] for a, b in rows]
            strip = Strip(file=f.name, frames=frames, frame_sources=sources)
            strip.profile.dpi = round(dpi, 1)
            roll.strips.append(strip)
            for i, (a, b) in enumerate(rows):
                crop = small[a : min(b, small.shape[0]), c0:c1]
                thumbs.append(
                    (
                        f"{f.name}  f{i + 1} [{sources[i]}]",
                        _neutral_thumb(crop, invert=(film_type == "c41")),
                    )
                )
    roll.film.type = film_type
    return roll, thumbs, film_type


def cmd_split(args: argparse.Namespace) -> None:
    roll, thumbs, film_type = _split_roll(args)
    print(f"  film type: {film_type}")
    out_toml = Path(args.out) if args.out else Path(args.dir) / "roll.toml"
    rollfile.save(roll, out_toml)
    export.contact_sheet(thumbs).save(Path(args.dir) / "contact_sheet.jpg", quality=90)
    print(f"wrote {out_toml} (+ contact_sheet.jpg)")
    print(
        "next: `filmlab film develop` (colour profile estimated on demand), "
        "or `filmlab film analyze` for split + profile in one step"
    )


def _trim_frame_borders(
    strip: Strip, small: np.ndarray, step: int, film_type: str, ratio: float, grade: Grade
) -> int:
    """Crop the scan border off every frame and lock the film-gate ratio.

    Two kinds of border survive splitting: the scanner's white holder
    margin and the unexposed film edge, which a negative renders as a
    dark, nearly flat band a few percent wide. Detection runs per frame
    on a render with the roll's grade (a neutral render under-detects,
    since the grade darkens a mid-grey edge to near-black), but the gate
    sits in a fixed position on the film, so the *widest* inset found in
    the strip is applied to every frame — a per-frame choice leaves a
    band wherever content happened to look like an edge. A small pad is
    added on top and the box is centre-cropped to the format's
    across/along ratio.
    """
    extra_y = max(int(round(0.003 * small.shape[0])), 1)
    extra_x = max(int(round(0.003 * small.shape[1])), 1)

    insets: list[tuple[int, int, int, int]] = []
    renders: list[np.ndarray] = []
    for fr in strip.frames:
        r0, r1 = fr[0] // step, min(fr[1] // step, small.shape[0])
        c0 = fr[2] // step if len(fr) > 3 else 0
        c1 = min(fr[3] // step, small.shape[1]) if len(fr) > 3 else small.shape[1]
        crop = small[r0:r1, c0:c1]
        if crop.size == 0:
            continue
        render = _render(crop, film_type, strip.profile, grade)
        renders.append(render)
        insets.append(splitmod.border_insets(render))
    if not insets:
        return 0
    # rows: widest seen (a frame's own content must not shrink the crop);
    # columns: median profile across frames (fixed gate position)
    pt = max(i[0] for i in insets) + extra_y
    pb = max(i[1] for i in insets) + extra_y
    pl, pr = splitmod.border_column_insets(renders)
    pl += extra_x
    pr += extra_x

    changed = 0
    for fr in strip.frames:
        top = fr[0] + pt * step
        bottom = fr[1] - pb * step
        left = (fr[2] if len(fr) > 3 else 0) + pl * step
        right = (fr[3] if len(fr) > 3 else small.shape[1] * step) - pr * step
        if bottom - top < 32 * step or right - left < 32 * step:
            continue
        if ratio:
            top, bottom, left, right = splitmod.fit_aspect((top, bottom, left, right), ratio)
        new = [int(top), int(bottom), int(left), int(right)]
        if new != fr:
            changed += 1
            fr[:] = new
    return changed


def cmd_analyze(args: argparse.Namespace) -> None:
    roll, _, film_type = _split_roll(args)
    print(f"  film type: {film_type}")
    fmt = get_format(roll.film.format)
    ratio = roll.film.ratio or (fmt.frame_across / fmt.frame_along if fmt else 0.0)
    for strip in roll.strips:
        with ScanFile(Path(args.dir) / strip.file) as sf:
            small, step = sf.downsampled()
            gaps = _gaps_from_frames(
                strip.frames, sf.height, step, include_edges=(roll.film.type == "c41")
            )
            dpi = strip.profile.dpi
            strip.profile = _profile_from(
                small, roll.film.type, strip.frames, sf.height, step, gaps
            )
            strip.profile.dpi = dpi
            changed = _trim_frame_borders(strip, small, step, roll.film.type, ratio, roll.grade)
            print(
                f"    {strip.file}: black={strip.profile.black} wb={strip.profile.wb}"
                + (f"  (border-trimmed {changed} frame(s))" if changed else "")
            )
    thumbs: list[tuple[str, Image.Image]] = []
    for strip in roll.strips:
        with ScanFile(Path(args.dir) / strip.file) as sf:
            small, step = sf.downsampled()
            for i, fr in enumerate(strip.frames):
                r0, r1 = fr[0] // step, min(fr[1] // step, small.shape[0])
                cc0, cc1 = (
                    (fr[2] // step, min(fr[3] // step, small.shape[1]))
                    if len(fr) > 3
                    else (0, small.shape[1])
                )
                crop = small[r0:r1, cc0:cc1]
                x = _render(crop, roll.film.type, strip.profile, roll.grade)
                src = strip.frame_sources[i] if i < len(strip.frame_sources) else "?"
                thumbs.append((f"{strip.file}  f{i + 1} [{src}]", Image.fromarray(to_u8(x), "RGB")))
    out_toml = Path(args.out) if args.out else Path(args.dir) / "roll.toml"
    rollfile.save(roll, out_toml)
    export.contact_sheet(thumbs).save(Path(args.dir) / "contact_sheet.jpg", quality=90)
    print(f"wrote {out_toml} (+ contact_sheet.jpg)")


def _develop_common(roll_dir: Path, config: Path, lowres: bool) -> None:
    roll = rollfile.load(config)
    icc = export.srgb_icc()
    out_dir = roll_dir / ("preview" if lowres else "out")
    out_dir.mkdir(exist_ok=True)
    thumbs: list[tuple[str, Image.Image]] = []
    changed = False
    for strip in roll.strips:
        print(f"  {strip.file}")
        with ScanFile(roll_dir / strip.file) as sf:
            small, step = sf.downsampled()
            if _needs_profile(roll.film.type, strip.profile):
                gaps = _gaps_from_frames(
                    strip.frames, sf.height, step, include_edges=(roll.film.type == "c41")
                )
                dpi = strip.profile.dpi
                strip.profile = _profile_from(
                    small, roll.film.type, strip.frames, sf.height, step, gaps
                )
                strip.profile.dpi = dpi
                changed = True
                print(f"    profile estimated on demand: black={strip.profile.black}")
            for i, fr in enumerate(strip.frames, 1):
                if lowres:
                    dr0, dr1 = fr[0] // step, min(fr[1] // step, small.shape[0])
                    cc0, cc1 = (
                        (fr[2] // step, min(fr[3] // step, small.shape[1]))
                        if len(fr) > 3
                        else (0, small.shape[1])
                    )
                    rgb = small[dr0:dr1, cc0:cc1]
                else:
                    rgb = sf.rows(fr[0], fr[1]).astype(np.float32)
                    if len(fr) > 3:
                        rgb = rgb[:, fr[2] : fr[3]]
                x = _render(rgb, roll.film.type, strip.profile, roll.grade)
                stem = Path(strip.file).stem
                name = f"{stem}_f{i:02d}"
                src = strip.frame_sources[i - 1] if i <= len(strip.frame_sources) else "?"
                if "jpeg" in roll.export.formats or lowres:
                    img = Image.fromarray(to_u8(x), "RGB")
                    img.save(out_dir / f"{name}.jpg", quality=roll.export.jpeg_quality)
                    thumbs.append((f"{name} [{src}]", img))
                if not lowres and "tiff" in roll.export.formats:
                    export.save_tiff(out_dir / f"{name}.tif", to_u16(x), strip.profile.dpi, icc)
                sizes = f"{rgb.shape[1]}x{rgb.shape[0]}"
                exts = [
                    e
                    for e, on in (
                        ("jpg", True),
                        ("tiff", not lowres and "tiff" in roll.export.formats),
                    )
                    if on
                ]
                print(f"    f{i:02d} {sizes} [{src}] -> {name} ({'+'.join(exts)})")
    export.contact_sheet(thumbs).save(out_dir / "sheet.jpg", quality=90)
    if changed:
        rollfile.save(roll, config)
        print(f"profiles written back to {config}")
    print(f"done -> {out_dir}")


def _load_config(roll_dir: Path, explicit: str | None) -> Path:
    cfg = Path(explicit) if explicit else roll_dir / "roll.toml"
    if not cfg.exists():
        sys.exit(f"config not found: {cfg} (run `filmlab film split` or `analyze` first)")
    return cfg


def cmd_preview(args: argparse.Namespace) -> None:
    _develop_common(Path(args.dir), _load_config(Path(args.dir), args.config), lowres=True)


def cmd_develop(args: argparse.Namespace) -> None:
    _develop_common(Path(args.dir), _load_config(Path(args.dir), args.config), lowres=False)


def cmd_convert(args: argparse.Namespace) -> None:
    roll_dir = Path(args.dir)
    cfg = _load_config(roll_dir, args.config)
    roll = rollfile.load(cfg)
    out_dir = roll_dir / "convert" / args.mode
    out_dir.mkdir(parents=True, exist_ok=True)
    for strip in roll.strips:
        print(f"  {strip.file}")
        with ScanFile(roll_dir / strip.file) as sf:
            small, step = sf.downsampled()
            if args.mode == "linear" and _needs_profile(roll.film.type, strip.profile):
                gaps = _gaps_from_frames(strip.frames, sf.height, step)
                dpi = strip.profile.dpi
                strip.profile = _profile_from(
                    small, roll.film.type, strip.frames, sf.height, step, gaps
                )
                strip.profile.dpi = dpi
                rollfile.save(roll, cfg)
            for i, fr in enumerate(strip.frames, 1):
                stem = Path(strip.file).stem
                rgb16 = sf.rows(fr[0], fr[1])
                if len(fr) > 3:
                    rgb16 = rgb16[:, fr[2] : fr[3]]
                dest = out_dir / f"{stem}_f{i:02d}_{args.mode}.tif"
                if args.mode == "raw":
                    export.save_tiff(dest, rgb16, strip.profile.dpi, None)
                else:
                    x = convert.linear_develop(
                        rgb16.astype(np.float32), roll.film.type, strip.profile
                    )
                    export.save_tiff(dest, to_u16(x), strip.profile.dpi, None)
                print(f"    f{i:02d} -> {dest.name} ({rgb16.shape[1]}x{rgb16.shape[0]})")
    print(f"done -> {out_dir}")


# ----------------------------------------------------------------- parser


def build_parser(p: argparse.ArgumentParser) -> None:
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("dir")
        sp.add_argument(
            "--format", default="", help=f"film format: {', '.join(FORMATS)}, custom:..., or blank"
        )
        sp.add_argument("--stock", default="")
        sp.add_argument("--camera", default="")

    ps = sub.add_parser("split", help="geometry only: detect frames, write roll.toml")
    common(ps)
    ps.add_argument("--type", default="auto", choices=["auto", "c41", "e6"])
    ps.add_argument("--out", default="", help="roll.toml path (default DIR/roll.toml)")
    ps.add_argument("--ratio", default="", help="frame ratio override, e.g. 4:3")
    ps.set_defaults(func=cmd_split)

    pa = sub.add_parser("analyze", help="split + colour profile estimation")
    common(pa)
    pa.add_argument("--type", default="auto", choices=["auto", "c41", "e6"])
    pa.add_argument("--out", default="", help="roll.toml path (default DIR/roll.toml)")
    pa.add_argument(
        "--ratio",
        default="",
        help="frame ratio override, e.g. 4:3 or 1.333 (default: the gate's own across/along ratio)",
    )
    pa.set_defaults(func=cmd_analyze)

    pp = sub.add_parser("preview", help="fast low-res render of the current roll.toml")
    pp.add_argument("dir")
    pp.add_argument("--config", default="")
    pp.set_defaults(func=cmd_preview)

    pd = sub.add_parser("develop", help="full-resolution export (TIFF + JPEG)")
    pd.add_argument("dir")
    pd.add_argument("--config", default="")
    pd.set_defaults(func=cmd_develop)

    pc = sub.add_parser("convert", help="grading-free export (raw crops / linear TIFFs)")
    pc.add_argument("dir")
    pc.add_argument("--config", default="")
    pc.add_argument(
        "--mode",
        default="raw",
        choices=["raw", "linear"],
        help="raw: untouched scan values; linear: colour-normalised, no gamma",
    )
    pc.set_defaults(func=cmd_convert)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="filmdev", description="develop scanned film strips (3F/.fff, 16-bit TIFF)"
    )
    build_parser(p)
    args = p.parse_args(argv)
    args.func(args)
