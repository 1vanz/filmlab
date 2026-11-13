"""CLI for the digital-image side: LUT looks on ordinary photos."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..core.lut import find_lut, list_luts
from .lutapp import collect_images, process_file
from .pick import pick_page


def cmd_apply(args: argparse.Namespace) -> None:
    if find_lut(args.lut) is None:
        sys.exit(f"LUT not found: {args.lut} (see `filmlab lut list`)")
    files = collect_images(args.targets)
    if not files:
        sys.exit("no input images")
    # one render per image stem (skip jpg/tif duplicates of the same shot)
    stems: dict[str, Path] = {}
    for f in files:
        if f.suffix.lower() == ".jpg" or f.stem not in stems:
            stems.setdefault(f.stem, f)
    files = sorted(stems.values())

    single_dir = len(args.targets) == 1 and Path(args.targets[0]).is_dir()
    if args.out:
        out_dir = Path(args.out)
    elif single_dir:
        out_dir = Path(args.targets[0]) / "lut" / Path(find_lut(args.lut)).stem
    else:
        out_dir = Path("lut") / Path(find_lut(args.lut)).stem
    for f in files:
        dest = process_file(f, args.lut, out_dir, args.strength, args.format, args.quality)
        print(f"  {f.name} -> {dest}")


def cmd_pick(args: argparse.Namespace) -> None:
    luts = pick_page(args.image, args.out)
    print(f"{len(luts) + 1} variants -> {args.out}")


def cmd_list(args: argparse.Namespace) -> None:
    luts = list_luts()
    if not luts:
        print("no LUTs found (put .cube files in ./luts or ~/.filmlab/luts)")
        return
    for p in luts:
        print(f"  {p.stem:24s} {p}")


def build_parser(p: argparse.ArgumentParser) -> None:
    sub = p.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("apply", help="apply a LUT look to images")
    pa.add_argument("targets", nargs="+", help="image files or directories")
    pa.add_argument("--lut", required=True, help="LUT name or path")
    pa.add_argument("--strength", type=float, default=1.0, help="0..1 blend")
    pa.add_argument("--out", default="", help="output directory")
    pa.add_argument("--format", default="jpeg", choices=["jpeg", "tiff"])
    pa.add_argument("--quality", type=int, default=92)
    pa.set_defaults(func=cmd_apply)

    pp = sub.add_parser("pick", help="build a static HTML look-comparison page")
    pp.add_argument("image", help="representative image file")
    pp.add_argument("--out", default="lut_pick.html")
    pp.set_defaults(func=cmd_pick)

    pl = sub.add_parser("list", help="list available LUTs")
    pl.set_defaults(func=cmd_list)
