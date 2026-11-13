"""filmlab top-level CLI: film developing + digital look tools."""

from __future__ import annotations

import argparse

from .digi import cli as digi_cli
from .film import cli as film_cli


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="filmlab", description="image processing suite: film scans (3F/.fff) + digital looks"
    )
    sub = p.add_subparsers(dest="group", required=True)
    film_cli.build_parser(
        sub.add_parser("film", help="develop scanned film (analyze / preview / develop)")
    )
    digi_cli.build_parser(
        sub.add_parser("lut", help="LUT looks on digital images (apply / pick / list)")
    )
    args = p.parse_args(argv)
    args.func(args)
