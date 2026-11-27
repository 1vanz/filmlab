"""roll.toml: the per-roll, versionable configuration file.

analyze writes it; the user may edit any field (frame bounds, white
balance, grade...) and develop/preview honour the edited values.
"""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import tomli_w

from ..core.color import Grade


@dataclass
class Film:
    type: str = "c41"  # c41 | e6
    format: str = ""  # 135 | 135hf | 645 | 66 | 67 | 69 | custom:...
    stock: str = ""
    camera: str = ""
    ratio: float = 0.0  # width/height override; 0 = the film gate's own ratio


@dataclass
class StripProfile:
    pedestal: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    base: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    black: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    wb: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    dmax: float = 0.0
    dpi: float = 0.0


@dataclass
class Strip:
    file: str
    frames: list[list[int]] = field(default_factory=list)  # [[start, end], ...]
    frame_sources: list[str] = field(default_factory=list)  # detected|texture|prior|manual
    profile: StripProfile = field(default_factory=StripProfile)


@dataclass
class Export:
    formats: list[str] = field(default_factory=lambda: ["tiff", "jpeg"])
    jpeg_quality: int = 92


@dataclass
class Roll:
    film: Film = field(default_factory=Film)
    grade: Grade = field(default_factory=Grade)
    export: Export = field(default_factory=Export)
    strips: list[Strip] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = {
            "film": asdict(self.film),
            "grade": {k: v for k, v in asdict(self.grade).items() if not k.startswith("_")},
            "export": asdict(self.export),
            "strips": [
                {
                    "file": s.file,
                    "frames": [list(map(int, f)) for f in s.frames],
                    "frame_sources": s.frame_sources,
                    "profile": asdict(s.profile),
                }
                for s in self.strips
            ],
        }
        d["grade"]["wb"] = list(self.grade.wb)
        d["grade"]["lut"] = self.grade.lut
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Roll":
        film = Film(
            **{k: v for k, v in d.get("film", {}).items() if k in Film.__dataclass_fields__}
        )
        g = {k: v for k, v in d.get("grade", {}).items() if k in Grade.__dataclass_fields__}
        g["wb"] = tuple(g.get("wb", (1.0, 1.0, 1.0)))
        grade = Grade(**g)
        export = Export(
            **{k: v for k, v in d.get("export", {}).items() if k in Export.__dataclass_fields__}
        )
        strips = []
        for sd in d.get("strips", []):
            prof = StripProfile(
                **{
                    k: v
                    for k, v in sd.get("profile", {}).items()
                    if k in StripProfile.__dataclass_fields__
                }
            )
            strips.append(
                Strip(
                    file=sd["file"],
                    frames=[list(map(int, f)) for f in sd.get("frames", [])],
                    frame_sources=list(sd.get("frame_sources", [])),
                    profile=prof,
                )
            )
        return cls(film=film, grade=grade, export=export, strips=strips)


def save(roll: Roll, path: str | Path) -> None:
    path = Path(path)
    with open(path, "wb") as fh:
        tomli_w.dump(roll.to_dict(), fh)


def load(path: str | Path) -> Roll:
    with open(path, "rb") as fh:
        return Roll.from_dict(tomllib.load(fh))
