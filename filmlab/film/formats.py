"""Film format registry: geometry priors for frame splitting.

All lengths are millimetres. ``along`` is the film-advance direction
(the long axis of a strip scan); ``across`` is perpendicular to it.

Formats are selectable by name, or fully parameterised via a custom spec::

    custom:film_width=61,frame_along=42,frame_across=56,pitch=47
"""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class FilmFormat:
    name: str
    film_width: float  # physical film width (61 for 120, 35 for 135)
    frame_along: float  # image extent along the advance direction
    frame_across: float  # image extent across the film
    pitch: float  # advance per exposure (frame + gap)
    sprocket: bool = False  # 135-style perforations along both edges


FORMATS: dict[str, FilmFormat] = {
    "135": FilmFormat("135 full frame", 35.0, 36.0, 24.0, 38.0, True),
    "135hf": FilmFormat("135 half frame", 35.0, 18.0, 24.0, 19.0, True),
    "645": FilmFormat("120 6x4.5", 61.0, 41.5, 56.0, 47.0, False),
    "66": FilmFormat("120 6x6", 61.0, 56.0, 56.0, 60.0, False),
    "67": FilmFormat("120 6x7", 61.0, 69.0, 56.0, 74.0, False),
    "69": FilmFormat("120 6x9", 61.0, 84.0, 56.0, 93.0, False),
}


def get_format(spec: str | None) -> FilmFormat | None:
    """Resolve a format spec: registered name, custom spec, or None."""
    if not spec or spec.lower() in ("auto", "none", "unknown"):
        return None
    if spec in FORMATS:
        return FORMATS[spec]
    if spec.startswith("custom:"):
        fields: dict[str, object] = {"name": spec}
        for item in spec[len("custom:") :].split(","):
            key, _, value = item.partition("=")
            key = key.strip()
            if key == "sprocket":
                fields[key] = value.strip().lower() in ("1", "true", "yes")
            elif key == "name":
                fields["name"] = value.strip()
            elif key in ("film_width", "frame_along", "frame_across", "pitch"):
                fields[key] = float(value)
            else:
                raise ValueError(f"unknown custom format field: {key}")
        missing = {"film_width", "frame_along", "frame_across", "pitch"} - fields.keys()
        if missing:
            raise ValueError(f"custom format missing fields: {sorted(missing)}")
        return replace(
            FilmFormat("", 0, 0, 0, 0),  # type: ignore[arg-type]
            **fields,  # type: ignore[arg-type]
        )
    raise ValueError(f"unknown film format: {spec!r} (known: {', '.join(FORMATS)}, custom:...)")
