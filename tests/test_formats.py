"""Film format registry tests."""

import pytest

from filmlab.film.formats import FORMATS, FilmFormat, get_format


def test_registered_names_resolve():
    for name, fmt in FORMATS.items():
        assert get_format(name) is fmt
        assert isinstance(fmt, FilmFormat)
        assert fmt.film_width > 0 and fmt.frame_along > 0 and fmt.pitch > 0


def test_blank_and_auto_return_none():
    assert get_format(None) is None
    assert get_format("") is None
    assert get_format("auto") is None


def test_custom_spec_full_parameterisation():
    fmt = get_format("custom:film_width=61,frame_along=42,frame_across=56,pitch=47")
    assert (fmt.film_width, fmt.frame_along, fmt.frame_across, fmt.pitch) == (
        61.0,
        42.0,
        56.0,
        47.0,
    )
    assert fmt.sprocket is False


def test_custom_spec_sprocket_flag():
    fmt = get_format("custom:film_width=35,frame_along=36,frame_across=24,pitch=38,sprocket=true")
    assert fmt.sprocket is True


def test_custom_spec_missing_field_raises():
    with pytest.raises(ValueError, match="missing"):
        get_format("custom:film_width=61,frame_along=42,frame_across=56")


def test_unknown_name_raises():
    with pytest.raises(ValueError, match="unknown film format"):
        get_format("disk")


def test_135_has_sprockets_120_does_not():
    assert FORMATS["135"].sprocket
    assert not FORMATS["645"].sprocket
