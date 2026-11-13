"""roll.toml roundtrip tests."""

from filmlab.core.color import Grade
from filmlab.film.rollfile import Film, Roll, Strip, StripProfile, load, save


def test_roundtrip(tmp_path):
    roll = Roll(
        film=Film(type="c41", format="645", stock="Portra 400", camera="Bronica ETRSi"),
        grade=Grade(
            exposure=1.1,
            contrast=1.05,
            black_point=0.02,
            saturation=0.95,
            wb=(1.02, 1.0, 1.04),
            lut="warm_film",
        ),
    )
    roll.strips.append(
        Strip(
            file="1 002.tiff",
            frames=[[110, 2840, 120, 3790], [3230, 5960, 120, 3790]],
            frame_sources=["detected", "manual"],
            profile=StripProfile(
                pedestal=[1.0, 2.0, 3.0],
                base=[58000.0, 44000.0, 32000.0],
                black=[1.0, 2.0, 3.0],
                wb=[1.0, 0.98, 1.02],
                dmax=2.1,
                dpi=1686.0,
            ),
        )
    )
    path = tmp_path / "roll.toml"
    save(roll, path)
    back = load(path)

    assert back.film.type == "c41" and back.film.format == "645"
    assert back.film.stock == "Portra 400"
    assert back.grade.wb == (1.02, 1.0, 1.04)
    assert back.grade.lut == "warm_film"
    assert back.grade.exposure == 1.1

    s = back.strips[0]
    assert s.file == "1 002.tiff"
    assert s.frames == [[110, 2840, 120, 3790], [3230, 5960, 120, 3790]]
    assert s.frame_sources == ["detected", "manual"]
    assert s.profile.dpi == 1686.0
    assert s.profile.base == [58000.0, 44000.0, 32000.0]
