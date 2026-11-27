# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the project adheres to [Semantic Versioning](https://semver.org/).

## [0.5.1] - 2026-11-27

### Fixed

- **Measured white balance is now applied.** `analyze` stored the
  per-strip gains in `profile.wb` but `develop` only multiplied
  `grade.wb` (default 1,1,1), so every roll was developed without white
  balance — visible as a blue cast on C-41 rolls and as dead
  `profile.wb` values in `roll.toml`. The two are now composed
  (`profile.wb × grade.wb`), and `grade.wb` stays a user multiplier.

## [0.5.0] - 2026-11-27

### Added

- **Border removal**: `analyze` trims the scanner's white holder margin
  and the film's black edge off every frame, then centre-crops to the
  film-gate ratio. Detection is anchored on the dark band (white margin
  -> transition -> black edge -> picture) and aggregated across the
  strip, since the gate sits at a fixed position.
- **Ratio override**: `--ratio 4:3` (stored as `film.ratio`), for a
  strict 4:3 delivery instead of the gate's 56:41.5.
- `film convert --mode raw|linear` and `roll.toml` grade preservation
  across re-analysis (no longer resets a tuned `[grade]`).

### Fixed

- Frame boundaries no longer leave black bands: pitch is measured from
  the unexposed gaps and edges snap to them (see 0.4.0 note below).

## [0.4.0] - 2026-11-27

### Fixed

- **Frame splitting on C-41 strips placed black bands along frame edges.**
  Pitch was measured from detected frame centres (which a thin or lopsided
  frame distorts) and boundaries were placed half a *prior* gap away from a
  guessed gap centre. Pitch now comes from the measured unexposed gaps and
  boundaries snap to them in either direction.
- Blank-frame detection no longer flags hazy sky frames (needs column
  CV < 0.03 and texture < 20 % of the strip).

### Added

- `film convert --mode raw|linear` for grading-free exports.
- `lut apply` grading flags (`--black-point`, `--contrast`, `--saturation`)
  with an optional LUT, so flat lab scans can be exported to JPEG directly.
- RAW input (Nikon Z 6_2 verified) via `pip install ".[raw]"`.
- 48 unit tests, ruff + pre-commit hooks, GitHub Actions CI.

### Earlier work (same development cycle, pre-release)

- Density-domain C-41 develop, E-6 linear develop, format registry,
  roll.toml state, contact sheets, ICC-tagged TIFF/JPEG output.

## Acknowledgements

The density-domain develop model and the estimation heuristics follow
[firenzemc/imaconfilm](https://github.com/firenzemc/imaconfilm) and
darktable's negadoctor module. No code was copied; see README.
