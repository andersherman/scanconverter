# AGENTS.md

Guidance for AI coding agents working in this repository.

## Project overview

`scanconverter` reads Vingmed `.vscanset` ultrasound acquisitions (raw beam-space
samples + geometry metadata), scan-converts them from polar/sector beam space to
a Cartesian pixel grid, optionally compounds multiple steered angles, and writes
an MP4 + PNG sequence + JSON sidecar.

Two probe geometries are supported:

- **Linear / steered linear**: parallel beams tilted by `tilt` rad off +y.
- **Curved (sector / curvilinear)**: beams fanning from a virtual apex at
  `(origo_x, origo_y)` over `width` radians. **Important**: `depth_start` /
  `depth_end` are measured from the *probe surface*, not from the apex. The
  apex is at radius `R_curve = hypot(origo_x, origo_y)` behind the probe
  surface, so a sample's distance from the apex is
  `R_curve + depth_start + s * dr`. See the docstring at the top of
  [scanconverter/scan_convert.py](scanconverter/scan_convert.py).

## Repository layout

```
scanconvert.py            # CLI entry point
diff_mp4.py               # compare first frame of two mp4s, write diff image
scanconverter/
    parser.py             # .vscanset binary + key/value parser
    scan_convert.py       # polar->Cartesian resampling, grid computation
    compound.py           # multi-angle weighted averaging
    writer.py             # MP4 and PNG output
sampledata/               # bundled example acquisitions (zips + reference mp4s)
Makefile                  # bootstraps .venv and scan-converts every sample
requirements.txt
```

## Build, run, test

The Makefile is the entry point for everything; it auto-creates `.venv/` on
first use and installs `requirements.txt` into it.

```bash
make            # scan-convert every sampledata/*_raw_data.zip (incremental)
make list       # list discovered sample prefixes
make clean      # remove generated output directories
```

To run the CLI directly on one prefix:

```bash
.venv/bin/python scanconvert.py sampledata/curved
.venv/bin/python scanconvert.py sampledata/linear_compound
```

To validate output against the bundled reference MP4s:

```bash
.venv/bin/python diff_mp4.py sampledata/curved.mp4 sampledata/curved/curved.mp4 -o diff.png
```

There is no separate test suite; the sample data + reference MP4s in
`sampledata/` serve as end-to-end regression checks. After any change to
`scanconverter/`, run `make clean && make` and diff the outputs.

## Conventions

- Python 3.10+; uses `from __future__ import annotations` and PEP 604 unions
  (`int | None`).
- Geometry is described by the frozen `Geometry` dataclass in
  [scanconverter/parser.py](scanconverter/parser.py); never mutate it.
- Output coordinate convention: rows = y (depth, top-to-bottom),
  columns = x. The probe surface is at small y, depth grows downward.
- Inverse-mapping resampling via `scipy.ndimage.map_coordinates` (order=1,
  constant 0 outside the footprint).
- Per-pixel coverage masks drive the compounding weights so that pixels at
  the edge of one angle's footprint are not dimmed by the average.
- CLI errors use `raise SystemExit("message")` rather than tracebacks.
- Print progress / diagnostics to `stderr`; reserve `stdout` for data.

## When changing geometry code

The two geometry branches in [scanconverter/scan_convert.py](scanconverter/scan_convert.py)
(`_inverse_map`, `_footprint_corners`) must stay in sync with the docstring
at the top of that file. If you change the polar-to-Cartesian math, also:

1. Update the docstring.
2. Re-run `make clean && make`.
3. Diff the regenerated `sampledata/*/<basename>.mp4` against the bundled
   reference using `diff_mp4.py` and check the mean diff is small.

## Things to avoid

- Do not commit the extracted `sampledata/<prefix>/` output directories
  (they are in `.gitignore`).
- Do not add new top-level helpers when an extension to an existing module
  in `scanconverter/` will do.
- Do not introduce new runtime dependencies without updating
  `requirements.txt`.
