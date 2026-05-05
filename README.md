# scanconverter

Scan-convert and (optionally) spatially compound Vingmed `.vscanset` ultrasound
acquisitions into a Cartesian-grid MP4 movie and/or PNG sequence.

Supports both probe geometries:

- **Linear / steered linear** arrays (parallel beams tilted off the depth axis),
  including 3-angle compounded triplets.
- **Curved** arrays (sector / curvilinear): beams fanning from a virtual apex
  over an angular aperture, typically a single non-compounded acquisition.

Input files are auto-discovered from a common filename prefix.

## What it does

Given a common filename prefix, the tool:

1. Extracts `<prefix>_raw_data.zip` into the output directory.
2. Auto-discovers the acquisition(s):
   - if all three `<prefix>_compound_{0,1,2}_tissue.vscanset` files are
     present, loads the full angled triplet;
   - otherwise loads any matching `<prefix>*tissue.vscanset` files
     (e.g. a single non-compounded acquisition).
3. Computes a common Cartesian output grid covering the union of the input
   acquisition geometries.
4. Scan-converts each frame from polar/sector beam space to Cartesian pixels.
5. Averages (compounds) the per-angle frames, weighting by per-angle
   coverage so edge pixels are not dimmed. With a single input this reduces
   to a plain scan conversion.
6. Writes an MP4 (frame rate inferred from the embedded timestamps), a
   numbered PNG sequence, and a JSON sidecar describing the run
   (resolution, fps, output grid extents, per-input geometry, ...).

## Installation

Requires Python 3.10+ (uses `from __future__ import annotations` and PEP 604
union syntax).

```bash
pip install -r requirements.txt
```

Dependencies: `numpy`, `scipy`, `imageio`, `imageio-ffmpeg`.

## Usage

```bash
./scanconvert.py <prefix>
```

Where `<prefix>` is the common filename stem shared by the `.vscanset`
file(s) and the `_raw_data.zip`. For example, with the bundled samples:

```bash
# 3-angle compounded linear acquisition
./scanconvert.py sampledata/linear_compound

# single curved (curvilinear) acquisition
./scanconvert.py sampledata/curved
```

Each run produces a directory named after the prefix containing:

- `<basename>.mp4`
- `frame_00000.png`, `frame_00001.png`, ...
- `<basename>.json` (run metadata: resolution, fps, Cartesian grid extents,
  per-input geometry and frame counts)

### Options

| Flag | Description |
| --- | --- |
| `-o`, `--output PATH` | Output path. Default: a directory named after the prefix containing both an MP4 and a PNG sequence. Pass an explicit `.mp4` path for movie-only output, or `.png` for PNG-sequence-only output. |
| `--width N` | Output width in pixels (overrides MP4-derived size). |
| `--height N` | Output height in pixels (overrides MP4-derived size). |
| `--fps F` | Frame rate for the MP4 (default: median of `.vscanset` timestamps). |
| `--suffixes S [S ...]` | Override input filename suffixes appended to the prefix. Default: auto-discover (compound triplet if all three are present, otherwise any `<prefix>*tissue.vscanset` files). |
| `--from-mp4 [PATH]` | Copy resolution from a reference MP4 and crop the sides so the ultrasound fills the full output height. With no argument, uses `<prefix>.mp4`. Auto-detected when `<prefix>.mp4` exists and `--width`/`--height` are not given. |

## Repository layout

```
scanconvert.py            # CLI entry point
diff_mp4.py               # compare first frame of two mp4s, write diff image
scanconverter/
    parser.py             # .vscanset binary + key/value parser
    scan_convert.py       # polar->Cartesian resampling and grid computation
    compound.py           # multi-angle weighted averaging
    writer.py             # MP4 and PNG output
sampledata/               # example acquisitions (zip + reference mp4)
```

## Comparing against a reference MP4

`diff_mp4.py` reads the first frame of two MP4s, prints the max/mean
absolute pixel difference, and writes a diff image. Useful for sanity-checking
the converter output against a vendor-rendered reference of the same
acquisition:

```bash
./diff_mp4.py sampledata/curved.mp4 sampledata/curved/curved.mp4 -o diff.png
```

## `.vscanset` format

The parser docstring in [scanconverter/parser.py](scanconverter/parser.py)
documents the on-disk layout: an ASCII byte count, a `uint8` pixel block of
shape `(frames, beams, samples)`, comma-separated per-frame timestamps, and a
trailing block of `key = value` geometry metadata
(`depthStart`, `depthEnd`, `width`, `tilt`, `gridSize`, ...).
