#!/usr/bin/env python3
"""Scan-convert and compound a triplet of Vingmed .vscanset files into a movie + PNG sequence."""

from __future__ import annotations

import argparse
import math
import sys
import zipfile
from pathlib import Path

import imageio.v3 as iio
import numpy as np

from scanconverter.compound import compound_frames
from scanconverter.parser import ScanSet, parse_vscanset
from scanconverter.scan_convert import common_grid, fill_height_grid
from scanconverter.writer import write_mp4, write_mp4_and_pngs, write_png_sequence


DEFAULT_SUFFIXES = (
    "_compound_0_tissue.vscanset",
    "_compound_1_tissue.vscanset",
    "_compound_2_tissue.vscanset",
)


def _fps_from_timestamps(sets: list[ScanSet]) -> float:
    """Estimate fps from the median frame interval across all input timestamps."""
    diffs = np.concatenate([np.diff(s.timestamps) for s in sets if len(s.timestamps) >= 2])
    if diffs.size == 0:
        raise SystemExit("cannot derive fps: input files have <2 frames each; pass --fps")
    dt = float(np.median(diffs))
    if dt <= 0:
        raise SystemExit(f"cannot derive fps: non-positive median frame interval ({dt})")
    return 1.0 / dt


def _resolve_inputs(prefix: str, suffixes: tuple[str, ...]) -> list[Path]:
    paths = [Path(prefix + s) for s in suffixes]
    missing = [p for p in paths if not p.is_file()]
    if missing:
        msg = "missing input file(s):\n  " + "\n  ".join(str(p) for p in missing)
        raise SystemExit(msg)
    return paths


def _extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Extract zip_path into dest_dir, refusing absolute or parent-traversing entries."""
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            parts = Path(name).parts
            if name.startswith("/") or ".." in parts:
                raise SystemExit(f"refusing to extract unsafe entry: {name!r} in {zip_path}")
        zf.extractall(dest_dir)


def _resolve_resolution(
    prefix: str,
    width: int | None,
    height: int | None,
    from_mp4: str | None,
) -> tuple[int, int, bool]:
    """Return (width, height, fill_height).

    Priority:
      1. Explicit --from-mp4 PATH (or --from-mp4 alone -> {prefix}.mp4): use mp4 size, fill height.
      2. Explicit --width/--height: use them, no fill-height crop.
      3. Implicit auto-detect: if {prefix}.mp4 exists, use its size with fill-height.
      4. Fallback: 512x512, no fill-height.
    """
    explicit_mp4 = from_mp4 is not None
    explicit_dims = width is not None or height is not None

    mp4_path: Path | None = None
    if explicit_mp4:
        mp4_path = Path(prefix + ".mp4") if from_mp4 == "AUTO" else Path(from_mp4)
        if not mp4_path.is_file():
            raise SystemExit(f"--from-mp4: {mp4_path} not found")
    elif not explicit_dims:
        candidate = Path(prefix + ".mp4")
        if candidate.is_file():
            mp4_path = candidate

    if mp4_path is not None:
        w, h = iio.immeta(str(mp4_path))["size"]
        print(f"using resolution {w}x{h} from {mp4_path}", file=sys.stderr)
        return int(w), int(h), True

    return (width or 512), (height or 512), False


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "prefix",
        help="common filename prefix for the three angle files "
             "(e.g. /path/video_000007_1777998684235)",
    )
    p.add_argument(
        "--output", "-o", default=None,
        help="output path. Default: a folder named after the prefix containing both an mp4 "
             "and a PNG sequence. Pass an explicit '.mp4' path for movie-only output.",
    )
    p.add_argument("--width", type=int, default=None,
                   help="output width in pixels (overrides mp4-derived size)")
    p.add_argument("--height", type=int, default=None,
                   help="output height in pixels (overrides mp4-derived size)")
    p.add_argument(
        "--fps", type=float, default=None,
        help="frame rate for mp4 output (default: derived from .vscanset frame timestamps)",
    )
    p.add_argument(
        "--suffixes", nargs=3, metavar=("S0", "S1", "S2"), default=list(DEFAULT_SUFFIXES),
        help="three filename suffixes appended to the prefix (default: vscanset compound 0/1/2)",
    )
    p.add_argument(
        "--from-mp4", nargs="?", const="AUTO", default=None, metavar="PATH",
        help="copy resolution from a reference mp4 and crop sides so the ultrasound fills the "
             "full output height. With no argument, uses {prefix}.mp4. "
             "Auto-detected when {prefix}.mp4 exists and --width/--height are not given.",
    )

    args = p.parse_args(argv)

    out_dir = Path(args.output) if args.output else Path(args.prefix)
    basename = Path(args.prefix).name or out_dir.name

    zip_path = Path(args.prefix + "_raw_data.zip")
    if not zip_path.is_file():
        raise SystemExit(f"missing zip file: {zip_path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"extracting {zip_path} -> {out_dir}/", file=sys.stderr)
    _extract_zip(zip_path, out_dir)

    internal_prefix = str(out_dir / basename)
    paths = _resolve_inputs(internal_prefix, tuple(args.suffixes))
    width, height, fill_height = _resolve_resolution(
        args.prefix, args.width, args.height, args.from_mp4,
    )

    print(f"loading {len(paths)} files...", file=sys.stderr)
    sets = [parse_vscanset(p_) for p_ in paths]
    for s in sets:
        print(
            f"  {s.source.name}: frames={s.frames.shape[0]} "
            f"tilt={math.degrees(s.geometry.tilt):+.2f}deg "
            f"depth={s.geometry.depth_start*1000:.2f}-{s.geometry.depth_end*1000:.2f}mm "
            f"width={s.geometry.width*1000:.2f}mm",
            file=sys.stderr,
        )

    geom_fn = fill_height_grid if fill_height else common_grid
    grid = geom_fn([s.geometry for s in sets], width, height)
    n_out = min(s.frames.shape[0] for s in sets)
    print(
        f"output grid: {width}x{height} px | "
        f"x={grid.x_min*1000:.2f}..{grid.x_max*1000:.2f}mm "
        f"y={grid.y_min*1000:.2f}..{grid.y_max*1000:.2f}mm | "
        f"compounding {n_out} frames",
        file=sys.stderr,
    )

    fps = args.fps if args.fps is not None else _fps_from_timestamps(sets)
    out_path = Path(args.output) if args.output else Path(args.prefix)
    basename = Path(args.prefix).name or out_path.name
    frames = compound_frames(sets, grid)

    if out_path.suffix.lower() == ".mp4":
        n = write_mp4(frames, out_path, fps=fps)
        print(f"mp4 fps {fps:.3f}: wrote {n} frames to {out_path}", file=sys.stderr)
    elif out_path.suffix.lower() == ".png":
        n = write_png_sequence(frames, out_path.parent)
        print(f"wrote {n} PNG frames to {out_path.parent}/", file=sys.stderr)
    else:
        mp4_path = out_path / f"{basename}.mp4"
        n = write_mp4_and_pngs(frames, mp4_path, out_path, fps=fps)
        print(
            f"wrote {n} frames to {out_path}/ "
            f"(mp4 fps {fps:.3f} -> {mp4_path.name}, plus frame_NNNNN.png)",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
