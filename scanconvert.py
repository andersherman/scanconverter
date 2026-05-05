#!/usr/bin/env python3
"""Scan-convert and compound a triplet of Vingmed .vscanset files into a movie + PNG sequence."""

from __future__ import annotations

import argparse
import dataclasses
import json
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


def _discover_inputs(out_dir: Path, basename: str) -> list[Path]:
    """Auto-discover .vscanset files inside ``out_dir``.

    Prefers the standard 3-angle compound triplet (matching the prefix's
    basename) when fully present; otherwise falls back to any
    ``*tissue.vscanset`` file in the directory (covers single non-compounded
    acquisitions and zips whose inner basename differs from the prefix, e.g.
    sector data).
    """
    triplet = [out_dir / (basename + s) for s in DEFAULT_SUFFIXES]
    if all(p.is_file() for p in triplet):
        return triplet

    matches = sorted(out_dir.glob("*tissue.vscanset"))
    if not matches:
        raise SystemExit(
            f"no .vscanset files found in {out_dir} "
            f"(looked for compound triplet with basename {basename!r} "
            f"and *tissue.vscanset)"
        )
    return matches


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


def _build_metadata(
    prefix: str,
    sets: list[ScanSet],
    paths: list[Path],
    grid,
    width: int,
    height: int,
    fps: float,
    n_frames: int,
    fill_height: bool,
) -> dict:
    return {
        "prefix": prefix,
        "n_inputs": len(sets),
        "compounded": len(sets) > 1,
        "n_output_frames": n_frames,
        "fps": fps,
        "resolution": {"width_px": width, "height_px": height},
        "grid": {
            "x_min_m": grid.x_min,
            "x_max_m": grid.x_max,
            "y_min_m": grid.y_min,
            "y_max_m": grid.y_max,
            "fill_height": fill_height,
        },
        "inputs": [
            {
                "source": str(p),
                "n_frames": int(s.frames.shape[0]),
                "n_beams": int(s.geometry.n_beams),
                "n_samples": int(s.geometry.n_samples),
                "timestamp_first": float(s.timestamps[0]) if len(s.timestamps) else None,
                "timestamp_last": float(s.timestamps[-1]) if len(s.timestamps) else None,
                "geometry": {
                    **dataclasses.asdict(s.geometry),
                    "tilt_deg": math.degrees(s.geometry.tilt),
                },
            }
            for s, p in zip(sets, paths)
        ],
    }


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
        "--suffixes", nargs="+", metavar="SUFFIX", default=None,
        help="filename suffixes appended to the prefix to locate inputs. "
             "Default: auto-discover (compound triplet if all 3 present, "
             "otherwise any <prefix>*tissue.vscanset files).",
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
    if args.suffixes is None:
        paths = _discover_inputs(out_dir, basename)
    else:
        paths = _resolve_inputs(internal_prefix, tuple(args.suffixes))
    width, height, fill_height = _resolve_resolution(
        args.prefix, args.width, args.height, args.from_mp4,
    )

    print(f"loading {len(paths)} files...", file=sys.stderr)
    sets = [parse_vscanset(p_) for p_ in paths]
    for s in sets:
        g = s.geometry
        kind = "linear" if g.linear else "curved"
        if g.linear:
            extent = f"width={g.width*1000:.2f}mm"
        else:
            extent = f"aperture={math.degrees(g.width):.2f}deg"
        print(
            f"  {s.source.name}: {kind} frames={s.frames.shape[0]} "
            f"tilt={math.degrees(g.tilt):+.2f}deg "
            f"depth={g.depth_start*1000:.2f}-{g.depth_end*1000:.2f}mm "
            f"{extent}",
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

    metadata = _build_metadata(
        args.prefix, sets, paths, grid, width, height, fps, n_out, fill_height,
    )

    if out_path.suffix.lower() == ".mp4":
        n = write_mp4(frames, out_path, fps=fps)
        print(f"mp4 fps {fps:.3f}: wrote {n} frames to {out_path}", file=sys.stderr)
        json_path = out_path.with_suffix(".json")
    elif out_path.suffix.lower() == ".png":
        n = write_png_sequence(frames, out_path.parent)
        print(f"wrote {n} PNG frames to {out_path.parent}/", file=sys.stderr)
        json_path = out_path.parent / f"{basename}.json"
    else:
        mp4_path = out_path / f"{basename}.mp4"
        n = write_mp4_and_pngs(frames, mp4_path, out_path, fps=fps)
        print(
            f"wrote {n} frames to {out_path}/ "
            f"(mp4 fps {fps:.3f} -> {mp4_path.name}, plus frame_NNNNN.png)",
            file=sys.stderr,
        )
        json_path = out_path / f"{basename}.json"

    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(metadata, indent=2))
    print(f"wrote metadata to {json_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
