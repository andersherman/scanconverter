"""Parser for Vingmed ``.vscanset`` files.

File layout::

    <binary_size>\\n           # ASCII integer, byte count of the pixel block
    <pixel_block>             # binary_size bytes of uint8, shape (frames, beams, samples)
    <timestamps>              # one float per line, comma-terminated, one per frame
                              # (blank line)
    EOF
    Samples: <int>
    Beams:   <int>
    Compound: <int>
    Frames:  <int>
                              # (blank line)
    udt.trueSpace2D.origo.x = <float>
    udt.trueSpace2D.origo.y = <float>
                              # (blank line)
    udt.streamInfo2D.geom.depthStart = <float>
    udt.streamInfo2D.geom.depthEnd = <float>
    udt.streamInfo2D.geom.linear = <int>
    udt.streamInfo2D.geom.origo.x = <float>
    udt.streamInfo2D.geom.origo.y = <float>
    udt.streamInfo2D.geom.width = <float>
    udt.streamInfo2D.geom.tilt = <float>           # radians
    udt.streamInfo2D.geom.gridSize.x = <int>       # = samples
    udt.streamInfo2D.geom.gridSize.y = <int>       # = beams
    udt.streamInfo2D.geom.vectorIncrement = <int>
                              # (blank line)
    EOF
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Geometry:
    linear: bool
    depth_start: float
    depth_end: float
    width: float
    tilt: float            # radians
    origo_x: float
    origo_y: float
    n_samples: int
    n_beams: int


@dataclass
class ScanSet:
    geometry: Geometry
    frames: np.ndarray     # shape (n_frames, n_beams, n_samples), dtype=uint8
    timestamps: np.ndarray # shape (n_frames,), dtype=float64
    source: Path


def _parse_kv_block(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line == "EOF":
            continue
        if "=" in line:
            k, _, v = line.partition("=")
        elif ":" in line:
            k, _, v = line.partition(":")
        else:
            continue
        out[k.strip()] = v.strip().rstrip(",")
    return out


def parse_vscanset(path: Path | str) -> ScanSet:
    path = Path(path)
    blob = path.read_bytes()

    nl = blob.index(b"\n")
    size = int(blob[:nl])
    pixel_block = blob[nl + 1 : nl + 1 + size]
    footer = blob[nl + 1 + size :].decode("utf-8", errors="replace")

    # Footer: timestamps ... EOF ... summary ... geometry ... EOF
    parts = footer.split("EOF")
    if len(parts) < 2:
        raise ValueError(f"{path}: malformed footer (no EOF marker)")
    ts_block = parts[0]
    meta_block = parts[1]

    timestamps = np.array(
        [float(s.strip().rstrip(",")) for s in ts_block.splitlines() if s.strip()],
        dtype=np.float64,
    )

    meta = _parse_kv_block(meta_block)

    n_samples = int(meta["Samples"])
    n_beams = int(meta["Beams"])
    n_frames = int(meta["Frames"])

    expected = n_samples * n_beams * n_frames
    if expected != size:
        raise ValueError(
            f"{path}: pixel block size {size} != Samples*Beams*Frames "
            f"({n_samples}*{n_beams}*{n_frames}={expected})"
        )
    if len(timestamps) != n_frames:
        raise ValueError(
            f"{path}: {len(timestamps)} timestamps but Frames={n_frames}"
        )

    frames = np.frombuffer(pixel_block, dtype=np.uint8).reshape(
        n_frames, n_beams, n_samples
    )

    geometry = Geometry(
        linear=bool(int(meta["udt.streamInfo2D.geom.linear"])),
        depth_start=float(meta["udt.streamInfo2D.geom.depthStart"]),
        depth_end=float(meta["udt.streamInfo2D.geom.depthEnd"]),
        width=float(meta["udt.streamInfo2D.geom.width"]),
        tilt=float(meta["udt.streamInfo2D.geom.tilt"]),
        origo_x=float(meta["udt.streamInfo2D.geom.origo.x"]),
        origo_y=float(meta["udt.streamInfo2D.geom.origo.y"]),
        n_samples=n_samples,
        n_beams=n_beams,
    )

    return ScanSet(geometry=geometry, frames=frames, timestamps=timestamps, source=path)
