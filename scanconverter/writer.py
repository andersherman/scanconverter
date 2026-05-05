"""MP4 and PNG output for scan-converted frames."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import imageio.v2 as imageio
import numpy as np


def _to_uint8(frame: np.ndarray) -> np.ndarray:
    """Source pixels are already 0-255 uint8 ranged; clip and cast."""
    return np.clip(frame, 0, 255).astype(np.uint8)


def write_mp4(frames: Iterable[np.ndarray], path: Path, fps: float) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with imageio.get_writer(
        path,
        format="FFMPEG",
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        quality=8,
    ) as w:
        for frame in frames:
            w.append_data(_to_uint8(frame))
            n += 1
    return n


def write_png_sequence(frames: Iterable[np.ndarray], directory: Path) -> int:
    directory.mkdir(parents=True, exist_ok=True)
    n = 0
    for i, frame in enumerate(frames):
        imageio.imwrite(directory / f"frame_{i:05d}.png", _to_uint8(frame))
        n += 1
    return n


def write_mp4_and_pngs(
    frames: Iterable[np.ndarray],
    mp4_path: Path,
    png_dir: Path,
    fps: float,
) -> int:
    """Write the same frames to both an mp4 and a numbered PNG sequence in one pass."""
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    png_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    with imageio.get_writer(
        mp4_path,
        format="FFMPEG",
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        quality=8,
    ) as w:
        for i, frame in enumerate(frames):
            u8 = _to_uint8(frame)
            w.append_data(u8)
            imageio.imwrite(png_dir / f"frame_{i:05d}.png", u8)
            n += 1
    return n
