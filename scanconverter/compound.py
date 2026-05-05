"""Compound (mean-combine) scan-converted frames across acquisition angles."""

from __future__ import annotations

from typing import Iterator

import numpy as np

from .parser import ScanSet
from .scan_convert import CartesianGrid, scan_convert_frame


def compound_frames(
    scansets: list[ScanSet],
    grid: CartesianGrid,
) -> Iterator[np.ndarray]:
    """Yield ``min(frames_per_set)`` mean-compounded float32 images.

    For each output frame index ``i`` we scan-convert frame ``i`` from every
    input set and average them, weighting each pixel by its per-angle coverage
    mask so edge pixels covered by only one or two angles are not artificially
    dimmed.
    """
    n_out = min(s.frames.shape[0] for s in scansets)
    for i in range(n_out):
        accum = np.zeros((grid.height_px, grid.width_px), dtype=np.float32)
        weight = np.zeros_like(accum)
        for s in scansets:
            img, mask = scan_convert_frame(s.frames[i], s.geometry, grid)
            accum += img
            weight += mask
        np.divide(accum, weight, out=accum, where=weight > 0)
        yield accum
