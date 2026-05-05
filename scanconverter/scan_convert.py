"""Scan conversion for steered linear arrays and curved (sector/curvilinear) arrays.

Linear (steered) geometry
-------------------------
Each beam k (k = 0..N_beams-1) originates at the probe surface at::

    x_k = origo_x + (k - (N_beams - 1) / 2) * beam_pitch
    y_k = origo_y                       # surface plane

with ``beam_pitch = width / (N_beams - 1)``. All beams point in the same
direction, tilted ``tilt`` radians off the +y axis (the depth axis), so a
sample ``s`` along beam ``k`` has physical position::

    r       = depth_start + s * dr            # dr = (depth_end - depth_start) / (N_samples - 1)
    x_phys  = x_k + r * sin(tilt)
    y_phys  = y_k + r * cos(tilt)

Inverse map (used for scan conversion). Given a Cartesian output point
(x, y), the (beam_index, sample_index) it samples from in the raw frame is::

    r           = (y - origo_y) / cos(tilt)
    x_along_surf = x - origo_x - r * sin(tilt)        # x_k - origo_x
    beam_index  = x_along_surf / beam_pitch + (N_beams - 1) / 2
    sample_index = (r - depth_start) / dr

Curved geometry (``geom.linear == 0``)
--------------------------------------
Used for both true sector probes and curvilinear (curved-linear) probes: in
both, beams emanate from a common virtual apex at ``(origo_x, origo_y)``
(typically behind the probe surface), fanning across a total angular aperture
of ``width`` radians, centred on direction ``tilt`` measured from +y. Beam k
is at angle::

    theta_k = tilt + (k - (N_beams - 1) / 2) * dtheta,  dtheta = width/(N_beams-1)

``depth_start``/``depth_end`` are depths measured from the *probe surface*
(not from the apex). The apex sits behind the probe surface at radius
``R_curve = hypot(origo_x, origo_y)``. A sample ``s`` along beam ``k`` is
therefore at radius from the apex ``r = R_curve + depth_start + s * dr``,
so::

    x_phys = origo_x + r * sin(theta_k)
    y_phys = origo_y + r * cos(theta_k)

Inverse map::

    r           = sqrt((x - origo_x)^2 + (y - origo_y)^2)
    theta       = atan2(x - origo_x, y - origo_y)
    beam_index  = (theta - tilt) / dtheta + (N_beams - 1) / 2
    sample_index = (r - R_curve - depth_start) / dr

The valid raw-domain region is ``0 <= beam_index <= N_beams - 1`` AND
``0 <= sample_index <= N_samples - 1``; everything else is outside the
acquisition footprint.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.ndimage import map_coordinates

from .parser import Geometry


@dataclass(frozen=True)
class CartesianGrid:
    """Output grid in physical (metres) coordinates."""
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    width_px: int
    height_px: int

    def meshgrid(self) -> Tuple[np.ndarray, np.ndarray]:
        x = np.linspace(self.x_min, self.x_max, self.width_px)
        y = np.linspace(self.y_min, self.y_max, self.height_px)
        # output convention: rows = y (depth, top-to-bottom), cols = x
        X, Y = np.meshgrid(x, y)
        return X, Y


def _footprint_corners(g: Geometry) -> np.ndarray:
    """Return points on the boundary of one acquisition's physical footprint.

    For a linear (steered) array these are the four corners. For a curved
    (sector / curvilinear) array they are the side-beam endpoints plus a
    sampling of the far arc, so the bounding box correctly covers the
    curved far edge.
    """
    if g.linear:
        half = g.width / 2.0
        sx, cy = np.sin(g.tilt), np.cos(g.tilt)
        out = []
        for r in (g.depth_start, g.depth_end):
            for x_k in (g.origo_x - half, g.origo_x + half):
                out.append((x_k + r * sx, g.origo_y + r * cy))
        return np.asarray(out)

    # curved (sector / curvilinear): beams fan out from the apex (origo) with
    # angular half-width = width/2. depth_start/depth_end are measured from
    # the probe surface (radius R_curve = distance from apex to probe surface),
    # so the radii from the apex span [R_curve + depth_start, R_curve + depth_end].
    # Sample the near and far arcs densely so the bounding box covers the full
    # curved extent.
    R_curve = float(np.hypot(g.origo_x, g.origo_y))
    half = g.width / 2.0
    thetas = g.tilt + np.linspace(-half, half, 64)
    out = []
    for depth in (g.depth_start, g.depth_end):
        r = R_curve + depth
        xs = g.origo_x + r * np.sin(thetas)
        ys = g.origo_y + r * np.cos(thetas)
        out.extend(zip(xs, ys))
    return np.asarray(out)


def common_grid(
    geometries: list[Geometry],
    width_px: int,
    height_px: int,
) -> CartesianGrid:
    """Bounding box covering all acquisition footprints, sized W x H pixels."""
    corners = np.vstack([_footprint_corners(g) for g in geometries])
    x_min, x_max = float(corners[:, 0].min()), float(corners[:, 0].max())
    y_min, y_max = float(corners[:, 1].min()), float(corners[:, 1].max())
    return CartesianGrid(x_min, x_max, y_min, y_max, width_px, height_px)


def fill_height_grid(
    geometries: list[Geometry],
    width_px: int,
    height_px: int,
) -> CartesianGrid:
    """Grid that spans the full natural depth range and crops/extends x to match the
    target pixel aspect (no vertical letterboxing, square pixels in physical space)."""
    corners = np.vstack([_footprint_corners(g) for g in geometries])
    y_min, y_max = float(corners[:, 1].min()), float(corners[:, 1].max())
    x_natural_min = float(corners[:, 0].min())
    x_natural_max = float(corners[:, 0].max())
    x_center = 0.5 * (x_natural_min + x_natural_max)

    phys_height = y_max - y_min
    phys_width = phys_height * (width_px / height_px)
    return CartesianGrid(
        x_center - phys_width / 2.0,
        x_center + phys_width / 2.0,
        y_min,
        y_max,
        width_px,
        height_px,
    )


def _inverse_map(
    g: Geometry, X: np.ndarray, Y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each (x, y) return (beam_idx, sample_idx, in_bounds_mask).

    Branches on ``g.linear``: linear/steered arrays use parallel beams tilted
    off +y; sector arrays use beams fanning from the apex at ``(origo_x,
    origo_y)`` over an angular aperture of ``width`` radians.
    """
    dr = (g.depth_end - g.depth_start) / (g.n_samples - 1)

    if g.linear:
        sx, cy = np.sin(g.tilt), np.cos(g.tilt)
        beam_pitch = g.width / (g.n_beams - 1)
        r = (Y - g.origo_y) / cy
        x_along = X - g.origo_x - r * sx
        beam_idx = x_along / beam_pitch + (g.n_beams - 1) / 2.0
        sample_idx = (r - g.depth_start) / dr
    else:
        # curved (sector/curvilinear): r = distance from apex,
        # theta = angle from +y axis. depth_start/depth_end are depths from
        # the probe surface, so subtract the apex->probe-surface radius before
        # converting to a sample index.
        R_curve = float(np.hypot(g.origo_x, g.origo_y))
        dx = X - g.origo_x
        dy = Y - g.origo_y
        r = np.hypot(dx, dy)
        theta = np.arctan2(dx, dy)
        dtheta = g.width / (g.n_beams - 1)
        beam_idx = (theta - g.tilt) / dtheta + (g.n_beams - 1) / 2.0
        sample_idx = (r - R_curve - g.depth_start) / dr

    mask = (
        (beam_idx >= 0) & (beam_idx <= g.n_beams - 1) &
        (sample_idx >= 0) & (sample_idx <= g.n_samples - 1)
    )
    return beam_idx, sample_idx, mask


def scan_convert_frame(
    frame: np.ndarray,         # (n_beams, n_samples), uint8
    g: Geometry,
    grid: CartesianGrid,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample one raw frame onto the Cartesian grid.

    Returns (image, mask):
      image: float32, (H, W), 0 outside the footprint
      mask:  bool,    (H, W), True where the output pixel is inside the footprint
    """
    X, Y = grid.meshgrid()
    beam_idx, sample_idx, mask = _inverse_map(g, X, Y)

    coords = np.stack([beam_idx, sample_idx], axis=0)  # shape (2, H, W)
    image = map_coordinates(
        frame.astype(np.float32, copy=False),
        coords,
        order=1,
        mode="constant",
        cval=0.0,
        prefilter=False,
    )
    image[~mask] = 0.0
    return image, mask
