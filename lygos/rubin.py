"""Load, register, colorize, and plot static Rubin coadd images."""

from __future__ import annotations

import builtins
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.visualization import make_lupton_rgb
from astropy.wcs import WCS
from scipy.ndimage import map_coordinates


def read_rubin_coadd(path: str | Path) -> tuple[np.ndarray, WCS]:
    """Read the first 2D image and its WCS from a Rubin coadd FITS file."""
    path = Path(path)
    builtins.print(f"Reading from {path}...")
    with fits.open(path, memmap=True) as hdus:
        hdu = next(item for item in hdus if item.data is not None and item.data.ndim == 2)
        return np.array(hdu.data, dtype=float, copy=True), WCS(hdu.header)


def verify_rubin_registration(
    reference_wcs: WCS,
    other_wcs: WCS,
    shape: tuple[int, int],
    tolerance_pixels: float = 0.01,  # [pixel]
) -> float:
    """Check that two coadd WCSs align at their corners and center."""
    ny, nx = shape
    points = np.array([[0, 0], [nx - 1, 0], [0, ny - 1], [nx - 1, ny - 1],
                       [(nx - 1) / 2, (ny - 1) / 2]])
    sky = reference_wcs.all_pix2world(points, 0)
    other_pixels = other_wcs.all_world2pix(sky, 0)
    error = np.max(np.abs(other_pixels - points))
    if not np.isfinite(error) or error > tolerance_pixels:
        raise ValueError(f"Coadd bands are not registered: maximum offset is {error:.4g} pixel.")
    return float(error)


def align_rubin_bands(
    images: dict[str, np.ndarray],
    wcs_by_band: dict[str, WCS],
    reference_band: str,
) -> dict[str, np.ndarray]:
    """Bilinearly resample Rubin bands onto the reference band's pixel grid."""
    if reference_band not in images or reference_band not in wcs_by_band:
        raise ValueError("reference_band must be present in both images and wcs_by_band")
    reference = np.asarray(images[reference_band], dtype=float)
    if reference.ndim != 2 or not reference.size:
        raise ValueError("Reference coadd must be a nonempty 2D image")
    ny, nx = reference.shape
    x_grid, y_grid = np.meshgrid(np.arange(nx), np.arange(ny))
    reference_pixels = np.column_stack((x_grid.ravel(), y_grid.ravel()))
    sky = wcs_by_band[reference_band].all_pix2world(reference_pixels, 0)
    aligned = {reference_band: reference}
    for band, image in images.items():
        if band == reference_band:
            continue
        if band not in wcs_by_band:
            raise ValueError(f"Missing WCS for Rubin band {band!r}")
        image = np.asarray(image, dtype=float)
        if image.ndim != 2 or not image.size:
            raise ValueError(f"Rubin band {band!r} must be a nonempty 2D image")
        source_pixels = wcs_by_band[band].all_world2pix(sky, 0)
        sampled = map_coordinates(image, (source_pixels[:, 1], source_pixels[:, 0]),
                                  order=1, mode="constant", cval=np.nan, prefilter=False)
        aligned[band] = sampled.reshape(reference.shape)
    return aligned


def make_rubin_rgb(red: np.ndarray, green: np.ndarray, blue: np.ndarray, *,
                   quantile: float = 99.7, softening: float = 8.0) -> tuple[np.ndarray, float]:
    """Create a finite Lupton RGB image from three aligned Rubin bands."""
    arrays = [np.asarray(image, dtype=float) for image in (red, green, blue)]
    if arrays[0].ndim != 2 or any(image.shape != arrays[0].shape for image in arrays):
        raise ValueError("RGB channels must be aligned 2D arrays with the same shape.")
    if not 0.0 < quantile <= 100.0 or not np.isfinite(softening) or softening <= 0.0:
        raise ValueError("quantile must be in (0, 100] and softening must be finite and positive")
    valid = np.logical_and.reduce([np.isfinite(image) for image in arrays])
    if not np.any(valid):
        raise ValueError("RGB channels contain no common finite pixels.")
    clipped = [np.maximum(np.where(valid, image, 0.0), 0.0) for image in arrays]
    intensity = np.mean(np.stack(clipped), axis=0)
    stretch = float(np.percentile(intensity[valid], quantile))
    if not np.isfinite(stretch) or stretch <= 0.0:
        raise ValueError("RGB channels have no positive finite intensity.")
    with np.errstate(divide="ignore", invalid="ignore"):
        rgb = make_lupton_rgb(*clipped, minimum=0.0, stretch=stretch, Q=softening)
    return rgb, stretch


def draw_rubin_rgb(axis, rgb: np.ndarray, *, title: str,
                   center: tuple[float, float] | None = None):
    """Draw an RGB composite without changing the caller's figure layout."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or not rgb.shape[0] or not rgb.shape[1]:
        raise ValueError("rgb must have shape (rows, columns, 3)")
    shown = axis.imshow(rgb, origin="lower", interpolation="nearest")
    axis.set_xlim(-0.5, rgb.shape[1] - 0.5)
    axis.set_ylim(-0.5, rgb.shape[0] - 0.5)
    axis.set_axis_off()
    axis.set_aspect("equal")
    axis.text(0.02, 0.98, title, transform=axis.transAxes, ha="left", va="top", color="white",
              bbox=dict(facecolor="black", alpha=0.65, edgecolor="none", pad=4))
    if center is not None:
        axis.scatter(*center, marker="+", s=100, linewidths=1.5, color="white", zorder=3)
    return shown