"""Lygos package.

Lygos retrieves, visualizes, and processes TESS and Roman images. It also synthesizes
ULTRASAT image time series. TESS cutouts come from TESSCut and full-frame images from
the public MAST bucket. Roman images come from the public OpenUniverse 2024 simulation.
Every retrieval returns an :class:`ImageStack`, which supports background subtraction,
difference imaging, aperture photometry, and animation. The image-based TESS photometry
pipeline remains available as :func:`init`.
"""

from .imagestack import ImageStack
from .lenses import (LensCutout, annular_lens_features, annular_lens_score, fit_lens_cutout, iter_lens_cutouts, plan_lens_tiles,
                     render_lens_image, search_roman_lenses, simulate_roman_lens, simulate_roman_field,
                     simulate_roman_exposure, draw_roman_population, detect_roman_sources,
                     explore_cutout_designs, iter_planned_cutouts, plan_source_cutouts, recommend_lens_tiling)
from .main import init
from .paths import get_cache_path, get_data_path, get_repository_path, get_visuals_path
from .rubin import (align_rubin_bands, draw_rubin_rgb, make_rubin_rgb, read_rubin_coadd,
                    verify_rubin_registration)
from .roman import (find_roman_images, get_roman_cutout, list_roman_images, load_roman_pointings,
                    read_roman_fits, read_roman_image)
from .tess import (get_tess_cutout, get_tess_ffi, get_tess_ffi_cutout, list_tess_ffis, read_tess_cutout,
                   plot_tess_sky_coverage, resolve_coordinate, tess_sectors)
from .visualization import (animate_stack, image_normalization, plot_image, plot_light_curve, plot_mosaic,
                            animate_cutout_designs, animate_lens_cutouts, plot_cutout_designs,
                            visualize_lens_search, visualize_lens_tiling)
from .variability import compute_variability_products, plot_variability_summary

__all__ = [
    "ImageStack",
    "LensCutout",
    "annular_lens_score",
    "annular_lens_features",
    "fit_lens_cutout",
    "iter_lens_cutouts",
    "plan_lens_tiles",
    "render_lens_image",
    "simulate_roman_lens",
    "simulate_roman_field",
    "simulate_roman_exposure",
    "draw_roman_population",
    "detect_roman_sources",
    "explore_cutout_designs",
    "iter_planned_cutouts",
    "plan_source_cutouts",
    "recommend_lens_tiling",
    "animate_cutout_designs",
    "animate_lens_cutouts",
    "plot_cutout_designs",
    "search_roman_lenses",
    "read_roman_fits",
    "animate_stack",
    "align_rubin_bands",
    "compute_variability_products",
    "draw_rubin_rgb",
    "find_roman_images",
    "get_cache_path",
    "get_data_path",
    "get_repository_path",
    "get_roman_cutout",
    "get_tess_cutout",
    "get_tess_ffi",
    "get_tess_ffi_cutout",
    "get_visuals_path",
    "image_normalization",
    "init",
    "list_roman_images",
    "list_tess_ffis",
    "make_rubin_rgb",
    "load_roman_pointings",
    "plot_image",
    "plot_light_curve",
    "plot_mosaic",
    "plot_tess_sky_coverage",
    "plot_variability_summary",
    "read_roman_image",
    "read_tess_cutout",
    "read_rubin_coadd",
    "resolve_coordinate",
    "tess_sectors",
    "verify_rubin_registration",
    "visualize_lens_search",
    "visualize_lens_tiling",
]
