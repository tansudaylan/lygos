"""Visualize image stacks: single images, frame mosaics, light curves, and time-series animations.

All functions accept an :class:`~lygos.imagestack.ImageStack` from any mission. Images use an
arcsinh, logarithmic, square-root, or linear stretch between robust percentiles shared by all
frames, so brightness changes between frames are real and not an artifact of rescaling.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.visualization import (AsinhStretch, ImageNormalize, LinearStretch, LogStretch, PercentileInterval,
                                   SqrtStretch)
from tdpy.plotting import figure_to_frame, plot_background_colors, save_figure, themed_plot, visual_theme_path, write_animation

from .imagestack import ImageStack

STRETCHES = {"asinh": AsinhStretch, "log": LogStretch, "sqrt": SqrtStretch, "linear": LinearStretch}


@themed_plot
def visualize_lens_tiling(stack, path, *, size=65, margin=None, focus=None, max_frames=18,
                           duration_ms=350, typefileplot='png', typeplotback=None):
    """Compare seam losses and protected overlap on an actual detector image.

    Show the full FFI, two fixed sky subregions, and a center-coverage map.
    Successive batches add rectangular windows and their protected interiors;
    no source-like marker moves and sky pixels never shift between frames.
    The baseline has nominally non-overlapping windows; the protected plan
    preserves ``margin`` pixels around all interior centers. The focus is
    snapped to a nearby baseline seam to expose the failure rather than choose
    a favorable tile center. Returns both plans, cumulative coverage counts,
    a PNG/PDF overview and a looping GIF. Legacy probe arrays are retained as
    geometric samples only; they no longer describe animation frames.
    """
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch, Rectangle
    from .lenses import plan_lens_tiles

    if len(stack) != 1:
        raise ValueError('Provide a single detector exposure')
    if (isinstance(max_frames, (bool, np.bool_)) or not isinstance(max_frames, (int, np.integer))
            or max_frames < 2 or not np.isfinite(duration_ms) or duration_ms < 1):
        raise ValueError('Require integer max_frames >= 2 and positive duration_ms')
    if typefileplot not in ('png', 'pdf'):
        raise ValueError("typefileplot must be 'png' or 'pdf'")
    plan = plan_lens_tiles(stack.shape[1:], size, margin=margin)
    baseline = plan_lens_tiles(stack.shape[1:], size, overlap=0)
    margin = plan.meta['margin']
    height, width = stack.shape[1:]
    focus = np.asarray((width / 2, height / 2) if focus is None else focus, dtype=float)
    if focus.shape != (2,) or not np.isfinite(focus).all() or not (0 <= focus[0] < width and 0 <= focus[1] < height):
        raise ValueError('focus must be a finite (column, row) position inside the detector')
    seam = []
    for axis, coordinate in zip(('column', 'row'), focus):
        starts = np.unique(baseline[axis])
        seam.append(float(starts[np.argmin(np.abs(starts - coordinate))]))
    offsets = np.linspace(-0.45 * size, 0.45 * size, max_frames)
    probes = np.rint(np.asarray(seam)[None, :] + offsets[:, None]).astype(int)
    probes[:, 0] = np.clip(probes[:, 0], margin, width - margin - 1)
    probes[:, 1] = np.clip(probes[:, 1], margin, height - margin - 1)
    radius = 2 * size  # [pixel]
    left, right = max(0, int(seam[0]) - radius), min(width, int(seam[0]) + radius)
    bottom, top = max(0, int(seam[1]) - radius), min(height, int(seam[1]) + radius)
    region = stack.flux[0, bottom:top, left:right]
    region_norm = image_normalization(region)
    stride = max(1, int(np.ceil(max(height, width) / 700)))
    backdrop = stack.flux[0, ::stride, ::stride]
    pixel_flags = stack.metadata.get('pixel_quality')
    if pixel_flags is not None:
        pixel_flags = np.asarray(pixel_flags).reshape(stack.shape[1:])
        backdrop = np.ma.array(backdrop, mask=pixel_flags[::stride, ::stride] != 0)
    backdrop_norm = image_normalization(np.ma.masked_invalid(backdrop).compressed())

    def choose(tiles, point):
        good = ((tiles['column'] + margin <= point[0]) & (point[0] < tiles['column'] + size - margin)
                & (tiles['row'] + margin <= point[1]) & (point[1] < tiles['row'] + size - margin))
        distance = (tiles['column'] + (size - 1) / 2 - point[0])**2 + (
            tiles['row'] + (size - 1) / 2 - point[1])**2
        index = int(np.argmin(np.where(good, distance, np.inf))) if good.any() else int(np.argmin(distance))
        return index, bool(good.any())

    old_choices = [choose(baseline, point) for point in probes]
    new_choices = [choose(plan, point) for point in probes]
    font_size = plt.rcParams['font.size']
    local_indices = np.flatnonzero((plan['column'] < right) & (plan['column'] + size > left)
                                  & (plan['row'] < top) & (plan['row'] + size > bottom))
    local_baseline = baseline[(baseline['column'] < right) & (baseline['column'] + size > left)
                              & (baseline['row'] < top) & (baseline['row'] + size > bottom)]

    def cover(tiles):
        covered = np.zeros(region.shape, dtype=bool)
        for tile in tiles:
            low_column, high_column = max(left, tile['column'] + margin), min(right, tile['column'] + size - margin)
            low_row, high_row = max(bottom, tile['row'] + margin), min(top, tile['row'] + size - margin)
            if low_column < high_column and low_row < high_row:
                covered[low_row - bottom:high_row - bottom, low_column - left:high_column - left] = True
        return covered

    baseline_coverage = cover(local_baseline)
    region_rows, region_columns = np.indices(region.shape)
    eligible = ((region_columns + left >= margin) & (region_columns + left < width - margin)
                & (region_rows + bottom >= margin) & (region_rows + bottom < height - margin))
    frame_counts = np.ceil(np.linspace(1 / max_frames, 1, max_frames) * len(local_indices)).astype(int)

    def draw(index):
        completed = int(frame_counts[index])
        shown_tiles = plan[local_indices[:completed]]
        coverage = cover(shown_tiles)
        figure, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=100, layout='constrained')
        full, old_axis, new_axis, coverage_axis = axes.flat
        full.imshow(backdrop, origin='lower', cmap='gray', norm=backdrop_norm,
                    extent=(-0.5, width - 0.5, -0.5, height - 0.5))
        full.add_patch(Rectangle((left - 0.5, bottom - 0.5), right - left, top - bottom,
                                 edgecolor='#00A6A6', facecolor='none', linewidth=1.5))
        full.set_title(f'Full detector {width} by {height} pixels\nOutlined region enlarged at right', fontsize=font_size)
        artist = None
        for axis, tiles, covered, title in ((old_axis, local_baseline, baseline_coverage, 'Fixed sky, insufficient overlap'),
                                            (new_axis, shown_tiles, coverage, 'Fixed sky, protected windows added')):
            artist = axis.imshow(region, origin='lower', cmap='gray', norm=region_norm,
                        extent=(left - 0.5, right - 0.5, bottom - 0.5, top - 0.5))
            axis.imshow(np.ma.masked_where(~covered, np.ones(region.shape)), origin='lower',
                        cmap=ListedColormap(['#00B894']), alpha=0.25, vmin=0, vmax=1,
                        extent=(left - 0.5, right - 0.5, bottom - 0.5, top - 0.5))
            for tile in tiles:
                axis.add_patch(Rectangle((tile['column'] - 0.5, tile['row'] - 0.5), size, size,
                                         edgecolor='#888888', facecolor='none', linewidth=0.4))
            axis.set(xlim=(left - 0.5, right - 0.5), ylim=(bottom - 0.5, top - 0.5))
            axis.set_title(f'{title}\nSafe interiors cover {np.sum(covered & eligible)}/{np.sum(eligible)} eligible pixels',
                           fontsize=font_size)
        active = shown_tiles[-1]
        new_axis.add_patch(Rectangle((active['column'] - 0.5, active['row'] - 0.5), size, size,
                                     edgecolor='#C23664', facecolor='none', linewidth=2))
        state = np.where(eligible, coverage.astype(int), 2)
        coverage_axis.imshow(state, origin='lower', interpolation='nearest', vmin=0, vmax=2,
                              cmap=ListedColormap(['#E99AA4', '#00B894', '#BBBBBB']),
                              extent=(left - 0.5, right - 0.5, bottom - 0.5, top - 0.5))
        coverage_axis.set_title(f'Geometric center coverage, no sky image\n{completed}/{len(local_indices)} local windows added',
                                fontsize=font_size)
        coverage_axis.legend(handles=[Patch(color=color, label=label) for color, label in
                                       [('#00B894', 'Covered'), ('#E99AA4', 'Not yet covered'),
                                        ('#BBBBBB', 'Detector-edge exclusion')]],
                              loc='upper right', fancybox=True, framealpha=1, fontsize=font_size)
        for axis in axes.flat:
            axis.set(xlabel='Detector column [pixel]', ylabel='Detector row [pixel]')
            axis.grid(False)
        figure.colorbar(artist, ax=[old_axis, new_axis, coverage_axis], location='bottom', shrink=0.75,
                        label=f'Pixel value [{stack.unit}]' if stack.unit else 'Pixel value')
        figure.suptitle(f'{stack.label or "Detector image"}\nAdding cutout windows on a fixed exposure '
                   f'({index + 1}/{max_frames})', fontsize=font_size)
        figure.canvas.draw()
        return figure

    summary_index = max_frames - 1
    summary = save_figure(draw(summary_index), visual_theme_path(str(path) + '_overview', typeplotback),
                           typefileplot, typeplotback, close_figure=True, font_size=font_size)
    frames = [figure_to_frame(draw(index), typeplotback=typeplotback) for index in range(max_frames)]
    animation = write_animation(frames, visual_theme_path(str(path) + '_animation', typeplotback),
                                 duration_ms=duration_ms, typeplotback=typeplotback)
    coverage_counts = [int(np.sum(cover(plan[local_indices[:count]]) & eligible)) for count in frame_counts]
    return {'figure': Path(summary), 'animation': Path(animation), 'plan': plan, 'baseline': baseline,
            'probe_centers': probes, 'baseline_safe': [choice[1] for choice in old_choices],
            'protected_safe': [choice[1] for choice in new_choices],
            'frame_window_counts': frame_counts.tolist(), 'frame_covered_pixels': coverage_counts,
            'eligible_pixels': int(np.sum(eligible)), 'animation_style': 'fixed_sky_cumulative_windows'}


def image_normalization(images, stretch: str = "asinh", percentile: float = 99.5, symmetric: bool = False):
    """Return one Matplotlib normalization shared by all ``images``.

    With ``symmetric`` the limits are centered on zero, which suits difference images.
    """
    if stretch not in STRETCHES:
        raise ValueError(f"stretch must be one of {tuple(STRETCHES)}")
    values = np.asarray(images, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("images contain no finite pixels")
    if symmetric:
        limit = float(np.percentile(np.abs(values), percentile))
        return ImageNormalize(vmin=-limit, vmax=limit, stretch=LinearStretch())
    vmin, vmax = PercentileInterval(percentile).get_limits(values)
    return ImageNormalize(vmin=vmin, vmax=vmax, stretch=STRETCHES[stretch]())


def _time_label(stack: ImageStack) -> str:
    return f"Time [{stack.time_format}, day]" if stack.time_format else "Time [day]"


def _good_light_curve_frames(quality, flux):
    return (quality == 0) & np.isfinite(flux)


def _draw_image(axis, image, norm, stack, cmap, aperture=None, markers=None, colorbar=True, figure=None,
                colorbar_label=None):
    shown = axis.imshow(image, origin="lower", cmap=cmap, norm=norm, interpolation="nearest")
    if aperture is not None:
        axis.contour(np.asarray(aperture, dtype=float), levels=[0.5], colors="#00A3E0", linewidths=1.2)
    for label, (column, row) in (markers or {}).items():
        axis.scatter(column, row, marker="+", s=120, color="#FFD100", linewidths=1.5, label=label)
    if markers:
        axis.legend(loc="upper right", fontsize=8, fancybox=True, framealpha=1.0)
    if colorbar and figure is not None:
        figure.colorbar(shown, ax=axis, shrink=0.85, label=colorbar_label or f"Flux [{stack.unit}]")
    axis.grid(False)
    return shown


def _label_sky_axes(axis):
    """Label world coordinates, which may run along either pixel axis for a rotated detector."""
    axis.coords[0].set_axislabel("Right ascension")
    axis.coords[1].set_axislabel("Declination")


def _new_axes(stack: ImageStack, sky: bool, figsize=(5.4, 4.6)):
    figure = plt.figure(figsize=figsize)
    if sky and stack.wcs is not None:
        axis = figure.add_subplot(111, projection=stack.wcs)
        _label_sky_axes(axis)
    else:
        axis = figure.add_subplot(111)
        axis.set_xlabel("Column [pixel]")
        axis.set_ylabel("Row [pixel]")
    return figure, axis


@themed_plot
def plot_image(stack: ImageStack, path, frame: int | str = "median", stretch: str = "asinh", cmap: str = "magma",
               aperture=None, markers=None, sky: bool = True, title: str | None = None,
               typefileplot: str = "png", typeplotback: str | None = None) -> str:
    """Plot one frame (an index), the ``"median"`` image, or the ``"variability"`` map of a stack.

    ``aperture`` is a Boolean mask outlined in blue and ``markers`` maps legend labels to
    (column, row) positions. With ``sky`` the axes show right ascension and declination.
    """
    if frame == "median":
        image, default_title = stack.median_image(), f"{stack.label}, median of {len(stack)} frames"
    elif frame == "variability":
        image, default_title = stack.variability_map(), f"{stack.label}, variability"
    else:
        image = stack.flux[frame]
        default_title = f"{stack.label}, {stack.time_format} {stack.time[frame]:.3f}"
    figure, axis = _new_axes(stack, sky)
    label = ("Scatter / median error" if stack.error is not None else "Scatter / typical pixel scatter") \
        if frame == "variability" else None
    _draw_image(axis, image, image_normalization(image, stretch), stack, cmap, aperture, markers, figure=figure,
                colorbar_label=label)
    axis.set_title(title or default_title, fontsize=10)
    return save_figure(figure, visual_theme_path(path, typeplotback), typefileplot, typeplotback, close_figure=True)


@themed_plot
def plot_mosaic(stack: ImageStack, path, number: int = 12, columns: int = 4, stretch: str = "asinh",
                cmap: str = "magma", difference: bool = False, typefileplot: str = "png",
                typeplotback: str | None = None) -> str:
    """Plot ``number`` evenly spaced frames in a grid on one shared intensity scale.

    With ``difference`` each frame has the median image removed, on a symmetric scale.
    """
    shown = stack.difference() if difference else stack
    indices = np.unique(np.linspace(0, len(shown) - 1, min(number, len(shown))).astype(int))
    rows = int(np.ceil(indices.size / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(2.3 * columns, 2.3 * rows + 0.4), squeeze=False,
                                constrained_layout=True)
    norm = image_normalization(shown.flux[indices], stretch, symmetric=difference)
    cmap = "RdBu_r" if difference else cmap
    for axis, index in zip(axes.flat, indices):
        image = axis.imshow(shown.flux[index], origin="lower", cmap=cmap, norm=norm, interpolation="nearest")
        axis.set_title(f"{shown.time[index]:.2f}", fontsize=8)
        axis.set_xticks([])
        axis.set_yticks([])
    for axis in axes.flat[indices.size:]:
        axis.set_visible(False)
    figure.colorbar(image, ax=axes, shrink=0.8, label=f"{'Difference flux' if difference else 'Flux'} [{stack.unit}]")
    figure.suptitle(f"{stack.label}, frame titles give {_time_label(stack)}", fontsize=10)
    return save_figure(figure, visual_theme_path(path, typeplotback), typefileplot, typeplotback, close_figure=True)


@themed_plot
def plot_light_curve(light_curve: dict, path, title: str = "", normalize: bool = True,
                     typefileplot: str = "png", typeplotback: str | None = None) -> str:
    """Plot an aperture light curve from :meth:`ImageStack.aperture_photometry`, marking flagged frames."""
    time, flux, error = light_curve["time"], np.asarray(light_curve["flux"], float), light_curve["flux_error"]
    good = _good_light_curve_frames(light_curve["quality"], flux)
    scale = np.nanmedian(flux[good]) if normalize else 1.0
    foreground = plt.rcParams['text.color'] if typeplotback is None else plot_background_colors(typeplotback)[1]
    figure, axis = plt.subplots(figsize=(7.0, 3.0))
    axis.errorbar(time[good], flux[good] / scale, yerr=np.asarray(error)[good] / scale, fmt=".", ms=3, lw=0.5,
                  color=foreground, ecolor="0.6", label="Good frames")
    if (~good).any():
        axis.plot(time[~good], flux[~good] / scale, "x", color="#A51C30", ms=4, label="Flagged frames")
    axis.set_xlabel(f"Time [{light_curve.get('time_format') or 'day'}, day]")
    axis.set_ylabel("Relative flux" if normalize else f"Flux [{light_curve.get('unit', '')} pixel]")
    axis.set_title(title, fontsize=10)
    axis.legend(loc="best", fontsize=8, fancybox=True, framealpha=1.0)
    axis.grid(False)
    return save_figure(figure, visual_theme_path(path, typeplotback), typefileplot, typeplotback, close_figure=True)


@themed_plot
def animate_stack(stack: ImageStack, path, stretch: str = "asinh", cmap: str = "magma", aperture=None,
                  light_curve: dict | None = None, difference: bool = False, max_frames: int = 120,
                  duration_ms: int = 150, sky: bool = False, title: str | None = None,
                  typeplotback: str | None = None) -> Path:
    """Write a GIF animation of a stack, one frame per image, on one shared intensity scale.

    With ``light_curve`` (from :meth:`ImageStack.aperture_photometry`) a lower panel shows the
    light curve with the current frame marked. With ``difference`` each frame has the median
    image removed, so only changing sources remain. At most ``max_frames`` evenly spaced frames
    are rendered.
    """
    shown = stack.difference() if difference else stack
    indices = np.unique(np.linspace(0, len(shown) - 1, min(max_frames, len(shown))).astype(int))
    norm = image_normalization(shown.flux[indices], stretch, symmetric=difference)
    cmap = "RdBu_r" if difference else cmap
    if light_curve is not None:
        flux = np.asarray(light_curve["flux"], dtype=float)
        good = _good_light_curve_frames(np.asarray(light_curve["quality"]), flux)
        scale = np.nanmedian(flux[good])
    frames = []
    for index in indices:
        # 100 dpi frames keep animations of a hundred frames to a few megabytes
        figure = plt.figure(figsize=(5.4, 6.6 if light_curve is not None else 4.8), dpi=100)
        grid = figure.add_gridspec(2 if light_curve is not None else 1, 1,
                                   height_ratios=[3.2, 1.3] if light_curve is not None else [1])
        projection = stack.wcs if sky and stack.wcs is not None else None
        axis = figure.add_subplot(grid[0], projection=projection)
        _draw_image(axis, shown.flux[index], norm, stack, cmap, aperture, figure=figure,
                    colorbar_label=f"{'Difference flux' if difference else 'Flux'} [{stack.unit}]")
        axis.set_title(f"{title or stack.label}\n{stack.time_format} {shown.time[index]:.3f} "
                       f"({index + 1}/{len(shown)})", fontsize=9)
        if projection is None:
            axis.set_xlabel("Column [pixel]")
            axis.set_ylabel("Row [pixel]")
        else:
            _label_sky_axes(axis)
        if light_curve is not None:
            curve = figure.add_subplot(grid[1])
            curve.plot(light_curve["time"][good], flux[good] / scale, ".", ms=2, color="0.5")
            curve.plot(light_curve["time"][index], flux[index] / scale, "o", ms=6, color="#A51C30")
            curve.set_xlabel(_time_label(stack))
            curve.set_ylabel("Relative flux")
            curve.grid(False)
        figure.tight_layout()
        frames.append(figure_to_frame(figure, typeplotback=typeplotback))
    return write_animation(frames, visual_theme_path(path, typeplotback), duration_ms=duration_ms, typeplotback=typeplotback)


@themed_plot
def visualize_lens_search(stack, result, path, *, max_cutouts=12, duration_ms=800,
                          typefileplot='png', typeplotback=None):
    """Save a detector/classification/model overview and a looping workflow GIF.

    Replays stored search results, not optimizer iterations. Each sampled tile
    is shown during extraction and classification, followed by its actual
    unlensed and lens fits when present. Unusable pixels are masked. Model
    panels without a fit explain its status rather than inventing a model.
    Candidates are sampled first; remaining slots sample the detector catalog.
    At most four frames per sampled tile are held in memory. The detector
    backdrop is downsampled for display only, never for classification or fits.
    ``typefileplot`` selects PNG (300 dpi) or PDF; the animation is always GIF.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    from .lenses import iter_lens_cutouts

    if (isinstance(max_cutouts, (bool, np.bool_)) or not isinstance(max_cutouts, (int, np.integer))
            or max_cutouts < 1 or not np.isfinite(duration_ms) or duration_ms < 1):
        raise ValueError('max_cutouts must be a positive integer and duration_ms must be positive')
    if typefileplot not in ('png', 'pdf'):
        raise ValueError("typefileplot must be 'png' or 'pdf'")
    catalog, models = result['catalog'], result['models']
    if not len(catalog):
        raise ValueError('The search catalog must contain at least one cutout')
    size, overlap = catalog.meta['size'], catalog.meta['overlap']
    candidates = np.flatnonzero(catalog['classification'] == 'lens_candidate')
    candidates = candidates[np.argsort(-np.asarray(catalog['score'])[candidates], kind='stable')]
    sampled = list(candidates[:max_cutouts])
    remaining = np.setdiff1d(np.arange(len(catalog)), sampled)
    count = min(max_cutouts - len(sampled), len(remaining))
    if count:
        sampled.extend(remaining[np.linspace(0, len(remaining) - 1, count).astype(int)])
    sampled = sorted(sampled)
    tiles = {}
    for index, tile in enumerate(iter_lens_cutouts(stack, size, overlap, margin=catalog.meta.get('margin'))):
        if index in sampled:
            record = catalog[index]
            if tile.origin != (record['column'], record['row']):
                raise ValueError('Search catalog origins do not match the input image')
            tiles[index] = tile
        if len(tiles) == len(sampled):
            break
    if len(tiles) != len(sampled):
        raise ValueError('Search catalog does not match the input image')
    colors = {'lens_candidate': '#007F73', 'non_lens': '#B3364A', 'unusable': '#777777'}
    labels = {'lens_candidate': 'Lens candidate', 'non_lens': 'Not selected', 'unusable': 'Unusable'}
    height, width = stack.shape[1:]
    stride = max(1, int(np.ceil(max(height, width) / 700)))
    backdrop = stack.flux[0, ::stride, ::stride]
    backdrop_norm = image_normalization(backdrop)
    font_size = plt.rcParams['font.size']

    def draw(index, stage):
        tile, record = tiles[index], catalog[index]
        identifier = int(record['cutout_id'])
        fit = models.get(identifier)
        figure = plt.figure(figsize=(13, 7), dpi=100, layout='constrained')
        grid = figure.add_gridspec(2, 5, width_ratios=(1.4, 1, 0.045, 1, 0.045))
        detector = figure.add_subplot(grid[:, 0])
        data_axis = figure.add_subplot(grid[0, 1])
        data_colorbar = figure.add_subplot(grid[0, 2])
        model_axis = figure.add_subplot(grid[0, 3], sharex=data_axis, sharey=data_axis)
        scores = figure.add_subplot(grid[1, 1:3])
        residual_axis = figure.add_subplot(grid[1, 3], sharex=data_axis, sharey=data_axis)
        residual_colorbar = figure.add_subplot(grid[1, 4])
        detector.imshow(backdrop, origin='lower', cmap='gray', norm=backdrop_norm,
                        extent=(-0.5, width - 0.5, -0.5, height - 0.5))
        for sampled_index in sampled:
            other = catalog[sampled_index]
            detector.add_patch(Rectangle((other['column'] - 0.5, other['row'] - 0.5), size, size,
                                         fill=False, edgecolor=colors[str(other['classification'])],
                                         linewidth=2.5 if sampled_index == index else 0.8,
                                         alpha=1 if sampled_index == index else 0.6))
        detector.set(title=f'Detector and {len(sampled)} sampled tiles', xlabel='Column [pixel]', ylabel='Row [pixel]')
        if 'candidate_column' in catalog.colnames and np.isfinite(record['candidate_column']):
            detector.plot(record['candidate_column'], record['candidate_row'], '+', color='#00A6A6', markersize=8)
        detector.legend(handles=[Line2D([], [], color=colors[key], label=labels[key]) for key in colors],
                        loc='upper center', bbox_to_anchor=(0.5, -0.12), fancybox=True, framealpha=1,
                        fontsize=font_size)
        visible = np.isfinite(catalog['score'])
        for classification, color in colors.items():
            subset = visible & (catalog['classification'] == classification)
            scores.scatter(np.asarray(catalog['cutout_id'])[subset], np.asarray(catalog['score'])[subset],
                           s=16, color=color)
        if 'representative' in catalog.colnames:
            representative = np.asarray(catalog['representative'])
            scores.scatter(np.asarray(catalog['cutout_id'])[representative], np.asarray(catalog['score'])[representative],
                           marker='D', s=32, facecolors='none', edgecolors='#007F73')
        scores.axhline(catalog.meta['threshold'], color='black', linestyle='--', linewidth=1)
        if np.isfinite(record['score']):
            scores.scatter([identifier], [record['score']], s=95, facecolors='none', edgecolors='black')
        scores.set(xlabel='Cutout ID', ylabel='Classifier score', yscale='symlog',
                   title=f"Selection threshold {catalog.meta['threshold']:g}")
        data = np.ma.array(tile.stack.flux[0], mask=~tile.valid)
        norm = image_normalization(data.compressed()) if tile.valid.any() else backdrop_norm
        artist = data_axis.imshow(data, origin='lower', cmap='gray', norm=norm)
        classification = labels[str(record['classification'])]
        title = 'Extracted cutout' if stage == 'cutout' else f'{classification}, score {record["score"]:.2g}'
        data_axis.set_title(f'Tile {identifier}\n{title}', fontsize=font_size)
        if 'candidate_column' in catalog.colnames and np.isfinite(record['candidate_column']):
            data_axis.plot(record['candidate_column'] - record['column'], record['candidate_row'] - record['row'],
                           '+', color='#00A6A6', markersize=8)
        unit = f'Pixel value [{stack.unit}]' if stack.unit else 'Pixel value'
        figure.colorbar(artist, cax=data_colorbar, label=unit)
        if fit is not None and stage in ('unlensed', 'lens'):
            piece = fit[stage]
            model_axis.imshow(np.ma.array(piece['model'], mask=~tile.valid), origin='lower', cmap='gray', norm=norm)
            model_axis.set_title('Unlensed comparison' if stage == 'unlensed' else 'SIS lens fit', fontsize=font_size)
            residual = np.ma.array(piece['residual'], mask=~tile.valid)
            bound = max(float(np.percentile(np.abs(residual.compressed()), 99)), np.finfo(float).eps)
            artist = residual_axis.imshow(residual, origin='lower', cmap='RdBu_r', vmin=-bound, vmax=bound)
            residual_axis.set_title(f'Data minus model\nChi-square {piece["chi2"]:.3g}', fontsize=font_size)
            figure.colorbar(artist, cax=residual_colorbar, label=unit)
        else:
            residual_colorbar.set_axis_off()
            message = ('Awaiting classification' if stage == 'cutout' else
                       ('Model shown in following frames' if fit is not None else f'Fit {record["fit_status"]}'))
            for axis in (model_axis, residual_axis):
                axis.text(0.5, 0.5, message, ha='center', va='center', transform=axis.transAxes,
                          fontsize=font_size, wrap=True)
                axis.set_xlim(-0.5, size - 0.5)
                axis.set_ylim(-0.5, size - 0.5)
        for axis in (data_axis, model_axis, residual_axis):
            axis.set(xlabel='Column [pixel]', ylabel='Row [pixel]')
        for axis in (detector, data_axis, model_axis, scores, residual_axis):
            axis.grid(False)
            axis.title.set_fontsize(font_size)
        figure.suptitle(f'{stack.label or "Detector lens search"}\nTile {identifier}, {stage} '
                       f'(stored-result replay)', fontsize=font_size)
        figure.canvas.draw()
        return figure

    base = Path(path)
    modeled = [index for index in sampled if int(catalog[index]['cutout_id']) in models]
    summary_index = max(modeled, key=lambda index: catalog[index]['score']) if modeled else sampled[0]
    stage = 'lens' if int(catalog[summary_index]['cutout_id']) in models else 'classification'
    summary = save_figure(draw(summary_index, stage), visual_theme_path(str(base) + '_overview', typeplotback),
                           typefileplot, typeplotback, close_figure=True, font_size=font_size)
    frames = []
    for index in sampled:
        stages = ['cutout', 'classification']
        if int(catalog[index]['cutout_id']) in models:
            stages.extend(['unlensed', 'lens'])
        for stage in stages:
            frames.append(figure_to_frame(draw(index, stage), typeplotback=typeplotback))
    animation = write_animation(frames, visual_theme_path(str(base) + '_workflow', typeplotback),
                                 duration_ms=duration_ms, typeplotback=typeplotback)
    return {'figure': Path(summary), 'animation': Path(animation),
            'cutout_ids': [int(catalog[index]['cutout_id']) for index in sampled]}


def _detector_backdrop(stack, maximum=700):
    """Downsample one exposure for display only and return its normalization."""
    height, width = stack.shape[1:]
    stride = max(1, int(np.ceil(max(height, width) / maximum)))
    backdrop = np.ma.masked_invalid(stack.flux[0, ::stride, ::stride])
    return backdrop, image_normalization(backdrop.compressed())


def _design_label(record):
    """Describe one cutout design in words and pixel units."""
    if record['strategy'] == 'regular':
        return f"Regular grid, size {record['size']}, overlap {record['overlap']}, stride {record['stride']} [pixel]"
    return f"Sources brighter than {record['magnitude_limit']:g} AB mag, size {record['size']} [pixel]"


def _draw_design_performance(axis, designs, highlight=None):
    """Plot recovered lens fraction against cutout count for every design."""
    from matplotlib.lines import Line2D

    sizes = np.unique(designs['size'])
    colors = dict(zip(sizes, plt.cm.viridis(np.linspace(0, 0.9, len(sizes)))))
    markers = {'regular': 'o', 'source_centered': 's'}
    for record in designs:
        recommended = bool(record['recommended'])
        marker = '*' if recommended else markers[record['strategy']]
        axis.errorbar(record['cutouts'], record['recovery_fraction'],
                      yerr=[[record['recovery_fraction'] - record['recovery_low']],
                            [record['recovery_high'] - record['recovery_fraction']]],
                      marker=marker, markersize=13 if recommended else 6, linestyle='none',
                      color=colors[record['size']], markeredgecolor='black' if recommended else colors[record['size']],
                      elinewidth=0.6, capsize=0)
    if highlight is not None:
        axis.scatter([highlight['cutouts']], [highlight['recovery_fraction']], s=260, facecolors='none',
                     edgecolors='#C23664', linewidths=2, zorder=5)
    handles = [Line2D([], [], color=colors[size], marker='o', linestyle='none', label=f'Size {size} [pixel]')
               for size in sizes]
    handles += [Line2D([], [], color='black', marker=markers[key], linestyle='none', markerfacecolor='none', label=label)
                for key, label in (('regular', 'Regular grid'), ('source_centered', 'Source centered'))]
    if np.any(designs['recommended']):
        handles.append(Line2D([], [], color='black', marker='*', markersize=11, linestyle='none',
                              label='Recommended grid'))
    # The legend sits outside the axes so it never hides a design at any recovery level.
    axis.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.02, 1), fancybox=True, framealpha=1,
                fontsize=0.8 * plt.rcParams['font.size'])
    axis.set(xscale='log', ylim=(-0.03, 1.03), xlabel='Number of cutouts classified',
             ylabel='Fraction of injected lenses recovered')
    axis.grid(False)


@themed_plot
def plot_cutout_designs(exploration, path, *, typefileplot='png', typeplotback=None):
    """Summarize lens containment, recovery, cutout count, and false candidates.

    ``exploration`` is the output of :func:`lygos.lenses.explore_cutout_designs`.
    Error bars are 68 percent binomial intervals from the injected lenses only.
    """
    if typefileplot not in ('png', 'pdf'):
        raise ValueError("typefileplot must be 'png' or 'pdf'")
    designs = exploration['designs']
    grid = designs[(designs['strategy'] == 'regular') & np.isfinite(np.asarray(designs['overlap_fraction'], float))]
    if not len(grid):
        raise ValueError('The exploration needs at least one regular-grid design')
    sizes, fractions = np.unique(grid['size']), np.unique(grid['overlap_fraction'])
    font_size = plt.rcParams['font.size']
    figure, axes = plt.subplots(2, 2, figsize=(13, 10.5), dpi=100, layout='constrained')
    for axis, column, title in ((axes[0, 0], 'contained', 'Lens fully inside at least one cutout'),
                                (axes[0, 1], 'recovered', 'Lens recovered by the classifier')):
        values = np.full((len(sizes), len(fractions)), np.nan)
        for record in grid:
            values[np.searchsorted(sizes, record['size']), np.searchsorted(fractions, record['overlap_fraction'])] = (
                record[column] / max(record['lenses'], 1))
        artist = axis.imshow(values, origin='lower', cmap='viridis', vmin=0, vmax=1, aspect='auto')
        for row, size in enumerate(sizes):
            for position, fraction in enumerate(fractions):
                match = grid[(grid['size'] == size) & (grid['overlap_fraction'] == fraction)]
                if len(match):
                    axis.text(position, row, f"{match[0][column]}/{match[0]['lenses']}", ha='center', va='center',
                              color='white' if values[row, position] < 0.6 else 'black', fontsize=font_size)
        axis.set(xticks=range(len(fractions)), xticklabels=[f'{fraction:.2f}' for fraction in fractions],
                 yticks=range(len(sizes)), yticklabels=[str(size) for size in sizes],
                 xlabel='Overlap as a fraction of cutout size', ylabel='Cutout size [pixel]', title=title)
        axis.grid(False)
        figure.colorbar(artist, ax=axis, label='Fraction of injected lenses')
    _draw_design_performance(axes[1, 0], designs)
    axes[1, 0].set_title(f"Recovery versus cost at {designs.meta['false_systems']} false systems per detector")
    lenses = exploration['lenses']
    curves = []
    for strategy, label in (('regular', 'Best regular grid'), ('source_centered', 'Best source-centered')):
        group = designs[designs['strategy'] == strategy]
        if len(group):
            curves.append((group[np.lexsort((group['cutouts'], -group['recovered']))][0], label))
    curves += [(record, 'Recommended grid') for record in designs[designs['recommended']]]
    allowances = np.arange(0, 4 * designs.meta['false_systems'] + 1)
    for (record, label), style in zip(curves, ('-', '--', ':')):
        peaks = exploration['false_scores'][record['design_id']]
        outcome = lenses[lenses['design_id'] == record['design_id']]
        matched = np.where(outcome['center_matched'], np.asarray(outcome['best_score'], float), -np.inf)
        thresholds = np.array([peaks[count] if peaks.size > count else 0.0 for count in allowances])
        recovered = np.array([np.mean(matched > threshold) for threshold in thresholds])
        axes[1, 1].step(allowances, recovered, where='post', color='black', linestyle=style,
                        label=f"{label}, {record['design_id']}")
    axes[1, 1].axvline(designs.meta['false_systems'], color='#888888', linewidth=1)
    axes[1, 1].legend(loc='best', fancybox=True, framealpha=1, fontsize=0.8 * font_size)
    axes[1, 1].set(ylim=(-0.03, 1.03), xlabel='Distinct false systems allowed on the detector',
                   ylabel='Fraction of injected lenses recovered', title='Recovery as the threshold is lowered')
    axes[1, 1].grid(False)
    figure.suptitle(f"Cutout design exploration with {designs['lenses'][0]} injected lenses", fontsize=font_size)
    saved = save_figure(figure, visual_theme_path(str(path), typeplotback), typefileplot, typeplotback,
                        close_figure=True, font_size=font_size)
    return Path(saved)


def _fixed_window(center, half, shape):
    """Return detector bounds of a window that keeps its size at the edges."""
    height, width = shape
    half = int(min(half, (min(height, width) - 1) // 2))
    left = int(np.clip(round(center[0]) - half, 0, width - 2 * half - 1))
    bottom = int(np.clip(round(center[1]) - half, 0, height - 2 * half - 1))
    return left, left + 2 * half + 1, bottom, bottom + 2 * half + 1


def _draw_footprints(axis, plan, size, bounds, color='#888888', linewidth=0.5, limit=4000):
    """Outline plan cutouts intersecting ``bounds`` and return how many were drawn."""
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle

    left, right, bottom, top = bounds
    local = plan[(plan['column'] < right) & (plan['column'] + size > left)
                 & (plan['row'] < top) & (plan['row'] + size > bottom)]
    if len(local) > limit:
        return len(local), False
    patches = [Rectangle((column - 0.5, row - 0.5), size, size) for column, row in zip(local['column'], local['row'])]
    axis.add_collection(PatchCollection(patches, facecolor='none', edgecolor=color, linewidth=linewidth))
    return len(local), True


@themed_plot
def animate_cutout_designs(stack, exploration, truth, path, *, design_ids=None, examples=3, region_half=200,
                           duration_ms=1200, typefileplot='png', typeplotback=None):
    """Animate how each cutout design slices the detector and treats chosen lenses.

    Every frame shows the full detector, one fixed subregion with that design's
    cutout outlines, the recovery-versus-cost plane, and fixed sky windows around
    ``examples`` injected lenses. Inside each lens window the best cutout of the
    design is shown at full contrast and the rest of the sky is dimmed. Lens
    positions never move. Only cutout outlines and outcomes change.
    """
    from matplotlib.patches import Rectangle

    if typefileplot not in ('png', 'pdf'):
        raise ValueError("typefileplot must be 'png' or 'pdf'")
    designs, lenses, plans = exploration['designs'], exploration['lenses'], exploration['plans']
    design_ids = [str(identifier) for identifier in (designs['design_id'] if design_ids is None else design_ids)]
    if not design_ids or any(identifier not in plans for identifier in design_ids):
        raise ValueError('design_ids must name explored designs')
    if not len(truth):
        raise ValueError('The animation needs at least one injected lens')
    height, width = stack.shape[1:]
    centers = np.column_stack([np.asarray(truth['column'], float), np.asarray(truth['row'], float)])
    selected = lenses[np.isin(lenses['design_id'], design_ids)]
    # Lenses recovered by only some designs show the consequences of the design choice most clearly.
    mean = np.array([np.mean(selected['recovered'][selected['lens_index'] == index]) for index in range(len(centers))])
    order = np.argsort(np.abs(mean - 0.5), kind='stable')
    chosen = order[:min(examples, len(order))]
    region = _fixed_window(centers[chosen[0]], region_half, (height, width))
    window_half = int(max(designs['size'])) // 2 + 6  # [pixel]
    backdrop, backdrop_norm = _detector_backdrop(stack)
    font_size = plt.rcParams['font.size']
    sources = exploration.get('sources')

    def draw(design_id):
        record = designs[designs['design_id'] == design_id][0]
        plan, size = plans[design_id], int(record['size'])
        outcome = lenses[lenses['design_id'] == design_id]
        recovered = np.zeros(len(centers), dtype=bool)
        recovered[np.asarray(outcome['lens_index'])] = np.asarray(outcome['recovered'])
        figure = plt.figure(figsize=(15, 9.6), dpi=100, layout='constrained')
        grid = figure.add_gridspec(2, len(chosen) if len(chosen) > 3 else 3)
        full, local, performance = (figure.add_subplot(grid[0, index]) for index in range(3))
        full.imshow(backdrop, origin='lower', cmap='gray', norm=backdrop_norm,
                    extent=(-0.5, width - 0.5, -0.5, height - 0.5))
        drawn, complete = _draw_footprints(full, plan, size, (0, width, 0, height), color='#4A90D9',
                                           linewidth=0.3, limit=2500)
        for axis in (full, local):
            axis.scatter(centers[recovered, 0], centers[recovered, 1], s=70, facecolors='none',
                         edgecolors='#00B894', linewidths=1.4)
            axis.scatter(centers[~recovered, 0], centers[~recovered, 1], s=70, facecolors='none',
                         edgecolors='#E0457B', linewidths=1.4)
        left, right, bottom, top = region
        full.add_patch(Rectangle((left - 0.5, bottom - 0.5), right - left, top - bottom, fill=False,
                                 edgecolor='#F2A900', linewidth=1.8))
        full.set_title(f'Full detector, {len(plan)} cutouts' + ('' if complete else ', too many to outline')
                       + '\nGreen circles recovered, pink circles missed', fontsize=font_size)
        image = stack.flux[0, bottom:top, left:right]
        local.imshow(image, origin='lower', cmap='gray', norm=image_normalization(image),
                     extent=(left - 0.5, right - 0.5, bottom - 0.5, top - 0.5))
        count, complete = _draw_footprints(local, plan, size, region, color='#4A90D9', linewidth=0.7)
        if sources is not None and len(sources) and record['strategy'] == 'source_centered':
            bright = sources[sources['magnitude'] <= record['magnitude_limit']]
            inside = ((bright['column'] >= left) & (bright['column'] < right)
                      & (bright['row'] >= bottom) & (bright['row'] < top))
            local.plot(bright['column'][inside], bright['row'][inside], '+', color='#F2A900', markersize=7)
        local.set(xlim=(left - 0.5, right - 0.5), ylim=(bottom - 0.5, top - 0.5))
        local.set_title(f'Enlarged region, {count} cutouts touch it', fontsize=font_size)
        _draw_design_performance(performance, designs, highlight=record)
        performance.set_title('Recovery versus classification cost', fontsize=font_size)
        for position, lens in enumerate(chosen):
            axis = figure.add_subplot(grid[1, position])
            bounds = _fixed_window(centers[lens], window_half, (height, width))
            low_column, high_column, low_row, high_row = bounds
            sky = stack.flux[0, low_row:high_row, low_column:high_column]
            norm = image_normalization(sky)
            extent = (low_column - 0.5, high_column - 0.5, low_row - 0.5, high_row - 0.5)
            axis.imshow(sky, origin='lower', cmap='gray', norm=norm, extent=extent, alpha=0.35)
            result = outcome[outcome['lens_index'] == lens][0]
            if result['best_column'] >= 0:
                column, row = int(result['best_column']), int(result['best_row'])
                cutout = stack.flux[0, row:row + size, column:column + size]
                axis.imshow(cutout, origin='lower', cmap='gray', norm=norm,
                            extent=(column - 0.5, column + size - 0.5, row - 0.5, row + size - 0.5))
                axis.add_patch(Rectangle((column - 0.5, row - 0.5), size, size, fill=False,
                                         edgecolor='#4A90D9', linewidth=1.5))
                margin = int(record['margin'])
                if margin:
                    axis.add_patch(Rectangle((column + margin - 0.5, row + margin - 0.5), size - 2 * margin,
                                             size - 2 * margin, fill=False, edgecolor='#4A90D9',
                                             linestyle='--', linewidth=1))
                text = (f"Score {result['best_score']:.2f}, threshold {record['threshold']:.2f}\n"
                        f"{'Recovered' if result['recovered'] else 'Missed'}, "
                        f"{'fully contained' if result['contained'] else 'clipped by cutout edge'}")
            else:
                text = 'Missed, no cutout contains the lens center'
            color = '#00B894' if result['recovered'] else '#E0457B'
            axis.scatter([centers[lens, 0]], [centers[lens, 1]], s=900, facecolors='none', edgecolors=color,
                         linewidths=1.5)
            axis.set(xlim=extent[:2], ylim=extent[2:])
            axis.set_title(f'Lens {lens}, fixed sky window\n{text}', fontsize=0.9 * font_size)
        for axis in figure.axes:
            if axis is not performance:
                axis.set(xlabel='Detector column [pixel]', ylabel='Detector row [pixel]')
            axis.grid(False)
        figure.suptitle(f'{_design_label(record)}\nRecovered {record["recovered"]}/{record["lenses"]} injected lenses '
                        f'with {len(plan)} cutouts', fontsize=font_size)
        figure.canvas.draw()
        return figure

    best = designs[np.isin(designs['design_id'], design_ids)]
    best = best[np.lexsort((best['cutouts'], -np.asarray(best['recovery_fraction'])))][0]['design_id']
    summary = save_figure(draw(best), visual_theme_path(str(path) + '_overview', typeplotback), typefileplot,
                          typeplotback, close_figure=True, font_size=font_size)
    frames = [figure_to_frame(draw(identifier), typeplotback=typeplotback) for identifier in design_ids]
    animation = write_animation(frames, visual_theme_path(str(path) + '_animation', typeplotback),
                                duration_ms=duration_ms, typeplotback=typeplotback)
    return {'figure': Path(summary), 'animation': Path(animation), 'design_ids': design_ids,
            'example_lenses': [int(lens) for lens in chosen], 'region': region}


@themed_plot
def animate_lens_cutouts(stack, exploration, truth, design_id, path, *, lens_indices=None, max_cutouts=4,
                         region_half=150, duration_ms=1500, typefileplot='png', typeplotback=None):
    """Step through injected lenses and every cutout of one design that contains them.

    Each frame shows the full detector with the current lens outlined, a fixed
    subregion around that lens with all containing cutouts, and up to
    ``max_cutouts`` of those cutouts with their annular scores and measured
    centers. Scores are recomputed from the image with the design's margin.
    """
    from matplotlib.patches import Rectangle
    from .lenses import _extract_cutout, _pixel_flags, annular_lens_features

    if typefileplot not in ('png', 'pdf'):
        raise ValueError("typefileplot must be 'png' or 'pdf'")
    designs, plans = exploration['designs'], exploration['plans']
    if design_id not in plans:
        raise ValueError('design_id must name an explored design')
    if (isinstance(max_cutouts, (bool, np.bool_)) or not isinstance(max_cutouts, (int, np.integer))
            or max_cutouts < 1):
        raise ValueError('max_cutouts must be a positive integer')
    record = designs[designs['design_id'] == design_id][0]
    plan, size, margin, threshold = plans[design_id], int(record['size']), int(record['margin']), record['threshold']
    outcome = exploration['lenses'][exploration['lenses']['design_id'] == design_id]
    height, width = stack.shape[1:]
    centers = np.column_stack([np.asarray(truth['column'], float), np.asarray(truth['row'], float)])
    lens_indices = list(range(len(centers))) if lens_indices is None else list(lens_indices)
    if not lens_indices or any(not 0 <= index < len(centers) for index in lens_indices):
        raise ValueError('lens_indices must select injected lenses')
    backdrop, backdrop_norm = _detector_backdrop(stack)
    flags = _pixel_flags(stack)
    font_size = plt.rcParams['font.size']
    columns, rows = np.asarray(plan['column']), np.asarray(plan['row'])

    def draw(lens):
        column, row = centers[lens]
        inside = np.flatnonzero((columns <= column) & (column <= columns + size - 1)
                                & (rows <= row) & (row <= rows + size - 1))
        result = outcome[outcome['lens_index'] == lens][0]
        figure = plt.figure(figsize=(15, 8.6), dpi=100, layout='constrained')
        grid = figure.add_gridspec(2, max(3, max_cutouts))
        full, local = figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[0, 1:3])
        full.imshow(backdrop, origin='lower', cmap='gray', norm=backdrop_norm,
                    extent=(-0.5, width - 0.5, -0.5, height - 0.5))
        full.scatter(centers[:, 0], centers[:, 1], s=30, facecolors='none', edgecolors='#888888', linewidths=0.8)
        full.scatter([column], [row], s=160, facecolors='none', edgecolors='#F2A900', linewidths=2)
        full.set_title(f'Full detector, lens {lens} outlined', fontsize=font_size)
        bounds = _fixed_window((column, row), region_half, (height, width))
        left, right, bottom, top = bounds
        image = stack.flux[0, bottom:top, left:right]
        norm = image_normalization(image)
        local.imshow(image, origin='lower', cmap='gray', norm=norm,
                     extent=(left - 0.5, right - 0.5, bottom - 0.5, top - 0.5))
        _draw_footprints(local, plan, size, bounds, color='#888888', linewidth=0.4)
        for position in inside:
            local.add_patch(Rectangle((columns[position] - 0.5, rows[position] - 0.5), size, size, fill=False,
                                      edgecolor='#4A90D9', linewidth=1.6))
        local.scatter([column], [row], s=200, facecolors='none', edgecolors='#F2A900', linewidths=1.5)
        local.set(xlim=(left - 0.5, right - 0.5), ylim=(bottom - 0.5, top - 0.5))
        local.set_title(f'Subregion, {len(inside)} cutouts contain the lens center (blue)', fontsize=font_size)
        for slot in range(max_cutouts):
            axis = figure.add_subplot(grid[1, slot])
            if slot >= len(inside):
                axis.set_axis_off()
                continue
            position = inside[slot]
            cutout = _extract_cutout(stack, flags, int(columns[position]), int(rows[position]), size, margin)
            try:
                features = annular_lens_features(cutout)
            except ValueError:
                features = {'score': np.nan, 'center_column': np.nan, 'center_row': np.nan}
            axis.imshow(np.ma.array(cutout.stack.flux[0], mask=~cutout.valid), origin='lower', cmap='gray',
                        norm=norm)
            axis.plot(column - columns[position], row - rows[position], 'o', markersize=16,
                      markerfacecolor='none', markeredgecolor='#F2A900')
            if np.isfinite(features['center_column']):
                axis.plot(features['center_column'], features['center_row'], '+', color='#00A6A6', markersize=10)
            if margin:
                axis.add_patch(Rectangle((margin - 0.5, margin - 0.5), size - 2 * margin, size - 2 * margin,
                                         fill=False, edgecolor='#4A90D9', linestyle='--', linewidth=1))
            passed = np.isfinite(features['score']) and features['score'] >= threshold
            axis.set_title(f"Origin ({columns[position]}, {rows[position]})\nScore {features['score']:.2f}, "
                           f"{'above' if passed else 'below'} {threshold:.2f}", fontsize=0.9 * font_size)
            axis.set(xlabel='Cutout column [pixel]', ylabel='Cutout row [pixel]')
        for axis in (full, local):
            axis.set(xlabel='Detector column [pixel]', ylabel='Detector row [pixel]')
        for axis in figure.axes:
            axis.grid(False)
        figure.suptitle(f"{_design_label(record)}\nLens {lens}: "
                        f"{'recovered' if result['recovered'] else 'missed'}. Orange circle marks the true center, "
                        f"cyan cross the measured center", fontsize=font_size)
        figure.canvas.draw()
        return figure

    summary = save_figure(draw(lens_indices[0]), visual_theme_path(str(path) + '_overview', typeplotback),
                          typefileplot, typeplotback, close_figure=True, font_size=font_size)
    frames = [figure_to_frame(draw(lens), typeplotback=typeplotback) for lens in lens_indices]
    animation = write_animation(frames, visual_theme_path(str(path) + '_animation', typeplotback),
                                duration_ms=duration_ms, typeplotback=typeplotback)
    return {'figure': Path(summary), 'animation': Path(animation), 'lens_indices': lens_indices}
