"""Stream detector cutouts through strong-lens candidate selection and modeling."""

from dataclasses import dataclass

import numpy as np
from tdpy.grids import pixel_distance_grid

from .imagestack import ImageStack


@dataclass
class LensCutout:
    """One detector tile, with zero-based (column, row) origin and usable pixels."""

    stack: ImageStack
    origin: tuple[int, int]
    valid: np.ndarray


def plan_lens_tiles(shape, size=65, overlap=None, *, margin=None):
    """Plan edge-anchored tiles whose safe interiors cover the detector interior.

    ``margin`` [pixel] is the required distance from a system's center to all
    four tile edges, including its lens extent and desired PSF/background
    context. With no explicit overlap it sets the maximum step to
    ``size - 2*margin``. The default margin is ``size//4``. An explicit overlap
    is retained for compatibility and must be at least twice an explicit
    margin. All integer pixel centers in ``[margin, dimension-margin)`` are
    covered by a safe interior. Detector-edge losses cannot be recovered by
    tiling and are excluded from this geometric guarantee.

    The number of tiles per axis is the minimum for this fixed-size,
    axis-aligned Cartesian scheme. Evenly spaced integer starts include both
    detector edges and avoid a nearly duplicate final tile. This is a geometric
    coverage guarantee, not a guarantee of classifier completeness.
    """
    from astropy.table import Table

    if (len(shape) != 2 or any(isinstance(value, (bool, np.bool_))
                              or not isinstance(value, (int, np.integer)) for value in (*shape, size))
            or size < 3 or min(shape) < size):
        raise ValueError('Require a two-dimensional shape and integer size >= 3 fitting both dimensions')
    for value in (overlap, margin):
        if value is not None and (isinstance(value, (bool, np.bool_))
                                  or not isinstance(value, (int, np.integer))):
            raise ValueError('overlap and margin must be integers')
    if margin is None:
        margin = size // 4 if overlap is None else overlap // 2
    if overlap is None:
        overlap = 2 * margin
    if not 0 <= overlap < size or not 0 <= 2 * margin <= overlap:
        raise ValueError('Require 0 <= 2*margin <= overlap < size')

    def starts(length):
        intervals = (length - size + size - overlap - 1) // (size - overlap)
        return (np.arange(intervals + 1, dtype=int) * (length - size) // max(intervals, 1))

    columns, rows = np.meshgrid(starts(shape[1]), starts(shape[0]))
    columns, rows = columns.ravel(), rows.ravel()
    plan = Table({'column': columns, 'row': rows,
                  'safe_column_min': columns + margin, 'safe_column_stop': columns + size - margin,
                  'safe_row_min': rows + margin, 'safe_row_stop': rows + size - margin})
    plan.meta.update(size=int(size), overlap=int(overlap), margin=int(margin), shape=tuple(map(int, shape)))
    return plan


def iter_lens_cutouts(stack, size=65, overlap=None, *, margin=None):
    """Yield square tiles from a single exposure, including the detector edges.

    ``size``, ``overlap``, and ``margin`` are in pixels. The default overlap
    protects a margin of ``size//4`` on every side. See :func:`plan_lens_tiles`.
    Nonfinite science values, nonpositive
    errors, and nonzero ``metadata['pixel_quality']`` flags are excluded by
    ``valid``. No pixels are interpolated, filled, or silently discarded.
    Each tile's detector-coordinate safe bounds are retained in metadata.
    """
    if not isinstance(stack, ImageStack) or len(stack) != 1:
        raise ValueError('Provide an ImageStack containing exactly one exposure')
    yield from iter_planned_cutouts(stack, plan_lens_tiles(stack.shape[1:], size, overlap, margin=margin))


def _pixel_flags(stack):
    """Return the single-exposure pixel-quality image, or None."""
    flags = stack.metadata.get('pixel_quality')
    if flags is not None:
        flags = np.asarray(flags)
        if flags.shape == stack.shape:
            flags = flags[0]
        if flags.shape != stack.shape[1:]:
            raise ValueError('pixel_quality must match the science image shape')
    return flags


def _extract_cutout(stack, flags, column, row, size, margin, extra=None):
    """Copy one square cutout and its usable-pixel mask from a single exposure."""
    section = np.s_[row:row + size, column:column + size]
    flux = stack.flux[0][section].copy()
    error = None if stack.error is None else stack.error[0][section].copy()
    quality = np.zeros((size, size), dtype=np.uint32) if flags is None else flags[section].copy()
    valid = np.isfinite(flux) & (quality == 0)
    if error is not None:
        valid &= np.isfinite(error) & (error > 0)
    # Shallow metadata copy avoids duplicating large simulation recipes per cutout.
    metadata = {**stack.metadata, 'pixel_quality': quality, 'origin': (column, row), 'tiling_margin': margin,
                'safe_bounds': (column + margin, column + size - margin, row + margin, row + size - margin),
                **(extra or {})}
    tile = ImageStack(flux=flux, error=error, time=stack.time.copy(), quality=stack.quality.copy(),
                      wcs=None if stack.wcs is None else stack.wcs[section], unit=stack.unit,
                      time_format=stack.time_format, mission=stack.mission, band=stack.band,
                      label=stack.label, metadata=metadata)
    return LensCutout(tile, (column, row), valid)


def iter_planned_cutouts(stack, plan):
    """Yield the cutouts of a regular or source-centered plan table.

    ``plan`` comes from :func:`plan_lens_tiles` or :func:`plan_source_cutouts`.
    Each cutout keeps that plan's protected margin [pixel] in metadata.
    """
    if not isinstance(stack, ImageStack) or len(stack) != 1:
        raise ValueError('Provide an ImageStack containing exactly one exposure')
    size, margin = plan.meta['size'], plan.meta['margin']
    if tuple(plan.meta['shape']) != tuple(stack.shape[1:]):
        raise ValueError('The plan was made for a different detector shape')
    flags = _pixel_flags(stack)
    for record in plan:
        extra = {'source_id': int(record['source_id'])} if 'source_id' in plan.colnames else None
        yield _extract_cutout(stack, flags, int(record['column']), int(record['row']), size, margin, extra)


def annular_lens_features(cutout):
    """Measure annular excess S/N, center [tile pixel], and radius [pixel].

    Each annulus is compared with its two neighboring annuli, propagating
    independent pixel errors. Without ERR, noise is estimated from adjacent
    pixel differences. This morphology score is not a lens probability.
    The smoothing width is one eighth of the tile size to suppress individual
    arcs when locating the foreground galaxy. Rings, spiral arms, blends, and
    image artifacts can also score highly.
    """
    from scipy.ndimage import gaussian_filter

    image = cutout.stack.flux[0]
    valid = cutout.valid
    if not valid.any():
        raise ValueError('No usable pixels')
    background = np.median(image[valid])
    size = image.shape[0]
    sigma = max(1, size / 8)  # [pixel]
    weights = gaussian_filter(valid.astype(float), sigma)
    smooth = gaussian_filter(np.where(valid, image - background, 0), sigma) / np.maximum(weights, np.finfo(float).eps)
    margin = cutout.stack.metadata.get('tiling_margin', size // 4)
    central_valid = valid[margin:size - margin, margin:size - margin]
    if not central_valid.any():
        raise ValueError('No usable pixels in the protected center region')
    center_row, center_column = np.unravel_index(np.where(valid, smooth, -np.inf).argmax(), image.shape)
    if not (margin <= center_column < size - margin and margin <= center_row < size - margin):
        return {'score': 0.0, 'center_column': float(center_column), 'center_row': float(center_row),
                'radius': np.nan}
    _, _, radius = pixel_distance_grid(image.shape, (center_column, center_row), dtype=int)
    if cutout.stack.error is None:
        pair_valid = valid[:, 1:] & valid[:, :-1]
        differences = np.diff(image, axis=1)[pair_valid]
        if differences.size < 2:
            raise ValueError('Not enough adjacent pixels to estimate noise')
        noise = 1.4826 * np.median(np.abs(differences - np.median(differences))) / np.sqrt(2)
        if not np.isfinite(noise) or noise <= 0:
            raise ValueError('Provide ERR for images without measurable background noise')
        variance = np.full(image.shape, noise**2)
    else:
        variance = cutout.stack.error[0]**2
    best, best_radius = 0.0, np.nan
    edge_distance = min(center_column + 0.5, size - center_column - 0.5,
                        center_row + 0.5, size - center_row - 0.5)
    for ring_radius in range(3, size // 3):
        if ring_radius + 2.75 > edge_distance:
            continue
        annuli = [valid & (np.abs(radius - ring_radius - offset) < 0.75) for offset in (-2, 0, 2)]
        if any(mask.sum() < 5 for mask in annuli):
            continue
        means = [np.mean(image[mask]) for mask in annuli]
        variances = [np.sum(variance[mask]) / mask.sum()**2 for mask in annuli]
        excess = means[1] - (means[0] + means[2]) / 2
        uncertainty = np.sqrt(variances[1] + (variances[0] + variances[2]) / 4)
        score = float(excess / uncertainty)
        if score > best:
            best, best_radius = score, float(ring_radius)
    return {'score': best, 'center_column': float(center_column), 'center_row': float(center_row),
            'radius': best_radius}


def annular_lens_score(cutout):
    """Return annular excess S/N, not lens probability, excluding clipped annuli.

    See :func:`annular_lens_features` for the center and radius measurements.
    """
    return annular_lens_features(cutout)['score']


def detect_roman_sources(stack, *, zeropoint, magnitude_limit, smoothing=1.0, detection_snr=3.0, min_pixels=5):
    """Detect sources brighter than ``magnitude_limit`` [AB mag] by segmentation.

    ``zeropoint`` [AB mag] gives one count per second in the image units. The
    background level and pixel noise are sigma-clipped values over the whole
    exposure, so strong background gradients need prior subtraction. Pixels are
    smoothed with a Gaussian of ``smoothing`` [pixel] and kept above
    ``detection_snr`` times the smoothed white-noise level. Magnitudes sum the
    background-subtracted flux inside each segment, so they miss faint wings
    and merge blended neighbors. A lens and its arcs usually form one segment.
    """
    from astropy.stats import sigma_clipped_stats
    from astropy.table import Table
    from scipy import ndimage

    if not isinstance(stack, ImageStack) or len(stack) != 1:
        raise ValueError('Provide an ImageStack containing exactly one exposure')
    if (not np.isfinite([zeropoint, magnitude_limit, smoothing, detection_snr]).all() or smoothing <= 0
            or detection_snr <= 0 or isinstance(min_pixels, (bool, np.bool_))
            or not isinstance(min_pixels, (int, np.integer)) or min_pixels < 1):
        raise ValueError('Require finite magnitudes, positive smoothing/detection_snr, and integer min_pixels >= 1')
    image = stack.flux[0]
    flags = _pixel_flags(stack)
    valid = np.isfinite(image) if flags is None else np.isfinite(image) & (flags == 0)
    if stack.error is not None:
        valid &= np.isfinite(stack.error[0]) & (stack.error[0] > 0)
    if valid.sum() < 100:
        raise ValueError('Too few usable pixels to estimate the background')
    _, background, noise = sigma_clipped_stats(image[valid], sigma=3, maxiters=10)
    residual = np.where(valid, image - background, 0.0)
    weights = ndimage.gaussian_filter(valid.astype(float), smoothing)
    smooth = ndimage.gaussian_filter(residual, smoothing) / np.maximum(weights, np.finfo(float).eps)
    # A unit-sum Gaussian lowers white-noise RMS by 1/(2 sqrt(pi) sigma).
    mask = valid & (smooth > detection_snr * noise / (2 * np.sqrt(np.pi) * smoothing))
    labels, count = ndimage.label(mask)
    index = np.arange(1, count + 1)
    pixels = ndimage.sum_labels(np.ones_like(residual), labels, index)
    flux = ndimage.sum_labels(residual, labels, index)  # [image unit]
    keep = (pixels >= min_pixels) & (flux > 0)
    index, pixels, flux = index[keep], pixels[keep], flux[keep]
    magnitude = zeropoint - 2.5 * np.log10(flux)  # [AB mag]
    bright = magnitude <= magnitude_limit
    index, pixels, flux, magnitude = index[bright], pixels[bright], flux[bright], magnitude[bright]
    centers = np.array(ndimage.center_of_mass(np.clip(residual, 0, None), labels, index)).reshape(-1, 2)
    order = np.argsort(magnitude)
    sources = Table({'source_id': np.arange(len(order)), 'column': centers[order, 1], 'row': centers[order, 0],
                     'flux': flux[order], 'magnitude': magnitude[order], 'pixels': pixels[order].astype(int)})
    sources.meta.update(background=float(background), noise=float(noise), zeropoint=float(zeropoint),
                        magnitude_limit=float(magnitude_limit), smoothing=float(smoothing),
                        detection_snr=float(detection_snr), min_pixels=int(min_pixels), unit=stack.unit,
                        photometry='isophotal sum above the detection threshold')
    return sources


def plan_source_cutouts(shape, sources, size=65, *, margin=None):
    """Plan one cutout centered on each detected source, shifted inside the detector.

    ``sources`` needs ``column`` and ``row`` [pixel]. The returned table has the
    same columns as :func:`plan_lens_tiles`, plus source identifiers and centers.
    ``margin`` [pixel] defaults to ``size//4``. Sources within ``size//2`` of a
    detector edge are placed off center because cutouts are never padded.
    """
    from astropy.table import Table

    if (len(shape) != 2 or any(isinstance(value, (bool, np.bool_))
                              or not isinstance(value, (int, np.integer)) for value in (*shape, size))
            or size < 3 or min(shape) < size):
        raise ValueError('Require a two-dimensional shape and integer size >= 3 fitting both dimensions')
    margin = size // 4 if margin is None else margin
    if isinstance(margin, (bool, np.bool_)) or not isinstance(margin, (int, np.integer)) or not 0 <= 2 * margin < size:
        raise ValueError('Require integer 0 <= 2*margin < size')
    centers = np.column_stack([np.asarray(sources['column'], float), np.asarray(sources['row'], float)])
    if not np.isfinite(centers).all():
        raise ValueError('Source centers must be finite')
    columns = np.clip(np.floor(centers[:, 0] + 0.5).astype(int) - size // 2, 0, shape[1] - size)
    rows = np.clip(np.floor(centers[:, 1] + 0.5).astype(int) - size // 2, 0, shape[0] - size)
    identifiers = np.asarray(sources['source_id']) if 'source_id' in sources.colnames else np.arange(len(centers))
    plan = Table({'source_id': identifiers, 'source_column': centers[:, 0], 'source_row': centers[:, 1],
                  'column': columns, 'row': rows,
                  'safe_column_min': columns + margin, 'safe_column_stop': columns + size - margin,
                  'safe_row_min': rows + margin, 'safe_row_stop': rows + size - margin})
    plan.meta.update(size=int(size), overlap=None, margin=int(margin), shape=tuple(map(int, shape)),
                     strategy='source_centered')
    return plan


def recommend_lens_tiling(support_radii, *, quantile=0.95, min_size=33, max_overhead=2.25):
    """Choose a regular tiling from the angular extent of the expected lenses.

    ``support_radii`` [pixel] are distances from each lens center that must
    stay inside a cutout, for example the Einstein radius plus twice the source
    half-light radius and the PSF. The protected margin is their ``quantile``.
    The size is the smallest odd value at least ``min_size`` [pixel] whose
    classified pixels per detector pixel, ``size**2/stride**2``, do not exceed
    ``max_overhead``. The overlap is twice the margin.
    """
    radii = np.asarray(support_radii, dtype=float)
    if (radii.ndim != 1 or radii.size == 0 or not np.isfinite(radii).all() or np.any(radii < 0)
            or not 0 < quantile <= 1 or not max_overhead > 1 or min_size < 3):
        raise ValueError('Require finite nonnegative radii, 0 < quantile <= 1, max_overhead > 1, min_size >= 3')
    margin = int(np.ceil(np.quantile(radii, quantile)))  # [pixel]
    size = max(int(min_size), int(np.ceil(2 * margin / (1 - 1 / np.sqrt(max_overhead)))))  # [pixel]
    size += 1 - size % 2
    return {'size': size, 'overlap': 2 * margin, 'margin': margin, 'stride': size - 2 * margin,
            'quantile': float(quantile), 'overhead': size**2 / (size - 2 * margin)**2}


def _binomial_interval(successes, trials):
    """Return the 68 percent Wilson interval of a binomial fraction."""
    if trials == 0:
        return np.nan, np.nan
    fraction = successes / trials
    denominator = 1 + 1 / trials
    center = (fraction + 1 / (2 * trials)) / denominator
    half = np.sqrt(fraction * (1 - fraction) / trials + 1 / (4 * trials**2)) / denominator
    return float(center - half), float(center + half)


def explore_cutout_designs(stack, truth, *, zeropoint, sizes=(33, 49, 65, 81, 97),
                           overlap_fractions=(0.0, 0.25, 0.5, 0.75), magnitude_limits=(21.0, 22.0, 23.0, 24.0),
                           recommended=None, match_radius=4.0, false_systems=20, detection=None):
    """Measure lens recovery and cost for regular and source-centered cutouts.

    ``truth`` needs injected lens ``column``, ``row`` and ``support_radius``
    [pixel]. A lens is geometrically contained when its support disk lies fully
    inside at least one cutout. Every cutout of every design is classified. A
    lens is recovered when a cutout containing its center places the measured
    center within ``match_radius`` [pixel] of the truth with a score above the
    design's threshold. Measured centers farther than both ``match_radius`` and
    the support radius from every lens are false. They are associated around
    the highest-scoring detection within ``match_radius``, as in
    :func:`search_roman_lenses`, so overlapping cutouts count one false system.
    Each design's threshold admits at most ``false_systems`` distinct false
    systems on the detector, so designs are compared at equal contamination.
    Centers displaced from a lens but inside its support count as neither.
    Regular designs use ``overlap = round(fraction*size)`` and a margin of half
    the overlap. Source-centered designs use :func:`detect_roman_sources` with
    keyword arguments ``detection`` and a margin of ``size//4``. The returned
    plans gain ``score`` and measured ``center_column``/``center_row`` columns,
    and ``false_scores`` holds each design's false-system peak scores.
    """
    from astropy.table import Table
    from scipy.spatial import cKDTree

    if not isinstance(stack, ImageStack) or len(stack) != 1:
        raise ValueError('Provide an ImageStack containing exactly one exposure')
    if (not np.isfinite(match_radius) or match_radius <= 0 or isinstance(false_systems, (bool, np.bool_))
            or not isinstance(false_systems, (int, np.integer)) or false_systems < 0
            or any(not 0 <= fraction < 1 for fraction in overlap_fractions)):
        raise ValueError('Require positive match_radius, integer false_systems >= 0, '
                         'and overlap fractions in [0, 1)')
    height, width = stack.shape[1:]
    flags = _pixel_flags(stack)
    lens_columns = np.asarray(truth['column'], float)
    lens_rows = np.asarray(truth['row'], float)
    support = np.asarray(truth['support_radius'], float)  # [pixel]
    if not (np.isfinite(lens_columns).all() and np.isfinite(lens_rows).all() and np.isfinite(support).all()):
        raise ValueError('Truth positions and support radii must be finite')
    scores, designs, lens_records, plans, false_scores = {}, [], [], {}, {}

    def measure(column, row, size, margin):
        key = (int(column), int(row), int(size), int(margin))
        if key not in scores:
            cutout = _extract_cutout(stack, flags, *key)
            try:
                features = annular_lens_features(cutout) if cutout.valid.any() else None
            except ValueError:
                features = None
            scores[key] = (np.nan, np.nan, np.nan) if features is None else (
                features['score'], key[0] + features['center_column'], key[1] + features['center_row'])
        return scores[key]

    def false_peaks(score, center_columns, center_rows):
        positive = np.flatnonzero(np.isfinite(score) & (score > 0))
        if lens_columns.size and positive.size:
            distance = np.hypot(center_columns[positive, None] - lens_columns[None],
                                center_rows[positive, None] - lens_rows[None])  # [pixel]
            positive = positive[~np.any(distance <= np.maximum(support, match_radius)[None], axis=1)]
        positive = positive[np.argsort(-score[positive], kind='stable')]
        if not positive.size:
            return np.zeros(0)
        points = np.column_stack([center_columns[positive], center_rows[positive]])
        tree, assigned, peaks = cKDTree(points), np.zeros(len(positive), dtype=bool), []
        for order, point in enumerate(points):
            if assigned[order]:
                continue
            neighbors = np.asarray(tree.query_ball_point(point, match_radius), dtype=int)
            assigned[neighbors] = True
            peaks.append(score[positive[order]])
        return np.asarray(peaks)

    def evaluate(design_id, plan, **properties):
        size, margin = plan.meta['size'], plan.meta['margin']
        columns, rows = np.asarray(plan['column']), np.asarray(plan['row'])
        measured = np.array([measure(column, row, size, margin) for column, row in zip(columns, rows)],
                            dtype=float).reshape(-1, 3)
        score, center_columns, center_rows = measured.T
        plan['score'], plan['center_column'], plan['center_row'] = score, center_columns, center_rows
        peaks = false_peaks(score, center_columns, center_rows)
        # Recovery requires a score strictly above the first false system beyond the allowance.
        threshold = float(peaks[false_systems]) if peaks.size > false_systems else 0.0
        recovered = contained = 0
        for lens, (column, row, radius) in enumerate(zip(lens_columns, lens_rows, support)):
            inside = np.flatnonzero((columns <= column) & (column <= columns + size - 1)
                                    & (rows <= row) & (row <= rows + size - 1))
            fits = ((column - columns[inside] >= radius) & (columns[inside] + size - 1 - column >= radius)
                    & (row - rows[inside] >= radius) & (rows[inside] + size - 1 - row >= radius))
            best = (-np.inf, -1, False)
            for position in inside:
                if not np.isfinite(score[position]):
                    continue
                matched = np.hypot(center_columns[position] - column, center_rows[position] - row) <= match_radius
                # Matched centers outrank higher scores at the wrong position.
                if (matched, score[position]) > (best[2], best[0]):
                    best = (score[position], position, matched)
            success = bool(best[2] and best[0] > threshold)
            recovered += success
            contained += bool(fits.any())
            lens_records.append(dict(design_id=design_id, lens_index=lens, cutouts_containing=len(inside),
                                     contained=bool(fits.any()), recovered=success,
                                     best_score=float(best[0]) if best[1] >= 0 else np.nan,
                                     center_matched=bool(best[2]),
                                     best_column=int(columns[best[1]]) if best[1] >= 0 else -1,
                                     best_row=int(rows[best[1]]) if best[1] >= 0 else -1))
        low, high = _binomial_interval(recovered, len(lens_columns))
        designs.append(dict(design_id=design_id, size=size, margin=margin, threshold=threshold,
                            cutouts=len(plan), classified_pixel_ratio=len(plan) * size**2 / (height * width),
                            lenses=len(lens_columns), contained=contained, recovered=recovered,
                            containment_fraction=contained / max(len(lens_columns), 1),
                            recovery_fraction=recovered / max(len(lens_columns), 1),
                            recovery_low=low, recovery_high=high,
                            false_systems=int(np.sum(peaks > threshold)), **properties))
        plans[design_id] = plan
        false_scores[design_id] = peaks

    options = {}
    for size in sizes:
        for fraction in overlap_fractions:
            options.setdefault((size, int(round(fraction * size))), float(fraction))
    if recommended is not None:
        options.setdefault((recommended['size'], recommended['overlap']), np.nan)
    for (size, overlap), fraction in options.items():
        print(f'Evaluating regular cutouts of size {size} and overlap {overlap} [pixel]...')
        plan = plan_lens_tiles((height, width), size, overlap, margin=overlap // 2)
        is_recommended = recommended is not None and (size, overlap) == (recommended['size'], recommended['overlap'])
        evaluate(f'regular_s{size}_o{overlap}', plan, strategy='regular', overlap=overlap,
                 overlap_fraction=fraction, stride=size - overlap, magnitude_limit=np.nan,
                 recommended=is_recommended)
    sources = Table()
    if magnitude_limits:
        sources = detect_roman_sources(stack, zeropoint=zeropoint, magnitude_limit=max(magnitude_limits),
                                       **(detection or {}))
        for limit in sorted(magnitude_limits):
            selected = sources[sources['magnitude'] <= limit]
            for size in sizes:
                print(f'Evaluating {len(selected)} source-centered cutouts of size {size} [pixel] '
                      f'to {limit} AB mag...')
                plan = plan_source_cutouts((height, width), selected, size)
                evaluate(f'sources_s{size}_m{limit:g}', plan, strategy='source_centered', overlap=-1,
                         overlap_fraction=np.nan, stride=-1, magnitude_limit=float(limit), recommended=False)
    results = Table(rows=designs)
    results.meta.update(match_radius=float(match_radius), false_systems=int(false_systems),
                        classifier='annular excess S/N', zeropoint=float(zeropoint))
    return {'designs': results, 'lenses': Table(rows=lens_records), 'plans': plans,
            'false_scores': false_scores, 'sources': sources}


def _render_mejiro_scene(size, psf_fwhm, *, band='F129', theta_e=0.8, source_x=0.05,
                        source_y=0.02, source_sigma=0.09, source_flux=1.0,
                        foreground_sigma=0.25, foreground_flux=2.0, center_x=0.0, center_y=0.0,
                        kwargs_psf=None, instrument_params=None, foreground_image=None, lens_system=None,
                        deflector_only=False, pieces=False):
    """Construct the native Mejiro scene shared by scene and detector simulation."""
    from astropy.cosmology import Planck18
    from copy import deepcopy
    from mejiro.galaxy_galaxy import GalaxyGalaxy
    from mejiro.instruments.roman import Roman
    from mejiro.synthetic_image import SyntheticImage

    if (isinstance(size, (bool, np.bool_)) or not isinstance(size, (int, np.integer))
            or size < 3 or size % 2 == 0
            or not np.isfinite([theta_e, source_sigma, foreground_sigma, source_flux,
                               foreground_flux, source_x, source_y, center_x, center_y]).all()
            or min(source_sigma, foreground_sigma) <= 0
            or min(theta_e, source_flux, foreground_flux) < 0):
        raise ValueError('Require odd size >= 3, positive scales, and nonnegative finite radius and fluxes')
    if kwargs_psf is None:
        if psf_fwhm is None or not np.isfinite(psf_fwhm) or psf_fwhm <= 0:
            raise ValueError('A positive Gaussian FWHM or explicit PSF kernel is required')
        kwargs_psf = {'psf_type': 'GAUSSIAN', 'fwhm': psf_fwhm}
    instrument = Roman()
    pixel_scale = float(instrument.get_pixel_scale(band).value)  # [arcsec pixel^-1]
    lens = deepcopy(lens_system) if lens_system is not None else GalaxyGalaxy(
        'lygos-roman-scene', None,
        {'lens_model_list': ['SIS'], 'lens_light_model_list': ['GAUSSIAN'],
         'source_light_model_list': ['GAUSSIAN'], 'lens_redshift_list': [0.5],
         'source_redshift_list': [1.5], 'z_source': 1.5, 'cosmo': Planck18},
        {'kwargs_lens': [{'theta_E': theta_e, 'center_x': center_x, 'center_y': center_y}],
         'kwargs_source': [{'amp': source_flux, 'sigma': source_sigma, 'center_x': source_x, 'center_y': source_y}],
         'kwargs_lens_light': [{'amp': foreground_flux, 'sigma': foreground_sigma,
                                'center_x': center_x, 'center_y': center_y}], 'kwargs_ps': []},
        backend='chalcedon',
    )
    if lens_system is not None:
        for values in lens.kwargs_lens + lens.kwargs_source + lens.kwargs_lens_light:
            if any(key in values for key in ('theta_E', 'R_sersic', 'sigma', 'image', 'Rs')):
                values['center_x'] = values.get('center_x', 0.0) + center_x
                values['center_y'] = values.get('center_y', 0.0) + center_y
            elif 'gamma1' in values:
                values['ra_0'] = values.get('ra_0', 0.0) + center_x
                values['dec_0'] = values.get('dec_0', 0.0) + center_y
    if foreground_image is not None:
        foreground_image = np.asarray(foreground_image, dtype=float)
        if foreground_image.shape != (size, size) or not np.isfinite(foreground_image).all() or np.any(foreground_image < 0):
            raise ValueError('foreground_image must be a finite nonnegative count-rate image on the scene grid')
        lens.kwargs_model['lens_light_model_list'].append('INTERPOL')
        lens.kwargs_lens_light.append({'amp': 1.0, 'image': foreground_image / pixel_scale**2,
                                       'scale': pixel_scale, 'center_x': 0.0, 'center_y': 0.0})
    scene = SyntheticImage(lens, instrument, band, fov_arcsec=(size - 0.25) * pixel_scale,
                             kwargs_psf=kwargs_psf, instrument_params=instrument_params or {},
                             deflector_only=deflector_only, pieces=pieces)
    if scene.data.shape != (size, size):
        raise ValueError(f'Mejiro returned unexpected scene shape {scene.data.shape}')
    return scene


def simulate_roman_lens(size, psf_fwhm, *, band='F129', theta_e=0.8, source_x=0.05,
                        source_y=0.02, source_sigma=0.09, source_flux=1.0,
                        foreground_sigma=0.25, foreground_flux=2.0, center_x=0.0, center_y=0.0):
    """Render a simplified Mejiro scene with an explicitly Gaussian PSF.

    Use :func:`simulate_roman_exposure` for STPSF and GalSim detector effects.
    Angles use arcsec, fluxes count/s. This low-level scene has no added noise.
    """
    scene = _render_mejiro_scene(size, psf_fwhm, band=band, theta_e=theta_e, source_x=source_x,
                                  source_y=source_y, source_sigma=source_sigma, source_flux=source_flux,
                                  foreground_sigma=foreground_sigma, foreground_flux=foreground_flux,
                                  center_x=center_x, center_y=center_y)
    pixel_scale = scene.pixel_scale  # [arcsec pixel^-1]
    return ImageStack(scene.data, [np.nan], mission='Roman', band=band, unit='counts/s',
                      label=f'Mejiro Roman {band} scene', metadata={
                          'data_kind': 'simulated', 'simulator': 'Mejiro', 'scene_backend': scene.backend,
                          'instrument': 'mejiro.instruments.roman.Roman', 'pixel_scale': pixel_scale,
                          'psf_model': 'GAUSSIAN', 'psf_fwhm': psf_fwhm,
                          'detector_effects': 'not included', 'noise_model': 'none',
                          'theta_e': theta_e, 'source_flux': source_flux, 'foreground_flux': foreground_flux})


def draw_roman_population(number_lenses=6, number_galaxies=18, *, seed=2026, detector=1,
                           band='F129', sky_area=0.005, max_attempts=10000, arc_magnitude_limit=None,
                           field_area=None):
    """Draw Mejiro-ready SLSim/SkyPy galaxies with calibrated magnitudes.

    ``sky_area`` [deg^2] sets the parent catalog, not injection abundance.
    Lenses are conditional draws with 0.2--4 arcsec image separation. Parent
    cuts are band<25, 0.1<z<1.5 for deflectors and band<28, 0.5<z<4 for
    sources. The bundled Roman SkyPy configuration supplies luminosity,
    size and shape models. External LOS perturbations are explicitly omitted.
    No count-rate boost is imposed. Injection counts are not a yield forecast.
    Optional ``arc_magnitude_limit`` [AB mag] keeps only lenses whose total
    magnified source is brighter in ``band``, as in SLSim's own selection.
    With ``number_galaxies=None``, the number of field galaxies is a Poisson
    draw from the parent density after the deflector cuts over ``field_area``
    [deg^2]. Galaxies outside 0.1<z<1.5 are then absent from the field.
    Field galaxies are drawn from the parent catalog with replacement, so that
    catalog must cover at least four times ``field_area``.
    """
    import hashlib
    from pathlib import Path
    import astropy.units as u
    from astropy.cosmology import Planck18
    from astropy.table import Table
    import mejiro
    from mejiro.galaxy_galaxy import GalaxyGalaxy
    from mejiro.instruments.roman import Roman
    from slsim.Pipelines.skypy_pipeline import SkyPyPipeline
    from slsim.Deflectors.DeflectorPopulation.all_lens_galaxies import AllLensGalaxies
    from slsim.Sources.SourcePopulation.galaxies import Galaxies
    from slsim.Lenses.lens import Lens
    from slsim.Lenses.lens_pop import area_theta_e_infinity
    from slsim.LOS.los_pop import LOSPop

    if number_galaxies is None and (field_area is None or not np.isfinite(field_area) or field_area <= 0
                                    or not np.isfinite(sky_area) or sky_area < 4 * field_area):
        raise ValueError('Density-based galaxy counts require a positive field_area [deg^2] and '
                         'sky_area >= 4*field_area so parent galaxies are rarely drawn twice')
    if (any(isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0
            for value in (number_lenses, 0 if number_galaxies is None else number_galaxies, seed, max_attempts))
            or (number_galaxies is not None and number_lenses + number_galaxies == 0)
            or max_attempts < number_lenses or not np.isfinite(sky_area) or sky_area <= 0
            or (arc_magnitude_limit is not None and not np.isfinite(arc_magnitude_limit))):
        raise ValueError('Require integer counts/seed, a sufficient attempt budget, and positive sky_area')
    configuration = Path(mejiro.__file__).parent / 'data/skypy/roman_dev' / f'roman_dev_sca{detector:02d}.yml'
    print(f'Reading from {configuration}...')
    config_hash = hashlib.sha256(configuration.read_bytes()).hexdigest()
    previous_state = np.random.get_state()
    systems, records, arc_magnitudes = [], [], []
    try:
        np.random.seed(seed)
        Roman.load_speclite_filters(detector=f'SCA{detector:02d}')
        area = sky_area * u.deg**2
        catalog = SkyPyPipeline(str(configuration), sky_area=area, cosmo=Planck18)
        deflectors = AllLensGalaxies(catalog.red_galaxies, catalog.blue_galaxies,
            {'band': band, 'band_max': 25, 'z_min': 0.1, 'z_max': 1.5}, {}, Planck18, area)
        sources = Galaxies(catalog.blue_galaxies, {'band': band, 'band_max': 28, 'z_min': 0.5, 'z_max': 4.0},
                           Planck18, area, catalog_type='skypy', source_size=None)
        los = LOSPop(los_bool=False)
        attempts = 0
        while len(systems) < number_lenses and attempts < max_attempts:
            attempts += 1
            deflector, source = deflectors.draw_deflector(), sources.draw_source()
            if source.redshift <= deflector.redshift:
                continue
            deflector.update_center(deflector_area=0.01)
            source.update_center(area=area_theta_e_infinity(deflector.theta_e_infinity(cosmo=Planck18)),
                                  reference_position=deflector.deflector_center)
            candidate = Lens(source, deflector, Planck18,
                              los_class=los.draw_los(source.redshift, deflector.redshift))
            if not candidate.validity_test(min_image_separation=0.2, max_image_separation=4.0, mag_arc_limit=None
                                           if arc_magnitude_limit is None else {band: arc_magnitude_limit}):
                continue
            model = GalaxyGalaxy.from_slsim(candidate, name=f'population-lens-{len(systems)}',
                                             bands=[band], backend='chalcedon')
            arc_magnitudes.append(float(np.ravel(candidate.extended_source_magnitude(band, lensed=True))[0]))
            systems.append({'lens_system': model, 'deflector_only': False})
        if len(systems) != number_lenses:
            raise RuntimeError(f'Only {len(systems)}/{number_lenses} lenses accepted in {max_attempts} native draws')
        density = deflectors.deflector_number() / sky_area  # [deg^-2]
        if number_galaxies is None:
            number_galaxies = int(np.random.poisson(density * field_area))
        for index in range(number_galaxies):
            deflector = deflectors.draw_deflector()
            profiles, light = deflector.light_model_lenstronomy(band=band)
            magnitude = float(deflector.magnitude(band))
            model = GalaxyGalaxy(f'population-galaxy-{index}', None,
                {'lens_model_list': ['SIS'], 'lens_light_model_list': profiles,
                 'source_light_model_list': ['GAUSSIAN'], 'lens_redshift_list': [deflector.redshift],
                 'source_redshift_list': [deflector.redshift + 1], 'z_source': deflector.redshift + 1, 'cosmo': Planck18},
                {'kwargs_lens': [{'theta_E': 0.0}], 'kwargs_lens_light': light,
                 'kwargs_source': [{'amp': 0.0, 'sigma': 0.1}], 'kwargs_ps': []},
                physical_params={'magnitudes': {'lens': {band: magnitude}, 'source': {band: 99.0}}}, backend='chalcedon')
            systems.append({'lens_system': model, 'deflector_only': True})
        for index, system in enumerate(systems):
            model = system['lens_system']
            light, source = model.kwargs_lens_light[0], model.kwargs_source[0]
            lensed = not system['deflector_only']
            from scipy.special import gammaincinv

            radii = []
            for profile in (light, source) if lensed else (light,):
                index_sersic = float(profile.get('n_sersic', 1))
                ellipticity = np.hypot(profile.get('e1', 0), profile.get('e2', 0))
                axis_ratio = (1 - ellipticity) / (1 + ellipticity)
                radius = float(profile['R_sersic']) * (
                    gammaincinv(2 * index_sersic, 0.99) / gammaincinv(2 * index_sersic, 0.5))**index_sersic
                radii.append(radius / np.sqrt(axis_ratio))
            theta_e = float(model.physical_params['einstein_radius']) if lensed else 0.0
            support = max(radii[0], theta_e + radii[-1] if lensed else radii[0]) + 33 * 0.11 / 2  # [arcsec]
            render_size = max(65, 2 * int(np.ceil(support / 0.11)) + 1)  # [pixel]
            system['stamp_size'] = render_size
            records.append(dict(object_id=index, kind='strong_lens' if lensed else 'foreground_galaxy',
                theta_e=theta_e, stamp_size=render_size,
                lens_redshift=float(model.z_lens), source_redshift=float(model.z_source) if lensed else np.nan,
                lens_magnitude=float(model.get_lens_magnitude(band)),
                source_magnitude=float(model.get_source_magnitude(band)) if lensed else np.nan,
                arc_magnitude=arc_magnitudes[index] if lensed else np.nan,
                lens_radius=float(light.get('R_sersic', np.nan)), source_radius=float(source.get('R_sersic', np.nan)),
                lens_e1=float(light.get('e1', 0)), lens_e2=float(light.get('e2', 0)),
                source_e1=float(source.get('e1', 0)), source_e2=float(source.get('e2', 0)),
                source_x=float(source.get('center_x', 0)), source_y=float(source.get('center_y', 0))))
    finally:
        np.random.set_state(previous_state)
    truth = Table(rows=records)
    truth.meta.update(generator='SLSim/SkyPy rendered by Mejiro', seed=int(seed), band=band,
                      parent_area_deg2=float(sky_area), skypy_configuration=str(configuration),
                      field_galaxy_density_deg2=float(density),
                      arc_magnitude_limit=None if arc_magnitude_limit is None else float(arc_magnitude_limit),
                      skypy_sha256=config_hash, attempts=attempts, external_los='explicitly omitted',
                      stamp_extent='99 percent analytic Sersic light radius plus Einstein radius and 33-pixel PSF padding',
                      selection='conditional lenses; intrinsic magnitude/redshift cuts in draw_roman_population',
                      normalization='Injection counts are prescribed, not a Roman lens yield forecast')
    return {'systems': systems, 'truth': truth}


def simulate_roman_exposure(size, *, exposure_time, band='F129', detector=1,
                            detector_position=(2048, 2048), seed=2026, psf_oversample=3,
                            psf_size=33, psf_cache_dir=None, noise_realizations=8,
                            field_sources=None, stamp_size=65, field_origin=(0, 0), psf_grid=None,
                            **source_parameters):
    """Simulate a Mejiro Roman STPSF/GalSim exposure without simplified fallback.

    Exposure time uses seconds, detector position pixels. STPSF supplies the
    spatial pixel PSF and Mejiro's GalSim engine adds all its supported Roman
    single-exposure effects. Persistence is omitted by that engine. Rates are
    GalSim output DN divided by exposure time, not background-subtracted data.
    Optional independent noise realizations estimate marginal pixel errors;
    these do not capture the full IPC covariance or model uncertainties.
    ``noise_realizations=0`` returns no error image. Missing packages or STPSF
    reference files raise, never substitute a Gaussian PSF/noise model.
    ``field_sources`` optionally supplies a full square detector field recipe.
    Its sources get spatial STPSF kernels, then detector effects are applied
    once to the assembled noiseless field, not independently to postage stamps.
    Optional ``psf_grid`` [pixel] evaluates each field source's STPSF kernel at
    the center of its grid cell, so field variation is sampled at that spacing.
    """
    from mejiro.instruments.roman import Roman
    from .paths import get_cache_path

    def recipe(values):
        import json
        from astropy.utils.misc import JsonCustomEncoder

        result = {key: value for key, value in values.items() if key != 'lens_system'}
        model = values.get('lens_system')
        if model is not None:
            result['mejiro_model'] = {
                'name': model.name, 'backend': model.backend, 'cosmology': model.cosmo.name,
                'kwargs_model': {key: value for key, value in model.kwargs_model.items() if key != 'cosmo'},
                'kwargs_params': model.kwargs_params, 'physical_params': model.physical_params}
        return json.loads(json.dumps(result, cls=JsonCustomEncoder))

    if (not np.isscalar(exposure_time) or not np.isfinite(exposure_time) or exposure_time <= 0
            or isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 1
            or isinstance(noise_realizations, (bool, np.bool_))
            or not isinstance(noise_realizations, (int, np.integer))
            or noise_realizations < 0 or noise_realizations == 1):
        raise ValueError('Require positive exposure_time/seed and noise_realizations=0 or >=2')
    if psf_grid is not None and (isinstance(psf_grid, (bool, np.bool_))
                                 or not isinstance(psf_grid, (int, np.integer)) or psf_grid < 1):
        raise ValueError('psf_grid must be a positive integer [pixel] or None')
    instrument = Roman()
    parameters = instrument.validate_instrument_params({'detector': detector, 'detector_position': detector_position})
    cache = get_cache_path('roman_psf', cache_dir=psf_cache_dir)
    kernels = {}

    def render(scene_size, position, values):
        spatial = instrument.validate_instrument_params({'detector': detector, 'detector_position': position})
        key = tuple(spatial['detector_position'])
        # Mejiro reads but does not write its PSF cache, so reuse kernels within this exposure.
        if key not in kernels:
            kernels[key] = instrument.get_psf_kwargs(band, detector=spatial['detector'],
                detector_position=spatial['detector_position'], oversample=psf_oversample,
                num_pix=psf_size, check_cache=True, psf_cache_dir=str(cache))
        return _render_mejiro_scene(scene_size, None, band=band, kwargs_psf=dict(kernels[key]),
                                     instrument_params=spatial, **values)

    source_records = None
    if field_sources is None:
        scene = render(size, parameters['detector_position'], source_parameters)
    else:
        if (isinstance(size, (bool, np.bool_)) or not isinstance(size, (int, np.integer)) or size < stamp_size
                or not field_sources or source_parameters):
            raise ValueError('A detector field needs integer size >= stamp_size and a nonempty field_sources recipe')
        source_records = [dict(source) for source in field_sources]
        field = np.zeros((size, size), dtype=float)
        scale = float(instrument.get_pixel_scale(band).value)  # [arcsec pixel^-1]
        for source in source_records:
            column, row = source['column'], source['row']
            if not np.isfinite([column, row]).all() or not (0 <= column <= size - 1 and 0 <= row <= size - 1):
                raise ValueError('Field source centers must lie inside the detector')
            center_column, center_row = int(np.floor(column + 0.5)), int(np.floor(row + 0.5))
            values = {key: value for key, value in source.items() if key not in ('column', 'row', 'stamp_size')}
            source_stamp_size = source.get('stamp_size', stamp_size)
            values.setdefault('theta_e', 0.0)
            values.setdefault('source_flux', 0.0)
            shift_x, shift_y = (column - center_column) * scale, (row - center_row) * scale  # [arcsec]
            values['center_x'] = values.get('center_x', 0.0) + shift_x
            values['center_y'] = values.get('center_y', 0.0) + shift_y
            values['source_x'] = values.get('source_x', 0.05) + shift_x
            values['source_y'] = values.get('source_y', 0.02) + shift_y
            position = np.array([center_column + field_origin[0] + 4, center_row + field_origin[1] + 4])
            if psf_grid is not None:
                position = np.clip((position // psf_grid + 0.5) * psf_grid, 4, 4091)
            position = tuple(int(value) for value in position)
            scene = render(source_stamp_size, position, values)
            left, bottom = center_column - source_stamp_size // 2, center_row - source_stamp_size // 2
            low_column, high_column = max(0, left), min(size, left + source_stamp_size)
            low_row, high_row = max(0, bottom), min(size, bottom + source_stamp_size)
            field[low_row:high_row, low_column:high_column] += scene.data[
                low_row - bottom:high_row - bottom, low_column - left:high_column - left]
        scene.data = field
        scene.num_pix = size
        scene.fov_arcsec = size * scene.pixel_scale
    from mejiro.exposure import Exposure
    from mejiro.engines.galsim_engine import GalSimEngine

    effects = GalSimEngine.defaults('Roman')
    required = ('sky_background', 'detector_effects', 'poisson_noise', 'reciprocity_failure',
                'dark_noise', 'nonlinearity', 'ipc', 'read_noise')
    if not all(effects.get(name) is True for name in required):
        raise ValueError('Mejiro Roman defaults must enable every supported single-exposure effect')
    exposure = Exposure(scene, exposure_time, engine='galsim', engine_params={**effects, 'rng_seed': int(seed)})
    rate = np.array(exposure.data, dtype=float, copy=True) / exposure_time
    effect_summary = {name: float(np.std(getattr(exposure, name).array)) for name in
                      ('sky_background', 'poisson_noise', 'reciprocity_failure', 'dark_noise', 'nonlinearity', 'ipc', 'read_noise')}
    del exposure
    error = None
    if noise_realizations:
        mean, squared = np.zeros_like(rate), np.zeros_like(rate)
        for index in range(noise_realizations):
            draw = Exposure(scene, exposure_time, engine='galsim',
                            engine_params={**effects, 'rng_seed': int(seed) + index + 1})
            values = np.asarray(draw.data, dtype=float) / exposure_time
            difference = values - mean
            mean += difference / (index + 1)
            squared += difference * (values - mean)
            del draw
        error = np.sqrt(np.maximum(squared / (noise_realizations - 1), 0))
    components = {} if not scene.pieces else {
        'noiseless_lens_rate': scene.lens_surface_brightness.tolist(),
        'noiseless_source_rate': scene.source_surface_brightness.tolist(),
        'component_units': 'count/s/pixel before detector effects; not noisy data'}
    return ImageStack(rate, [np.nan], error=error, mission='Roman', band=band, unit='DN/s',
                      label=f'Mejiro Roman {band}, STPSF and GalSim', metadata={
                          'data_kind': 'simulated', 'simulator': 'Mejiro', 'scene_backend': scene.backend,
                          'psf_model': 'STPSF', 'psf_oversample': psf_oversample, 'psf_size': psf_size,
                          'detector_engine': 'GalSim', 'detector_effects': list(required),
                          'persistence': 'not supported for a single exposure by this engine',
                          'detector': parameters['detector'], 'detector_position': parameters['detector_position'],
                          'exposure_time': float(exposure_time), 'seed': int(seed),
                          'noise_realizations': int(noise_realizations),
                          'error_model': 'Monte Carlo marginal standard deviation; correlations not retained',
                          'pixel_scale': scene.pixel_scale, 'psf_cache_dir': str(cache), 'psf_grid': psf_grid,
                          'psf_kernel': scene.psf_class.kernel_point_source.tolist()
                          if source_records is None or len(source_records) == 1 else None,
                          'source_parameters': recipe(source_parameters),
                          'sources': None if source_records is None else [recipe(source) for source in source_records],
                          'field_origin': list(field_origin), 'science_to_detector_offset': [4, 4],
                          'stamp_size': stamp_size if source_records is not None else size,
                          'detector_stage': 'applied once to the assembled exposure',
                          'effect_standard_deviation_DN': effect_summary, **components})


def simulate_roman_field(shape, sources, *, stamp_size=65, band='F129', psf_fwhm=0.15,
                         background=0.3, noise_sigma=0.025, seed=2026):
    """Place Mejiro Roman scenes on a detector grid and add explicit toy noise.

    ``sources`` contains detector ``column``/``row`` [pixel] and optional
    :func:`simulate_roman_lens` parameters. Background and independent Gaussian
    noise sigma use count/s/pixel. This builds a source-injection field, not a
    survey population or Mejiro detector-effects exposure. Mejiro renders every
    source; Lygos only places its pixels, clips detector boundaries, and adds
    the stated noise. Source positions and parameters are retained in metadata.
    """
    if (len(shape) != 2 or any(isinstance(value, (bool, np.bool_))
                              or not isinstance(value, (int, np.integer)) or value < 3 for value in shape)
            or not np.isfinite([background, noise_sigma]).all() or background < 0 or noise_sigma <= 0
            or isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0):
        raise ValueError('Require integer detector dimensions, nonnegative background/seed, and positive noise sigma')
    from mejiro.instruments.roman import Roman

    pixel_scale = float(Roman().get_pixel_scale(band).value)  # [arcsec pixel^-1]
    source_records = [dict(source) for source in sources]
    for source in source_records:
        if not np.isfinite([source['column'], source['row']]).all() or not (
                0 <= source['column'] <= shape[1] - 1 and 0 <= source['row'] <= shape[0] - 1):
            raise ValueError('Source centers must be finite detector coordinates inside the field')
    image = np.full(shape, float(background))
    for source in source_records:
        parameters = {key: value for key, value in source.items() if key not in ('column', 'row')}
        column, row = int(np.floor(source['column'] + 0.5)), int(np.floor(source['row'] + 0.5))
        parameters.setdefault('theta_e', 0.0)
        parameters.setdefault('source_flux', 0.0)
        shift_x, shift_y = (source['column'] - column) * pixel_scale, (source['row'] - row) * pixel_scale  # [arcsec]
        parameters['center_x'] = parameters.get('center_x', 0.0) + shift_x
        parameters['center_y'] = parameters.get('center_y', 0.0) + shift_y
        parameters['source_x'] = parameters.get('source_x', 0.05) + shift_x
        parameters['source_y'] = parameters.get('source_y', 0.02) + shift_y
        scene = simulate_roman_lens(stamp_size, psf_fwhm, band=band, **parameters)
        pixel_scale = scene.metadata['pixel_scale']
        left, bottom = column - stamp_size // 2, row - stamp_size // 2
        low_column, high_column = max(0, left), min(shape[1], left + stamp_size)
        low_row, high_row = max(0, bottom), min(shape[0], bottom + stamp_size)
        image[low_row:high_row, low_column:high_column] += scene.flux[0,
            low_row - bottom:high_row - bottom, low_column - left:high_column - left]
    image += np.random.default_rng(seed).normal(0, noise_sigma, shape)
    return ImageStack(image, [np.nan], error=np.full(shape, float(noise_sigma)), mission='Roman', band=band,
                      unit='counts/s', label=f'Mejiro Roman {band} simulated field', metadata={
                          'data_kind': 'simulated', 'simulator': 'Mejiro', 'scene_backend': 'chalcedon',
                          'sources': source_records, 'stamp_size': stamp_size, 'pixel_scale': pixel_scale,
                          'psf_model': 'GAUSSIAN', 'psf_fwhm': psf_fwhm, 'background': background,
                          'noise_sigma': noise_sigma, 'seed': int(seed),
                          'noise_model': 'independent Gaussian, added by Lygos', 'detector_effects': 'not included'})


def render_lens_image(size, pixel_scale, psf_fwhm, *, theta_e=0.8, source_x=0.05,
                       source_y=0.02, source_sigma=0.09, source_flux=1.0,
                       foreground_sigma=0.25, foreground_flux=2.0,
                       center_x=0.0, center_y=0.0, psf_kernel=None):
    """Render a SIS lens and circular Gaussian source/foreground with Chalcedon.

    All angles are in arcsec, pixel_scale in arcsec/pixel, and integrated
    unlensed source and foreground fluxes in the desired image flux unit.
    The Gaussian PSF is an illustrative approximation, not a Roman PSF model.
    ``theta_e=0`` renders the unlensed comparison. Pixel integration uses a
    factor of two supersampling in each direction.
    """
    from chalcedon import ImageModel, LensModel, LightModel, PixelGrid, PSF

    if (isinstance(size, (bool, np.bool_)) or not isinstance(size, (int, np.integer)) or size < 3
            or not np.isfinite([pixel_scale, psf_fwhm, theta_e, source_sigma, foreground_sigma,
                               source_flux, foreground_flux, source_x, source_y, center_x, center_y]).all()
            or min(pixel_scale, psf_fwhm, source_sigma, foreground_sigma) <= 0
            or min(theta_e, source_flux, foreground_flux) < 0):
        raise ValueError('Require finite parameters, positive scales, nonnegative radius and fluxes')
    origin = -(size - 1) * pixel_scale / 2  # [arcsec]
    grid = PixelGrid(size, size, origin, origin, np.eye(2) * pixel_scale)
    lens = LensModel(['SIS'] if theta_e else [])
    psf = (PSF(psf_type='GAUSSIAN', fwhm=psf_fwhm) if psf_kernel is None
            else PSF(psf_type='PIXEL', kernel_point_source=np.asarray(psf_kernel, dtype=float)))
    renderer = ImageModel(grid, psf, lens,
                          LightModel(['GAUSSIAN']), LightModel(['GAUSSIAN']),
                          kwargs_numerics={'supersampling_factor': 2})
    mass = [{'theta_E': theta_e, 'center_x': center_x, 'center_y': center_y}] if theta_e else []
    source = [{'amp': source_flux, 'sigma': source_sigma, 'center_x': source_x, 'center_y': source_y}]
    foreground = [{'amp': foreground_flux, 'sigma': foreground_sigma,
                   'center_x': center_x, 'center_y': center_y}]
    return renderer.image(mass, source, foreground)


def fit_lens_cutout(cutout, *, pixel_scale, psf_fwhm, max_nfev=150, psf_kernel=None):
    """Fit SIS+Gaussian light and an unlensed Gaussian comparison by least squares.

    Angles use detector axes in arcsec, not sky RA/Dec. ERR and the supplied
    Gaussian PSF FWHM [arcsec] are required. Independent Gaussian pixel errors
    are assumed. Returns best-fit images, residuals, chi-square, BIC difference
    (positive favors the lens), optimizer status and parameters. This restricted
    fit has no posterior uncertainties and cannot confirm a lens or infer
    dark-matter substructure. Correlated resampling noise is not modeled.
    """
    from scipy.ndimage import gaussian_filter
    from scipy.optimize import least_squares, lsq_linear

    image = cutout.stack.flux[0]
    if cutout.stack.error is None:
        raise ValueError('Lens modeling requires an ERR image')
    if not np.isfinite([pixel_scale, psf_fwhm]).all() or min(pixel_scale, psf_fwhm) <= 0:
        raise ValueError('pixel_scale and psf_fwhm must be finite and positive')
    valid = cutout.valid
    if valid.sum() <= 10:
        raise ValueError('Lens modeling needs more than ten usable pixels')
    error = cutout.stack.error[0][valid]
    size = image.shape[0]
    extent = (size - 1) * pixel_scale / 2  # [arcsec]
    rows, columns = np.indices(image.shape)
    center_region = valid & (np.abs(columns - (size - 1) / 2) <= size / 4) & (
        np.abs(rows - (size - 1) / 2) <= size / 4)
    if not center_region.any():
        raise ValueError('Lens modeling needs usable central pixels')
    smooth = gaussian_filter(np.where(valid, image - np.median(image[valid]), 0), max(1, size / 8))
    peak_row, peak_column = np.unravel_index(np.where(center_region, smooth, -np.inf).argmax(), image.shape)
    center_x = (peak_column - (size - 1) / 2) * pixel_scale  # [arcsec]
    center_y = (peak_row - (size - 1) / 2) * pixel_scale  # [arcsec]
    bright_row, bright_column = np.unravel_index(np.where(center_region, image, -np.inf).argmax(), image.shape)
    target = image[valid] / error

    def solve(lensed):
        lower = [pixel_scale / 4, -extent, -extent, pixel_scale / 4, -extent, -extent, pixel_scale / 2]
        upper = [extent * 0.8, extent, extent, extent / 2, extent, extent, extent]

        def evaluate(parameters):
            radius, source_x, source_y, source_sigma, lens_x, lens_y, foreground_sigma = parameters
            options = dict(theta_e=radius if lensed else 0.0, source_x=source_x, source_y=source_y,
                           source_sigma=source_sigma, center_x=lens_x, center_y=lens_y,
                           foreground_sigma=foreground_sigma)
            source = render_lens_image(size, pixel_scale, psf_fwhm, source_flux=1,
                                       foreground_flux=0, psf_kernel=psf_kernel, **options)
            foreground = render_lens_image(size, pixel_scale, psf_fwhm, source_flux=0,
                                           foreground_flux=1, psf_kernel=psf_kernel, **options)
            design = np.column_stack([source[valid], foreground[valid], np.ones(valid.sum())]) / error[:, None]
            amplitudes = lsq_linear(design, target, bounds=([0, 0, -np.inf], [np.inf]*3)).x
            model = amplitudes[0] * source + amplitudes[1] * foreground + amplitudes[2]
            return (model[valid] - image[valid]) / error, model, amplitudes

        best = None
        for fraction in ((0.2, 0.45, 0.7) if lensed else (0.2,)):
            initial = [extent * fraction, center_x + pixel_scale / 2, center_y,
                       pixel_scale, center_x, center_y, max(pixel_scale, min(2 * pixel_scale, extent / 6))]
            if not lensed:
                initial[1] = (bright_column - (size - 1) / 2) * pixel_scale
                initial[2] = (bright_row - (size - 1) / 2) * pixel_scale
            initial = np.clip(initial, np.asarray(lower) + 1e-8, np.asarray(upper) - 1e-8)
            if lensed:
                result = least_squares(lambda parameters: evaluate(parameters)[0], initial,
                                       bounds=(lower, upper), max_nfev=max_nfev)
            else:
                result = least_squares(lambda parameters: evaluate(np.r_[0.0, parameters])[0], initial[1:],
                                       bounds=(lower[1:], upper[1:]), max_nfev=max_nfev)
            parameters = result.x if lensed else np.r_[0.0, result.x]
            residual, model, amplitudes = evaluate(parameters)
            chisq = float(residual @ residual)
            item = dict(parameters=dict(zip(('theta_e', 'source_x', 'source_y', 'source_sigma',
                                              'center_x', 'center_y', 'foreground_sigma'), parameters)),
                        source_flux=float(amplitudes[0]), foreground_flux=float(amplitudes[1]),
                        background=float(amplitudes[2]), model=model, residual=image - model,
                        chi2=chisq, success=bool(result.success), message=result.message,
                        bic=chisq + (10 if lensed else 9) * np.log(valid.sum()))
            if best is None or chisq < best['chi2']:
                best = item
        return best

    lens, unlensed = solve(True), solve(False)
    return {'lens': lens, 'unlensed': unlensed, 'delta_bic': unlensed['bic'] - lens['bic'],
            'valid': valid.copy(), 'pixel_scale': pixel_scale, 'psf_fwhm': psf_fwhm,
            'success': lens['success'] and unlensed['success']}


def search_roman_lenses(stack, *, threshold, size=65, overlap=None, margin=None, classifier=None,
                         model_candidates=True, psf_fwhm=None, pixel_scale=None,
                         min_valid_fraction=0.8, merge_radius=None, max_models=None):
    """Classify every tile and optionally fit candidates from one Roman exposure.

    ``threshold`` is required because no survey completeness or contamination
    threshold is established. The default score is annular excess S/N. A custom
    ``classifier(LensCutout) -> float`` can instead return a trained model score
    (larger means more lens-like). Masked pixels must be handled by that callable.
    Every tile appears in ``catalog``, including unusable tiles. Overlapping
    detections remain in the catalog. Optional ``merge_radius`` [detector pixel]
    associates default-classifier centers with the highest-scoring nearby
    representative, without transitive linking. Choose it from localization
    errors; too large a radius can merge distinct systems. Custom scalar
    classifiers do not supply centers and cannot use this association option.
    ``max_models`` optionally limits fits after ranking and association.
    Images are streamed tile-by-tile, but selected fit images are kept in memory.
    ``margin`` [pixel] sets the protected radius plus context around each
    system; the default is ``size//4``. The implied overlap is twice that
    margin. Detector-edge losses and classification incompleteness remain.
    """
    from astropy.table import Table
    from astropy.wcs.utils import proj_plane_pixel_scales

    if not np.isfinite(threshold) or not np.isfinite(min_valid_fraction) or not 0 < min_valid_fraction <= 1:
        raise ValueError('Require a finite threshold and 0 < min_valid_fraction <= 1')
    if len(stack) != 1 or stack.quality[0] != 0:
        raise ValueError('Provide exactly one exposure with a zero frame quality flag')
    if merge_radius is not None:
        if (isinstance(merge_radius, (bool, np.bool_)) or not np.isscalar(merge_radius)
                or not np.isfinite(merge_radius) or merge_radius <= 0):
            raise ValueError('merge_radius must be positive [pixel]')
        if classifier is not None:
            raise ValueError('Center association requires the default classifier, not a scalar custom classifier')
    if max_models is not None and (isinstance(max_models, (bool, np.bool_))
                                   or not isinstance(max_models, (int, np.integer)) or max_models < 0):
        raise ValueError('max_models must be a nonnegative integer or None')
    if model_candidates:
        if psf_fwhm is None or not np.isfinite(psf_fwhm) or psf_fwhm <= 0:
            raise ValueError('Modeling requires a positive Gaussian psf_fwhm [arcsec]')
        if stack.error is None:
            raise ValueError('Modeling requires an ERR image')
        if pixel_scale is None:
            if stack.wcs is None:
                raise ValueError('Modeling requires a WCS or explicit pixel_scale [arcsec/pixel]')
            scales = proj_plane_pixel_scales(stack.wcs.celestial) * 3600  # [arcsec pixel^-1]
            if not np.allclose(scales, scales[0], rtol=0.01):
                raise ValueError('Modeling requires square pixels or a resampled image')
            pixel_scale = float(np.mean(scales))
        if not np.isfinite(pixel_scale) or pixel_scale <= 0:
            raise ValueError('pixel_scale must be positive [arcsec/pixel]')
    plan = plan_lens_tiles(stack.shape[1:], size, overlap, margin=margin)
    overlap, margin = plan.meta['overlap'], plan.meta['margin']
    records, models = [], {}
    for index, cutout in enumerate(iter_lens_cutouts(stack, size, overlap, margin=margin)):
        column, row = cutout.origin
        center_column, center_row = column + (size - 1) / 2, row + (size - 1) / 2
        sky = None if stack.wcs is None else stack.wcs.pixel_to_world(center_column, center_row)
        record = dict(cutout_id=index, column=column, row=row, ra=np.nan if sky is None else sky.ra.deg,
                      dec=np.nan if sky is None else sky.dec.deg, valid_fraction=float(cutout.valid.mean()),
                      score=np.nan, classification='unusable', classification_message='',
                      candidate_column=np.nan, candidate_row=np.nan, candidate_ra=np.nan, candidate_dec=np.nan,
                      ring_radius=np.nan, candidate_group=-1, representative=False,
                      fit_status='not_selected', fit_message='')
        if cutout.valid.any() and cutout.valid.mean() >= min_valid_fraction:
            if classifier is None:
                try:
                    features = annular_lens_features(cutout)
                except ValueError as error:
                    record['classification_message'] = str(error)
                    records.append(record)
                    continue
                score = features['score']
                source_column, source_row = column + features['center_column'], row + features['center_row']
                source_sky = None if stack.wcs is None else stack.wcs.pixel_to_world(source_column, source_row)
                record.update(candidate_column=source_column, candidate_row=source_row, ring_radius=features['radius'],
                              candidate_ra=np.nan if source_sky is None else source_sky.ra.deg,
                              candidate_dec=np.nan if source_sky is None else source_sky.dec.deg)
            else:
                score = float(classifier(cutout))
            if not np.isfinite(score):
                raise ValueError('classifier must return a finite scalar score')
            selected = score >= threshold
            record.update(score=score, classification='lens_candidate' if selected else 'non_lens')
        records.append(record)
    selected = [index for index, record in enumerate(records) if record['classification'] == 'lens_candidate']
    selected.sort(key=lambda index: -records[index]['score'])
    tree = None
    if merge_radius is not None and selected:
        from scipy.spatial import cKDTree

        tree = cKDTree([(records[index]['candidate_column'], records[index]['candidate_row']) for index in selected])
    representatives = []
    for position, index in enumerate(selected):
        if records[index]['candidate_group'] >= 0:
            continue
        group = len(representatives)
        representatives.append(index)
        records[index].update(candidate_group=group, representative=True,
                              fit_status='budget_excluded' if model_candidates else 'disabled')
        if tree is not None:
            neighbors = tree.query_ball_point(tree.data[position], merge_radius)
            for neighbor in neighbors:
                other = selected[neighbor]
                if other != index and records[other]['candidate_group'] < 0:
                    records[other].update(candidate_group=group, fit_status='duplicate')
    to_model = representatives[:max_models] if model_candidates else []
    wanted = set(to_model)
    for index, cutout in enumerate(iter_lens_cutouts(stack, size, overlap, margin=margin)):
        if not wanted:
            break
        if index not in wanted:
            continue
        try:
            model = fit_lens_cutout(cutout, pixel_scale=pixel_scale, psf_fwhm=psf_fwhm,
                                    psf_kernel=stack.metadata.get('psf_kernel'))
            models[index] = model
            records[index]['fit_status'] = 'success' if model['success'] else 'not_converged'
            records[index]['fit_message'] = model['lens']['message'] + ' / ' + model['unlensed']['message']
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
            records[index].update(fit_status='failed', fit_message=str(error))
        wanted.remove(index)
    catalog = Table(rows=records)
    catalog.meta.update(score_name='annular_excess_snr' if classifier is None else 'user_classifier',
                        threshold=float(threshold), size=size, overlap=overlap, margin=margin,
                        merge_radius=merge_radius, max_models=max_models,
                        source=str(stack.metadata.get('path', stack.label)),
                        data_kind=stack.metadata.get('data_kind', 'unspecified'),
                        interpretation='Candidates require follow-up. Scores are not lens probabilities.')
    candidates = catalog[catalog['representative']].copy()
    candidates.sort('candidate_group')
    return {'catalog': catalog, 'models': models, 'candidates': candidates}