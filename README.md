# Lygos

## Overview
I start with the pixels when tracing a light curve back to its image. Lygos retrieves image time series from the Transiting Exoplanet Survey Satellite (TESS) and the Nancy Grace Roman Space Telescope, then extracts TESS light curves with image-based photometry. A neighboring star can contribute flux to a target aperture, so the pixels show who shares it. Documentation is at https://lygos.readthedocs.io, with its source in `docs/`.

Run `python -m pytest -q` from the checkout to execute the tests. The project
uses pytest's importlib mode by default, allowing test directories from multiple
checkouts to be collected together even when test filenames match.

## Images from TESS and Roman
Lygos represents retrieved images as `ImageStack` objects. Each stack holds a time-ordered image cube, times, and quality flags, and can include uncertainties and sky coordinates. TESSCut returns one stack per sector. Background subtraction, difference imaging, variability maps, apertures, aperture photometry, centroids, plots, and animations use the same stack interface.

| Product | Source | Function |
| --- | --- | --- |
| TESS cutouts | MAST TESSCut | `get_tess_cutout` |
| TESS full-frame images | public MAST bucket on Amazon Web Services | `get_tess_ffi`, `get_tess_ffi_cutout` |
| Roman detector images | OpenUniverse 2024 simulation at IRSA | `read_roman_image` |
| Roman cutout time series | OpenUniverse 2024 simulation at IRSA | `get_roman_cutout` |

## Roman strong-lens search

I can search a Roman detector image for strong-lens candidates with
`search_roman_lenses`. It tiles a single-exposure `ImageStack`, preserves cutout
WCS, uncertainties, and bad-pixel flags, and records a classification for every
tile. `simulate_roman_exposure` generates Mejiro Roman images with spatial
STPSF PSFs and GalSim detector effects. Install
`pip install '.[lenses,simulation,detector]'` and the official STPSF reference
data. The examples use all supported single-exposure effects, including sky,
photon noise, reciprocity failure, dark current, nonlinearity, IPC, read noise,
gain, and quantization. No separate Gaussian noise is added. Persistence is
not supported by this single-exposure engine. `simulate_roman_lens` and
`simulate_roman_field` remain explicitly simplified low-level utilities.
Use the registered **Lygos Roman (STPSF + GalSim)** kernel, backed here by
`/Users/tdaylan/.venvs/lygos-roman-detector/bin/python`. Its `STPSF_PATH` points
to versioned reference files. Missing detector dependencies/data raise errors.
`read_roman_image` remains an optional reader of the separate OpenUniverse
archive, not the default lens-search simulator. `read_roman_fits`
accepts local observed or simulated FITS arrays with caller-specified provenance.
It preserves their units unless exposure normalization is requested. Native
Roman ASDF data models are not read by this FITS adapter.

I choose overlap from the required system extent rather than rely on a lens
landing near a window center. `plan_lens_tiles` evenly distributes edge-anchored
windows and protects a caller-supplied `margin` on every side. For 65-pixel
windows and a 16-pixel margin, the maximum step is 33 pixels. Every center
outside the detector's 16-pixel edge band is inside a protected window. This
uses the minimum number of windows per axis for this fixed-size Cartesian
scheme. Larger lenses need larger margins or windows, and detector-edge losses
remain. The synthetic example now places its lens at an old four-window corner
and verifies that overlap recovers it.

The [full-frame tiling notebook](examples/roman_strong_lenses/roman_ffi_tiling.ipynb)
compares tiling choices on a 4088 by 4088 Mejiro STPSF/GalSim detector exposure,
with fixed sky subregions and a separate coverage map. Rectangular windows
are added in batches, and their usable interiors accumulate in green while
the sky stays at identical coordinates. No source-like marker moves. This is
a prescribed simulated field, not an observed Roman exposure or survey population.

Its source properties now come from `draw_roman_population`, using the native
SLSim/SkyPy route and Mejiro's Roman galaxy configuration. Elliptical mass/light
profiles, source alignments, redshifts, sizes, and F129 AB magnitudes vary
between draws. Mejiro converts magnitudes through the Roman detector zeropoint,
without a hand-set count-rate boost. Per-object rendering extents include the
99% analytic Sersic light radius plus lens/PSF padding. Install the additional
`population` extra for this example. The verified runtime uses NumPy 2.3.5
because SLSim 0.1.1 uses an API removed in NumPy 2.4.

The saved population truth table records the actual draws and selection. The
gallery uses common scales and separates noisy detector data from noiseless
source truth. Faint arcs are not brightened until they become visible. These
are conditional, smooth-galaxy model draws, not a fully empirical morphology
catalog. External line-of-sight perturbations are explicitly omitted, and the
six injected lenses are not a Roman lens-count forecast. The repeated SIS
grid in the separate validation notebook remains a controlled recovery test,
not the population model used for the FFI.

![Actual noisy population draws and explicitly labeled noiseless source truth on shared scales](examples/roman_strong_lenses/visuals/roman_population_gallery.png)

![Protected overlap on a Mejiro Roman source-injection field](examples/roman_strong_lenses/visuals/roman_ffi_tiling_animation.gif)

### Which cutouts find the most lenses?

The [cutout strategy notebook](examples/roman_strong_lenses/roman_cutout_strategies.ipynb)
asks how I should slice a full Roman detector before classification. It renders
40 SLSim/SkyPy lenses, conditional on a magnified source brighter than F129 = 23 AB,
among a Poisson number of F129<25 field galaxies at the SkyPy density for one
detector. STPSF kernels are sampled every 1024 pixels and GalSim applies the
detector effects once. Forty lenses per detector is an injection count chosen
for statistics, not a Roman abundance.

`explore_cutout_designs` then compares regular grids over cutout size and
overlap with cutouts centered on galaxies that `detect_roman_sources` finds
brighter than an F129 magnitude limit. For each design it records whether every
lens fits wholly inside some cutout, whether the classifier recovers it at the
right position, how many cutouts were classified, and the classified pixels
per detector pixel.
`recommend_lens_tiling` sets the protected margin from the 95th percentile of
$\theta_E + 2R_\mathrm{src} + \mathrm{FWHM}_\mathrm{PSF}$ and the overlap to
twice that margin. The full search with the recommended grid then models the
top candidates.

Geometry is where the design matters most. Non-overlapping grids fully contain
only 4/40 lenses with 33-pixel cutouts and 24/40 with 97-pixel cutouts. The
grid derived from lens sizes (127 pixels, 42-pixel overlap) contains 39/40 with
2304 cutouts and 2.2 classified pixels per detector pixel. A 65-pixel grid with
a 32-pixel overlap needs 15,129 cutouts for 38/40. Centering 97-pixel cutouts on
the 739 galaxies brighter than F129 = 23 AB contains all 40 lenses at 0.42
classified pixels per pixel, while a 21 AB limit contains only 26/40.

Every cutout of every design is classified, and each design gets the threshold
that leaves at most 20 distinct false systems on the detector. At that
contamination no design recovers more than 6/40 lenses. Only 16 lenses have
Einstein radii of at least 3 pixels, the smallest ring the annular score tests.
The four top-ranked systems modeled in the full search are bright non-lensed
galaxies. Recovery here is limited by the illustrative classifier, not by the
cutouts, and every fraction carries a binomial uncertainty of $\sim\pm0.07$.

![Lens containment, recovery, and cost over cutout size, overlap, and magnitude limit](examples/roman_strong_lenses/visuals/roman_cutout_strategies_designs.png)

![Cutout designs slicing the same simulated Roman detector](examples/roman_strong_lenses/visuals/roman_cutout_strategies_sweep_animation.gif)

![Individual lenses and every recommended-grid cutout containing them](examples/roman_strong_lenses/visuals/roman_cutout_strategies_lenses_animation.gif)

Install the modeling extra with `pip install '.[lenses]'`. The
[synthetic lens notebook](examples/roman_strong_lenses/roman_strong_lenses.ipynb)
runs the complete workflow offline and compares a recovered Einstein radius
with the injection. The
[local detector notebook](examples/roman_strong_lenses/local_roman_frame.ipynb)
searches a supplied FITS image and saves the classifications, fit images,
residuals, masks, and parameter summaries. Both notebooks also save an overview
figure and a looping GIF through `visualize_lens_search`. The animation follows
sampled detector tiles through extraction, classification, and the actual
unlensed and lensed model comparisons. It replays stored results rather than
optimizer iterations.

![Synthetic detector tiles, classification scores, lens model, and residuals](examples/roman_strong_lenses/visuals/roman_lens_search_overview.png)

![Animated synthetic cutout extraction, classification, and lens modeling](examples/roman_strong_lenses/visuals/roman_lens_search_workflow.gif)

The built-in classifier measures annular excess light, not lens probability.
It now rejects clipped dominant peaks outside a tile's protected interior and
excludes annuli that cross its edge. Masked pixels are excluded from both
centering and scoring. The catalog retains measured source pixel/sky positions
separately from tile centers. Set `merge_radius` in detector pixels to associate
overlapping detections with their highest-scoring representative, and set
`max_models` to limit fitting after ranking. `result['catalog']` retains every
tile, while `result['candidates']` lists representatives in score order. Both
options default to no association or limit; a large association radius can
merge distinct nearby systems. Scalar custom classifiers lack measured centers
and cannot use this association option.

The [injection and confuser notebook](examples/roman_strong_lenses/roman_lens_validation.ipynb)
tests 27 prescribed Mejiro SIS injections and four non-lensed tests through
STPSF and GalSim. Artificial ring, blended light, and streak fixtures enter
before PSF convolution and detector simulation. They are confusers, not added
detector physics. Its saved
overview and animation retain misses, false selections, localization errors,
and fit failures. The
non-lensed ring can be selected and admit a converged SIS fit. That is a useful
failure of morphology-only identification, not observed Roman performance.
The saved table gives the actual recovery and fit outcomes for the current
detector exposures. Marginal pixel errors come from independent detector
realizations and do not retain IPC covariance. Small-scene fits use the actual
STPSF pixel kernel, but do not jointly forward-model nonlinear detector effects.

![Prescribed injection recovery, confuser selections, and localization errors](examples/roman_strong_lenses/visuals/roman_lens_validation_overview.png)

Supply a threshold established for your data, or pass a trained classifier.
Selected tiles are fitted with Chalcedon's PSF-convolved singular isothermal
sphere plus Gaussian source and foreground light, alongside an unlensed
comparison. These restricted fits provide candidate models without posterior
uncertainties. Every overlapping tile remains available, including associated
duplicates and candidates excluded by a fitting budget. The tests use synthetic
pixels, including the observed-format input path, and do not establish
performance on observed Roman images or realistic survey contamination.

## Rubin DP2 RGB composites
I also provide helpers for static Rubin Data Preview 2 deep-coadd FITS images. The
caller supplies the saved images and their WCS metadata; Lygos reads each band,
aligns them onto a reference grid, makes a Lupton RGB composite, and draws it into
an existing Matplotlib axis. Lygos does not retrieve the DP2 coadds. The
`LSSTNearbyGalaxies` project uses this API for its nearby-galaxy composites.

Live archive checks on October 25, 2026 retrieved measured TESS sector 14
cutouts, a full 2048-by-2048 TESS detector image with uncertainties, and small
sections read directly from two FFIs. The Roman checks used OpenUniverse 2024
J129 simulations, including two aligned 11-by-11 cutouts and a full
4088-by-4088 detector image with uncertainties and pixel flags. The Roman
portion exercises the simulation-product reader with simulated data. Background
subtraction preserved the original cubes, and native GIF generation retained
fixed frame dimensions.

No archive account is needed. Cutout methods limit the requested image area.
TESS FFI methods use remote section reads. Compressed Roman products are
streamed and decompressed through the needed detector rows. Those transfers
include headers and intervening rows. Full-detector readers transfer the full
image products.

In the `init` workflow, TESS sectors are marked available from the loaded
TESSCut or SPOC products. This reflects the products at hand and does not
establish archive completeness or forecast future coverage. With
`boolfasttpxf=True`, selected fast SPOC target-pixel files are labeled as
20-second cadence; standard target-pixel files are labeled as two-minute cadence.
An explicit `numbside=[11]` can use available target-pixel files; other explicit
sizes use the TESSCut full-frame-image path. SPOC discovery and downloads are
skipped when no TESS instrument can use a target-pixel file.
SPOC light curves and target-pixel files are paired by observation ID and
product filename. Missing, ambiguous, or unsuccessful downloads raise an error.
MAST observation distances must be finite and nonnegative; the SPOC lookup
uses only rows with zero reported separation.
For a catalog-backed target, `nametarg` alone cannot identify a sky position.
Supply a TIC or TOI identifier, a MAST key, or sky coordinates instead. The
fully synthetic and Earth-specific paths retain their existing handling. A
coordinate-only target is added to the reference catalog with an unknown TIC
identifier, while nearby catalog identifiers remain intact. Moving-target
ephemeris tracking is not implemented by this check.
`limttimeignoqual=[start, end]` ignores TESS quality flags strictly inside the
given BJD interval. Its bounds must be finite real numbers with `start < end`.
The positive-count screen still applies inside that interval. Observed frames
with nonfinite timestamps are excluded even when quality masking is disabled.
Returned quality flags follow the same cadence selection as times and pixels.
For a single sector with no usable cadences, these arrays are empty.
In tested two-sector TESSCut runs with `boolfitt=False`, per-sector times,
quality flags, and cadence counts also remain aligned when either sector has no
usable cadences. The returned `cntpdata` cube holds the last processed sector,
not a separate cube for every sector. `get_tess_cutout` returns sector stacks
when separate image cubes are needed.

```python
import lygos

stack = lygos.get_tess_cutout("RR Lyr", sector=14, size=15)[0].good()
aperture = stack.threshold_aperture(threshold=5.0)
lygos.animate_stack(stack.select(slice(0, 120)), "rrlyr", aperture=aperture,
                    light_curve=stack.select(slice(0, 120)).aperture_photometry(aperture))

column, row = stack.pixel_of(lygos.resolve_coordinate("RR Lyr"))
vertices = [(column - 4, row - 3), (column + 3, row - 3), (column + 4, row + 1),
            (column + 2, row + 4), (column - 4, row + 3)]
custom_aperture = stack.polygon_aperture(vertices)
custom_light_curve = stack.aperture_photometry(custom_aperture)

roman = lygos.get_roman_cutout((9.6632, -43.88128), band="J129", size=41, mjd_range=(62150, 62550))
lygos.animate_stack(roman.subtract_background(), "supernova", difference=True)
```

![Roman J129 difference images of a simulated Type Ia supernova with its light curve](examples/roman_time_domain_supernova/visuals/roman_supernova_difference_animation.gif)

### Transit and phase-curve image residuals

The [TOI-1233 and WASP-121 b example](examples/tess_median_subtracted_transits/run.ipynb)
downloads public TESSCut pixel time series for TIC 260647166 in Sector 10 and
TIC 22529346 in Sector 7. It animates each stack after subtracting its temporal
median, using one symmetric image scale and an aperture light curve marked at
the current frame. A companion phase-folded plot separates individual exposures
from median phase bins so the transit and orbital modulation can be inspected
without high outliers setting the plot range. Run
`python examples/tess_median_subtracted_transits/run.py --target both` to
retrieve the images and write timestamped GIFs, phase curves, and provenance
manifests. These are observed TESSCut images and aperture fluxes. The phase fold
is a visualization of known ephemerides, not a new detection.
I use the animation to keep the pixel-level context that aperture photometry
compresses into one flux value per exposure.
I save the folded curve as a 300-dpi PNG by default. Pass `--typefileplot pdf` to
save a PDF instead. The median-subtracted animation remains a GIF.

| TOI-1233 b transit | WASP-121 b transit and phase curve |
|---|---|
| ![TOI-1233 Sector 10 TESSCut aperture flux folded on the published planet-b ephemeris](examples/tess_median_subtracted_transits/visuals/toi1233_sector10_20261109_135314_phase_folded.png) | ![WASP-121 b Sector 7 TESSCut aperture flux folded on its published ephemeris](examples/tess_median_subtracted_transits/visuals/wasp121b_sector7_20261109_135314_phase_folded.png) |

I fold TOI-1233 on the published ephemeris from [Daylan et al. (2021a)](https://doi.org/10.3847/1538-3881/abd73e). I use the published WASP-121 b ephemeris from [Daylan et al. (2021b)](https://doi.org/10.3847/1538-3881/abd8d2). The plotted flux points are measured TESSCut aperture photometry.

[TOI-1233 median-subtracted image animation](examples/tess_median_subtracted_transits/visuals/toi1233_sector10_20261109_135314_median_subtracted.gif) and [WASP-121 b median-subtracted image animation](examples/tess_median_subtracted_transits/visuals/wasp121b_sector7_20261109_135314_median_subtracted.gif).
The paired provenance JSON files record the cached TESSCut names and SHA-256 hashes.

Examples in `examples/tess_cutout_time_series/`, `examples/tess_full_frame_images/`, and `examples/roman_time_domain_supernova/` use only public data.

The legacy image simulator uses a nominal 21-arcsecond TESS pixel scale
([Ricker et al. 2015](https://arxiv.org/abs/1406.0151)). Its `TGEO-IR`
branch retains the same value as an unverified assumption, not a TESS measurement.

## TESS sector coverage

Lygos can estimate the cumulative unique sky area covered by ordered TESS sectors. It samples the celestial sphere uniformly, tests each sample against the mission's CCD WCS geometry, and plots the accumulated area with its Monte Carlo uncertainty. The example also writes a dated sector-footprint animation, with TOI-1233 highlighted.

The estimate covers nominal detector footprints. It does not measure usable exposure time or data quality. Runtime scales with the number of sky samples and sectors. The default 1,024 samples keep the estimate quick, and larger samples reduce Monte Carlo uncertainty.

```bash
python examples/tess_sector_coverage/tess_sector_coverage.py --sectors 1 2 3 4 --animation-sectors 1 2 3 4
```

![Cumulative TESS sky coverage and dated sector animation](examples/tess_sector_coverage/visuals/tess_cumulative_sky_coverage_20261023_135600.png)

![Dated TESS sector footprints with TOI-1233 highlighted](examples/tess_sector_coverage/visuals/tess_sector_timeline_20261023_135600.gif)

## ULTRASAT synthetic images

The `examples/ultrasat_synthetic/ultrasat_synthetic.py` example runs Lygos's
image simulator for any target name resolvable by MAST and present in the TIC.
It simulates the ULTRASAT near-ultraviolet band (230-290 nm) with 2-arcsec
pixels and continuous 300-second exposures, matching the timing described for
the mission's [high-cadence survey](https://www.weizmann.ac.il/ultrasat/science-mission/modes-of-operation/modes-of-operation).
Frames are sampled at the exposure interval, with no readout gaps or timing
jitter. The example writes a median image and an aperture light curve under its
`visuals/` directory.

Set `LYGOS_PATH` before running the example so the simulated image cube and
catalog cache go under the Lygos data directory:

```bash
export LYGOS_PATH=/path/to/lygos
python examples/ultrasat_synthetic/ultrasat_synthetic.py --target Vega
```

The simulated count rates are deterministic expectations based on TIC Tmag and
Lygos's ULTRASAT zeropoint. Tmag is not converted from a measured ultraviolet
spectrum, and the simulation adds neither shot nor read noise. It has no
measured instrument response, so the pixel scale, PSF, and count rates are
illustrative.

For catalog-backed simulations, `maxmradiquer` specifies the TIC query radius in
arcseconds. Fractional arcseconds are passed to MAST without rounding.
By default, the radius is the largest nominal image half-diagonal with a
two-pixel margin on each side. This target-centered approximation does not
guarantee coverage of an observed cutout whose WCS is offset from the target.
For an explicit TIC or TOI, the matching TIC must occur exactly once in the
positional result and is placed first in the reference catalog.
For a name with multiple TIC matches, Lygos selects the uniquely closest source
by the catalog-reported separation. Proximity alone does not establish identity.

Pass `--poisson-realization` to draw independent electron counts using each
300-second exposure and return the realized rates with expected Poisson pixel
uncertainties. The output filenames include `_poisson`, so expected-rate figures
remain unchanged. The shared `ImageStack.poisson_realization(exposure_seconds,
seed=...)` method applies only to finite, nonnegative electron-rate images.
It omits read noise and detector-specific response terms.

The `timeexpo` argument to `lygos.init` takes values in days, nested by
instrument and pointing. When `booldiag` is true, each supplied value must be
finite and positive. Lygos retains explicit values as given and applies the
existing 0.8 factor only to inferred exposures.

## Mauve data status

Mauve's published science product is stellar UV-visible spectrophotometry over
200-700 nm. The mission uses a telescope coupled to spectrometers. Selected
commissioning spectra and calibration information are offered as FITS files
through a Stardrive account, as described at `https://bssl.space/mauve/` and
`https://bssl.space/mauve/preview-data/`.

Lygos has no Mauve image reader or imaging example. A spectral detector array
cannot be treated as a sky image without a documented mapping and response. The
synthetic ImageStack examples do not model Mauve. A mission-specific Miletos
analysis needs a defined product schema, wavelength and time conventions, and
uncertainty treatment.

## Pixel-level variability

`ImageStack.variability_map()` measures scatter relative to the pixel uncertainties when available. `ImageStack.relative_variability_map()` instead reports robust scatter as a percentage of each pixel's median flux. The public Sector 1 example plots the median image, relative variability, and the most variable source pixel's light curve.

```bash
python examples/tess_pixel_variability/tess_pixel_variability.py
python examples/tess_pixel_variability/tess_pixel_variability.py --bokeh
```

Install `python -m pip install -e '.[bokeh]'` to write the interactive variability maps and pixel light curve as standalone HTML.

![TESS Sector 1 pixel variability around pi Mensae](examples/tess_pixel_variability/visuals/tess_pixel_variability.png)

## Synthetic ImageStack notebook

The [synthetic ImageStack notebook](examples/synthetic_image_stack.ipynb)
builds a two-source image time series, compares threshold and fixed apertures,
and plots pixel-level variability. It draws Poisson counts from a specified
exposure time and converts them to electron rates and uncertainties. The data
are synthetic and use no archive observations. Static figures and optional
Bokeh output go under `examples/visuals/`.

![Synthetic aperture light curves from the ImageStack workflow](examples/visuals/lygos_synthetic_aperture_light_curves.png)

![Synthetic median image, variability map, and pixel light curve](examples/visuals/lygos_synthetic_variability_summary.png)

[Interactive variability summary](examples/visuals/lygos_synthetic_variability_summary.html)

## Image-based photometry
Target-pixel images can be used to model or extract stellar flux, assess nearby-source contamination, and trace a light curve to its aperture or image model.

For PSF fitting, Lygos evaluates the image likelihood and delegates posterior inference to PCAT. PCAT is a required dependency, and the dependency map marks this direct image-inference path.

The `typenorm='mediinit'` option normalizes by the median of the first 10% of
finite fitted samples, rounded down, using the first sample when fewer than ten
are available.

For a fixed field-dependent PSF, pass a `pcat.psf.FieldDependentPSF` as
`dictfitt={'typepsfnshap': 'field', 'field_psf': psf}` to `lygos.init`, with
`typepsfninfe='fixd'` and `typepsfnsubp='eval'`. The response is evaluated
across the image at each source position. Lygos currently accepts one energy
and quality class. Supply calibrated samples, their normalization, and a field
grid covering the source positions. Values outside the supplied offset stamp
are assumed to be zero. This path has been tested with synthetic images, not a
calibrated Chandra PSF.

## Installation

```bash
cd /path/to/lygos
pip install -e .
export LYGOS_PATH=/path/to/lygos
```

`LYGOS_PATH` identifies the repository root. Runtime data and downloaded mission caches belong under its ignored `data/` directory, while generated figures belong under its ignored `visuals/` directory. Functions accept explicit paths when a workflow needs an isolated run directory.

## Public TESS target-pixel example

With `LYGOS_PATH` set to the repository root, run:

```bash
python examples/public_tess_target_pixel.py --typefileplot png
```

![WASP-121 TESS Sector 7 target-pixel image](examples/public_tess_target_pixel.png)

The example queries the public Mikulski Archive for Space Telescopes (MAST) for the WASP-121 SPOC target-pixel products, selects TESS Sector 7, masks nonzero quality flags, and calculates the median 11 by 11 pixel count map with nearby TESS Input Catalog sources overlaid. The figure contains observed TESS data rather than a simulation and quantifies the image-level contamination context. This example does not extract a light curve.

## Name

Pliny records Lygos as an earlier name for Byzantium in [*Natural History* 4.11](https://en.wikisource.org/wiki/Natural_History_(Rackham,_Jones,_%26_Eichholz)/Book_4). The name's deeper etymology is uncertain. It suits a pipeline that traces light curves back to the image pixels that produced them.
