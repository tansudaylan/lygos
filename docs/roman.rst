Roman images
============

The Roman Wide Field Instrument (WFI) has 18 detectors of 4088 by 4088 pixels at
0.11 arcsec per pixel. Roman has not yet launched, so lygos reads the public
OpenUniverse 2024 simulation of Roman imaging, hosted by the NASA/IPAC Infrared Science
Archive (IRSA) at ``s3://nasa-irsa-simulations/openuniverse2024/roman``.

Two simulated surveys are available, each in a ``"preview"`` release and a ``"full"``
release.

``"TDS"``
   The time-domain survey revisits the same fields about every 5 days in seven filters,
   with transients such as Type Ia supernovae. The preview covers about 240 epochs per
   filter of each field, which suits time series and animations.
``"WAS"``
   The wide-area survey maps a larger area with fewer visits.

``kind="simple_model"`` selects calibrated images with noise, and ``kind="truth"`` the
noiseless scenes.

Finding exposures
-----------------

:func:`~lygos.roman.load_roman_pointings` reads the simulated observing sequence, with
the sky position of all 18 detectors in every pointing.
:func:`~lygos.roman.list_roman_images` lists which images exist in the archive and caches
the list. :func:`~lygos.roman.find_roman_images` combines the two and returns every
exposure that covers a target, in time order.

.. code-block:: python

   records = lygos.find_roman_images((9.6632, -43.88128), bands=("J129",), mjd_range=(62150, 62550))
   records[0]
   # {'band': 'J129', 'pointing': 572, 'detector': 9, 'mjd': 62005.8, 'exptime': 302.3, ...}

The first search of a filter lists the archive once, which takes several seconds. Later
searches read the cached list.

Full detector images
--------------------

:func:`~lygos.roman.read_roman_image` downloads one compressed detector image, about
20 to 55 MB, and returns its science image, uncertainty image, and pixel flags
(``metadata["pixel_quality"]``) as count rates [counts/s].

.. image:: ../examples/roman_time_domain_supernova/visuals/roman_detector_image.png
   :alt: One simulated Roman WFI J129 detector image
   :width: 520px
   :align: center

Cutout time series
------------------

:func:`~lygos.roman.get_roman_cutout` returns one frame per exposure that covers the
target. The files are compressed with gzip, which does not allow reading pixel sections
directly. lygos therefore decompresses each file as a stream and stops after the last
detector row it needs. A cutout 300 rows from the bottom of a detector transfers about
2 MB of a 30 MB file.

Consecutive exposures come from different pointings, detectors, and roll angles. With
``align=True``, the default, every cutout is resampled onto one north-up grid at the
native pixel scale, so frames can be differenced, stacked, and animated. With
``align=False`` cutouts stay on their detector grids, and the WCS of each frame is kept
in ``metadata["frame_wcs"]``.

.. code-block:: python

   stack = lygos.get_roman_cutout("00h38m39.2s -43d52m52.6s", band="J129", size=41,
                                  mjd_range=(62150, 62550))

Strong-lens search
------------------

Simulated inputs for the lens-search examples are generated with Mejiro,
not OpenUniverse. ``simulate_roman_exposure`` calls Mejiro's ``GalaxyGalaxy``,
Roman instrument, ``SyntheticImage``, spatial STPSF PSFs, and
``Exposure(engine='galsim')``. Install
``pip install '.[lenses,simulation,detector]'`` and the STPSF reference data.
All supported Roman single-exposure detector effects remain enabled. The
GalSim stage is applied once after assembling the noiseless source field,
avoiding separate sky/noise/IPC boundaries at each stamp. Persistence is not
supported by this single-exposure engine. These prescribed source fields are
not representative survey populations. The OpenUniverse
functions above remain available solely as archive readers.

Select the ``Lygos Roman (STPSF + GalSim)`` Jupyter kernel. The verified runtime
uses Python 3.11, GalSim 2.7.2, STPSF 2.1.0, and the matching STPSF 2.1.0
reference data. Set ``STPSF_PATH`` in other environments. The notebooks import
the detector libraries before the wider Lygos stack to avoid a native-library
import-order conflict in the inherited Anaconda environment. No Gaussian
fallback occurs when packages or reference files are missing.

``exposure_time`` is in seconds and returned pixel values are GalSim DN/s.
``noise_realizations`` optionally estimates marginal per-pixel standard
deviations from independent full-detector realizations. It does not retain
the IPC covariance. Zero realizations returns no error image, suitable for
the tiling-only visualization. Small-scene fits use the actual STPSF kernel,
but their likelihood does not model nonlinear detector response. The older
``simulate_roman_lens`` and ``simulate_roman_field`` helpers remain explicitly
simplified utilities rather than the default example simulation path.

Native galaxy-population draws
------------------------------

``draw_roman_population`` replaces the FFI's fixed SIS/Gaussian injections with
SLSim/SkyPy draws, converted to native Mejiro ``GalaxyGalaxy`` objects. It keeps
drawn redshifts, elliptical mass/light profiles, Sersic radii, source alignment,
and AB magnitudes. Magnitudes are converted to profile amplitudes by Mejiro's
Roman zeropoint at rendering time. Input models are copied before conversion
or detector shifts. No magnitude or flux boost is used to make arcs visible.

The parent SkyPy area defaults to 0.005 deg squared. Deflectors have F129<25
and 0.1<z<1.5; sources have F129<28 and 0.5<z<4. Lens selection uses SLSim's
strong-lens validity test with 0.2--4 arcsec image separation. External
line-of-sight shear/convergence are explicitly omitted because their
distribution data are not supplied. These conditional draws retain model
assumptions and are not an empirical morphology catalog or an unbiased
population-abundance estimator. Draw attempts are bounded; failure raises
rather than returning a different artificial population.

Rendering stamps adapt to the 99% analytic Sersic light radius, lens extent,
and PSF padding. The truth table saves radii, ellipticities, magnitudes,
redshifts, positions, and stamp sizes. JSON provenance retains the full Mejiro
model, selection, parent-configuration hash, and seeds. The gallery compares
actual detector data and separately labeled noiseless source-light truth on
common scales. It does not normalize or brighten each source independently.

Install ``pip install '.[lenses,simulation,detector,population]'``. The verified
population runtime uses SLSim 0.1.1, SkyPy 0.5.5, and NumPy 2.3.5. The latter
is within Mejiro's declared NumPy range and retains an API removed in 2.4.
The isolated environment also uses NumPy-2-compatible extinction and sncosmo
builds. Missing population dependencies raise; there is no uniform-draw
fallback labeled as a realistic population.

``lygos.search_roman_lenses`` searches a single-exposure ``ImageStack``. The
input can come from ``read_roman_image`` for an OpenUniverse detector or from
``read_roman_fits`` for a local observed or simulated FITS product. The local
reader accepts configurable science, one-sigma uncertainty, and quality
extensions. It preserves pixel units by default and requires a celestial WCS.
Set ``exposure_normalize=True`` only for counts that should be divided by the
exposure time, never for existing rate images. Native Roman ASDF data models
must first be exported to these FITS arrays.

.. code-block:: python

   from lygos import read_roman_fits, search_roman_lenses

   stack = read_roman_fits("roman_detector.fits", data_kind="observed")
   result = search_roman_lenses(
      stack, size=65, margin=16, threshold=6, psf_fwhm=0.15,
      merge_radius=4, max_models=20,
   )
   catalog = result["catalog"]
   models = result["models"]
   candidates = result["candidates"]

The threshold of 6 and PSF FWHM of 0.15 arcsec above are illustrative settings,
not measured survey requirements. The caller must choose a threshold using
representative lens and non-lens images and supply an appropriate PSF estimate.
Install ``pip install '.[lenses]'`` for Chalcedon modeling. Classification alone
does not require that extra.
The association radius of 4 detector pixels is illustrative and should follow
localization errors in the caller's data. The limit of 20 fits is a runtime
budget, not a significance threshold.

``iter_lens_cutouts`` yields square tiles including the detector edges. Each
``LensCutout`` carries an independent image, error array, sliced WCS, zero-based
detector origin, and valid-pixel mask. Nonfinite science values, nonpositive or
nonfinite errors, and nonzero pixel quality flags are excluded. The default
minimum usable fraction is 0.8. Tiles below that fraction remain in the catalog
as ``unusable``. No pixels are padded or interpolated. The temporary tiling
storage scales with tile size, although the input detector and selected model
images remain in memory. Search each detector and exposure separately.

Protected tiling
---------------

``plan_lens_tiles(shape, size=65, margin=16)`` derives a maximum step of
``size - 2*margin``, here 33 pixels. The margin must cover the largest system
extent of interest, plus PSF and background context. Starts are evenly spaced
integers including both detector edges, avoiding a nearly redundant final
window. Every integer center in ``[margin, dimension-margin)`` lies at least
``margin`` pixels from all four edges of some tile. The returned plan records
the origins and half-open safe-interior bounds in detector coordinates.

This uses the fewest windows per axis for the chosen square window size and
maximum step in a Cartesian scheme. It is not a general optimum over source
sizes, classifiers, or irregular tilings. Explicit ``overlap`` remains accepted
and must be at least ``2*margin`` when both are supplied. Without either option,
``margin=size//4``. Detector-edge losses, missing pixels, and classification
incompleteness remain. A system larger than the chosen margin needs larger
windows or a larger margin. On a 4088 by 4088 detector, the 65-pixel/16-pixel
configuration uses 15,129 tiles rather than 3,969 nearly non-overlapping tiles.
That extra work supplies protected coverage across seams and corners.

The synthetic search notebook injects a lens at an old four-window intersection
and verifies its classification and Einstein-radius recovery. The adjacent
``roman_ffi_tiling.ipynb`` generates a full Mejiro source-injection field and calls
``visualize_lens_tiling``. It saves the tile plan, complete source recipe, seed,
PSF/noise assumptions, and animation settings beside the figures. Its matched subregions compare
insufficient overlap with protected overlap. Both sky subregions remain fixed
while rectangular windows and their usable interiors accumulate. A separate
coverage-only map turns from pink to green as eligible center positions become
covered, with the detector-edge exclusion band in gray. There are no moving
circles, source markers, or shifting sky cutouts. This Roman image is simulated rather
than observed. Caller-supplied observed FITS images use the same tiling code.

.. image:: ../examples/roman_strong_lenses/visuals/roman_ffi_tiling_animation.gif
   :alt: Mejiro Roman source-injection field with fixed-sky windows and cumulative coverage
   :width: 900px

Choosing cutout size, overlap, and targets
------------------------------------------

``recommend_lens_tiling(support_radii, quantile=0.95)`` turns the expected
angular extent of lenses into a regular grid. Each support radius [pixel] is
the distance from a lens center that must stay inside a cutout, for example
:math:`\theta_E + 2R_\mathrm{src} + \mathrm{FWHM}_\mathrm{PSF}`. The protected
margin is the chosen quantile and the overlap is twice the margin. The size is
the smallest odd value at least ``min_size`` whose classified pixels per
detector pixel, ``size**2/stride**2``, stay below ``max_overhead=2.25``.

``detect_roman_sources(stack, zeropoint=..., magnitude_limit=...)`` builds a
segmentation catalog with sigma-clipped global background and noise, Gaussian
smoothing, and isophotal AB magnitudes. ``plan_source_cutouts`` centers one
cutout on each detection and shifts it inside the detector when needed.
``iter_planned_cutouts`` streams cutouts from either kind of plan.

``explore_cutout_designs(stack, truth, zeropoint=...)`` evaluates regular grids
over sizes and overlap fractions plus source-centered cutouts over magnitude
limits. ``truth`` lists injected lens ``column``, ``row`` and
``support_radius``. Every cutout of every design is classified. Each design
reports geometric containment, recovery with the measured center within
``match_radius``, the number of cutouts, the classified pixel ratio, and 68
percent binomial intervals. Measured centers away from every lens are false.
They are associated within ``match_radius`` around the highest score, and each
design's threshold leaves at most ``false_systems`` distinct false systems on
the detector, so designs are compared at equal contamination. The result also
lists every lens outcome for every design, each design's false-system peak
scores, the detection catalog, and the scored plans.

``plot_cutout_designs`` summarizes the design space. ``animate_cutout_designs``
steps through designs on a fixed exposure, showing the full detector, an
enlarged subregion with cutout outlines, the recovery versus cost plane, and
fixed sky windows around individual lenses. ``animate_lens_cutouts`` visits
lenses one at a time and shows every cutout of one design containing each.

``roman_cutout_strategies.ipynb`` applies all of this to a full simulated
detector and then runs ``search_roman_lenses`` with the recommended grid,
modeling the four highest-ranked systems.

In that run, non-overlapping grids fully contain only 4/40 lenses with 33-pixel
cutouts and 24/40 with 97-pixel cutouts. The size-derived grid (127 pixels,
42-pixel overlap) contains 39/40 with 2304 cutouts, and 97-pixel cutouts
centered on the 739 galaxies brighter than F129 = 23 AB contain all 40 at 0.42
classified pixels per detector pixel. Each design's threshold leaves at most 20
distinct false systems on the detector. At that contamination no design
recovers more than 6/40 lenses, because only 16 have Einstein radii of at least
3 pixels and bright galaxies outrank most arcs. The top four modeled systems
are non-lensed galaxies. These are results for one simulated detector with an
illustrative classifier, not Roman survey completeness.

.. image:: ../examples/roman_strong_lenses/visuals/roman_cutout_strategies_designs.png
   :alt: Containment and recovery heat maps and recovery versus cost for every cutout design
   :width: 900px

.. image:: ../examples/roman_strong_lenses/visuals/roman_cutout_strategies_sweep_animation.gif
   :alt: Cutout designs slicing the same simulated detector with recovered and missed lenses
   :width: 900px

.. image:: ../examples/roman_strong_lenses/visuals/roman_cutout_strategies_lenses_animation.gif
   :alt: Individual lenses with every containing cutout and its score
   :width: 900px

The default score measures excess annular light relative to neighboring
annuli. It uses supplied errors or an adjacent-pixel noise estimate when errors
are absent. It is not a lens probability or global significance. Galaxy rings,
spiral arms, blends, and artifacts can produce false positives. A custom
``classifier(cutout)`` can return a finite scalar from a trained model, with
larger values indicating stronger lens candidates. Its input includes the
valid-pixel mask, and its preprocessing must match training. Scores at or above
``threshold`` receive ``lens_candidate``; other usable tiles receive
``non_lens``. These labels describe selection by the supplied classifier,
not confirmed astrophysical identities. Overlapping detections are retained
and can be associated before population studies. ``annular_lens_features``
returns the measured center and annular radius as well as the score. Centering
uses only usable pixels with normalized smoothing. Dominant peaks outside the
protected interior are not forced onto its boundary, and edge-clipped annuli
are excluded. A tile without enough information to estimate its score is
retained as ``unusable`` with a ``classification_message``.

The original ``ra``/``dec`` columns locate tile centers. The new
``candidate_column``, ``candidate_row``, ``candidate_ra``, and ``candidate_dec``
locate the measured source. ``merge_radius`` optionally associates detections
by detector-pixel distance from a highest-scoring representative, without
transitive linking. All tile rows remain in ``catalog``, with
``candidate_group`` and ``representative`` identifying associations. The
``candidates`` table contains representatives in decreasing score order.
Association is unavailable for custom scalar classifiers because they do not
supply measured centers. Too large a radius can merge genuinely close systems.
When supplied, ``max_models`` limits the highest-scoring representatives fitted
after association. Statuses distinguish ``duplicate``, ``budget_excluded``,
``disabled``, ``failed``, ``not_converged``, and ``success``. Neither optional
association nor a fitting budget changes the retained tile classifications.

``fit_lens_cutout`` fits a circular singular isothermal sphere, Gaussian
background source, Gaussian foreground light, and constant sky background.
Chalcedon ray tracing and pixel integration produce images convolved with a
Gaussian PSF or the supplied pixel PSF. STPSF exposure metadata supplies the
actual kernel for the small-scene examples. A separate unlensed two-Gaussian fit supplies a comparison.
The fitter requires one-sigma pixel errors and square pixels, with pixel scale
in arcsec/pixel and PSF FWHM in arcsec. Its best-fit angular parameters use
detector axes. It assumes independent Gaussian pixel errors and does not model
correlated resampling noise. ``delta_bic`` is the unlensed BIC minus the lens
BIC, so positive values favor the lens within this restricted comparison.
Boundary solutions and local optima remain possible. There are no posterior
uncertainties or dark-matter substructure measurements. Fit failures and
nonconvergence are retained as explicit catalog statuses.

The offline notebook
``examples/roman_strong_lenses/roman_strong_lenses.ipynb`` creates a reduced
synthetic detector, reads it from FITS, classifies every tile, and recovers an
injected Einstein radius. The adjacent ``local_roman_frame.ipynb`` accepts
caller-supplied observed or simulated FITS data and exports ECSV classifications,
NPZ model images and masks, and JSON parameter summaries. The regression tests
also cover the full 4088 by 4088 detector dimensions. These checks do not
establish observed Roman performance, realistic completeness, or contamination.

Figures and workflow animations
-------------------------------

``roman_lens_validation.ipynb`` runs 27 prescribed Mejiro SIS scenes
across radii, brightnesses, and subpixel tile phases, plus four non-lensed
confusers. It writes the full case table, a recovery/localization overview,
and a 15-frame replay including fits. The threshold is fixed rather than
adjusted to this set. Only three placements contribute to each displayed
recovery fraction. These are finite toy-case results, not estimates of survey
completeness or contamination. The retained missed injections include a bright
position-dependent miss. A non-lensed luminous ring is selected and fitted
successfully, illustrating why morphology and restricted model comparison
cannot confirm lensing.

.. image:: ../examples/roman_strong_lenses/visuals/roman_lens_validation_animation.gif
   :alt: Recovered and missed synthetic lenses, false ring selection, candidate associations and model residuals
   :width: 900px

``visualize_lens_search`` uses the input image and its search result to save an
overview and a looping GIF. The detector map highlights sampled tile footprints,
the score plot shows the selection threshold, and the model panels compare data
with the actual unlensed and lens fits and their residuals.

.. code-block:: python

   visuals = lygos.visualize_lens_search(
       stack, result, "visuals/roman_search", max_cutouts=12,
   )

Each sampled tile appears during extraction and classification. Tiles with
stored models also show the unlensed and lensed comparisons. These frames
replay stored results rather than optimizer iterations. Invalid pixels are
masked, and tiles without models show their fit status. At most four frames
per sampled tile are kept in memory. Selected candidates are sampled first;
remaining slots sample the rest of the catalog. Candidates are prioritized
by score. Only the displayed detector
backdrop is downsampled. Search pixels and fitted models are unchanged.

``typefileplot='png'`` saves a 300-dpi overview by default; ``'pdf'`` saves a
PDF instead. The GIF is always saved. ``typeplotback='dark'`` selects a black
background and adds a ``darktheme`` filename tag. Both notebooks display the
saved figure and GIF inline and let ``LYGOS_LENS_OUTPUT`` select their folder.

.. image:: ../examples/roman_strong_lenses/visuals/roman_lens_search_overview.png
   :alt: Synthetic detector footprints, lens selection scores, model and residuals
   :width: 900px

.. image:: ../examples/roman_strong_lenses/visuals/roman_lens_search_workflow.gif
   :alt: Replay of synthetic Roman cutout extraction, classification and fitted lens comparisons
   :width: 900px

.. automodule:: lygos.lenses
   :members:

.. autofunction:: lygos.roman.read_roman_fits

.. autofunction:: lygos.visualization.visualize_lens_search

.. autofunction:: lygos.visualization.visualize_lens_tiling

.. autofunction:: lygos.visualization.plot_cutout_designs

.. autofunction:: lygos.visualization.animate_cutout_designs

.. autofunction:: lygos.visualization.animate_lens_cutouts

Limitations
-----------

Resampling uses cubic-spline interpolation through each frame's WCS. It aligns sources
to a small fraction of a pixel, but it does not match point-spread functions (PSFs)
across detectors, so bright compact sources leave small residuals in difference images.
The image values follow the OpenUniverse 2024 conventions and will change when real
Roman data products become available.
