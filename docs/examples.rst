Examples
========

Examples use public data or explicitly synthetic images and write their figures to
``examples/<name>/visuals/``. Run them from the repository root after setting
``LYGOS_PATH``.

``roman_strong_lenses``
-----------------------

The main FFI example uses native SLSim/SkyPy galaxy/lens draws rendered through
Mejiro, with varied elliptical profiles, sizes, orientations, alignments, and
AB magnitudes. Its truth table, same-scale noisy/truth gallery, and population
plots expose the actual brightnesses and sizes. It requires the ``population``
extra as well as the detector environment. Injection counts are prescribed
and are not a Roman abundance forecast.

``roman_cutout_strategies.ipynb`` simulates 40 arc-selected lenses among
field galaxies at the SkyPy density on one 4088 by 4088 detector. It compares
regular grids of several sizes and overlaps with cutouts centered on galaxies
above several F129 magnitude limits, then searches the whole detector with a
grid derived from the lens sizes and models the top candidates. It saves the
truth, design, per-lens, detection, and candidate tables, a
design-space figure, and three animations.

``roman_lens_validation.ipynb`` adds a 31-case synthetic benchmark with faint
injections, different radii and subpixel placements, smooth and blended
galaxies, a luminous unlensed ring, and a masked bright streak. Its table,
overview, and animation retain missed cases and the false ring selection.
Candidate associations and score-ranked fitting budgets avoid treating
overlapping tiles as independent systems. The results are descriptive of the
prescribed toy scenes, not observed Roman performance.

Open ``examples/roman_strong_lenses/roman_strong_lenses.ipynb`` for an offline
detector-to-cutout-to-classification-to-model example. It injects a physical
SIS lens at a non-overlapping tile-corner intersection and checks recovery of
its Einstein radius with margin-constrained overlap. The adjacent
``roman_ffi_tiling.ipynb`` compares seam losses and protected overlap on a
full 4088 by 4088 Mejiro source-injection field, with matched
subregions and a cumulative coverage map. The sky stays fixed while rectangular
cutout windows and their usable interiors are added. It saves an additional tiling
animation and the complete Mejiro source recipe. The simulation examples
require the ``simulation`` and ``detector`` extras plus STPSF reference data.
They use spatial STPSF PSFs and Mejiro's GalSim stage with every supported
single-exposure effect enabled. Persistence remains unsupported, and the
source population is prescribed rather than a survey forecast. Select the
``Lygos Roman (STPSF + GalSim)`` kernel. The adjacent ``local_roman_frame.ipynb`` accepts a local observed or
simulated Roman FITS image and writes classifications, model images, residuals,
masks, and fitted parameters. Its required input settings are described in the
notebook, and it performs no data access when no path is supplied. Install the
``lenses`` extra for modeling. The annular classifier is illustrative and has
no established survey completeness or contamination rate. Neither notebook
ships observed Roman data. Both notebooks save and display a detector/classification/
model overview and a looping cutout workflow GIF. The frames replay stored
results, not optimizer iterations. The synthetic notebook writes to
``LYGOS_LENS_OUTPUT`` or ``visuals/roman_strong_lenses``; the local notebook
writes to ``LYGOS_LENS_OUTPUT`` or ``data/roman_lenses``.

``tess_cutout_time_series``
---------------------------

Real TESS Sector 14 TESSCut images of the RR Lyrae star RR Lyr, which pulsates with a
0.567 day period. The example draws a threshold aperture, measures a light curve with a
peak-to-peak variation of about 50% of the median flux, and animates 2.5 days of images
with the light curve. The run takes about 25 seconds.

.. code-block:: bash

   python examples/tess_cutout_time_series/tess_cutout_time_series.py

.. image:: ../examples/tess_cutout_time_series/visuals/rrlyr_tesscut_light_curve.png
   :alt: RR Lyr light curve from TESS Sector 14 TESSCut images
   :width: 640px
   :align: center

``tess_full_frame_images``
--------------------------

Real TESS Sector 14 full-frame images of camera 2, CCD 3, read from the public bucket.
The example plots one complete 2048 by 2048 pixel frame, cuts a 41 by 41 pixel region
around RR Lyr from every fifth frame of the sector, maps per-pixel variability, and
animates the region with RR Lyr's light curve. The run takes about 3 minutes.

.. code-block:: bash

   python examples/tess_full_frame_images/tess_full_frame_images.py

.. image:: ../examples/tess_full_frame_images/visuals/tess_ffi_cutout_animation.gif
   :alt: TESS full-frame image cutouts of RR Lyr with its light curve
   :width: 380px
   :align: center

``roman_time_domain_supernova``
-------------------------------

Simulated Roman J129 images of SN 20034224 from the OpenUniverse 2024 time-domain survey,
a Type Ia supernova at redshift 0.26 on a compact host galaxy. The example finds every
exposure within 200 days of the simulated peak, reads the full detector image closest to
the peak, streams aligned 41 by 41 pixel cutouts, and animates the difference images. The
supernova appears near MJD 62306 and adds about 40 counts/s within 3 pixels of its
position. The run takes about 1 minute.

.. code-block:: bash

   python examples/roman_time_domain_supernova/roman_time_domain_supernova.py

.. image:: ../examples/roman_time_domain_supernova/visuals/roman_supernova_light_curve.png
   :alt: Aperture light curve of the simulated supernova in Roman J129
   :width: 640px
   :align: center

``public_tess_target_pixel``
----------------------------

Runs the photometry pipeline :func:`lygos.init` on the public WASP-121 target pixel file
of TESS Sector 7 and plots the median image with nearby TESS Input Catalog sources.

.. code-block:: bash

   python examples/public_tess_target_pixel.py
