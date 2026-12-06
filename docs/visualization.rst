Visualization and animation
===========================

Every plotting function accepts an :class:`~lygos.imagestack.ImageStack` from any mission,
writes PNG files at 300 dots per inch or PDF files (``typefileplot="png"`` or ``"pdf"``),
and returns the file path. Intensities use an arcsinh, logarithmic, square-root, or
linear ``stretch`` between robust percentiles. All frames of a mosaic or animation share
one intensity scale, so brightness changes between frames are real.

Single images
-------------

:func:`~lygos.visualization.plot_image` shows one frame (an index), the ``"median"`` image,
or the ``"variability"`` map. With ``sky=True``, the default, the axes show right
ascension and declination. ``aperture`` outlines a Boolean mask, and ``markers`` labels
positions.

.. code-block:: python

   lygos.plot_image(stack, "median", aperture=aperture, markers={"RR Lyr": stack.pixel_of(target)})
   lygos.plot_image(stack.subtract_background(), "variability", frame="variability", stretch="linear")

.. image:: ../examples/tess_full_frame_images/visuals/tess_ffi_variability_map.png
   :alt: Per-pixel variability of TESS full-frame images around RR Lyr
   :width: 460px
   :align: center

Mosaics and light curves
------------------------

:func:`~lygos.visualization.plot_mosaic` shows evenly spaced frames in a grid. With
``difference=True`` each frame has the median image removed, on a symmetric scale.
:func:`~lygos.visualization.plot_light_curve` plots an aperture light curve and marks
frames with nonzero quality flags.

.. image:: ../examples/roman_time_domain_supernova/visuals/roman_supernova_difference_mosaic.png
   :alt: Roman J129 difference images of a simulated Type Ia supernova
   :width: 640px
   :align: center

Animations
----------

:func:`~lygos.visualization.animate_stack` writes an animated GIF with one frame per image.
With ``light_curve`` a lower panel shows the light curve with the current frame marked,
and with ``difference=True`` only changing sources remain. ``max_frames`` renders evenly
spaced frames and ``duration_ms`` sets the time per frame [ms]. Animations use one color
palette for all frames, written by :func:`tdpy.plotting.write_animation`.

.. code-block:: python

   lygos.animate_stack(stack, "animation", aperture=aperture, light_curve=light_curve, max_frames=120)

.. image:: ../examples/tess_cutout_time_series/visuals/rrlyr_tesscut_animation.gif
   :alt: TESSCut images of RR Lyr over four pulsation cycles with its light curve
   :width: 380px
   :align: center

Static Rubin RGB composites
---------------------------

Lygos reads saved Rubin DP2 deep-coadd FITS images, aligns bands by WCS, creates
a Lupton RGB array, and draws it into a caller-owned Matplotlib axis. The caller
remains responsible for obtaining the coadds and recording target-specific provenance.

.. code-block:: python

   import lygos
   import matplotlib.pyplot as plt

   images, wcs_by_band = {}, {}
   for band in ("i", "r", "g"):
       images[band], wcs_by_band[band] = lygos.read_rubin_coadd(f"ngc4535_{band}.fits")
   aligned = lygos.align_rubin_bands(images, wcs_by_band, reference_band="i")
   rgb, stretch = lygos.make_rubin_rgb(aligned["i"], aligned["r"], aligned["g"])
   figure, axis = plt.subplots()
   lygos.draw_rubin_rgb(axis, rgb, title="NGC 4535 | DP2 RGB (i/r/g)")
