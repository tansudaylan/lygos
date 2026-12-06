API reference
=============

The functions and classes below are importable from the ``lygos`` package.

Image stacks
------------

.. automodule:: lygos.imagestack
   :members:

TESS retrieval
--------------

.. automodule:: lygos.tess
   :members: resolve_coordinate, tess_sectors, get_tess_cutout, read_tess_cutout, list_tess_ffis, get_tess_ffi, get_tess_ffi_cutout

Roman retrieval
---------------

.. automodule:: lygos.roman
   :members: load_roman_pointings, list_roman_images, find_roman_images, read_roman_image, get_roman_cutout

Rubin coadds
------------

.. py:module:: lygos.rubin

.. py:function:: read_rubin_coadd(path)

   Read the first 2D image and WCS from a saved coadd FITS file.

.. py:function:: verify_rubin_registration(reference_wcs, other_wcs, shape, tolerance_pixels=0.01)

   Check registration at the image corners and center. ``tolerance_pixels`` is in pixels.

.. py:function:: align_rubin_bands(images, wcs_by_band, reference_band)

   Bilinearly resample the supplied band images onto the reference band's WCS.

.. py:function:: make_rubin_rgb(red, green, blue, *, quantile=99.7, softening=8.0)

   Return an RGB array and its intensity stretch using Astropy's Lupton mapping.

.. py:function:: draw_rubin_rgb(axis, rgb, *, title, center=None)

   Draw an RGB array into an existing Matplotlib axis, optionally marking a target center.

Visualization
-------------

.. automodule:: lygos.visualization
   :members:

Variability
-----------

.. automodule:: lygos.variability
   :members:

Paths
-----

.. automodule:: lygos.paths
   :members: get_cache_path
