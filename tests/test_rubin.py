import matplotlib.pyplot as plt
import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from lygos.rubin import (
    align_rubin_bands,
    make_rubin_rgb,
    draw_rubin_rgb,
    read_rubin_coadd,
    verify_rubin_registration,
)


def make_wcs(ra=188.584, dec=8.198):
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [4.0, 4.0]
    wcs.wcs.cdelt = [-0.001, 0.001]
    wcs.wcs.crval = [ra, dec]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return wcs


def test_read_rubin_coadd_returns_image_and_wcs(tmp_path, capsys):
    path = tmp_path / "ngc4535_r.fits"
    image = np.arange(49, dtype=float).reshape(7, 7)
    fits.PrimaryHDU(image, header=make_wcs().to_header()).writeto(path)

    loaded, wcs = read_rubin_coadd(path)

    np.testing.assert_array_equal(loaded, image)
    assert wcs.pixel_shape == (7, 7)
    assert capsys.readouterr().out.splitlines() == [f"Reading from {path}..."]


def test_rubin_band_registration_and_alignment():
    reference_wcs = make_wcs()
    shifted_wcs = make_wcs()
    shifted_wcs.wcs.crpix[1] += 1.0
    images = {
        "i": np.arange(49, dtype=float).reshape(7, 7),
        "r": np.full((7, 7), 12.0),
    }

    assert verify_rubin_registration(reference_wcs, reference_wcs.deepcopy(), (7, 7)) < 1e-8
    with pytest.raises(ValueError, match="not registered"):
        verify_rubin_registration(reference_wcs, shifted_wcs, (7, 7))
    aligned = align_rubin_bands(images, {"i": reference_wcs, "r": shifted_wcs}, "i")
    assert aligned["i"].shape == aligned["r"].shape == (7, 7)
    assert np.isfinite(aligned["r"]).any()
    assert np.isnan(aligned["r"]).any()


def test_make_and_plot_rubin_rgb(tmp_path):
    red = np.zeros((9, 9))
    green = np.zeros_like(red)
    blue = np.zeros_like(red)
    red[4, 4] = 100.0
    green[4, 5] = 100.0
    blue[5, 4] = 100.0
    rgb, stretch = make_rubin_rgb(red, green, blue)
    assert rgb.shape == (9, 9, 3)
    assert rgb.dtype == np.uint8 and np.isfinite(rgb).all() and stretch > 0.0
    assert rgb[4, 4, 0] > rgb[4, 4, 1]

    figure, axis = plt.subplots()
    draw_rubin_rgb(axis, rgb, title="NGC 4535 | DP2 RGB (i/r/g)", center=(4.0, 4.0))
    assert axis.images[0].get_array().shape == (9, 9, 3)
    assert axis.texts[0].get_text() == "NGC 4535 | DP2 RGB (i/r/g)"
    np.testing.assert_array_equal(axis.collections[0].get_offsets(), [[4.0, 4.0]])
    plt.close(figure)

    with pytest.raises(ValueError, match="same shape"):
        make_rubin_rgb(np.zeros((2, 2)), np.zeros((2, 3)), np.zeros((2, 2)))