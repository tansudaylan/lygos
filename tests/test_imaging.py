"""Offline tests of the lygos imaging layer on synthetic images; network tests need LYGOS_TEST_NETWORK=1."""

import json
import gzip
import os

import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from PIL import Image

import lygos
from lygos.main import _build_tess_past_flags, _indices_sources_in_cutout
from lygos import roman
from lygos.imagestack import ImageStack, resample_image, tangent_plane_wcs

CENTER = SkyCoord(150.0, 2.0, unit="deg")


def test_synthetic_image_stack_notebook_uses_pipeline_and_keeps_paths_private():
    from pathlib import Path

    path = Path(__file__).parents[1] / "examples" / "synthetic_image_stack.ipynb"
    print("Reading from examples/synthetic_image_stack.ipynb...")
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    document = json.dumps(notebook)
    description = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "markdown"
    )

    assert "ImageStack(" in code
    assert "threshold_aperture(" in code
    assert "aperture_photometry(" in code
    assert "plot_variability_summary(" in code
    assert "synthetic" in description.casefold()
    assert "/" + "Users/" not in document


def gaussian_scene(size=21, center=(10.0, 10.0), amplitude=100.0, sigma=1.5, sky=10.0):
    rows, columns = np.indices((size, size))
    return sky + amplitude * np.exp(-0.5 * ((columns - center[0]) ** 2 + (rows - center[1]) ** 2) / sigma**2)


def synthetic_stack(number=30, size=21, seed=0):
    """A constant star at the center, a sinusoidally variable star off center, and Poisson noise."""
    random = np.random.default_rng(seed)
    time = np.linspace(0.0, 3.0, number)  # [day]
    flux = np.stack([gaussian_scene(size) + gaussian_scene(size, (4.0, 15.0), 60.0 * (1.0 + 0.5 * np.sin(2 * np.pi * t)), sky=0.0)
                     for t in time])
    flux = random.poisson(flux).astype(float)
    quality = np.zeros(number, dtype=int)
    quality[3] = 1
    return ImageStack(flux=flux, time=time, error=np.sqrt(flux), quality=quality,
                      wcs=tangent_plane_wcs(CENTER, size, 21.0), unit="e-/s", time_format="BTJD",
                      mission="TESS", label="synthetic")


@pytest.fixture
def legacy_prf_extractor():
    """Load the extraction routine without executing the file's network demos."""
    import ast
    from pathlib import Path

    source = ast.parse(Path(lygos.__file__).with_name("read_tess_prfn.py").read_text())
    function = next(
        node for node in source.body
        if isinstance(node, ast.FunctionDef) and node.name == "getRegSampledPrfFitsByOffset"
    )
    namespace = {"np": np}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "<legacy-prf-extraction>", "exec"), namespace)
    return namespace[function.name]


@pytest.mark.parametrize("column_offset, row_offset", [(0, 0), (3, 5), (8, 8), (-1, 4)])
def test_tess_prf_extraction_preserves_interleaving_and_copy_semantics(legacy_prf_extractor, column_offset, row_offset):
    interleaved = np.arange(117 * 117).reshape(117, 117)
    rows = row_offset + np.arange(13) * 9
    columns = column_offset + np.arange(13) * 9
    expected = interleaved[np.ix_(rows, columns)]
    extracted = legacy_prf_extractor(interleaved, column_offset, row_offset)
    np.testing.assert_array_equal(extracted, expected)
    assert extracted.shape == (13, 13)
    assert extracted.dtype == interleaved.dtype
    assert not np.shares_memory(extracted, interleaved)


def test_stack_selection_quality_and_concatenation():
    stack = synthetic_stack()
    assert stack.shape == (30, 21, 21)
    assert len(stack.good()) == 29
    halves = stack.select(slice(15, None)).concatenate(stack.select(slice(0, 15)))
    np.testing.assert_allclose(halves.time, stack.time)
    with pytest.raises(ValueError):
        ImageStack(flux=np.zeros((3, 4, 4)), time=[0.0, 1.0])


def test_poisson_realization_uses_expected_counts_and_preserves_input():
    from lygos import ImageStack

    stack = ImageStack(
        flux=np.full((3, 4, 4), 10.0), time=np.array([1.0, 2.0, 3.0]),
        unit="e-/s", mission="ULTRASAT", metadata={"simulated": True},
    )
    original_flux = stack.flux.copy()

    first = stack.poisson_realization(5.0, seed=17)
    repeated = stack.poisson_realization(5.0, seed=17)

    assert first.error.shape == first.flux.shape
    assert first.metadata["exposure_seconds"] == 5.0
    assert first.metadata["poisson_seed"] == 17
    assert first.metadata["read_noise"] == "omitted"
    np.testing.assert_array_equal(first.flux, repeated.flux)
    np.testing.assert_allclose(first.error, np.sqrt(50.0) / 5.0)
    np.testing.assert_array_equal(stack.flux, original_flux)
    assert stack.error is None


@pytest.mark.parametrize("exposure_seconds", [0.0, -1.0, np.nan, np.inf])
def test_poisson_realization_rejects_invalid_exposure(exposure_seconds):
    from lygos import ImageStack

    stack = ImageStack(flux=np.ones((2, 3, 3)), time=[1.0, 2.0], unit="e-/s")
    with pytest.raises(ValueError, match="exposure_seconds"):
        stack.poisson_realization(exposure_seconds, seed=1)


def test_tess_past_flags_default_false_for_non_tess_pointings():
    flags = _build_tess_past_flags([1], [], current_sector=65)
    np.testing.assert_array_equal(flags, [False])


def test_tess_past_flags_preserve_sectors_and_pad_other_instruments():
    flags = _build_tess_past_flags([3, 5], [64, 65, 66], current_sector=65)
    np.testing.assert_array_equal(flags, [True, False, False, False, False])


def test_tess_past_flags_reject_sector_list_larger_than_pointing_grid():
    with pytest.raises(ValueError, match="cannot exceed"):
        _build_tess_past_flags([1], [64, 65], current_sector=65)


def test_catalog_source_selection_preserves_strict_cutout_boundaries():
    indices = _indices_sources_in_cutout(
        [-0.6, -0.5, 0.0, 4.5, 4.5001],
        [2.0, 2.0, 0.0, 4.5, 4.5],
        5,
    )

    np.testing.assert_array_equal(indices, [2])


@pytest.mark.parametrize('with_light_curve', [False, True])
@pytest.mark.parametrize('count_scale', ['linr', 'asnh'])
def test_count_image_highlights_selected_pixel_bounds(tmp_path, monkeypatch, with_light_curve, count_scale):
    from types import SimpleNamespace

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    import lygos.main as main

    counts = np.arange(25.0).reshape(5, 5)
    original_counts = counts.copy()
    selected_pixels = np.array([[1, 3], [3, 1]])
    original_pixels = selected_pixels.copy()
    output = tmp_path / 'highlighted_pixels.png'
    configuration = SimpleNamespace(
        sizeplotcntp='singcoln', sizefigrsing=(5, 5), numbside=[5],
        labltime='Time [day]', lablyaxilcur='Relative flux',
    )
    configuration.timeoffs = 0.0  # [day]
    times = np.array([0.0, 1.0, 2.0])  # [day]
    light_curve = np.array([1.0, 0.9, 1.0])
    figures = []
    savefig = main.plt.savefig

    def save_figure(*args, **kwargs):
        figure = main.plt.gcf()
        FigureCanvasAgg(figure)
        figures.append(figure)
        return savefig(*args, **kwargs)

    monkeypatch.setattr(main, 'retr_pathvisu', lambda *args, **kwargs: str(output))
    monkeypatch.setattr(main.plt, 'savefig', save_figure)
    result = main.plot_cntp(
        configuration, counts, 0, 0, count_scale, str(tmp_path),
        'highlighted_pixels', 'fitt', boolanno=False, typescal='none',
        listindxpixlcolr=selected_pixels,
        lcur=light_curve if with_light_curve else None,
        time=times if with_light_curve else None,
        thistime=times[1] if with_light_curve else None,
    )

    assert result == str(output)
    assert output.is_file()
    image_axes = figures[0].axes[0]
    expected_image = np.arcsinh(counts) if count_scale == 'asnh' else counts
    np.testing.assert_array_equal(image_axes.images[0].get_array(), expected_image)
    assert len(image_axes.patches) == len(selected_pixels)
    for rectangle, (row, column) in zip(image_axes.patches, selected_pixels):
        np.testing.assert_array_equal(rectangle.get_xy(), [column - 0.5, row - 0.5])
        assert rectangle.get_width() == rectangle.get_height() == 1
    if with_light_curve:
        assert not figures[0].axes[1].patches
        np.testing.assert_array_equal(figures[0].axes[1].lines[0].get_xdata(), times)
        np.testing.assert_array_equal(figures[0].axes[1].lines[0].get_ydata(), light_curve)
    np.testing.assert_array_equal(counts, original_counts)
    np.testing.assert_array_equal(selected_pixels, original_pixels)


@pytest.mark.parametrize('zoom', [False, True])
@pytest.mark.parametrize('with_errors', [False, True])
def test_component_light_curve_zoom_preserves_both_panels_and_data(tmp_path, monkeypatch, zoom, with_errors):
    from types import SimpleNamespace

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    import lygos.main as main

    epoch = 2457000.0  # [day]
    times = epoch + np.array([0.0, 1.0, 2.0])  # [day]
    limits = epoch + np.array([[0.5, 1.5]])  # [day]
    flux = np.array([1.0, 1.02, 0.98])
    errors = np.full(3, 0.01)
    reference = np.array([0.99, 1.0, 1.0])
    originals = [values.copy() for values in (times, limits, flux, errors, reference)]
    output = tmp_path / 'component_light_curve.png'
    configuration = SimpleNamespace(
        listtime=[[times]], timeoffs=epoch, strgnorm='', pathvisutarg=str(tmp_path),
        sizefigrdoublcur=(6, 5), labltime='Time [day]', lablyaxilcur='Relative flux',
        fitt=SimpleNamespace(lablcomp=['Target']), liststrginst=['TESS'],
        listlablpoin=[['Sector']], listtimeplotline=None, listlimttimetzom=limits,
        refr=SimpleNamespace(
            indxtser=[[np.array([0])]], time=[[[times]]],
            stdvrflx=[[[errors]]], rflx=[[[reference]]],
            colrlcur=['red'], labltser=[[['Reference']]], numbtser=[[1]],
        ),
    )
    figures = []
    savefig = main.plt.savefig

    def save_figure(*args, **kwargs):
        figure = main.plt.gcf()
        FigureCanvasAgg(figure)
        figures.append(figure)
        return savefig(*args, **kwargs)

    monkeypatch.setattr(main, 'retr_pathvisu', lambda *args, **kwargs: str(output))
    monkeypatch.setattr(main.plt, 'savefig', save_figure)
    main.plot_lcurcomp(
        configuration, flux, errors, 0, 0, 0, '', 'test',
        indxtzom=0 if zoom else None, boolerrr=with_errors,
    )

    assert output.is_file()
    primary, residual = figures[0].axes
    np.testing.assert_array_equal(primary.lines[0].get_xdata(), times - epoch)
    np.testing.assert_array_equal(primary.lines[0].get_ydata(), flux)
    np.testing.assert_array_equal(residual.lines[0].get_xdata(), times - epoch)
    np.testing.assert_array_equal(residual.lines[0].get_ydata(), flux - reference)
    for axis in (primary, residual):
        if zoom:
            np.testing.assert_array_equal(axis.get_xlim(), limits[0] - epoch)
        else:
            assert axis.get_xlim()[0] < 0 and axis.get_xlim()[1] > 2
    for actual, expected in zip((times, limits, flux, errors, reference), originals):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('returned_exposure_seconds', [300.0, 160.0])
def test_ultrasat_example_records_illustrative_response_limits(tmp_path, monkeypatch, returned_exposure_seconds):
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace

    path = Path(__file__).resolve().parents[1] / "examples" / "ultrasat_synthetic" / "ultrasat_synthetic.py"
    specification = importlib.util.spec_from_file_location("ultrasat_example_metadata", path)
    example = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(example)

    def simulate(**configuration):
        times = configuration["listtime"][0][0]
        np.testing.assert_allclose(np.diff(times) * 86400.0, 300.0, rtol=0, atol=5e-5)
        assert configuration["timeexpo"][0][0] == pytest.approx(300.0 / 86400.0)
        cube = np.full((5, 5, len(times)), 10.0)
        cube[2, 2, :] += 100.0
        return {"cntpdata": cube, "listtime": [[times]],
                "timeexpo": [[returned_exposure_seconds / 86400.0]],
                "refr": SimpleNamespace(catl=[[[{"xpos": [2.0], "ypos": [2.0]}]]])}

    monkeypatch.setattr(example.lygos, "init", simulate)
    monkeypatch.setattr(example.lygos, "get_data_path", lambda: tmp_path / "data")
    monkeypatch.setattr(example.lygos, "plot_image", lambda *args, **kwargs: None)
    monkeypatch.setattr(example.lygos, "plot_light_curve", lambda *args, **kwargs: None)
    monkeypatch.setattr(example, "VISUAL_PATH", tmp_path / "visuals")
    if returned_exposure_seconds != 300.0:
        with pytest.raises(RuntimeError, match='retain the requested ULTRASAT exposure'):
            example.simulate_target("Synthetic target", duration_hours=0.1, number_side=5)
        return
    result = example.simulate_target("Synthetic target", duration_hours=0.1, number_side=5)
    metadata = result["stack"].metadata
    assert "Illustrative" in metadata["instrument_model"]
    assert "not a mission response" in metadata["instrument_model"]
    assert metadata["mission_observing_modes_url"].startswith("https://www.weizmann.ac.il/ultrasat/")
    assert "not an NUV spectral conversion" in metadata["magnitude_conversion"]
    assert metadata["cadence_seconds"] == metadata["exposure_seconds"] == 300.0
    assert "no readout gaps" in metadata["timing_model"]


def test_ultrasat_example_can_draw_poisson_observations(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace

    path = Path(__file__).resolve().parents[1] / "examples" / "ultrasat_synthetic" / "ultrasat_synthetic.py"
    specification = importlib.util.spec_from_file_location("ultrasat_poisson_example", path)
    example = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(example)

    def simulate(**configuration):
        time = np.asarray(configuration["listtime"][0][0], dtype=float)
        cube = np.full((5, 5, time.size), 10.0)
        cube[2, 2, :] += 100.0
        return {
            "cntpdata": cube,
            "listtime": [[time]],
            "timeexpo": configuration["timeexpo"],
            "refr": SimpleNamespace(catl=[[[{"xpos": [2.0], "ypos": [2.0]}]]]),
        }

    monkeypatch.setattr(example.lygos, "init", simulate)
    monkeypatch.setattr(example.lygos, "get_data_path", lambda: tmp_path / "data")
    monkeypatch.setattr(example.lygos, "plot_image", lambda *args, **kwargs: None)
    monkeypatch.setattr(example.lygos, "plot_light_curve", lambda *args, **kwargs: None)
    monkeypatch.setattr(example, "VISUAL_PATH", tmp_path / "visuals")

    result = example.simulate_target(
        "Synthetic target", duration_hours=1.0, number_side=5,
        poisson_realization=True, seed=17,
    )

    stack = result["stack"]
    assert stack.error is not None
    assert stack.metadata["noise_model"] == "independent Poisson electron counts"
    assert "Poisson realization" in stack.label
    assert all("_poisson" in path.stem for path in result["paths"])


@pytest.mark.parametrize('exposure_seconds', [None, 300.0, 0.0, -1.0, np.nan, np.inf, -np.inf])
def test_ultrasat_simulation_uses_catalog_without_tess_instrument_state(tmp_path, monkeypatch, exposure_seconds):
    import lygos.main as main

    catalog = Table({
        "ID": np.array([101, 102]),
        "ra": np.array([150.0, 150.0002]),
        "dec": np.array([2.0, 2.0001]),
        "Tmag": np.array([12.0, 14.0]),
        "pmRA": np.zeros(2),
        "pmDEC": np.zeros(2),
        "RA_orig": np.array([150.0, 150.0002]),
        "Dec_orig": np.array([2.0, 2.0001]),
    })
    monkeypatch.setenv("LYGOS_PATH", str(tmp_path))
    monkeypatch.setattr(main.Catalogs, "query_criteria", lambda **kwargs: catalog)
    cadence_seconds = 200.0 if exposure_seconds is None else 300.0  # [s]
    time = 2462500.0 + np.arange(0.0, 0.02, cadence_seconds / 86400.0)  # [day]

    configuration = dict(
        strgmast="Synthetic field",
        labltarg="Synthetic ULTRASAT field",
        strgtarg="ultrasat_synthetic_test",
        liststrginst=["ULTRASAT"],
        liststrgtypedata=["simutargpartsynt"],
        listtime=[[time]],
        timeexpo=None if exposure_seconds is None else [[exposure_seconds / 86400.0]],
        numbside=[15],
        maxmtmagcatl=16.0,
        boolfitt=False,
        boolplot=False,
        boolplotcntp=False,
        boolplotrflx=False,
        boolanim=False,
        seedrand=12,
    )
    if exposure_seconds is not None and (not np.isfinite(exposure_seconds) or exposure_seconds <= 0):
        with pytest.raises(ValueError, match='finite and positive in days'):
            lygos.init(**configuration)
        return
    result = lygos.init(**configuration)

    count_rate_cube = np.asarray(result["cntpdata"])
    assert count_rate_cube.shape == (15, 15, time.size)
    assert np.nanmin(count_rate_cube) == pytest.approx(10.0)
    assert np.nanmax(count_rate_cube) > 10.0
    expected_exposure_seconds = 160.0 if exposure_seconds is None else exposure_seconds
    assert result["timeexpo"][0][0] == pytest.approx(expected_exposure_seconds / 86400.0)


def test_background_difference_and_variability_isolate_the_variable_star():
    stack = synthetic_stack()
    background_free = stack.subtract_background()
    assert abs(np.median(background_free.flux)) < 2.0
    variability = stack.variability_map()
    # the variable star at column 4, row 15 is far more variable than the constant star at the center
    assert variability[15, 4] > 5.0 * variability[10, 10]
    difference = stack.difference()
    assert abs(np.median(difference.flux[:, 10, 10])) < 5.0


def test_relative_variability_products_use_good_frames_and_ignore_invalid_pixels(monkeypatch):
    from importlib import import_module
    from unittest.mock import Mock
    from tdpy.numerics import robust_scatter

    variability = import_module("lygos.variability")
    assert variability.robust_scatter is robust_scatter
    shared_scatter = Mock(wraps=robust_scatter)
    monkeypatch.setattr(variability, "robust_scatter", shared_scatter)
    flux = np.array([
        [[9.0, 20.0], [30.0, np.nan]],
        [[10.0, 20.0], [33.0, np.nan]],
        [[11.0, 20.0], [27.0, np.nan]],
        [[100.0, 40.0], [20.0, np.nan]],
    ])
    stack = ImageStack(flux=flux, time=np.arange(4), quality=[0, 0, 0, 1])

    products = lygos.compute_variability_products(stack)

    np.testing.assert_allclose(products["temporal_median"][:2, :1], [[10.0], [30.0]])
    np.testing.assert_allclose(products["relative_variability_percent"][:2, :1], [[14.826], [14.826]])
    assert products["relative_variability_percent"][0, 1] == 0.0
    assert np.isnan(products["temporal_median"][1, 1])
    np.testing.assert_allclose(stack.relative_variability_map(), products["relative_variability_percent"])
    assert shared_scatter.call_count == 2
    assert all(call.kwargs == {"axis": 0} for call in shared_scatter.call_args_list)


def test_relative_variability_plot_writes_nonblank_image(tmp_path):
    time = np.arange(5, dtype=float)
    flux = np.full((5, 3, 3), 100.0)
    flux[:, 1, 2] = np.array([80.0, 100.0, 120.0, 100.0, 80.0])
    stack = ImageStack(flux=flux, time=time, time_format="BTJD", label="Test stack")
    output_path = tmp_path / "variability.png"

    products = lygos.plot_variability_summary(stack, output_path)

    image = Image.open(output_path)
    assert image.width > 100 and image.height > 100
    assert np.nanargmax(products["relative_variability_percent"]) == 5


def test_relative_variability_rejects_fewer_than_two_good_frames():
    stack = ImageStack(flux=np.ones((2, 3, 3)), time=[0.0, 1.0], quality=[0, 1])

    with pytest.raises(ValueError, match="two good time samples"):
        lygos.compute_variability_products(stack)


def test_aperture_photometry_recovers_injected_flux_and_variability():
    stack = synthetic_stack().subtract_background()
    aperture = stack.circular_aperture(5.0)
    light_curve = stack.aperture_photometry(aperture)
    # a radius of 3.3 sigma encloses 99.6% of a Gaussian star of total flux 2 pi sigma^2 amplitude
    expected = 2.0 * np.pi * 1.5**2 * 100.0  # [e-/s pixel]
    assert np.median(light_curve["flux"]) == pytest.approx(expected, rel=0.05)
    variable = stack.aperture_photometry(stack.circular_aperture(4.0, center=(4.0, 15.0)))
    assert np.ptp(variable["flux"]) / np.median(variable["flux"]) > 0.6
    assert np.all(light_curve["flux_error"] > 0.0)
    threshold = stack.threshold_aperture(5.0)
    assert threshold[10, 10] and not threshold[0, 0]


def test_polygon_aperture_rasterizes_custom_shape_and_extracts_its_pixels():
    stack = synthetic_stack(number=4)
    vertices = np.array([
        [2.5, 2.5], [8.5, 2.5], [8.5, 6.5],
        [5.5, 6.5], [5.5, 4.5], [2.5, 4.5],
    ])

    aperture = stack.polygon_aperture(vertices)
    light_curve = stack.aperture_photometry(aperture)

    assert aperture.shape == stack.flux.shape[1:]
    assert aperture[3, 3] and aperture[5, 6]
    assert not aperture[5, 3] and not aperture[10, 10]
    np.testing.assert_allclose(light_curve["flux"], np.nansum(stack.flux[:, aperture], axis=1))

    with pytest.raises(ValueError, match="at least 3"):
        stack.polygon_aperture([[0.0, 0.0], [1.0, 1.0]])


def test_centroid_and_time_binning():
    stack = synthetic_stack().subtract_background()
    column, row = stack.centroid(stack.circular_aperture(4.0))
    np.testing.assert_allclose(np.median(column), 10.0, atol=0.1)
    np.testing.assert_allclose(np.median(row), 10.0, atol=0.1)
    binned = stack.bin_time(0.5)
    assert len(binned) < len(stack) and np.all(np.diff(binned.time) > 0.0)


def test_resampling_preserves_identity_and_tracks_sky_offsets():
    image = gaussian_scene(31, (15.0, 15.0), sky=0.0)
    grid = tangent_plane_wcs(CENTER, 31, 0.11)
    np.testing.assert_allclose(resample_image(image, grid, grid, (31, 31)), image, atol=1e-6)
    # on a north-up, east-left grid centered 2 pixels east of the star, the star moves 2 pixels west (right)
    offset = 2 * 0.11 / 3600.0 / np.cos(CENTER.dec.radian)  # [deg] of right ascension
    east = SkyCoord(CENTER.ra.deg + offset, CENTER.dec.deg, unit="deg")
    shifted = resample_image(image, grid, tangent_plane_wcs(east, 31, 0.11), (31, 31))
    rows, columns = np.indices(shifted.shape)
    weight = np.nan_to_num(shifted)
    assert (weight * columns).sum() / weight.sum() == pytest.approx(17.0, abs=0.05)


def test_resampling_rejects_nonfinite_input_pixels():
    image = gaussian_scene(31, (15.0, 15.0), sky=0.0)
    image[15, 15] = np.nan
    grid = tangent_plane_wcs(CENTER, 31, 0.11)

    with pytest.raises(ValueError, match='finite pixels'):
        resample_image(image, grid, grid, (31, 31))


def test_centroid_rejects_nonfinite_flux_inside_aperture():
    stack = synthetic_stack()
    stack.flux[0, 10, 10] = np.nan

    with pytest.raises(ValueError, match='non-finite flux'):
        stack.centroid(stack.circular_aperture(4.0))


def test_read_tess_cutout_parses_tesscut_files(tmp_path):
    stack = synthetic_stack(number=5)
    columns = fits.ColDefs([
        fits.Column(name="TIME", format="D", array=np.r_[stack.time[:4], np.nan]),
        fits.Column(name="FLUX", format="441E", dim="(21, 21)", array=stack.flux),
        fits.Column(name="FLUX_ERR", format="441E", dim="(21, 21)", array=stack.error),
        fits.Column(name="FLUX_BKG", format="441E", dim="(21, 21)", array=np.zeros_like(stack.flux)),
        fits.Column(name="QUALITY", format="J", array=stack.quality),
    ])
    primary = fits.PrimaryHDU(header=fits.Header({"SECTOR": 14, "CAMERA": 2, "CCD": 3}))
    aperture = fits.ImageHDU(np.zeros((21, 21), dtype=np.int32), header=stack.wcs.to_header(), name="APERTURE")
    path = tmp_path / "tess-s0014-2-3_cutout.fits"
    fits.HDUList([primary, fits.BinTableHDU.from_columns(columns, name="PIXELS"), aperture]).writeto(path)
    cutout = lygos.read_tess_cutout(path)
    # the frame without a time stamp is dropped
    assert cutout.shape == (4, 21, 21)
    assert cutout.metadata["sector"] == 14 and cutout.time_format == "BTJD"
    column, row = cutout.pixel_of(CENTER)
    assert column == pytest.approx(10.0, abs=1e-6) and row == pytest.approx(10.0, abs=1e-6)


def write_roman_file(path, science, exptime=300.0):
    """Write a gzipped file shaped like an OpenUniverse 2024 Roman image."""
    header = tangent_plane_wcs(CENTER, science.shape[0], 0.11).to_header()
    primary = fits.PrimaryHDU(header=fits.Header({"EXPTIME": exptime, "MJD-OBS": 62000.5, "FILTER": "J129",
                                                  "SCA_NUM": 7, "ZPTMAG": 26.0}))
    hdul = fits.HDUList([primary, fits.ImageHDU(science * exptime, header=header, name="SCI"),
                         fits.ImageHDU(np.ones_like(science, dtype=np.float32), header=header, name="ERR"),
                         fits.ImageHDU(np.zeros(science.shape, dtype=np.int32), name="DQ")])
    with gzip.open(path, "wb") as stream:
        hdul.writeto(stream)


class LocalFilesystem:
    def open(self, path, mode="rb", **kwargs):
        return open(path, mode)

    def get(self, source, destination):
        import shutil

        shutil.copyfile(source, destination)


def test_roman_streaming_cutout_matches_the_full_image(tmp_path, monkeypatch):
    science = gaussian_scene(201, (100.0, 60.0), amplitude=5.0, sky=0.4)  # [counts/s]
    path = tmp_path / "Roman_TDS_simple_model_J129_10_7.fits.gz"
    write_roman_file(path, science)
    monkeypatch.setattr(roman, "_filesystem", LocalFilesystem)
    _, header, rows = roman._stream_rows(str(path), header_only=False, row_stop=80)
    assert header["NAXIS1"] == 201 and rows.shape == (80, 201)
    np.testing.assert_allclose(rows, science[:80] * 300.0)
    record = {"band": "J129", "pointing": 10, "detector": 7, "mjd": 62000.5, "exptime": 300.0,
              "separation": 0.0, "path": str(path)}
    monkeypatch.setattr(roman, "find_roman_images", lambda *args, **kwargs: [record])
    target = tangent_plane_wcs(CENTER, 201, 0.11).pixel_to_world(100, 60)
    stack = roman.get_roman_cutout(target, size=21, align=False)
    np.testing.assert_allclose(stack.flux[0], science[50:71, 90:111])
    aligned = roman.get_roman_cutout(target, size=21, align=True)
    assert np.nanargmax(aligned.flux[0]) == np.ravel_multi_index((10, 10), (21, 21))
    full = roman.read_roman_image(record, cache_dir=tmp_path / "cache")
    np.testing.assert_allclose(full.flux[0], science)
    assert full.unit == "counts/s" and full.band == "J129"


def test_find_roman_images_selects_covering_detectors(monkeypatch):
    pointings = {"ra": np.array([[150.0, 151.0], [150.01, 152.0]]), "dec": np.array([[2.0, 2.0], [2.0, 2.0]]),
                 "band": np.array(["J129", "H158"]), "mjd": np.array([62010.0, 62000.0]),
                 "exptime": np.array([300.0, 300.0])}
    monkeypatch.setattr(roman, "load_roman_pointings", lambda *args, **kwargs: pointings)
    monkeypatch.setattr(roman, "list_roman_images",
                        lambda band, *args, **kwargs: {(0, 1): "a.fits.gz", (1, 1): "b.fits.gz"})
    records = roman.find_roman_images(CENTER, bands=("J129", "H158"))
    assert [(record["band"], record["pointing"], record["detector"]) for record in records] == [
        ("H158", 1, 1), ("J129", 0, 1)]
    assert roman.find_roman_images(CENTER, bands=("J129", "H158"), mjd_range=(62005.0, 62020.0))[0]["band"] == "J129"


@pytest.mark.parametrize('typeplotback', [None, 'white', 'dark'])
def test_visualizations_write_images_and_animations(tmp_path, typeplotback, monkeypatch):
    import lygos.visualization as visualization

    stack = synthetic_stack(number=8)
    aperture = stack.circular_aperture(3.0)
    light_curve = stack.aperture_photometry(aperture)
    background = (0, 0, 0) if typeplotback == 'dark' else (255, 255, 255)
    for path in (lygos.plot_image(stack, tmp_path / "median", aperture=aperture, markers={"Star": (10.0, 10.0)},
                                 typeplotback=typeplotback),
                 lygos.plot_image(stack, tmp_path / "variability", frame="variability", sky=False,
                                  typeplotback=typeplotback),
                 lygos.plot_mosaic(stack, tmp_path / "mosaic", difference=True, typeplotback=typeplotback),
                 lygos.plot_light_curve(light_curve, tmp_path / "light_curve", typeplotback=typeplotback)):
        with Image.open(path) as image:
            pixels = np.asarray(image.convert('RGB'))
            assert tuple(pixels[0, 0]) == background
            assert np.any(pixels != background)
    frame_layouts = []
    figure_to_frame = visualization.figure_to_frame

    def capture_frame_layout(figure, *args, **kwargs):
        figure.canvas.draw()
        frame_layouts.append((figure.canvas.get_width_height(),
                              tuple(axis.get_position().bounds for axis in figure.axes)))
        return figure_to_frame(figure, *args, **kwargs)

    monkeypatch.setattr(visualization, "figure_to_frame", capture_frame_layout)
    animation = lygos.animate_stack(stack, tmp_path / "movie", aperture=aperture, light_curve=light_curve,
                                    difference=True, typeplotback=typeplotback)
    assert len(frame_layouts) == len(stack)
    for dimensions, axes in frame_layouts[1:]:
        assert dimensions == frame_layouts[0][0]
        np.testing.assert_allclose(axes, frame_layouts[0][1], atol=1e-8, rtol=0.0)
    with Image.open(animation) as gif:
        assert gif.n_frames == len(stack)
        for index in range(gif.n_frames):
            gif.seek(index)
            assert gif.convert('RGB').getpixel((0, 0)) == background
    with pytest.raises(ValueError):
        lygos.image_normalization(np.full((3, 3), np.nan))


def test_synthetic_imagestack_notebook_calls_pipeline_without_local_paths():
    import json
    from pathlib import Path

    notebook_path = Path(lygos.__file__).parents[1] / "examples" / "synthetic_image_stack.ipynb"
    print("Reading from examples/synthetic_image_stack.ipynb...")
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    code = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    document = json.dumps(notebook)

    assert "ImageStack(" in code
    assert "aperture_photometry(" in code
    assert "compute_variability_products(" in code
    assert "plot_variability_summary(" in code
    assert 'repository_root / "examples" / "visuals"' in code
    assert "expected_counts" in code and "exposure_seconds" in code
    assert "/" + "Users/" not in document


@pytest.mark.skipif(os.environ.get("LYGOS_TEST_NETWORK") != "1", reason="set LYGOS_TEST_NETWORK=1 to query archives")
def test_public_archives_return_tess_and_roman_images(tmp_path):
    cutout = lygos.get_tess_cutout((291.366304, 42.78435924), sector=14, size=5, cache_dir=tmp_path)[0]
    assert cutout.shape[1:] == (5, 5) and len(cutout) > 1000
    roman_stack = lygos.get_roman_cutout((9.6632, -43.88128), "J129", size=11, max_frames=2,
                                         cache_dir=tmp_path)
    assert roman_stack.shape == (2, 11, 11)
