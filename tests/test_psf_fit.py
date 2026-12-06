import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace
import os

from lygos import main as lygos_main
from pcat.fixed import sample_posterior as pcat_sample_posterior


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('number_sources', [1, 3])
def test_source_contamination_reuses_product_reduction(dtype, number_sources, monkeypatch):
    from unittest.mock import Mock
    from tdpy.statistics import sum_of_products

    state = SimpleNamespace(numbside=[2])
    xpos = np.arange(1, number_sources + 1, dtype=dtype)
    ypos = xpos + 1
    counts = xpos + 2
    parameters = np.array([.5], dtype=dtype)
    originals = [value.copy() for value in (xpos, ypos, counts, parameters)]
    images = [np.array([[index, index + 1], [index + 2, index + 3]], dtype=dtype)
              for index in range(1, number_sources + 1)]
    model = Mock(side_effect=images)
    monkeypatch.setattr(lygos_main, 'retr_cntpmodl', model)
    assert lygos_main.sum_of_products is sum_of_products
    shared = Mock(wraps=sum_of_products)
    monkeypatch.setattr(lygos_main, 'sum_of_products', shared)
    stored = [image.astype(float) for image in images]
    expected = np.array([np.sum(stored[0] * image) for image in stored[1:]])
    expected /= np.sum(stored[0])**2

    actual = lygos_main.retr_raticontsing(state, 0, xpos, ypos, counts, parameters)

    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype
    assert model.call_count == number_sources
    assert shared.call_count == number_sources - 1
    for index, call in enumerate(shared.call_args_list, start=1):
        np.testing.assert_array_equal(call.args[0], stored[0])
        np.testing.assert_array_equal(call.args[1], stored[index])
        assert call.kwargs == {}
    for value, original in zip((xpos, ypos, counts, parameters), originals):
        np.testing.assert_array_equal(value, original)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('positions', ['fixd', 'vari'])
@pytest.mark.parametrize('masked', [False, True])
def test_image_likelihood_reuses_variance_weighted_residual_sum(dtype, positions, masked, monkeypatch):
    from unittest.mock import Mock
    from tdpy.statistics import sum_squared_residuals_over_variance

    data = np.array([[1., 2.], [3., 4.]], dtype=dtype)
    model_image = np.array([[1.1, 1.8], [2.4, 4.5]], dtype=dtype)
    if masked:
        data = np.ma.array(data, mask=[[False, True], [False, False]])
    original = data.copy()
    state = SimpleNamespace(
        typefittpsfnposi=positions, fitt=SimpleNamespace(numbpnts=1, catl={'xpos': [1.], 'ypos': [2.]}),
        indxparapsfnflux=[2], indxparapsfnback=[3], indxparapsfnpsfn=[4],
        typesour='pnts', cntpdatasexp=data, booldiag=False,
    )
    parameters = np.array([1., 2., 3., 4., 5.], dtype=dtype)
    model = Mock(return_value=model_image)
    monkeypatch.setattr(lygos_main, 'retr_cntpmodl', model)
    assert lygos_main.sum_squared_residuals_over_variance is sum_squared_residuals_over_variance
    shared = Mock(wraps=sum_squared_residuals_over_variance)
    monkeypatch.setattr(lygos_main, 'sum_squared_residuals_over_variance', shared)
    expected = -0.5 * np.sum((data - model_image)**2 / data)

    actual = lygos_main.retr_llik(parameters, state, 1)

    np.testing.assert_equal(actual, expected)
    assert type(actual) is type(expected)
    np.testing.assert_equal(data, original)
    np.testing.assert_equal(shared.call_args.args[0], data - model_image)
    assert shared.call_args.args[1] is data
    shared.assert_called_once()
    assert model.call_args.args[:3] == (state, 1, 'fitt')
    np.testing.assert_array_equal(model.call_args.args[3], [1.])
    np.testing.assert_array_equal(model.call_args.args[4], [2.])
    np.testing.assert_array_equal(model.call_args.args[5], [3.])
    np.testing.assert_array_equal(model.call_args.args[6], [4.])
    np.testing.assert_array_equal(model.call_args.args[7], [5.])
    assert model.call_args.args[8] == 'pnts'
    model.assert_called_once()


@pytest.mark.parametrize('model_count', [0., 1.])
def test_image_likelihood_preserves_zero_variance_behavior(model_count, monkeypatch):
    state = SimpleNamespace(
        typefittpsfnposi='fixd', fitt=SimpleNamespace(catl={'xpos': [1.], 'ypos': [2.]}),
        indxparapsfnflux=[0], indxparapsfnback=[1], indxparapsfnpsfn=[2],
        typesour='pnts', cntpdatasexp=np.array([0., 1.]), booldiag=False,
    )
    model = np.array([model_count, 1.])
    monkeypatch.setattr(lygos_main, 'retr_cntpmodl', lambda *args: model)
    with np.errstate(divide='ignore', invalid='ignore'):
        expected = -0.5 * np.sum((state.cntpdatasexp - model)**2 / state.cntpdatasexp)
        actual = lygos_main.retr_llik(np.ones(3), state, 0)
    np.testing.assert_equal(actual, expected)
    with np.errstate(divide='raise', invalid='raise'):
        with pytest.raises(FloatingPointError):
            lygos_main.retr_llik(np.ones(3), state, 0)


@pytest.mark.parametrize('shape', ['gauscirc', 'gauselli'])
@pytest.mark.parametrize('multi_frame', [False, True])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_analytic_gaussian_psf_reuses_shared_profile_without_changing_images(shape, multi_frame, dtype, monkeypatch):
    from unittest.mock import Mock
    from tdpy.numerics import separable_gaussian_peak

    side = 9
    coordinates = np.arange(side, dtype=dtype)
    x_grid, y_grid = np.meshgrid(coordinates, coordinates, indexing='ij')
    state = SimpleNamespace(
        fitt=SimpleNamespace(typepsfnshap=shape), numbside=np.array([side]), numbsideevalhalf=3,
        xposimag=[x_grid], yposimag=[y_grid], typepsfnsubp='eval',
    )
    xpos, ypos = np.array([0.3, 5.2], dtype=dtype), np.array([0.2, 5.4], dtype=dtype)
    flux = np.array([[2., 3.], [5., 7.]], dtype=dtype) if multi_frame else np.array([2., 3.], dtype=dtype)
    background = np.array([.5, 1.5], dtype=dtype) if multi_frame else np.array(.5, dtype=dtype)
    parameters = np.array([1.3, 1.7, .4, -.8], dtype=dtype)
    originals = [value.copy() for value in (xpos, ypos, flux, background, parameters)]
    assert lygos_main.separable_gaussian_peak is separable_gaussian_peak

    def original_profile(offset_x, offset_y, width_x, width_y, *, half_exponent=True):
        if half_exponent:
            return np.exp(-0.5 * (offset_x / width_x)**2 - 0.5 * (offset_y / width_y)**2)
        return np.exp(-(offset_x / width_x)**2 - (offset_y / width_y)**2)

    monkeypatch.setattr(lygos_main, 'separable_gaussian_peak', original_profile)
    expected = lygos_main.retr_cntpmodl(state, 0, 'fitt', xpos, ypos, flux, background, parameters, 'pnts')
    shared = Mock(wraps=separable_gaussian_peak)
    monkeypatch.setattr(lygos_main, 'separable_gaussian_peak', shared)
    actual = lygos_main.retr_cntpmodl(state, 0, 'fitt', xpos, ypos, flux, background, parameters, 'pnts')
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype
    for value, original in zip((xpos, ypos, flux, background, parameters), originals):
        np.testing.assert_array_equal(value, original)
    assert shared.call_count == len(xpos)
    assert all(call.kwargs == ({'half_exponent': False} if shape == 'gauscirc' else {})
               for call in shared.call_args_list)


@pytest.mark.parametrize('multi_frame', [False, True])
def test_field_dependent_pcat_psf_in_lygos_image(multi_frame):
    from pcat.psf import FieldDependentPSF

    side = 7
    coordinate = np.arange(side, dtype=float)
    x_grid, y_grid = np.meshgrid(coordinate, coordinate, indexing='ij')
    field = np.array([0., 6.])
    offsets = np.arange(-2., 3.)
    field_x, field_y, offset_x, offset_y = np.meshgrid(field, field, offsets, offsets, indexing='ij')
    values = (2. + field_x / 6. + field_y / 12. + offset_x / 10. + offset_y / 20.)[..., None, None]
    profile = FieldDependentPSF(field, field, offsets, offsets, values)
    state = SimpleNamespace(
        fitt=SimpleNamespace(typepsfnshap='field', field_psf=profile),
        numbside=np.array([side]), numbsideevalhalf=3, xposimag=[x_grid],
        yposimag=[y_grid], typepsfnsubp='eval',
    )
    xpos, ypos = np.array([2., 4.]), np.array([2., 4.])
    flux = np.array([[2., 3.], [5., 7.]]) if multi_frame else np.array([2., 3.])
    background = np.array([0.5, 1.5]) if multi_frame else np.array(0.5)
    expected = np.zeros((side, side, 2) if multi_frame else (side, side)) + background
    for source_index in range(2):
        for row in range(int(xpos[source_index]) - 2, int(xpos[source_index]) + 3):
            for column in range(int(ypos[source_index]) - 2, int(ypos[source_index]) + 3):
                value = (2. + xpos[source_index] / 6. + ypos[source_index] / 12.
                         + (row - xpos[source_index]) / 10. + (column - ypos[source_index]) / 20.)
                expected[row, column] += value * (flux[:, source_index] if multi_frame else flux[source_index])
    actual = lygos_main.retr_cntpmodl(state, 0, 'fitt', xpos, ypos, flux, background, np.array([]), 'pnts')
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14)


def test_field_dependent_psf_is_not_clipped_to_fixed_stamp():
    from pcat.psf import FieldDependentPSF

    side = 7
    x_grid, y_grid = np.meshgrid(np.arange(side, dtype=float), np.arange(side, dtype=float), indexing='ij')
    field, offsets = np.array([0., 6.]), np.array([-6., 6.])
    profile = FieldDependentPSF(field, field, offsets, offsets, np.ones((2, 2, 2, 2, 1, 1)))
    state = SimpleNamespace(
        fitt=SimpleNamespace(typepsfnshap='field', field_psf=profile),
        numbside=np.array([side]), numbsideevalhalf=2, xposimag=[x_grid],
        yposimag=[y_grid], typepsfnsubp='eval',
    )
    actual = lygos_main.retr_cntpmodl(
        state, 0, 'fitt', np.array([3.]), np.array([3.]), np.array([2.]), 0., np.array([]), 'pnts',
    )
    np.testing.assert_allclose(actual, np.full((side, side), 2.))


def test_field_dependent_pcat_psf_runs_in_lygos_fit(tmp_path):
    from pcat.psf import FieldDependentPSF

    side = 7
    x_grid, y_grid = np.meshgrid(np.arange(side, dtype=float), np.arange(side, dtype=float), indexing='ij')
    field = np.array([0., 6.])
    offsets = np.arange(-2., 3.)
    field_x, field_y, offset_x, offset_y = np.meshgrid(field, field, offsets, offsets, indexing='ij')
    values = ((1. + field_x / 6.) * np.exp(-0.5 * (offset_x**2 + offset_y**2)))[..., None, None]
    profile = FieldDependentPSF(field, field, offsets, offsets, values)
    state = SimpleNamespace(
        typefittpsfnposi='fixd',
        fitt=SimpleNamespace(typepsfnshap='field', field_psf=profile,
                             catl={'xpos': np.array([2., 4.]), 'ypos': np.array([2., 4.])}),
        indxparapsfnflux=np.array([0, 1]), indxparapsfnback=np.array([2]),
        indxparapsfnpsfn=np.array([], dtype=int), numbside=np.array([side]), numbsideevalhalf=3,
        xposimag=[x_grid], yposimag=[y_grid], booldiag=False, typepsfnsubp='eval',
        typesour='pnts', typeverb=-1,
    )
    truth = np.array([50., 70., 2.])
    state.cntpdatasexp = lygos_main.retr_cntpmodl(
        state, 0, 'fitt', state.fitt.catl['xpos'], state.fitt.catl['ypos'],
        truth[:2], truth[2:], np.array([]), 'pnts',
    )
    likelihood, derived = lygos_main._bind_psf_fit_callbacks(0)
    assert likelihood(truth, state) == 0.
    assert likelihood(np.array([30., 90., 2.]), state) < 0.
    samples = lygos_main.sample_posterior(
        state, 8, likelihood, ('first_flux', 'second_flux', 'background'),
        (['First flux', 'count'], ['Second flux', 'count'], ['Background', 'count']),
        ('self', 'self', 'self'), np.array([20., 40., 0.5]), np.array([80., 100., 4.]),
        pathbase=str(tmp_path) + os.sep, boolforcrepr=True, boolplot=False,
        numbsamppostwalk=8, numbsampburnwalk=2, retr_dictderi=derived,
        booltqdm=False, booldiag=False, strgextn='synthetic_field_psf', typeverb=-1,
    )
    assert np.isfinite(samples['first_flux']).all()
    assert np.isfinite(samples['cntpmodlsexp']).all()
    assert samples['cntpmodlsexp'].shape[1:] == (side, side)


@pytest.mark.parametrize('position', [(0.1, 0.2), (0.1, 8.2), (8.2, 0.1), (8.2, 8.2)])
@pytest.mark.parametrize('multi_frame', [False, True])
@pytest.mark.parametrize('indexing', ['xy', 'ij'])
def test_psf_stamp_clips_at_image_boundaries(position, multi_frame, indexing):
    side = 9
    x_grid, y_grid = np.meshgrid(np.arange(side), np.arange(side), indexing=indexing)
    state = SimpleNamespace(
        fitt=SimpleNamespace(typepsfnshap='gauscirc'), numbside=np.array([side]),
        numbsideevalhalf=3, xposimag=[x_grid], yposimag=[y_grid], typepsfnsubp='eval',
    )
    xpos, ypos = (np.array([value]) for value in position)
    flux = np.array([[2.0], [5.0]]) if multi_frame else np.array([2.0])
    background = np.array([0.5, 1.5]) if multi_frame else np.array(0.5)
    expected = np.zeros((side, side, 2) if multi_frame else (side, side)) + background
    for row in range(max(0, int(xpos[0]) - 2), min(side, int(xpos[0]) + 3)):
        for column in range(max(0, int(ypos[0]) - 2), min(side, int(ypos[0]) + 3)):
            profile = np.exp(-(x_grid[row, column] - xpos[0])**2 - (y_grid[row, column] - ypos[0])**2)
            expected[row, column] += profile * (flux[:, 0] if multi_frame else flux[0])
    actual = lygos_main.retr_cntpmodl(state, 0, 'fitt', xpos, ypos, flux, background, np.array([1.0]), 'pnts')
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize('indexing', ['xy', 'ij'])
@pytest.mark.parametrize('multi_frame', [False, True])
def test_polynomial_psf_uses_supplied_coefficients_and_preserves_background(indexing, multi_frame):
    side = 9
    coordinates = np.arange(side, dtype=float)
    x_grid, y_grid = np.meshgrid(coordinates, coordinates, indexing=indexing)
    coefficients = np.array([0.001, 0.002, 0.003, 0.004, 0.005,
                             0.006, 0.007, 0.008, 0.009, 3.0, 2.0, 1.5])
    xpos, ypos = np.array([4.2]), np.array([4.4])
    flux = np.array([[2.0], [5.0]]) if multi_frame else np.array([2.0])
    background = np.array([0.5, 1.5]) if multi_frame else np.array(0.5)
    originals = [values.copy() for values in (coefficients, xpos, ypos, flux, background)]
    state = SimpleNamespace(
        fitt=SimpleNamespace(typepsfnshap='pfre'), numbside=np.array([side]),
        numbsideevalhalf=3, xposimag=[x_grid], yposimag=[y_grid], typepsfnsubp='eval',
    )
    expected = np.zeros((side, side, 2) if multi_frame else (side, side)) + background
    powers = [(1, 0), (0, 1), (1, 1), (2, 0), (0, 2),
              (2, 1), (1, 2), (3, 0), (0, 3)]
    support_start = int(xpos[0]) - state.numbsideevalhalf + 1
    support_stop = int(xpos[0]) + state.numbsideevalhalf
    for row in range(support_start, support_stop):
        for column in range(support_start, support_stop):
            dx = x_grid[row, column] - xpos[0]
            dy = y_grid[row, column] - ypos[0]
            profile = sum(value * dx**power_x * dy**power_y
                          for value, (power_x, power_y) in zip(coefficients[:9], powers))
            profile += coefficients[9] * np.exp(-dx**2 / coefficients[10] - dy**2 / coefficients[11])
            expected[row, column] += profile * (flux[:, 0] if multi_frame else flux[0])

    actual = lygos_main.retr_cntpmodl(
        state, 0, 'fitt', xpos, ypos, flux, background, coefficients, 'pnts',
    )

    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14)
    for values, original in zip((coefficients, xpos, ypos, flux, background), originals):
        np.testing.assert_array_equal(values, original)


@pytest.mark.parametrize('multi_frame', [False, True])
@pytest.mark.parametrize('source_count', [0, 1, 2])
def test_cubic_psf_model_preserves_source_frame_axes_and_background(multi_frame, source_count):
    side = 3
    coefficients = np.arange(10 * side * side, dtype=float).reshape(10, -1) / 1000.0
    coefficients[0] += 1.0
    xpos = np.array([1.2, 1.7])[:source_count]
    ypos = np.array([1.6, 1.1])[:source_count]
    flux = (np.array([[2.0, 5.0], [3.0, 7.0], [11.0, 13.0]])[:, :source_count]
            if multi_frame else np.array([2.0, 5.0])[:source_count])
    background = np.array([0.5, 1.5, 2.5]) if multi_frame else np.array(0.5)
    originals = [values.copy() for values in (coefficients, xpos, ypos, flux, background)]
    state = SimpleNamespace(
        fitt=SimpleNamespace(typepsfnshap='gauscirc'),
        numbside=np.array([side]), typepsfnsubp='regrcubipixl',
        coefspix=coefficients, booldiag=True,
    )
    shape = (side, side, 3) if multi_frame else (side, side)
    expected = np.zeros(shape) + background
    for source in range(source_count):
        dx = xpos[source] - int(xpos[source]) - 0.5
        dy = ypos[source] - int(ypos[source]) - 0.5
        basis = [1.0, dx, dy, dx**2, dx * dy, dy**2,
                 dx**3, dx**2 * dy, dx * dy**2, dy**3]
        profile = sum(value * coefficients[term].reshape(side, side)
                      for term, value in enumerate(basis))
        if multi_frame:
            for frame in range(3):
                expected[:, :, frame] += flux[frame, source] * profile
        else:
            expected += flux[source] * profile

    actual = lygos_main.retr_cntpmodl(
        state, 0, 'fitt', xpos, ypos, flux, background, np.array([1.0]), 'pnts',
    )

    assert actual.shape == shape
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14)
    for values, original in zip((coefficients, xpos, ypos, flux, background), originals):
        np.testing.assert_array_equal(values, original)


@pytest.mark.parametrize('indexing', ['xy', 'ij'])
@pytest.mark.parametrize('source_x', [4.0, 5.0])
@pytest.mark.parametrize('multi_frame', [False, True])
@pytest.mark.parametrize('psf_shape', ['empi', 'gauscirc'])
def test_psf_interpolation_tracks_source_position_and_frame_flux(indexing, source_x, multi_frame, psf_shape):
    side = 9
    coordinate = np.arange(side, dtype=float)
    x_grid, y_grid = np.meshgrid(coordinate, coordinate, indexing=indexing)
    psf_x = x_grid[2:7, 2:7]
    psf_y = y_grid[2:7, 2:7]
    psf = np.exp(-0.5 * ((psf_x - 4.0)**2 + (psf_y - 4.0)**2))
    gdat = SimpleNamespace(
        fitt=SimpleNamespace(typepsfnshap=psf_shape),
        numbside=np.array([side]), numbsideevalhalf=3, numbsidepsfnfitt=5,
        xposimag=[x_grid], yposimag=[y_grid],
        xposimagpsfn=[psf_x], yposimagpsfn=[psf_y],
        typepsfnsubp='eval',
    )
    flux = np.array([[20.0], [40.0]]) if multi_frame else np.array([20.0])
    background = np.array([2.0, 3.0]) if multi_frame else 2.0
    model = lygos_main.retr_cntpmodl(
        gdat, 0, 'fitt', np.array([source_x]), np.array([4.0]),
        flux, background, psf.ravel() if psf_shape == 'empi' else np.array([1.0]), 'pnts',
    )
    pixel = (4, int(source_x)) if indexing == 'xy' else (int(source_x), 4)
    np.testing.assert_allclose(model[pixel], [22.0, 43.0] if multi_frame else 22.0, atol=1e-12)
    assert model.shape == ((side, side, 2) if multi_frame else (side, side))
    assert np.isfinite(model).all()
    np.testing.assert_allclose(model[0, 0], background, atol=1e-12)


def test_epic_rectangular_grid_preserves_image_orientation_and_zero_fill():
    from tdpy.numerics import RectilinearInterpolator2D

    image = np.arange(30.0).reshape(5, 6)
    x_grid, y_grid = lygos_main._retr_epic_image_grid(image)
    assert x_grid.shape == y_grid.shape == image.shape
    np.testing.assert_array_equal(x_grid[0], [-5.0, -3.0, -1.0, 1.0, 3.0, 5.0])
    np.testing.assert_array_equal(y_grid[:, 0], [-4.0, -2.0, 0.0, 2.0, 4.0])
    interpolate = RectilinearInterpolator2D(x_grid, y_grid, image)
    np.testing.assert_allclose(interpolate(x_grid[0], y_grid[:, 0]), image, atol=1e-12)
    np.testing.assert_array_equal(interpolate([-10.0], y_grid[:, 0]), np.zeros((5, 1)))


def test_psf_image_inference_uses_pcat_sampler():
    assert lygos_main.sample_posterior is pcat_sample_posterior


def test_fixed_field_psf_has_no_fitted_shape_parameters():
    actual = lygos_main._retr_psf_parameters_from_medians('field', {})
    np.testing.assert_array_equal(actual, np.array([], dtype=float))


def test_public_fit_initializes_all_analysis_source_counts(tmp_path, monkeypatch):
    from astropy.table import Table

    catalog = Table({
        'ID': [101, 102], 'ra': [150., 150.0002], 'dec': [2., 2.0001],
        'Tmag': [12., 14.], 'pmRA': [0., 0.], 'pmDEC': [0., 0.],
        'RA_orig': [150., 150.0002], 'Dec_orig': [2., 2.0001], 'dstArcSec': [0., 0.8],
    })
    monkeypatch.setenv('LYGOS_PATH', str(tmp_path))
    monkeypatch.setattr(lygos_main.Catalogs, 'query_criteria', lambda **kwargs: catalog[::-1])
    captured = []
    original = lygos_main.retr_cntpmodl

    def observe_model(state, *arguments, **keywords):
        captured.append(state)
        return original(state, *arguments, **keywords)

    monkeypatch.setattr(lygos_main, 'retr_cntpmodl', observe_model)
    original_setp = lygos_main.tdpy.setp_para_defa
    labels = []

    class LabelsCaptured(Exception):
        pass

    def observe_labels(state, model_name, variable, value):
        if model_name == 'fitt' and variable == 'lablcomp':
            labels.extend(value)
            raise LabelsCaptured()
        return original_setp(state, model_name, variable, value)

    monkeypatch.setattr(lygos_main.tdpy, 'setp_para_defa', observe_labels)
    time = 2462500. + np.arange(0., 0.02, 200. / 86400.)
    with pytest.raises(LabelsCaptured):
        lygos_main.init(
            strgmast='Synthetic field', labltarg='Synthetic field', strgtarg='source_count_test',
            liststrginst=['ULTRASAT'], liststrgtypedata=['simutargpartsynt'], listtime=[[time]],
            numbside=[15], maxmtmagcatl=16., boolfitt=True, boolplot=False, boolplotcntp=False,
            boolplotrflx=False, boolanim=False, booldiag=True, seedrand=12,
        )
    assert captured
    counts = captured[0].fitt.numbpnts
    np.testing.assert_array_equal(counts, np.full(counts.shape, captured[0].fitt.catl['xpos'].size))
    assert len(labels) == captured[0].fitt.catl['xpos'].size + 1
    assert labels[0].startswith('Synthetic field')
    assert labels[-1] == 'Background'


@pytest.mark.parametrize('mode', ['valid', 'missing', 'channels', 'subpixel', 'inference'])
@pytest.mark.parametrize('typenorm', ['medi', 'mediinit'])
def test_public_fit_selects_fixed_field_psf(tmp_path, monkeypatch, mode, typenorm):
    from astropy.table import Table
    from pcat.psf import FieldDependentPSF

    catalog = Table({
        'ID': [101, 102], 'ra': [150., 150.0002], 'dec': [2., 2.0001],
        'Tmag': [12., 14.], 'pmRA': [0., 0.], 'pmDEC': [0., 0.],
        'RA_orig': [150., 150.0002], 'Dec_orig': [2., 2.0001], 'dstArcSec': [0., 0.8],
    })
    monkeypatch.setenv('LYGOS_PATH', str(tmp_path))
    monkeypatch.setattr(lygos_main.Catalogs, 'query_criteria', lambda **kwargs: catalog[::-1])
    field = np.array([-1., 15.])
    offsets = np.array([-10., -2., 0., 2., 10.])
    grid = np.meshgrid(field, field, offsets, offsets, indexing='ij')
    width = np.where(grid[0] == field[0], 1., 3.)
    values = (np.exp(-0.5 * (grid[2]**2 + grid[3]**2) / width**2) / (2. * np.pi * width**2))[..., None, None]
    if mode == 'channels':
        values = np.repeat(values, 2, axis=-1)
    profile = FieldDependentPSF(field, field, offsets, offsets, values)
    left = profile.evaluate(field[0], 0., np.array([0., 2.]), np.zeros(2))[0, :, 0]
    right = profile.evaluate(field[1], 0., np.array([0., 2.]), np.zeros(2))[0, :, 0]
    assert left[1] / left[0] < right[1] / right[0]
    original = lygos_main.retr_cntpmodl
    calls = []
    raw_fits = []
    original_regression = lygos_main.retr_mlikregr

    def observe_model(state, instrument, model_name, *arguments, **keywords):
        if model_name == 'fitt' and state.fitt.typepsfnshap == 'field':
            assert state.fitt.field_psf is profile
            np.testing.assert_array_equal(state.fitt.parapsfn, np.array([]))
            calls.append(state)
        return original(state, instrument, model_name, *arguments, **keywords)

    monkeypatch.setattr(lygos_main, 'retr_cntpmodl', observe_model)

    def observe_regression(data, design, variance):
        solution, covariance = original_regression(data, design, variance)
        if design.ndim == 2 and design.shape[0] == 15 * 15:
            raw_fits.append((data.copy(), design.copy(), variance.copy(), solution.copy()))
        return solution, covariance

    monkeypatch.setattr(lygos_main, 'retr_mlikregr', observe_regression)
    time = 2462500. + np.arange(0., 0.02, 200. / 86400.)
    configuration = dict(
        strgmast='Synthetic field', labltarg='Synthetic field', strgtarg='field_psf_test',
        liststrginst=['ULTRASAT'], liststrgtypedata=['simutargpartsynt'], listtime=[[time]],
        numbside=[15], maxmtmagcatl=16., boolfitt=True, boolplot=False, boolplotcntp=False,
        boolplotrflx=False, boolanim=False, booldiag=True, seedrand=12, typenorm=typenorm,
        dictfitt={'typepsfnshap': 'field', 'field_psf': None if mode == 'missing' else profile},
        typepsfninfe='locl' if mode == 'inference' else 'fixd',
        typepsfnsubp='regrcubipixl' if mode == 'subpixel' else 'eval',
    )
    if mode != 'valid':
        message = 'single-channel' if mode in ('missing', 'channels') else 'fixed direct evaluation'
        with pytest.raises(ValueError, match=message):
            lygos_main.init(**configuration)
        return
    result = lygos_main.init(**configuration)
    assert calls
    assert np.isfinite(np.asarray(result['cntpdata'])).all()
    state = calls[-1]
    xpos, ypos = state.fitt.catl['xpos'], state.fitt.catl['ypos']
    columns = [original(state, 0, 'fitt', xpos[index:index + 1], ypos[index:index + 1],
                        np.ones(1), 0., state.fitt.parapsfn, 'pnts').ravel()
               for index in range(xpos.size)]
    design = np.column_stack((*columns, np.ones(state.numbpixl)))
    assert raw_fits
    data, actual_design, variance, actual = raw_fits[0]
    assert 0 < len(raw_fits) < 10
    assert np.isfinite(state.medifittcntsinit).all()
    np.testing.assert_allclose(actual_design, design, rtol=1e-14, atol=1e-14)
    weights = 1. / np.sqrt(variance)
    expected = np.linalg.lstsq(design * weights[:, None], data * weights, rcond=None)[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('case', ['centered', 'off_center', 'zero', 'nonfinite', 'masked'])
def test_psf_central_fraction_reuses_reference_sum(dtype, case, monkeypatch):
    from unittest.mock import Mock
    from tdpy.statistics import normalize_by_sum

    image = np.arange(1., 10., dtype=dtype).reshape(3, 3)
    if case == 'zero':
        image[:] = 0
    elif case == 'nonfinite':
        image[0, 0] = np.nan
    elif case == 'masked':
        image = np.ma.array(image, mask=[[True, False, False], [False] * 3, [False] * 3])
    original = image.copy()
    coordinate = 0.9 if case == 'off_center' else 1.0
    state = SimpleNamespace(
        typefittpsfnposi='fixd',
        fitt=SimpleNamespace(catl={'xpos': np.array([coordinate]), 'ypos': np.array([1.])}),
        indxparapsfnflux=np.array([0]), indxparapsfnback=np.array([1]),
        indxparapsfnpsfn=np.array([2]), numbside=np.array([3]),
        cntpdatasexp=np.ones((3, 3), dtype=dtype),
    )
    parameters = np.array([1., 0., 1.], dtype=dtype)
    monkeypatch.setattr(lygos_main, 'retr_cntpmodl', lambda *args: image.copy())
    monkeypatch.setattr(lygos_main, 'normalize_by_sum', lambda values, *, reference: values / np.sum(reference))
    with np.errstate(divide='ignore', invalid='ignore'):
        expected = lygos_main.retr_dictderipsfn(parameters, state, 0)
    shared = Mock(wraps=normalize_by_sum)
    monkeypatch.setattr(lygos_main, 'normalize_by_sum', shared)
    with np.errstate(divide='ignore', invalid='ignore'):
        actual = lygos_main.retr_dictderipsfn(parameters, state, 0)

    assert actual.keys() == expected.keys()
    for key in actual:
        np.testing.assert_equal(actual[key], expected[key])
        np.testing.assert_array_equal(np.ma.getmaskarray(actual[key]), np.ma.getmaskarray(expected[key]))
        assert type(actual[key]) is type(expected[key])
    if case == 'off_center':
        assert 'fraccent' not in actual
        shared.assert_not_called()
    else:
        shared.assert_called_once()
        np.testing.assert_equal(shared.call_args.args[0], image[1, 1])
        np.testing.assert_equal(shared.call_args.kwargs['reference'], image)
    np.testing.assert_equal(image, original)


def test_psf_callbacks_use_explicit_instrument_and_write_scalar_medians(tmp_path, monkeypatch):
    evaluated_instruments = []
    gdat = SimpleNamespace(
        typefittpsfnposi='fixd',
        fitt=SimpleNamespace(catl={'xpos': np.array([2.0]), 'ypos': np.array([2.0])}),
        indxparapsfnflux=np.array([0]),
        indxparapsfnback=np.array([1]),
        indxparapsfnpsfn=np.array([2]),
        numbside=np.array([3, 5]),
        booldiag=False,
        typesour='pnts',
        cntpdatasexp=np.ones((5, 5)),
    )

    def model(gdat, instrument_index, *args):
        evaluated_instruments.append(instrument_index)
        return np.ones((gdat.numbside[instrument_index], gdat.numbside[instrument_index]))

    monkeypatch.setattr(lygos_main, 'retr_cntpmodl', model)
    monkeypatch.setattr(lygos_main, 'retr_raticonttotl', lambda *args: 0.25)
    likelihood, derived_parameters = lygos_main._bind_psf_fit_callbacks(1)
    parameters = np.array([1.0, 0.0, 1.0])

    assert likelihood(parameters, gdat) == 0.0
    derived = derived_parameters(parameters, gdat)

    assert evaluated_instruments == [1, 1, 1]
    assert derived['cntpmodlsexp'].shape == (5, 5)
    assert derived['fraccent'] == 1.0 / 25.0

    path = tmp_path / 'posterior_medians.csv'
    medians = {'sigmpsfnxpos': 1.0, 'sigmpsfnypos': 1.2,
               'fracskewpsfnxpos': 0.1, 'fracskewpsfnypos': -0.1}
    lygos_main._write_psf_posterior_medians(medians, path)
    table = pd.read_csv(path)
    assert len(table) == 1
    np.testing.assert_allclose(
        lygos_main._retr_psf_parameters_from_medians('gauselli', table.iloc[0].to_dict()),
        [1.0, 1.2, 0.1, -0.1],
    )


def test_psf_fit_runs_against_real_image_model_for_nonzero_instrument(tmp_path):
    side = 7
    coordinate = np.arange(side, dtype=float)
    x_grid, y_grid = np.meshgrid(coordinate, coordinate, indexing='ij')
    gdat = SimpleNamespace(
        typefittpsfnposi='fixd',
        fitt=SimpleNamespace(
            catl={'xpos': np.array([3.0]), 'ypos': np.array([3.0])},
            typepsfnshap='gauscirc',
        ),
        indxparapsfnflux=np.array([0]),
        indxparapsfnback=np.array([1]),
        indxparapsfnpsfn=np.array([2]),
        numbside=np.array([5, side]),
        numbsideevalhalf=3,
        xposimag=[x_grid[:5, :5], x_grid],
        yposimag=[y_grid[:5, :5], y_grid],
        booldiag=False,
        typepsfnsubp='eval',
        typesour='pnts',
        typeverb=-1,
    )
    truth = np.array([100.0, 2.0, 0.8])
    gdat.cntpdatasexp = lygos_main.retr_cntpmodl(
        gdat, 1, 'fitt', gdat.fitt.catl['xpos'], gdat.fitt.catl['ypos'],
        truth[[0]], truth[[1]], truth[[2]], 'pnts',
    )
    likelihood, derived = lygos_main._bind_psf_fit_callbacks(1)

    samples = lygos_main.sample_posterior(
        gdat,
        8,
        likelihood,
        ('source_flux', 'background', 'sigma'),
        (['Source flux', 'count'], ['Background', 'count'], ['PSF width', 'pixel']),
        ('self', 'self', 'self'),
        np.array([50.0, 0.0, 0.5]),
        np.array([150.0, 5.0, 1.2]),
        pathbase=str(tmp_path) + os.sep,
        boolforcrepr=True,
        boolplot=False,
        numbsamppostwalk=8,
        numbsampburnwalk=2,
        retr_dictderi=derived,
        booltqdm=False,
        booldiag=False,
        strgextn='synthetic_psf',
        typeverb=-1,
    )

    assert np.isfinite(samples['source_flux']).all()
    assert np.isfinite(samples['cntpmodlsexp']).all()
    assert samples['cntpmodlsexp'].shape[1:] == (side, side)