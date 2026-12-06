import numpy as np
import pytest
from astropy.coordinates import SkyCoord

from lygos.imagestack import ImageStack, tangent_plane_wcs
from lygos.lenses import iter_lens_cutouts


def test_native_population_draws_are_varied_calibrated_and_reproducible():
    pytest.importorskip('slsim')
    pytest.importorskip('skypy')
    if np.lib.NumpyVersion(np.__version__) >= '2.4.0':
        pytest.skip('The optional SLSim 0.1.1 population extra requires NumPy < 2.4')
    from lygos import draw_roman_population

    np.random.seed(123)
    previous = np.random.get_state()
    first = draw_roman_population(3, 3, seed=2026)
    after = np.random.get_state()
    np.testing.assert_equal(previous[1], after[1])
    assert previous[2:] == after[2:]
    second = draw_roman_population(3, 3, seed=2026)
    for column in first['truth'].colnames:
        np.testing.assert_equal(first['truth'][column], second['truth'][column])
    lenses = first['truth'][first['truth']['kind'] == 'strong_lens']
    assert np.ptp(lenses['theta_e']) > 0.1
    assert len(np.unique(lenses['source_magnitude'])) == len(lenses)
    assert np.ptp(lenses['source_e1']) > 0.05
    assert np.all(lenses['source_redshift'] > lenses['lens_redshift'])
    assert np.all(lenses['source_magnitude'] < 28)
    assert not np.allclose(lenses['source_x'], 0.05)
    assert all('amp' not in system['lens_system'].kwargs_lens_light[0] for system in first['systems'])


def test_native_population_arc_selection_and_density_counts():
    pytest.importorskip('slsim')
    pytest.importorskip('skypy')
    if np.lib.NumpyVersion(np.__version__) >= '2.4.0':
        pytest.skip('The optional SLSim 0.1.1 population extra requires NumPy < 2.4')
    from lygos import draw_roman_population

    with pytest.raises(ValueError, match='sky_area'):
        draw_roman_population(1, None, field_area=0.002, sky_area=0.005)
    population = draw_roman_population(3, None, seed=2026, field_area=0.001, sky_area=0.005,
                                       arc_magnitude_limit=23.0, max_attempts=100000)
    truth = population['truth']
    lenses = truth[truth['kind'] == 'strong_lens']
    assert len(lenses) == 3 and np.all(lenses['arc_magnitude'] < 23.0)
    # Magnification brightens the arc relative to the unlensed source.
    assert np.all(lenses['arc_magnitude'] < lenses['source_magnitude'])
    density = truth.meta['field_galaxy_density_deg2']
    galaxies = len(truth) - len(lenses)
    assert abs(galaxies - density * 0.001) < 5 * np.sqrt(density * 0.001)
    assert all('arc_magnitude' not in system for system in population['systems'])


def test_mejiro_catalog_lens_preserves_profiles_and_calibrates_magnitudes():
    pytest.importorskip('mejiro')
    from astropy.cosmology import Planck18
    from copy import deepcopy
    from mejiro.galaxy_galaxy import GalaxyGalaxy
    from lygos.lenses import _render_mejiro_scene

    lens = GalaxyGalaxy('catalog-draw', None,
        {'lens_model_list': ['SIE', 'SHEAR'], 'lens_light_model_list': ['SERSIC_ELLIPSE'],
         'source_light_model_list': ['SERSIC_ELLIPSE'], 'lens_redshift_list': [0.4, 0.4],
         'source_redshift_list': [1.3], 'z_source': 1.3, 'cosmo': Planck18},
        {'kwargs_lens': [{'theta_E': 0.9, 'e1': 0.15, 'e2': 0.05}, {'gamma1': 0.02, 'gamma2': -0.01}],
         'kwargs_lens_light': [{'R_sersic': 0.5, 'n_sersic': 3.5, 'e1': 0.12, 'e2': 0.07}],
         'kwargs_source': [{'R_sersic': 0.16, 'n_sersic': 1.0, 'e1': -0.18, 'e2': 0.06,
                            'center_x': 0.3, 'center_y': -0.12}], 'kwargs_ps': []},
        physical_params={'magnitudes': {'lens': {'F129': 21.0}, 'source': {'F129': 25.0}}}, backend='chalcedon')
    original = deepcopy(lens.kwargs_params)
    scene = _render_mejiro_scene(65, 0.15, lens_system=lens)
    assert scene.strong_lens.lens_model_list == ['SIE', 'SHEAR']
    assert scene.strong_lens.lens_light_model_list == ['SERSIC_ELLIPSE']
    assert scene.strong_lens.kwargs_source[0]['center_x'] == 0.3
    assert scene.magnitude_zeropoint is not None
    assert 'amp' in scene.strong_lens.kwargs_source[0]
    zeropoint = float(np.asarray(scene.magnitude_zeropoint).reshape(-1)[0])
    source_rate = scene.strong_lens.source_light_model.total_flux(scene.strong_lens.kwargs_source)[0]
    lens_rate = scene.strong_lens.lens_light_model.total_flux(scene.strong_lens.kwargs_lens_light)[0]
    assert source_rate == pytest.approx(10**(-0.4 * (25.0 - zeropoint)))
    assert lens_rate == pytest.approx(10**(-0.4 * (21.0 - zeropoint)))
    assert lens.kwargs_params == original


def test_native_population_field_preserves_models_and_json_provenance(tmp_path):
    _require_detector_runtime()
    pytest.importorskip('slsim')
    import json
    from lygos import draw_roman_population, simulate_roman_exposure

    population = draw_roman_population(1, 1, seed=2026)
    sources = [{**system, 'column': column, 'row': 64.25} for system, column in
               zip(population['systems'], (40.25, 90.75))]
    stack = simulate_roman_exposure(129, exposure_time=146, field_sources=sources,
                                     stamp_size=65, field_origin=(1800, 1800), seed=16,
                                     noise_realizations=0, psf_cache_dir=tmp_path)
    saved = json.loads(json.dumps(stack.metadata))
    assert saved['sources'][0]['mejiro_model']['kwargs_model']['lens_model_list'][0] == 'SIE'
    assert saved['sources'][0]['mejiro_model']['physical_params']['magnitudes']['source']['F129'] > 24
    assert saved['sources'][1]['deflector_only']
    assert saved['psf_model'] == 'STPSF' and saved['detector_engine'] == 'GalSim'
    assert all('amp' not in source['lens_system'].kwargs_lens_light[0] for source in sources)


def test_native_population_components_are_explicit_noiseless_truth(tmp_path):
    _require_detector_runtime()
    pytest.importorskip('slsim')
    from lygos import draw_roman_population, simulate_roman_exposure

    population = draw_roman_population(1, 0, seed=2026)
    stack = simulate_roman_exposure(65, exposure_time=146,
        lens_system=population['systems'][0]['lens_system'], pieces=True,
        noise_realizations=0, psf_cache_dir=tmp_path)
    source = np.asarray(stack.metadata['noiseless_source_rate'])
    assert source.shape == (65, 65)
    assert np.isfinite(source).all() and source.max() > 0
    assert 'not noisy data' in stack.metadata['component_units']
    assert not np.array_equal(source, stack.flux[0])


def _require_detector_runtime():
    import os

    if not os.environ.get('STPSF_PATH'):
        pytest.skip('Full-detector notebook requires STPSF reference data')
    pytest.importorskip('galsim')
    pytest.importorskip('stpsf')


def test_native_stpsf_galsim_detector_exposure(tmp_path):
    import os

    pytest.importorskip('galsim')
    if not os.environ.get('STPSF_PATH'):
        pytest.skip('Native detector test requires versioned STPSF reference data')
    pytest.importorskip('stpsf')
    from lygos import simulate_roman_exposure

    options = dict(exposure_time=146.0, seed=16, psf_cache_dir=tmp_path, noise_realizations=4,
                   theta_e=0.7, source_flux=30, foreground_flux=80)
    stack = simulate_roman_exposure(33, **options)
    repeated = simulate_roman_exposure(33, **options)
    np.testing.assert_equal(stack.flux, repeated.flux)
    assert np.isfinite(stack.error).all() and (stack.error > 0).all()
    assert stack.metadata['psf_model'] == 'STPSF'
    assert stack.metadata['detector_engine'] == 'GalSim'
    assert stack.unit == 'DN/s'
    for name in ('poisson_noise', 'reciprocity_failure', 'dark_noise', 'nonlinearity', 'ipc', 'read_noise'):
        assert name in stack.metadata['detector_effects']
        assert stack.metadata['effect_standard_deviation_DN'][name] > 0


def test_native_detector_effects_are_applied_once_after_field_assembly(tmp_path, monkeypatch):
    import os

    pytest.importorskip('galsim')
    if not os.environ.get('STPSF_PATH'):
        pytest.skip('Native detector test requires versioned STPSF reference data')
    pytest.importorskip('stpsf')
    from mejiro.exposure import Exposure
    from lygos import simulate_roman_exposure

    native = Exposure.__init__
    sizes = []

    def capture(self, scene, *args, **kwargs):
        sizes.append(scene.data.shape)
        native(self, scene, *args, **kwargs)

    monkeypatch.setattr(Exposure, '__init__', capture)
    sources = [{'column': 20, 'row': 20, 'foreground_flux': 80},
               {'column': 45.25, 'row': 45.5, 'theta_e': 0.7, 'source_flux': 30}]
    stack = simulate_roman_exposure(66, exposure_time=146, field_sources=sources,
                                     stamp_size=33, noise_realizations=0, psf_cache_dir=tmp_path)
    assert sizes == [(66, 66)]
    assert stack.shape == (1, 66, 66)
    assert stack.error is None
    assert stack.metadata['sources'] == sources
    assert stack.metadata['detector_stage'] == 'applied once to the assembled exposure'


def test_native_psf_grid_computes_each_node_kernel_once(tmp_path, monkeypatch):
    import os

    pytest.importorskip('galsim')
    if not os.environ.get('STPSF_PATH'):
        pytest.skip('Native detector test requires versioned STPSF reference data')
    pytest.importorskip('stpsf')
    from mejiro.instruments.roman import Roman
    from lygos import simulate_roman_exposure

    native = Roman.get_psf_kwargs
    positions = []

    def capture(self, *args, **kwargs):
        positions.append(tuple(kwargs['detector_position']))
        return native(self, *args, **kwargs)

    monkeypatch.setattr(Roman, 'get_psf_kwargs', capture)
    sources = [{'column': 10, 'row': 10, 'foreground_flux': 50}, {'column': 30, 'row': 20, 'foreground_flux': 50},
               {'column': 60, 'row': 60, 'foreground_flux': 50}]
    stack = simulate_roman_exposure(66, exposure_time=146, field_sources=sources, stamp_size=33,
                                     noise_realizations=0, psf_cache_dir=tmp_path, psf_grid=48)
    # The first two sources share the cell centered at detector pixel 24 (science offset 4 included).
    assert positions == [(24, 24), (72, 72)]
    assert stack.metadata['psf_grid'] == 48
    with pytest.raises(ValueError):
        simulate_roman_exposure(66, exposure_time=146, field_sources=sources, psf_grid=0)


def test_missing_stpsf_data_never_falls_back_to_gaussian(monkeypatch):
    pytest.importorskip('mejiro')
    from mejiro.instruments.roman import Roman
    from lygos import simulate_roman_exposure

    def missing_reference_data(*args, **kwargs):
        raise FileNotFoundError('STPSF reference data are required')

    monkeypatch.setattr(Roman, 'get_psf_kwargs', missing_reference_data)
    with pytest.raises(FileNotFoundError, match='STPSF reference data'):
        simulate_roman_exposure(33, exposure_time=146.0, seed=16)


def test_native_mejiro_field_is_reproducible_and_records_its_recipe():
    pytest.importorskip('mejiro')
    from lygos import simulate_roman_field

    sources = [{'column': 33.25, 'row': 34.0, 'theta_e': 0.7, 'source_flux': 30, 'foreground_flux': 80},
               {'column': 80, 'row': 70, 'theta_e': 0.0, 'foreground_flux': 50}]
    first = simulate_roman_field((99, 99), sources, stamp_size=33, seed=16)
    second = simulate_roman_field((99, 99), sources, stamp_size=33, seed=16)
    np.testing.assert_equal(first.flux, second.flux)
    assert first.metadata['simulator'] == 'Mejiro'
    assert first.metadata['sources'] == sources
    assert first.metadata['detector_effects'] == 'not included'
    assert first.error.shape == first.flux.shape
    assert sources[0]['column'] == 33.25


@pytest.mark.parametrize('radius', [0.0, 0.7])
def test_native_mejiro_roman_simulation(radius, monkeypatch):
    pytest.importorskip('mejiro')
    import mejiro.synthetic_image as simulation
    from unittest.mock import Mock
    from lygos import simulate_roman_lens

    native = simulation.SyntheticImage
    shared = Mock(wraps=native)
    shared.DEFAULT_KWARGS_NUMERICS = native.DEFAULT_KWARGS_NUMERICS
    monkeypatch.setattr(simulation, 'SyntheticImage', shared)
    stack = simulate_roman_lens(33, 0.15, theta_e=radius, source_flux=30, foreground_flux=80)
    assert shared.call_count == 1
    assert shared.call_args.args[1].name == 'Roman'
    assert shared.call_args.args[2] == 'F129'
    assert stack.shape == (1, 33, 33)
    assert np.isfinite(stack.flux).all()
    assert stack.metadata['simulator'] == 'Mejiro'
    assert stack.metadata['scene_backend'] == 'chalcedon'
    assert stack.metadata['pixel_scale'] == pytest.approx(0.11)
    assert stack.metadata['detector_effects'] == 'not included'


@pytest.mark.parametrize('options', [{'merge_radius': value} for value in (0, -1, np.nan, True)]
                          + [{'max_models': value} for value in (-1, 1.5, True)])
def test_invalid_association_and_model_budget_rejected(options):
    from lygos import search_roman_lenses

    with pytest.raises(ValueError):
        search_roman_lenses(ImageStack(np.ones((17, 17)), [0]), size=17, threshold=6,
                            model_candidates=False, **options)


def test_association_does_not_transitively_merge_distinct_centers(monkeypatch):
    import lygos.lenses as lenses

    def features(cutout):
        return {'score': 30.0 - cutout.origin[0], 'center_column': 8.0, 'center_row': 8.0, 'radius': 3.0}

    monkeypatch.setattr(lenses, 'annular_lens_features', features)
    stack = ImageStack(np.zeros((17, 23)), [0], error=np.ones((17, 23)))
    result = lenses.search_roman_lenses(stack, size=17, overlap=14, threshold=6,
                                        merge_radius=4, model_candidates=False)
    assert result['catalog']['candidate_group'].tolist() == [0, 0, 1]
    assert result['candidates']['candidate_column'].tolist() == [8, 14]


def test_zero_model_budget_preserves_classifications_without_fits(monkeypatch):
    import lygos.lenses as lenses

    def unexpected(*args, **kwargs):
        pytest.fail('A zero modeling budget must never call the fitter')

    monkeypatch.setattr(lenses, 'fit_lens_cutout', unexpected)
    stack = ImageStack(np.zeros((17, 23)), [0], error=np.ones((17, 23)))
    result = lenses.search_roman_lenses(stack, size=17, overlap=14, threshold=0, classifier=lambda cutout: 1,
                                        max_models=0, psf_fwhm=0.15, pixel_scale=0.11)
    assert set(result['catalog']['classification']) == {'lens_candidate'}
    assert set(result['catalog']['fit_status']) == {'budget_excluded'}
    assert result['models'] == {}


@pytest.mark.parametrize('center', [(49., 49.), (49., 73.5), (73.5, 49.), (61.3, 61.7), (98.2, 98.2)])
def test_native_injection_recovery_across_subpixel_tile_phases(center):
    pytest.importorskip('chalcedon')
    from lygos import render_lens_image, search_roman_lenses

    column, row = center
    center_x, center_y = (column - 73) * 0.11, (row - 73) * 0.11  # [arcsec]
    image = render_lens_image(147, 0.11, 0.15, theta_e=0.7, center_x=center_x, center_y=center_y,
                              source_x=center_x + 0.05, source_y=center_y + 0.02,
                              source_flux=30, foreground_flux=80)
    image += np.random.default_rng(16).normal(0, 0.025, image.shape)
    result = search_roman_lenses(ImageStack(image, [60000], error=np.full_like(image, 0.025)),
                                 size=49, margin=12, threshold=6, merge_radius=4, model_candidates=False)
    candidates = result['candidates']
    assert len(candidates)
    assert np.min(np.hypot(candidates['candidate_column'] - column, candidates['candidate_row'] - row)) < 4


def test_masked_bright_pixel_does_not_change_annular_measurement():
    from lygos import annular_lens_features

    rows, columns = np.indices((41, 41))
    radius = np.hypot(columns - 20, rows - 20)
    image = 50 * np.exp(-radius**2 / 8) + 12 * np.exp(-(radius - 7)**2 / 2)
    flags = np.zeros_like(image, dtype=int)
    flags[19, 20] = 1
    original = ImageStack(image, [0], error=np.ones_like(image), metadata={'pixel_quality': flags})
    contaminated = image.copy()
    contaminated[19, 20] = 1e12
    other = ImageStack(contaminated, [0], error=np.ones_like(image), metadata={'pixel_quality': flags})
    expected = annular_lens_features(next(iter_lens_cutouts(original, 41, margin=10)))
    measured = annular_lens_features(next(iter_lens_cutouts(other, 41, margin=10)))
    assert measured == expected


def test_unmeasurable_noise_is_reported_without_aborting_search():
    from lygos import search_roman_lenses

    result = search_roman_lenses(ImageStack(np.ones((33, 65)), [0]), size=33, overlap=0,
                                 threshold=6, model_candidates=False)
    assert len(result['catalog']) == 2
    assert set(result['catalog']['classification']) == {'unusable'}
    assert all('noise' in message for message in result['catalog']['classification_message'])


def test_saved_validation_notebook_keeps_misses_and_ring_confuser(tmp_path, monkeypatch):
    _require_detector_runtime()
    pytest.importorskip('chalcedon')
    pytest.importorskip('mejiro')
    import matplotlib.pyplot as plt
    from PIL import Image

    monkeypatch.setenv('LYGOS_LENS_OUTPUT', str(tmp_path))
    namespace = {'__name__': '__main__'}
    with plt.rc_context():
        for code in _notebook_cells('roman_lens_validation.ipynb'):
            exec(code, namespace)
    summary = namespace['summary']
    assert len(summary) == 31
    assert summary.meta['simulator'] == 'Mejiro'
    lens_rows = summary['kind'] == 'lens'
    assert np.sum(lens_rows) == 27
    assert summary['recovered'][lens_rows].any()
    assert not summary['recovered'][lens_rows].all()
    ring = summary[summary['kind'] == 'unlensed ring'][0]
    assert ring['representatives'] > 0
    assert not ring['recovered']
    assert namespace['summary_figure']
    filename = namespace['summary_animation']
    print(f'Reading from {filename}...')
    with Image.open(filename) as animation:
        assert animation.n_frames == 15
        assert animation.info['loop'] == 0


def test_search_reports_source_centers_and_associates_overlapping_detections():
    from lygos import search_roman_lenses

    rows, columns = np.indices((99, 99))
    radius = np.hypot(columns - 33.25, rows - 34.0)
    image = (50 * np.exp(-radius**2 / 8) + 12 * np.exp(-(radius - 7)**2 / 2)
             + np.random.default_rng(16).normal(size=radius.shape))
    stack = ImageStack(image, [60000], error=np.ones_like(image),
                       wcs=tangent_plane_wcs(SkyCoord(150, 2, unit='deg'), 99, 0.11))
    result = search_roman_lenses(stack, size=33, overlap=24, margin=8, threshold=6, model_candidates=False,
                                 merge_radius=4)
    catalog = result['catalog']
    selected = catalog[catalog['classification'] == 'lens_candidate']
    assert len(selected) > 1
    assert len(set(selected['candidate_group'])) == 1
    assert selected['representative'].sum() == 1
    assert np.max(np.hypot(selected['candidate_column'] - 33.25, selected['candidate_row'] - 34.0)) < 3
    for record in selected:
        sky = stack.wcs.pixel_to_world(record['candidate_column'], record['candidate_row'])
        assert record['candidate_ra'] == pytest.approx(sky.ra.deg)
        assert record['candidate_dec'] == pytest.approx(sky.dec.deg)


def test_model_budget_is_applied_after_ranking_and_association(monkeypatch):
    import lygos.lenses as lenses

    rows, columns = np.indices((99, 165))
    image = np.random.default_rng(16).normal(size=rows.shape)
    for center, amplitude in ((33, 12), (131, 20)):
        radius = np.hypot(columns - center, rows - 34)
        image += 50 * np.exp(-radius**2 / 8) + amplitude * np.exp(-(radius - 7)**2 / 2)
    stack = ImageStack(image, [60000], error=np.ones_like(image))
    fitted = []

    def fit(cutout, **kwargs):
        fitted.append(cutout.origin)
        return {'success': True, 'lens': {'message': 'ok'}, 'unlensed': {'message': 'ok'}}

    monkeypatch.setattr(lenses, 'fit_lens_cutout', fit)
    result = lenses.search_roman_lenses(stack, size=33, overlap=24, margin=8, threshold=6, merge_radius=4,
                                        max_models=1, psf_fwhm=0.15, pixel_scale=0.11)
    selected = result['catalog'][result['catalog']['classification'] == 'lens_candidate']
    assert len(fitted) == 1
    assert {'success', 'duplicate', 'budget_excluded'} <= set(selected['fit_status'])
    best = selected[np.argmax(selected['score'])]
    assert best['fit_status'] == 'success'
    assert fitted[0] == (best['column'], best['row'])


@pytest.mark.parametrize('shape,size,margin', [((137, 163), 33, 8), ((121, 119), 35, 12),
                                             ((33, 33), 33, 8), ((103, 99), 17, 0)])
def test_safe_tiling_covers_every_interior_center_with_minimum_axis_count(shape, size, margin):
    from lygos.lenses import plan_lens_tiles

    plan = plan_lens_tiles(shape, size, margin=margin)
    coverage = np.zeros(shape, dtype=int)
    for tile in plan:
        coverage[tile['safe_row_min']:tile['safe_row_stop'],
                 tile['safe_column_min']:tile['safe_column_stop']] += 1
    section = np.s_[margin:shape[0] - margin, margin:shape[1] - margin]
    assert coverage[section].min() >= 1
    for axis, length in (('row', shape[0]), ('column', shape[1])):
        starts = np.unique(plan[axis])
        assert starts[0] == 0 and starts[-1] == length - size
        assert len(starts) == int(np.ceil((length - size) / (size - 2 * margin))) + 1
        if len(starts) > 1:
            assert np.diff(starts).max() - np.diff(starts).min() <= 1
    if margin:
        assert not coverage[:margin].any()
        assert not coverage[:, :margin].any()


def test_safe_tiles_contain_lens_support_at_old_tile_seams():
    from lygos.lenses import plan_lens_tiles

    plan = plan_lens_tiles((131, 147), 33, margin=8)
    for column, row in ((32, 32), (33, 33), (65, 65), (66, 66), (8, 8), (138, 122)):
        contains = ((plan['safe_column_min'] <= column) & (column < plan['safe_column_stop'])
                    & (plan['safe_row_min'] <= row) & (row < plan['safe_row_stop']))
        assert contains.any()
        tile = plan[np.flatnonzero(contains)[0]]
        assert column - tile['column'] >= 8 and tile['column'] + 32 - column >= 8
        assert row - tile['row'] >= 8 and tile['row'] + 32 - row >= 8


def test_full_roman_safe_centers_are_all_covered():
    from lygos import plan_lens_tiles

    plan = plan_lens_tiles((4088, 4088), size=65, margin=16)
    coverage = np.zeros((4088, 4088), dtype=np.uint8)
    for tile in plan:
        coverage[tile['safe_row_min']:tile['safe_row_stop'],
                 tile['safe_column_min']:tile['safe_column_stop']] = 1
    assert coverage[16:-16, 16:-16].all()
    assert len(plan) == 15129
    assert not coverage[:16].any() and not coverage[:, :16].any()


def test_saved_ffi_tiling_notebook_with_explicit_synthetic_fixture(tmp_path, monkeypatch):
    _require_detector_runtime()
    import json
    from unittest.mock import Mock
    from astropy.table import Table
    import lygos

    image = np.broadcast_to(0.0, (4088, 4088))
    stack = ImageStack(image, [60000], unit='counts/s', metadata={'simulator': 'Mejiro', 'fixture': True})
    simulator = Mock(return_value=stack)
    monkeypatch.setattr(lygos, 'simulate_roman_exposure', simulator)
    drawer = Mock(return_value={'systems': [{'stamp_size': 65} for index in range(24)],
                                'truth': Table({'object_id': np.arange(24)})})
    monkeypatch.setattr(lygos, 'draw_roman_population', drawer)
    monkeypatch.delenv('LYGOS_ROMAN_FFI', raising=False)
    monkeypatch.setenv('LYGOS_LENS_OUTPUT', str(tmp_path))
    native = lygos.visualize_lens_tiling

    def short_animation(*args, **kwargs):
        kwargs['max_frames'] = 4
        return native(*args, **kwargs)

    monkeypatch.setattr(lygos, 'visualize_lens_tiling', short_animation)
    namespace = {'__name__': '__main__'}
    for code in _notebook_cells('roman_ffi_tiling.ipynb')[:1]:
        exec(code, namespace)
    assert simulator.call_count == 1
    assert simulator.call_args.args[0] == 4088
    assert len(simulator.call_args.kwargs['field_sources']) == 24
    drawer.assert_called_once_with(6, 18, seed=2026, band='F129')
    assert all(namespace['tiling_visuals']['protected_safe'])
    assert not all(namespace['tiling_visuals']['baseline_safe'])
    filename = tmp_path / 'roman_ffi_tiling_provenance.json'
    print(f'Reading from {filename}...')
    provenance = json.loads(filename.read_text())
    assert provenance['detector_shape'] == [4088, 4088]
    assert provenance['simulator'] == 'Mejiro'
    assert provenance['simulation_recipe']['fixture']
    assert provenance['animation_style'] == 'fixed_sky_cumulative_windows'
    assert provenance['frame_covered_pixels'][-1] == provenance['eligible_pixels']
    assert (tmp_path / 'roman_ffi_tiling_plan.ecsv').exists()


def test_tiling_animation_compares_seams_on_unmodified_ffi_pixels(tmp_path, monkeypatch):
    from PIL import Image
    import lygos.visualization as visualization

    image = np.random.default_rng(16).normal(size=(131, 147))
    stack = ImageStack(image, [60000], unit='electron/s', label='Synthetic FITS fixture')
    original = stack.flux.copy()
    native = visualization.figure_to_frame
    fixed_images = []

    def capture(figure, **kwargs):
        from matplotlib.patches import Circle

        snapshots = [(np.ma.asarray(axis.images[0].get_array()).copy(), tuple(axis.images[0].get_extent()))
                     for axis in figure.axes[:3]]
        if fixed_images:
            for (image, extent), (previous, previous_extent) in zip(snapshots, fixed_images[0]):
                np.testing.assert_equal(image, previous)
                assert extent == previous_extent
        fixed_images.append(snapshots)
        assert not any(isinstance(patch, Circle) for axis in figure.axes for patch in axis.patches)
        assert not any(axis.lines for axis in figure.axes[:3])
        frame = native(figure, close_figure=False, **kwargs)
        renderer = figure.canvas.get_renderer()
        for axis in figure.axes:
            bounds = axis.get_tightbbox(renderer)
            assert bounds.x0 >= -1 and bounds.y0 >= -1
            assert bounds.x1 <= frame.width + 1 and bounds.y1 <= frame.height + 1
        import matplotlib.pyplot as plt
        plt.close(figure)
        return frame

    monkeypatch.setattr(visualization, 'figure_to_frame', capture)
    outputs = visualization.visualize_lens_tiling(stack, tmp_path / 'tiling', size=33, margin=8,
                                                  focus=(65, 65), max_frames=6)
    assert all(outputs['protected_safe'])
    assert not all(outputs['baseline_safe'])
    assert outputs['figure'].exists()
    assert outputs['animation_style'] == 'fixed_sky_cumulative_windows'
    assert np.all(np.diff(outputs['frame_covered_pixels']) >= 0)
    assert outputs['frame_covered_pixels'][-1] == outputs['eligible_pixels']
    print(f'Reading from {outputs["animation"]}...')
    with Image.open(outputs['animation']) as animation:
        assert animation.n_frames == 6
        assert animation.info['loop'] == 0
        assert animation.size == (1200, 900)
    np.testing.assert_equal(stack.flux, original)


def test_unsafe_overlap_margin_rejected():
    from lygos.lenses import plan_lens_tiles

    with pytest.raises(ValueError, match=r'2\*margin'):
        plan_lens_tiles((100, 100), 33, overlap=8, margin=8)


def test_native_lens_at_old_tile_corner_is_contained_classified_and_fitted():
    pytest.importorskip('chalcedon')
    from lygos import plan_lens_tiles, render_lens_image, search_roman_lenses, fit_lens_cutout

    rng = np.random.default_rng(42)
    image = rng.normal(0, 0.025, (99, 99))
    image[17:50, 17:50] += render_lens_image(33, 0.11, 0.15, theta_e=0.7,
                                          source_flux=30, foreground_flux=80)
    stack = ImageStack(image, [60000], error=np.full_like(image, 0.025))
    result = search_roman_lenses(stack, threshold=6, size=33, margin=8, model_candidates=False)
    plan = plan_lens_tiles(image.shape, 33, margin=8)
    safe = ((plan['safe_column_min'] <= 33) & (33 < plan['safe_column_stop'])
            & (plan['safe_row_min'] <= 33) & (33 < plan['safe_row_stop']))
    indices = np.flatnonzero(safe)
    assert len(indices) >= 1
    best = int(indices[np.argmax(np.asarray(result['catalog']['score'])[indices])])
    assert result['catalog'][best]['classification'] == 'lens_candidate'
    cutout = next(tile for index, tile in enumerate(iter_lens_cutouts(stack, 33, margin=8)) if index == best)
    fit = fit_lens_cutout(cutout, pixel_scale=0.11, psf_fwhm=0.15)
    assert fit['lens']['success']
    assert fit['lens']['parameters']['theta_e'] == pytest.approx(0.7, abs=0.04)


def test_cutouts_cover_edges_preserve_wcs_and_mask_without_mutation():
    image = np.arange(23 * 29, dtype=float).reshape(23, 29)
    image[0, 0] = np.nan
    errors = np.ones_like(image)
    errors[1, 1] = 0
    flags = np.zeros_like(image, dtype=int)
    flags[2, 2] = 1
    grid = tangent_plane_wcs(SkyCoord(150, 2, unit='deg'), 29, 0.11)
    stack = ImageStack(image, [60000], error=errors, wcs=grid, metadata={'pixel_quality': flags})
    original = stack.flux.copy()
    coverage = np.zeros_like(image, dtype=int)
    for cutout in iter_lens_cutouts(stack, size=9, overlap=4):
        column, row = cutout.origin
        coverage[row:row + 9, column:column + 9] += 1
        np.testing.assert_equal(cutout.stack.flux[0], image[row:row + 9, column:column + 9])
        assert cutout.stack.wcs.pixel_to_world(4, 4).separation(
            grid.pixel_to_world(column + 4, row + 4)).arcsec < 1e-8
        if cutout.origin == (0, 0):
            assert not cutout.valid[0, 0]
            assert not cutout.valid[1, 1]
            assert not cutout.valid[2, 2]
        cutout.stack.flux[:] = 0
    assert coverage.min() > 0
    np.testing.assert_equal(stack.flux, original)


@pytest.mark.parametrize('size,overlap', [(True, 0), (5, -1), (5, 5), (30, 0), (5.5, 0)])
def test_invalid_tiling(size, overlap):
    with pytest.raises(ValueError):
        list(iter_lens_cutouts(ImageStack(np.ones((10, 10)), [0]), size, overlap))


@pytest.mark.parametrize('kind', ['observed', 'simulated'])
@pytest.mark.parametrize('normalize', [False, True])
def test_local_roman_fits(tmp_path, kind, normalize):
    from astropy.io import fits
    from lygos.roman import read_roman_fits

    grid = tangent_plane_wcs(SkyCoord(150, 2, unit='deg'), 17, 0.11)
    header = grid.to_header()
    header['BUNIT'] = 'electron'
    primary = fits.PrimaryHDU()
    primary.header['EXPTIME'] = 100.0  # [s]
    primary.header['MJD-OBS'] = 60000.0  # [day]
    image = np.full((17, 17), 10.0)
    flags = np.zeros((17, 17), dtype=np.uint32)
    flags[0, 0] = 4
    filename = tmp_path / 'detector.fits'
    print(f'Writing to {filename}...')
    fits.HDUList([primary, fits.ImageHDU(image, header, name='SCI'),
                  fits.ImageHDU(np.ones_like(image), name='ERR'),
                  fits.ImageHDU(flags, name='DQ')]).writeto(filename)
    original = filename.read_bytes()
    stack = read_roman_fits(filename, data_kind=kind, exposure_normalize=normalize)
    np.testing.assert_allclose(stack.flux, 0.1 if normalize else 10)
    np.testing.assert_allclose(stack.error, 0.01 if normalize else 1)
    np.testing.assert_equal(stack.metadata['pixel_quality'], flags)
    assert stack.metadata['data_kind'] == kind
    assert stack.time[0] == 60000
    assert filename.read_bytes() == original


def test_classification_reports_all_tiles_and_custom_scores():
    from lygos.lenses import search_roman_lenses

    image = np.ones((17, 25))
    image[:9, :9] = np.nan
    stack = ImageStack(image, [0])
    seen = []

    def classifier(cutout):
        seen.append(cutout.origin)
        return float(cutout.origin[0])

    result = search_roman_lenses(stack, size=9, overlap=0, classifier=classifier,
                                  threshold=10, model_candidates=False)
    catalog = result['catalog']
    assert len(catalog) == 6
    assert set(catalog['classification']) == {'non_lens', 'lens_candidate', 'unusable'}
    assert len(seen) == 5
    assert result['models'] == {}
    assert catalog.meta['score_name'] == 'user_classifier'


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('with_error', [False, True])
def test_annular_lens_score_reuses_pixel_distance_grid(dtype, with_error, monkeypatch):
    from unittest.mock import Mock
    import lygos.lenses as lenses
    from tdpy.grids import pixel_distance_grid

    rows, columns = np.indices((41, 41))
    radius = np.hypot(columns - 19, rows - 21)
    rng = np.random.default_rng(16)
    image = (50 * np.exp(-radius**2 / 8) + 12 * np.exp(-(radius - 9)**2 / 2)
             + rng.normal(size=radius.shape)).astype(dtype)
    error = np.ones_like(image) if with_error else None
    stack = ImageStack(image, [0], error=error)
    cutout = next(iter_lens_cutouts(stack, 41, 0))
    original = cutout.stack.flux.copy()

    def original_grid(shape, center, *, dtype):
        grid_rows, grid_columns = np.indices(shape)
        return grid_rows, grid_columns, np.hypot(grid_columns - center[0], grid_rows - center[1])

    monkeypatch.setattr(lenses, 'pixel_distance_grid', original_grid)
    expected = lenses.annular_lens_score(cutout)
    shared = Mock(wraps=pixel_distance_grid)
    monkeypatch.setattr(lenses, 'pixel_distance_grid', shared)
    actual = lenses.annular_lens_score(cutout)

    assert actual == expected and type(actual) is type(expected)
    shared.assert_called_once()
    assert shared.call_args.args[0] == image.shape
    assert shared.call_args.kwargs == {'dtype': int}
    np.testing.assert_array_equal(cutout.stack.flux, original)


def test_default_score_selects_a_ring_and_rejects_a_smooth_galaxy():
    from lygos.lenses import annular_lens_score

    rows, columns = np.indices((41, 41))
    radius = np.hypot(rows - 20, columns - 20)
    rng = np.random.default_rng(16)
    galaxy = 50 * np.exp(-radius**2 / 8)
    noise = rng.normal(size=galaxy.shape)
    ring = 12 * np.exp(-(radius - 9)**2 / 2)
    def score(image):
        stack = ImageStack(image, [0], error=np.ones_like(image))
        return annular_lens_score(next(iter_lens_cutouts(stack, 41, 0)))
    assert score(galaxy + ring + noise) > 10
    assert score(galaxy + noise) < 6


def test_native_lens_fit_recovers_injected_radius():
    pytest.importorskip('chalcedon')
    from lygos.lenses import fit_lens_cutout, render_lens_image

    image = render_lens_image(33, 0.11, 0.15, theta_e=0.7, source_flux=30, foreground_flux=80)
    rng = np.random.default_rng(7)
    error = np.full_like(image, 0.025)
    stack = ImageStack(image + rng.normal(size=image.shape) * error, [0], error=error)
    cutout = next(iter_lens_cutouts(stack, 33, 0))
    fit = fit_lens_cutout(cutout, pixel_scale=0.11, psf_fwhm=0.15)
    assert fit['success']
    assert fit['lens']['parameters']['theta_e'] == pytest.approx(0.7, abs=0.04)
    assert fit['delta_bic'] > 50
    assert fit['lens']['chi2'] / cutout.valid.sum() < 1.2
    assert fit['lens']['model'].shape == image.shape


def test_full_roman_detector_dimensions_are_covered():
    from lygos import search_roman_lenses

    stack = ImageStack(np.broadcast_to(0.0, (4088, 4088)), [0])
    result = search_roman_lenses(stack, size=511, overlap=0, classifier=lambda cutout: 0.0,
                                  threshold=1, model_candidates=False)
    catalog = result['catalog']
    assert len(catalog) == 64
    assert max(catalog['column']) + 511 == 4088
    assert max(catalog['row']) + 511 == 4088
    assert set(catalog['classification']) == {'non_lens'}


@pytest.mark.parametrize('size', [33, 65])
def test_default_end_to_end_search_fits_a_physical_lens(size):
    pytest.importorskip('chalcedon')
    from lygos import render_lens_image, search_roman_lenses

    image = render_lens_image(size, 0.11, 0.15, theta_e=0.7, source_flux=30, foreground_flux=80)
    grid = tangent_plane_wcs(SkyCoord(150, 2, unit='deg'), size, 0.11)
    stack = ImageStack(image, [60000], error=np.full_like(image, 0.025), wcs=grid)
    result = search_roman_lenses(stack, size=size, overlap=0, threshold=6, psf_fwhm=0.15)
    assert result['catalog'][0]['classification'] == 'lens_candidate'
    assert result['catalog'][0]['fit_status'] == 'success'
    assert result['catalog'][0]['ra'] == pytest.approx(150)
    assert result['models'][0]['lens']['parameters']['theta_e'] == pytest.approx(0.7, abs=0.04)


def test_unconverged_and_failed_models_are_reported(monkeypatch):
    import lygos.lenses as lenses

    stack = ImageStack(np.ones((9, 17)), [0], error=np.ones((9, 17)))
    def failed(*args, **kwargs):
        raise ValueError('Unusable fit')
    monkeypatch.setattr(lenses, 'fit_lens_cutout', failed)
    result = lenses.search_roman_lenses(stack, size=9, overlap=0, threshold=0,
                                        classifier=lambda cutout: 1, psf_fwhm=0.15, pixel_scale=0.11)
    assert set(result['catalog']['fit_status']) == {'failed'}
    assert set(result['catalog']['fit_message']) == {'Unusable fit'}
    assert result['models'] == {}


@pytest.mark.parametrize('bad_score', [np.nan, np.inf])
def test_invalid_classifier_score_rejected(bad_score):
    from lygos import search_roman_lenses

    with pytest.raises(ValueError, match='finite scalar'):
        search_roman_lenses(ImageStack(np.ones((9, 9)), [0]), size=9, overlap=0,
                            threshold=0.5, classifier=lambda cutout: bad_score, model_candidates=False)


def _notebook_cells(name):
    import json
    from pathlib import Path

    filename = Path(__file__).parents[1] / 'examples' / 'roman_strong_lenses' / name
    print(f'Reading from {filename}...')
    notebook = json.loads(filename.read_text())
    identifiers = [cell['id'] for cell in notebook['cells']]
    assert len(set(identifiers)) == len(identifiers)
    for cell in notebook['cells']:
        assert cell['metadata']['id'] == cell['id']
        assert cell['metadata']['language'] == ('python' if cell['cell_type'] == 'code' else 'markdown')
    return [compile(''.join(cell['source']), str(filename), 'exec')
            for cell in notebook['cells'] if cell['cell_type'] == 'code']


def test_saved_synthetic_notebook_executes(monkeypatch, tmp_path):
    _require_detector_runtime()
    pytest.importorskip('chalcedon')
    pytest.importorskip('mejiro')
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, 'show', lambda: None)
    monkeypatch.setenv('LYGOS_LENS_OUTPUT', str(tmp_path))
    namespace = {'__name__': '__main__'}
    with plt.rc_context():
        for code in _notebook_cells('roman_strong_lenses.ipynb'):
            exec(code, namespace)
        assert len(namespace['catalog']) == 25
        assert namespace['selected'][namespace['best_id']]
        assert namespace['cutouts'][namespace['best_id']].origin == (16, 16)
        assert namespace['visuals']['figure'].exists()
        assert namespace['visuals']['animation'].exists()
        plt.close(namespace['figure'])


@pytest.mark.parametrize('kind', ['observed', 'simulated'])
def test_local_notebook_with_synthetic_fits_fixture(tmp_path, monkeypatch, kind):
    pytest.importorskip('chalcedon')
    import json
    from astropy.io import fits
    from astropy.table import Table
    from lygos import render_lens_image

    image = render_lens_image(65, 0.11, 0.15, theta_e=0.7, source_flux=30, foreground_flux=80)
    header = tangent_plane_wcs(SkyCoord(150, 2, unit='deg'), 65, 0.11).to_header()
    filename = tmp_path / 'synthetic_input.fits'
    print(f'Writing to {filename}...')
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(image, header, name='SCI'),
                  fits.ImageHDU(np.full_like(image, 0.025), name='ERR'),
                  fits.ImageHDU(np.zeros(image.shape, dtype=np.uint32), name='DQ')]).writeto(filename)
    for key, value in {'LYGOS_ROMAN_FITS': str(filename), 'LYGOS_ROMAN_DATA_KIND': kind,
                       'LYGOS_LENS_THRESHOLD': '6', 'LYGOS_PSF_FWHM': '0.15',
                       'LYGOS_LENS_OUTPUT': str(tmp_path / 'output')}.items():
        monkeypatch.setenv(key, value)
    namespace = {'__name__': '__main__'}
    for code in _notebook_cells('local_roman_frame.ipynb'):
        exec(code, namespace)
    output = tmp_path / 'output'
    summary_path = output / 'candidate_000000.json'
    print(f'Reading from {summary_path}...')
    summary = json.loads(summary_path.read_text())
    assert summary['success']
    assert summary['data_kind'] == kind
    assert summary['parameters_arcsec']['theta_e'] == pytest.approx(0.7, abs=0.04)
    catalog_path = output / 'cutout_classifications.ecsv'
    print(f'Reading from {catalog_path}...')
    assert Table.read(catalog_path)['fit_status'][0] == 'success'
    model_path = output / 'candidate_000000.npz'
    print(f'Reading from {model_path}...')
    with np.load(model_path) as saved:
        assert saved['model'].shape == image.shape
        assert saved['valid'].all()
    assert namespace['visuals']['figure'].exists()
    assert namespace['visuals']['animation'].exists()


def test_lens_workflow_visuals_show_native_fits_and_moving_frames(tmp_path, monkeypatch):
    pytest.importorskip('chalcedon')
    from PIL import Image
    import lygos.visualization as visualization
    from lygos import render_lens_image, search_roman_lenses

    lens = render_lens_image(33, 0.11, 0.15, theta_e=0.7, source_flux=30, foreground_flux=80)
    image = np.concatenate([lens, np.zeros_like(lens)], axis=1)
    stack = ImageStack(image, [60000], error=np.full_like(image, 0.025), unit='electron/s')
    original = stack.flux.copy()
    result = search_roman_lenses(stack, size=33, overlap=0, threshold=6, psf_fwhm=0.15, pixel_scale=0.11)
    titles = []
    native = visualization.figure_to_frame

    def capture(figure, **kwargs):
        titles.append([axis.get_title() for axis in figure.axes])
        frame = native(figure, close_figure=False, **kwargs)
        renderer = figure.canvas.get_renderer()
        for axis in figure.axes:
            bounds = axis.get_tightbbox(renderer)
            assert bounds.x0 >= -1 and bounds.y0 >= -1
            assert bounds.x1 <= frame.width + 1 and bounds.y1 <= frame.height + 1
        import matplotlib.pyplot as plt
        plt.close(figure)
        return frame

    monkeypatch.setattr(visualization, 'figure_to_frame', capture)
    paths = visualization.visualize_lens_search(stack, result, tmp_path / 'search', max_cutouts=2)
    assert paths['cutout_ids'] == [0, 1]
    assert paths['figure'].suffix == '.png'
    assert any('Unlensed comparison' in frame for frame in titles)
    assert any('SIS lens fit' in frame for frame in titles)
    print(f'Reading from {paths["animation"]}...')
    with Image.open(paths['animation']) as animation:
        assert animation.n_frames == 6
        assert animation.info['loop'] == 0
        dimensions, hashes = set(), set()
        for index in range(animation.n_frames):
            animation.seek(index)
            frame = np.array(animation.convert('RGB'))
            dimensions.add(frame.shape)
            hashes.add(frame.tobytes())
            assert frame.std() > 5
            np.testing.assert_equal(frame[0, 0], [255, 255, 255])
        assert len(dimensions) == 1
        assert len(hashes) == 6
    np.testing.assert_equal(stack.flux, original)


@pytest.mark.parametrize('background', [None, 'dark'])
def test_lens_workflow_visuals_handle_no_candidates_and_pdf(tmp_path, background):
    from PIL import Image
    from lygos import search_roman_lenses
    from lygos.visualization import visualize_lens_search

    stack = ImageStack(np.zeros((9, 9)), [0], error=np.ones((9, 9)))
    result = search_roman_lenses(stack, size=9, overlap=0, threshold=6, model_candidates=False)
    paths = visualize_lens_search(stack, result, tmp_path / 'empty', max_cutouts=1,
                                  typefileplot='pdf', typeplotback=background)
    assert paths['figure'].suffix == '.pdf'
    assert paths['animation'].exists()
    assert ('darktheme' in paths['figure'].name) == (background == 'dark')
    print(f'Reading from {paths["animation"]}...')
    with Image.open(paths['animation']) as animation:
        expected = (0, 0, 0) if background == 'dark' else (255, 255, 255)
        assert animation.convert('RGB').getpixel((0, 0)) == expected