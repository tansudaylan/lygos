import numpy as np
import pytest
from astropy.table import Table

from lygos import (ImageStack, animate_cutout_designs, animate_lens_cutouts, detect_roman_sources,
                   explore_cutout_designs, iter_planned_cutouts, plan_lens_tiles, plan_source_cutouts,
                   plot_cutout_designs, recommend_lens_tiling)


def _gaussian(shape, column, row, flux, sigma):
    rows, columns = np.indices(shape)
    return flux * np.exp(-((columns - column)**2 + (rows - row)**2) / (2 * sigma**2)) / (2 * np.pi * sigma**2)


@pytest.fixture(scope='module')
def ring_field():
    """Noisy field with analytic rings, compact galaxies, and known lens supports."""
    rng = np.random.default_rng(1)
    shape = (600, 600)
    image = rng.normal(0, 1, shape)
    rows, columns = np.indices(shape)
    lens_columns, lens_rows = rng.uniform(20, 580, 12), rng.uniform(20, 580, 12)
    for column, row in zip(lens_columns, lens_rows):
        distance = np.hypot(columns - column, rows - row)  # [pixel]
        image += 40 * np.exp(-distance**2 / 8) + 6 * np.exp(-(distance - 7)**2 / 2)
    for column, row in rng.uniform(20, 580, (20, 2)):
        image += 30 * np.exp(-np.hypot(columns - column, rows - row)**2 / 12.5)
    stack = ImageStack(image, [0.0], error=np.ones(shape), label='Synthetic ring field')
    truth = Table({'column': lens_columns, 'row': lens_rows, 'support_radius': np.full(12, 11.0)})
    return stack, truth


@pytest.fixture(scope='module')
def exploration(ring_field):
    stack, truth = ring_field
    recommended = recommend_lens_tiling(truth['support_radius'])
    return explore_cutout_designs(stack, truth, zeropoint=25.0, sizes=(33, 49), overlap_fractions=(0.0, 0.5),
                                  magnitude_limits=(19.0, 21.0), recommended=recommended, false_systems=3)


def test_detected_magnitudes_follow_injected_fluxes_and_limit():
    shape = (200, 200)
    image = np.random.default_rng(3).normal(0, 0.05, shape)
    fluxes = np.array([1000.0, 300.0, 30.0])  # [count s^-1]
    positions = [(50.3, 60.7), (140.0, 50.0), (100.0, 150.0)]
    for flux, (column, row) in zip(fluxes, positions):
        image += _gaussian(shape, column, row, flux, 1.5)
    stack = ImageStack(image, [0.0])
    sources = detect_roman_sources(stack, zeropoint=25.0, magnitude_limit=21.0)
    assert len(sources) == 2
    assert np.all(np.diff(sources['magnitude']) > 0)
    expected = 25.0 - 2.5 * np.log10(fluxes[:2])  # [AB mag]
    assert np.allclose(sources['magnitude'], expected, atol=0.05)
    assert np.allclose(sources['column'], [50.3, 140.0], atol=0.1)
    assert np.allclose(sources['row'], [60.7, 50.0], atol=0.1)
    fainter = detect_roman_sources(stack, zeropoint=25.0, magnitude_limit=22.0)
    assert len(fainter) == 3


def test_detection_rejects_invalid_options():
    stack = ImageStack(np.zeros((50, 50)), [0.0])
    with pytest.raises(ValueError):
        detect_roman_sources(stack, zeropoint=np.nan, magnitude_limit=22.0)
    with pytest.raises(ValueError):
        detect_roman_sources(stack, zeropoint=25.0, magnitude_limit=22.0, min_pixels=0)


def test_source_cutouts_center_sources_and_stay_inside_detector():
    sources = Table({'source_id': [7, 8, 9], 'column': [50.4, 2.0, 98.0], 'row': [40.6, 97.0, 1.0]})
    plan = plan_source_cutouts((100, 100), sources, 21)
    assert list(plan['source_id']) == [7, 8, 9]
    assert (plan['column'][0], plan['row'][0]) == (40, 31)
    assert (plan['column'][1], plan['row'][1]) == (0, 79)
    assert (plan['column'][2], plan['row'][2]) == (79, 0)
    assert plan.meta['margin'] == 5 and plan.meta['strategy'] == 'source_centered'
    stack = ImageStack(np.arange(10000.0).reshape(100, 100), [0.0])
    cutouts = list(iter_planned_cutouts(stack, plan))
    assert [cutout.origin for cutout in cutouts] == [(40, 31), (0, 79), (79, 0)]
    assert cutouts[0].stack.metadata['source_id'] == 7
    assert cutouts[0].stack.flux[0, 10, 10] == stack.flux[0, 41, 50]
    with pytest.raises(ValueError):
        plan_source_cutouts((100, 100), sources, 21, margin=11)
    with pytest.raises(ValueError):
        list(iter_planned_cutouts(ImageStack(np.zeros((90, 100)), [0.0]), plan))


def test_regular_plan_cutouts_match_legacy_iterator():
    from lygos import iter_lens_cutouts

    stack = ImageStack(np.random.default_rng(0).normal(size=(130, 150)), [0.0])
    plan = plan_lens_tiles((130, 150), 33, 16)
    planned = list(iter_planned_cutouts(stack, plan))
    legacy = list(iter_lens_cutouts(stack, 33, 16))
    assert [cutout.origin for cutout in planned] == [cutout.origin for cutout in legacy]
    assert all(np.array_equal(left.stack.flux, right.stack.flux) for left, right in zip(planned, legacy))
    assert planned[3].stack.metadata['safe_bounds'] == (
        plan['safe_column_min'][3], plan['safe_column_stop'][3], plan['safe_row_min'][3], plan['safe_row_stop'][3])


def test_recommended_tiling_protects_support_quantile_within_overhead():
    radii = np.linspace(2.0, 20.0, 101)  # [pixel]
    design = recommend_lens_tiling(radii, quantile=0.9)
    assert design['margin'] == int(np.ceil(np.quantile(radii, 0.9)))
    assert design['overlap'] == 2 * design['margin']
    assert design['size'] % 2 == 1
    assert design['overhead'] <= 2.25
    assert recommend_lens_tiling([1.0])['size'] == 33
    with pytest.raises(ValueError):
        recommend_lens_tiling([np.nan])


def test_exploration_measures_containment_recovery_and_false_candidates(ring_field, exploration):
    stack, truth = ring_field
    designs = exploration['designs']
    identifiers = list(designs['design_id'])
    assert len(set(identifiers)) == len(identifiers)
    assert len(exploration['lenses']) == len(designs) * len(truth)
    recommended = designs[designs['recommended']]
    assert len(recommended) == 1
    # A margin as large as every support radius guarantees containment for lenses away from edges.
    assert recommended['contained'][0] == len(truth)
    assert recommended['recovered'][0] >= 10
    no_overlap = designs[designs['design_id'] == 'regular_s33_o0'][0]
    assert no_overlap['contained'] < recommended['contained'][0]
    assert np.all(designs['recovery_low'] <= designs['recovery_fraction'])
    assert np.all(designs['recovery_fraction'] <= designs['recovery_high'])
    sources = designs[designs['strategy'] == 'source_centered']
    assert set(sources['magnitude_limit']) == {19.0, 21.0}
    assert np.all(sources['cutouts'] == [np.sum(exploration['sources']['magnitude'] <= limit)
                                         for limit in sources['magnitude_limit']])
    for record in designs:
        plan = exploration['plans'][record['design_id']]
        assert len(plan) == record['cutouts']
        assert plan.meta['size'] == record['size']
        peaks = exploration['false_scores'][record['design_id']]
        # Peaks are distinct false systems in decreasing score order, and the threshold admits at most three.
        assert np.all(np.diff(peaks) <= 0)
        assert record['false_systems'] == np.sum(peaks > record['threshold']) <= 3
        outcome = exploration['lenses'][exploration['lenses']['design_id'] == record['design_id']]
        assert record['recovered'] == np.sum(outcome['center_matched'] & (outcome['best_score'] > record['threshold']))
        assert np.all(np.isfinite(plan['score']) | ~np.isfinite(plan['center_column']))


def test_exploration_rejects_invalid_options(ring_field):
    stack, truth = ring_field
    with pytest.raises(ValueError):
        explore_cutout_designs(stack, truth, zeropoint=25.0, overlap_fractions=(1.0,))
    with pytest.raises(ValueError):
        explore_cutout_designs(stack, truth, zeropoint=25.0, false_systems=-1)


def test_design_figures_and_animations_keep_the_sky_fixed(ring_field, exploration, tmp_path, monkeypatch):
    from PIL import Image
    import lygos.visualization as visualization

    stack, truth = ring_field
    figure = plot_cutout_designs(exploration, tmp_path / 'designs')
    assert figure.exists() and figure.suffix == '.png'
    captured = []
    native = visualization.figure_to_frame

    def capture(figure, **kwargs):
        captured.append([(axis.get_xlim(), axis.get_ylim()) for axis in figure.axes if axis.images])
        return native(figure, **kwargs)

    monkeypatch.setattr(visualization, 'figure_to_frame', capture)
    identifiers = list(exploration['designs']['design_id'][:4])
    result = animate_cutout_designs(stack, exploration, truth, tmp_path / 'sweep', design_ids=identifiers)
    assert result['figure'].exists()
    with Image.open(result['animation']) as animation:
        assert animation.n_frames == len(identifiers)
    # Every image panel keeps the same sky limits in every frame.
    assert all(frame == captured[0] for frame in captured)
    lens = animate_lens_cutouts(stack, exploration, truth, identifiers[1], tmp_path / 'lens', lens_indices=[0, 1, 2])
    with Image.open(lens['animation']) as animation:
        assert animation.n_frames == 3
    with pytest.raises(ValueError):
        animate_lens_cutouts(stack, exploration, truth, 'missing', tmp_path / 'lens')


def test_cutout_strategy_notebook_contract():
    import json
    from pathlib import Path

    filename = Path(__file__).parents[1] / 'examples' / 'roman_strong_lenses' / 'roman_cutout_strategies.ipynb'
    print(f'Reading from {filename}...')
    notebook = json.loads(filename.read_text())
    assert notebook['metadata']['kernelspec']['name'] == 'lygos-roman-detector'
    for cell in notebook['cells']:
        assert cell['metadata']['id'] == cell['id']
        assert cell['metadata']['language'] == ('python' if cell['cell_type'] == 'code' else 'markdown')
    code = '\n'.join(''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code')
    for call in ('draw_roman_population', 'simulate_roman_exposure', 'recommend_lens_tiling',
                 'explore_cutout_designs', 'plot_cutout_designs', 'animate_cutout_designs',
                 'animate_lens_cutouts', 'search_roman_lenses', 'visualize_lens_search'):
        assert call in code
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            assert not any(output.get('output_type') == 'error' for output in cell.get('outputs', []))
