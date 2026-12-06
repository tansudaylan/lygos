import numpy as np
import pytest

from lygos.tess import plot_tess_sky_coverage


def test_tess_sky_coverage_estimates_cumulative_unique_area(monkeypatch, tmp_path):
    from unittest.mock import Mock
    import lygos.tess as tess
    from tdpy.tess import mollweide_longitude_from_right_ascension

    assert tess.mollweide_longitude_from_right_ascension is mollweide_longitude_from_right_ascension
    longitude = Mock(wraps=mollweide_longitude_from_right_ascension)
    monkeypatch.setattr(tess, "mollweide_longitude_from_right_ascension", longitude)

    def mocked_visibility(targets, sectors):
        return {
            target_name: (sector,)
            for index, target_name in enumerate(targets)
            if (sector := (index // 8 + 1)) <= 3 and index < 24
        } | {
            target_name: ()
            for index, target_name in enumerate(targets)
            if index >= 24
        }

    monkeypatch.setattr(tess, "tess_target_visibility", mocked_visibility)
    output_path = tmp_path / "coverage.png"
    result = plot_tess_sky_coverage((1, 2, 3), output_path, sample_count=32)

    longitude.assert_called_once()
    right_ascension = np.random.default_rng(0).uniform(0.0, 360.0, 32)
    np.testing.assert_array_equal(longitude.call_args.args[0], right_ascension)
    np.testing.assert_array_equal(
        mollweide_longitude_from_right_ascension(right_ascension),
        np.deg2rad(((180.0 - right_ascension) % 360.0) - 180.0),
    )
    total_sky_area_deg2 = 4.0 * np.pi * (180.0 / np.pi) ** 2
    np.testing.assert_array_equal(result["sector_numbers"], (1, 2, 3))
    np.testing.assert_allclose(
        result["cumulative_area_deg2"], total_sky_area_deg2 * np.array((0.25, 0.5, 0.75))
    )
    np.testing.assert_array_equal(result["sample_sector_counts"], [1] * 24 + [0] * 8)
    assert np.all(result["area_uncertainty_deg2"] > 0.0)
    assert output_path.is_file()


@pytest.mark.parametrize("sectors", [(), (2, 1), (1, 1), (0, 1)])
def test_tess_sky_coverage_rejects_invalid_sector_order(sectors, tmp_path):
    with pytest.raises(ValueError):
        plot_tess_sky_coverage(sectors, tmp_path / "coverage.png", sample_count=32)


def test_tess_sky_coverage_requires_enough_samples(tmp_path):
    with pytest.raises(ValueError, match="at least 32"):
        plot_tess_sky_coverage((1,), tmp_path / "coverage.png", sample_count=31)


@pytest.mark.parametrize('collisions', [(), ('coverage',), ('animation',), ('coverage', 'animation')])
def test_coverage_example_reuses_utc_timestamp_and_preserves_prior_outputs(tmp_path, monkeypatch, collisions):
    from pathlib import Path
    import runpy
    from unittest.mock import Mock
    import lygos
    from tdpy.paths import utc_second_timestamp
    from tdpy.verbosity import print

    source = Path(__file__).resolve().parents[1] / 'examples/tess_sector_coverage/tess_sector_coverage.py'
    example = runpy.run_path(str(source))
    namespace = example['run_example'].__globals__
    assert namespace['utc_second_timestamp'] is utc_second_timestamp
    shared = Mock(return_value='20261125_123456')
    monkeypatch.setitem(namespace, 'utc_second_timestamp', shared)
    monkeypatch.setitem(namespace, 'VISUAL_PATH', tmp_path)
    marker_paths = []
    for index, collision in enumerate(collisions):
        tag = '20261125_123456' + (f'_{index + 1:02d}' if index else '')
        filename = (f'tess_cumulative_sky_coverage_{tag}.png' if collision == 'coverage'
                    else f'tess_sector_timeline_{tag}.gif')
        marker = tmp_path / filename
        print(f'Writing to {marker}...')
        marker.write_bytes(b'prior output')
        marker_paths.append(marker)
    coverage = {'cumulative_area_deg2': np.array([4.]), 'area_uncertainty_deg2': np.array([1.])}
    mock_coverage = Mock(return_value=coverage)
    mock_animation = Mock(return_value=tmp_path / 'animation.gif')
    monkeypatch.setattr(lygos, 'plot_tess_sky_coverage', mock_coverage)
    monkeypatch.setitem(namespace, 'animate_tess_sectors', mock_animation)

    result = example['run_example'](sectors=[1], animation_sectors=[2, 3], sample_count=32, duration_ms=50)

    tag = '20261125_123456' + (f'_{len(collisions) + 1:02d}' if collisions else '')
    shared.assert_called_once_with()
    mock_coverage.assert_called_once_with((1,), tmp_path / f'tess_cumulative_sky_coverage_{tag}',
                                          sample_count=32, typefileplot='png')
    mock_animation.assert_called_once_with((2, 3), tmp_path / f'tess_sector_timeline_{tag}.gif',
                                           targets=namespace['TARGETS'], highlighted_targets=('TOI-1233',),
                                           duration_ms=50)
    assert result == {'coverage': coverage, 'animation_path': tmp_path / 'animation.gif'}
    for marker in marker_paths:
        print(f'Reading from {marker}...')
        assert marker.read_bytes() == b'prior output'