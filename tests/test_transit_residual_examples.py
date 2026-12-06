from pathlib import Path
import builtins
import runpy

import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from matplotlib.colors import to_rgba
import tdpy.plotting as tdpy_plotting

from lygos import ImageStack
from lygos.imagestack import tangent_plane_wcs


EXAMPLE = runpy.run_path(str(
    Path(__file__).resolve().parents[1]
    / "examples/tess_median_subtracted_transits/run.py"
))


@pytest.mark.parametrize('time_tag', ['bad', '', 0, '20260230_120000', '２０２６１１２５_１２３４５６'])
def test_tess_example_rejects_bad_timestamp_before_retrieval(tmp_path, monkeypatch, time_tag):
    from unittest.mock import Mock
    from tdpy.paths import utc_second_timestamp

    run = EXAMPLE['run_target']
    namespace = run.__globals__
    assert namespace['utc_second_timestamp'] is utc_second_timestamp
    shared = Mock(wraps=utc_second_timestamp)
    retrieval = Mock(side_effect=AssertionError('Invalid timestamp reached TESSCut'))
    monkeypatch.setitem(namespace, 'utc_second_timestamp', shared)
    monkeypatch.setattr(namespace['lygos'], 'get_tess_cutout', retrieval)
    with pytest.raises(ValueError):
        run('TOI-1233', output_directory=tmp_path / 'output', time_tag=time_tag)
    shared.assert_called_once_with(time_tag, unicode_digits=True)
    retrieval.assert_not_called()
    assert not (tmp_path / 'output').exists()


def test_tess_example_uses_shared_bjd_reference():
    import ast
    from unittest.mock import Mock
    from tdpy.astro import tess_bjd_reference
    from tdpy.verbosity import print

    source = Path(EXAMPLE['__file__'])
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == 'BTJD_OFFSET_DAYS'
                              for target in node.targets))
    assert EXAMPLE['tess_bjd_reference'] is tess_bjd_reference
    shared = Mock(wraps=tess_bjd_reference)
    namespace = {'tess_bjd_reference': shared}
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
    assert namespace['BTJD_OFFSET_DAYS'] == EXAMPLE['BTJD_OFFSET_DAYS'] == 2457000.0
    assert type(namespace['BTJD_OFFSET_DAYS']) is float
    shared.assert_called_once_with()


def test_phase_fold_uses_shared_bin_centers_without_changing_photometry(monkeypatch):
    from unittest.mock import Mock
    from tdpy.numerics import bin_centers_from_edges
    from tdpy.numerics import quadrature_sum_divided_by_count
    from tdpy.exoplanet import centered_phase_fraction

    function = EXAMPLE['phase_fold_aperture_light_curve']
    namespace = function.__globals__
    assert namespace['bin_centers_from_edges'] is bin_centers_from_edges
    assert namespace['quadrature_sum_divided_by_count'] is quadrature_sum_divided_by_count
    assert namespace['centered_phase_fraction'] is centered_phase_fraction
    light_curve = {'time': np.linspace(0., 4., 81), 'flux': 100. + np.sin(np.linspace(0., 4., 81)),
                   'flux_error': np.full(81, .3), 'quality': np.zeros(81, dtype=int)}
    monkeypatch.setitem(namespace, 'bin_centers_from_edges', lambda edges: 0.5 * (edges[:-1] + edges[1:]))
    monkeypatch.setitem(namespace, 'centered_phase_fraction',
                        lambda time, period, epoch, *, use_mod_operator: (time - epoch + .5 * period) % period / period - .5)
    expected = function(light_curve, 1.7, 0.3, bin_count=20)
    shared = Mock(wraps=bin_centers_from_edges)
    quadrature = Mock(wraps=quadrature_sum_divided_by_count)
    phase = Mock(wraps=centered_phase_fraction)
    monkeypatch.setitem(namespace, 'bin_centers_from_edges', shared)
    monkeypatch.setitem(namespace, 'quadrature_sum_divided_by_count', quadrature)
    monkeypatch.setitem(namespace, 'centered_phase_fraction', phase)
    actual = function(light_curve, 1.7, 0.3, bin_count=20)
    assert actual.keys() == expected.keys()
    for key in actual:
        np.testing.assert_array_equal(actual[key], expected[key])
        assert actual[key].dtype == expected[key].dtype
    shared.assert_called_once()
    phase.assert_called_once()
    np.testing.assert_array_equal(phase.call_args.args[0], light_curve['time'])
    assert phase.call_args.args[1:] == (1.7, .3)
    assert phase.call_args.kwargs == {'use_mod_operator': True}
    assert quadrature.call_count == np.count_nonzero(actual['bin_counts'])
    for call in quadrature.call_args_list:
        values, count = call.args
        assert quadrature_sum_divided_by_count(values, count) == np.sqrt(np.sum(values**2)) / count


def test_phase_fold_bin_centers_use_tdpy():
    import subprocess
    import sys

    source = Path(__file__).resolve().parents[1] / 'examples/tess_median_subtracted_transits/run.py'
    code = '''
import runpy, sys
import numpy as np
import tdpy.astro
import tdpy.exoplanet
import tdpy.numerics
import tdpy.util
assert callable(tdpy.astro.tess_bjd_reference)
assert callable(tdpy.exoplanet.centered_phase_fraction)
assert callable(tdpy.numerics.bin_centers_from_edges)
assert callable(tdpy.numerics.quadrature_sum_divided_by_count)
example = runpy.run_path(sys.argv[1])
assert example['BTJD_OFFSET_DAYS'] == 2457000.0
assert type(example['BTJD_OFFSET_DAYS']) is float
time = np.array([-1., 0., 1.], dtype=np.float32)
expected_phase = (time - .2 + .5 * 2.) % 2. / 2. - .5
actual_phase = example['centered_phase_fraction'](time, 2., .2, use_mod_operator=True)
np.testing.assert_array_equal(actual_phase, expected_phase)
assert actual_phase.dtype == expected_phase.dtype
edges = np.array([-.5, 0., .5], dtype=np.float32)
expected = .5 * (edges[:-1] + edges[1:])
actual = example['bin_centers_from_edges'](edges)
np.testing.assert_array_equal(actual, expected)
assert actual.dtype == expected.dtype
errors = np.array([.1, .2, .3], dtype=np.float32)
count = np.int64(3)
assert example['quadrature_sum_divided_by_count'](errors, count) == np.sqrt(np.sum(errors**2)) / count
'''
    result = subprocess.run([sys.executable, '-c', code, str(source)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_phase_fold_reuses_photometry_valid_mask_without_changing_selection(dtype, monkeypatch):
    from unittest.mock import Mock
    from tdpy.statistics import photometry_valid_mask

    function = EXAMPLE['phase_fold_aperture_light_curve']
    namespace = function.__globals__
    light_curve = {
        'time': np.array([0., 1., 2., np.nan, 4., 5., 6., 7.], dtype=dtype),
        'flux': np.array([100., 110., 120., 130., np.inf, 150., 160., 170.], dtype=dtype),
        'flux_error': np.array([1., 0., -1., 1., 1., np.nan, 1., 1.], dtype=dtype),
        'quality': np.array([0, 0, 0, 0, 0, 0, 1, 0]),
    }
    original = {key: values.copy() for key, values in light_curve.items()}
    monkeypatch.setitem(namespace, 'photometry_valid_mask',
                        lambda time, flux, error, quality, **kwargs:
                        (quality == 0) & np.isfinite(time) & np.isfinite(flux) & np.isfinite(error))
    expected = function(light_curve, 2.3, 0.2, bin_count=8)
    shared = Mock(wraps=photometry_valid_mask)
    monkeypatch.setitem(namespace, 'photometry_valid_mask', shared)
    actual = function(light_curve, 2.3, 0.2, bin_count=8)

    assert actual.keys() == expected.keys()
    for key in actual:
        np.testing.assert_array_equal(actual[key], expected[key])
        assert actual[key].dtype == expected[key].dtype
    for key in light_curve:
        np.testing.assert_equal(light_curve[key], original[key])
    shared.assert_called_once()
    np.testing.assert_array_equal(shared.call_args.args[0], light_curve['time'].astype(float))
    np.testing.assert_array_equal(shared.call_args.args[1], light_curve['flux'].astype(float))
    np.testing.assert_array_equal(shared.call_args.args[2], light_curve['flux_error'].astype(float))
    np.testing.assert_array_equal(shared.call_args.args[3], light_curve['quality'])
    assert shared.call_args.kwargs == {'require_positive_error': False}
    np.testing.assert_array_equal(actual['normalized_flux'], np.array([100., 110., 120., 170.]) / 115.)
    np.testing.assert_array_equal(actual['normalized_error'], np.array([1., 0., -1., 1.]) / 115.)


@pytest.mark.parametrize("target_name", ["TOI-1233", "WASP-121 b"])
@pytest.mark.parametrize("typefileplot", ["png", "pdf"])
@pytest.mark.parametrize("typeplotback", ["white", "dark"])
def test_target_example_animates_median_subtracted_images_and_phase_curve(
    tmp_path, monkeypatch, capsys, target_name, typefileplot, typeplotback,
):
    import hashlib
    import json
    from unittest.mock import Mock
    from tdpy.serialization import file_sha256

    target = EXAMPLE["TARGETS"][target_name]
    time = np.linspace(1570.0, 1595.0, 120)
    epoch_btjd = target["epoch_bjd"] - 2457000.0
    phase = (time - epoch_btjd + 0.5 * target["period_days"]) % target["period_days"]
    phase = phase / target["period_days"] - 0.5
    rows, columns = np.indices((9, 9))
    point_spread = np.exp(-((rows - 4.0) ** 2 + (columns - 4.0) ** 2) / 2.0)
    point_spread /= point_spread.sum()
    if target_name == "TOI-1233":
        relative_flux = 1.0 - 0.01 * (np.abs(phase) < 0.04)
    else:
        relative_flux = 1.0 + 0.01 * np.cos(2.0 * np.pi * phase)
    flux = 10000.0 * relative_flux[:, None, None] * point_spread[None]
    flux += 2.0
    coordinates = target["coordinates_deg"]
    source_path = tmp_path / f"{target_name.replace(' ', '_')}_synthetic.fits"
    source_path.write_bytes(b"synthetic cached TESSCut input")
    stack = ImageStack(
        flux=flux,
        time=time,
        error=np.full_like(flux, 2.0),
        quality=np.zeros(time.size, dtype=int),
        wcs=tangent_plane_wcs(SkyCoord(*coordinates, unit="deg"), 9, 21.0),
        unit="e-/s",
        time_format="BTJD",
        mission="TESS",
        label=f"{target_name} synthetic image stack",
        metadata={"path": str(source_path), "source": "synthetic test"},
    )
    monkeypatch.setattr(EXAMPLE["lygos"], "get_tess_cutout", lambda *args, **kwargs: [stack])
    monkeypatch.setitem(EXAMPLE["run_target"].__globals__, "print", builtins.print)
    shared = Mock(wraps=file_sha256)
    monkeypatch.setitem(EXAMPLE["run_target"].__globals__, "file_sha256", shared)
    saved_figures = []
    original_save_figure = tdpy_plotting.save_figure

    def capture_save_figure(figure, *args, **kwargs):
        saved_figures.append(figure)
        return original_save_figure(figure, *args, **kwargs)

    monkeypatch.setattr(tdpy_plotting, "save_figure", capture_save_figure)

    result = EXAMPLE["run_target"](
        target_name, output_directory=tmp_path, time_tag="20261109_120000",
        max_frames=12, typefileplot=typefileplot, typeplotback=typeplotback,
    )

    assert result["manifest"]["good_frames"] == 120
    assert result["manifest"]["signal_type"] == target["signal_type"]
    assert result["manifest"]["input_source"] == "synthetic test"
    assert result["manifest"]["input_sha256"] == hashlib.sha256(b"synthetic cached TESSCut input").hexdigest()
    shared.assert_called_once_with(source_path, narrator=builtins.print)
    assert result["manifest"]["ephemeris_reference"] == target["ephemeris_reference"]
    assert result["manifest"]["ephemeris_doi"] == target["ephemeris_doi"]
    assert result["manifest"]["phase_curve_format"] == typefileplot
    assert result["phase_curve_path"].suffix == f".{typefileplot}"
    assert result["animation_path"].is_file()
    assert result["phase_curve_path"].is_file()
    assert result["manifest_path"].is_file()
    assert result["manifest"]["animation"] == result["animation_path"].name
    assert json.loads(result["manifest_path"].read_text())["animation"] == result["animation_path"].name
    collision_directory = tmp_path / "collision"
    collision_directory.mkdir()
    collision_path = collision_directory / result["animation_path"].name
    collision_path.write_bytes(b"existing animation")
    with pytest.raises(FileExistsError):
        EXAMPLE["run_target"](
            target_name, output_directory=collision_directory, time_tag="20261109_120000",
            max_frames=12, typefileplot=typefileplot, typeplotback=typeplotback,
        )
    assert collision_path.read_bytes() == b"existing animation"
    messages = capsys.readouterr().out.splitlines()
    expected_messages = {
        f"Reading from {source_path}...",
        f"Writing to {result['animation_path']}...",
        f"Writing to {result['phase_curve_path']}...",
        f"Writing to {result['manifest_path']}...",
    }
    assert expected_messages <= set(messages)
    phase_figures = [figure for figure in saved_figures if len(figure.axes) == 2]
    assert len(phase_figures) == 1
    figure = phase_figures[0]
    axes = figure.axes
    assert all(":" not in axis.get_title() for axis in axes)
    legend_labels = [text.get_text() for text in axes[0].get_legend().get_texts()]
    assert f"Transit epoch ({target['ephemeris_reference']})" in legend_labels
    binned_data = axes[1].containers[0].lines[0]
    assert binned_data.get_color() == ("black" if typeplotback == "white" else "white")
    assert binned_data.get_linestyle() == "None"
    assert axes[0].get_shared_x_axes().joined(axes[0], axes[1])
    assert all(not line.get_visible() for axis in axes
               for line in (*axis.get_xgridlines(), *axis.get_ygridlines()))
    background, foreground = tdpy_plotting.plot_background_colors(typeplotback)
    np.testing.assert_allclose(figure.get_facecolor(), to_rgba(background))
    for axis in axes:
        np.testing.assert_allclose(axis.get_facecolor(), to_rgba(background))
        np.testing.assert_allclose(axis.spines["left"].get_edgecolor(), to_rgba(foreground))


def test_target_example_missing_input_does_not_hash(tmp_path):
    import ast
    from unittest.mock import Mock

    source = Path(EXAMPLE['__file__'])
    tree = ast.parse(source.read_text(), filename=str(source))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'run_target')
    branch = next(node for node in function.body if isinstance(node, ast.If)
                  and isinstance(node.test, ast.Call) and isinstance(node.test.func, ast.Attribute)
                  and isinstance(node.test.func.value, ast.Name) and node.test.func.value.id == 'source_path'
                  and node.test.func.attr == 'is_file')
    shared = Mock()
    namespace = {'source_path': tmp_path / 'missing.fits', 'file_sha256': shared, 'print': builtins.print}
    exec(compile(ast.Module(body=[branch], type_ignores=[]), str(source), 'exec'), namespace)
    assert namespace['source_hash'] is None
    shared.assert_not_called()


def test_target_example_rejects_unsupported_plot_format():
    with pytest.raises(ValueError, match="typefileplot must be png or pdf"):
        EXAMPLE["run_target"]("TOI-1233", typefileplot="svg")


def test_cli_rejects_unsupported_plot_format():
    with pytest.raises(SystemExit, match="2"):
        EXAMPLE["main"](["--typefileplot", "svg"])


def test_cli_forwards_selected_plot_format(monkeypatch):
    calls = []

    def fake_run_target(target_name, **kwargs):
        calls.append((target_name, kwargs))

    monkeypatch.setitem(EXAMPLE["main"].__globals__, "run_target", fake_run_target)
    EXAMPLE["main"](["--target", "TOI-1233", "--typefileplot", "pdf"])

    assert len(calls) == 1
    assert calls[0][0] == "TOI-1233"
    assert calls[0][1]["typefileplot"] == "pdf"