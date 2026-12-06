"""Offline tests of the lygos imaging layer on synthetic images; network tests need LYGOS_TEST_NETWORK=1."""

import json
import gzip
import os

import numpy as np
import pytest
from astropy.coordinates import Angle, SkyCoord
from astropy.io import fits
from astropy.table import Table
from PIL import Image

import lygos
from lygos.main import _build_tess_past_flags, _indices_sources_in_cutout
from lygos import roman
from lygos.imagestack import ImageStack, resample_image, tangent_plane_wcs

CENTER = SkyCoord(150.0, 2.0, unit="deg")


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('kind', ['array', 'masked', 'empty'])
def test_complete_frame_mask_preserves_original_selection(dtype, kind):
    from types import SimpleNamespace
    from lygos.imagestack import complete_frame_mask

    time = np.array([0., 1., np.nan, 3., 4.], dtype=dtype)
    flux = np.ones((5, 2, 2), dtype=dtype)
    flux[1, 0, 0] = np.inf
    quality = np.array([0, 0, 0, 1, 0])
    if kind == 'masked':
        flux = np.ma.array(flux, mask=False)
        flux.mask[4, 1, 1] = True
    elif kind == 'empty':
        time, flux, quality = time[:0], flux[:0], quality[:0]
    original = time.copy(), flux.copy(), quality.copy()
    stack = SimpleNamespace(time=time, flux=flux, quality=quality)
    expected = (quality == 0) & np.isfinite(time) & np.isfinite(flux).all(axis=(1, 2))
    actual = complete_frame_mask(stack)
    np.testing.assert_equal(actual, expected)
    assert type(actual) is type(expected) and actual.dtype == expected.dtype
    np.testing.assert_array_equal(np.ma.getmaskarray(actual), np.ma.getmaskarray(expected))
    for values, before in zip((time, flux, quality), original, strict=True):
        np.testing.assert_equal(values, before)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('scale', ['self', 'asnh'])
@pytest.mark.parametrize('name', ['residual', 'image'])
def test_image_limits_reuse_residual_percentiles_without_changing_other_limits(dtype, scale, name, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import lygos.main as main
    from tdpy.statistics import scalar_percentiles

    counts = np.array([[-3., np.nan, 0.], [1., 2., 4.]], dtype=dtype)
    original = counts.copy()
    if name.startswith('resi'):
        lower = np.nanpercentile(counts, 0)
        upper = np.nanpercentile(counts, 100)
        upper = max(abs(lower), abs(upper))
        lower = -upper
    else:
        lower = np.nanpercentile(counts[np.where(counts > 0.)], 0)
        upper = np.nanpercentile(counts, 100)
    if scale == 'asnh':
        lower, upper = np.arcsinh(lower), np.arcsinh(upper)
    state = SimpleNamespace(**{name: counts})
    assert main.scalar_percentiles is scalar_percentiles
    shared = Mock(wraps=scalar_percentiles)
    monkeypatch.setattr(main, 'scalar_percentiles', shared)
    main.setp_cntp(state, name, scale)
    np.testing.assert_equal(getattr(state, 'vmin' + name + scale), lower)
    np.testing.assert_equal(getattr(state, 'vmax' + name + scale), upper)
    assert type(getattr(state, 'vmin' + name + scale)) is type(lower)
    assert type(getattr(state, 'vmax' + name + scale)) is type(upper)
    np.testing.assert_equal(counts, original)
    if name.startswith('resi'):
        shared.assert_called_once_with(counts, (0, 100), ignore_nan=True)
    else:
        shared.assert_not_called()


def test_lygos_initialization_reuses_local_timestamp(monkeypatch):
    import ast
    from datetime import datetime
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import Mock
    import lygos.main as main
    import tdpy.paths as paths

    source = Path(main.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text())
    assignment, = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   and len(node.targets) == 1 and isinstance(node.targets[0], ast.Attribute)
                   and node.targets[0].attr == 'strgtimestmp']
    instant = datetime(2026, 11, 1, 1, 30, 0)
    clock = Mock(wraps=datetime)
    clock.now.return_value = instant
    monkeypatch.setattr(paths, 'datetime', clock)
    assert main.local_second_timestamp is paths.local_second_timestamp
    shared = Mock(wraps=paths.local_second_timestamp)
    state = SimpleNamespace()
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'),
         {'gdat': state, 'local_second_timestamp': shared})
    assert state.strgtimestmp == instant.strftime('%Y%m%d_%H%M%S')
    assert type(state.strgtimestmp) is str
    shared.assert_called_once_with()
    clock.now.assert_called_once_with()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_source_merging_reuses_shared_quadrature(dtype):
    import ast
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import Mock
    import lygos.main as main
    from tdpy.numerics import quadrature_pair

    source = Path(main.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text())
    loops = [node for node in ast.walk(tree) if isinstance(node, ast.While)
             and any(isinstance(item, ast.Assign) and len(item.targets) == 1
                     and isinstance(item.targets[0], ast.Name) and item.targets[0].id == 'dist'
                     and isinstance(item.value, ast.Call) and getattr(item.value.func, 'id', None) == 'quadrature_pair'
                     for item in node.body)]
    loop, = loops
    code = compile(ast.Module(body=[loop], type_ignores=[]), str(source), 'exec')
    original = {'xpos': np.array([0., .1, 3.], dtype=dtype),
                'ypos': np.array([0., .1, 2.], dtype=dtype),
                'cntsesti': np.array([2., 3., 7.], dtype=dtype)}

    def run(helper):
        catalog = {name: values.copy() for name, values in original.items()}
        state = SimpleNamespace(fitt=SimpleNamespace(catl=catalog, liststrgfeat=list(catalog)))
        namespace = {'gdat': state, 'np': np, 'quadrature_pair': helper, 'print': Mock()}
        exec(code, namespace)
        return catalog, namespace['print']

    expected, old_print = run(lambda first, second: np.sqrt(first**2 + second**2))
    shared = Mock(wraps=quadrature_pair)
    actual, new_print = run(shared)
    for name in original:
        np.testing.assert_array_equal(actual[name], expected[name])
        assert actual[name].dtype == expected[name].dtype
    assert len(actual['xpos']) == 2
    assert old_print.call_args_list == new_print.call_args_list
    assert shared.call_count == 2
    np.testing.assert_array_equal(original['xpos'], np.array([0., .1, 3.], dtype=dtype))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('container', ['array', 'masked', 'quantity'])
def test_centroid_calculation_reuses_weighted_mean(dtype, container):
    import ast
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import Mock
    from astropy import units as u
    import lygos.main as main
    from tdpy.statistics import weighted_mean

    source = Path(main.__file__)
    tree = ast.parse(source.read_text(), filename=str(source))
    assignment, = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                   and node.targets[0].id == 'temp' and isinstance(node.value, ast.Call)
                   and isinstance(node.value.func, ast.Name) and node.value.func.id == 'weighted_mean']
    positions = np.arange(6, dtype=dtype).reshape(2, 3)
    counts = np.arange(1, 73, dtype=dtype).reshape(3, 2, 3, 4)
    counts[:, :, :, 3] = 0
    if container == 'masked':
        mask = np.zeros(counts.shape, dtype=bool)
        mask[0, 0, 0, 0] = True
        counts = np.ma.array(counts, mask=mask)
    elif container == 'quantity':
        positions, counts = positions * u.pixel, counts * u.electron
    originals = positions.copy(), counts.copy()
    with np.errstate(divide='ignore', invalid='ignore'):
        expected = np.sum(positions[None, :, :, None] * counts, axis=(0, 1, 2)) / np.sum(counts, axis=(0, 1, 2))
        assert main.weighted_mean is weighted_mean
        shared = Mock(wraps=weighted_mean)
        namespace = {'posi': positions, 'gdat': SimpleNamespace(cntpdata=counts), 'weighted_mean': shared}
        exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
    actual = namespace['temp']
    np.testing.assert_equal(actual, expected)
    np.testing.assert_array_equal(np.ma.getmaskarray(actual), np.ma.getmaskarray(expected))
    assert type(actual) is type(expected) and actual.dtype == expected.dtype
    shared.assert_called_once()
    assert shared.call_args.kwargs == {'axis': (0, 1, 2)}
    np.testing.assert_equal(positions, originals[0])
    np.testing.assert_equal(counts, originals[1])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('masked', [False, True])
def test_proper_motion_coordinate_updates_reuse_finite_pair(dtype, masked):
    import ast
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import Mock
    import lygos.main as main
    from tdpy.statistics import finite_pair_mask
    from tdpy.verbosity import print

    source = Path(main.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    indices = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
               and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
               and node.targets[0].id == 'indx'
               and any(isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                       and call.func.id == 'finite_pair_mask' for call in ast.walk(node.value))]
    updates = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
               and len(node.targets) == 1 and ast.unparse(node.targets[0]) in {
                   "gdat.refr.catl[q][p][o]['rasc'][indx]", "gdat.refr.catl[q][p][o]['decl'][indx]"}]
    assert len(indices) == len(updates) == 2
    statements = sorted(indices + updates, key=lambda node: node.lineno)
    columns = {'pmra': np.array([10., np.nan, 30., 40.], dtype=dtype),
               'pmde': np.array([1., 2., np.inf, 4.], dtype=dtype),
               'rascorig': np.array([150., 151., np.inf, 153.], dtype=dtype),
               'declorig': np.array([2., np.nan, 4., 5.], dtype=dtype)}
    if masked:
        columns['pmra'] = np.ma.array(columns['pmra'], mask=[False, False, False, True])
    originals = {name: values.copy() for name, values in columns.items()}
    corrected = {'rasc': np.zeros(4, dtype=dtype), 'decl': np.zeros(4, dtype=dtype)}
    state = SimpleNamespace(epocpmot=2020., refr=SimpleNamespace(catlbase=[columns], catl=[[[corrected]]]))
    expected = {name: values.copy() for name, values in corrected.items()}
    for output, motion, coordinate in [('rasc', 'pmra', 'rascorig'), ('decl', 'pmde', 'declorig')]:
        selected = np.where(np.isfinite(columns[motion]) & np.isfinite(columns[coordinate]))[0]
        expected[output][selected] = columns[coordinate][selected] + columns[motion][selected] * (2020. - 2015.5) / (1000. * 3600.)
    assert main.finite_pair_mask is finite_pair_mask
    shared = Mock(wraps=finite_pair_mask)
    namespace = {'np': np, 'gdat': state, 'q': 0, 'p': 0, 'o': 0, 'finite_pair_mask': shared, **columns}
    exec(compile(ast.Module(body=statements, type_ignores=[]), str(source), 'exec'), namespace)

    np.testing.assert_equal(corrected['rasc'], expected['rasc'])
    np.testing.assert_equal(corrected['decl'], expected['decl'])
    assert shared.call_count == 2
    assert shared.call_args_list[0].args[0] is columns['pmra']
    assert shared.call_args_list[0].args[1] is columns['rascorig']
    assert shared.call_args_list[1].args[0] is columns['pmde']
    assert shared.call_args_list[1].args[1] is columns['declorig']
    for name in columns:
        np.testing.assert_equal(columns[name], originals[name])


def test_plot_time_offset_default_reuses_tess_epoch():
    import ast
    import inspect
    from pathlib import Path
    from unittest.mock import Mock
    import lygos.main as main
    from tdpy.astro import tess_bjd_reference
    from tdpy.verbosity import print

    source = Path(main.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'init')
    defaults = dict(zip([argument.arg for argument in function.args.args][-len(function.args.defaults):],
                        function.args.defaults))
    assert main.tess_bjd_reference is tess_bjd_reference
    shared = Mock(wraps=tess_bjd_reference)
    actual = eval(compile(ast.Expression(defaults['timeoffs']), str(source), 'eval'), {'tess_bjd_reference': shared})
    assert actual == inspect.signature(main.init).parameters['timeoffs'].default == 2457000.0
    assert type(actual) is float
    shared.assert_called_once_with()


@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.int64, np.uint64])
def test_tess_input_time_expressions_use_shared_integer_reference(dtype):
    import ast
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import Mock
    import lygos.main as main
    from tdpy.astro import tess_bjd_reference
    from tdpy.verbosity import print

    source_path = Path(main.__file__)
    print(f'Reading from {source_path}...')
    tree = ast.parse(source_path.read_text(encoding='utf-8'))
    expressions = [node for node in ast.walk(tree) if isinstance(node, ast.BinOp)
                   and isinstance(node.op, ast.Add) and isinstance(node.right, ast.Call)
                   and isinstance(node.right.func, ast.Name) and node.right.func.id == 'tess_bjd_reference']
    assert len(expressions) == 3
    times = np.array([0, 10, 12345], dtype=dtype)  # [day]
    original = times.copy()
    table = SimpleNamespace(data={'TIME': times})
    state = SimpleNamespace(listhdundata=[[[None, table]]])
    assert main.tess_bjd_reference is tess_bjd_reference
    shared = Mock(wraps=tess_bjd_reference)
    namespace = {'gdat': state, 'p': 0, 'o': 0, 'listhdun': [None, table],
                 'dataquat': {'TIME': times}, 'tess_bjd_reference': shared}
    expected = times + 2457000
    for expression in expressions:
        actual = eval(compile(ast.Expression(expression), str(source_path), 'eval'), namespace)
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(times, original)
    assert shared.call_count == 3


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reference_catalog_epoch_uses_julian_year(dtype):
    import ast
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import Mock
    import lygos.main as main
    from tdpy.astro import days_per_julian_year

    source_path = Path(main.__file__)
    print(f'Reading from {source_path}...')
    tree = ast.parse(source_path.read_text(encoding='utf-8'))
    assignments = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Attribute) and target.attr == 'epocpmot'
                           for target in node.targets)]
    assert len(assignments) == 1
    times = np.array([2457000., 2457010., 2457020.], dtype=dtype)  # [day]
    original = times.copy()
    state = SimpleNamespace(listtime=[[times]])
    assert main.days_per_julian_year is days_per_julian_year
    shared = Mock(wraps=days_per_julian_year)
    namespace = {'np': np, 'gdat': state, 'p': 0, 'o': 0, 'days_per_julian_year': shared}
    exec(compile(ast.Module(body=assignments, type_ignores=[]), str(source_path), 'exec'), namespace)
    expected = (np.mean(times) - 2433282.5) / 365.25 + 1950.
    assert state.epocpmot == expected
    assert type(state.epocpmot) is type(expected)
    np.testing.assert_array_equal(times, original)
    shared.assert_called_once_with()


def test_reference_catalog_julian_year_uses_tdpy():
    import subprocess
    import sys

    code = '''
import tdpy.astro
import tdpy.util
assert callable(tdpy.astro.days_per_julian_year)
assert callable(tdpy.astro.tess_bjd_reference)
import lygos.main as main
assert main.days_per_julian_year() == 365.25
assert type(main.days_per_julian_year()) is float
assert main.tess_bjd_reference() == 2457000
assert type(main.tess_bjd_reference()) is int
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("camera,ccd,row,column", [
    (1, 1, 257., 301.),
    (2, 4, np.float32(512.75), 1000.),
    (3, 2, np.uint64(2**63), np.int64(-(2**63))),
])
def test_tess_prf_file_uses_nearest_detector_coordinates(tmp_path, monkeypatch, capsys, camera, ccd, row, column):
    from unittest.mock import Mock
    import lygos.main as main

    rows = np.array([1, 513, 1025, 1536, 2048])
    columns = np.array([45, 557, 1069, 1580, 2092])
    row_index = np.argmin(abs(row - rows))
    column_index = np.argmin(abs(column - columns))
    prefix = "tess2018243163601" if camera == 2 and ccd == 4 or camera > 2 else "tess2018243163600"
    directory = tmp_path / "tesspsfn" / "tess_prf-master" / f"cam{camera}_ccd{ccd}"
    directory.mkdir(parents=True)
    path = directory / f"{prefix}-prf-{camera}-{ccd}-row{rows[row_index]:04d}-col{columns[column_index]:04d}.fits"
    expected = np.arange(9).reshape(3, 3)
    print(f"Writing to {path}...")
    fits.PrimaryHDU(expected).writeto(path)
    capsys.readouterr()
    monkeypatch.setenv("TDPY_VERBOSITY", "1")
    monkeypatch.setattr(main, "get_data_path", lambda: tmp_path)
    nearest = Mock(wraps=main.find_nearest_index)
    monkeypatch.setattr(main, "find_nearest_index", nearest)

    actual = main.read_psfntess(camera, ccd, row, column)

    np.testing.assert_array_equal(actual, expected)
    assert nearest.call_count == 2
    for call, grid, target in zip(nearest.call_args_list, (rows, columns), (row, column)):
        np.testing.assert_array_equal(call.args[0], grid)
        assert call.args[1] == target
    assert f"Reading from {path}..." in capsys.readouterr().out.splitlines()


def test_legacy_instrument_pixel_scales_keep_tesscam_and_tgeo_values():
    import ast
    from pathlib import Path
    from types import SimpleNamespace
    import lygos.main as main

    source_path = Path(main.__file__)
    print(f"Reading from {source_path}...")
    source = ast.parse(source_path.read_text(encoding="utf-8"))
    function = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "init")
    index = next(index for index, node in enumerate(function.body)
                 if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Attribute)
                 and node.targets[0].attr == "sizepixl")
    code = ast.Module(body=function.body[index:index + 2], type_ignores=[])
    instruments = ["TESS", "TESSCam", "TESS-FFI", "TGEO-IR", "LSST", "ULTRASAT", "TGEO-UV", "TGEO-VIS"]
    state = SimpleNamespace(numbinst=len(instruments), indxinst=np.arange(len(instruments)), liststrginst=instruments)
    exec(compile(code, str(source_path), "exec"), vars(main), {"gdat": state})
    np.testing.assert_array_equal(state.sizepixl, [21.0, 21.0, 21.0, 21.0, 0.2, 2.0, 0.2, 0.2])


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
    flags = _build_tess_past_flags([1], [], available_sectors=[])
    np.testing.assert_array_equal(flags, [False])


def test_tess_past_flags_preserve_sectors_and_pad_other_instruments():
    flags = _build_tess_past_flags([3, 5], [64, 65, 123], available_sectors=[64, 123])
    np.testing.assert_array_equal(flags, [True, False, True, False, False])


def test_tess_past_flags_reject_sector_list_larger_than_pointing_grid():
    with pytest.raises(ValueError, match="cannot exceed"):
        _build_tess_past_flags([1], [64, 65], available_sectors=[64, 65])


@pytest.mark.parametrize('bounds', [
    [], [1.0], [1.0, 2.0, 3.0], [[1.0, 2.0]], [2.0, 1.0], [1.0, 1.0],
    [np.nan, 2.0], [-np.inf, 2.0], [1.0, np.inf], [1.0 + 0j, 2.0],
    [True, 2.0], np.ma.array([1.0, 2.0], mask=[True, False]), ['1', '2'],
    np.array([1.0 + 0j, 2.0], dtype=object),
])
def test_quality_exception_rejects_invalid_bounds_before_side_effects(tmp_path, monkeypatch, bounds):
    import lygos.main as main

    monkeypatch.setenv('LYGOS_PATH', str(tmp_path))
    monkeypatch.setattr(main.np.random, 'seed', lambda *args: pytest.fail('RNG changed before validation'))
    with pytest.raises(ValueError, match='limttimeignoqual'):
        main.init(limttimeignoqual=bounds)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('issue', ['missing_product', 'duplicate_product', 'missing_download',
                                   'duplicate_download', 'failed_download', 'masked_status', 'bad_filename',
                                   'same_file'])
def test_spoc_product_matching_rejects_incomplete_or_ambiguous_pairs(issue):
    from lygos.main import _match_spoc_product_paths

    products = Table({
        'obs_id': ['sector', 'sector'],
        'description': ['Light curves', 'Target pixel files'],
        'productFilename': ['curve.fits', 'pixels.fits'],
    })
    manifest = Table({'Local Path': ['/tmp/curve.fits', '/tmp/pixels.fits'],
                      'Status': ['COMPLETE', 'COMPLETE']}, masked=True)
    if issue == 'missing_product':
        products = products[:1]
    elif issue == 'duplicate_product':
        products.add_row(products[1])
    elif issue == 'missing_download':
        manifest = manifest[:1]
    elif issue == 'duplicate_download':
        manifest.add_row(manifest[1])
    elif issue == 'failed_download':
        manifest['Status'][1] = 'ERROR'
    elif issue == 'masked_status':
        manifest['Status'].mask[1] = True
    elif issue == 'same_file':
        products['productFilename'][1] = 'curve.fits'
    else:
        products['productFilename'][1] = '../bad'
    with pytest.raises(ValueError, match='product|Download|filename'):
        _match_spoc_product_paths(products, manifest, 'sector')


def test_spoc_product_matching_uses_selected_observation_and_filenames():
    from lygos.main import _match_spoc_product_paths

    products = Table({
        'obs_id': ['other', 'selected', 'selected', 'other'],
        'description': ['Light curves', 'Target pixel files', 'Light curves', 'Target pixel files'],
        'productFilename': ['other-lc.fits', 'selected-tp.fits', 'selected-lc.fits', 'other-tp.fits'],
    })
    manifest = Table({
        'Local Path': ['/tmp/other-tp.fits', '/tmp/selected-tp.fits',
                       '/tmp/other-lc.fits', '/tmp/selected-lc.fits'],
        'Status': ['COMPLETE'] * 4,
    })
    assert _match_spoc_product_paths(products, manifest, 'selected') == (
        '/tmp/selected-lc.fits', '/tmp/selected-tp.fits'
    )


def test_tess_initialization_marks_loaded_late_sector_available(tmp_path, monkeypatch):
    import lygos.main as main

    catalog = Table({
        'ID': [101], 'ra': [150.0], 'dec': [2.0], 'Tmag': [12.0],
        'pmRA': [0.0], 'pmDEC': [0.0], 'RA_orig': [150.0], 'Dec_orig': [2.0],
    })
    monkeypatch.setenv('LYGOS_PATH', str(tmp_path))
    monkeypatch.setattr(main.Catalogs, 'query_criteria', lambda **kwargs: catalog)

    def create_cutout(state):
        header = fits.Header({'SECTOR': 123, 'CAMERA': 1, 'CCD': 1})
        filename = (f'tess-s0123_{state.rasctarg:.6f}_{state.decltarg:.6f}_'
                    f'{state.numbsidedefa}x{state.numbsidedefa}_astrocut.fits')
        fits.PrimaryHDU(header=header).writeto(os.path.join(state.pathdatatargtcut, filename))

    class FlagsCaptured(Exception):
        pass

    original = main._build_tess_past_flags
    observed = []

    def capture_flags(number_pointings, tess_sectors, available_sectors):
        flags = original(number_pointings, tess_sectors, available_sectors)
        if len(tess_sectors):
            observed.append((np.asarray(tess_sectors), np.asarray(available_sectors), flags))
            raise FlagsCaptured
        return flags

    monkeypatch.setattr(main, 'down_tcut', create_cutout)
    monkeypatch.setattr(main, '_build_tess_past_flags', capture_flags)
    time = 2462500.0 + np.arange(0.0, 0.02, 200.0 / 86400.0)
    with pytest.raises(FlagsCaptured):
        main.init(
            strgmast='Synthetic field', labltarg='Synthetic field', strgtarg='late_tess_sector',
            liststrginst=['TESS'], liststrgtypedata=['simutargpartsynt'], listtime=[[time]],
            numbside=[11], boolutiltpxf=False, boolfitt=False, boolplot=False,
            boolplotcntp=False, boolplotrflx=False, boolanim=False, seedrand=12,
        )
    assert len(observed) == 1
    np.testing.assert_array_equal(observed[0][0], [123])
    np.testing.assert_array_equal(observed[0][1], [123])
    np.testing.assert_array_equal(observed[0][2], [True])


@pytest.mark.parametrize('product', ['ffi', 'two_minute', 'fast'])
@pytest.mark.parametrize('requested_size', [None, 11, 7])
@pytest.mark.parametrize('reverse_manifest', [False, True])
@pytest.mark.parametrize('distance_case', ['valid', 'nan', 'positive_inf', 'negative_inf', 'negative',
                                          'masked', 'complex', 'boolean', 'quality_window', 'quality_tuple',
                                          'quality_array', 'quality_unmasked', 'mask_disabled', 'no_good', 'empty'])
def test_tess_initialization_reads_loaded_late_sector_pixels(tmp_path, monkeypatch, product, requested_size, reverse_manifest, distance_case, *, coordinate=False):
    import hashlib
    import inspect
    import lygos.main as main
    from astropy.wcs import WCS

    catalog = Table({
        'ID': [101], 'ra': [150.0], 'dec': [2.0], 'Tmag': [12.0],
        'pmRA': [0.0], 'pmDEC': [0.0], 'RA_orig': [150.0], 'Dec_orig': [2.0],
    })
    monkeypatch.setenv('LYGOS_PATH', str(tmp_path))
    monkeypatch.setattr(main.Catalogs, 'query_criteria', lambda **kwargs: catalog)
    actual_product = 'ffi' if requested_size == 7 else product
    cadence_seconds = {'ffi': 200.0, 'two_minute': 120.0, 'fast': 20.0}[actual_product]
    times = 2000.0 + np.arange(12) * cadence_seconds / 86400.0
    if distance_case in ('quality_window', 'mask_disabled'):
        times[[8, 9, 10]] = [np.nan, np.inf, -np.inf]
    size = 11 if requested_size is None else requested_size
    flux = np.broadcast_to(100.0 + np.arange(12, dtype=np.float32)[:, None, None],
                           (12, size, size)).copy()
    background = np.full_like(flux, 2.0)
    flux[4] = -2.0
    quality = np.zeros(12, dtype=np.int32)
    quality[[2, 3, 5, 7]] = 4
    if distance_case == 'no_good':
        quality[:] = 4
    elif distance_case == 'empty':
        times, flux, background, quality = times[:0], flux[:0], background[:0], quality[:0]
    original = {}

    def create_cutout(state):
        primary = fits.PrimaryHDU(header=fits.Header({'SECTOR': 123, 'CAMERA': 1, 'CCD': 1}))
        columns = [
            fits.Column(name='TIME', format='D', array=times),
            fits.Column(name='FLUX', format=f'{size * size}E', dim=f'({size},{size})', array=flux),
            fits.Column(name='FLUX_BKG', format=f'{size * size}E', dim=f'({size},{size})', array=background),
            fits.Column(name='QUALITY', format='J', array=quality),
        ]
        wcs = WCS(naxis=2)
        wcs.wcs.crpix = [(size + 1) / 2.0, (size + 1) / 2.0]
        wcs.wcs.cdelt = [-21.0 / 3600.0, 21.0 / 3600.0]
        wcs.wcs.crval = [150.0, 2.0]
        wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
        filename = (f'tess-s0123_{state.rasctarg:.6f}_{state.decltarg:.6f}_'
                    f'{state.numbsidedefa}x{state.numbsidedefa}_astrocut.fits')
        path = os.path.join(state.pathdatatargtcut, filename)
        print(f'Writing to {path}...')
        fits.HDUList([primary, fits.BinTableHDU.from_columns(columns),
                      fits.ImageHDU(data=np.zeros((size, size)), header=wcs.to_header())]).writeto(path)
        print(f'Reading from {path}...')
        with open(path, 'rb') as stream:
            original['sha256'] = hashlib.sha256(stream.read()).hexdigest()
        original['path'] = path

    monkeypatch.setattr(main, 'down_tcut', create_cutout)
    product_queries = []
    observation_queries = []
    downloads = []
    if product != 'ffi':
        value = {'valid': 1.0, 'no_good': 1.0, 'empty': 1.0, 'quality_window': 1.0, 'quality_tuple': 1.0, 'quality_array': 1.0,
             'quality_unmasked': 1.0, 'mask_disabled': 1.0, 'nan': np.nan, 'positive_inf': np.inf,
             'negative_inf': -np.inf, 'negative': -1.0, 'masked': 1.0,
             'complex': 1.0 + 0j, 'boolean': True}[distance_case]
        zero = False if distance_case == 'boolean' else 0.0
        observations = Table({'distance': np.ma.array([value, zero], mask=[distance_case == 'masked', False])})
        observation_id = 'tess-s0123-fast' if product == 'fast' else 'tess-s0123'
        def query_observations(target):
            observation_queries.append(target)
            return observations

        monkeypatch.setattr(main.tdpy, 'retr_listtablobsv', query_observations)
        def get_products(row):
            product_queries.append(float(row['distance']))
            return Table({
                'obs_id': [observation_id, observation_id],
                'description': ['Light curves', 'Target pixel files'],
                'productFilename': ['unused-lightcurve', os.path.basename(original['path'])],
            })

        monkeypatch.setattr(main.astroquery.mast.Observations, 'get_product_list', get_products)
        monkeypatch.setattr(main.astroquery.mast.Observations, 'filter_products', lambda rows, **kwargs: rows)
        def download_products(rows, **kwargs):
            downloads.append(rows)
            paths = ['unused-lightcurve', original['path']]
            if reverse_manifest:
                paths.reverse()
            return Table({'Local Path': paths, 'Status': ['COMPLETE', 'COMPLETE']})

        monkeypatch.setattr(main.astroquery.mast.Observations, 'download_products', download_products)

        def read_product(path, strgtypelcur=None):
            if strgtypelcur is not None:
                assert path == 'unused-lightcurve'
                reference_times = times[np.isfinite(times)]
                light_curve = np.column_stack((reference_times + 2457000, np.ones(len(reference_times)),
                                               np.full(len(reference_times), 0.01)))
                return light_curve, 123, 1, 1
            assert path == original['path']
            return fits.open(path), np.flatnonzero(np.isfinite(times)), 123, 1, 1

        monkeypatch.setattr(main.miletos, 'read_tesskplr_file', read_product)
    configuration = dict(
        strgmast='Synthetic field', labltarg='Synthetic field', strgtarg='late_tess_pixels',
        liststrginst=['TESS'], liststrgtypedata=['obsd'],
        numbside=[requested_size] if requested_size is not None else None,
        boolutiltpxf=product != 'ffi', boolfasttpxf=product == 'fast',
        boolfitt=False, boolplot=False, boolplotcntp=False, boolplotrflx=False,
        boolanim=False, seedrand=12,
    )
    if coordinate:
        del configuration['strgmast']
        configuration.update(rasctarg=150.0, decltarg=2.0)
    quality_cases = ('quality_window', 'quality_tuple', 'quality_array', 'quality_unmasked')
    if distance_case in (*quality_cases, 'mask_disabled'):
        window = [times[2] + 2457000, times[5] + 2457000]
        if distance_case == 'quality_tuple':
            window = tuple(window)
        elif distance_case == 'quality_array':
            window = np.array(window)
        elif distance_case == 'quality_unmasked':
            window = np.ma.array(window, mask=False)
        configuration['limttimeignoqual'] = window
        original_window = np.ma.asarray(window).copy()
    if distance_case == 'mask_disabled':
        configuration['boolmaskqual'] = False
    if distance_case in ('no_good', 'empty'):
        source, first_line = inspect.getsourcelines(main.init)
        allocation_line = first_line + next(index for index, line in enumerate(source)
                                            if 'gdat.numbtime[p] = np.empty(' in line)
        original_empty = np.empty
        poisoned = []

        def poison_numbtime(*args, **kwargs):
            result = original_empty(*args, **kwargs)
            caller = inspect.currentframe().f_back
            if caller.f_code is main.init.__code__ and caller.f_lineno == allocation_line:
                result.fill(123456)
                poisoned.append(True)
            return result

        monkeypatch.setattr(main.np, 'empty', poison_numbtime)
    if distance_case not in ('valid', 'no_good', 'empty', *quality_cases, 'mask_disabled') and product != 'ffi' and requested_size != 7:
        with pytest.raises(ValueError, match='distance'):
            main.init(**configuration)
        assert not product_queries and not downloads
        print(f"Reading from {original['path']}...")
        with open(original['path'], 'rb') as stream:
            assert hashlib.sha256(stream.read()).hexdigest() == original['sha256']
        return
    result = main.init(**configuration)
    good_quality = np.ones_like(quality, dtype=bool) if distance_case == 'mask_disabled' else quality == 0
    if distance_case in quality_cases:
        absolute_times = times + 2457000
        good_quality |= ((absolute_times > configuration['limttimeignoqual'][0])
                         & (absolute_times < configuration['limttimeignoqual'][1]))
    good = np.isfinite(times) & good_quality & np.any(flux + background > 0, axis=(1, 2))
    if product != 'ffi':
        assert product_queries == ([] if requested_size == 7 else [0.0])
        assert len(observation_queries) == (0 if requested_size == 7 else 1)
        assert len(downloads) == (0 if requested_size == 7 else 1)
    np.testing.assert_array_equal(result['listtsec'], [123])
    assert result['typecade'][0][0] == {'ffi': '200s', 'two_minute': '2min', 'fast': '20sc'}[actual_product]
    assert bool(result['booltpxf'][0][0]) == (actual_product != 'ffi')
    np.testing.assert_array_equal(result['listtime'][0][0], times[good] + 2457000)
    np.testing.assert_array_equal(result['listqualdata'][0][0], quality[good])
    np.testing.assert_array_equal(result['cntpdata'], (flux[good] + background[good]).transpose(1, 2, 0))
    assert result['numbtime'][0][0] == np.count_nonzero(good)
    if distance_case in ('no_good', 'empty'):
        assert poisoned == [True]
    if distance_case in (*quality_cases, 'mask_disabled'):
        np.testing.assert_array_equal(np.ma.getdata(window), np.ma.getdata(original_window))
        np.testing.assert_array_equal(np.ma.getmaskarray(window), np.ma.getmaskarray(original_window))
    print(f"Reading from {original['path']}...")
    with open(original['path'], 'rb') as stream:
        assert hashlib.sha256(stream.read()).hexdigest() == original['sha256']


def test_coordinate_target_reads_synthetic_tess_pixels(tmp_path, monkeypatch):
    test_tess_initialization_reads_loaded_late_sector_pixels(
        tmp_path, monkeypatch, 'ffi', 7, False, 'valid', coordinate=True)


@pytest.mark.parametrize('empty_sector', [123, 124])
@pytest.mark.parametrize('empty_kind', ['all_bad', 'zero_cadences'])
def test_tess_initialization_keeps_empty_and_populated_sectors_aligned(tmp_path, monkeypatch, empty_sector, empty_kind):
    import lygos.main as main
    from astropy.wcs import WCS

    catalog = Table({
        'ID': [101], 'ra': [150.0], 'dec': [2.0], 'Tmag': [12.0],
        'pmRA': [0.0], 'pmDEC': [0.0], 'RA_orig': [150.0], 'Dec_orig': [2.0],
    })
    monkeypatch.setenv('LYGOS_PATH', str(tmp_path))
    monkeypatch.setattr(main.Catalogs, 'query_criteria', lambda **kwargs: catalog)
    times_by_sector = {}
    quality_by_sector = {}

    def create_cutouts(state):
        for sector in (123, 124):
            times = 2000.0 + (sector - 123) * 27.0 + np.arange(6) * 200.0 / 86400.0
            quality = np.array([0, 4, 0, 0, 4, 0], dtype=np.int32)
            if sector == empty_sector and empty_kind == 'all_bad':
                quality[:] = 4
            elif sector == empty_sector:
                times, quality = times[:0], quality[:0]
            flux = np.full((len(times), 7, 7), 100.0, dtype=np.float32)
            columns = [
                fits.Column(name='TIME', format='D', array=times),
                fits.Column(name='FLUX', format='49E', dim='(7,7)', array=flux),
                fits.Column(name='FLUX_BKG', format='49E', dim='(7,7)', array=np.zeros_like(flux)),
                fits.Column(name='QUALITY', format='J', array=quality),
            ]
            wcs = WCS(naxis=2)
            wcs.wcs.crpix = [4.0, 4.0]
            wcs.wcs.cdelt = [-21.0 / 3600.0, 21.0 / 3600.0]
            wcs.wcs.crval = [150.0, 2.0]
            wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
            filename = (f'tess-s{sector:04d}_{state.rasctarg:.6f}_{state.decltarg:.6f}_'
                        f'{state.numbsidedefa}x{state.numbsidedefa}_astrocut.fits')
            path = os.path.join(state.pathdatatargtcut, filename)
            print(f'Writing to {path}...')
            fits.HDUList([
                fits.PrimaryHDU(header=fits.Header({'SECTOR': sector, 'CAMERA': 1, 'CCD': 1})),
                fits.BinTableHDU.from_columns(columns),
                fits.ImageHDU(data=np.zeros((7, 7)), header=wcs.to_header()),
            ]).writeto(path)
            times_by_sector[sector] = times
            quality_by_sector[sector] = quality

    monkeypatch.setattr(main, 'down_tcut', create_cutouts)
    result = main.init(
        strgmast='Synthetic field', labltarg='Synthetic field', strgtarg='two_tess_sectors',
        liststrginst=['TESS'], liststrgtypedata=['obsd'], numbside=[7], boolutiltpxf=False,
        boolfitt=False, boolplot=False, boolplotcntp=False, boolplotrflx=False,
        boolanim=False, seedrand=12,
    )
    assert set(result['listipnt'][0]) == {123, 124}
    for index, sector in enumerate(result['listipnt'][0]):
        good = quality_by_sector[sector] == 0
        np.testing.assert_array_equal(result['listtime'][0][index], times_by_sector[sector][good] + 2457000)
        np.testing.assert_array_equal(result['listqualdata'][0][index], quality_by_sector[sector][good])
        assert result['numbtime'][0][index] == np.count_nonzero(good)
    last_sector = result['listipnt'][0][-1]
    last_count = np.count_nonzero(quality_by_sector[last_sector] == 0)
    np.testing.assert_array_equal(result['cntpdata'], np.full((7, 7, last_count), 100.0))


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
    from unittest.mock import Mock
    from tdpy.paths import target_filename_slug

    path = Path(__file__).resolve().parents[1] / "examples" / "ultrasat_synthetic" / "ultrasat_synthetic.py"
    specification = importlib.util.spec_from_file_location("ultrasat_example_metadata", path)
    example = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(example)
    assert example._target_slug is target_filename_slug
    slug = Mock(wraps=target_filename_slug)
    monkeypatch.setattr(example, '_target_slug', slug)
    shared = Mock(wraps=example.seconds_per_day)
    monkeypatch.setattr(example, 'seconds_per_day', shared)

    def simulate(**configuration):
        assert configuration['strgtarg'] == 'ultrasat_synthetic_target'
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
        shared.assert_called_once_with()
        slug.assert_called_once_with('Synthetic target')
        return
    result = example.simulate_target("Synthetic target", duration_hours=0.1, number_side=5)
    shared.assert_called_once_with()
    slug.assert_called_once_with('Synthetic target')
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


@pytest.mark.parametrize('target_name', ['Mars', 'Synthetic target'])
def test_named_catalog_target_requires_real_coordinates(tmp_path, monkeypatch, target_name):
    import lygos.main as main

    monkeypatch.setenv('LYGOS_PATH', str(tmp_path))
    monkeypatch.setattr(main.Catalogs, 'query_criteria',
                        lambda **kwargs: pytest.fail('A fabricated position reached the TIC query'))
    time = 2462500.0 + np.arange(0.0, 0.02, 200.0 / 86400.0)
    with pytest.raises(ValueError, match='coordinates'):
        lygos.init(nametarg=target_name, strgtarg='named_target_test',
                   liststrginst=['ULTRASAT'], liststrgtypedata=['simutargpartsynt'],
                   listtime=[[time]], numbside=[15], maxmtmagcatl=16.0,
                   boolfitt=False, boolplot=False, boolplotcntp=False,
                   boolplotrflx=False, boolanim=False, seedrand=12)


def test_named_catalog_target_uses_supplied_coordinates(tmp_path, monkeypatch):
    import lygos.main as main

    class QueryReached(Exception):
        pass

    queries = []

    def query_criteria(**kwargs):
        queries.append(kwargs)
        raise QueryReached

    monkeypatch.setenv('LYGOS_PATH', str(tmp_path))
    monkeypatch.setattr(main.Catalogs, 'query_criteria', query_criteria)
    time = 2462500.0 + np.arange(0.0, 0.02, 200.0 / 86400.0)
    with pytest.raises(QueryReached):
        lygos.init(nametarg='Mars', rasctarg=150.0, decltarg=2.0,
                   strgtarg='named_target_with_coordinates',
                   liststrginst=['ULTRASAT'], liststrgtypedata=['simutargpartsynt'],
                   listtime=[[time]], numbside=[15], maxmtmagcatl=16.0,
                   boolfitt=False, boolplot=False, boolplotcntp=False,
                   boolplotrflx=False, boolanim=False, seedrand=12)
    assert len(queries) == 1
    assert queries[0]['coordinates'] == '150 2'


def test_coordinate_target_preserves_unknown_and_neighbor_tic_ids(tmp_path, monkeypatch):
    import lygos.main as main

    class CatalogCaptured(Exception):
        pass

    large_id = 2**53 + 1
    catalog = Table({
        'ID': [large_id], 'ra': [150.01], 'dec': [2.01], 'Tmag': [12.0],
        'pmRA': [0.0], 'pmDEC': [0.0], 'RA_orig': [150.01], 'Dec_orig': [2.01],
    })
    monkeypatch.setenv('LYGOS_PATH', str(tmp_path))
    monkeypatch.setattr(main.Catalogs, 'query_criteria', lambda **kwargs: catalog)
    captured = []

    def capture_catalog(state):
        captured.append(state.refr.catlbase[0]['TICID'].copy())
        raise CatalogCaptured

    monkeypatch.setattr(main, 'down_tcut', capture_catalog)
    time = 2462500.0 + np.arange(0.0, 0.02, 200.0 / 86400.0)
    with pytest.raises(CatalogCaptured):
        main.init(rasctarg=150.0, decltarg=2.0, labltarg='Coordinate target',
                  strgtarg='coordinate_target', liststrginst=['TESS'],
                  liststrgtypedata=['simutargpartsynt'], listtime=[[time]],
                  numbside=[11], boolutiltpxf=False, boolfitt=False, boolplot=False,
                  boolplotcntp=False, boolplotrflx=False, boolanim=False, seedrand=12)
    assert captured[0].tolist() == [None, large_id]
    assert catalog['ID'][0] == large_id


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('masked', [False, True])
def test_blending_weights_preserve_original_gaussian_and_selection(dtype, masked):
    import ast
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import Mock
    import lygos.main as main
    from tdpy.numerics import gaussian_from_squared_distance
    from tdpy.verbosity import print

    source = Path(main.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == 'fracblen' for target in node.targets))
    counts = np.array([1000., 10., 200., 10000.], dtype=dtype)
    distances = np.array([0., 1.e-10, 1.e-8, 1.e-6], dtype=dtype)
    if masked:
        counts = np.ma.array(counts, mask=[False, True, False, False])
        distances = np.ma.array(distances, mask=[False, False, True, False])
    original_counts, original_distances = counts.copy(), distances.copy()
    assert main.gaussian_from_squared_distance is gaussian_from_squared_distance
    shared = Mock(wraps=gaussian_from_squared_distance)
    state = SimpleNamespace(refr=SimpleNamespace(catlbase=[{'cntsesti': counts}]))
    namespace = {'gdat': state, 'q': 0, 'distsqrd': distances, 'gaussian_from_squared_distance': shared}
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
    expected = counts / counts[0] * np.exp(-0.5 * distances / (1. / 3600.)**2)
    actual = namespace['fracblen']
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(np.where(actual > 1e-4)[0], np.where(expected > 1e-4)[0])
    assert type(actual) is type(expected)
    assert actual.dtype == expected.dtype
    if masked:
        np.testing.assert_array_equal(actual.mask, expected.mask)
        np.testing.assert_array_equal(counts.mask, original_counts.mask)
        np.testing.assert_array_equal(distances.mask, original_distances.mask)
    np.testing.assert_array_equal(counts, original_counts)
    np.testing.assert_array_equal(distances, original_distances)
    shared.assert_called_once()
    np.testing.assert_array_equal(shared.call_args.args[0], distances)
    assert shared.call_args.args[1] == 1. / 3600.


@pytest.mark.parametrize('exposure_seconds', [None, 300.0, 0.0, -1.0, np.nan, np.inf, -np.inf])
@pytest.mark.parametrize('requested_radius', [None, 0.25, 4.75, 7.0])
def test_ultrasat_simulation_uses_catalog_without_tess_instrument_state(tmp_path, monkeypatch, exposure_seconds, requested_radius):
    from unittest.mock import Mock
    import lygos.main as main
    from tdpy.numerics import gaussian_from_squared_distance

    assert main.gaussian_from_squared_distance is gaussian_from_squared_distance
    shared_gaussian = Mock(wraps=gaussian_from_squared_distance)
    monkeypatch.setattr(main, 'gaussian_from_squared_distance', shared_gaussian)
    catalog = Table({
        "ID": np.array([101, 102]),
        "ra": np.array([150.0, 150.0002]),
        "dec": np.array([2.0, 2.0001]),
        "Tmag": np.array([12.0, 14.0]),
        "pmRA": np.zeros(2),
        "pmDEC": np.zeros(2),
        "RA_orig": np.array([150.0, 150.0002]),
        "Dec_orig": np.array([2.0, 2.0001]),
        "dstArcSec": np.array([0.0, 0.8]),
    })
    monkeypatch.setenv("LYGOS_PATH", str(tmp_path))
    queries = []

    def query_criteria(**kwargs):
        queries.append(kwargs)
        return catalog[::-1]

    monkeypatch.setattr(main.Catalogs, "query_criteria", query_criteria)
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
        maxmradiquer=requested_radius,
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

    assert shared_gaussian.call_count > 0
    assert all(call.args[1] == 1. / 3600. for call in shared_gaussian.call_args_list)
    assert len(queries) == 1
    expected_radius = 2.0 * np.sqrt(2.0) * (15 + 4) / 2.0 if requested_radius is None else requested_radius
    assert Angle(queries[0]["radius"], unit="deg").arcsecond == pytest.approx(expected_radius)
    assert result["ticitarg"] == 101
    assert result["refr"].catlbase[0]["TICID"].tolist() == [101, 102]
    count_rate_cube = np.asarray(result["cntpdata"])
    assert count_rate_cube.shape == (15, 15, time.size)
    assert np.nanmin(count_rate_cube) == pytest.approx(10.0)
    assert np.nanmax(count_rate_cube) > 10.0
    expected_exposure_seconds = 160.0 if exposure_seconds is None else exposure_seconds
    assert result["timeexpo"][0][0] == pytest.approx(expected_exposure_seconds / 86400.0)


@pytest.mark.parametrize("row_order", ["first", "last", "missing", "duplicate"])
@pytest.mark.parametrize("string_ids", [False, True])
@pytest.mark.parametrize("target_type", ["TICID", "TOIID"])
def test_catalog_initialization_keeps_explicit_tic_target_when_rows_are_reordered(tmp_path, monkeypatch, row_order, string_ids, target_type):
    import lygos.main as main

    catalog = Table({
        "ID": ["101", "102"] if string_ids else [101, 102], "ra": [150.0, 150.0002], "dec": [2.0, 2.0001],
        "Tmag": [12.0, 14.0], "pmRA": [0.0, 0.0], "pmDEC": [0.0, 0.0],
        "RA_orig": [150.0, 150.0002], "Dec_orig": [2.0, 2.0001],
    })
    monkeypatch.setenv("LYGOS_PATH", str(tmp_path))
    monkeypatch.setattr(main.population_catalogs, "retr_dicttoii", lambda: {
        "TICID": np.array([101]), "TOIID": np.array(["7.01"]),
    })
    indices = {"first": [0, 1], "last": [1, 0], "missing": [1], "duplicate": [0, 0, 1]}
    monkeypatch.setattr(main.Catalogs, "query_criteria", lambda **kwargs:
                        catalog[:1] if "ID" in kwargs else catalog[indices[row_order]])
    time = 2462500.0 + np.arange(0.0, 0.02, 200.0 / 86400.0)
    configuration = dict(
        labltarg="Synthetic field", strgtarg="reordered_tic",
        liststrginst=["ULTRASAT"], liststrgtypedata=["simutargpartsynt"],
        listtime=[[time]], numbside=[15], maxmtmagcatl=16.0,
        boolfitt=False, boolplot=False, boolplotcntp=False, boolplotrflx=False,
        boolanim=False, seedrand=12,
    )
    configuration["ticitarg" if target_type == "TICID" else "toiitarg"] = 101 if target_type == "TICID" else 7
    if row_order in ("missing", "duplicate"):
        with pytest.raises(ValueError, match="Requested TIC must appear exactly once"):
            lygos.init(**configuration)
        return
    result = lygos.init(**configuration)

    assert result["ticitarg"] == 101
    assert [int(value) for value in result["refr"].catlbase[0]["TICID"]] == [101, 102]


@pytest.mark.parametrize("separations", [
    None, [np.nan, 0.8], [np.inf, 0.8], [-0.1, 0.8],
    [0.2, 0.2], np.ma.array([0.0, 0.8], mask=[False, True]), "single",
])
def test_name_matching_handles_catalog_separations(tmp_path, monkeypatch, separations):
    import lygos.main as main

    catalog = Table({
        "ID": [101, 102], "ra": [150.0, 150.0002], "dec": [2.0, 2.0001],
        "Tmag": [12.0, 14.0], "pmRA": [0.0, 0.0], "pmDEC": [0.0, 0.0],
        "RA_orig": [150.0, 150.0002], "Dec_orig": [2.0, 2.0001],
    })
    if isinstance(separations, str):
        catalog = catalog[:1]
    elif separations is not None:
        catalog["dstArcSec"] = separations
    monkeypatch.setenv("LYGOS_PATH", str(tmp_path))
    monkeypatch.setattr(main.Catalogs, "query_criteria", lambda **kwargs: catalog)
    time = 2462500.0 + np.arange(0.0, 0.02, 200.0 / 86400.0)
    configuration = dict(
        strgmast="Synthetic field", labltarg="Synthetic field", strgtarg="ambiguous_tic",
        liststrginst=["ULTRASAT"], liststrgtypedata=["simutargpartsynt"],
        listtime=[[time]], numbside=[15], maxmtmagcatl=16.0,
        boolfitt=False, boolplot=False, boolplotcntp=False, boolplotrflx=False,
        boolanim=False, seedrand=12,
    )
    if isinstance(separations, str):
        assert lygos.init(**configuration)["ticitarg"] == 101
    else:
        with pytest.raises(ValueError, match="separations|equally close"):
            lygos.init(**configuration)


def test_default_catalog_radius_covers_synthetic_image_corner(tmp_path, monkeypatch):
    import lygos.main as main
    from astropy import units as u

    center = SkyCoord(150.0, 2.0, unit="deg")
    positions = SkyCoord([center, center.directional_offset_by(45 * u.deg, 18.0 * u.arcsec),
                          center.directional_offset_by(45 * u.deg, 30 * u.arcsec)])
    separations = positions.separation(center).arcsecond
    catalog = Table({
        "ID": [101, 102, 103], "ra": positions.ra.deg, "dec": positions.dec.deg,
        "Tmag": [12.0, 14.0, 14.0], "pmRA": [0.0, 0.0, 0.0], "pmDEC": [0.0, 0.0, 0.0],
        "RA_orig": positions.ra.deg, "Dec_orig": positions.dec.deg, "dstArcSec": separations,
    })
    queries = []

    def query_criteria(**kwargs):
        queries.append(kwargs)
        return catalog[separations <= Angle(kwargs["radius"]).arcsecond][::-1]

    monkeypatch.setenv("LYGOS_PATH", str(tmp_path))
    monkeypatch.setattr(main.Catalogs, "query_criteria", query_criteria)
    time = 2462500.0 + np.arange(0.0, 0.02, 200.0 / 86400.0)
    result = lygos.init(
        strgmast="Synthetic field", labltarg="Synthetic field", strgtarg="corner_tic",
        liststrginst=["ULTRASAT"], liststrgtypedata=["simutargpartsynt"],
        listtime=[[time]], numbside=[15], maxmtmagcatl=16.0,
        boolfitt=False, boolplot=False, boolplotcntp=False, boolplotrflx=False,
        boolanim=False, seedrand=12,
    )

    assert len(queries) == 1
    assert result["refr"].catlbase[0]["TICID"].tolist() == [101, 102]
    corner = result["listobjtwcss"][0][0].all_world2pix([[positions.ra.deg[1], positions.dec.deg[1]]], 0)[0]
    assert np.all((-0.5 < corner) & (corner < 14.5))


def test_background_difference_and_variability_isolate_the_variable_star():
    stack = synthetic_stack()
    background_free = stack.subtract_background()
    assert abs(np.median(background_free.flux)) < 2.0
    variability = stack.variability_map()
    # the variable star at column 4, row 15 is far more variable than the constant star at the center
    assert variability[15, 4] > 5.0 * variability[10, 10]
    difference = stack.difference()
    assert abs(np.median(difference.flux[:, 10, 10])) < 5.0


@pytest.mark.parametrize('with_errors', [False, True])
def test_variability_map_uses_shared_nan_median_for_both_error_modes(monkeypatch, with_errors):
    from unittest.mock import Mock
    import lygos.imagestack as imagestack
    from lygos.variability import _robust_scatter_map
    from tdpy.numerics import normalize_by_median

    flux = np.array([[[1., 2.], [3., 4.]], [[2., np.nan], [5., 8.]],
                     [[9., 7.], [6., 5.]], [[3., 4.], [7., 12.]]])
    error = np.full_like(flux, 2.) if with_errors else None
    quality = np.array([0, 0, 1, 0])
    stack = imagestack.ImageStack(flux=flux, time=np.arange(4.), error=error, quality=quality)
    original_flux = stack.flux.copy()
    original_error = None if stack.error is None else stack.error.copy()
    good = stack.good()
    deviation = _robust_scatter_map(good.flux)
    expected = (deviation / np.nanmedian(good.error, axis=0) if with_errors
                else deviation / np.nanmedian(deviation))
    assert imagestack.normalize_by_median is normalize_by_median
    shared = Mock(wraps=normalize_by_median)
    monkeypatch.setattr(imagestack, 'normalize_by_median', shared)
    actual = stack.variability_map()
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(stack.flux, original_flux)
    shared.assert_called_once()
    if with_errors:
        np.testing.assert_array_equal(stack.error, original_error)
        np.testing.assert_array_equal(shared.call_args.args[1], good.error)
        assert shared.call_args.kwargs == {'ignore_nan': True, 'axis': 0}
    else:
        assert shared.call_args.kwargs == {'ignore_nan': True}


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


@pytest.mark.parametrize('center', [None, (np.float32(1.2), np.float32(3.4)), (1.2, 3.4, 8.)])
@pytest.mark.parametrize('radius', [0., 1., -2., 2.5])
def test_circular_aperture_uses_shared_squared_mask(center, radius, monkeypatch):
    from unittest.mock import Mock
    import lygos.imagestack as imagestack
    from tdpy.grids import circular_aperture_mask

    assert imagestack.circular_aperture_mask is circular_aperture_mask
    shared = Mock(wraps=circular_aperture_mask)
    monkeypatch.setattr(imagestack, 'circular_aperture_mask', shared)
    flux = np.arange(70.).reshape(2, 5, 7)
    stack = ImageStack(flux=flux, time=[0., 1.])
    original = stack.flux.copy()
    actual = stack.circular_aperture(radius, center=center)
    expected_center = (3., 2.) if center is None else (center[0], center[1])
    row, column = np.indices((5, 7))
    expected = ((column - expected_center[0]) ** 2 + (row - expected_center[1]) ** 2
                <= radius ** 2)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(stack.flux, original)
    shared.assert_called_once_with((5, 7), expected_center, radius, sparse=False)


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


def test_aperture_and_time_binning_reuse_nan_quadrature(monkeypatch):
    from unittest.mock import Mock
    import lygos.imagestack as imaging
    from tdpy.numerics import nan_quadrature_sum

    flux = np.arange(16., dtype=float).reshape(4, 2, 2) + 1.
    time = np.array([0., .25, .5, .75])  # [day]
    error = np.array([[[1., np.nan], [3., np.nan]], [[np.nan, np.nan], [4., np.nan]],
                      [[100., 100.], [100., 100.]], [[np.nan, np.nan], [np.nan, np.nan]]])
    original_error = error.copy()
    stack = ImageStack(flux, time, error=error, quality=[0, 0, 1, 0])
    aperture = np.array([[True, True], [True, False]])
    assert imaging.nan_quadrature_sum is nan_quadrature_sum
    shared = Mock(wraps=nan_quadrature_sum)
    monkeypatch.setattr(imaging, 'nan_quadrature_sum', shared)
    aperture_result = stack.aperture_photometry(aperture)
    np.testing.assert_array_equal(aperture_result['flux_error'], np.sqrt(np.nansum(error[:, aperture]**2, axis=1)))
    binned = stack.bin_time(.5)
    good = stack.good()
    index = np.digitize(good.time, np.arange(good.time.min(), good.time.max() + .5, .5)) - 1
    expected_error = np.stack([np.sqrt(np.nansum(good.error[index == group]**2, axis=0)) / np.sum(index == group)
                               for group in np.unique(index)])
    np.testing.assert_array_equal(binned.error, expected_error)
    np.testing.assert_array_equal(stack.error, original_error)
    assert shared.call_count == 1 + np.unique(index).size
    assert shared.call_args_list[0].kwargs == {'axis': 1}
    assert all(call.kwargs == {'axis': 0} for call in shared.call_args_list[1:])


def test_nan_quadrature_uses_tdpy_without_lightkurve():
    import subprocess
    import sys

    code = '''
import builtins
import numpy as np
import tdpy.numerics
import tdpy.util
assert callable(tdpy.numerics.nan_quadrature_sum)
original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name == 'lightkurve' or name.startswith('lightkurve.'):
        raise AssertionError('Production attempted to import Lightkurve')
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
from lygos.imagestack import ImageStack
errors = np.array([[[1., np.nan]], [[3., 4.]]])
stack = ImageStack(np.ones_like(errors), [0., .25], error=errors)
actual = stack.aperture_photometry(np.ones((1, 2), dtype=bool))['flux_error']
np.testing.assert_array_equal(actual, np.sqrt(np.nansum(errors**2, axis=(1, 2))))
expected = np.sqrt(np.nansum(errors**2, axis=0)) / 2
np.testing.assert_array_equal(stack.bin_time(.5).error[0], expected)
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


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


def test_tess_ffi_uses_shared_exposure_midpoint(tmp_path, monkeypatch):
    from unittest.mock import Mock
    import lygos.tess as tess
    from tdpy.numerics import arithmetic_midpoint
    from tdpy.verbosity import print

    filename = tmp_path / 'synthetic_ffi.fits'
    header = tangent_plane_wcs(CENTER, 2, 21.).to_header()
    header['TSTART'], header['TSTOP'], header['DQUALITY'] = 100.25, 100.75, 4
    image = fits.ImageHDU(np.array([[1., 2.], [3., 4.]]), header=header)
    errors = fits.ImageHDU(np.array([[.1, .2], [.3, .4]]))
    print(f'Writing to {filename}...')
    fits.HDUList([fits.PrimaryHDU(), image, errors]).writeto(filename)
    original = filename.read_bytes()
    monkeypatch.setattr(tess, 'list_tess_ffis', lambda *args: (str(filename),))
    monkeypatch.setattr(tess, '_open_ffi', lambda path: fits.open(path, memmap=False))
    assert tess.arithmetic_midpoint is arithmetic_midpoint
    shared = Mock(wraps=arithmetic_midpoint)
    monkeypatch.setattr(tess, 'arithmetic_midpoint', shared)
    stack = tess.get_tess_ffi(1, 1, 1, science_only=False)
    np.testing.assert_array_equal(stack.time, [0.5 * (100.25 + 100.75)])
    np.testing.assert_array_equal(stack.flux[0], image.data)
    np.testing.assert_array_equal(stack.error[0], errors.data)
    np.testing.assert_array_equal(stack.quality, [4])
    assert filename.read_bytes() == original
    shared.assert_called_once_with(100.25, 100.75)


def test_tess_ffi_midpoint_uses_tdpy_without_lightkurve():
    import subprocess
    import sys

    code = '''
import builtins
import tdpy.numerics
import tdpy.util
assert callable(tdpy.numerics.arithmetic_midpoint)
original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name == 'lightkurve' or name.startswith('lightkurve.'):
        raise AssertionError('Production attempted to import Lightkurve')
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
from lygos.tess import _ffi_time
assert _ffi_time({'TSTART': 100.25, 'TSTOP': 100.75}) == 100.5
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_tess_cutout_returns_one_stack_per_downloaded_sector(tmp_path, monkeypatch):
    import lygos.tess as tess
    from astroquery.mast import Tesscut

    first = synthetic_stack(number=4)
    second = synthetic_stack(number=5)
    paths = [tmp_path / 'sector1.fits', tmp_path / 'sector2.fits']
    monkeypatch.setattr(Tesscut, 'download_cutouts',
                        lambda **kwargs: Table({'Local Path': [str(paths[1]), str(paths[0])]}))
    monkeypatch.setattr(tess, 'read_tess_cutout', lambda path: first if path == paths[0] else second)
    result = tess.get_tess_cutout(CENTER, cache_dir=tmp_path)
    assert len(result) == 2
    assert result[0] is first and result[1] is second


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


@pytest.mark.parametrize('quality', [
    np.array([0, 1, 0, 0]),
    [0, 1, 0, 0],
    np.ma.array([0, 1, 0, 0], mask=[False, False, True, False]),
])
def test_good_light_curve_frames_preserves_quality_and_finite_flux_selection(quality):
    from lygos.visualization import _good_light_curve_frames

    flux = np.array([1., 2., np.nan, np.inf])
    expected = (quality == 0) & np.isfinite(flux)
    actual = _good_light_curve_frames(quality, flux)
    assert type(actual) is type(expected)
    np.testing.assert_equal(actual, expected)
    if np.ma.isMaskedArray(expected):
        np.testing.assert_array_equal(np.ma.getmaskarray(actual), np.ma.getmaskarray(expected))


@pytest.mark.parametrize('typeplotback', [None, 'white', 'dark'])
def test_visualizations_write_images_and_animations(tmp_path, typeplotback, monkeypatch):
    from unittest.mock import Mock
    import lygos.visualization as visualization

    shared = Mock(wraps=visualization._good_light_curve_frames)
    monkeypatch.setattr(visualization, '_good_light_curve_frames', shared)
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
    assert shared.call_count == 1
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
    assert shared.call_count == 2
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


@pytest.mark.parametrize('kind', ['image', 'mosaic', 'light_curve', 'animation'])
def test_visualizations_dark_theme_preserves_white_file(tmp_path, kind):
    from pathlib import Path

    stack = synthetic_stack(number=4)
    light_curve = stack.aperture_photometry(stack.circular_aperture(3.0))
    output = tmp_path / kind

    def render(theme):
        if kind == 'image':
            return Path(lygos.plot_image(stack, output, sky=False, typevisuback=theme))
        if kind == 'mosaic':
            return Path(lygos.plot_mosaic(stack, output, typevisuback=theme))
        if kind == 'light_curve':
            return Path(lygos.plot_light_curve(light_curve, output, typevisuback=theme))
        return Path(lygos.animate_stack(stack, output, typevisuback=theme))

    white = render('white')
    original = white.read_bytes()
    dark = render('dark')
    assert white != dark and white.read_bytes() == original
    assert 'darktheme' not in white.stem.split('_')
    assert 'darktheme' in dark.stem.split('_')
    with Image.open(dark) as image:
        assert image.convert('RGB').getpixel((0, 0)) == (0, 0, 0)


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
