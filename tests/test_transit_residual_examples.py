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


@pytest.mark.parametrize("target_name", ["TOI-1233", "WASP-121 b"])
@pytest.mark.parametrize("typefileplot", ["png", "pdf"])
@pytest.mark.parametrize("typeplotback", ["white", "dark"])
def test_target_example_animates_median_subtracted_images_and_phase_curve(
    tmp_path, monkeypatch, capsys, target_name, typefileplot, typeplotback,
):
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
    assert result["manifest"]["input_sha256"]
    assert result["manifest"]["ephemeris_reference"] == target["ephemeris_reference"]
    assert result["manifest"]["ephemeris_doi"] == target["ephemeris_doi"]
    assert result["manifest"]["phase_curve_format"] == typefileplot
    assert result["phase_curve_path"].suffix == f".{typefileplot}"
    assert result["animation_path"].is_file()
    assert result["phase_curve_path"].is_file()
    assert result["manifest_path"].is_file()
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