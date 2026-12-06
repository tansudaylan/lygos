import numpy as np
import pytest

from lygos.imagestack import ImageStack
from lygos.variability import plot_variability_summary


@pytest.mark.parametrize(
    "median,variability,expected_map,expected_pixel",
    [
        ([[1, 1, 1], [1, 1, 20]], [[100, 0, 0], [0, 0, 2]],
         [[np.nan, np.nan, np.nan], [np.nan, np.nan, 2]], (1, 2)),
        ([[5, 5], [5, 5]], [[0, 3], [2, 1]], [[0, 3], [2, 1]], (0, 1)),
        ([[1, 1, 1], [1, 1, 20]], [[0, 3, 0], [0, 0, np.nan]],
         [[0, 3, 0], [0, 0, np.nan]], (0, 1)),
    ],
)
def test_variable_pixel_selection_preserves_source_and_fallback_behavior(
    median, variability, expected_map, expected_pixel
):
    from lygos.variability import _select_variable_pixel

    selected, row, column = _select_variable_pixel(np.array(median), np.array(variability))

    np.testing.assert_equal(selected, expected_map)
    assert (row, column) == expected_pixel


def test_variable_pixel_selection_rejects_all_invalid_variability():
    from lygos.variability import _select_variable_pixel

    with pytest.raises(ValueError, match="no pixel with a valid nonzero median flux"):
        _select_variable_pixel(np.ones((2, 2)), np.full((2, 2), np.nan))


def test_variability_summary_writes_bokeh_html(tmp_path):
    pytest.importorskip("bokeh")
    flux = np.full((4, 5, 5), 5.0)
    flux[:, 2, 2] = [5.0, 6.0, 7.0, 8.0]
    stack = ImageStack(
        flux=flux,
        time=np.arange(4.0),
        label="Synthetic stack",
        unit="e-/s",
    )

    output_path = tmp_path / "variability.html"
    products = plot_variability_summary(
        stack,
        output_path,
        title="Synthetic variability",
        typefileplot="html",
    )

    assert output_path.is_file()
    assert products["relative_variability_percent"].shape == (5, 5)
    html = output_path.read_text(encoding="utf-8")
    assert "Temporal median image" in html
    assert "Source-pixel variability map" in html
    assert "Pixel (2, 2) time series" in html