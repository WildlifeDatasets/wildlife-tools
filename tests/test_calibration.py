import numpy as np
import pytest
from matplotlib.figure import Figure

from wildlife_tools.similarity.calibration import IsotonicCalibration, reliability_diagram


@pytest.mark.parametrize("scores, hits", [([0], [1]), ([0, 0, 0], [1, 0, 0])])
def test_isotonic_refit_with_one_score(scores, hits):
    calibration = IsotonicCalibration(strict=False)
    calibration.fit([0, 1], [0, 1])
    calibration.fit(scores, hits)

    np.testing.assert_allclose(calibration.predict([-1, 0, 1]), np.mean(hits))


def test_reliability_diagram_keeps_both_endpoints_and_empty_bins():
    calibration = IsotonicCalibration()
    calibration.fit([0, 1], [0, 1])
    scores = calibration.predict([0, 0, 1])
    hits = [1, 0, 1]

    # Two samples in the first bin and one in the last, with centers at 0.125 and 0.875.
    expected = (2 * abs(0.5 - 0.125) + abs(1 - 0.875)) / 3
    ax = Figure().subplots()
    assert reliability_diagram(scores, hits, num_bins=4, ax=ax) == pytest.approx(expected)
    assert reliability_diagram(scores, hits, num_bins=4, skip_plot=True) == pytest.approx(expected)
    np.testing.assert_allclose([bar.get_height() for bar in ax.patches], [0.5, np.nan, np.nan, 1.0])
    assert len(ax.texts) == 4


def test_reliability_diagram_excludes_out_of_range_scores():
    scores = [-1, 0, 1, 2]
    hits = [1, 0, 1, 0]
    assert reliability_diagram(scores, hits, skip_plot=True) == pytest.approx(0.05)
