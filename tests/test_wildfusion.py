from unittest.mock import Mock

import numpy as np
import pytest

from wildlife_tools.similarity import SimilarityPipeline


@pytest.mark.parametrize(
    ("pairs", "expected_scores", "expected_hits"),
    [
        (None, [0, 1, 2, 3, 4, 5], [False, True, True, True, False, False]),
        (np.array([[1, 2], [1, 0], [0, 1], [1, 2]]), [5, 3, 1, 5], [False, True, True, False]),
    ],
)
def test_fit_calibration_keeps_scores_and_labels_aligned(pairs, expected_scores, expected_hits):
    query = Mock(labels_string=np.array(["a", "b"]))
    database = Mock(labels_string=np.array(["b", "a", "a"]))
    matcher = Mock(return_value=np.arange(6).reshape(2, 3))
    calibration = Mock()
    pipeline = SimilarityPipeline(matcher, calibration=calibration)
    pipeline.fit_calibration(query, database, pairs=pairs)

    scores, hits = calibration.fit.call_args.args
    np.testing.assert_array_equal(scores, expected_scores)
    np.testing.assert_array_equal(hits, expected_hits)
