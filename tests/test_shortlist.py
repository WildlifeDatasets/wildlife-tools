import numpy as np
import pandas as pd
import pytest

from wildlife_tools.data import FeatureDataset
from wildlife_tools.similarity import (
    CosineSimilarity,
    MaskedPairSelector,
    MetadataIgnoreMask,
    SimilarityPipeline,
    TopkPairSelector,
    WildFusion,
)
from wildlife_tools.similarity.calibration import LogisticCalibration


def test_wildfusion_keeps_ignored_pairs_out_of_the_ranking():
    dataset = FeatureDataset(np.eye(2), pd.DataFrame({"identity": ["A", "B"]}))
    selector = MaskedPairSelector(TopkPairSelector(), MetadataIgnoreMask(cols_equal=["identity"]))
    priority = SimilarityPipeline(CosineSimilarity())
    pipeline = SimilarityPipeline(CosineSimilarity(), calibration=LogisticCalibration())
    fusion = WildFusion([pipeline], priority_pipeline=priority, pair_selector=selector)
    fusion.fit_calibration(dataset, dataset)

    # Cosine similarity still computes the diagonal, even when it was excluded from the shortlist.
    full = fusion(dataset, dataset)
    expected = full.copy()
    np.fill_diagonal(expected, -np.inf)
    np.testing.assert_allclose(fusion(dataset, dataset, B=1), expected)
    np.testing.assert_array_equal(fusion(dataset, dataset), full)


def test_wildfusion_only_returns_requested_pairs():
    dataset = FeatureDataset(np.eye(2), pd.DataFrame({"identity": ["A", "B"]}))
    fusion = WildFusion([SimilarityPipeline(CosineSimilarity())])
    scores = fusion(dataset, dataset, pairs=np.array([[0, 1]]))

    np.testing.assert_array_equal(scores, [[-np.inf, 0], [-np.inf, -np.inf]])
    with pytest.raises(ValueError, match="No pairs given"):
        fusion(dataset, dataset, pairs=np.empty((0, 2), dtype=int))
