from typing import Any, overload

import numpy as np

from ..data import FeatureDataset, ImageDataset, Transform
from ..features import FeatureExtractor
from .base import Matcher
from .calibration import Calibration
from .pair_selector import PairSelector, TopkPairSelector


def get_hits(dataset0, dataset1):
    """Return grid of label correspondences given two labeled datasets."""

    gt0 = np.asarray(dataset0.labels_string)
    gt1 = np.asarray(dataset1.labels_string)
    return gt0[:, None] == gt1[None, :]


def get_pair_indices(pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pairs = np.array(pairs)
    if len(pairs) == 0:
        raise ValueError("No pairs given. Use pairs=None to use all pairs.")
    idx0 = pairs[:, 0]
    idx1 = pairs[:, 1]
    return idx0, idx1


class SimilarityPipeline:
    """
    Implements pipeline for matching and calculating similarity scores between two image datasets.

    Given two (query and database) image datasets, the pipeline consists of the following steps:

        1. Apply image transforms.
        2. Extract features for both datasets.
        3. Compute similarity scores between query and database images.
        4. Calibrate similarity scores.
    """

    @overload
    def __init__(
        self,
        matcher: Matcher[ImageDataset],
        extractor: None = None,
        calibration: Calibration | None = None,
        transform: Transform | None = None,
    ) -> None: ...

    @overload
    def __init__(
        self,
        matcher: Matcher[FeatureDataset],
        extractor: FeatureExtractor,
        calibration: Calibration | None = None,
        transform: Transform | None = None,
    ) -> None: ...

    def __init__(
        self,
        matcher: Matcher[Any],
        extractor: FeatureExtractor | None = None,
        calibration: Calibration | None = None,
        transform: Transform | None = None,
    ) -> None:
        """
        Args:
            matcher (Matcher): A matcher that computes scores between two feature datasets, or
                between the image datasets if no extractor is given.
            extractor (FeatureExtractor | None, optional): A function to extract features from the image datasets.
                Not needed for some matchers.
            calibration (Calibration | None, optional): A calibration model to refine similarity scores.
            transform (Transform | None, optional): Image transformation function applied before feature
                extraction.
        """

        self.matcher = matcher
        self.calibration = calibration
        self.calibration_done = False
        self.extractor = extractor
        self.transform = transform

    def get_feature_dataset(self, dataset: ImageDataset) -> FeatureDataset | ImageDataset:
        """Apply transformations and extract features from the image dataset."""

        if self.transform is not None:
            dataset.transform = self.transform
        if self.extractor is not None:
            return self.extractor(dataset)
        else:
            return dataset

    def fit_calibration(self, dataset0: ImageDataset, dataset1: ImageDataset, pairs: np.ndarray | None = None):
        """
        Fit the calibration model using given two image datasets.
        Fitting the calibration model uses all possible pairs of images from the two datasets,
        or only `pairs` if provided.
        Input scores are similarity scores calculated by the matcher.
        Binary input labels are based on ground truth labels (identity is the same or not).

        Args:
            dataset0 (ImageDataset): The first dataset (e.g., part of training set).
            dataset1 (ImageDataset): The second dataset (e.g., part of training set).
            pairs (np.ndarray | None, optional): Pairs of indexes to fit on. If None, all pairs are used.

        """

        if self.calibration is None:
            raise ValueError("Calibration method is not assigned.")

        features0 = self.get_feature_dataset(dataset0)
        features1 = self.get_feature_dataset(dataset1)
        score = self.matcher(features0, features1, pairs=pairs)

        if pairs is not None:
            idx0, idx1 = get_pair_indices(pairs)
            hits = np.asarray(features0.labels_string)[idx0] == np.asarray(features1.labels_string)[idx1]
            self.calibration.fit(score[idx0, idx1], hits)
        else:
            hits = get_hits(features0, features1)
            self.calibration.fit(score.flatten(), hits.flatten())
        self.calibration_done = True

    def __call__(self, dataset0: ImageDataset, dataset1: ImageDataset, pairs: np.ndarray | None = None) -> np.ndarray:
        """
        Compute similarity scores between two image datasets, with optional calibration.

        Args:
            dataset0 (ImageDataset): The first dataset (e.g., query set).
            dataset1 (ImageDataset): The second dataset (e.g., database set).
            pairs (np.ndarray | None, optional): Pairs of indexes to compute similarity scores for.
                If None, compute similarity scores for all pairs.

        Returns:
            np.ndarray: 2D array of similarity scores between the query and database images.
                If `calibration` is provided, return the calibrated similarity scores.
        """

        if not self.calibration_done and (self.calibration is not None):
            raise ValueError("Calibration is not fitted. Use fit_calibration method.")

        features0 = self.get_feature_dataset(dataset0)
        features1 = self.get_feature_dataset(dataset1)
        score = self.matcher(features0, features1, pairs=pairs)

        if self.calibration is not None:
            if pairs is not None:
                idx0, idx1 = get_pair_indices(pairs)
                score[idx0, idx1] = self.calibration.predict(score[idx0, idx1])
            else:
                score = self.calibration.predict(score.flatten()).reshape(score.shape)
        return score


class WildFusion:
    """
    `WildFusion` uses the mean of multiple calibrated `SimilarityPipeline` to calculate fused scores.

    Since many local feature matching models require deep neural network inference for each query and
    database pair, the computation quickly becomes infeasible even for moderately sized datasets.

    WildFusion can be used with a limited computational budget by applying it only B times per query
    image. It uses a fast-to-compute similarity score (e.g., cosine similarity of deep features) provided
    by the priority_pipeline to construct a shortlist of the most promising matches for a given query.
    Final ranking is then based on WildFusion scores calculated for the pairs in the shortlist.
    """

    def __init__(
        self,
        calibrated_pipelines: list[SimilarityPipeline],
        priority_pipeline: SimilarityPipeline | None = None,
        pair_selector: PairSelector | None = None,
    ):
        """
        Args:
            calibrated_pipelines (list[SimilarityPipeline]): List of SimilarityPipeline objects.
            priority_pipeline (SimilarityPipeline, optional): Fast-to-compute similarity matcher
                used for shortlisting.
            pair_selector (PairSelector, optional): Strategy used to select shortlisted pairs from
                the priority matrix. Defaults to top-B selection.
        """

        self.calibrated_pipelines = calibrated_pipelines
        self.priority_pipeline = priority_pipeline
        self.pair_selector = pair_selector if pair_selector is not None else TopkPairSelector()

    def fit_calibration(self, dataset0: ImageDataset, dataset1: ImageDataset, pairs: np.ndarray | None = None):
        """
        Fit the all calibration models for all matchers in `calibrated_pipelines`.

        Args:
            dataset0 (ImageDataset): The first dataset (e.g., part of training set).
            dataset1 (ImageDataset): The second dataset (e.g., part of training set).
            pairs (np.ndarray | None, optional): Pairs of indexes to fit on. If None, all pairs are used.
        """

        for matcher in self.calibrated_pipelines:
            matcher.fit_calibration(dataset0, dataset1, pairs=pairs)

        if (self.priority_pipeline is not None) and (self.priority_pipeline.calibration is not None):
            self.priority_pipeline.fit_calibration(dataset0, dataset1, pairs=pairs)

    def get_priority_pairs(
        self,
        dataset0: ImageDataset,
        dataset1: ImageDataset,
        B: int,
    ) -> np.ndarray:
        """Implements shortlisting strategy for selection of most relevant pairs."""

        if self.priority_pipeline is None:
            raise ValueError("Priority matcher is not assigned.")

        similarity_priority = self.priority_pipeline(dataset0, dataset1)
        return self.pair_selector(similarity_priority, dataset0, dataset1, B)

    def __call__(
        self,
        dataset0: ImageDataset,
        dataset1: ImageDataset,
        pairs: np.ndarray | None = None,
        B: int = None,
    ):
        """
        Compute fused similarity scores between two images datasets using multiple calibrated
        matchers. WildFusion score is is calculated as mean of calibrated similarity scores.

        Optionally, to limit the number of pairs to compute, shortlist strategy to select the most
        promising pairs can be used.

        Args:
            dataset0 (ImageDataset): The first dataset (e.g., query set).
            dataset1 (ImageDataset): The second dataset (e.g., database set).
            pairs (np.ndarray | None, optional): Pairs of indexes to compute similarity scores for.
                                              If None, compute similarity scores for all pairs.
                                              Is ignored if `B` is provided.
            B (int, optional): Number of pairs to compute similarity scores for. Required `priority_pipeline` to be assigned.
                                              If None, compute similarity scores for all pairs.

        Returns:
            score_combined (np.ndarray): 2D array of similarity scores between the query and database images.
                        If `calibration` is provided, returns the calibrated similarity scores.
                        Pairs outside the shortlist or the supplied `pairs` receive `-np.inf`.
        """

        if B is not None:
            pairs = self.get_priority_pairs(dataset0, dataset1, B=B)

        scores = []
        for matcher in self.calibrated_pipelines:
            scores.append(matcher(dataset0, dataset1, pairs=pairs))

        score_combined = np.mean(scores, axis=0)
        score_combined = np.where(np.isnan(score_combined), -np.inf, score_combined)
        if pairs is not None:
            # Dense matchers such as cosine similarity also return raw scores outside the shortlist.
            indices = get_pair_indices(pairs)
            selected = score_combined[indices]
            score_combined.fill(-np.inf)
            score_combined[indices] = selected
        return score_combined
