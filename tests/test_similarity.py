import numpy as np
import pytest
import torchvision.transforms as T
from wildlife_datasets.datasets import WildlifeDataset

from wildlife_tools.data import FeatureDataset, ImageDataset
from wildlife_tools.similarity import CollectCountsRansac, CosineSimilarity, MatchLOFTR
from wildlife_tools.similarity.pairwise.collectors import Collector


class CollectMatches(Collector):
    def init_store(self, grid_shape: tuple | None = None) -> None:
        self.matches = []

    def add(self, results_list: list[dict]) -> None:
        self.matches.extend(results_list)

    def process_results(self) -> list[dict]:
        return sorted(self.matches, key=lambda m: (m["idx0"], m["idx1"]))


def test_cosine_similarity(features_deep):
    method = CosineSimilarity()
    output = method(features_deep, features_deep)
    assert output.shape == (4, 4)


def test_match_loftr(dataset_loftr):
    similarity = MatchLOFTR(device="cpu")
    output = similarity(dataset_loftr, dataset_loftr)
    assert output.shape == (4, 4)


def test_match_loftr_cached(dataset_loftr, cache_dir):
    output = MatchLOFTR(batch_size=2, device="cpu")(dataset_loftr, dataset_loftr)

    similarity = MatchLOFTR(batch_size=2, device="cpu", cache_path=str(cache_dir / "matches_loftr"))
    output_pairs = similarity(dataset_loftr, dataset_loftr, pairs=np.array([[0, 1], [1, 0]]))
    output_cached = similarity(dataset_loftr, dataset_loftr)
    output_cached_again = similarity(dataset_loftr, dataset_loftr)

    assert np.array_equal(output, output_cached, equal_nan=True)
    assert np.array_equal(output, output_cached_again, equal_nan=True)
    assert output_pairs[0, 1] == output[0, 1]
    assert np.isnan(output_pairs[0, 0])

    order = [1, 2, 3, 0]
    dataset_reordered = dataset_loftr.get_subset(order)
    output_reordered = similarity(dataset_loftr, dataset_reordered)
    assert np.array_equal(output[:, order], output_reordered, equal_nan=True)

    similarity.collector = CollectCountsRansac()
    output_ransac = similarity(dataset_loftr, dataset_loftr)
    assert output_ransac.shape == (4, 4)


def test_match_loftr_cache_config_mismatch(dataset_loftr, cache_dir):
    cache_path = str(cache_dir / "matches_loftr_mismatch")
    pairs = np.array([[0, 1]])
    MatchLOFTR(batch_size=1, device="cpu", init_threshold=0.2, cache_path=cache_path)(
        dataset_loftr, dataset_loftr, pairs=pairs
    )
    MatchLOFTR(batch_size=1, device="cpu", init_threshold=0.2, cache_path=cache_path)(
        dataset_loftr, dataset_loftr, pairs=pairs
    )

    similarity = MatchLOFTR(batch_size=1, device="cpu", init_threshold=0.3, cache_path=cache_path)
    with pytest.raises(ValueError):
        similarity(dataset_loftr, dataset_loftr, pairs=pairs)


def test_match_loftr_apply_fine(dataset_loftr):
    coarse = MatchLOFTR(batch_size=2, device="cpu", apply_fine=False, collector=CollectMatches())(
        dataset_loftr, dataset_loftr
    )
    fine = MatchLOFTR(batch_size=2, device="cpu", apply_fine=True, collector=CollectMatches())(
        dataset_loftr, dataset_loftr
    )

    assert len(coarse) == len(fine)
    for c, f in zip(coarse, fine):
        np.testing.assert_allclose(c["scores"], f["scores"], atol=1e-5)
        np.testing.assert_allclose(c["kpts0"], f["kpts0"])
    keypoints_differ = [not np.allclose(c["kpts1"], f["kpts1"]) for c, f in zip(coarse, fine) if len(c["kpts1"])]
    assert any(keypoints_differ)



def test_match_keys_depend_on_source(dataset):
    matcher = MatchLOFTR(device="cpu")
    features = [
        FeatureDataset([0, 1, 2, 3], metadata=dataset.metadata, source={"dataset": {"view": view}})
        for view in [None, "bbox"]
    ]
    keys0 = matcher.get_keys(features[0])
    keys1 = matcher.get_keys(features[1])
    assert keys0 != keys1
    assert keys0 == matcher.get_keys(features[0])
    assert [k.split("|")[0] for k in keys0] == list(dataset.metadata["image_id"])


def test_match_loftr_cache_views(metadata, cache_dir):
    transform = T.Compose([T.Resize([224, 224]), T.Grayscale(), T.ToTensor()])
    df = metadata["metadata"].copy()
    df["bbox"] = [[0, 0, 200, 150]] * len(df)
    full = ImageDataset(WildlifeDataset(metadata["root"], df), transform=transform)
    bbox = ImageDataset(WildlifeDataset(metadata["root"], df, view="bbox"), transform=transform)
    pairs = np.array([[0, 1], [1, 0]])

    matcher = MatchLOFTR(batch_size=2, device="cpu")
    matcher_cached = MatchLOFTR(batch_size=2, device="cpu", cache_path=str(cache_dir / "matches_loftr_views"))
    for query, database in [(full, bbox), (bbox, full), (bbox, bbox)]:
        expected = matcher(query, database, pairs=pairs)
        assert np.array_equal(matcher_cached(query, database, pairs=pairs), expected, equal_nan=True)
        assert np.array_equal(matcher_cached(query, database, pairs=pairs), expected, equal_nan=True)
