import pickle

import numpy as np
import pytest
import torch

from wildlife_tools.data import FeatureDataset
from wildlife_tools.features import DataToMemory, DeepFeatures
from wildlife_tools.features.local_utils import pad_features


def test_clip_features(dataset, extractor_clip):
    output = extractor_clip(dataset)
    assert isinstance(output, FeatureDataset)
    assert len(output) == len(dataset)


def test_dino_features(dataset, extractor_dino):
    output = extractor_dino(dataset)
    assert isinstance(output, FeatureDataset)
    assert len(output) == len(dataset)


def check_local_features(features0, features1):
    assert len(features0) == len(features1)
    for f1, f2 in zip(features0, features1):
        assert np.array_equal(f1["descriptors"], f2["descriptors"])


def test_features_deep(dataset_deep, extractor):
    output = extractor(dataset_deep)
    assert isinstance(output, FeatureDataset)
    assert len(output) == len(dataset_deep)
    assert len(output[0][0]) == 768


def test_data_memory(dataset_deep):
    extractor = DataToMemory()
    output = extractor(dataset_deep)
    assert len(output) == len(dataset_deep)


def test_deep_features_cached_identity(dataset_deep, extractor, extractor_cached):
    features0 = extractor(dataset_deep)
    features1 = extractor_cached(dataset_deep)
    assert np.array_equal(features0.features, features1.features)


def test_cached_feature_stores_only_one_image(dataset_deep, tmp_path):
    extractor = DeepFeatures(torch.nn.AdaptiveAvgPool2d(1), cache_path=tmp_path, num_workers=0)
    features = extractor(dataset_deep).features
    with extractor._open_env() as env, env.begin() as txn:
        for i, expected in enumerate(features):
            entry = pickle.loads(txn.get(extractor.get_key(dataset_deep, i).encode()))
            assert np.array_equal(entry, expected)
            assert entry.untyped_storage().nbytes() == expected.nbytes


def test_cached_local_features_release_old_batch_storage(dataset_deep, random_aliked_cls, tmp_path):
    extractor = random_aliked_cls(cache_path=tmp_path, num_workers=0)
    batch = torch.arange(len(dataset_deep) * 12).reshape(len(dataset_deep), 3, 4)
    with extractor._open_env() as env, env.begin(write=True) as txn:
        for i, row in enumerate(batch):
            # Older caches pickled views backed by the entire batch.
            txn.put(extractor.get_key(dataset_deep, i).encode(), pickle.dumps({"descriptors": row}))

    for features, row in zip(extractor(dataset_deep).features, batch):
        descriptors = features["descriptors"]
        assert torch.equal(descriptors, row)
        assert descriptors.untyped_storage().nbytes() == row.numel() * row.element_size()


def test_deep_features_cached_split(wd_dataset_deep, extractor_cached):
    m = 1
    n = len(wd_dataset_deep)

    features_all = extractor_cached(wd_dataset_deep)
    dataset0 = wd_dataset_deep.get_subset(range(0, m))
    dataset1 = wd_dataset_deep.get_subset(range(m, n))
    features0 = extractor_cached(dataset0)
    features1 = extractor_cached(dataset1)
    assert np.array_equal(features0.features, features_all.features[:m])
    assert np.array_equal(features1.features, features_all.features[m:])


@pytest.mark.parametrize("complete", [False, True])
def test_feature_cache_skips_cached_images(wd_dataset_deep, tmp_path, complete):
    dataset = wd_dataset_deep.get_subset(range(len(wd_dataset_deep)))
    model = torch.nn.AdaptiveAvgPool2d(1)
    expected = DeepFeatures(model, num_workers=0)(dataset).features

    extractor = DeepFeatures(model, num_workers=0, cache_path=tmp_path)
    cached = range(len(dataset) if complete else 1)
    extractor(dataset.get_subset(cached))
    dataset.metadata.loc[cached, "path"] = "offline.jpg"
    assert np.array_equal(extractor(dataset).features, expected)


def test_feature_cache_validates_missing_images(wd_dataset_deep_no_labels, tmp_path):
    extractor = DeepFeatures(torch.nn.Identity(), num_workers=0, cache_path=tmp_path)
    with pytest.raises(ValueError, match="load_label=True"):
        extractor(wd_dataset_deep_no_labels)


def test_local_features_cached_identity(dataset_deep, extractor_aliked, extractor_aliked_cached):
    features0 = extractor_aliked(dataset_deep)
    features1 = extractor_aliked_cached(dataset_deep)
    check_local_features(features0.features, features1.features)


def test_local_features_cached_split(wd_dataset_deep, extractor_aliked_cached):
    m = 1
    n = len(wd_dataset_deep)

    features_all = extractor_aliked_cached(wd_dataset_deep)
    dataset0 = wd_dataset_deep.get_subset(range(0, m))
    dataset1 = wd_dataset_deep.get_subset(range(m, n))
    features0 = extractor_aliked_cached(dataset0)
    features1 = extractor_aliked_cached(dataset1)
    check_local_features(features0.features, features_all.features[:m])
    check_local_features(features1.features, features_all.features[m:])


def test_features_cache_config_mismatch(dataset_deep, cache_dir, random_aliked_cls):
    cache_path = cache_dir / "features_mismatch"
    random_aliked_cls(device="cpu", cache_path=cache_path)(dataset_deep)
    random_aliked_cls(device="cpu", cache_path=cache_path)(dataset_deep)

    with pytest.raises(ValueError):
        random_aliked_cls(device="cpu", max_num_keypoints=100, cache_path=cache_path)(dataset_deep)
    with pytest.raises(ValueError):
        random_aliked_cls(device="cpu", config_tag="resize224", cache_path=cache_path)(dataset_deep)


@pytest.mark.parametrize("n", [0, 3])
def test_pad_features(n):
    image_size = torch.tensor([50, 30])
    features = {
        "keypoints": torch.rand(n, 2) * 10,
        "keypoint_scores": torch.rand(n),
        "descriptors": torch.rand(n, 8),
        "lafs": torch.rand(n, 2, 3),
    }
    padded = pad_features(features, 10, image_size)

    assert all(len(v) == 10 for v in padded.values())
    assert padded["lafs"].shape == (10, 2, 3)
    for key in features:
        assert torch.equal(padded[key][:n], features[key])
    assert torch.all(padded["descriptors"][n:] == 0)
    assert torch.all(padded["keypoint_scores"][n:] == 0)
    assert torch.all(padded["keypoints"][n:] >= 0)
    assert torch.all(padded["keypoints"][n:] <= image_size - 1)


def test_pad_features_enough_keypoints():
    features = {"keypoints": torch.rand(10, 2), "descriptors": torch.rand(10, 8)}
    assert pad_features(features, 5, torch.tensor([50, 30])) is features


# Compatibility with wildlife-datasets
def test_wildlife_datasets_features1(wd_dataset_deep, extractor):
    features = extractor(wd_dataset_deep)
    assert isinstance(features, FeatureDataset)
    assert len(features) == len(wd_dataset_deep)
    assert len(features[0][0]) == 768


def test_wildlife_datasets_features2(wd_dataset_deep_no_labels, extractor):
    with pytest.raises(ValueError):
        extractor(wd_dataset_deep_no_labels)
