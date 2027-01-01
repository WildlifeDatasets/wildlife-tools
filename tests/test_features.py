import pickle

import numpy as np
import pytest
import torch
import torchvision.transforms as T
from wildlife_datasets.datasets import WildlifeDataset

from wildlife_tools.data import FeatureDataset, ImageDataset
from wildlife_tools.data.cache import CONFIG_KEY, model_hash, try_model_hash, write_cache_config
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


@pytest.mark.parametrize("dataset_name", ["dataset_deep", "dataset_deep_view"])
def test_features_deep(dataset_name, extractor, request):
    dataset_deep = request.getfixturevalue(dataset_name)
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
    keys = extractor.get_keys(dataset_deep)
    with extractor._open_env() as env, env.begin() as txn:
        for i, expected in enumerate(features):
            entry = pickle.loads(txn.get(keys[i].encode()))
            assert np.array_equal(entry, expected)
            assert entry.untyped_storage().nbytes() == expected.nbytes


def test_cached_local_features_release_old_batch_storage(dataset_deep, random_aliked_cls, tmp_path):
    extractor = random_aliked_cls(cache_path=tmp_path, num_workers=0)
    batch = torch.arange(len(dataset_deep) * 12).reshape(len(dataset_deep), 3, 4)
    keys = extractor.get_keys(dataset_deep)
    with extractor._open_env() as env, env.begin(write=True) as txn:
        for i, row in enumerate(batch):
            # Older caches pickled views backed by the entire batch.
            txn.put(keys[i].encode(), pickle.dumps({"descriptors": row}))

    for features, row in zip(extractor(dataset_deep).features, batch):
        descriptors = features["descriptors"]
        assert torch.equal(descriptors, row)
        assert descriptors.untyped_storage().nbytes() == row.numel() * row.element_size()


def test_deep_features_cached_split(dataset_deep, extractor_cached):
    m = 1
    n = len(dataset_deep)

    features_all = extractor_cached(dataset_deep)
    dataset0 = dataset_deep.get_subset(range(0, m))
    dataset1 = dataset_deep.get_subset(range(m, n))
    features0 = extractor_cached(dataset0)
    features1 = extractor_cached(dataset1)
    assert np.array_equal(features0.features, features_all.features[:m])
    assert np.array_equal(features1.features, features_all.features[m:])


@pytest.mark.parametrize("complete", [False, True])
def test_feature_cache_skips_cached_images(dataset_deep, tmp_path, complete):
    dataset = dataset_deep.get_subset(range(len(dataset_deep)))
    model = torch.nn.AdaptiveAvgPool2d(1)
    expected = DeepFeatures(model, num_workers=0)(dataset).features

    extractor = DeepFeatures(model, num_workers=0, cache_path=tmp_path)
    cached = range(len(dataset) if complete else 1)
    extractor(dataset.get_subset(cached))
    dataset.metadata.loc[cached, "path"] = "offline.jpg"
    assert np.array_equal(extractor(dataset).features, expected)


def test_local_features_cached_identity(dataset_deep, extractor_aliked, extractor_aliked_cached):
    features0 = extractor_aliked(dataset_deep)
    features1 = extractor_aliked_cached(dataset_deep)
    check_local_features(features0.features, features1.features)


def test_local_features_cached_split(dataset_deep, extractor_aliked_cached):
    m = 1
    n = len(dataset_deep)

    features_all = extractor_aliked_cached(dataset_deep)
    dataset0 = dataset_deep.get_subset(range(0, m))
    dataset1 = dataset_deep.get_subset(range(m, n))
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


def test_extractor_rejects_raw_wildlife_dataset(wd_dataset_raw, extractor):
    with pytest.raises(ValueError):
        extractor(wd_dataset_raw)


def small_model(seed: int) -> torch.nn.Module:
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())


def dataset_bbox(metadata: dict, view: str | None) -> ImageDataset:
    df = metadata["metadata"].copy()
    df["bbox"] = [[0, 0, 40, 30]] * len(df)
    wd_dataset = WildlifeDataset(metadata["root"], df, view=view)
    return ImageDataset(wd_dataset, transform=T.Compose([T.Resize([64, 64]), T.ToTensor()]))


def test_feature_cache_model_mismatch(dataset_deep, tmp_path):
    DeepFeatures(small_model(0), num_workers=0, cache_path=tmp_path)(dataset_deep.get_subset([0]))
    DeepFeatures(small_model(0), num_workers=0, cache_path=tmp_path)(dataset_deep.get_subset([1]))
    with pytest.raises(ValueError, match="different weights"):
        DeepFeatures(small_model(1), num_workers=0, cache_path=tmp_path)(dataset_deep)


def test_model_hash_warning():
    model = torch.nn.Linear(2, 2, device="meta")
    with pytest.warns(UserWarning, match="Cannot hash"):
        assert try_model_hash(model, "Skipped.") is None


def test_feature_cache_version(dataset_deep, tmp_path):
    class DeepFeaturesV2(DeepFeatures):
        cache_version = 2

    extractor = DeepFeatures(small_model(0), num_workers=0, cache_path=tmp_path)
    extractor(dataset_deep)
    with pytest.raises(ValueError):
        DeepFeaturesV2(small_model(0), num_workers=0, cache_path=tmp_path)(dataset_deep)

    config = extractor.cache_config()
    del config["version"]
    with extractor._open_env() as env:
        write_cache_config(env, CONFIG_KEY, config)
    with pytest.raises(ValueError):
        extractor(dataset_deep)


def test_feature_cache_views_share_cache(metadata, tmp_path):
    datasets = [dataset_bbox(metadata, None), dataset_bbox(metadata, "bbox")]
    extractor = DeepFeatures(small_model(0), num_workers=0)
    extractor_cached = DeepFeatures(small_model(0), num_workers=0, cache_path=tmp_path)

    expected = [extractor(dataset).features for dataset in datasets]
    for _ in range(2):
        for dataset, features in zip(datasets, expected):
            assert np.array_equal(extractor_cached(dataset).features, features)
    assert not np.array_equal(expected[0], expected[1])
    assert extractor_cached.get_keys(datasets[0]) != extractor_cached.get_keys(datasets[1])


def test_feature_source(metadata, tmp_path):
    model = small_model(0)
    dataset = dataset_bbox(metadata, "bbox")
    source = DeepFeatures(model, num_workers=0)(dataset).source
    assert source["dataset"] == {"view": "bbox"}
    assert source["model_hash"] == model_hash(model)

    extractor = DeepFeatures(model, num_workers=0, cache_path=tmp_path)
    assert extractor(dataset).source == source
    assert extractor(dataset).source == source
    assert DataToMemory(config_tag="resize64")(dataset).source == {
        "class": "DataToMemory",
        "tag": "resize64",
        "dataset": {"view": "bbox"},
    }


def test_feature_cache_lazy_load(dataset_deep, tmp_path):
    calls = []

    def factory() -> torch.nn.Module:
        calls.append(1)
        return small_model(0)

    features = DeepFeatures.lazy_load(factory, num_workers=0, cache_path=tmp_path)(dataset_deep)
    features_cached = DeepFeatures.lazy_load(factory, num_workers=0, cache_path=tmp_path)(dataset_deep)
    assert len(calls) == 1
    assert np.array_equal(features.features, features_cached.features)
    assert features.source == features_cached.source
