import os

import pandas as pd
import pytest
from PIL.Image import Image
from torch import Tensor
from wildlife_datasets.datasets import WildlifeDataset

from wildlife_tools.data import FeatureDataset, ImageDataset

load_options_ok = [None, "crop_black"]
load_options_error = ["foreground", "background", "bbox", "foreground_crop", "background_crop"]


@pytest.mark.parametrize("img_load", load_options_ok)
def test_wildlife_dataset_img_load_ok(metadata, img_load):
    dataset = ImageDataset(WildlifeDataset(metadata["root"], metadata["metadata"], view=img_load))
    assert len(dataset) == 4
    assert isinstance(dataset[0][0], Image)
    assert isinstance(dataset.num_classes, int)


@pytest.mark.parametrize("img_load", load_options_error)
def test_wildlife_dataset_img_load_error(metadata, img_load):
    with pytest.raises(ValueError):
        WildlifeDataset(metadata["root"], metadata["metadata"], view=img_load)


def test_deep_feature_dataset(dataset, features_deep):
    feature_dataset = FeatureDataset(features_deep, metadata=dataset.metadata)
    assert len(feature_dataset) == 4
    assert all(dataset.labels_string == feature_dataset.labels_string)
    assert isinstance(dataset.num_classes, int)


def test_local_feature_dataset_save_load(dataset, features_aliked):
    a = FeatureDataset(features_aliked, metadata=dataset.metadata)
    a.save("test.pkl")
    b = FeatureDataset.from_file("test.pkl")

    assert a.metadata.equals(b.metadata)
    assert len(a.features) == len(b.features)
    os.remove("test.pkl")


@pytest.mark.parametrize("dataset_name", ["dataset_deep", "dataset_deep_view"])
def test_image_dataset_load(dataset_name, request):
    dataset = request.getfixturevalue(dataset_name)
    assert len(dataset) == 4
    assert isinstance(dataset[0][0], Tensor)
    assert isinstance(dataset.num_classes, int)


def test_raw_wildlife_dataset_load(wd_dataset_raw):
    assert len(wd_dataset_raw) == 4
    assert isinstance(wd_dataset_raw[0].image, Image)


def test_image_dataset_checks_catalogue(metadata):
    wd_dataset = WildlifeDataset(metadata["root"], metadata["metadata"])
    wd_dataset.df.loc[1, "image_id"] = wd_dataset.df.loc[0, "image_id"]
    with pytest.raises(ValueError, match="Image ID not unique"):
        ImageDataset(wd_dataset)


def test_feature_dataset_source_save_load(dataset, tmp_path):
    source = {"class": "Extractor", "dataset": {"view": None}, "model_hash": "abc"}
    a = FeatureDataset([1, 2, 3, 4], metadata=dataset.metadata, source=source)
    a.save(str(tmp_path / "features.pkl"))
    b = FeatureDataset.from_file(str(tmp_path / "features.pkl"))
    assert b.source == source
    assert b.cache_config() == {"source": source}


def test_feature_dataset_from_file_overrides(tmp_path) -> None:
    metadata = pd.DataFrame({"identity": ["a"], "path": ["image.jpg"]})
    dataset = FeatureDataset(features=[[1, 2, 3]], metadata=metadata)
    path = str(tmp_path / "features.pkl")
    dataset.save(path)

    loaded = FeatureDataset.from_file(path, load_label=False)

    assert loaded.load_label is False
    assert loaded.features == dataset.features
