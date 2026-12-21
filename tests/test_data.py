import os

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
