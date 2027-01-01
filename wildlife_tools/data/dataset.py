import os
import pickle
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from wildlife_datasets.datasets import DatasetImage, WildlifeDataset

ItemTransform = Callable[[DatasetImage], Image.Image]
Transform = Callable[[Image.Image], Any]


class ImageDataset:
    """
    PyTorch-style wrapper of `WildlifeDataset` from the wildlife-datasets library.

    The view of `dataset` is applied first and crops or masks the image (e.g. `"bbox"` or `"foreground_crop"`).
    The item transform is applied second. It gets the whole item, including its mask and bounding box, and returns
    an image. Use it with `view=None` for random crops or background removal during training.
    The transform is applied last to the resulting image and prepares the model input (e.g. torchvision transforms).

    Args:
        dataset (WildlifeDataset): Dataset providing images and metadata.
        transform (Transform | None, optional): A function that takes in a PIL image and returns its transformed version.
        item_transform (ItemTransform | None, optional): A function that takes in a `DatasetImage` and returns a PIL image.
            If None, the image of the item is used.

    Attributes:
        labels (np.ndarray): An integers array of ordinal encoding of labels.
        labels_string (np.ndarray): A strings array of original labels.
        labels_map (np.ndarray): Original labels indexed by their ordinal encoding.
        num_classes (int): Return the number of unique classes in the dataset.
    """

    def __init__(
        self,
        dataset: WildlifeDataset,
        transform: Transform | None = None,
        item_transform: ItemTransform | None = None,
    ):
        self.dataset = dataset
        self.dataset.check_catalogue(self.dataset.df)
        self.transform = transform
        self.item_transform = item_transform
        labels = dataset.metadata[dataset.col_label]
        self.labels, self.labels_map = pd.factorize(labels.to_numpy())

    @property
    def metadata(self) -> pd.DataFrame:
        return self.dataset.metadata

    def cache_config(self) -> dict:
        return {"view": self.dataset.view}

    @property
    def col_label(self) -> str:
        return self.dataset.col_label

    @property
    def labels_string(self) -> np.ndarray:
        return self.metadata[self.col_label].astype(str).to_numpy()

    @property
    def num_classes(self) -> int:
        return len(self.labels_map)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> tuple[Any, int]:
        item = self.dataset[idx]
        if self.item_transform:
            img = self.item_transform(item)
        else:
            img = item.image
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]

    def get_subset(self, idx: Sequence[int] | Sequence[bool] | pd.Series | pd.Index) -> "ImageDataset":
        subset = self.dataset.get_subset(idx)
        return ImageDataset(
            subset,
            transform=self.transform,
            item_transform=self.item_transform,
        )


class FeatureDataset:
    """
    PyTorch-style dataset for a extracted features. Couples features with metadata.

    Args:
        features (Sequence): Index of features should match with metadata.
        metadata (pd.DataFrame): A pandas dataframe containing image metadata.
        col_label (str, optional): Column name in the metadata containing class labels.
        load_label (bool, optional): If False, `__getitem__` returns only image instead of (image, label) tuple.
        source (dict | None, optional): Provenance of the features (extractor config and dataset view),
            set by the extractors. It is part of the cache keys of matchers.

    Attributes:
        labels (np.ndarray): An integers array of ordinal encoding of labels.
        labels_string (np.ndarray): A strings array of original labels.
        labels_map (dict): A mapping between labels and their ordinal encoding.
        num_classes (int): Return the number of unique classes in the dataset.
    """

    def __init__(
        self,
        features: Sequence,
        metadata: pd.DataFrame,
        col_label: str = "identity",
        load_label: bool = True,
        source: dict | None = None,
    ):

        if len(features) != len(metadata):
            raise ValueError("Features and metadata (lables) have different length ! ")

        self.load_label = load_label
        self.features = features
        self.metadata = metadata.reset_index(drop=True)
        self.col_label = col_label
        self.source = source
        self.labels, self.labels_map = pd.factorize(self.metadata[self.col_label].values)

    @property
    def labels_string(self):
        return self.metadata[self.col_label].astype(str).values

    def __getitem__(self, idx: int):
        if self.load_label:
            return self.features[idx], self.labels[idx]
        else:
            return self.features[idx]

    def __len__(self):
        return len(self.metadata)

    @property
    def num_classes(self):
        return len(self.labels_map)

    def get_subset(self, idx: Sequence[int] | Sequence[bool] | pd.Series | pd.Index) -> "FeatureDataset":
        metadata = self.metadata.loc[idx]
        positions = metadata.index.tolist()
        if isinstance(self.features, (np.ndarray, torch.Tensor)):
            features = self.features[positions]
        else:
            features = [self.features[i] for i in positions]
        return type(self)(
            features=features,
            metadata=metadata,
            col_label=self.col_label,
            load_label=self.load_label,
            source=self.source,
        )

    def save(self, path: str):
        data = {
            "features": self.features,
            "metadata": self.metadata,
            "col_label": self.col_label,
            "load_label": self.load_label,
            "source": self.source,
        }
        dirname = os.path.dirname(path)
        if dirname and not os.path.exists(dirname):
            os.makedirs(dirname)
        with open(path, "wb") as file:
            pickle.dump(data, file, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def from_file(cls, path: str, **config):
        with open(path, "rb") as file:
            data = pickle.load(file)
        for name in ["col_label", "load_label"]:
            if name in config and name in data:
                data.pop(name)
        return cls(**data, **config)

    def cache_config(self) -> dict:
        return {"source": self.source}


class FeatureDatabase(FeatureDataset):
    """Alias for FeatureDataset"""

    pass
