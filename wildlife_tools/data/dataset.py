import os
import pickle
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from wildlife_datasets.datasets import WildlifeDataset

Transform = Callable[[Image.Image], Any]


class ImageDataset:
    """
    PyTorch-style wrapper of `WildlifeDataset` from the wildlife-datasets library.

    The view of `dataset` is applied first and crops or masks the image (e.g. `"bbox"` or `"foreground_crop"`).
    The transform of this class is applied second to the resulting image and prepares the model input
    (e.g. torchvision transforms).

    Args:
        dataset (WildlifeDataset): Dataset providing images and metadata.
        transform (Transform | None, optional): A function that takes in a PIL image and returns its transformed version.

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
    ):
        self.dataset = dataset
        self.transform = transform
        labels = dataset.metadata[dataset.col_label]
        self.labels, self.labels_map = pd.factorize(labels)

    @property
    def metadata(self) -> pd.DataFrame:
        return self.dataset.metadata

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
        img = self.dataset[idx].image
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]

    def get_subset(self, idx: Sequence[int] | Sequence[bool] | pd.Series | pd.Index) -> "ImageDataset":
        subset = self.dataset.get_subset(idx)
        return ImageDataset(subset, transform=self.transform)


class FeatureDataset:
    """
    PyTorch-style dataset for a extracted features. Couples features with metadata.

    Args:
        features (Sequence): Index of features should match with metadata.
        metadata (pd.DataFrame): A pandas dataframe containing image metadata.
        col_label (str, optional): Column name in the metadata containing class labels.
        load_label (bool, optional): If False, `__getitem__` returns only image instead of (image, label) tuple.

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
    ):

        if len(features) != len(metadata):
            raise ValueError("Features and metadata (lables) have different length ! ")

        self.load_label = load_label
        self.features = features
        self.metadata = metadata.reset_index(drop=True)
        self.col_label = col_label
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

    def save(self, path: str):
        data = {
            "features": self.features,
            "metadata": self.metadata,
            "col_label": self.col_label,
            "load_label": self.load_label,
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
        return cls(**data, **config)

    @classmethod
    def from_config(cls, config):
        path = config.pop("path")
        return cls.load(path, **config)


class FeatureDatabase(FeatureDataset):
    """Alias for FeatureDataset"""

    pass
