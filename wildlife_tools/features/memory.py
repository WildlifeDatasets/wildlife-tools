from tqdm import tqdm

from ..data import FeatureDataset, ImageDataset
from ..tools import check_dataset_output
from .base import FeatureExtractor


class DataToMemory(FeatureExtractor):
    """
    Loads the dataset into memory for quicker access

    Ideal for LOFTR, which operates directly on images, because loading images from storage can
    become a bottleneck when matching all query-database pairs, requiring n_query x n_database
    image loads.

    """

    def __init__(self, config_tag: str | None = None):
        """
        Args:
            config_tag (str, optional): Free-form tag stored in `FeatureDataset.source`, which is part of the
                cache keys of matchers. Changes of the image transform are not detected automatically,
                so encode them in the tag (e.g. "resize224_gray").
        """
        self.config_tag = config_tag

    def __call__(self, dataset: ImageDataset) -> FeatureDataset:
        """Loads data from input dataset into array and returns them as a new FeatureDataset."""

        features = []
        check_dataset_output(dataset)
        for x, _ in tqdm(dataset, mininterval=1, ncols=100):
            features.append(x)
        source = {
            "class": type(self).__name__,
            "tag": self.config_tag,
            "dataset": dataset.cache_config(),
        }
        return FeatureDataset(
            metadata=dataset.metadata,
            features=features,
            col_label=dataset.col_label,
            source=source,
        )
