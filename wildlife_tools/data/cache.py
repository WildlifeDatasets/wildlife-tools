import hashlib
import json
import pickle
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Generic, TypeVar

import lmdb
import numpy as np
import torch
from tqdm import tqdm

from ..tools import check_dataset_output
from .dataset import FeatureDataset, ImageDataset

TBatch = tuple[torch.Tensor, torch.Tensor]
TDict = TypeVar("TDict")  # np.ndarray | dict
TFeature = TypeVar("TFeature", bound=Sequence)  # np.ndarray | list[dict]
TModel = TypeVar("TModel", bound=Sequence)  # torch.Tensor | list[dict]

CONFIG_KEY = b"\x00__config__"
MODEL_HASH_KEY = b"\x00__model_hash__"


def _compact_feature(entry):
    """Keep only this image's storage when a feature is a view into a larger tensor."""
    if isinstance(entry, dict):
        return {k: _compact_feature(v) for k, v in entry.items()}
    if isinstance(entry, torch.Tensor) and entry.untyped_storage().nbytes() > entry.numel() * entry.element_size():
        return entry.clone()
    return entry


def _numpy_to_python(value: Any) -> Any:
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def open_lmdb(path: Path) -> lmdb.Environment:
    Path(path).mkdir(parents=True, exist_ok=True)
    return lmdb.open(
        str(path),
        map_size=1 << 40,
        subdir=True,
        lock=True,
        readahead=False,
        meminit=False,
    )


def read_cache_config(env: lmdb.Environment, key: bytes) -> dict | None:
    with env.begin() as txn:
        val = txn.get(key)
    return pickle.loads(val) if val is not None else None


def write_cache_config(env: lmdb.Environment, key: bytes, config: dict) -> None:
    with env.begin(write=True) as txn:
        txn.put(key, pickle.dumps(config, protocol=pickle.HIGHEST_PROTOCOL))


def check_cache_config(env: lmdb.Environment, key: bytes, config: dict) -> None:
    """
    Validate that the cache was created with the same config.
    On the first use, the config is stored in the cache. On later uses, it is compared with the stored one.
    Caches created before versions were stored are rejected, because their entries use different keys.

    Args:
        env (lmdb.Environment): Opened LMDB cache.
        key (bytes): Key under which the config is stored.
        config (dict): Current config, typically from `CacheMixin.cache_config`.

    Raises:
        ValueError: If the stored config differs from the current one.
    """
    stored = read_cache_config(env, key)
    if stored is None:
        write_cache_config(env, key, config)
        return
    stored_version = stored.get("version")
    current_version = config.get("version")
    if stored_version != current_version:
        raise ValueError(
            f"Cache at {env.path()} has version {stored_version}, but the current version is {current_version}. "
            "It was created by a different version of the code and cannot be reused. "
            "Delete it or use a different cache_path."
        )
    if stored != config:
        raise ValueError(
            f"Cache at {env.path()} was created with config {stored}, "
            f"but the current config is {config}. Use a different cache_path."
        )


def model_hash(model: torch.nn.Module) -> str:
    """
    Hash of the model weights, including buffers such as BatchNorm statistics.

    Args:
        model (torch.nn.Module): Model to hash.

    Returns:
        digest (str): Hex digest of the model state dict.
    """
    hasher = hashlib.sha256()
    state_dict = model.state_dict()
    for name in sorted(state_dict):
        value = state_dict[name]
        hasher.update(name.encode())
        if not isinstance(value, torch.Tensor):
            hasher.update(repr(value).encode())
            continue
        hasher.update(f"{value.dtype}{tuple(value.shape)}".encode())
        data = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        hasher.update(data.numpy())
    return hasher.hexdigest()


def try_model_hash(model: torch.nn.Module, skipped: str) -> str | None:
    try:
        return model_hash(model)
    except Exception as e:
        warnings.warn(
            f"Cannot hash the weights of {type(model).__name__} ({type(e).__name__}: {e}). {skipped}",
            stacklevel=3,
        )
        return None


def read_model_hash(env: lmdb.Environment) -> str | None:
    with env.begin() as txn:
        stored = txn.get(MODEL_HASH_KEY)
    return bytes(stored).decode() if stored is not None else None


def check_model_hash(env: lmdb.Environment, model: torch.nn.Module) -> None:
    """
    Validate that new cache entries are computed by the model that computed the existing ones.
    On the first computation, the hash of the model weights is stored in the cache. On later
    computations, it is compared with the stored one, so that entries of different models are never mixed.

    Args:
        env (lmdb.Environment): Opened LMDB cache.
        model (torch.nn.Module): Model about to compute new entries.

    If the model weights cannot be hashed (e.g. weights on the meta device), a warning is issued and the check is skipped.

    Raises:
        ValueError: If the stored hash differs from the hash of the current model.
    """
    digest = try_model_hash(model, f"The model check of the cache at {env.path()} is skipped.")
    if digest is None:
        return
    stored = read_model_hash(env)
    if stored is None:
        with env.begin(write=True) as txn:
            txn.put(MODEL_HASH_KEY, digest.encode())
    elif stored != digest:
        raise ValueError(
            f"Cache at {env.path()} was created by a model with different weights. "
            "Entries of different models cannot be mixed. Use a different cache_path. "
            "This also happens for models with random initialization (e.g. pretrained=False)."
        )


class CacheMixin:
    """
    Base class for objects caching their results in an LMDB database at `cache_path`.

    Entries are indexed by keys derived from `image_id` in the dataset metadata and from the dataset config
    (view for images, provenance for features), see `get_keys`.
    The config returned by `cache_config` is stored in the cache on the first use and validated
    on every later use, so that a cache is not reused with a different model.

    `cache_version` is part of the config. Increase it in a class whenever a code change alters the cached
    results without changing the config or the model weights, so that old caches are rejected.
    """

    cache_version: int = 1

    def __init__(self, cache_path: str | None = None, config_tag: str | None = None):
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self.config_tag = config_tag

    def cache_config(self) -> dict:
        """
        Config identifying what is stored in the cache. Child classes extend it with model properties.
        Properties not covered by it (e.g. image transforms) should be encoded in `config_tag`.

        Returns:
            config (dict): Config stored in and validated against the cache.
        """
        return {"class": type(self).__name__, "version": self.cache_version, "tag": self.config_tag}

    def get_keys(self, dataset: ImageDataset | FeatureDataset) -> list[str]:
        """
        Cache keys of all images, made of `image_id` and a digest of `dataset.cache_config()`.
        The same image with a different view (or features with a different provenance) gets a different key.
        Datasets with overlapping `image_id` must not share a cache.

        Args:
            dataset (ImageDataset | FeatureDataset): Dataset with `image_id` column in metadata.

        Returns:
            keys (list[str]): Cache keys of the images in the dataset order.
        """
        config = json.dumps(dataset.cache_config(), sort_keys=True, default=_numpy_to_python)
        digest = hashlib.sha256(config.encode()).hexdigest()[:16]
        return [f"{image_id}|{digest}" for image_id in dataset.metadata["image_id"]]

    def _open_env(self) -> lmdb.Environment:
        assert self.cache_path is not None
        env = open_lmdb(self.cache_path)
        try:
            check_cache_config(env, CONFIG_KEY, self.cache_config())
        except Exception:
            env.close()
            raise
        return env


class ModelMixin:
    """
    Base class for objects using a PyTorch model, which may be created lazily.

    The model is either set directly or created by `_model_factory` on its first use, so that
    it is not loaded at all when all results are already cached. The model is kept on CPU and
    moved to `device` only during computation (see `model_on_device`).
    """

    device: str
    _model: torch.nn.Module | None = None
    _model_factory: Callable[[], torch.nn.Module] | None = None

    @property
    def model(self) -> torch.nn.Module:
        """
        Model used for the computation. Created by `_model_factory` on the first access if not set.

        Raises:
            RuntimeError: If neither the model nor the model factory is set.
        """
        if self._model is None:
            if self._model_factory is None:
                raise RuntimeError(f"{type(self).__name__} has no model. Pass a model or use lazy_load.")
            self._model = self._model_factory()
        return self._model

    @model.setter
    def model(self, model: torch.nn.Module | None) -> None:
        self._model = model

    @contextmanager
    def model_on_device(self) -> Generator[None, None, None]:
        """
        Context manager moving the model to `device` in eval mode, and back to CPU on exit (also on errors).
        """
        self.model = self.model.to(self.device).eval()
        try:
            yield
        finally:
            self.model = self.model.to("cpu")


class FeatureCacheMixin(CacheMixin, ModelMixin, ABC, Generic[TDict, TFeature, TModel]):
    def __init__(
        self,
        batch_size: int = 128,
        num_workers: int = 1,
        device: str | None = "cpu",
        cache_path: str | None = None,
        config_tag: str | None = None,
    ):
        super().__init__(cache_path=cache_path, config_tag=config_tag)

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.batch_size = batch_size
        self.num_workers = num_workers
        self.device = device

    def _save_entry(self, txn: lmdb.Transaction, key: bytes, entry) -> None:
        txn.put(key, pickle.dumps(_compact_feature(entry), protocol=pickle.HIGHEST_PROTOCOL))

    def make_loader(self, dataset: ImageDataset) -> torch.utils.data.DataLoader:

        return torch.utils.data.DataLoader(
            dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
        )

    @abstractmethod
    def cat_features_dictionary(self, feats: list[TDict]) -> TFeature:
        pass

    @abstractmethod
    def cat_features_model(self, feats: list[TModel]) -> TFeature:
        pass

    @abstractmethod
    def forward_batch(self, batch: TBatch) -> TModel:
        pass

    def __call__(self, dataset: ImageDataset) -> FeatureDataset:
        """
        Extract features from input dataset and return them as a new FeatureDataset.

        Args:
            dataset (ImageDataset): Extract features from this dataset.

        Returns:
            feature_dataset (FeatureDataset): A FeatureDataset containing the extracted features
        """

        check_dataset_output(dataset)
        features, digest = self.extract_with_cache(dataset)
        source = self.cache_config() | {"dataset": dataset.cache_config(), "model_hash": digest}

        return FeatureDataset(
            metadata=dataset.metadata,
            features=features,
            col_label=dataset.col_label,
            source=source,
        )

    def extract_with_cache(self, dataset: ImageDataset) -> tuple[TFeature, str | None]:
        # Handle the case when cache is not required
        if self.cache_path is None:
            loader = self.make_loader(dataset)
            feats = []
            digest = try_model_hash(self.model, "The model hash is not stored in the features source.")
            with self.model_on_device():
                for batch in tqdm(loader, mininterval=1, ncols=100):
                    feats.append(self.process_batch(batch))
            return self.cat_features_model(feats), digest

        keys = self.get_keys(dataset)

        # Load the cache (closed automatically, also on errors)
        with self._open_env() as env:
            # Determine missing entries
            missing = []
            with env.begin(buffers=True) as txn:
                for i, k in enumerate(keys):
                    if txn.get(k.encode()) is None:
                        missing.append(i)

            if missing:
                # Define loader on the missing entries
                subset = torch.utils.data.Subset(dataset, missing)
                loader = self.make_loader(subset)

                # Load the missing entries
                ptr = 0
                check_model_hash(env, self.model)
                with self.model_on_device():
                    for batch in tqdm(loader, mininterval=1, ncols=100):
                        feats = self.forward_batch(batch)

                        # Write the batch
                        with env.begin(write=True) as txn:
                            for j in range(len(feats)):
                                key = keys[missing[ptr]].encode()
                                self._save_entry(txn, key, feats[j])
                                ptr += 1

            # Read all features back in order
            outputs = []
            with env.begin() as txn:
                for k in keys:
                    val = txn.get(k.encode())
                    # Entries written by earlier versions can still hold the whole batch.
                    outputs.append(_compact_feature(pickle.loads(val)))

            # Stored by check_model_hash when the entries were computed
            digest = read_model_hash(env)

        # Merge the extracted features
        return self.cat_features_dictionary(outputs), digest

    def process_batch(self, batch: TBatch) -> TModel:
        return self.forward_batch(batch)
