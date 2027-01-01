import os
import random
from typing import Protocol

import numpy as np
import torch
import torch.backends.cudnn
from tqdm import tqdm

from ..data import ImageDataset
from ..tools import check_dataset_output


def set_seed(seed=0, device="cuda"):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def set_random_states(states):
    if "os_rng_state" in states and states["os_rng_state"]:
        os.environ["PYTHONHASHSEED"] = states["os_rng_state"]
    if "random_rng_state" in states:
        random.setstate(states["random_rng_state"])
    if "numpy_rng_state" in states:
        np.random.set_state(states["numpy_rng_state"])
    if "torch_rng_state" in states:
        torch.set_rng_state(states["torch_rng_state"])
    if "torch_cuda_rng_state" in states:
        torch.cuda.set_rng_state(states["torch_cuda_rng_state"])
    if "torch_cuda_rng_state_all" in states:
        torch.cuda.set_rng_state_all(states["torch_cuda_rng_state_all"])

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_random_states():
    """Gives dictionary of random states for reproducibility."""
    states = {}
    states["os_rng_state"] = os.environ.get("PYTHONHASHSEED")
    states["random_rng_state"] = random.getstate()
    states["numpy_rng_state"] = np.random.get_state()
    states["torch_rng_state"] = torch.get_rng_state()
    if torch.cuda.is_available():
        states["torch_cuda_rng_state"] = torch.cuda.get_rng_state()
        states["torch_cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    return states


class EpochCallback(Protocol):
    """Interface for callbacks called by the trainer after each epoch."""

    def __call__(self, trainer: "BasicTrainer", epoch_data: dict[str, float]) -> None: ...


class BasicTrainer:
    """
    Implements basic training loop for Pytorch models.
    Checkpoints includes random states - any restarts from checkpoint preservers reproducibility.

    Args:
        dataset (ImageDataset):
            Training dataset that gives (x, y) tensor pairs.
        model (torch.nn.Module):
            Pytorch nn.Module for model / backbone.
        objective (torch.nn.Module):
            Pytorch nn.Module for objective / loss function.
        optimizer (torch.optim.Optimizer):
            Pytorch optimizer.
        epochs (int):
            Number of training epochs.
        scheduler (torch.optim.lr_scheduler._LRScheduler, optinal):
            Pytorch scheduler.
        device (str, optional):
            Device to be used for training.
        batch_size (int, optional):
            Training batch size.
        num_workers (int, optional):
            Number of data loading workers in torch DataLoader.
        accumulation_steps (int, optional):
            Number of gradient accumulation steps.
        epoch_callback (EpochCallback | None, optional):
            Callback function to be called after each epoch.
    """

    def __init__(
        self,
        dataset: ImageDataset,
        model: torch.nn.Module,
        objective: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epochs: int,
        scheduler: torch.optim.lr_scheduler._LRScheduler | None = None,
        device: str = "cuda",
        batch_size: int = 128,
        num_workers: int = 1,
        accumulation_steps: int = 1,
        epoch_callback: EpochCallback | None = None,
    ):
        check_dataset_output(dataset)
        self.dataset = dataset
        self.model = model.to(device)
        self.objective = objective.to(device)
        if hasattr(self.objective, "set_label_counts") and hasattr(dataset, "label_counts"):
            self.objective.set_label_counts(dataset.label_counts)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.epochs = epochs
        self.epoch = 0
        self.device = device
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.accumulation_steps = accumulation_steps
        self.epoch_callback = epoch_callback

    def train(self):
        loader = torch.utils.data.DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=True,
        )

        for e in range(self.epochs):
            epoch_data = self.train_epoch(loader)
            self.epoch += 1

            if self.epoch_callback:
                self.epoch_callback(trainer=self, epoch_data=epoch_data)

    def train_epoch(self, loader: torch.utils.data.DataLoader) -> dict[str, float]:
        model = self.model.train()
        losses = []
        last_i = -1
        for i, batch in enumerate(tqdm(loader, desc=f"Epoch {self.epoch}: ", mininterval=1, ncols=100)):
            last_i = i
            x, y = batch
            x, y = x.to(self.device), y.to(self.device)

            out = model(x)
            loss = self.objective(out, y)
            loss_scaled = loss / self.accumulation_steps  # Loss scaling
            loss_scaled.backward()
            if (i + 1) % self.accumulation_steps == 0:
                self.optimizer.step()
                self.optimizer.zero_grad()

            losses.append(loss.detach().cpu())

        if last_i >= 0 and (last_i + 1) % self.accumulation_steps != 0:  # Update leftover gradients at end of epoch
            self.optimizer.step()
            self.optimizer.zero_grad()

        if self.scheduler:
            self.scheduler.step()

        return {"train_loss_epoch_avg": float(np.mean(losses))}

    def save(self, folder, file_name="checkpoint.pth", save_rng=True, **kwargs):
        if not os.path.exists(folder):
            os.makedirs(folder)

        checkpoint = {}
        checkpoint["model"] = self.model.state_dict()
        checkpoint["objective"] = self.objective.state_dict()
        checkpoint["optimizer"] = self.optimizer.state_dict()
        checkpoint["epoch"] = self.epoch
        if save_rng:
            checkpoint["rng_states"] = get_random_states()
        if self.scheduler:
            checkpoint["scheduler"] = self.scheduler.state_dict()

        torch.save(checkpoint, os.path.join(folder, file_name))

    def load(self, path, load_rng=True):
        checkpoint = torch.load(path, map_location=torch.device(self.device))

        if "model" in checkpoint:
            self.model.load_state_dict(checkpoint["model"])
        if "objective" in checkpoint:
            self.objective.load_state_dict(checkpoint["objective"])
        if "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
        if "epoch" in checkpoint:
            self.epoch = checkpoint["epoch"]
        if "rng_states" in checkpoint and load_rng:
            set_random_states(checkpoint["rng_states"])
        if "scheduler" in checkpoint and self.scheduler:
            self.scheduler.load_state_dict(checkpoint["scheduler"])
