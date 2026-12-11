"""
Docstring for embkit.optimize

"""

import logging
from typing import Dict, Optional, List, Union, Tuple, Any
from collections.abc import Callable

import pandas as pd

import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset, Dataset
from tqdm.autonotebook import tqdm
from ..losses import VAELoss, MSEVAELoss

from .. import get_device, dataframe_loader


logger = logging.getLogger(__name__)


def _resolve_optimizer(model, lr: float,
                       optimizer: Optional[torch.optim.Optimizer]) -> torch.optim.Optimizer:
    if optimizer is not None:
        return optimizer    
    return Adam(model.parameters(), lr=lr)


def _loader_length(loader: DataLoader) -> Optional[int]:
    try:
        return len(loader)
    except TypeError:
        return None


def _resolve_phases(epochs: int,
                    beta: float,
                    beta_schedule: Optional[List[Tuple[float, int]]]) -> List[Tuple[float, int]]:
    if beta_schedule is None:
        return [(beta, epochs)]
    return [(float(beta_value), int(n_epochs)) for beta_value, n_epochs in beta_schedule]


def _ensure_history(model, keys: List[str]) -> Dict[str, List[float]]:
    history = getattr(model, "history", None)
    if not isinstance(history, dict):
        history = {}
    for key in keys:
        history.setdefault(key, [])
    model.history = history
    return history


def _to_float(value: Any) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().to(device="cpu"))
    return float(value)


def _move_to_device(value: Any,
                    device: torch.device,
                    non_blocking: bool = False) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=non_blocking)
    if isinstance(value, tuple):
        return tuple(_move_to_device(v, device, non_blocking=non_blocking) for v in value)
    if isinstance(value, list):
        return [_move_to_device(v, device, non_blocking=non_blocking) for v in value]
    if isinstance(value, dict):
        return {k: _move_to_device(v, device, non_blocking=non_blocking) for k, v in value.items()}
    return value


def _enforce_model_masks(model: nn.Module) -> None:
    """Apply post-step hard mask clamping for modules that expose it."""
    with torch.no_grad():
        for module in model.modules():
            clamp = getattr(module, "clamp_masked_weights", None)
            if callable(clamp):
                clamp()

class TrainingPhase:
    """
    Configuration for one phase of a (multi-phase) training run.

    A single phase fixes a learning rate (``lr``), a KL/regularization weight
    (``beta``), and a number of epochs (``n_epochs``). Sequencing several
    :class:`TrainingPhase` objects is how embkit schedules training — e.g. a
    reconstruction-focused warmup phase followed by a phase that increases the
    regularization weight to shape the latent space.
    """
    def __init__(self, lr, beta: float, n_epochs: int):
        self.lr = lr
        self.beta = beta
        self.n_epochs = n_epochs


def _run_training_phases(
                         model,
                         loader: DataLoader,
                         optimizer: torch.optim.Optimizer,
                         phases: List[Tuple[float, int]],
                         metric_keys: List[str],
                         step_fn: Callable[[Any, float], Dict[str, torch.Tensor]],
                         progress: bool,
                         accumulate_steps: int) -> float:
    if accumulate_steps < 1:
        raise ValueError("accumulate_steps must be >= 1")

    total_epochs = sum(n_epochs for _, n_epochs in phases)
    global_bar = tqdm(total=total_epochs,
                      disable=not progress,
                      desc="training",
                      position=0)

    last_loss = 0.0
    epoch_number = 0

    for beta_value, n_epochs in phases:
        for _ in range(n_epochs):
            epoch_number += 1
            model.train()

            metric_sums = {key: 0.0 for key in metric_keys}
            batches = 0
            optimizer.zero_grad(set_to_none=True)
            if beta_value is not None:
                epoch_desc = f"epoch {epoch_number}/{total_epochs} β={beta_value:.3f}"
            else:
                epoch_desc = f"epoch {epoch_number}/{total_epochs}"
            batch_bar = tqdm(loader,
                             total=_loader_length(loader),
                             disable=not progress,
                             position=1,
                             leave=False,
                             desc=epoch_desc)

            for batch_index, batch in enumerate(batch_bar):
                metrics = step_fn(batch, beta_value)
                loss = metrics["loss"]
                (loss / accumulate_steps).backward()

                if (batch_index + 1) % accumulate_steps == 0:
                    optimizer.step()
                    _enforce_model_masks(model)
                    optimizer.zero_grad(set_to_none=True)

                for key in metric_keys:
                    metric_sums[key] += _to_float(metrics[key])
                batches += 1
                last_loss = _to_float(metrics["loss"])

                if progress and batches > 0:
                    batch_bar.set_postfix({key: f"{metric_sums[key] / batches:.4f}" for key in metric_keys})

            if batches > 0 and (batches % accumulate_steps) != 0:
                optimizer.step()
                _enforce_model_masks(model)
                optimizer.zero_grad(set_to_none=True)

            history = _ensure_history(model, metric_keys)
            if batches > 0:
                for key in metric_keys:
                    history[key].append(metric_sums[key] / batches)
            else:
                for key in metric_keys:
                    history[key].append(float("nan"))

            if "beta" in history and beta_value is not None:
                history["beta"].append(beta_value)

            if progress:
                global_bar.update(1)
                global_bar.set_postfix({key: f"{history[key][-1]:.4f}" for key in metric_keys})

    global_bar.close()
    return last_loss


def fit(model, X: Union[pd.DataFrame, torch.Tensor, Dataset, DataLoader],
    y: Optional[torch.Tensor] = None, 
        epochs: int = 20, 
        lr: Optional[float] = 1e-3, 
        optimizer: Optional[torch.optim.Optimizer] = None, 
        loss: Optional[Callable] = None, 
        device: Optional[torch.device] = None, 
        progress: bool = True, 
        pin_memory: bool = True, 
        batch_size: int = 256,
        shuffle: bool = True,
        accumulate_steps: int = 1
    ):
    """
    General training loop for a PyTorch model.

    X: DataFrame, Tensor, Dataset, or DataLoader. If X is a DataFrame or
    Tensor, y must be provided and batches are (inputs, targets) pairs.
    If X is a Dataset, it must yield (inputs, targets) pairs, where inputs
    may itself be a tuple (e.g. for multi-branch models).

    """

    # --- setup ---
    if lr is None:
        lr = model.lr
    if device is None:
        device = get_device()

    model.to(device)
    model.train()

    opt = _resolve_optimizer(model=model, lr=lr, optimizer=optimizer)
    if loss is None:
        criterion = nn.MSELoss()
    else:
        criterion = loss

    history = _ensure_history(model, ["loss"])
    history["loss"].clear()

    if isinstance(X, pd.DataFrame):
        if y is None:
            raise ValueError("y is required when X is a DataFrame")
        x_tensor = torch.as_tensor(X.to_numpy(copy=True), dtype=torch.float32)
        dataset = TensorDataset(x_tensor, y)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, pin_memory=pin_memory)
    elif isinstance(X, torch.Tensor):
        if y is None:
            raise ValueError("y is required when X is a tensor")
        dataset = TensorDataset(X, y)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, pin_memory=pin_memory)
    elif isinstance(X, Dataset):
        if len(X) > 0:
            sample = X[0]
            if not isinstance(sample, tuple) or len(sample) != 2:
                raise ValueError(
                    "Dataset must yield (inputs, targets) pairs, "
                    f"got an item of type {type(sample).__name__}"
                )
        dataloader = DataLoader(X, batch_size=batch_size, shuffle=shuffle, pin_memory=pin_memory)
    elif isinstance(X, DataLoader):
        dataloader = X
    else:
        raise TypeError("X must be a DataFrame, Tensor, Dataset, or DataLoader")

    phases = _resolve_phases(epochs=epochs, beta=None, beta_schedule=None)

    def recognizer_step(batch, beta_value: float) -> Dict[str, torch.Tensor]:
        del beta_value
        inputs, outputs = batch
        inputs = _move_to_device(inputs, device=device, non_blocking=pin_memory)
        outputs = _move_to_device(outputs, device=device, non_blocking=pin_memory)

        predictions = model(inputs)
        loss = criterion(predictions, outputs)
        return {"loss": loss}

    return _run_training_phases(
        model=model,
        loader=dataloader,
        optimizer=opt,
        phases=phases,
        metric_keys=["loss"],
        step_fn=recognizer_step,
        progress=progress,
        accumulate_steps=accumulate_steps,
    )


def fit_vae(model, 
            X: Union[pd.DataFrame, torch.Tensor, Dataset, DataLoader], 
            epochs: int = 20, 
            lr: Optional[float] = 1e-3,
            beta: float = 1.0,
            optimizer: Optional[torch.optim.Optimizer] = None,
            beta_schedule: Optional[List[Tuple[float, int]]] = None,
            loss: Optional[Callable] = None,
            device: Optional[torch.device] = None,
            progress: bool = True,
            accumulate_steps: int = 1,
            shuffle: bool = True,
            batch_size: int = 256,):
    """
    Training loop using vae_loss(recon, x, mu, logvar).

    X: pandas.DataFrame with float features, columns must match `self.features`.
    If `beta_schedule` is provided as a list of (beta, epochs) pairs, it overrides
    the single-phase (beta, epochs) arguments and runs multiple phases while
    reusing the same optimizer/momentum.
    """

    if loss is None:
        criterion = MSEVAELoss()
    else:
        criterion = loss

    # --- setup ---
    if device is None:
        device = get_device()

    if beta_schedule is not None:
        logger.info("Using beta_schedule: %s", beta_schedule)

    
    # Column alignment safety check if a DataFrame is passed
    if hasattr(X, "columns") and hasattr(model, "features"):
        if list(X.columns) != list(model.features):
            raise ValueError(
                "Input DataFrame columns do not match model features.\n"
                f"Data columns: {list(X.columns)[:5]}... (n={len(X.columns)})\n"
                f"Model features: {model.features[:5]}... (n={len(model.features)})"
            )    

    model.to(device)
    # Ensure biological masks are strictly enforced before training starts
    if hasattr(model, "refresh_masks"):
        model.refresh_masks(device)
    model.train()
    try:
        model_dtype = next(model.parameters()).dtype
    except StopIteration:
        model_dtype = None

    # Build dataloader once
    if isinstance(X, pd.DataFrame):
        data_loader = dataframe_loader(X, batch_size=batch_size, shuffle=shuffle, device=device)
    elif isinstance(X, torch.Tensor):
        data_loader = DataLoader(TensorDataset(X), batch_size=batch_size, shuffle=shuffle)
    elif isinstance(X, Dataset):
        data_loader = DataLoader(X, batch_size=batch_size, shuffle=shuffle)
    elif isinstance(X, DataLoader):
        data_loader = X
    else:
        raise TypeError("X must be DataFrame, Tensor, Dataset, or DataLoader")

    opt = _resolve_optimizer(model=model, lr=lr, optimizer=optimizer)

    history = _ensure_history(model, ["loss", "recon", "kl", "beta"])
    history["loss"].clear()
    history["recon"].clear()
    history["kl"].clear()
    history["beta"].clear()

    phases = _resolve_phases(epochs=epochs, beta=beta, beta_schedule=beta_schedule)

    def vae_step(batch, beta_value: float) -> Dict[str, torch.Tensor]:
        (x_tensor,) = batch
        if model_dtype is None:
            x_tensor = x_tensor.to(device)
        else:
            x_tensor = x_tensor.to(device=device, dtype=model_dtype)

        res = model(x_tensor)

        if hasattr(criterion, "beta"):
            # Stateful loss: update beta state then call forward
            if beta_value is not None:
                criterion.beta = beta_value
            total_loss, recon_loss, kl_loss = criterion(res.recon, x_tensor, res.mu, res.logvar)
        else:
            total_loss, recon_loss, kl_loss = criterion(res.recon, x_tensor, res.mu, res.logvar, beta=beta_value)

        return {
            "loss": total_loss,
            "recon": recon_loss,
            "kl": kl_loss,
        }

    _run_training_phases(
        model=model,
        loader=data_loader,
        optimizer=opt,
        phases=phases,
        metric_keys=["loss", "recon", "kl"],
        step_fn=vae_step,
        progress=progress,
        accumulate_steps=accumulate_steps,
    )

    return history
