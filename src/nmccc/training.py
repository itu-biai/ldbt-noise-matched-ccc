"""Patch sampling and the matched training runs of the six U-Net checkpoints."""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Sequence

import numpy as np
import torch
from numpy.typing import ArrayLike
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from nmccc.unet import SoftGLCMLoss, UNet

PATCH = 128
BATCH = 4
LEARNING_RATE, WEIGHT_DECAY = 1e-4, 0.01
MAX_UPDATES = 1000
TEXTURE_WEIGHT = 100.0
MAX_AMP_RETRIES = 16
TARGET_GRADIENT_RATIO = 0.10  # SoftGLCM gradient norm relative to L1 at the start of training


def sample_patches(breast_mask: ArrayLike, count: int, seed: int) -> np.ndarray:
    """(slice, top, left) of `count` patches, drawn with replacement.

    Candidates are all in-bounds windows centred in the breast; their probability is proportional to breast coverage.
    """
    mask = np.asarray(breast_mask, dtype=bool)
    integral = np.pad(mask.astype(np.int32), ((0, 0), (1, 0), (1, 0))).cumsum(axis=1).cumsum(axis=2)
    covered = (
        integral[:, PATCH:, PATCH:]
        - integral[:, :-PATCH, PATCH:]
        - integral[:, PATCH:, :-PATCH]
        + integral[:, :-PATCH, :-PATCH]
    )
    half = PATCH // 2
    centres = mask[:, half : half + covered.shape[1], half : half + covered.shape[2]]
    candidates = np.argwhere(centres & (covered > 0))
    if not len(candidates):
        raise ValueError("no patch centred in the breast fits into the volume")
    weight = covered[tuple(candidates.T)].astype(np.float64)
    picks = np.random.default_rng(seed).choice(len(candidates), count, replace=True, p=weight / weight.sum())
    return candidates[picks]


def cut_patches(volume: np.ndarray, locations: ArrayLike, upper: float) -> np.ndarray:
    """Patches scaled from [0, upper] mm^-1 to [0, 1], shape (patch, 1, 128, 128)."""
    patches = [volume[z, top : top + PATCH, left : left + PATCH] for z, top, left in locations]
    return np.clip(np.stack(patches) / upper, 0, 1).astype(np.float32)[:, None]


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch and make cuDNN deterministic."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def texture_gradient_ratios(
    train: tuple[np.ndarray, np.ndarray], seeds: Sequence[int], *, device: str = "cuda", batches: int = 4
) -> list[dict]:
    """|grad SoftGLCM| / |grad L1| over all weights at initialization, per seed and batch of training patches.

    The same 16 random patches are used for every seed. Full precision, training mode, no optimizer step.
    """
    x, y = map(torch.from_numpy, train)
    pick = torch.randperm(len(x), generator=torch.Generator().manual_seed(42))[: batches * BATCH]
    texture, rows = SoftGLCMLoss().to(device), []
    for seed in seeds:
        seed_everything(seed)
        model = UNet(base_features=16).to(device).train()
        initial = {k: v.detach().clone() for k, v in model.state_dict().items()}
        parameters = tuple(model.parameters())
        for batch in range(batches):
            model.load_state_dict(initial)  # also resets the BatchNorm statistics
            index = pick[batch * BATCH : (batch + 1) * BATCH]
            prediction, target = model(x[index].to(device)), y[index].to(device)
            losses = nn.functional.l1_loss(prediction, target), texture(prediction, target)
            l1, soft = (
                torch.cat([g.reshape(-1).double() for g in torch.autograd.grad(loss, parameters, retain_graph=True)]).norm()
                for loss in losses
            )
            rows.append({"seed": seed, "batch": batch + 1, "softglcm_over_l1": float(soft / l1)})
    return rows


def texture_weight_from_ratios(ratios: ArrayLike) -> float:
    """Weight that brings the median ratio to TARGET_GRADIENT_RATIO, rounded to the nearest power of ten."""
    return float(10.0 ** round(np.log10(TARGET_GRADIENT_RATIO / np.median(ratios))))


def _update(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    x: torch.Tensor,
    y: torch.Tensor,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    amp: bool,
) -> int:
    """One optimizer update. If mixed precision overflows, lower the loss scale and retry the same batch."""
    buffers = {name: b.detach().clone() for name, b in model.named_buffers()}
    for attempt in range(MAX_AMP_RETRIES + 1):
        if attempt:  # undo the BatchNorm statistics of the failed attempt
            with torch.no_grad():
                for name, b in model.named_buffers():
                    b.copy_(buffers[name])
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=amp):
            prediction = model(x)
        loss = loss_fn(prediction, y)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        finite = all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        scaler.step(optimizer)  # skipped by the scaler if a gradient is not finite
        scaler.update()
        if finite:
            return attempt
        if not amp:
            break
    raise RuntimeError("gradients stay nonfinite after lowering the loss scale")


def train_run(
    train: tuple[np.ndarray, np.ndarray],
    tuning: tuple[np.ndarray, np.ndarray],
    *,
    seed: int,
    texture_weight: float,
    device: str = "cuda",
    max_updates: int = MAX_UPDATES,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Train one U-Net for `max_updates` AdamW updates and return its state dict and a summary.

    train and tuning are (input, target) arrays from `cut_patches`. Runs with the same seed share the initialization
    and the patch order, so the two objectives are paired.
    """
    amp = device == "cuda"
    seed_everything(seed)
    model = UNet(base_features=16).to(device)
    texture = SoftGLCMLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler(device, enabled=amp)
    batches = DataLoader(
        TensorDataset(*map(torch.from_numpy, train)),
        batch_size=BATCH,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    def loss_fn(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device, dtype=torch.float16, enabled=amp):
            loss = nn.functional.l1_loss(prediction, target)
        if texture_weight:  # full precision: the co-occurrence sums overflow in float16
            with torch.autocast(device, enabled=False):
                loss = loss + texture_weight * texture(prediction.float(), target.float())
        return loss

    updates = retries = 0
    started = time.perf_counter()
    model.train()
    while updates < max_updates:
        for x, y in batches:
            if updates == max_updates:
                break
            retries += _update(model, optimizer, scaler, x.to(device), y.to(device), loss_fn, amp)
            updates += 1
    model.eval()
    error = count = 0
    with torch.no_grad():
        for x, y in DataLoader(TensorDataset(*map(torch.from_numpy, tuning)), batch_size=BATCH):
            error += nn.functional.l1_loss(model(x.to(device)).float(), y.to(device), reduction="sum").item()
            count += y.numel()
    summary = {
        "seed": seed,
        "texture_weight": texture_weight,
        "updates": updates,
        "tuning_l1": error / count,
        "amp_retries": retries,
        "seconds": time.perf_counter() - started,
    }
    return {k: v.cpu() for k, v in model.state_dict().items()}, summary
